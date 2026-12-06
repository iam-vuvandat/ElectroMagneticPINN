import torch
import numpy as np
from training_engine.resolve_domain_net_key import resolve_domain_net_key


class CollocationSampler:
    def __init__(self, electro_magnetic_pinn=None, device=None, seed=42, max_sampling_attempts=200):
        self.electro_magnetic_pinn = electro_magnetic_pinn
        self.seed = seed
        self.max_sampling_attempts = max_sampling_attempts
        self.sobol_engine = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=self.seed)
        if device is not None:
            self.device = device
        elif electro_magnetic_pinn is not None and hasattr(electro_magnetic_pinn, 'computation_device'):
            self.device = electro_magnetic_pinn.computation_device
        else:
            self.device = torch.device('cpu')
        self._budget_state = None

    def _draw_sobol_box(self, count, x_min, x_max, y_min, y_max):
        uv = self.sobol_engine.draw(count).to(device=self.device, dtype=torch.float32)
        pts = torch.empty_like(uv)
        pts[:, 0] = uv[:, 0] * (x_max - x_min) + x_min
        pts[:, 1] = uv[:, 1] * (y_max - y_min) + y_min
        return pts

    def sample_domain_interior_points(self, domain_object, bounding_box, number_of_points):
        if number_of_points <= 0:
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)

        if domain_object.geometry_config.outline is None or len(domain_object.geometry_config.outline) < 3:
            raise ValueError(f"Sampling error: Domain '{domain_object.domain_name}' has an invalid outline.")
        if domain_object.section_area <= 1e-12:
            raise ValueError(f"Sampling error: Domain '{domain_object.domain_name}' has zero area.")

        outline = np.array(domain_object.geometry_config.outline)
        x_min, x_max = float(np.min(outline[:, 0])), float(np.max(outline[:, 0]))
        y_min, y_max = float(np.min(outline[:, 1])), float(np.max(outline[:, 1]))

        if x_max <= x_min or y_max <= y_min:
            raise ValueError(f"Sampling error: Degenerate bounding box for domain '{domain_object.domain_name}'.")

        collected_points = []
        collected_count = 0
        pool_size = max(number_of_points * 4, 500)
        attempts = 0

        while collected_count < number_of_points:
            if attempts >= self.max_sampling_attempts:
                raise RuntimeError(
                    f"Sampling error: Exceeded {self.max_sampling_attempts} attempts for domain '{domain_object.domain_name}'."
                )
            attempts += 1
            points_pool = self._draw_sobol_box(pool_size, x_min, x_max, y_min, y_max)
            sdf = domain_object.compute_signed_distance_field(points_pool).view(-1)
            inside_mask = sdf <= 0.0

            if inside_mask.any():
                valid = points_pool[inside_mask]
                collected_points.append(valid)
                collected_count += valid.shape[0]

        pts = torch.cat(collected_points, dim=0)[:number_of_points, :]
        return pts

    def _build_split_subsegments(self, domain_object):
        polygons = [np.array(domain_object.geometry_config.outline, dtype=np.float64)]
        holes_cfg = getattr(domain_object.geometry_config, 'holes', None)
        if holes_cfg:
            for hole_outline in holes_cfg:
                if hole_outline is not None and len(hole_outline) >= 3:
                    polygons.append(np.array(hole_outline, dtype=np.float64))

        other_vertices = []
        if self.electro_magnetic_pinn is not None:
            sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
            for d in sim_domain.domains_list:
                if d is not domain_object and getattr(d, 'domain_name', '') != 'background':
                    if d.geometry_config.outline is not None:
                        other_vertices.append(np.array(d.geometry_config.outline, dtype=np.float64))
                    d_holes = getattr(d.geometry_config, 'holes', None)
                    if d_holes:
                        for h_out in d_holes:
                            if h_out is not None and len(h_out) >= 3:
                                other_vertices.append(np.array(h_out, dtype=np.float64))
        all_other_verts = np.vstack(other_vertices) if other_vertices else np.empty((0, 2), dtype=np.float64)

        sub_starts = []
        sub_ends = []
        for poly in polygons:
            edge_starts = poly
            edge_ends = np.roll(edge_starts, shift=-1, axis=0)
            for s_pt, e_pt in zip(edge_starts, edge_ends):
                vec = e_pt - s_pt
                seg_len_sq = float(np.dot(vec, vec))
                if seg_len_sq <= 1e-16:
                    continue
                t_splits = [0.0, 1.0]
                if all_other_verts.shape[0] > 0:
                    rel = all_other_verts - s_pt
                    t_proj = np.dot(rel, vec) / seg_len_sq
                    valid_t = (t_proj > 1e-3) & (t_proj < 1.0 - 1e-3)
                    if np.any(valid_t):
                        cand_t = t_proj[valid_t]
                        cand_verts = all_other_verts[valid_t]
                        proj_pts = s_pt + cand_t[:, None] * vec[None, :]
                        dists = np.linalg.norm(cand_verts - proj_pts, axis=1)
                        on_edge = dists <= 1e-5
                        if np.any(on_edge):
                            t_splits.extend(cand_t[on_edge].tolist())
                t_unique = np.unique(np.round(np.array(t_splits, dtype=np.float64), decimals=6))
                t_unique.sort()
                for idx in range(len(t_unique) - 1):
                    t0, t1 = t_unique[idx], t_unique[idx + 1]
                    if t1 - t0 > 1e-4:
                        sub_starts.append(s_pt + t0 * vec)
                        sub_ends.append(s_pt + t1 * vec)

        if not sub_starts:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

        return np.array(sub_starts, dtype=np.float32), np.array(sub_ends, dtype=np.float32)

    def sample_subsegments_points(self, sub_starts, sub_ends, number_of_points, jitter=False):
        if number_of_points <= 0 or sub_starts.shape[0] == 0:
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)

        sub_vecs = sub_ends - sub_starts
        sub_lens = np.sqrt(np.sum(sub_vecs ** 2, axis=1))
        total_perimeter = float(np.sum(sub_lens))
        if total_perimeter <= 1e-12:
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)

        num_subs = sub_starts.shape[0]
        raw_counts = (sub_lens / total_perimeter) * number_of_points
        counts = np.floor(raw_counts).astype(int)
        remainder = int(number_of_points - np.sum(counts))
        if remainder > 0:
            fracs = raw_counts - counts
            top_indices = np.argsort(-fracs)[:remainder]
            counts[top_indices] += 1

        pts_list = []
        for idx in range(num_subs):
            c = int(counts[idx])
            if c <= 0:
                continue
            if jitter:
                t_local = (0.005 + 0.99 * np.random.rand(c, 1)).astype(np.float32)
            else:
                u_base = (np.arange(c, dtype=np.float32) + 0.5) / float(c)
                t_local = (0.02 + 0.96 * u_base)[:, None]
            seg_pts = sub_starts[idx:idx+1, :] + t_local * sub_vecs[idx:idx+1, :]
            pts_list.append(seg_pts)

        pts_sampled = np.vstack(pts_list) if pts_list else np.empty((0, 2), dtype=np.float32)
        return torch.tensor(pts_sampled, dtype=torch.float32, device=self.device)

    def sample_domain_outer_surface_points(self, domain_object, number_of_points, jitter=False):
        sub_starts, sub_ends = self._build_split_subsegments(domain_object)
        if sub_starts.shape[0] == 0:
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)

        mids = 0.5 * (sub_starts + sub_ends)
        mids_tensor = torch.tensor(mids, dtype=torch.float32, device=self.device)

        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        other_domains = [
            d for d in sim_domain.domains_list
            if d is not domain_object and getattr(d, 'domain_name', '') != 'background'
        ]

        is_outer = np.ones(sub_starts.shape[0], dtype=bool)
        if other_domains and mids_tensor.shape[0] > 0:
            for other in other_domains:
                sdf = other.compute_signed_distance_field(mids_tensor).view(-1).cpu().numpy()
                is_outer = is_outer & (np.abs(sdf) > 1e-4)

        outer_starts = sub_starts[is_outer]
        outer_ends = sub_ends[is_outer]
        return self.sample_subsegments_points(outer_starts, outer_ends, number_of_points, jitter=jitter)

    def sample_shared_interface_points(self, domain_a, domain_b, number_of_points, jitter=False):
        sub_starts, sub_ends = self._build_split_subsegments(domain_a)
        if sub_starts.shape[0] == 0:
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)

        mids = 0.5 * (sub_starts + sub_ends)
        mids_tensor = torch.tensor(mids, dtype=torch.float32, device=self.device)
        sdf_b = domain_b.compute_signed_distance_field(mids_tensor).view(-1).cpu().numpy()

        is_shared = np.abs(sdf_b) <= 1e-4
        shared_starts = sub_starts[is_shared]
        shared_ends = sub_ends[is_shared]
        return self.sample_subsegments_points(shared_starts, shared_ends, number_of_points, jitter=jitter)

    def sample_domain_surface_points(self, domain_object, number_of_points):
        sub_starts, sub_ends = self._build_split_subsegments(domain_object)
        return self.sample_subsegments_points(sub_starts, sub_ends, number_of_points)

    def _sample_air_box(self, simulation_domain_object, target_count, x_min, x_max, y_min, y_max):
        if target_count <= 0:
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)
        collected_points = []
        collected_count = 0
        pool_size = max(target_count * 2, 1000)
        attempts = 0
        while collected_count < target_count:
            if attempts >= self.max_sampling_attempts:
                raise RuntimeError(
                    f"Sampling error: Exceeded {self.max_sampling_attempts} attempts for background domain."
                )
            attempts += 1
            points_pool = self._draw_sobol_box(pool_size, x_min, x_max, y_min, y_max)
            global_sdf = simulation_domain_object.compute_global_signed_distance_field(points_pool).view(-1)
            air_mask = global_sdf > 0.0
            if air_mask.any():
                valid = points_pool[air_mask]
                collected_points.append(valid)
                collected_count += valid.shape[0]
        return torch.cat(collected_points, dim=0)[:target_count, :]

    def sample_background_interior_points(self, simulation_domain_object, number_of_points):
        if number_of_points <= 0:
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)

        x_min, x_max = simulation_domain_object.x_boundaries_tuple
        y_min, y_max = simulation_domain_object.y_boundaries_tuple
        if x_max <= x_min or y_max <= y_min:
            raise ValueError("Sampling error: Invalid bounding box in SimulationDomain.")

        return self._sample_air_box(simulation_domain_object, number_of_points, x_min, x_max, y_min, y_max)

    def sample_outer_boundary_points(self, simulation_domain_object, override_count=None):
        boundary_obj = getattr(simulation_domain_object, 'boundary', None)
        if boundary_obj is None:
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)

        enforce_method = getattr(boundary_obj.physics_config, 'enforce_method', 'hard_factor')
        if enforce_method != 'soft_loss':
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)

        if override_count is not None:
            orig_count = boundary_obj.training_config.number_of_boundary_points
            boundary_obj.training_config.number_of_boundary_points = int(override_count)
            pts = boundary_obj.sample_boundary_points(device=self.device)
            boundary_obj.training_config.number_of_boundary_points = orig_count
            return pts

        return boundary_obj.sample_boundary_points(device=self.device)

    @staticmethod
    def _allocate_integer_counts(weights_list, target_total):
        target_total = int(max(target_total, 0))
        if not weights_list or target_total <= 0:
            return [0 for _ in weights_list]
        w_arr = np.maximum(np.array(weights_list, dtype=np.float64), 0.0)
        w_sum = float(np.sum(w_arr))
        if w_sum <= 1e-12:
            w_arr = np.ones_like(w_arr)
            w_sum = float(np.sum(w_arr))
        raw = (w_arr / w_sum) * target_total
        counts = np.floor(raw).astype(int)
        rem = int(target_total - np.sum(counts))
        if rem > 0:
            fracs = raw - counts
            for idx in np.argsort(-fracs)[:rem]:
                counts[idx] += 1
        return counts.tolist()

    def _build_domains_view_from_budget(self):
        state = self._budget_state
        domains_data = {
            "domains": {},
            "shared_interfaces": {},
            "boundary_points": state["boundary"]["buffer"][:state["boundary"]["active"]].detach().requires_grad_(True),
            "initial_boundary_count": state["boundary"]["initial"]
        }
        for key, entry in state["domains"].items():
            n_int = entry["active_interior"]
            n_surf = entry["active_surface"]
            surf_view = entry["surface_buffer"][:n_surf].detach().requires_grad_(True)
            domains_data["domains"][key] = {
                "domain_object": entry["domain_object"],
                "interior_points": entry["interior_buffer"][:n_int].detach().requires_grad_(True),
                "outer_surface_points": surf_view,
                "surface_points": surf_view,
                "initial_interior_count": entry["initial_interior"],
                "initial_surface_count": entry["initial_surface"]
            }
        for pair_key, p_entry in state["shared_interfaces"].items():
            n_if = p_entry["active"]
            domains_data["shared_interfaces"][pair_key] = {
                "domain_a": p_entry["domain_a"],
                "domain_b": p_entry["domain_b"],
                "key_a": p_entry["key_a"],
                "key_b": p_entry["key_b"],
                "interface_points": p_entry["buffer"][:n_if].detach().requires_grad_(True),
                "initial_interface_count": p_entry["initial"]
            }
        return domains_data

    def get_active_total_points(self):
        if self._budget_state is None:
            return 0
        state = self._budget_state
        total = state["boundary"]["active"]
        for entry in state["domains"].values():
            total += entry["active_interior"] + entry["active_surface"]
        for p_entry in state["shared_interfaces"].values():
            total += p_entry["active"]
        return int(total)

    def _init_budget_incremental_sampling(self, simulation_domain_object):
        s_cfg = self.electro_magnetic_pinn.sampler_config
        total_budget = int(getattr(s_cfg, 'total_point_budget', 30000))
        init_ratio = float(getattr(s_cfg, 'initial_budget_ratio', 0.4))
        if not (0.0 < init_ratio <= 1.0):
            raise ValueError("initial_budget_ratio must be in (0, 1].")

        bb = (simulation_domain_object.x_boundaries_tuple, simulation_domain_object.y_boundaries_tuple)
        mat_domains = [d for d in simulation_domain_object.domains_list if getattr(d, 'domain_name', '') != 'background']
        custom_weights = getattr(s_cfg, 'domain_budget_weights', None) or {}

        slots = []
        for domain in simulation_domain_object.domains_list:
            d_name = getattr(domain, 'domain_name', '')
            key = 'background' if d_name == 'background' else f'domain_{domain.domain_id}'
            mult = float(getattr(domain.training_config, 'sampling_density_multiplier', 1.0))
            base_int = max(0.0, float(domain.training_config.number_of_interior_points) * mult)
            base_surf = 0.0 if d_name == 'background' else max(0.0, float(domain.training_config.number_of_surface_points) * mult)

            if d_name in custom_weights:
                w_dom = float(custom_weights[d_name])
                if d_name == 'background':
                    w_int, w_surf = w_dom, 0.0
                else:
                    ratio_s = base_surf / max(base_int + base_surf, 1e-6) if (base_int + base_surf) > 0 else 0.6
                    w_surf = w_dom * ratio_s
                    w_int = w_dom * (1.0 - ratio_s)
            else:
                w_int, w_surf = base_int, base_surf

            slots.append(("dom_int", key, domain, w_int))
            if d_name != 'background':
                slots.append(("dom_surf", key, domain, w_surf))

        for i in range(len(mat_domains)):
            for j in range(i + 1, len(mat_domains)):
                dom_a, dom_b = mat_domains[i], mat_domains[j]
                test_shared = self.sample_shared_interface_points(dom_a, dom_b, 4)
                if test_shared.shape[0] > 0:
                    pair_key = f"domain_{dom_a.domain_id}_vs_domain_{dom_b.domain_id}"
                    avg_s = 0.5 * (
                        float(dom_a.training_config.number_of_surface_points) * float(getattr(dom_a.training_config, 'sampling_density_multiplier', 1.0))
                        + float(dom_b.training_config.number_of_surface_points) * float(getattr(dom_b.training_config, 'sampling_density_multiplier', 1.0))
                    )
                    slots.append(("shared", pair_key, (dom_a, dom_b), max(0.0, avg_s)))

        boundary_obj = getattr(simulation_domain_object, 'boundary', None)
        enforce_method = getattr(boundary_obj.physics_config, 'enforce_method', 'hard_factor') if boundary_obj else 'hard_factor'
        if enforce_method == 'soft_loss' and boundary_obj is not None:
            w_bc = float(custom_weights.get('boundary', getattr(boundary_obj.training_config, 'number_of_boundary_points', 1000)))
            slots.append(("boundary", "boundary", boundary_obj, max(0.0, w_bc)))

        max_counts = self._allocate_integer_counts([s[3] for s in slots], total_budget)

        state = {
            "total_budget": total_budget,
            "domains": {},
            "shared_interfaces": {},
            "boundary": {
                "max": 0,
                "initial": 0,
                "active": 0,
                "buffer": torch.empty((0, 2), dtype=torch.float32, device=self.device)
            }
        }

        for (slot_type, slot_key, obj, _), max_c in zip(slots, max_counts):
            init_c = min(max_c, int(round(max_c * init_ratio)))
            if slot_type == "dom_int":
                if slot_key not in state["domains"]:
                    state["domains"][slot_key] = {
                        "domain_object": obj,
                        "max_interior": 0,
                        "initial_interior": 0,
                        "active_interior": 0,
                        "interior_buffer": torch.empty((0, 2), dtype=torch.float32, device=self.device),
                        "max_surface": 0,
                        "initial_surface": 0,
                        "active_surface": 0,
                        "surface_buffer": torch.empty((0, 2), dtype=torch.float32, device=self.device)
                    }
                buf = torch.zeros((max_c, 2), dtype=torch.float32, device=self.device)
                if init_c > 0:
                    if getattr(obj, 'domain_name', '') == 'background':
                        init_pts = self.sample_background_interior_points(simulation_domain_object, init_c)
                    else:
                        init_pts = self.sample_domain_interior_points(obj, bb, init_c)
                    buf[:init_c] = init_pts.detach()
                state["domains"][slot_key]["max_interior"] = max_c
                state["domains"][slot_key]["initial_interior"] = init_c
                state["domains"][slot_key]["active_interior"] = init_c
                state["domains"][slot_key]["interior_buffer"] = buf

            elif slot_type == "dom_surf":
                buf = torch.zeros((max_c, 2), dtype=torch.float32, device=self.device)
                if init_c > 0:
                    init_pts = self.sample_domain_outer_surface_points(obj, init_c, jitter=False)
                    buf[:init_c] = init_pts.detach()
                state["domains"][slot_key]["max_surface"] = max_c
                state["domains"][slot_key]["initial_surface"] = init_c
                state["domains"][slot_key]["active_surface"] = init_c
                state["domains"][slot_key]["surface_buffer"] = buf

            elif slot_type == "shared":
                dom_a, dom_b = obj
                buf = torch.zeros((max_c, 2), dtype=torch.float32, device=self.device)
                if init_c > 0:
                    init_pts = self.sample_shared_interface_points(dom_a, dom_b, init_c, jitter=False)
                    buf[:init_c] = init_pts.detach()
                state["shared_interfaces"][slot_key] = {
                    "domain_a": dom_a,
                    "domain_b": dom_b,
                    "key_a": f"domain_{dom_a.domain_id}",
                    "key_b": f"domain_{dom_b.domain_id}",
                    "max": max_c,
                    "initial": init_c,
                    "active": init_c,
                    "buffer": buf
                }

            elif slot_type == "boundary":
                buf = torch.zeros((max_c, 2), dtype=torch.float32, device=self.device)
                if init_c > 0:
                    init_pts = self.sample_outer_boundary_points(simulation_domain_object, override_count=init_c)
                    buf[:init_c] = init_pts.detach()
                state["boundary"]["max"] = max_c
                state["boundary"]["initial"] = init_c
                state["boundary"]["active"] = init_c
                state["boundary"]["buffer"] = buf

        self._budget_state = state
        return self._build_domains_view_from_budget()

    def refresh_base_points(self, simulation_domain_object=None):
        if self._budget_state is None:
            return self.generate_all_domain_points(simulation_domain_object)
        if simulation_domain_object is None:
            simulation_domain_object = self.electro_magnetic_pinn.simulation_domain_engine_instance

        bb = (simulation_domain_object.x_boundaries_tuple, simulation_domain_object.y_boundaries_tuple)
        state = self._budget_state

        for key, entry in state["domains"].items():
            dom = entry["domain_object"]
            n_int = entry["active_interior"]
            if n_int > 0:
                if getattr(dom, 'domain_name', '') == 'background':
                    pts = self.sample_background_interior_points(simulation_domain_object, n_int)
                else:
                    pts = self.sample_domain_interior_points(dom, bb, n_int)
                entry["interior_buffer"][:n_int] = pts.detach()

            n_surf = entry["active_surface"]
            if n_surf > 0:
                s_pts = self.sample_domain_outer_surface_points(dom, n_surf, jitter=True)
                entry["surface_buffer"][:n_surf] = s_pts.detach()

        for pair_key, p_entry in state["shared_interfaces"].items():
            n_if = p_entry["active"]
            if n_if > 0:
                if_pts = self.sample_shared_interface_points(p_entry["domain_a"], p_entry["domain_b"], n_if, jitter=True)
                p_entry["buffer"][:n_if] = if_pts.detach()

        n_bc = state["boundary"]["active"]
        if n_bc > 0:
            bc_pts = self.sample_outer_boundary_points(simulation_domain_object, override_count=n_bc)
            state["boundary"]["buffer"][:n_bc] = bc_pts.detach()

        return self._build_domains_view_from_budget()

    def _multinomial_rad_select(self, candidate_pts, residual_mag, num_select, gamma=1.0, floor_c=0.5):
        n_cand = candidate_pts.shape[0]
        if num_select <= 0 or n_cand == 0:
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)
        if n_cand <= num_select:
            return candidate_pts[:num_select].detach()

        r_pow = torch.pow(torch.clamp(residual_mag.view(-1), min=0.0), gamma)
        r_mean = torch.mean(r_pow)
        if not torch.isfinite(r_mean) or r_mean.item() <= 1e-16:
            weights = torch.ones((n_cand,), dtype=torch.float32, device=self.device)
        else:
            weights = (r_pow / (r_mean + 1e-12)) + floor_c

        weights = torch.clamp(weights, min=1e-8)
        probs = weights / torch.sum(weights)
        chosen_idx = torch.multinomial(probs, num_samples=num_select, replacement=False)
        return candidate_pts[chosen_idx].detach()

    def incremental_rad_step(self, step_points=None):
        if self._budget_state is None:
            return None

        state = self._budget_state
        total_budget = state["total_budget"]
        current_active = self.get_active_total_points()
        remaining_total = total_budget - current_active
        if remaining_total <= 0:
            return self._build_domains_view_from_budget()

        s_cfg = self.electro_magnetic_pinn.sampler_config
        step_m = int(step_points if step_points is not None else getattr(s_cfg, 'incremental_step_points', 1000))
        actual_add = min(step_m, remaining_total)
        if actual_add <= 0:
            return self._build_domains_view_from_budget()

        gamma = float(getattr(s_cfg, 'rad_gamma', 1.0))
        floor_c = float(getattr(s_cfg, 'rad_floor_constant', 0.5))
        cand_mult = max(int(getattr(s_cfg, 'adaptive_candidate_multiplier', 4)), 2)

        pinn = self.electro_magnetic_pinn
        model = pinn.pinn_architecture_instance
        pde_eval = pinn.maxwell_pde_loss_instance
        if_eval = pinn.interface_loss_instance
        sim_domain = pinn.simulation_domain_engine_instance
        bg_domain = sim_domain.background_domain
        bb = (sim_domain.x_boundaries_tuple, sim_domain.y_boundaries_tuple)

        was_training = model.training
        model.eval()

        slots_info = []
        for key, entry in state["domains"].items():
            rem_int = entry["max_interior"] - entry["active_interior"]
            if rem_int > 0:
                slots_info.append(("dom_int", key, rem_int))
            rem_surf = entry["max_surface"] - entry["active_surface"]
            if rem_surf > 0:
                slots_info.append(("dom_surf", key, rem_surf))

        for pair_key, p_entry in state["shared_interfaces"].items():
            rem_if = p_entry["max"] - p_entry["active"]
            if rem_if > 0:
                slots_info.append(("shared", pair_key, rem_if))

        rem_bc = state["boundary"]["max"] - state["boundary"]["active"]
        if rem_bc > 0:
            slots_info.append(("boundary", "boundary", rem_bc))

        if not slots_info:
            if was_training:
                model.train()
            return self._build_domains_view_from_budget()

        slot_mean_res = []
        for slot_type, slot_key, rem_cap in slots_info:
            probe_n = min(max(rem_cap, 64), 512)
            if slot_type == "dom_int":
                entry = state["domains"][slot_key]
                dom = entry["domain_object"]
                net_key = resolve_domain_net_key(dom, model)
                probe_pts = (
                    self.sample_background_interior_points(sim_domain, probe_n)
                    if getattr(dom, 'domain_name', '') == 'background'
                    else self.sample_domain_interior_points(dom, bb, probe_n)
                ).detach().requires_grad_(True)
                Az_s = model.forward_network(net_key, probe_pts)
                nu_s_net = model.forward_nu_network(net_key, probe_pts) if (hasattr(model, 'nu_networks') and net_key in model.nu_networks) else None
                nu_p = dom.evaluate_reluctivity(probe_pts, is_nonlinear=False).to(self.device)
                hx, hy = dom.evaluate_magnetization_vector(probe_pts)
                jz = dom.evaluate_current_density(probe_pts).to(self.device)
                res = pde_eval.compute_linear_pde_residual(probe_pts, Az_s, nu_p, jz, hx.to(self.device), hy.to(self.device), nu_star_net=nu_s_net)
                mean_r = float(torch.mean(torch.abs(res)).detach().item())
                del res, Az_s, probe_pts
                slot_mean_res.append(max(mean_r, 1e-8) * rem_cap)

            elif slot_type == "dom_surf":
                entry = state["domains"][slot_key]
                dom = entry["domain_object"]
                net_key = resolve_domain_net_key(dom, model)
                probe_pts = self.sample_domain_outer_surface_points(dom, probe_n, jitter=True).detach().requires_grad_(True)
                e_az, e_bn, e_ht = if_eval.compute_pointwise_pair_components(net_key, dom, 'background', bg_domain, probe_pts)
                tot_r = torch.sqrt(torch.clamp(e_az + e_bn + e_ht, min=0.0))
                mean_r = float(torch.mean(tot_r).detach().item()) if tot_r.numel() > 0 else 1e-6
                del e_az, e_bn, e_ht, tot_r, probe_pts
                slot_mean_res.append(max(mean_r, 1e-8) * rem_cap)

            elif slot_type == "shared":
                p_entry = state["shared_interfaces"][slot_key]
                probe_pts = self.sample_shared_interface_points(p_entry["domain_a"], p_entry["domain_b"], probe_n, jitter=True).detach().requires_grad_(True)
                e_az, e_bn, e_ht = if_eval.compute_pointwise_pair_components(
                    p_entry["key_a"], p_entry["domain_a"], p_entry["key_b"], p_entry["domain_b"], probe_pts
                )
                tot_r = torch.sqrt(torch.clamp(e_az + e_bn + e_ht, min=0.0))
                mean_r = float(torch.mean(tot_r).detach().item()) if tot_r.numel() > 0 else 1e-6
                del e_az, e_bn, e_ht, tot_r, probe_pts
                slot_mean_res.append(max(mean_r, 1e-8) * rem_cap)

            elif slot_type == "boundary":
                boundary_obj = sim_domain.boundary
                pot_val_star = float(getattr(boundary_obj.physics_config, 'potential_value', 0.0)) / max(sim_domain.A0, 1e-12)
                probe_pts = self.sample_outer_boundary_points(sim_domain, override_count=probe_n)
                with torch.no_grad():
                    Az_bc = model.forward_network('background', probe_pts)
                    mean_r = float(torch.mean(torch.abs(Az_bc - pot_val_star)).item())
                del Az_bc, probe_pts
                slot_mean_res.append(max(mean_r, 1e-8) * rem_cap)

        alloc_counts = self._allocate_integer_counts(slot_mean_res, actual_add)
        leftover = 0
        for idx, ((slot_type, slot_key, rem_cap), k_alloc) in enumerate(zip(slots_info, alloc_counts)):
            if k_alloc > rem_cap:
                leftover += (k_alloc - rem_cap)
                alloc_counts[idx] = rem_cap
        if leftover > 0:
            for idx, ((_, _, rem_cap), k_alloc) in enumerate(zip(slots_info, alloc_counts)):
                space = rem_cap - k_alloc
                if space > 0:
                    take = min(space, leftover)
                    alloc_counts[idx] += take
                    leftover -= take
                    if leftover <= 0:
                        break

        for (slot_type, slot_key, _), k_add in zip(slots_info, alloc_counts):
            if k_add <= 0:
                continue
            n_cand = k_add * cand_mult

            if slot_type == "dom_int":
                entry = state["domains"][slot_key]
                dom = entry["domain_object"]
                net_key = resolve_domain_net_key(dom, model)
                cand_pts = (
                    self.sample_background_interior_points(sim_domain, n_cand)
                    if getattr(dom, 'domain_name', '') == 'background'
                    else self.sample_domain_interior_points(dom, bb, n_cand)
                ).detach().requires_grad_(True)
                Az_s = model.forward_network(net_key, cand_pts)
                nu_s_net = model.forward_nu_network(net_key, cand_pts) if (hasattr(model, 'nu_networks') and net_key in model.nu_networks) else None
                nu_p = dom.evaluate_reluctivity(cand_pts, is_nonlinear=False).to(self.device)
                hx, hy = dom.evaluate_magnetization_vector(cand_pts)
                jz = dom.evaluate_current_density(cand_pts).to(self.device)
                res = pde_eval.compute_linear_pde_residual(cand_pts, Az_s, nu_p, jz, hx.to(self.device), hy.to(self.device), nu_star_net=nu_s_net)
                res_mag = torch.abs(res.detach())
                cand_det = cand_pts.detach()
                del res, Az_s, cand_pts
                selected = self._multinomial_rad_select(cand_det, res_mag, k_add, gamma=gamma, floor_c=floor_c)
                act = entry["active_interior"]
                entry["interior_buffer"][act : act + k_add] = selected
                entry["active_interior"] = act + k_add

            elif slot_type == "dom_surf":
                entry = state["domains"][slot_key]
                dom = entry["domain_object"]
                net_key = resolve_domain_net_key(dom, model)
                cand_pts = self.sample_domain_outer_surface_points(dom, n_cand, jitter=True).detach().requires_grad_(True)
                e_az, e_bn, e_ht = if_eval.compute_pointwise_pair_components(net_key, dom, 'background', bg_domain, cand_pts)
                res_mag = torch.sqrt(torch.clamp((e_az + e_bn + e_ht).detach(), min=0.0))
                cand_det = cand_pts.detach()
                del e_az, e_bn, e_ht, cand_pts
                selected = self._multinomial_rad_select(cand_det, res_mag, k_add, gamma=gamma, floor_c=floor_c)
                act = entry["active_surface"]
                entry["surface_buffer"][act : act + k_add] = selected
                entry["active_surface"] = act + k_add

            elif slot_type == "shared":
                p_entry = state["shared_interfaces"][slot_key]
                cand_pts = self.sample_shared_interface_points(p_entry["domain_a"], p_entry["domain_b"], n_cand, jitter=True).detach().requires_grad_(True)
                e_az, e_bn, e_ht = if_eval.compute_pointwise_pair_components(
                    p_entry["key_a"], p_entry["domain_a"], p_entry["key_b"], p_entry["domain_b"], cand_pts
                )
                res_mag = torch.sqrt(torch.clamp((e_az + e_bn + e_ht).detach(), min=0.0))
                cand_det = cand_pts.detach()
                del e_az, e_bn, e_ht, cand_pts
                selected = self._multinomial_rad_select(cand_det, res_mag, k_add, gamma=gamma, floor_c=floor_c)
                act = p_entry["active"]
                p_entry["buffer"][act : act + k_add] = selected
                p_entry["active"] = act + k_add

            elif slot_type == "boundary":
                boundary_obj = sim_domain.boundary
                pot_val_star = float(getattr(boundary_obj.physics_config, 'potential_value', 0.0)) / max(sim_domain.A0, 1e-12)
                cand_pts = self.sample_outer_boundary_points(sim_domain, override_count=n_cand)
                with torch.no_grad():
                    Az_bc = model.forward_network('background', cand_pts)
                    res_mag = torch.abs(Az_bc - pot_val_star)
                cand_det = cand_pts.detach()
                del Az_bc, cand_pts
                selected = self._multinomial_rad_select(cand_det, res_mag, k_add, gamma=gamma, floor_c=floor_c)
                act = state["boundary"]["active"]
                state["boundary"]["buffer"][act : act + k_add] = selected
                state["boundary"]["active"] = act + k_add

        if was_training:
            model.train()

        return self._build_domains_view_from_budget()

    def generate_all_domain_points(self, simulation_domain_object=None):
        if simulation_domain_object is None:
            simulation_domain_object = self.electro_magnetic_pinn.simulation_domain_engine_instance

        s_cfg = getattr(self.electro_magnetic_pinn, 'sampler_config', None) if self.electro_magnetic_pinn else None
        if s_cfg is not None and getattr(s_cfg, 'enable_budget_incremental_sampling', False):
            if self._budget_state is None:
                return self._init_budget_incremental_sampling(simulation_domain_object)
            return self.refresh_base_points(simulation_domain_object)

        domains_data = {
            "domains": {},
            "shared_interfaces": {},
            "boundary_points": self.sample_outer_boundary_points(simulation_domain_object)
        }
        bb = (simulation_domain_object.x_boundaries_tuple, simulation_domain_object.y_boundaries_tuple)
        mat_domains = [d for d in simulation_domain_object.domains_list if getattr(d, 'domain_name', '') != 'background']

        for domain in simulation_domain_object.domains_list:
            mult = float(getattr(domain.training_config, 'sampling_density_multiplier', 1.0))
            base_interior = int(domain.training_config.number_of_interior_points)
            base_surface = int(domain.training_config.number_of_surface_points)

            actual_interior = int(round(base_interior * mult)) if base_interior > 0 else 0
            actual_surface = int(round(base_surface * mult)) if base_surface > 0 else 0

            if getattr(domain, 'domain_name', '') == 'background':
                interior_pts = self.sample_background_interior_points(simulation_domain_object, actual_interior)
                outer_pts = torch.empty((0, 2), dtype=torch.float32, device=self.device)
            else:
                interior_pts = self.sample_domain_interior_points(domain, bb, actual_interior)
                outer_pts = self.sample_domain_outer_surface_points(domain, actual_surface)

            key = 'background' if getattr(domain, 'domain_name', '') == 'background' else f'domain_{domain.domain_id}'
            domains_data["domains"][key] = {
                "domain_object": domain,
                "interior_points": interior_pts.detach().clone().requires_grad_(True),
                "outer_surface_points": outer_pts.detach().clone().requires_grad_(True),
                "surface_points": outer_pts.detach().clone().requires_grad_(True)
            }

        for i in range(len(mat_domains)):
            for j in range(i + 1, len(mat_domains)):
                dom_a, dom_b = mat_domains[i], mat_domains[j]
                avg_surf_pts = int(round(0.5 * (dom_a.training_config.number_of_surface_points + dom_b.training_config.number_of_surface_points)))
                mult = 0.5 * (float(getattr(dom_a.training_config, 'sampling_density_multiplier', 1.0)) + float(getattr(dom_b.training_config, 'sampling_density_multiplier', 1.0)))
                actual_pts = int(round(avg_surf_pts * mult))

                shared_pts = self.sample_shared_interface_points(dom_a, dom_b, actual_pts)
                if shared_pts.shape[0] > 0:
                    pair_key = f"domain_{dom_a.domain_id}_vs_domain_{dom_b.domain_id}"
                    domains_data["shared_interfaces"][pair_key] = {
                        "domain_a": dom_a,
                        "domain_b": dom_b,
                        "key_a": f"domain_{dom_a.domain_id}",
                        "key_b": f"domain_{dom_b.domain_id}",
                        "interface_points": shared_pts.detach().clone().requires_grad_(True)
                    }

        return domains_data

    def get_training_points_count(self, domains_data=None):
        from physics_domain.get_training_points_count import get_training_points_count
        return get_training_points_count(self, domains_data=domains_data)