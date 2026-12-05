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

    def sample_subsegments_points(self, sub_starts, sub_ends, number_of_points):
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
            u_base = (np.arange(c, dtype=np.float32) + 0.5) / float(c)
            t_local = (0.02 + 0.96 * u_base)[:, None]
            seg_pts = sub_starts[idx:idx+1, :] + t_local * sub_vecs[idx:idx+1, :]
            pts_list.append(seg_pts)

        pts_sampled = np.vstack(pts_list) if pts_list else np.empty((0, 2), dtype=np.float32)
        return torch.tensor(pts_sampled, dtype=torch.float32, device=self.device)

    def sample_domain_outer_surface_points(self, domain_object, number_of_points):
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
        return self.sample_subsegments_points(outer_starts, outer_ends, number_of_points)

    def sample_shared_interface_points(self, domain_a, domain_b, number_of_points):
        sub_starts, sub_ends = self._build_split_subsegments(domain_a)
        if sub_starts.shape[0] == 0:
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)

        mids = 0.5 * (sub_starts + sub_ends)
        mids_tensor = torch.tensor(mids, dtype=torch.float32, device=self.device)
        sdf_b = domain_b.compute_signed_distance_field(mids_tensor).view(-1).cpu().numpy()

        is_shared = np.abs(sdf_b) <= 1e-4
        shared_starts = sub_starts[is_shared]
        shared_ends = sub_ends[is_shared]
        return self.sample_subsegments_points(shared_starts, shared_ends, number_of_points)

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

    def sample_outer_boundary_points(self, simulation_domain_object):
        boundary_obj = getattr(simulation_domain_object, 'boundary', None)
        if boundary_obj is None:
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)

        enforce_method = getattr(boundary_obj.physics_config, 'enforce_method', 'hard_factor')
        if enforce_method != 'soft_loss':
            return torch.empty((0, 2), dtype=torch.float32, device=self.device)

        return boundary_obj.sample_boundary_points(device=self.device)

    def generate_all_domain_points(self, simulation_domain_object=None):
        if simulation_domain_object is None:
            simulation_domain_object = self.electro_magnetic_pinn.simulation_domain_engine_instance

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

    def refine_collocation_points(self, domains_data):
        pinn = self.electro_magnetic_pinn
        if pinn is None:
            return domains_data, 0

        s_cfg = getattr(pinn, 'sampler_config', None)
        if not bool(getattr(s_cfg, 'enable_adaptive_refinement', False)):
            return domains_data, 0

        model = getattr(pinn, 'pinn_architecture_instance', None)
        pde_evaluator = getattr(pinn, 'maxwell_pde_loss_instance', None)
        sim_domain = getattr(pinn, 'simulation_domain_engine_instance', None)
        if model is None or pde_evaluator is None or sim_domain is None:
            return domains_data, 0

        domains_dict = domains_data.get("domains", {})
        if not domains_dict:
            return domains_data, 0

        current_total = sum(
            int(d["interior_points"].shape[0])
            for d in domains_dict.values()
            if d.get("interior_points") is not None
        )
        max_total = int(getattr(s_cfg, 'adaptive_max_total_points', 30000))
        remaining_budget = max_total - current_total
        if remaining_budget <= 0:
            return domains_data, 0

        points_per_step = int(getattr(s_cfg, 'adaptive_points_per_step', 500))
        target_add = min(points_per_step, remaining_budget)
        if target_add <= 0:
            return domains_data, 0

        num_candidates = max(int(getattr(s_cfg, 'adaptive_candidate_points', 10000)), target_add * 2)
        error_exponent = float(getattr(s_cfg, 'adaptive_error_exponent', 1.0))

        x_min, x_max = sim_domain.x_boundaries_tuple
        y_min, y_max = sim_domain.y_boundaries_tuple
        if x_max <= x_min or y_max <= y_min:
            return domains_data, 0

        device = next(model.parameters()).device
        cand_pts = self._draw_sobol_box(num_candidates, x_min, x_max, y_min, y_max).to(device)
        phys_props = sim_domain.evaluate_global_physical_properties(cand_pts)
        mat_id = phys_props["material_classification"].view(-1)

        was_training = model.training
        model.eval()

        candidate_pts_list = []
        candidate_scores_list = []
        candidate_dom_keys = []

        for key, data in domains_dict.items():
            domain = data["domain_object"]
            net_key = resolve_domain_net_key(domain, model)
            mask = (mat_id == float(domain.domain_id))
            if not mask.any():
                continue

            sub_pts = cand_pts[mask]
            if getattr(domain, 'domain_name', '') == 'background':
                sdf_vals = sim_domain.compute_global_signed_distance_field(sub_pts).view(-1)
                strict_mask = sdf_vals > 1e-6
            else:
                sdf_vals = domain.compute_signed_distance_field(sub_pts).view(-1)
                strict_mask = sdf_vals < -1e-6

            if not strict_mask.any():
                continue

            valid_pts = sub_pts[strict_mask].detach().clone().requires_grad_(True)
            A_z_star = model.forward_network(net_key, valid_pts)

            if hasattr(model, 'nu_networks') and net_key in model.nu_networks:
                nu_star_net = model.forward_nu_network(net_key, valid_pts)
            else:
                nu_star_net = None

            nu_phys = domain.evaluate_reluctivity(valid_pts, is_nonlinear=False).to(device)
            hx, hy = domain.evaluate_magnetization_vector(valid_pts)
            hx, hy = hx.to(device), hy.to(device)
            jz = domain.evaluate_current_density(valid_pts).to(device)

            res_pde = pde_evaluator.compute_linear_pde_residual(
                xy=valid_pts,
                A_z_star=A_z_star,
                nu_phys=nu_phys,
                J_z=jz,
                H_cx=hx,
                H_cy=hy,
                nu_star_net=nu_star_net,
                domain=domain
            )
            fading_w = pde_evaluator.compute_fading_weight(domain, valid_pts)
            w_pde = float(getattr(domain.training_config, 'pde_weight', 1.0))

            scores = (
                torch.abs(res_pde.detach())
                * torch.sqrt(torch.clamp(fading_w.detach(), min=0.0))
                * w_pde
            ).view(-1)

            finite_mask = torch.isfinite(scores)
            if finite_mask.any():
                valid_pts_clean = valid_pts.detach()[finite_mask]
                scores_clean = scores[finite_mask]
                candidate_pts_list.append(valid_pts_clean)
                candidate_scores_list.append(scores_clean)
                candidate_dom_keys.extend([key] * int(scores_clean.shape[0]))

        if was_training:
            model.train()

        if not candidate_pts_list:
            return domains_data, 0

        all_cand_pts = torch.cat(candidate_pts_list, dim=0)
        all_scores = torch.cat(candidate_scores_list, dim=0)
        total_candidates = int(all_scores.shape[0])
        actual_add = min(target_add, total_candidates)

        if actual_add <= 0:
            return domains_data, 0

        score_sum = float(torch.sum(all_scores).item())
        if error_exponent <= 0.0 or score_sum <= 1e-12:
            _, selected_indices = torch.topk(all_scores, k=actual_add, largest=True)
        else:
            weights = torch.pow(torch.clamp(all_scores, min=1e-12), error_exponent)
            weight_sum = torch.sum(weights)
            if not torch.isfinite(weight_sum) or float(weight_sum.item()) <= 0.0:
                _, selected_indices = torch.topk(all_scores, k=actual_add, largest=True)
            else:
                probs = weights / weight_sum
                selected_indices = torch.multinomial(probs, num_samples=actual_add, replacement=False)

        selected_indices_list = selected_indices.tolist()
        grouped_new_indices = {}
        for idx in selected_indices_list:
            dom_key = candidate_dom_keys[idx]
            grouped_new_indices.setdefault(dom_key, []).append(idx)

        for dom_key, idx_list in grouped_new_indices.items():
            idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=device)
            new_dom_pts = all_cand_pts[idx_tensor].to(device=self.device)
            old_dom_pts = domains_dict[dom_key]["interior_points"].detach().to(device=self.device)
            merged_pts = torch.cat([old_dom_pts, new_dom_pts], dim=0).detach().clone().requires_grad_(True)
            domains_dict[dom_key]["interior_points"] = merged_pts

        return domains_data, actual_add

    def get_training_points_count(self, domains_data=None):
        from physics_domain.get_training_points_count import get_training_points_count
        return get_training_points_count(self, domains_data=domains_data)