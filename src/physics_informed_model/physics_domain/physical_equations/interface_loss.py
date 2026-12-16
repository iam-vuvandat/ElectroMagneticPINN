import torch
from training_engine.resolve_domain_net_key import resolve_domain_net_key


class InterfaceLoss:
    def __init__(self, electro_magnetic_pinn=None, L0=0.1, H0=800000.0, nu0=795774.715459):
        self.electro_magnetic_pinn = electro_magnetic_pinn
        self._L0 = L0
        self._H0 = H0
        self._nu0 = nu0
        self._cached_all_verts = None
        self.alm_state = {}
        self.prev_alm_rms = {}

    @property
    def L0(self):
        if self.electro_magnetic_pinn is not None:
            return self.electro_magnetic_pinn.simulation_domain_engine_instance.L0
        return self._L0

    @property
    def H0(self):
        if self.electro_magnetic_pinn is not None:
            return self.electro_magnetic_pinn.simulation_domain_engine_instance.H0
        return self._H0

    @property
    def nu0(self):
        if self.electro_magnetic_pinn is not None:
            return self.electro_magnetic_pinn.simulation_domain_engine_instance.nu0
        return self._nu0

    def reset_alm_state(self):
        self.alm_state.clear()
        self.prev_alm_rms.clear()

    def _get_alm_hyperparams(self):
        t_cfg = getattr(self.electro_magnetic_pinn, 'training_config', None)
        rho_init = float(getattr(t_cfg, 'alm_rho_init', 2.0))
        rho_max = float(getattr(t_cfg, 'alm_rho_max', 100.0))
        rho_growth = float(getattr(t_cfg, 'alm_rho_growth', 1.5))
        decay_tol = float(getattr(t_cfg, 'alm_residual_decay_tol', 0.75))
        omega = float(getattr(t_cfg, 'alm_omega', 0.8))
        return rho_init, rho_max, rho_growth, decay_tol, omega

    def _get_or_init_pair_alm_state(self, pair_key, pts):
        rho_init, _, _, _, _ = self._get_alm_hyperparams()
        n_pts = int(pts.shape[0])
        pts_ptr = int(pts.data_ptr())
        state = self.alm_state.get(pair_key)

        if state is None:
            state = {
                "pts_ptr": pts_ptr,
                "num_pts": n_pts,
                "lambda_az": torch.zeros((n_pts, 1), device=pts.device, dtype=pts.dtype),
                "lambda_bn": torch.zeros((n_pts, 1), device=pts.device, dtype=pts.dtype),
                "lambda_ht": torch.zeros((n_pts, 1), device=pts.device, dtype=pts.dtype),
                "rho_az": rho_init,
                "rho_bn": rho_init,
                "rho_ht": rho_init,
            }
            self.alm_state[pair_key] = state
            return state

        if state["pts_ptr"] != pts_ptr or state["num_pts"] != n_pts or state["lambda_az"].device != pts.device:
            state["pts_ptr"] = pts_ptr
            state["num_pts"] = n_pts
            state["lambda_az"] = torch.zeros((n_pts, 1), device=pts.device, dtype=pts.dtype)
            state["lambda_bn"] = torch.zeros((n_pts, 1), device=pts.device, dtype=pts.dtype)
            state["lambda_ht"] = torch.zeros((n_pts, 1), device=pts.device, dtype=pts.dtype)

        return state

    def _get_all_material_vertices(self, device, dtype):
        if self._cached_all_verts is not None and self._cached_all_verts.device == device and self._cached_all_verts.dtype == dtype:
            return self._cached_all_verts

        if self.electro_magnetic_pinn is None:
            return None

        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        mat_verts = []
        for d in sim_domain.domains_list:
            if getattr(d, 'domain_name', '') != 'background':
                verts = getattr(d, 'all_vertices_tensor', None)
                if verts is None:
                    verts = d.outline_tensor
                if verts is not None:
                    mat_verts.append(verts.to(device=device, dtype=dtype))
        if not mat_verts:
            return None

        self._cached_all_verts = torch.cat(mat_verts, dim=0).detach()
        return self._cached_all_verts

    @torch.no_grad()
    def _compute_normals_and_tangents_from_outline(self, domain, surf_pts):
        pts_det = surf_pts.detach()
        start_pts = domain.precomputed_edge_starts.to(device=pts_det.device, dtype=pts_det.dtype)
        edge_vecs = domain.precomputed_edge_vecs.to(device=pts_det.device, dtype=pts_det.dtype)
        edge_lens = domain.precomputed_edge_lens.to(device=pts_det.device, dtype=pts_det.dtype)
        unit_tangents = domain.precomputed_unit_tangents.to(device=pts_det.device, dtype=pts_det.dtype)
        unit_normals = domain.precomputed_unit_normals.to(device=pts_det.device, dtype=pts_det.dtype)

        pt_to_start = pts_det.unsqueeze(1) - start_pts.unsqueeze(0)
        denom = (edge_lens.squeeze(1) ** 2 + 1e-12).unsqueeze(0)
        proj = torch.clamp(torch.sum(pt_to_start * edge_vecs.unsqueeze(0), dim=2) / denom, 0.0, 1.0)
        closest = start_pts.unsqueeze(0) + proj.unsqueeze(-1) * edge_vecs.unsqueeze(0)
        dist_sq = torch.sum((pts_det.unsqueeze(1) - closest) ** 2, dim=2)
        edge_idx = torch.argmin(dist_sq, dim=1)

        t_edge = torch.gather(proj, 1, edge_idx.unsqueeze(1))
        corner_w = torch.tanh(12.0 * t_edge) * torch.tanh(12.0 * (1.0 - t_edge))

        all_verts = self._get_all_material_vertices(pts_det.device, pts_det.dtype)
        if all_verts is not None:
            v_dists = torch.cdist(pts_det, all_verts, p=2.0)
            min_v_dist, _ = torch.min(v_dists, dim=1, keepdim=True)
            vertex_w = torch.tanh(25.0 * (min_v_dist / self.L0)) ** 2
            corner_w = corner_w * vertex_w

        nx = unit_normals[edge_idx, 0:1]
        ny = unit_normals[edge_idx, 1:2]
        tx = unit_tangents[edge_idx, 0:1]
        ty = unit_tangents[edge_idx, 1:2]
        return nx, ny, tx, ty, corner_w

    @torch.no_grad()
    def precompute_pair_geometry(self, domain_a, domain_b, pts):
        nx, ny, tx, ty, corner_w = self._compute_normals_and_tangents_from_outline(domain_a, pts)
        if domain_b is not None and getattr(domain_b, 'domain_name', '') != 'background':
            _, _, _, _, corner_w_b = self._compute_normals_and_tangents_from_outline(domain_b, pts)
            corner_w = torch.minimum(corner_w, corner_w_b)

        hx_a, hy_a = domain_a.evaluate_magnetization_vector(pts)
        hx_a_star = (hx_a / self.H0).detach()
        hy_a_star = (hy_a / self.H0).detach()

        if domain_b is not None and getattr(domain_b, 'domain_name', '') != 'background':
            hx_b, hy_b = domain_b.evaluate_magnetization_vector(pts)
            hx_b_star = (hx_b / self.H0).detach()
            hy_b_star = (hy_b / self.H0).detach()
        else:
            hx_b_star = torch.zeros_like(hx_a_star)
            hy_b_star = torch.zeros_like(hy_a_star)

        return nx, ny, tx, ty, corner_w, hx_a_star, hy_a_star, hx_b_star, hy_b_star

    def _compute_signed_pair_residuals(self, key_a, domain_a, key_b, domain_b, pts, precomputed_geom=None, create_graph=True):
        if pts.shape[0] == 0:
            empty = torch.empty((0, 1), device=pts.device, dtype=pts.dtype)
            return empty, empty, empty

        model = self.electro_magnetic_pinn.pinn_architecture_instance
        if precomputed_geom is not None:
            nx, ny, tx, ty, corner_w, hx_a_star, hy_a_star, hx_b_star, hy_b_star = precomputed_geom
        else:
            nx, ny, tx, ty, corner_w, hx_a_star, hy_a_star, hx_b_star, hy_b_star = self.precompute_pair_geometry(
                domain_a, domain_b, pts
            )

        Az_a = model.forward_network(key_a, pts)
        Az_b = model.forward_network(key_b, pts)

        r_az = Az_a - Az_b

        grad_a = torch.autograd.grad(
            outputs=Az_a,
            inputs=pts,
            grad_outputs=torch.ones_like(Az_a),
            create_graph=create_graph
        )[0]

        grad_b = torch.autograd.grad(
            outputs=Az_b,
            inputs=pts,
            grad_outputs=torch.ones_like(Az_b),
            create_graph=create_graph
        )[0]

        Bx_a_star = grad_a[:, 1:2] * self.L0
        By_a_star = -grad_a[:, 0:1] * self.L0
        Bx_b_star = grad_b[:, 1:2] * self.L0
        By_b_star = -grad_b[:, 0:1] * self.L0

        Bn_a_star = Bx_a_star * nx + By_a_star * ny
        Bn_b_star = Bx_b_star * nx + By_b_star * ny

        sqrt_cw = torch.sqrt(torch.clamp(corner_w, min=0.0))
        r_bn = sqrt_cw * (Bn_a_star - Bn_b_star)

        if hasattr(model, 'nu_networks') and key_a in model.nu_networks:
            nu_a_star = model.forward_nu_network(key_a, pts)
        else:
            B_mag_a_phys = torch.sqrt(Bx_a_star ** 2 + By_a_star ** 2 + 1e-12) * (self.H0 / self.nu0)
            nu_a_star = domain_a.evaluate_reluctivity(pts, B_magnitude_tensor=B_mag_a_phys, is_nonlinear=None) / self.nu0

        if domain_b is not None and getattr(domain_b, 'domain_name', '') != 'background':
            if hasattr(model, 'nu_networks') and key_b in model.nu_networks:
                nu_b_star = model.forward_nu_network(key_b, pts)
            else:
                B_mag_b_phys = torch.sqrt(Bx_b_star ** 2 + By_b_star ** 2 + 1e-12) * (self.H0 / self.nu0)
                nu_b_star = domain_b.evaluate_reluctivity(pts, B_magnitude_tensor=B_mag_b_phys, is_nonlinear=None) / self.nu0
        else:
            nu_b_star = torch.ones_like(nu_a_star)

        Hx_a_star = nu_a_star * Bx_a_star - hx_a_star
        Hy_a_star = nu_a_star * By_a_star - hy_a_star
        Hx_b_star = nu_b_star * Bx_b_star - hx_b_star
        Hy_b_star = nu_b_star * By_b_star - hy_b_star

        Ht_a_star = Hx_a_star * tx + Hy_a_star * ty
        Ht_b_star = Hx_b_star * tx + Hy_b_star * ty

        r_ht = sqrt_cw * (Ht_a_star - Ht_b_star)

        return r_az, r_bn, r_ht

    def compute_pointwise_pair_components(self, key_a, domain_a, key_b, domain_b, pts, precomputed_geom=None):
        if pts.shape[0] == 0:
            empty = torch.empty((0, 1), device=pts.device, dtype=pts.dtype)
            return empty, empty, empty

        r_az, r_bn, r_ht = self._compute_signed_pair_residuals(
            key_a, domain_a, key_b, domain_b, pts, precomputed_geom=precomputed_geom, create_graph=True
        )
        return r_az ** 2, r_bn ** 2, r_ht ** 2

    def _get_pair_weights(self, domain_a, domain_b):
        if domain_b is not None and getattr(domain_b, 'domain_name', '') != 'background':
            w_az = 0.5 * (
                float(getattr(domain_a.training_config, 'interface_potential_weight', 1.0))
                + float(getattr(domain_b.training_config, 'interface_potential_weight', 1.0))
            )
            w_bn = 0.5 * (
                float(getattr(domain_a.training_config, 'interface_bn_weight', 1.0))
                + float(getattr(domain_b.training_config, 'interface_bn_weight', 1.0))
            )
            w_ht = 0.5 * (
                float(getattr(domain_a.training_config, 'interface_ht_weight', 1.0))
                + float(getattr(domain_b.training_config, 'interface_ht_weight', 1.0))
            )
        else:
            w_az = float(getattr(domain_a.training_config, 'interface_potential_weight', 1.0))
            w_bn = float(getattr(domain_a.training_config, 'interface_bn_weight', 1.0))
            w_ht = float(getattr(domain_a.training_config, 'interface_ht_weight', 1.0))
        return w_az, w_bn, w_ht

    def _compute_pair_components(self, key_a, domain_a, key_b, domain_b, pts, precomputed_geom=None):
        if pts.shape[0] == 0:
            zero = torch.tensor(0.0, device=pts.device)
            return zero, zero, zero, zero

        err_val, err_Bn, err_Ht = self.compute_pointwise_pair_components(
            key_a, domain_a, key_b, domain_b, pts, precomputed_geom=precomputed_geom
        )

        loss_val = torch.mean(err_val)
        loss_Bn = torch.mean(err_Bn)
        loss_Ht = torch.mean(err_Ht)

        w_az, w_bn, w_ht = self._get_pair_weights(domain_a, domain_b)
        weighted_interface = w_az * loss_val + w_bn * loss_Bn + w_ht * loss_Ht
        return weighted_interface, loss_val, loss_Bn, loss_Ht

    def _compute_alm_pair_components(self, pair_key, key_a, domain_a, key_b, domain_b, pts, precomputed_geom=None):
        if pts.shape[0] == 0:
            zero = torch.tensor(0.0, device=pts.device)
            return zero, zero, zero, zero, zero

        state = self._get_or_init_pair_alm_state(pair_key, pts)
        r_az, r_bn, r_ht = self._compute_signed_pair_residuals(
            key_a, domain_a, key_b, domain_b, pts, precomputed_geom=precomputed_geom, create_graph=True
        )

        lam_az = state["lambda_az"]
        lam_bn = state["lambda_bn"]
        lam_ht = state["lambda_ht"]
        rho_az = state["rho_az"]
        rho_bn = state["rho_bn"]
        rho_ht = state["rho_ht"]

        alm_az = torch.mean(lam_az * r_az + 0.5 * rho_az * (r_az ** 2))
        alm_bn = torch.mean(lam_bn * r_bn + 0.5 * rho_bn * (r_bn ** 2))
        alm_ht = torch.mean(lam_ht * r_ht + 0.5 * rho_ht * (r_ht ** 2))

        mse_az = torch.mean(r_az.detach() ** 2)
        mse_bn = torch.mean(r_bn.detach() ** 2)
        mse_ht = torch.mean(r_ht.detach() ** 2)

        w_az, w_bn, w_ht = self._get_pair_weights(domain_a, domain_b)
        weighted_alm = w_az * alm_az + w_bn * alm_bn + w_ht * alm_ht
        weighted_mse = w_az * mse_az + w_bn * mse_bn + w_ht * mse_ht
        return weighted_alm, weighted_mse, mse_az, mse_bn, mse_ht

    def update_lagrange_multipliers(self, domains_data, omega=None, rho_max=None, rho_growth=None, decay_tol=None):
        if self.electro_magnetic_pinn is None:
            return {"rms_az": 0.0, "rms_bn": 0.0, "rms_ht": 0.0, "rho_az": 0.0, "rho_bn": 0.0, "rho_ht": 0.0}

        _, cfg_rho_max, cfg_rho_growth, cfg_decay_tol, cfg_omega = self._get_alm_hyperparams()
        omega = float(omega) if omega is not None else cfg_omega
        rho_max = float(rho_max) if rho_max is not None else cfg_rho_max
        rho_growth = float(rho_growth) if rho_growth is not None else cfg_rho_growth
        decay_tol = float(decay_tol) if decay_tol is not None else cfg_decay_tol

        model = self.electro_magnetic_pinn.pinn_architecture_instance
        device = next(model.parameters()).device
        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        bg_domain = sim_domain.background_domain
        domains_dict = domains_data.get("domains", domains_data)
        shared_dict = domains_data.get("shared_interfaces", {})

        sq_az_list = []
        sq_bn_list = []
        sq_ht_list = []
        pair_updates = []

        for key, data in domains_dict.items():
            domain = data["domain_object"]
            net_key = data.get("_cached_net_key")
            if net_key is None:
                net_key = resolve_domain_net_key(domain, model)
                data["_cached_net_key"] = net_key

            outer_pts = data.get("outer_surface_points", data.get("surface_points"))
            if outer_pts is not None and outer_pts.shape[0] > 0 and net_key != 'background':
                pts_req = outer_pts.to(device).detach().clone().requires_grad_(True)
                precomputed_geom = data.get("_cached_outer_geom")
                if precomputed_geom is None:
                    precomputed_geom = self.precompute_pair_geometry(domain, bg_domain, outer_pts.to(device))
                    data["_cached_outer_geom"] = precomputed_geom

                r_az, r_bn, r_ht = self._compute_signed_pair_residuals(
                    key_a=net_key, domain_a=domain, key_b='background', domain_b=bg_domain,
                    pts=pts_req, precomputed_geom=precomputed_geom, create_graph=False
                )
                pair_key = f"outer_{net_key}"
                state = self._get_or_init_pair_alm_state(pair_key, outer_pts.to(device))
                pair_updates.append((pair_key, state, r_az.detach(), r_bn.detach(), r_ht.detach()))
                sq_az_list.append(r_az.detach() ** 2)
                sq_bn_list.append(r_bn.detach() ** 2)
                sq_ht_list.append(r_ht.detach() ** 2)

        for pair_key, pair_data in shared_dict.items():
            s_pts = pair_data.get("interface_points")
            if s_pts is not None and s_pts.shape[0] > 0:
                pts_req = s_pts.to(device).detach().clone().requires_grad_(True)
                precomputed_geom = pair_data.get("_cached_if_geom")
                if precomputed_geom is None:
                    precomputed_geom = self.precompute_pair_geometry(
                        pair_data["domain_a"], pair_data["domain_b"], s_pts.to(device)
                    )
                    pair_data["_cached_if_geom"] = precomputed_geom

                r_az, r_bn, r_ht = self._compute_signed_pair_residuals(
                    key_a=pair_data["key_a"], domain_a=pair_data["domain_a"],
                    key_b=pair_data["key_b"], domain_b=pair_data["domain_b"],
                    pts=pts_req, precomputed_geom=precomputed_geom, create_graph=False
                )
                state = self._get_or_init_pair_alm_state(pair_key, s_pts.to(device))
                pair_updates.append((pair_key, state, r_az.detach(), r_bn.detach(), r_ht.detach()))
                sq_az_list.append(r_az.detach() ** 2)
                sq_bn_list.append(r_bn.detach() ** 2)
                sq_ht_list.append(r_ht.detach() ** 2)

        max_rho_az = 0.0
        max_rho_bn = 0.0
        max_rho_ht = 0.0

        with torch.no_grad():
            for pair_key, state, r_az_det, r_bn_det, r_ht_det in pair_updates:
                state["lambda_az"] = state["lambda_az"] + omega * state["rho_az"] * r_az_det
                state["lambda_bn"] = state["lambda_bn"] + omega * state["rho_bn"] * r_bn_det
                state["lambda_ht"] = state["lambda_ht"] + omega * state["rho_ht"] * r_ht_det

                rms_p_az = float(torch.sqrt(torch.mean(r_az_det ** 2)).item())
                rms_p_bn = float(torch.sqrt(torch.mean(r_bn_det ** 2)).item())
                rms_p_ht = float(torch.sqrt(torch.mean(r_ht_det ** 2)).item())

                prev_p = self.prev_alm_rms.get(pair_key)
                if prev_p is not None:
                    if rms_p_az > decay_tol * prev_p[0] and rms_p_az > 1e-6:
                        state["rho_az"] = min(state["rho_az"] * rho_growth, rho_max)
                    if rms_p_bn > decay_tol * prev_p[1] and rms_p_bn > 1e-6:
                        state["rho_bn"] = min(state["rho_bn"] * rho_growth, rho_max)
                    if rms_p_ht > decay_tol * prev_p[2] and rms_p_ht > 1e-6:
                        state["rho_ht"] = min(state["rho_ht"] * rho_growth, rho_max)

                self.prev_alm_rms[pair_key] = (rms_p_az, rms_p_bn, rms_p_ht)
                max_rho_az = max(max_rho_az, float(state["rho_az"]))
                max_rho_bn = max(max_rho_bn, float(state["rho_bn"]))
                max_rho_ht = max(max_rho_ht, float(state["rho_ht"]))

        rms_az = float(torch.sqrt(torch.mean(torch.cat(sq_az_list, dim=0))).item()) if sq_az_list else 0.0
        rms_bn = float(torch.sqrt(torch.mean(torch.cat(sq_bn_list, dim=0))).item()) if sq_bn_list else 0.0
        rms_ht = float(torch.sqrt(torch.mean(torch.cat(sq_ht_list, dim=0))).item()) if sq_ht_list else 0.0

        return {
            "rms_az": rms_az,
            "rms_bn": rms_bn,
            "rms_ht": rms_ht,
            "rho_az": max_rho_az,
            "rho_bn": max_rho_bn,
            "rho_ht": max_rho_ht
        }

    def state_dict(self):
        serialized = {}
        for pk, st in self.alm_state.items():
            serialized[pk] = {
                "num_pts": int(st["num_pts"]),
                "lambda_az": st["lambda_az"].detach().cpu(),
                "lambda_bn": st["lambda_bn"].detach().cpu(),
                "lambda_ht": st["lambda_ht"].detach().cpu(),
                "rho_az": float(st["rho_az"]),
                "rho_bn": float(st["rho_bn"]),
                "rho_ht": float(st["rho_ht"]),
            }
        return {
            "alm_state": serialized,
            "prev_alm_rms": {k: tuple(v) for k, v in self.prev_alm_rms.items()}
        }

    def load_state_dict(self, state):
        if not state:
            return
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        if self.electro_magnetic_pinn is not None and getattr(self.electro_magnetic_pinn, 'pinn_architecture_instance', None) is not None:
            device = next(self.electro_magnetic_pinn.pinn_architecture_instance.parameters()).device

        self.alm_state.clear()
        for pk, st in state.get("alm_state", {}).items():
            self.alm_state[pk] = {
                "pts_ptr": 0,
                "num_pts": int(st.get("num_pts", 0)),
                "lambda_az": st["lambda_az"].to(device),
                "lambda_bn": st["lambda_bn"].to(device),
                "lambda_ht": st["lambda_ht"].to(device),
                "rho_az": float(st.get("rho_az", 2.0)),
                "rho_bn": float(st.get("rho_bn", 2.0)),
                "rho_ht": float(st.get("rho_ht", 2.0)),
            }
        self.prev_alm_rms = {k: tuple(v) for k, v in state.get("prev_alm_rms", {}).items()}
