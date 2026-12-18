import torch


class InterfaceLoss:
    def __init__(self, electro_magnetic_pinn=None, L0=0.1, H0=800000.0, nu0=795774.715459):
        self.electro_magnetic_pinn = electro_magnetic_pinn
        self._L0 = L0
        self._H0 = H0
        self._nu0 = nu0
        self._cached_all_verts = None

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
        local_edge_len = torch.clamp(edge_lens[edge_idx], min=1e-12)

        all_verts = self._get_all_material_vertices(pts_det.device, pts_det.dtype)
        if all_verts is not None and all_verts.shape[0] > 0:
            v_rel = all_verts.unsqueeze(0) - start_pts.unsqueeze(1)
            e_vec = edge_vecs.unsqueeze(1)
            e_len_sq = edge_lens ** 2 + 1e-12
            t_v = torch.sum(v_rel * e_vec, dim=2) / e_len_sq
            proj_v = start_pts.unsqueeze(1) + t_v.unsqueeze(-1) * e_vec
            perp_dist = torch.norm(all_verts.unsqueeze(0) - proj_v, dim=2)
            perp_tol = torch.clamp(1e-4 * edge_lens, min=1e-7)
            on_edge = (perp_dist <= perp_tol) & (t_v >= -1e-4) & (t_v <= 1.0 + 1e-4)
            t_v_clamped = torch.clamp(t_v, 0.0, 1.0)

            t_v_for_pt = t_v_clamped[edge_idx]
            on_edge_for_pt = on_edge[edge_idx]

            left_candidates = torch.where(
                on_edge_for_pt & (t_v_for_pt <= t_edge),
                t_v_for_pt,
                torch.zeros_like(t_v_for_pt)
            )
            t_left = torch.max(left_candidates, dim=1, keepdim=True)[0]

            right_candidates = torch.where(
                on_edge_for_pt & (t_v_for_pt >= t_edge),
                t_v_for_pt,
                torch.ones_like(t_v_for_pt)
            )
            t_right = torch.min(right_candidates, dim=1, keepdim=True)[0]

            span = t_right - t_left
            is_degenerate = span <= 1e-9
            safe_span = torch.where(is_degenerate, torch.ones_like(span), span)
            t_local = torch.where(
                is_degenerate,
                torch.zeros_like(t_edge),
                torch.clamp((t_edge - t_left) / safe_span, 0.0, 1.0)
            )
            subseg_len = torch.clamp(safe_span * local_edge_len, min=1e-12)

            corner_w = torch.tanh(12.0 * t_local) * torch.tanh(12.0 * (1.0 - t_local))
            v_dists = torch.cdist(pts_det, all_verts, p=2.0)
            min_v_dist, _ = torch.min(v_dists, dim=1, keepdim=True)
            vertex_w = torch.tanh(25.0 * (min_v_dist / subseg_len)) ** 2
            corner_w = corner_w * vertex_w
        else:
            corner_w = torch.tanh(12.0 * t_edge) * torch.tanh(12.0 * (1.0 - t_edge))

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

    def compute_pointwise_pair_components(
        self,
        key_a,
        domain_a,
        key_b,
        domain_b,
        pts,
        precomputed_geom=None,
        return_weights=False
    ):
        if pts.shape[0] == 0:
            empty = torch.empty((0, 1), device=pts.device, dtype=pts.dtype)
            if return_weights:
                return empty, empty, empty, empty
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

        err_val = (Az_a - Az_b) ** 2

        grad_a = torch.autograd.grad(
            outputs=Az_a,
            inputs=pts,
            grad_outputs=torch.ones_like(Az_a),
            create_graph=True
        )[0]

        grad_b = torch.autograd.grad(
            outputs=Az_b,
            inputs=pts,
            grad_outputs=torch.ones_like(Az_b),
            create_graph=True
        )[0]

        Bx_a_star = grad_a[:, 1:2] * self.L0
        By_a_star = -grad_a[:, 0:1] * self.L0
        Bx_b_star = grad_b[:, 1:2] * self.L0
        By_b_star = -grad_b[:, 0:1] * self.L0

        Bn_a_star = Bx_a_star * nx + By_a_star * ny
        Bn_b_star = Bx_b_star * nx + By_b_star * ny
        err_Bn = corner_w * ((Bn_a_star - Bn_b_star) ** 2)

        if hasattr(model, 'nu_networks') and key_a in model.nu_networks:
            nu_a_star = model.forward_nu_network(key_a, pts)
        else:
            B_mag_a_phys = torch.sqrt(Bx_a_star**2 + By_a_star**2 + 1e-12) * (self.H0 / self.nu0)
            nu_a_star = domain_a.evaluate_reluctivity(pts, B_magnitude_tensor=B_mag_a_phys, is_nonlinear=None) / self.nu0

        if domain_b is not None and getattr(domain_b, 'domain_name', '') != 'background':
            if hasattr(model, 'nu_networks') and key_b in model.nu_networks:
                nu_b_star = model.forward_nu_network(key_b, pts)
            else:
                B_mag_b_phys = torch.sqrt(Bx_b_star**2 + By_b_star**2 + 1e-12) * (self.H0 / self.nu0)
                nu_b_star = domain_b.evaluate_reluctivity(pts, B_magnitude_tensor=B_mag_b_phys, is_nonlinear=None) / self.nu0
        else:
            nu_b_star = torch.ones_like(nu_a_star)

        Hx_a_star = nu_a_star * Bx_a_star - hx_a_star
        Hy_a_star = nu_a_star * By_a_star - hy_a_star
        Hx_b_star = nu_b_star * Bx_b_star - hx_b_star
        Hy_b_star = nu_b_star * By_b_star - hy_b_star

        Ht_a_star = Hx_a_star * tx + Hy_a_star * ty
        Ht_b_star = Hx_b_star * tx + Hy_b_star * ty

        err_Ht = corner_w * ((Ht_a_star - Ht_b_star) ** 2)

        if return_weights:
            return err_val, err_Bn, err_Ht, corner_w
        return err_val, err_Bn, err_Ht

    def _compute_pair_components(self, key_a, domain_a, key_b, domain_b, pts, precomputed_geom=None):
        if pts.shape[0] == 0:
            zero = torch.tensor(0.0, device=pts.device)
            return zero, zero, zero, zero

        err_val, err_Bn, err_Ht, corner_w = self.compute_pointwise_pair_components(
            key_a, domain_a, key_b, domain_b, pts, precomputed_geom=precomputed_geom, return_weights=True
        )

        loss_val = torch.mean(err_val)
        weight_sum = torch.sum(corner_w) + 1e-12
        loss_Bn = torch.sum(err_Bn) / weight_sum
        loss_Ht = torch.sum(err_Ht) / weight_sum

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

        weighted_interface = w_az * loss_val + w_bn * loss_Bn + w_ht * loss_Ht
        return weighted_interface, loss_val, loss_Bn, loss_Ht
