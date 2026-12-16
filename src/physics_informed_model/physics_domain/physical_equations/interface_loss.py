import math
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

        h0_a = domain_a.H0
        hx_a, hy_a = domain_a.evaluate_magnetization_vector(pts)
        hx_a_star = (hx_a / h0_a).detach()
        hy_a_star = (hy_a / h0_a).detach()

        if domain_b is not None:
            h0_b = domain_b.H0
            hx_b, hy_b = domain_b.evaluate_magnetization_vector(pts)
            hx_b_star = (hx_b / h0_b).detach()
            hy_b_star = (hy_b / h0_b).detach()
        else:
            hx_b_star = torch.zeros_like(hx_a_star)
            hy_b_star = torch.zeros_like(hy_a_star)

        return nx, ny, tx, ty, corner_w, hx_a_star, hy_a_star, hx_b_star, hy_b_star

    def compute_pointwise_pair_components(self, key_a, domain_a, key_b, domain_b, pts, precomputed_geom=None):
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

        l0_a, h0_a, nu0_a, b0_a, a0_a = domain_a.L0, domain_a.H0, domain_a.nu0, domain_a.B0, domain_a.A0
        if domain_b is not None:
            l0_b, h0_b, nu0_b, b0_b, a0_b = domain_b.L0, domain_b.H0, domain_b.nu0, domain_b.B0, domain_b.A0
        else:
            l0_b, h0_b, nu0_b, b0_b, a0_b = self.L0, self.H0, self.nu0, self.H0 / self.nu0, (self.H0 * self.L0) / self.nu0

        a0_ref = max(math.sqrt(a0_a * a0_b), 1e-18)
        b0_ref = max(math.sqrt(b0_a * b0_b), 1e-18)
        h0_ref = max(math.sqrt(h0_a * h0_b), 1e-18)

        scale_az_a = a0_a / a0_ref
        scale_az_b = a0_b / a0_ref
        scale_bn_a = b0_a / b0_ref
        scale_bn_b = b0_b / b0_ref
        scale_ht_a = h0_a / h0_ref
        scale_ht_b = h0_b / h0_ref

        Az_a = model.forward_network(key_a, pts)
        Az_b = model.forward_network(key_b, pts)

        err_val = (scale_az_a * Az_a - scale_az_b * Az_b) ** 2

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

        Bx_a_star = grad_a[:, 1:2] * l0_a
        By_a_star = -grad_a[:, 0:1] * l0_a
        Bx_b_star = grad_b[:, 1:2] * l0_b
        By_b_star = -grad_b[:, 0:1] * l0_b

        Bn_a_star = Bx_a_star * nx + By_a_star * ny
        Bn_b_star = Bx_b_star * nx + By_b_star * ny
        err_Bn = corner_w * ((scale_bn_a * Bn_a_star - scale_bn_b * Bn_b_star) ** 2)

        if hasattr(model, 'nu_networks') and key_a in model.nu_networks:
            nu_a_star = model.forward_nu_network(key_a, pts)
        else:
            B_mag_a_phys = torch.sqrt(Bx_a_star**2 + By_a_star**2 + 1e-12) * b0_a
            nu_a_star = domain_a.evaluate_reluctivity(pts, B_magnitude_tensor=B_mag_a_phys, is_nonlinear=None) / nu0_a

        if domain_b is not None and getattr(domain_b, 'domain_name', '') != 'background':
            if hasattr(model, 'nu_networks') and key_b in model.nu_networks:
                nu_b_star = model.forward_nu_network(key_b, pts)
            else:
                B_mag_b_phys = torch.sqrt(Bx_b_star**2 + By_b_star**2 + 1e-12) * b0_b
                nu_b_star = domain_b.evaluate_reluctivity(pts, B_magnitude_tensor=B_mag_b_phys, is_nonlinear=None) / nu0_b
        else:
            nu_b_star = torch.ones_like(nu_a_star)

        Hx_a_star = nu_a_star * Bx_a_star - hx_a_star
        Hy_a_star = nu_a_star * By_a_star - hy_a_star
        Hx_b_star = nu_b_star * Bx_b_star - hx_b_star
        Hy_b_star = nu_b_star * By_b_star - hy_b_star

        Ht_a_star = Hx_a_star * tx + Hy_a_star * ty
        Ht_b_star = Hx_b_star * tx + Hy_b_star * ty

        err_Ht = corner_w * ((scale_ht_a * Ht_a_star - scale_ht_b * Ht_b_star) ** 2)

        return err_val, err_Bn, err_Ht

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
