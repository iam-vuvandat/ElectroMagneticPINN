import math
import torch


class InterfaceLoss:
    def __init__(self, electro_magnetic_pinn=None, L0=0.1, H0=800000.0, nu0=795774.715459):
        self.electro_magnetic_pinn = electro_magnetic_pinn
        self._L0 = L0
        self._H0 = H0
        self._nu0 = nu0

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

    def _get_domain_scales(self, domain):
        if domain is not None:
            l0 = max(float(domain.L0), 1e-12)
            a0 = max(float(domain.A0), 1e-12)
            b0 = max(float(domain.B0), 1e-12)
            h0 = max(float(domain.H0), 1e-12)
            nu0 = max(float(domain.nu0), 1e-12)
            return l0, a0, b0, h0, nu0
        l0 = max(float(self.L0), 1e-12)
        h0 = max(float(self.H0), 1e-12)
        nu0 = max(float(self.nu0), 1e-12)
        b0 = max(h0 / nu0, 1e-12)
        a0 = max(b0 * l0, 1e-12)
        return l0, a0, b0, h0, nu0

    def _compute_normals_and_tangents_from_outline(self, domain, surf_pts):
        start_pts = domain.precomputed_edge_starts.to(device=surf_pts.device, dtype=surf_pts.dtype)
        edge_vecs = domain.precomputed_edge_vecs.to(device=surf_pts.device, dtype=surf_pts.dtype)
        edge_lens = domain.precomputed_edge_lens.to(device=surf_pts.device, dtype=surf_pts.dtype)
        unit_tangents = domain.precomputed_unit_tangents.to(device=surf_pts.device, dtype=surf_pts.dtype)
        unit_normals = domain.precomputed_unit_normals.to(device=surf_pts.device, dtype=surf_pts.dtype)

        pt_to_start = surf_pts.unsqueeze(1) - start_pts.unsqueeze(0)
        denom = (edge_lens.squeeze(1) ** 2 + 1e-12).unsqueeze(0)
        proj = torch.clamp(torch.sum(pt_to_start * edge_vecs.unsqueeze(0), dim=2) / denom, 0.0, 1.0)
        closest = start_pts.unsqueeze(0) + proj.unsqueeze(-1) * edge_vecs.unsqueeze(0)
        dist_sq = torch.sum((surf_pts.unsqueeze(1) - closest) ** 2, dim=2)
        edge_idx = torch.argmin(dist_sq, dim=1)

        t_edge = torch.gather(proj, 1, edge_idx.unsqueeze(1)).detach()
        corner_w = (torch.tanh(12.0 * t_edge) * torch.tanh(12.0 * (1.0 - t_edge))).detach()

        eff_l0 = max(float(getattr(domain, 'L0', self.L0)), 1e-12)
        if self.electro_magnetic_pinn is not None:
            sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
            mat_verts = []
            for d in sim_domain.domains_list:
                if getattr(d, 'domain_name', '') != 'background':
                    verts = getattr(d, 'all_vertices_tensor', None)
                    if verts is None:
                        verts = d.outline_tensor
                    if verts is not None:
                        mat_verts.append(verts.to(device=surf_pts.device, dtype=surf_pts.dtype))
            if mat_verts:
                all_verts = torch.cat(mat_verts, dim=0)
                v_dists = torch.cdist(surf_pts.detach(), all_verts, p=2.0)
                min_v_dist, _ = torch.min(v_dists, dim=1, keepdim=True)
                vertex_w = (torch.tanh(25.0 * (min_v_dist / eff_l0)) ** 2).detach()
                corner_w = corner_w * vertex_w

        nx = unit_normals[edge_idx, 0:1].detach()
        ny = unit_normals[edge_idx, 1:2].detach()
        tx = unit_tangents[edge_idx, 0:1].detach()
        ty = unit_tangents[edge_idx, 1:2].detach()
        return nx, ny, tx, ty, corner_w

    def compute_pointwise_pair_components(self, key_a, domain_a, key_b, domain_b, pts):
        if pts.shape[0] == 0:
            empty = torch.empty((0, 1), device=pts.device, dtype=pts.dtype)
            return empty, empty, empty

        model = self.electro_magnetic_pinn.pinn_architecture_instance
        nx, ny, tx, ty, corner_w = self._compute_normals_and_tangents_from_outline(domain_a, pts)

        if domain_b is not None and getattr(domain_b, 'domain_name', '') != 'background':
            _, _, _, _, corner_w_b = self._compute_normals_and_tangents_from_outline(domain_b, pts)
            corner_w = torch.minimum(corner_w, corner_w_b)

        l0_a, a0_a, b0_a, h0_a, nu0_a = self._get_domain_scales(domain_a)
        l0_b, a0_b, b0_b, h0_b, nu0_b = self._get_domain_scales(domain_b)

        ratio_a_ab = math.sqrt(a0_a / a0_b)
        ratio_a_ba = math.sqrt(a0_b / a0_a)
        ratio_b_ab = math.sqrt(b0_a / b0_b)
        ratio_b_ba = math.sqrt(b0_b / b0_a)
        ratio_h_ab = math.sqrt(h0_a / h0_b)
        ratio_h_ba = math.sqrt(h0_b / h0_a)

        Az_a_star = model.forward_network(key_a, pts)
        Az_b_star = model.forward_network(key_b, pts)

        res_Az = ratio_a_ab * Az_a_star - ratio_a_ba * Az_b_star
        err_val = res_Az ** 2

        grad_a = torch.autograd.grad(
            outputs=Az_a_star,
            inputs=pts,
            grad_outputs=torch.ones_like(Az_a_star),
            create_graph=True
        )[0]

        grad_b = torch.autograd.grad(
            outputs=Az_b_star,
            inputs=pts,
            grad_outputs=torch.ones_like(Az_b_star),
            create_graph=True
        )[0]

        Bx_a_star = grad_a[:, 1:2] * l0_a
        By_a_star = -grad_a[:, 0:1] * l0_a
        Bx_b_star = grad_b[:, 1:2] * l0_b
        By_b_star = -grad_b[:, 0:1] * l0_b

        Bn_a_star = Bx_a_star * nx + By_a_star * ny
        Bn_b_star = Bx_b_star * nx + By_b_star * ny
        res_Bn = ratio_b_ab * Bn_a_star - ratio_b_ba * Bn_b_star
        err_Bn = corner_w * (res_Bn ** 2)

        if hasattr(model, 'nu_networks') and key_a in model.nu_networks:
            nu_a_star = model.forward_nu_network(key_a, pts)
        else:
            B_mag_a_phys = torch.sqrt(Bx_a_star**2 + By_a_star**2 + 1e-12) * b0_a
            nu_a_star = domain_a.evaluate_reluctivity(pts, B_magnitude_tensor=B_mag_a_phys, is_nonlinear=None) / nu0_a

        hx_a, hy_a = domain_a.evaluate_magnetization_vector(pts)
        hx_a_star = hx_a / h0_a
        hy_a_star = hy_a / h0_a

        if domain_b is not None:
            if hasattr(model, 'nu_networks') and key_b in model.nu_networks:
                nu_b_star = model.forward_nu_network(key_b, pts)
            else:
                B_mag_b_phys = torch.sqrt(Bx_b_star**2 + By_b_star**2 + 1e-12) * b0_b
                nu_b_star = domain_b.evaluate_reluctivity(pts, B_magnitude_tensor=B_mag_b_phys, is_nonlinear=None) / nu0_b
            hx_b, hy_b = domain_b.evaluate_magnetization_vector(pts)
            hx_b_star = hx_b / h0_b
            hy_b_star = hy_b / h0_b
        else:
            nu_b_star = torch.ones_like(nu_a_star)
            hx_b_star = torch.zeros_like(hx_a_star)
            hy_b_star = torch.zeros_like(hy_a_star)

        Hx_a_star = nu_a_star * Bx_a_star - hx_a_star
        Hy_a_star = nu_a_star * By_a_star - hy_a_star
        Hx_b_star = nu_b_star * Bx_b_star - hx_b_star
        Hy_b_star = nu_b_star * By_b_star - hy_b_star

        Ht_a_star = Hx_a_star * tx + Hy_a_star * ty
        Ht_b_star = Hx_b_star * tx + Hy_b_star * ty

        res_Ht = ratio_h_ab * Ht_a_star - ratio_h_ba * Ht_b_star
        err_Ht = corner_w * (res_Ht ** 2)

        return err_val, err_Bn, err_Ht

    def _compute_pair_components(self, key_a, domain_a, key_b, domain_b, pts):
        if pts.shape[0] == 0:
            zero = torch.tensor(0.0, device=pts.device)
            return zero, zero, zero, zero

        err_val, err_Bn, err_Ht = self.compute_pointwise_pair_components(
            key_a, domain_a, key_b, domain_b, pts
        )

        loss_val = torch.mean(err_val)
        loss_Bn = torch.mean(err_Bn)
        loss_Ht = torch.mean(err_Ht)

        w_az = float(getattr(domain_a.training_config, 'interface_potential_weight', 1.0))
        w_bn = float(getattr(domain_a.training_config, 'interface_bn_weight', 1.0))
        w_ht = float(getattr(domain_a.training_config, 'interface_ht_weight', 1.0))

        weighted_interface = w_az * loss_val + w_bn * loss_Bn + w_ht * loss_Ht
        return weighted_interface, loss_val, loss_Bn, loss_Ht

    def compute_loss_components(self, network_key, domain, surf_pts, background_key='background'):
        bg_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance.background_domain
        return self._compute_pair_components(network_key, domain, background_key, bg_domain, surf_pts)

    def compute_loss(self, network_key, domain, surf_pts, background_key='background'):
        weighted_interface, _, _, _ = self.compute_loss_components(network_key, domain, surf_pts, background_key)
        return weighted_interface