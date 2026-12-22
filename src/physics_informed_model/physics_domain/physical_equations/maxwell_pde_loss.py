import torch


class MaxwellPDELoss:
    def __init__(self, electro_magnetic_pinn=None, L0=0.1, H0=800000.0, nu0=795774.715459):
        self.electro_magnetic_pinn = electro_magnetic_pinn
        self._L0 = L0
        self._H0 = H0
        self._nu0 = nu0
        self.last_ratios = None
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
        if (
            self._cached_all_verts is not None
            and self._cached_all_verts.device == device
            and self._cached_all_verts.dtype == dtype
        ):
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
    def compute_corner_weights(self, pts, scale=25.0, power=2.0):
        if pts.shape[0] == 0:
            return torch.ones((0, 1), device=pts.device, dtype=pts.dtype)

        pts_det = pts.detach()
        all_verts = self._get_all_material_vertices(pts_det.device, pts_det.dtype)
        if all_verts is None or all_verts.shape[0] == 0:
            return torch.ones((pts_det.shape[0], 1), device=pts_det.device, dtype=pts_det.dtype)

        v_dists = torch.cdist(pts_det, all_verts, p=2.0)
        min_v_dist, _ = torch.min(v_dists, dim=1, keepdim=True)
        corner_w = torch.tanh(float(scale) * (min_v_dist / self.L0)) ** float(power)
        return corner_w

    def compute_linear_pde_residual(self, xy, A_z_star, nu_phys, J_z, H_cx, H_cy, nu_star_net=None):
        grad_Az = torch.autograd.grad(
            outputs=A_z_star,
            inputs=xy,
            grad_outputs=torch.ones_like(A_z_star),
            create_graph=True
        )[0]

        Bx_star = grad_Az[:, 1:2] * self.L0
        By_star = -grad_Az[:, 0:1] * self.L0

        if nu_star_net is not None:
            nu_star = nu_star_net
        else:
            nu_star = nu_phys / self.nu0

        H_cx_star = H_cx / self.H0
        H_cy_star = H_cy / self.H0

        Hx_star = nu_star * Bx_star - H_cx_star
        Hy_star = nu_star * By_star - H_cy_star

        with torch.no_grad():
            if A_z_star.shape[0] > 0:
                self.last_ratios = {
                    "az_ratio": torch.max(torch.abs(A_z_star.detach())),
                    "b_ratio": torch.max(torch.sqrt(Bx_star.detach() ** 2 + By_star.detach() ** 2)),
                    "h_ratio": torch.max(torch.sqrt(Hx_star.detach() ** 2 + Hy_star.detach() ** 2)),
                    "nu_ratio": torch.max(torch.abs(nu_star.detach())),
                }
            else:
                zero = torch.tensor(0.0, device=xy.device, dtype=xy.dtype)
                self.last_ratios = {
                    "az_ratio": zero,
                    "b_ratio": zero,
                    "h_ratio": zero,
                    "nu_ratio": zero,
                }

        grad_Hx = torch.autograd.grad(
            outputs=Hx_star,
            inputs=xy,
            grad_outputs=torch.ones_like(Hx_star),
            create_graph=True
        )[0]

        grad_Hy = torch.autograd.grad(
            outputs=Hy_star,
            inputs=xy,
            grad_outputs=torch.ones_like(Hy_star),
            create_graph=True
        )[0]

        dHy_dx_star = grad_Hy[:, 0:1] * self.L0
        dHx_dy_star = grad_Hx[:, 1:2] * self.L0

        J_z_star = (J_z * self.L0) / self.H0
        residual = (dHy_dx_star - dHx_dy_star) - J_z_star
        return residual
