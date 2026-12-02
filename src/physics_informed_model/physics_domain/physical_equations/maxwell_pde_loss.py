import torch


class MaxwellPDELoss:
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

    def _resolve_scales(self, domain=None, L0=None, H0=None, nu0=None):
        eff_L0 = float(L0) if L0 is not None else (float(domain.L0) if domain is not None else self.L0)
        eff_H0 = float(H0) if H0 is not None else (float(domain.H0) if domain is not None else self.H0)
        eff_nu0 = float(nu0) if nu0 is not None else (float(domain.nu0) if domain is not None else self.nu0)
        return max(eff_L0, 1e-12), max(eff_H0, 1e-12), max(eff_nu0, 1e-12)

    def compute_linear_pde_residual(
        self,
        xy,
        A_z_star,
        nu_phys,
        J_z,
        H_cx,
        H_cy,
        nu_star_net=None,
        domain=None,
        L0=None,
        H0=None,
        nu0=None
    ):
        eff_L0, eff_H0, eff_nu0 = self._resolve_scales(domain=domain, L0=L0, H0=H0, nu0=nu0)

        grad_Az = torch.autograd.grad(
            outputs=A_z_star,
            inputs=xy,
            grad_outputs=torch.ones_like(A_z_star),
            create_graph=True
        )[0]

        Bx_star = grad_Az[:, 1:2] * eff_L0
        By_star = -grad_Az[:, 0:1] * eff_L0

        if nu_star_net is not None:
            nu_star = nu_star_net
        else:
            nu_star = nu_phys / eff_nu0

        H_cx_star = H_cx / eff_H0
        H_cy_star = H_cy / eff_H0

        Hx_star = nu_star * Bx_star - H_cx_star
        Hy_star = nu_star * By_star - H_cy_star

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

        dHy_dx_star = grad_Hy[:, 0:1] * eff_L0
        dHx_dy_star = grad_Hx[:, 1:2] * eff_L0

        J_z_star = (J_z * eff_L0) / eff_H0
        residual = (dHy_dx_star - dHx_dy_star) - J_z_star
        return residual

    def compute_fading_weight(self, domain, pts):
        beta = float(getattr(domain.training_config, 'pde_fading_beta', 0.0))
        if beta <= 0.0 or pts.shape[0] == 0:
            return torch.ones((pts.shape[0], 1), device=pts.device, dtype=pts.dtype)

        if getattr(domain, 'domain_name', '') == 'background' and self.electro_magnetic_pinn is not None:
            sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
            sdf = sim_domain.compute_global_signed_distance_field(pts).view(-1, 1)
        else:
            sdf = domain.compute_signed_distance_field(pts).view(-1, 1)

        eff_L0 = max(float(getattr(domain, 'L0', self.L0)), 1e-12)
        dist_norm = torch.abs(sdf) / eff_L0
        fading_w = 1.0 - torch.exp(-beta * dist_norm)
        return fading_w.detach()