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

    def compute_linear_pde_residual(self, xy, A_z_star, nu_phys, J_z, H_cx, H_cy, nu_star_net=None, domain=None):
        l_scale = domain.L0 if domain is not None else self.L0
        h_scale = domain.H0 if domain is not None else self.H0
        nu_scale = domain.nu0 if domain is not None else self.nu0

        grad_Az = torch.autograd.grad(
            outputs=A_z_star,
            inputs=xy,
            grad_outputs=torch.ones_like(A_z_star),
            create_graph=True
        )[0]

        Bx_star = grad_Az[:, 1:2] * l_scale
        By_star = -grad_Az[:, 0:1] * l_scale

        if nu_star_net is not None:
            nu_star = nu_star_net
        else:
            nu_star = nu_phys / nu_scale

        H_cx_star = H_cx / h_scale
        H_cy_star = H_cy / h_scale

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

        dHy_dx_star = grad_Hy[:, 0:1] * l_scale
        dHx_dy_star = grad_Hx[:, 1:2] * l_scale

        J_z_star = (J_z * l_scale) / h_scale
        residual = (dHy_dx_star - dHx_dy_star) - J_z_star
        return residual
