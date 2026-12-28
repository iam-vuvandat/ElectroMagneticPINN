import torch
import torch.optim as optim
from training_engine.resolve_domain_net_key import resolve_domain_net_key
from training_engine.fpi_convergence_tracker import FPIConvergenceTracker


def fit_nu_network_step(training_manager_instance, domains_data, alpha_damping=None, epochs=None, lr=None):
    model = training_manager_instance.model
    training_manager_instance.last_nu_fit_metrics = {}
    if not hasattr(model, 'nu_networks') or len(model.nu_networks) == 0:
        return 0.0

    pinn = training_manager_instance.electro_magnetic_pinn
    t_cfg = getattr(pinn, 'training_config', None)
    alpha_damping = alpha_damping if alpha_damping is not None else getattr(t_cfg, 'fpi_alpha_damping', 1.0)
    epochs = epochs if epochs is not None else getattr(t_cfg, 'fit_nu_epochs', 400)
    lr = lr if lr is not None else getattr(t_cfg, 'fit_nu_lr', 3e-3)

    device = next(model.parameters()).device
    sim_domain = pinn.simulation_domain_engine_instance
    domains_dict = domains_data.get("domains", domains_data)

    targets_dict = {}
    bh_residual_metrics = {}
    max_nu_diff = 0.0

    for key, data in domains_dict.items():
        domain = data["domain_object"]
        net_key = resolve_domain_net_key(domain, model)
        if net_key in model.nu_networks:
            if not getattr(domain.physics_config, 'is_nonlinear', False):
                continue

            pts = data["interior_points"].to(device)
            if pts.shape[0] > 0:
                pts_grad = pts.detach().clone().requires_grad_(True)

                Az_star = model.forward_network(net_key, pts_grad)
                grad_Az = torch.autograd.grad(
                    outputs=Az_star, inputs=pts_grad,
                    grad_outputs=torch.ones_like(Az_star), create_graph=False
                )[0]
                Bx_star = grad_Az[:, 1:2] * sim_domain.L0
                By_star = -grad_Az[:, 0:1] * sim_domain.L0
                B_mag_phys = torch.sqrt(Bx_star**2 + By_star**2 + 1e-12) * sim_domain.B0

                with torch.no_grad():
                    nu_BH_phys = domain.evaluate_reluctivity(pts_grad, B_magnitude_tensor=B_mag_phys, is_nonlinear=True)
                    nu_BH_star = nu_BH_phys / sim_domain.nu0

                    nu_old_star = model.forward_nu_network(net_key, pts)

                    nu_target_star = (1.0 - alpha_damping) * nu_old_star + alpha_damping * nu_BH_star

                    diff_val = torch.max(torch.abs(nu_target_star - nu_old_star)).item()
                    max_nu_diff = max(max_nu_diff, diff_val)

                    nu_old_clamped = torch.clamp(nu_old_star, min=1e-6)
                    nu_bh_clamped = torch.clamp(nu_BH_star, min=1e-6)
                    bh_residual_metrics[net_key] = {
                        "bh_rel_l2_nu": FPIConvergenceTracker.relative_l2(nu_old_clamped, nu_bh_clamped),
                        "bh_rel_l2_mu": FPIConvergenceTracker.relative_l2(1.0 / nu_old_clamped, 1.0 / nu_bh_clamped)
                    }
                    targets_dict[net_key] = (pts.detach(), nu_target_star.detach())

    if not targets_dict:
        return 0.0

    nu_params = []
    for k in targets_dict.keys():
        for p in model.nu_networks[k].parameters():
            p.requires_grad_(True)
            nu_params.append(p)
    opt_nu = optim.Adam(nu_params, lr=lr, fused=True)

    for _ in range(epochs):
        opt_nu.zero_grad(set_to_none=True)
        total_fit_loss = torch.tensor(0.0, device=device)
        for k, (pts, nu_target_star) in targets_dict.items():
            nu_pred_star = model.forward_nu_network(k, pts)
            rel_err = (nu_pred_star - nu_target_star) / (nu_target_star + 1e-6)
            total_fit_loss = total_fit_loss + torch.mean(rel_err ** 2)
        total_fit_loss.backward()
        opt_nu.step()

    with torch.no_grad():
        for k, (pts, nu_target_star) in targets_dict.items():
            nu_pred_star = torch.clamp(model.forward_nu_network(k, pts), min=1e-6)
            nu_tgt_clamped = torch.clamp(nu_target_star, min=1e-6)
            mu_pred = 1.0 / nu_pred_star
            mu_tgt = 1.0 / nu_tgt_clamped
            bh_info = bh_residual_metrics.get(k, {})
            training_manager_instance.last_nu_fit_metrics[k] = {
                "bh_rel_l2_nu": float(bh_info.get("bh_rel_l2_nu", 0.0)),
                "bh_rel_l2_mu": float(bh_info.get("bh_rel_l2_mu", 0.0)),
                "net_rel_l2_nu": FPIConvergenceTracker.relative_l2(nu_pred_star, nu_tgt_clamped),
                "net_rel_l2_mu": FPIConvergenceTracker.relative_l2(mu_pred, mu_tgt)
            }

    return max_nu_diff
