import torch
import torch.optim as optim
from training_engine.resolve_domain_net_key import resolve_domain_net_key


def pretrain_nu_networks(training_manager_instance, domains_data, epochs=None, lr=None):
    model = training_manager_instance.model
    if not hasattr(model, 'nu_networks') or len(model.nu_networks) == 0:
        return

    pinn = training_manager_instance.electro_magnetic_pinn
    t_cfg = getattr(pinn, 'training_config', None)
    epochs = epochs if epochs is not None else getattr(t_cfg, 'pretrain_nu_epochs', 300)
    lr = lr if lr is not None else getattr(t_cfg, 'pretrain_nu_lr', 1e-2)

    print(f"\nPre-training auxiliary reluctivity network to initial constant reluctivity ({epochs} epochs, learning rate = {lr}).")
    device = next(model.parameters()).device
    sim_domain = pinn.simulation_domain_engine_instance

    nu_params = []
    for net in model.nu_networks.values():
        for p in net.parameters():
            p.requires_grad_(True)
            nu_params.append(p)

    opt_nu = optim.Adam(nu_params, lr=lr, fused=True)
    domains_dict = domains_data.get("domains", domains_data)

    targets = []
    with torch.no_grad():
        for key, data in domains_dict.items():
            domain = data["domain_object"]
            net_key = resolve_domain_net_key(domain, model)
            if net_key in model.nu_networks:
                pts = data["interior_points"].to(device).detach()
                if pts.shape[0] > 0:
                    nu_target_phys = domain.evaluate_reluctivity(pts, is_nonlinear=False).to(device)
                    nu_target_star = nu_target_phys / sim_domain.nu0
                    targets.append((net_key, pts, nu_target_star.detach()))

    if not targets:
        return

    for _ in range(epochs):
        opt_nu.zero_grad(set_to_none=True)
        loss_pre = torch.tensor(0.0, device=device)

        for net_key, pts, nu_target_star in targets:
            nu_pred_star = model.forward_nu_network(net_key, pts)
            rel_err = (nu_pred_star - nu_target_star) / (nu_target_star + 1e-6)
            loss_pre = loss_pre + torch.mean(rel_err ** 2)

        loss_pre.backward()
        opt_nu.step()



