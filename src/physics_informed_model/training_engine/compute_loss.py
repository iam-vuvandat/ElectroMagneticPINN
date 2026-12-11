import torch
from training_engine.resolve_domain_net_key import resolve_domain_net_key

_WEIGHT_ALIASES = {
    "interface_bn_weight": ("interface_bn_weight", "interface_normal_flux_weight"),
    "interface_ht_weight": ("interface_ht_weight", "interface_tangential_field_weight"),
}


def _resolve_domain_weight(domain, pinn, attr_name, default=1.0):
    candidates = _WEIGHT_ALIASES.get(attr_name, (attr_name,))
    if domain is not None:
        d_cfg = getattr(domain, 'training_config', None)
        if d_cfg is not None:
            for name in candidates:
                d_val = getattr(d_cfg, name, None)
                if d_val is not None:
                    return float(d_val)
    if pinn is not None:
        t_cfg = getattr(pinn, 'training_config', None)
        if t_cfg is not None:
            for name in candidates:
                g_val = getattr(t_cfg, name, None)
                if g_val is not None:
                    return float(g_val)
    return float(default)


def _resolve_pair_weight(domain_a, domain_b, pinn, attr_name, default=1.0):
    w_a = _resolve_domain_weight(domain_a, pinn, attr_name, default=default)
    if domain_b is None or getattr(domain_b, 'domain_name', '') == 'background':
        return w_a
    w_b = _resolve_domain_weight(domain_b, pinn, attr_name, default=default)
    return 0.5 * (w_a + w_b)


def compute_loss(training_manager_instance, domains_data, update_relobralo=True, is_resampling_step=False):
    model = training_manager_instance.model
    device = next(model.parameters()).device
    dummy_param = next(model.parameters())
    zero_tensor = (dummy_param * 0.0).sum()

    total_pde_tensor = zero_tensor
    total_az_tensor = zero_tensor
    total_bn_tensor = zero_tensor
    total_ht_tensor = zero_tensor
    total_bc_tensor = zero_tensor

    raw_az_if_sum = 0.0
    raw_bn_if_sum = 0.0
    raw_ht_if_sum = 0.0

    domains_dict = domains_data.get("domains", domains_data)
    shared_dict = domains_data.get("shared_interfaces", {})
    pinn = training_manager_instance.electro_magnetic_pinn
    sim_domain = pinn.simulation_domain_engine_instance
    bg_domain = sim_domain.background_domain

    for key, data in domains_dict.items():
        domain = data["domain_object"]
        net_key = resolve_domain_net_key(domain, model)
        pts = data["interior_points"].to(device)

        if pts.shape[0] > 0:
            if not pts.requires_grad:
                pts = pts.detach().clone().requires_grad_(True)

            A_z_star = model.forward_network(net_key, pts)

            if hasattr(model, 'nu_networks') and net_key in model.nu_networks:
                nu_star_pred = model.forward_nu_network(net_key, pts)
                nu_star_net = nu_star_pred if nu_star_pred is not None else None
            else:
                nu_star_net = None

            nu_phys = domain.evaluate_reluctivity(pts, is_nonlinear=False).to(device)
            hx, hy = domain.evaluate_magnetization_vector(pts)
            hx, hy = hx.to(device), hy.to(device)
            jz = domain.evaluate_current_density(pts).to(device)

            res_pde = training_manager_instance.pde_evaluator.compute_linear_pde_residual(
                xy=pts, A_z_star=A_z_star, nu_phys=nu_phys, J_z=jz, H_cx=hx, H_cy=hy, nu_star_net=nu_star_net
            )
            fading_w = training_manager_instance.pde_evaluator.compute_fading_weight(domain, pts)

            loss_pde_domain = torch.mean((res_pde ** 2) * fading_w)
            w_pde = _resolve_domain_weight(domain, pinn, 'pde_weight', default=1.0)

            scaled_pde_loss = w_pde * loss_pde_domain
            total_pde_tensor = total_pde_tensor + scaled_pde_loss

        outer_pts = data.get("outer_surface_points", data.get("surface_points", torch.empty((0, 2)))).to(device)
        if outer_pts.shape[0] > 0 and net_key != 'background':
            if not outer_pts.requires_grad:
                outer_pts = outer_pts.detach().clone().requires_grad_(True)

            _, val_l, bn_l, ht_l = training_manager_instance.interface_evaluator._compute_pair_components(
                key_a=net_key, domain_a=domain, key_b='background', domain_b=bg_domain, pts=outer_pts
            )
            w_if = _resolve_domain_weight(domain, pinn, 'interface_weight', default=1.0)
            w_az = _resolve_domain_weight(domain, pinn, 'interface_potential_weight', default=1.0)
            w_bn = _resolve_domain_weight(domain, pinn, 'interface_bn_weight', default=1.0)
            w_ht = _resolve_domain_weight(domain, pinn, 'interface_ht_weight', default=1.0)

            total_az_tensor = total_az_tensor + (w_if * w_az * val_l)
            total_bn_tensor = total_bn_tensor + (w_if * w_bn * bn_l)
            total_ht_tensor = total_ht_tensor + (w_if * w_ht * ht_l)

            raw_az_if_sum += val_l.item()
            raw_bn_if_sum += bn_l.item()
            raw_ht_if_sum += ht_l.item()

    for pair_key, pair_data in shared_dict.items():
        pts = pair_data["interface_points"].to(device)
        if pts.shape[0] > 0:
            if not pts.requires_grad:
                pts = pts.detach().clone().requires_grad_(True)

            dom_a = pair_data["domain_a"]
            dom_b = pair_data["domain_b"]
            _, val_l, bn_l, ht_l = training_manager_instance.interface_evaluator._compute_pair_components(
                key_a=pair_data["key_a"], domain_a=dom_a,
                key_b=pair_data["key_b"], domain_b=dom_b, pts=pts
            )
            w_if = _resolve_pair_weight(dom_a, dom_b, pinn, 'interface_weight', default=1.0)
            w_az = _resolve_pair_weight(dom_a, dom_b, pinn, 'interface_potential_weight', default=1.0)
            w_bn = _resolve_pair_weight(dom_a, dom_b, pinn, 'interface_bn_weight', default=1.0)
            w_ht = _resolve_pair_weight(dom_a, dom_b, pinn, 'interface_ht_weight', default=1.0)

            total_az_tensor = total_az_tensor + (w_if * w_az * val_l)
            total_bn_tensor = total_bn_tensor + (w_if * w_bn * bn_l)
            total_ht_tensor = total_ht_tensor + (w_if * w_ht * ht_l)

            raw_az_if_sum += val_l.item()
            raw_bn_if_sum += bn_l.item()
            raw_ht_if_sum += ht_l.item()

    boundary_obj = getattr(sim_domain, 'boundary', None)
    enforce_method = getattr(boundary_obj.physics_config, 'enforce_method', 'hard_factor') if boundary_obj else 'hard_factor'
    bc_pts = domains_data.get("boundary_points")

    w_bc_static = 1.0
    if enforce_method == 'soft_loss' and bc_pts is not None and bc_pts.shape[0] > 0:
        bc_pts_dev = bc_pts.to(device)
        pot_val_raw = getattr(boundary_obj.physics_config, 'potential_value', 0.0)
        pot_val_star = (float(pot_val_raw) if pot_val_raw is not None else 0.0) / max(sim_domain.A0, 1e-12)
        phys_props = sim_domain.evaluate_global_physical_properties(bc_pts_dev)
        mat_id = phys_props["material_classification"].view(-1)

        sq_err_sum = zero_tensor
        total_bc_count = 0
        for domain in sim_domain.domains_list:
            d_id = domain.domain_id
            net_key = resolve_domain_net_key(domain, model)
            mask = (mat_id == float(d_id))
            if mask.any():
                sub_pts = bc_pts_dev[mask]
                Az_bc_pred = model.forward_network(net_key, sub_pts)
                sq_err_sum = sq_err_sum + torch.sum((Az_bc_pred - pot_val_star) ** 2)
                total_bc_count += sub_pts.shape[0]

        if total_bc_count > 0:
            raw_bc_loss = sq_err_sum / float(total_bc_count)
            bc_w_cfg = getattr(boundary_obj.training_config, 'boundary_loss_weight', None)
            if bc_w_cfg is not None:
                w_bc_static = float(bc_w_cfg)
            else:
                g_bc_w = getattr(pinn.training_config, 'boundary_loss_weight', None)
                w_bc_static = float(g_bc_w) if g_bc_w is not None else 100.0
            total_bc_tensor = w_bc_static * raw_bc_loss

    raw_losses = {
        "loss_pde": total_pde_tensor,
        "loss_a": total_az_tensor,
        "loss_bn": total_bn_tensor,
        "loss_ht": total_ht_tensor
    }
    if enforce_method == 'soft_loss':
        raw_losses["loss_bc"] = total_bc_tensor

    scheduler = getattr(training_manager_instance, 'curriculum_scheduler', None)
    balancer = getattr(training_manager_instance, 'relobralo_balancer', None)
    step = getattr(training_manager_instance, 'global_step', 0)

    curr_lambdas = scheduler.get_weights(step=step, keys=raw_losses.keys()) if scheduler is not None else None

    if curr_lambdas is not None:
        lambdas = curr_lambdas
    elif balancer is not None:
        if update_relobralo:
            lambdas = balancer.update(raw_losses, is_resampling_step=is_resampling_step)
        else:
            lambdas = balancer.get_weights(raw_losses.keys())
    else:
        lambdas = {k: 1.0 for k in raw_losses.keys()}

    total_loss = (
        lambdas["loss_pde"] * total_pde_tensor
        + lambdas["loss_a"] * total_az_tensor
        + lambdas["loss_bn"] * total_bn_tensor
        + lambdas["loss_ht"] * total_ht_tensor
    )
    if enforce_method == 'soft_loss':
        total_loss = total_loss + lambdas.get("loss_bc", 1.0) * total_bc_tensor

    weighted_az_val = total_az_tensor.item()
    weighted_bn_val = total_bn_tensor.item()
    weighted_ht_val = total_ht_tensor.item()
    weighted_if_sum = weighted_az_val + weighted_bn_val + weighted_ht_val

    g_pde_w = _resolve_domain_weight(None, pinn, 'pde_weight', default=1.0)
    g_if_w = _resolve_domain_weight(None, pinn, 'interface_weight', default=1.0)
    g_az_w = _resolve_domain_weight(None, pinn, 'interface_potential_weight', default=1.0)
    g_bn_w = _resolve_domain_weight(None, pinn, 'interface_bn_weight', default=1.0)
    g_ht_w = _resolve_domain_weight(None, pinn, 'interface_ht_weight', default=1.0)

    effective_weights = {
        "loss_pde": lambdas["loss_pde"] * g_pde_w,
        "loss_a": lambdas["loss_a"] * g_if_w * g_az_w,
        "loss_bn": lambdas["loss_bn"] * g_if_w * g_bn_w,
        "loss_ht": lambdas["loss_ht"] * g_if_w * g_ht_w
    }
    if enforce_method == 'soft_loss':
        effective_weights["loss_bc"] = lambdas.get("loss_bc", 1.0) * w_bc_static

    training_manager_instance.last_loss_breakdown = {
        "pde_loss": total_pde_tensor.item(),
        "interface_Az": weighted_az_val,
        "interface_Bn": weighted_bn_val,
        "interface_Ht": weighted_ht_val,
        "raw_interface_Az": raw_az_if_sum,
        "raw_interface_Bn": raw_bn_if_sum,
        "raw_interface_Ht": raw_ht_if_sum,
        "boundary_loss": total_bc_tensor.item(),
        "weighted_interface": weighted_if_sum,
        "relobralo_lambdas": dict(lambdas),
        "effective_weights": effective_weights,
        "total": total_loss.item()
    }

    return total_loss