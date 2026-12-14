import torch
from training_engine.resolve_domain_net_key import resolve_domain_net_key


def materialize_loss_breakdown(training_manager_instance):
    tensors = getattr(training_manager_instance, 'last_loss_tensors', None)
    if not tensors:
        return getattr(training_manager_instance, 'last_loss_breakdown', {})

    vals = torch.stack([
        tensors["pde_loss"],
        tensors["interface_Az"],
        tensors["interface_Bn"],
        tensors["interface_Ht"],
        tensors["boundary_loss"],
        tensors["weighted_interface"],
        tensors["total"],
        tensors["w_pde"],
        tensors["w_az"],
        tensors["w_bn"],
        tensors["w_ht"],
        tensors["w_bc"],
    ]).tolist()

    breakdown = {
        "pde_loss": vals[0],
        "interface_Az": vals[1],
        "interface_Bn": vals[2],
        "interface_Ht": vals[3],
        "boundary_loss": vals[4],
        "weighted_interface": vals[5],
        "total": vals[6],
        "w_pde": vals[7],
        "w_az": vals[8],
        "w_bn": vals[9],
        "w_ht": vals[10],
        "w_bc": vals[11],
    }
    training_manager_instance.last_loss_breakdown = breakdown
    return breakdown


def _compute_loss_grad_norm(loss_tensor, params_list):
    if not loss_tensor.requires_grad:
        return 0.0
    grads = torch.autograd.grad(
        outputs=loss_tensor,
        inputs=params_list,
        retain_graph=True,
        allow_unused=True
    )
    sq_sum = None
    for g in grads:
        if g is not None:
            term = torch.sum(g.detach() * g.detach())
            sq_sum = term if sq_sum is None else (sq_sum + term)
    if sq_sum is None:
        return 0.0
    return float(torch.sqrt(sq_sum).item())


def _update_adaptive_loss_weights(training_manager_instance, model, loss_dict, step=None):
    pinn = training_manager_instance.electro_magnetic_pinn
    t_cfg = getattr(pinn, 'training_config', None)
    if not bool(getattr(t_cfg, 'enable_adaptive_loss_balancing', True)):
        return {"pde": 1.0, "az": 1.0, "bn": 1.0, "ht": 1.0, "bc": 1.0}

    weights = getattr(training_manager_instance, 'adaptive_loss_weights', None)
    if weights is None:
        weights = {"pde": 1.0, "az": 1.0, "bn": 1.0, "ht": 1.0, "bc": 1.0}
        training_manager_instance.adaptive_loss_weights = weights

    interval = max(int(getattr(t_cfg, 'adaptive_loss_balance_interval', 25)), 1)
    if step is None or (step != 0 and (step % interval) != 0):
        return weights

    params_list = [p for p in model.networks.parameters() if p.requires_grad]
    if not params_list:
        return weights

    grad_norms = {}
    for k, l_tensor in loss_dict.items():
        grad_norms[k] = _compute_loss_grad_norm(l_tensor, params_list)

    active_keys = [k for k, v in grad_norms.items() if v > 1e-12]
    if len(active_keys) <= 1:
        return weights

    mean_norm = sum(grad_norms[k] for k in active_keys) / float(len(active_keys))
    ema_beta = 1.0 if step == 0 else 0.25

    raw_targets = {}
    for k in active_keys:
        raw_targets[k] = max(0.05, min(200.0, mean_norm / grad_norms[k]))

    mean_w = sum(raw_targets.values()) / float(len(raw_targets))
    for k in weights.keys():
        if k in raw_targets:
            norm_target = max(0.05, min(200.0, raw_targets[k] / max(mean_w, 1e-8)))
            weights[k] = (1.0 - ema_beta) * weights[k] + ema_beta * norm_target
        else:
            weights[k] = 1.0

    training_manager_instance.adaptive_loss_weights = weights
    return weights


def compute_loss(training_manager_instance, domains_data, step=None, update_relobralo=False, is_resampling_step=False):
    model = training_manager_instance.model
    device = next(model.parameters()).device
    dummy_param = next(model.parameters())
    zero_tensor = (dummy_param * 0.0).sum()

    total_pde_tensor = zero_tensor
    total_az_tensor = zero_tensor
    total_bn_tensor = zero_tensor
    total_ht_tensor = zero_tensor
    total_bc_tensor = zero_tensor

    az_if_sum = zero_tensor.detach()
    bn_if_sum = zero_tensor.detach()
    ht_if_sum = zero_tensor.detach()

    pde_domain_count = 0
    interface_entity_count = 0

    domains_dict = domains_data.get("domains", domains_data)
    shared_dict = domains_data.get("shared_interfaces", {})
    pinn = training_manager_instance.electro_magnetic_pinn
    sim_domain = pinn.simulation_domain_engine_instance
    bg_domain = sim_domain.background_domain
    if_eval = training_manager_instance.interface_evaluator
    pde_eval = training_manager_instance.pde_evaluator

    for key, data in domains_dict.items():
        domain = data["domain_object"]
        net_key = data.get("_cached_net_key")
        if net_key is None:
            net_key = resolve_domain_net_key(domain, model)
            data["_cached_net_key"] = net_key

        pts = data["interior_points"]
        if pts.device != device:
            pts = pts.to(device)
            data["interior_points"] = pts

        if pts.shape[0] > 0:
            if not pts.requires_grad:
                pts = pts.detach().clone().requires_grad_(True)
                data["interior_points"] = pts

            A_z_star = model.forward_network(net_key, pts)

            if net_key in model.nu_networks:
                nu_star_net = model.forward_nu_network(net_key, pts)
            else:
                nu_star_net = None

            cached_phys = data.get("_cached_interior_phys")
            if cached_phys is None:
                with torch.no_grad():
                    nu_phys = domain.evaluate_reluctivity(pts, is_nonlinear=False).detach()
                    hx, hy = domain.evaluate_magnetization_vector(pts)
                    hx, hy = hx.detach(), hy.detach()
                    jz = domain.evaluate_current_density(pts).detach()
                cached_phys = (nu_phys, hx, hy, jz)
                data["_cached_interior_phys"] = cached_phys
            else:
                nu_phys, hx, hy, jz = cached_phys

            res_pde = pde_eval.compute_linear_pde_residual(
                xy=pts, A_z_star=A_z_star, nu_phys=nu_phys, J_z=jz, H_cx=hx, H_cy=hy, nu_star_net=nu_star_net
            )

            loss_pde_domain = torch.mean(res_pde ** 2)
            w_pde_dom = float(getattr(domain.training_config, 'pde_weight', 1.0))
            total_pde_tensor = total_pde_tensor + (w_pde_dom * loss_pde_domain)
            pde_domain_count += 1

        outer_pts = data.get("outer_surface_points", data.get("surface_points"))
        if outer_pts is not None and outer_pts.shape[0] > 0 and net_key != 'background':
            if outer_pts.device != device:
                outer_pts = outer_pts.to(device)
                data["outer_surface_points"] = outer_pts
            if not outer_pts.requires_grad:
                outer_pts = outer_pts.detach().clone().requires_grad_(True)
                data["outer_surface_points"] = outer_pts

            precomputed_geom = data.get("_cached_outer_geom")
            if precomputed_geom is None:
                precomputed_geom = if_eval.precompute_pair_geometry(domain, bg_domain, outer_pts)
                data["_cached_outer_geom"] = precomputed_geom

            _, val_l, bn_l, ht_l = if_eval._compute_pair_components(
                key_a=net_key, domain_a=domain, key_b='background', domain_b=bg_domain,
                pts=outer_pts, precomputed_geom=precomputed_geom
            )
            w_if = float(getattr(domain.training_config, 'interface_weight', 1.0))
            w_az = float(getattr(domain.training_config, 'interface_potential_weight', 1.0))
            w_bn = float(getattr(domain.training_config, 'interface_bn_weight', 1.0))
            w_ht = float(getattr(domain.training_config, 'interface_ht_weight', 1.0))

            total_az_tensor = total_az_tensor + (w_if * w_az * val_l)
            total_bn_tensor = total_bn_tensor + (w_if * w_bn * bn_l)
            total_ht_tensor = total_ht_tensor + (w_if * w_ht * ht_l)

            az_if_sum = az_if_sum + val_l.detach()
            bn_if_sum = bn_if_sum + bn_l.detach()
            ht_if_sum = ht_if_sum + ht_l.detach()
            interface_entity_count += 1

    for pair_key, pair_data in shared_dict.items():
        pts = pair_data["interface_points"]
        if pts.shape[0] > 0:
            if pts.device != device:
                pts = pts.to(device)
                pair_data["interface_points"] = pts
            if not pts.requires_grad:
                pts = pts.detach().clone().requires_grad_(True)
                pair_data["interface_points"] = pts

            precomputed_geom = pair_data.get("_cached_if_geom")
            if precomputed_geom is None:
                precomputed_geom = if_eval.precompute_pair_geometry(
                    pair_data["domain_a"], pair_data["domain_b"], pts
                )
                pair_data["_cached_if_geom"] = precomputed_geom

            _, val_l, bn_l, ht_l = if_eval._compute_pair_components(
                key_a=pair_data["key_a"], domain_a=pair_data["domain_a"],
                key_b=pair_data["key_b"], domain_b=pair_data["domain_b"],
                pts=pts, precomputed_geom=precomputed_geom
            )
            dom_a = pair_data["domain_a"]
            w_if = float(getattr(dom_a.training_config, 'interface_weight', 1.0))
            w_az = float(getattr(dom_a.training_config, 'interface_potential_weight', 1.0))
            w_bn = float(getattr(dom_a.training_config, 'interface_bn_weight', 1.0))
            w_ht = float(getattr(dom_a.training_config, 'interface_ht_weight', 1.0))

            total_az_tensor = total_az_tensor + (w_if * w_az * val_l)
            total_bn_tensor = total_bn_tensor + (w_if * w_bn * bn_l)
            total_ht_tensor = total_ht_tensor + (w_if * w_ht * ht_l)

            az_if_sum = az_if_sum + val_l.detach()
            bn_if_sum = bn_if_sum + bn_l.detach()
            ht_if_sum = ht_if_sum + ht_l.detach()
            interface_entity_count += 1

    if pde_domain_count > 0:
        total_pde_tensor = total_pde_tensor / float(pde_domain_count)
    if interface_entity_count > 0:
        inv_if_cnt = 1.0 / float(interface_entity_count)
        total_az_tensor = total_az_tensor * inv_if_cnt
        total_bn_tensor = total_bn_tensor * inv_if_cnt
        total_ht_tensor = total_ht_tensor * inv_if_cnt
        az_if_sum = az_if_sum * inv_if_cnt
        bn_if_sum = bn_if_sum * inv_if_cnt
        ht_if_sum = ht_if_sum * inv_if_cnt

    boundary_obj = getattr(sim_domain, 'boundary', None)
    bc_pts = domains_data.get("boundary_points")

    if boundary_obj is not None and bc_pts is not None and bc_pts.shape[0] > 0:
        pot_val_star = float(getattr(boundary_obj.physics_config, 'potential_value', 0.0)) / max(sim_domain.A0, 1e-12)
        cached_bc_groups = domains_data.get("_cached_bc_groups")
        if cached_bc_groups is None:
            bc_pts_dev = bc_pts.to(device)
            with torch.no_grad():
                phys_props = sim_domain.evaluate_global_physical_properties(bc_pts_dev)
                mat_id = phys_props["material_classification"].view(-1)
                cached_bc_groups = []
                total_bc_count = 0
                for domain in sim_domain.domains_list:
                    d_id = domain.domain_id
                    net_key = resolve_domain_net_key(domain, model)
                    mask = (mat_id == float(d_id))
                    if mask.any():
                        sub_pts = bc_pts_dev[mask].detach()
                        cached_bc_groups.append((net_key, sub_pts))
                        total_bc_count += sub_pts.shape[0]
            domains_data["_cached_bc_groups"] = (cached_bc_groups, total_bc_count)
        else:
            cached_bc_groups, total_bc_count = cached_bc_groups

        if total_bc_count > 0:
            sq_err_sum = zero_tensor
            for net_key, sub_pts in cached_bc_groups:
                Az_bc_pred = model.forward_network(net_key, sub_pts)
                sq_err_sum = sq_err_sum + torch.sum((Az_bc_pred - pot_val_star) ** 2)
            raw_bc_loss = sq_err_sum / float(total_bc_count)
            w_bc_cfg = float(getattr(boundary_obj.training_config, 'boundary_loss_weight', 1.0))
            total_bc_tensor = w_bc_cfg * raw_bc_loss

    adaptive_w = _update_adaptive_loss_weights(
        training_manager_instance,
        model,
        {
            "pde": total_pde_tensor,
            "az": total_az_tensor,
            "bn": total_bn_tensor,
            "ht": total_ht_tensor,
            "bc": total_bc_tensor
        },
        step=step
    )

    weighted_pde_tensor = adaptive_w["pde"] * total_pde_tensor
    interface_bc_tensor = (
        adaptive_w["az"] * total_az_tensor
        + adaptive_w["bn"] * total_bn_tensor
        + adaptive_w["ht"] * total_ht_tensor
        + adaptive_w["bc"] * total_bc_tensor
    )

    total_loss = weighted_pde_tensor + interface_bc_tensor
    weighted_if_det = (
        adaptive_w["az"] * az_if_sum
        + adaptive_w["bn"] * bn_if_sum
        + adaptive_w["ht"] * ht_if_sum
    )

    training_manager_instance.last_loss_components = {
        "pde": weighted_pde_tensor,
        "interface_bc": interface_bc_tensor
    }

    training_manager_instance.last_loss_tensors = {
        "pde_loss": total_pde_tensor.detach(),
        "interface_Az": az_if_sum,
        "interface_Bn": bn_if_sum,
        "interface_Ht": ht_if_sum,
        "boundary_loss": total_bc_tensor.detach(),
        "weighted_interface": weighted_if_det,
        "total": total_loss.detach(),
        "w_pde": torch.tensor(adaptive_w["pde"], device=device),
        "w_az": torch.tensor(adaptive_w["az"], device=device),
        "w_bn": torch.tensor(adaptive_w["bn"], device=device),
        "w_ht": torch.tensor(adaptive_w["ht"], device=device),
        "w_bc": torch.tensor(adaptive_w["bc"], device=device),
    }

    return total_loss
