import torch
from training_engine.resolve_domain_net_key import resolve_domain_net_key


def compute_loss(
    training_manager_instance,
    domains_data,
    update_relobralo=True,
    is_resampling_step=False,
    return_per_network=False,
    return_raw_components=False
):
    model = training_manager_instance.model
    device = next(model.parameters()).device
    dummy_param = next(model.parameters())
    zero_tensor = (dummy_param * 0.0).sum()

    enable_per_network_loss = bool(getattr(training_manager_instance, 'enable_per_network_loss', True))

    net_keys = list(model.networks.keys())
    per_net_raw = {
        net_key: {
            "loss_pde": zero_tensor,
            "loss_a": zero_tensor,
            "loss_bn": zero_tensor,
            "loss_ht": zero_tensor,
            "loss_bc": zero_tensor,
        }
        for net_key in net_keys
    }

    global_if_raw = {
        "loss_a": zero_tensor,
        "loss_bn": zero_tensor,
        "loss_ht": zero_tensor,
    }

    az_if_sum = 0.0
    bn_if_sum = 0.0
    ht_if_sum = 0.0
    weighted_if_sum = 0.0

    domains_dict = domains_data.get("domains", domains_data)
    shared_dict = domains_data.get("shared_interfaces", {})
    pinn = training_manager_instance.electro_magnetic_pinn
    sim_domain = pinn.simulation_domain_engine_instance
    bg_domain = sim_domain.background_domain

    moo_active = (
        getattr(training_manager_instance, 'is_moo_active_for_current_stage', None) is not None
        and training_manager_instance.is_moo_active_for_current_stage()
    )
    use_raw_mode = bool(return_raw_components) or moo_active
    if_balancer = None if use_raw_mode else getattr(training_manager_instance, 'interface_balancer', None)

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
                xy=pts,
                A_z_star=A_z_star,
                nu_phys=nu_phys,
                J_z=jz,
                H_cx=hx,
                H_cy=hy,
                nu_star_net=nu_star_net,
                domain=domain
            )
            fading_w = training_manager_instance.pde_evaluator.compute_fading_weight(domain, pts)

            loss_pde_domain = torch.mean((res_pde ** 2) * fading_w)
            w_pde = float(getattr(domain.training_config, 'pde_weight', 1.0))

            scaled_pde_loss = w_pde * loss_pde_domain
            per_net_raw[net_key]["loss_pde"] = per_net_raw[net_key]["loss_pde"] + scaled_pde_loss

    total_pde_tensor = sum((per_net_raw[k]["loss_pde"] for k in net_keys), zero_tensor)

    interface_entries = {}

    for key, data in domains_dict.items():
        domain = data["domain_object"]
        net_key = resolve_domain_net_key(domain, model)
        outer_pts = data.get("outer_surface_points", data.get("surface_points", torch.empty((0, 2)))).to(device)
        if outer_pts.shape[0] > 0 and net_key != 'background':
            if not outer_pts.requires_grad:
                outer_pts = outer_pts.detach().clone().requires_grad_(True)

            _, val_l, bn_l, ht_l = training_manager_instance.interface_evaluator._compute_pair_components(
                key_a=net_key, domain_a=domain, key_b='background', domain_b=bg_domain, pts=outer_pts
            )
            pair_id = f"{net_key}_vs_background"
            interface_entries[pair_id] = {
                "key_a": net_key,
                "key_b": "background",
                "domain_a": domain,
                "domain_b": bg_domain,
                "loss_az": val_l,
                "loss_bn": bn_l,
                "loss_ht": ht_l
            }

    for pair_key, pair_data in shared_dict.items():
        pts = pair_data["interface_points"].to(device)
        if pts.shape[0] > 0:
            if not pts.requires_grad:
                pts = pts.detach().clone().requires_grad_(True)

            key_a = resolve_domain_net_key(pair_data["domain_a"], model)
            key_b = resolve_domain_net_key(pair_data["domain_b"], model)
            _, val_l, bn_l, ht_l = training_manager_instance.interface_evaluator._compute_pair_components(
                key_a=key_a, domain_a=pair_data["domain_a"],
                key_b=key_b, domain_b=pair_data["domain_b"], pts=pts
            )
            interface_entries[pair_key] = {
                "key_a": key_a,
                "key_b": key_b,
                "domain_a": pair_data["domain_a"],
                "domain_b": pair_data["domain_b"],
                "loss_az": val_l,
                "loss_bn": bn_l,
                "loss_ht": ht_l
            }

    if if_balancer is not None and update_relobralo and interface_entries:
        if_balancer.update(total_pde_tensor, interface_entries, model.networks)

    for pair_id, entry in interface_entries.items():
        key_a = entry["key_a"]
        key_b = entry["key_b"]
        dom_a = entry["domain_a"]
        dom_b = entry["domain_b"]
        val_l = entry["loss_az"]
        bn_l = entry["loss_bn"]
        ht_l = entry["loss_ht"]

        w_if = float(getattr(dom_a.training_config, 'interface_weight', 1.0))
        w_az = float(getattr(dom_a.training_config, 'interface_potential_weight', 1.0))
        w_bn = float(getattr(dom_a.training_config, 'interface_bn_weight', 1.0))
        w_ht = float(getattr(dom_a.training_config, 'interface_ht_weight', 1.0))

        if if_balancer is not None:
            bal_w = if_balancer.get_pair_weights(pair_id, dom_a, dom_b)
            w_az *= bal_w["w_az"]
            w_bn *= bal_w["w_bn"]
            w_ht *= bal_w["w_ht"]

        weighted_az = w_if * w_az * val_l
        weighted_bn = w_if * w_bn * bn_l
        weighted_ht = w_if * w_ht * ht_l

        global_if_raw["loss_a"] = global_if_raw["loss_a"] + weighted_az
        global_if_raw["loss_bn"] = global_if_raw["loss_bn"] + weighted_bn
        global_if_raw["loss_ht"] = global_if_raw["loss_ht"] + weighted_ht

        if key_a in per_net_raw:
            per_net_raw[key_a]["loss_a"] = per_net_raw[key_a]["loss_a"] + weighted_az
            per_net_raw[key_a]["loss_bn"] = per_net_raw[key_a]["loss_bn"] + weighted_bn
            per_net_raw[key_a]["loss_ht"] = per_net_raw[key_a]["loss_ht"] + weighted_ht

        if key_b in per_net_raw and key_b != key_a:
            per_net_raw[key_b]["loss_a"] = per_net_raw[key_b]["loss_a"] + weighted_az
            per_net_raw[key_b]["loss_bn"] = per_net_raw[key_b]["loss_bn"] + weighted_bn
            per_net_raw[key_b]["loss_ht"] = per_net_raw[key_b]["loss_ht"] + weighted_ht

        az_if_sum += val_l.item()
        bn_if_sum += bn_l.item()
        ht_if_sum += ht_l.item()
        weighted_if_sum += (weighted_az + weighted_bn + weighted_ht).item()

    boundary_obj = getattr(sim_domain, 'boundary', None)
    enforce_method = getattr(boundary_obj.physics_config, 'enforce_method', 'hard_factor') if boundary_obj else 'hard_factor'
    bc_pts = domains_data.get("boundary_points")

    if enforce_method == 'soft_loss' and bc_pts is not None and bc_pts.shape[0] > 0:
        bc_pts_dev = bc_pts.to(device)
        pot_val_phys = float(getattr(boundary_obj.physics_config, 'potential_value', 0.0))
        phys_props = sim_domain.evaluate_global_physical_properties(bc_pts_dev)
        mat_id = phys_props["material_classification"].view(-1)
        w_bc = float(getattr(boundary_obj.training_config, 'boundary_loss_weight', 1.0))

        for domain in sim_domain.domains_list:
            d_id = domain.domain_id
            net_key = resolve_domain_net_key(domain, model)
            mask = (mat_id == float(d_id))
            if mask.any() and net_key in per_net_raw:
                sub_pts = bc_pts_dev[mask]
                pot_val_star = pot_val_phys / max(float(domain.A0), 1e-12)
                Az_bc_pred = model.forward_network(net_key, sub_pts)
                raw_bc_dom = torch.mean((Az_bc_pred - pot_val_star) ** 2)
                per_net_raw[net_key]["loss_bc"] = per_net_raw[net_key]["loss_bc"] + w_bc * raw_bc_dom

    scheduler = None if use_raw_mode else getattr(training_manager_instance, 'curriculum_scheduler', None)
    balancers = {} if use_raw_mode else getattr(training_manager_instance, 'relobralo_balancers', {})
    step = getattr(training_manager_instance, 'global_step', 0)

    total_bc_tensor = sum((per_net_raw[k]["loss_bc"] for k in net_keys), zero_tensor)

    losses_by_net = {}
    per_net_breakdown = {}
    lambdas_summary = {}

    if enable_per_network_loss:
        for net_key in net_keys:
            raw_k = {
                "loss_pde": per_net_raw[net_key]["loss_pde"],
                "loss_a": per_net_raw[net_key]["loss_a"],
                "loss_bn": per_net_raw[net_key]["loss_bn"],
                "loss_ht": per_net_raw[net_key]["loss_ht"],
            }
            if enforce_method == 'soft_loss':
                raw_k["loss_bc"] = per_net_raw[net_key]["loss_bc"]

            curr_lambdas = scheduler.get_weights(step=step, keys=raw_k.keys()) if scheduler is not None else None
            bal_k = balancers.get(net_key) if balancers else None

            if use_raw_mode:
                lambdas_k = {k: 1.0 for k in raw_k.keys()}
            elif curr_lambdas is not None:
                lambdas_k = curr_lambdas
            elif bal_k is not None:
                if update_relobralo:
                    lambdas_k = bal_k.update(raw_k, is_resampling_step=is_resampling_step)
                else:
                    lambdas_k = bal_k.get_weights(raw_k.keys())
            else:
                lambdas_k = {k: 1.0 for k in raw_k.keys()}

            loss_k = (
                lambdas_k["loss_pde"] * per_net_raw[net_key]["loss_pde"]
                + lambdas_k["loss_a"] * per_net_raw[net_key]["loss_a"]
                + lambdas_k["loss_bn"] * per_net_raw[net_key]["loss_bn"]
                + lambdas_k["loss_ht"] * per_net_raw[net_key]["loss_ht"]
            )
            if enforce_method == 'soft_loss':
                loss_k = loss_k + lambdas_k.get("loss_bc", 1.0) * per_net_raw[net_key]["loss_bc"]

            losses_by_net[net_key] = loss_k
            per_net_breakdown[net_key] = {
                "loss_pde": per_net_raw[net_key]["loss_pde"].item(),
                "loss_a": per_net_raw[net_key]["loss_a"].item(),
                "loss_bn": per_net_raw[net_key]["loss_bn"].item(),
                "loss_ht": per_net_raw[net_key]["loss_ht"].item(),
                "loss_bc": per_net_raw[net_key]["loss_bc"].item(),
                "lambdas": dict(lambdas_k),
                "total": loss_k.item()
            }
            if not lambdas_summary:
                lambdas_summary = dict(lambdas_k)

        total_loss = sum(losses_by_net.values(), zero_tensor)
        per_net_losses_log = {k: v.item() for k, v in losses_by_net.items()}
        losses_return = losses_by_net
        raw_return = per_net_raw
    else:
        global_raw = {
            "loss_pde": total_pde_tensor,
            "loss_a": global_if_raw["loss_a"],
            "loss_bn": global_if_raw["loss_bn"],
            "loss_ht": global_if_raw["loss_ht"],
        }
        if enforce_method == 'soft_loss':
            global_raw["loss_bc"] = total_bc_tensor

        curr_lambdas = scheduler.get_weights(step=step, keys=global_raw.keys()) if scheduler is not None else None
        bal_global = balancers.get("global") if balancers else None

        if use_raw_mode:
            global_lambdas = {k: 1.0 for k in global_raw.keys()}
        elif curr_lambdas is not None:
            global_lambdas = curr_lambdas
        elif bal_global is not None:
            if update_relobralo:
                global_lambdas = bal_global.update(global_raw, is_resampling_step=is_resampling_step)
            else:
                global_lambdas = bal_global.get_weights(global_raw.keys())
        else:
            global_lambdas = {k: 1.0 for k in global_raw.keys()}

        total_loss = (
            global_lambdas["loss_pde"] * global_raw["loss_pde"]
            + global_lambdas["loss_a"] * global_raw["loss_a"]
            + global_lambdas["loss_bn"] * global_raw["loss_bn"]
            + global_lambdas["loss_ht"] * global_raw["loss_ht"]
        )
        if enforce_method == 'soft_loss':
            total_loss = total_loss + global_lambdas.get("loss_bc", 1.0) * global_raw["loss_bc"]

        lambdas_summary = dict(global_lambdas)
        per_net_losses_log = {}
        for net_key in net_keys:
            diag_total = (
                global_lambdas["loss_pde"] * per_net_raw[net_key]["loss_pde"]
                + global_lambdas["loss_a"] * per_net_raw[net_key]["loss_a"]
                + global_lambdas["loss_bn"] * per_net_raw[net_key]["loss_bn"]
                + global_lambdas["loss_ht"] * per_net_raw[net_key]["loss_ht"]
            )
            if enforce_method == 'soft_loss':
                diag_total = diag_total + global_lambdas.get("loss_bc", 1.0) * per_net_raw[net_key]["loss_bc"]

            diag_val = diag_total.item()
            per_net_losses_log[net_key] = diag_val
            per_net_breakdown[net_key] = {
                "loss_pde": per_net_raw[net_key]["loss_pde"].item(),
                "loss_a": per_net_raw[net_key]["loss_a"].item(),
                "loss_bn": per_net_raw[net_key]["loss_bn"].item(),
                "loss_ht": per_net_raw[net_key]["loss_ht"].item(),
                "loss_bc": per_net_raw[net_key]["loss_bc"].item(),
                "lambdas": dict(global_lambdas),
                "total": diag_val
            }

        losses_return = {"global": total_loss}
        raw_return = {"global": global_raw}

    training_manager_instance.last_loss_breakdown = {
        "pde_loss": total_pde_tensor.item(),
        "interface_Az": az_if_sum,
        "interface_Bn": bn_if_sum,
        "interface_Ht": ht_if_sum,
        "boundary_loss": total_bc_tensor.item(),
        "weighted_interface": weighted_if_sum,
        "relobralo_lambdas": lambdas_summary,
        "interface_weights": {k: dict(v) for k, v in if_balancer.pair_weights.items()} if if_balancer else {},
        "per_network": per_net_breakdown,
        "per_net_losses": per_net_losses_log,
        "total": total_loss.item()
    }

    if return_raw_components and return_per_network:
        return total_loss, losses_return, raw_return
    if return_raw_components:
        return total_loss, raw_return
    if return_per_network:
        return total_loss, losses_return
    return total_loss