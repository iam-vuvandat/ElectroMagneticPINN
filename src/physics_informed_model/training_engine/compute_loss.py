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
        tensors["total"]
    ]).tolist()

    breakdown = {
        "pde_loss": vals[0],
        "interface_Az": vals[1],
        "interface_Bn": vals[2],
        "interface_Ht": vals[3],
        "boundary_loss": vals[4],
        "weighted_interface": vals[5],
        "total": vals[6]
    }
    training_manager_instance.last_loss_breakdown = breakdown
    return breakdown


def materialize_domain_az_breakdown(training_manager_instance):
    az_tensors = getattr(training_manager_instance, 'last_domain_az_tensors', None)
    if not az_tensors:
        return getattr(training_manager_instance, 'last_domain_az_breakdown', {})

    model = getattr(training_manager_instance, 'model', None)
    domain_map = getattr(model, 'domain_map', {}) if model is not None else {}

    keys = list(az_tensors.keys())
    vals = torch.stack([az_tensors[k] for k in keys]).tolist()
    breakdown = {}
    for k, v in zip(keys, vals):
        dom = domain_map.get(k)
        label = getattr(dom, 'domain_name', k) if dom is not None else k
        breakdown[label] = v

    training_manager_instance.last_domain_az_breakdown = breakdown
    return breakdown


def compute_loss(training_manager_instance, domains_data):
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
    weighted_if_sum = zero_tensor.detach()

    domain_az_raw_sums = {nk: zero_tensor.detach() for nk in model.networks.keys()}

    domains_dict = domains_data.get("domains", domains_data)
    shared_dict = domains_data.get("shared_interfaces", {})
    pinn = training_manager_instance.electro_magnetic_pinn
    t_cfg = getattr(pinn, 'training_config', None)
    use_ntk_w = bool(getattr(t_cfg, 'enable_ntk_weight_adaptation', False))
    ntk_tracker = getattr(training_manager_instance, 'ntk_tracker', None)
    ntk_w = ntk_tracker.weights if (use_ntk_w and ntk_tracker is not None) else {}

    sim_domain = pinn.simulation_domain_engine_instance
    bg_domain = sim_domain.background_domain
    if_eval = training_manager_instance.interface_evaluator
    pde_eval = training_manager_instance.pde_evaluator

    ntk_w_az = float(ntk_w.get("interface_Az", 1.0))
    ntk_w_bn = float(ntk_w.get("interface_Bn", 1.0))
    ntk_w_ht = float(ntk_w.get("interface_Ht", 1.0))
    ntk_w_bc = float(ntk_w.get("boundary", 1.0))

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
            w_pde_base = float(getattr(domain.training_config, 'pde_weight', 1.0))
            w_pde_ntk = float(ntk_w.get(f"pde:{net_key}", 1.0))
            total_pde_tensor = total_pde_tensor + (w_pde_base * w_pde_ntk * loss_pde_domain)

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
            w_az = float(getattr(domain.training_config, 'interface_potential_weight', 1.0)) * ntk_w_az
            w_bn = float(getattr(domain.training_config, 'interface_bn_weight', 1.0)) * ntk_w_bn
            w_ht = float(getattr(domain.training_config, 'interface_ht_weight', 1.0)) * ntk_w_ht

            total_az_tensor = total_az_tensor + (w_if * w_az * val_l)
            total_bn_tensor = total_bn_tensor + (w_if * w_bn * bn_l)
            total_ht_tensor = total_ht_tensor + (w_if * w_ht * ht_l)

            val_det = val_l.detach()
            az_if_sum = az_if_sum + val_det
            bn_if_sum = bn_if_sum + bn_l.detach()
            ht_if_sum = ht_if_sum + ht_l.detach()
            weighted_if_sum = weighted_if_sum + (w_if * (w_az * val_l + w_bn * bn_l + w_ht * ht_l)).detach()

            if net_key in domain_az_raw_sums:
                domain_az_raw_sums[net_key] = domain_az_raw_sums[net_key] + 0.5 * val_det
            if 'background' in domain_az_raw_sums:
                domain_az_raw_sums['background'] = domain_az_raw_sums['background'] + 0.5 * val_det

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

            key_a = pair_data["key_a"]
            key_b = pair_data["key_b"]
            _, val_l, bn_l, ht_l = if_eval._compute_pair_components(
                key_a=key_a, domain_a=pair_data["domain_a"],
                key_b=key_b, domain_b=pair_data["domain_b"],
                pts=pts, precomputed_geom=precomputed_geom
            )
            dom_a = pair_data["domain_a"]
            dom_b = pair_data["domain_b"]
            w_if = 0.5 * (
                float(getattr(dom_a.training_config, 'interface_weight', 1.0))
                + float(getattr(dom_b.training_config, 'interface_weight', 1.0))
            )
            w_az = 0.5 * (
                float(getattr(dom_a.training_config, 'interface_potential_weight', 1.0))
                + float(getattr(dom_b.training_config, 'interface_potential_weight', 1.0))
            ) * ntk_w_az
            w_bn = 0.5 * (
                float(getattr(dom_a.training_config, 'interface_bn_weight', 1.0))
                + float(getattr(dom_b.training_config, 'interface_bn_weight', 1.0))
            ) * ntk_w_bn
            w_ht = 0.5 * (
                float(getattr(dom_a.training_config, 'interface_ht_weight', 1.0))
                + float(getattr(dom_b.training_config, 'interface_ht_weight', 1.0))
            ) * ntk_w_ht

            total_az_tensor = total_az_tensor + (w_if * w_az * val_l)
            total_bn_tensor = total_bn_tensor + (w_if * w_bn * bn_l)
            total_ht_tensor = total_ht_tensor + (w_if * w_ht * ht_l)

            val_det = val_l.detach()
            az_if_sum = az_if_sum + val_det
            bn_if_sum = bn_if_sum + bn_l.detach()
            ht_if_sum = ht_if_sum + ht_l.detach()
            weighted_if_sum = weighted_if_sum + (w_if * (w_az * val_l + w_bn * bn_l + w_ht * ht_l)).detach()

            if key_a in domain_az_raw_sums:
                domain_az_raw_sums[key_a] = domain_az_raw_sums[key_a] + 0.5 * val_det
            if key_b in domain_az_raw_sums:
                domain_az_raw_sums[key_b] = domain_az_raw_sums[key_b] + 0.5 * val_det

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
            w_bc = float(getattr(boundary_obj.training_config, 'boundary_loss_weight', 1.0)) * ntk_w_bc
            total_bc_tensor = w_bc * raw_bc_loss

    total_loss = (
        total_pde_tensor
        + total_az_tensor
        + total_bn_tensor
        + total_ht_tensor
        + total_bc_tensor
    )

    training_manager_instance.last_domain_az_tensors = domain_az_raw_sums
    training_manager_instance.last_loss_tensors = {
        "pde_loss": total_pde_tensor.detach(),
        "interface_Az": az_if_sum,
        "interface_Bn": bn_if_sum,
        "interface_Ht": ht_if_sum,
        "boundary_loss": total_bc_tensor.detach(),
        "weighted_interface": weighted_if_sum,
        "total": total_loss.detach()
    }

    return total_loss
