import time
import torch
from training_engine.resolve_domain_net_key import resolve_domain_net_key


def _sync_timer(device, enabled):
    if enabled and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    return time.perf_counter()


SUBNETWORK_LOSS_KEYS = (
    "total",
    "pde",
    "az",
    "bn",
    "ht",
    "bc",
    "raw_pde",
    "raw_az",
    "raw_bn",
    "raw_ht",
    "raw_bc"
)

SUBNETWORK_RATIO_KEYS = (
    "az_ratio",
    "b_ratio",
    "h_ratio",
    "nu_ratio"
)


def build_subnetwork_label_map(model):
    if model is None or not hasattr(model, 'networks'):
        return {}
    domain_map = getattr(model, 'domain_map', {})
    raw_names = {}
    name_counts = {}
    for nk in model.networks.keys():
        dom = domain_map.get(nk)
        base_name = getattr(dom, 'domain_name', nk) if dom is not None else nk
        raw_names[nk] = base_name
        name_counts[base_name] = name_counts.get(base_name, 0) + 1

    label_map = {}
    for nk, base_name in raw_names.items():
        if name_counts[base_name] > 1:
            label_map[nk] = f"{base_name} ({nk})"
        else:
            label_map[nk] = base_name
    return label_map


def materialize_loss_breakdown(training_manager_instance):
    tensors = getattr(training_manager_instance, 'last_loss_tensors', None)
    if not tensors:
        return getattr(training_manager_instance, 'last_loss_breakdown', {})

    ordered_keys = (
        "pde_loss",
        "interface_Az",
        "interface_Bn",
        "interface_Ht",
        "boundary_loss",
        "weighted_interface",
        "total",
        "weighted_az",
        "weighted_bn",
        "weighted_ht",
        "raw_pde_loss",
        "raw_bc_loss"
    )
    present_keys = [k for k in ordered_keys if k in tensors]
    vals = torch.stack([tensors[k] for k in present_keys]).tolist()
    breakdown = {k: v for k, v in zip(present_keys, vals)}
    training_manager_instance.last_loss_breakdown = breakdown
    return breakdown


def materialize_domain_az_breakdown(training_manager_instance):
    az_tensors = getattr(training_manager_instance, 'last_domain_az_tensors', None)
    if not az_tensors:
        return getattr(training_manager_instance, 'last_domain_az_breakdown', {})

    model = getattr(training_manager_instance, 'model', None)
    label_map = build_subnetwork_label_map(model)

    keys = list(az_tensors.keys())
    vals = torch.stack([az_tensors[k] for k in keys]).tolist()
    breakdown = {}
    for k, v in zip(keys, vals):
        label = label_map.get(k, k)
        breakdown[label] = v

    training_manager_instance.last_domain_az_breakdown = breakdown
    return breakdown


def materialize_subnetwork_loss_breakdown(training_manager_instance):
    sub_tensors = getattr(training_manager_instance, 'last_subnetwork_loss_tensors', None)
    if not sub_tensors:
        return getattr(training_manager_instance, 'last_subnetwork_loss_breakdown', {})

    model = getattr(training_manager_instance, 'model', None)
    label_map = build_subnetwork_label_map(model)

    net_keys = list(sub_tensors.keys())
    flat_tensors = []
    for nk in net_keys:
        entry = sub_tensors[nk]
        for metric_key in SUBNETWORK_LOSS_KEYS:
            flat_tensors.append(entry[metric_key])

    if not flat_tensors:
        return {}

    flat_vals = torch.stack(flat_tensors).tolist()
    num_metrics = len(SUBNETWORK_LOSS_KEYS)
    breakdown = {}
    for idx, nk in enumerate(net_keys):
        offset = idx * num_metrics
        label = label_map.get(nk, nk)
        breakdown[label] = {
            metric_key: flat_vals[offset + m_idx]
            for m_idx, metric_key in enumerate(SUBNETWORK_LOSS_KEYS)
        }

    training_manager_instance.last_subnetwork_loss_breakdown = breakdown
    return breakdown


def materialize_subnetwork_norm_ratios(training_manager_instance):
    ratio_tensors = getattr(training_manager_instance, 'last_subnetwork_norm_ratio_tensors', None)
    if not ratio_tensors:
        return getattr(training_manager_instance, 'last_subnetwork_norm_ratios', {})

    model = getattr(training_manager_instance, 'model', None)
    label_map = build_subnetwork_label_map(model)

    net_keys = list(ratio_tensors.keys())
    flat_tensors = []
    for nk in net_keys:
        entry = ratio_tensors[nk]
        for rk in SUBNETWORK_RATIO_KEYS:
            flat_tensors.append(entry[rk])

    if not flat_tensors:
        return {}

    flat_vals = torch.stack(flat_tensors).tolist()
    num_metrics = len(SUBNETWORK_RATIO_KEYS)
    ratios = {}
    for idx, nk in enumerate(net_keys):
        offset = idx * num_metrics
        label = label_map.get(nk, nk)
        ratios[label] = {
            rk: flat_vals[offset + m_idx]
            for m_idx, rk in enumerate(SUBNETWORK_RATIO_KEYS)
        }

    training_manager_instance.last_subnetwork_norm_ratios = ratios
    return ratios


def _compute_decoupled_pair_losses(if_eval, key_a, domain_a, key_b, domain_b, pts, precomputed_geom=None):
    if pts.shape[0] == 0:
        zero = torch.tensor(0.0, device=pts.device, dtype=pts.dtype)
        return (zero, zero, zero), (zero, zero, zero), (zero, zero, zero)

    model = if_eval.electro_magnetic_pinn.pinn_architecture_instance
    if precomputed_geom is not None:
        nx, ny, tx, ty, corner_w, hx_a_star, hy_a_star, hx_b_star, hy_b_star = precomputed_geom
    else:
        nx, ny, tx, ty, corner_w, hx_a_star, hy_a_star, hx_b_star, hy_b_star = if_eval.precompute_pair_geometry(
            domain_a, domain_b, pts
        )

    Az_a = model.forward_network(key_a, pts)
    Az_b = model.forward_network(key_b, pts)

    grad_a = torch.autograd.grad(
        outputs=Az_a,
        inputs=pts,
        grad_outputs=torch.ones_like(Az_a),
        create_graph=True
    )[0]

    grad_b = torch.autograd.grad(
        outputs=Az_b,
        inputs=pts,
        grad_outputs=torch.ones_like(Az_b),
        create_graph=True
    )[0]

    L0 = if_eval.L0
    Bx_a_star = grad_a[:, 1:2] * L0
    By_a_star = -grad_a[:, 0:1] * L0
    Bx_b_star = grad_b[:, 1:2] * L0
    By_b_star = -grad_b[:, 0:1] * L0

    Bn_a_star = Bx_a_star * nx + By_a_star * ny
    Bn_b_star = Bx_b_star * nx + By_b_star * ny

    if hasattr(model, 'nu_networks') and key_a in model.nu_networks:
        nu_a_star = model.forward_nu_network(key_a, pts)
    else:
        B_mag_a_phys = torch.sqrt(Bx_a_star ** 2 + By_a_star ** 2 + 1e-12) * (if_eval.H0 / if_eval.nu0)
        nu_a_star = domain_a.evaluate_reluctivity(pts, B_magnitude_tensor=B_mag_a_phys, is_nonlinear=None) / if_eval.nu0

    if domain_b is not None and getattr(domain_b, 'domain_name', '') != 'background':
        if hasattr(model, 'nu_networks') and key_b in model.nu_networks:
            nu_b_star = model.forward_nu_network(key_b, pts)
        else:
            B_mag_b_phys = torch.sqrt(Bx_b_star ** 2 + By_b_star ** 2 + 1e-12) * (if_eval.H0 / if_eval.nu0)
            nu_b_star = domain_b.evaluate_reluctivity(pts, B_magnitude_tensor=B_mag_b_phys, is_nonlinear=None) / if_eval.nu0
    else:
        nu_b_star = torch.ones_like(nu_a_star)

    Hx_a_star = nu_a_star * Bx_a_star - hx_a_star
    Hy_a_star = nu_a_star * By_a_star - hy_a_star
    Hx_b_star = nu_b_star * Bx_b_star - hx_b_star
    Hy_b_star = nu_b_star * By_b_star - hy_b_star

    Ht_a_star = Hx_a_star * tx + Hy_a_star * ty
    Ht_b_star = Hx_b_star * tx + Hy_b_star * ty

    loss_az_a = torch.mean((Az_a - Az_b.detach()) ** 2)
    loss_bn_a = torch.mean(corner_w * ((Bn_a_star - Bn_b_star.detach()) ** 2))
    loss_ht_a = torch.mean(corner_w * ((Ht_a_star - Ht_b_star.detach()) ** 2))

    loss_az_b = torch.mean((Az_b - Az_a.detach()) ** 2)
    loss_bn_b = torch.mean(corner_w * ((Bn_b_star - Bn_a_star.detach()) ** 2))
    loss_ht_b = torch.mean(corner_w * ((Ht_b_star - Ht_a_star.detach()) ** 2))

    val_det = loss_az_a.detach()
    bn_det = loss_bn_a.detach()
    ht_det = loss_ht_a.detach()

    return (loss_az_a, loss_bn_a, loss_ht_a), (loss_az_b, loss_bn_b, loss_ht_b), (val_det, bn_det, ht_det)


def compute_loss(training_manager_instance, domains_data):
    model = training_manager_instance.model
    device = next(model.parameters()).device
    profile_step = bool(getattr(training_manager_instance, '_profile_this_step', False))
    t_pde_acc = 0.0
    t_if_bg_acc = 0.0
    t_if_shared_acc = 0.0
    t_bc_acc = 0.0
    dummy_param = next(model.parameters())
    zero_tensor = (dummy_param * 0.0).sum()
    zero_det = zero_tensor.detach()

    net_keys = list(model.networks.keys())
    per_domain_components = {
        nk: {
            "pde": zero_tensor,
            "az": zero_tensor,
            "bn": zero_tensor,
            "ht": zero_tensor,
            "bc": zero_tensor
        }
        for nk in net_keys
    }

    total_pde_det = zero_det
    total_az_det = zero_det
    total_bn_det = zero_det
    total_ht_det = zero_det
    total_bc_det = zero_det

    raw_pde_sum = zero_det
    raw_bc_sum = zero_det
    az_if_sum = zero_det
    bn_if_sum = zero_det
    ht_if_sum = zero_det
    weighted_if_sum = zero_det

    domain_pde_raw = {nk: zero_det for nk in net_keys}
    domain_pde_weighted = {nk: zero_det for nk in net_keys}
    domain_az_raw_sums = {nk: zero_det for nk in net_keys}
    domain_az_weighted = {nk: zero_det for nk in net_keys}
    domain_bn_raw = {nk: zero_det for nk in net_keys}
    domain_bn_weighted = {nk: zero_det for nk in net_keys}
    domain_ht_raw = {nk: zero_det for nk in net_keys}
    domain_ht_weighted = {nk: zero_det for nk in net_keys}
    domain_bc_raw = {nk: zero_det for nk in net_keys}
    domain_bc_weighted = {nk: zero_det for nk in net_keys}
    domain_norm_ratios = {
        nk: {rk: zero_det for rk in SUBNETWORK_RATIO_KEYS}
        for nk in net_keys
    }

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
            _t0 = _sync_timer(device, profile_step) if profile_step else 0.0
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

            last_r = getattr(pde_eval, "last_ratios", None)
            if last_r is not None and net_key in domain_norm_ratios:
                for rk in SUBNETWORK_RATIO_KEYS:
                    if rk in last_r:
                        domain_norm_ratios[net_key][rk] = torch.maximum(
                            domain_norm_ratios[net_key][rk], last_r[rk].detach()
                        )

            enable_corner_damp = bool(getattr(domain.training_config, 'enable_pde_corner_damping', True))
            if enable_corner_damp:
                corner_w = data.get("_cached_interior_corner_w")
                if corner_w is None or corner_w.device != device or corner_w.shape[0] != pts.shape[0]:
                    damp_scale = float(getattr(domain.training_config, 'pde_corner_damping_scale', 25.0))
                    damp_power = float(getattr(domain.training_config, 'pde_corner_damping_power', 2.0))
                    corner_w = pde_eval.compute_corner_weights(pts, scale=damp_scale, power=damp_power)
                    data["_cached_interior_corner_w"] = corner_w
                loss_pde_domain = torch.mean(corner_w * (res_pde ** 2))
            else:
                loss_pde_domain = torch.mean(res_pde ** 2)
            w_pde = float(getattr(domain.training_config, 'pde_weight', 1.0))
            weighted_pde_domain = w_pde * loss_pde_domain

            per_domain_components[net_key]["pde"] = per_domain_components[net_key]["pde"] + weighted_pde_domain

            pde_raw_det = loss_pde_domain.detach()
            pde_w_det = weighted_pde_domain.detach()
            raw_pde_sum = raw_pde_sum + pde_raw_det
            total_pde_det = total_pde_det + pde_w_det
            if net_key in domain_pde_raw:
                domain_pde_raw[net_key] = domain_pde_raw[net_key] + pde_raw_det
                domain_pde_weighted[net_key] = domain_pde_weighted[net_key] + pde_w_det
            if profile_step:
                t_pde_acc += (_sync_timer(device, True) - _t0) * 1000.0

        outer_pts = data.get("outer_surface_points", data.get("surface_points"))
        if outer_pts is not None and outer_pts.shape[0] > 0 and net_key != 'background':
            _t0 = _sync_timer(device, profile_step) if profile_step else 0.0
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

            (az_a, bn_a, ht_a), (az_b, bn_b, ht_b), (val_det, bn_det, ht_det) = _compute_decoupled_pair_losses(
                if_eval, net_key, domain, 'background', bg_domain, outer_pts, precomputed_geom=precomputed_geom
            )
            w_if = float(getattr(domain.training_config, 'interface_weight', 1.0))
            w_az = float(getattr(domain.training_config, 'interface_potential_weight', 1.0))
            w_bn = float(getattr(domain.training_config, 'interface_bn_weight', 1.0))
            w_ht = float(getattr(domain.training_config, 'interface_ht_weight', 1.0))

            s_az = w_if * w_az
            s_bn = w_if * w_bn
            s_ht = w_if * w_ht

            per_domain_components[net_key]["az"] = per_domain_components[net_key]["az"] + s_az * az_a
            per_domain_components[net_key]["bn"] = per_domain_components[net_key]["bn"] + s_bn * bn_a
            per_domain_components[net_key]["ht"] = per_domain_components[net_key]["ht"] + s_ht * ht_a

            if 'background' in per_domain_components:
                per_domain_components['background']["az"] = per_domain_components['background']["az"] + s_az * az_b
                per_domain_components['background']["bn"] = per_domain_components['background']["bn"] + s_bn * bn_b
                per_domain_components['background']["ht"] = per_domain_components['background']["ht"] + s_ht * ht_b

            w_az_det = s_az * val_det
            w_bn_det = s_bn * bn_det
            w_ht_det = s_ht * ht_det

            total_az_det = total_az_det + w_az_det
            total_bn_det = total_bn_det + w_bn_det
            total_ht_det = total_ht_det + w_ht_det

            az_if_sum = az_if_sum + val_det
            bn_if_sum = bn_if_sum + bn_det
            ht_if_sum = ht_if_sum + ht_det
            weighted_if_sum = weighted_if_sum + w_az_det + w_bn_det + w_ht_det

            for side_key in (net_key, 'background'):
                if side_key in domain_az_raw_sums:
                    domain_az_raw_sums[side_key] = domain_az_raw_sums[side_key] + 0.5 * val_det
                    domain_az_weighted[side_key] = domain_az_weighted[side_key] + 0.5 * w_az_det
                    domain_bn_raw[side_key] = domain_bn_raw[side_key] + 0.5 * bn_det
                    domain_bn_weighted[side_key] = domain_bn_weighted[side_key] + 0.5 * w_bn_det
                    domain_ht_raw[side_key] = domain_ht_raw[side_key] + 0.5 * ht_det
                    domain_ht_weighted[side_key] = domain_ht_weighted[side_key] + 0.5 * w_ht_det
            if profile_step:
                t_if_bg_acc += (_sync_timer(device, True) - _t0) * 1000.0

    for pair_key, pair_data in shared_dict.items():
        pts = pair_data["interface_points"]
        if pts.shape[0] > 0:
            _t0 = _sync_timer(device, profile_step) if profile_step else 0.0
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
            dom_a = pair_data["domain_a"]
            dom_b = pair_data["domain_b"]

            (az_a, bn_a, ht_a), (az_b, bn_b, ht_b), (val_det, bn_det, ht_det) = _compute_decoupled_pair_losses(
                if_eval, key_a, dom_a, key_b, dom_b, pts, precomputed_geom=precomputed_geom
            )
            w_if = 0.5 * (
                float(getattr(dom_a.training_config, 'interface_weight', 1.0))
                + float(getattr(dom_b.training_config, 'interface_weight', 1.0))
            )
            w_az = 0.5 * (
                float(getattr(dom_a.training_config, 'interface_potential_weight', 1.0))
                + float(getattr(dom_b.training_config, 'interface_potential_weight', 1.0))
            )
            w_bn = 0.5 * (
                float(getattr(dom_a.training_config, 'interface_bn_weight', 1.0))
                + float(getattr(dom_b.training_config, 'interface_bn_weight', 1.0))
            )
            w_ht = 0.5 * (
                float(getattr(dom_a.training_config, 'interface_ht_weight', 1.0))
                + float(getattr(dom_b.training_config, 'interface_ht_weight', 1.0))
            )

            s_az = w_if * w_az
            s_bn = w_if * w_bn
            s_ht = w_if * w_ht

            per_domain_components[key_a]["az"] = per_domain_components[key_a]["az"] + s_az * az_a
            per_domain_components[key_a]["bn"] = per_domain_components[key_a]["bn"] + s_bn * bn_a
            per_domain_components[key_a]["ht"] = per_domain_components[key_a]["ht"] + s_ht * ht_a

            per_domain_components[key_b]["az"] = per_domain_components[key_b]["az"] + s_az * az_b
            per_domain_components[key_b]["bn"] = per_domain_components[key_b]["bn"] + s_bn * bn_b
            per_domain_components[key_b]["ht"] = per_domain_components[key_b]["ht"] + s_ht * ht_b

            w_az_det = s_az * val_det
            w_bn_det = s_bn * bn_det
            w_ht_det = s_ht * ht_det

            total_az_det = total_az_det + w_az_det
            total_bn_det = total_bn_det + w_bn_det
            total_ht_det = total_ht_det + w_ht_det

            az_if_sum = az_if_sum + val_det
            bn_if_sum = bn_if_sum + bn_det
            ht_if_sum = ht_if_sum + ht_det
            weighted_if_sum = weighted_if_sum + w_az_det + w_bn_det + w_ht_det

            for side_key in (key_a, key_b):
                if side_key in domain_az_raw_sums:
                    domain_az_raw_sums[side_key] = domain_az_raw_sums[side_key] + 0.5 * val_det
                    domain_az_weighted[side_key] = domain_az_weighted[side_key] + 0.5 * w_az_det
                    domain_bn_raw[side_key] = domain_bn_raw[side_key] + 0.5 * bn_det
                    domain_bn_weighted[side_key] = domain_bn_weighted[side_key] + 0.5 * w_bn_det
                    domain_ht_raw[side_key] = domain_ht_raw[side_key] + 0.5 * ht_det
                    domain_ht_weighted[side_key] = domain_ht_weighted[side_key] + 0.5 * w_ht_det
            if profile_step:
                t_if_shared_acc += (_sync_timer(device, True) - _t0) * 1000.0

    boundary_obj = getattr(sim_domain, 'boundary', None)
    bc_pts = domains_data.get("boundary_points")

    if boundary_obj is not None and bc_pts is not None and bc_pts.shape[0] > 0:
        _t0 = _sync_timer(device, profile_step) if profile_step else 0.0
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
            w_bc = float(getattr(boundary_obj.training_config, 'boundary_loss_weight', 1.0))
            inv_count = 1.0 / float(total_bc_count)
            for net_key, sub_pts in cached_bc_groups:
                Az_bc_pred = model.forward_network(net_key, sub_pts)
                dom_bc_raw = torch.sum((Az_bc_pred - pot_val_star) ** 2) * inv_count
                dom_bc_w = w_bc * dom_bc_raw
                per_domain_components[net_key]["bc"] = per_domain_components[net_key]["bc"] + dom_bc_w

                dom_bc_raw_det = dom_bc_raw.detach()
                dom_bc_w_det = dom_bc_w.detach()
                raw_bc_sum = raw_bc_sum + dom_bc_raw_det
                total_bc_det = total_bc_det + dom_bc_w_det
                if net_key in domain_bc_raw:
                    domain_bc_raw[net_key] = domain_bc_raw[net_key] + dom_bc_raw_det
                    domain_bc_weighted[net_key] = domain_bc_weighted[net_key] + dom_bc_w_det
        if profile_step:
            t_bc_acc += (_sync_timer(device, True) - _t0) * 1000.0

    if profile_step:
        prev_timings = getattr(training_manager_instance, 'last_task_timings_ms', None)
        if not isinstance(prev_timings, dict):
            prev_timings = {}
        prev_timings.update({
            "forward_pde": t_pde_acc,
            "forward_interface_bg": t_if_bg_acc,
            "forward_interface_shared": t_if_shared_acc,
            "forward_bc": t_bc_acc,
        })
        training_manager_instance.last_task_timings_ms = prev_timings

    total_loss_det = total_pde_det + total_az_det + total_bn_det + total_ht_det + total_bc_det

    subnetwork_loss_tensors = {}
    for nk in net_keys:
        dom_total_w = (
            domain_pde_weighted[nk]
            + domain_az_weighted[nk]
            + domain_bn_weighted[nk]
            + domain_ht_weighted[nk]
            + domain_bc_weighted[nk]
        )
        subnetwork_loss_tensors[nk] = {
            "total": dom_total_w,
            "pde": domain_pde_weighted[nk],
            "az": domain_az_weighted[nk],
            "bn": domain_bn_weighted[nk],
            "ht": domain_ht_weighted[nk],
            "bc": domain_bc_weighted[nk],
            "raw_pde": domain_pde_raw[nk],
            "raw_az": domain_az_raw_sums[nk],
            "raw_bn": domain_bn_raw[nk],
            "raw_ht": domain_ht_raw[nk],
            "raw_bc": domain_bc_raw[nk]
        }

    training_manager_instance.last_domain_az_tensors = domain_az_raw_sums
    training_manager_instance.last_subnetwork_loss_tensors = subnetwork_loss_tensors
    training_manager_instance.last_subnetwork_norm_ratio_tensors = domain_norm_ratios
    training_manager_instance.last_loss_tensors = {
        "pde_loss": total_pde_det,
        "interface_Az": az_if_sum,
        "interface_Bn": bn_if_sum,
        "interface_Ht": ht_if_sum,
        "boundary_loss": total_bc_det,
        "weighted_interface": weighted_if_sum,
        "total": total_loss_det,
        "weighted_az": total_az_det,
        "weighted_bn": total_bn_det,
        "weighted_ht": total_ht_det,
        "raw_pde_loss": raw_pde_sum,
        "raw_bc_loss": raw_bc_sum
    }

    return per_domain_components, total_loss_det
