import torch
from training_engine.resolve_domain_net_key import resolve_domain_net_key


def apply_per_domain_rad(pinn_instance, domains_data):
    """Per-domain Residual-based Adaptive Distribution (RAD).

    Keeps (1 - adaptive_ratio) of each domain's interior points uniform, and
    replaces the remaining adaptive_ratio with candidates sampled with
    probability proportional to corner-damped PDE residual magnitude.
    """
    s_cfg = pinn_instance.sampler_config
    if not bool(getattr(s_cfg, "enable_adaptive_resampling", False)):
        return domains_data

    adaptive_ratio = float(getattr(s_cfg, "adaptive_ratio", 0.25))
    adaptive_ratio = max(0.0, min(0.8, adaptive_ratio))
    if adaptive_ratio <= 0.0:
        return domains_data

    cand_mult = max(2, int(getattr(s_cfg, "adaptive_candidate_multiplier", 3)))
    power = float(getattr(s_cfg, "adaptive_power", 1.0))

    model = pinn_instance.pinn_architecture_instance
    pde_eval = pinn_instance.maxwell_pde_loss_instance
    sim_domain = pinn_instance.simulation_domain_engine_instance
    sampler = pinn_instance.collocation_sampler_instance
    device = next(model.parameters()).device
    bb = (sim_domain.x_boundaries_tuple, sim_domain.y_boundaries_tuple)

    was_training = model.training
    model.eval()
    domains_dict = domains_data.get("domains", domains_data)

    for _, data in domains_dict.items():
        pts_curr = data.get("interior_points")
        domain = data.get("domain_object")
        if pts_curr is None or domain is None or pts_curr.shape[0] < 4:
            continue

        n_total = int(pts_curr.shape[0])
        n_adapt = max(1, int(round(n_total * adaptive_ratio)))
        n_unif = n_total - n_adapt
        if n_unif <= 0:
            continue

        n_cand = max(n_adapt * cand_mult, n_adapt)
        cand_pts = sampler.sample_domain_interior_points(domain, bb, n_cand).to(device).detach()
        if cand_pts.shape[0] <= n_adapt:
            continue

        net_key = resolve_domain_net_key(domain, model)
        cand_req = cand_pts.detach().clone().requires_grad_(True)
        A_z_star = model.forward_network(net_key, cand_req)

        with torch.no_grad():
            nu_phys = domain.evaluate_reluctivity(cand_pts, is_nonlinear=False).detach()
            hx, hy = domain.evaluate_magnetization_vector(cand_pts)
            hx, hy = hx.detach(), hy.detach()
            jz = domain.evaluate_current_density(cand_pts).detach()
            if hasattr(model, "nu_networks") and net_key in model.nu_networks and getattr(domain.physics_config, "is_nonlinear", False):
                nu_star_net = torch.clamp(model.forward_nu_network(net_key, cand_pts), min=1e-6).detach()
            else:
                nu_star_net = None

        res_pde = pde_eval.compute_linear_pde_residual(
            xy=cand_req,
            A_z_star=A_z_star,
            nu_phys=nu_phys,
            J_z=jz,
            H_cx=hx,
            H_cy=hy,
            nu_star_net=nu_star_net,
        ).detach()

        enable_corner_damp = bool(getattr(domain.training_config, "enable_pde_corner_damping", True))
        if enable_corner_damp:
            damp_scale = float(getattr(domain.training_config, "pde_corner_damping_scale", 25.0))
            damp_power = float(getattr(domain.training_config, "pde_corner_damping_power", 2.0))
            corner_w = pde_eval.compute_corner_weights(cand_pts, scale=damp_scale, power=damp_power).detach()
            scores = torch.sqrt(torch.clamp(corner_w, min=0.0)) * torch.abs(res_pde)
        else:
            scores = torch.abs(res_pde)

        scores = torch.nan_to_num(scores.view(-1), nan=0.0, posinf=0.0, neginf=0.0)
        if scores.max().item() <= 0.0:
            continue

        weights = torch.pow(torch.clamp(scores, min=0.0), power) + 1e-12
        probs = weights / weights.sum()
        picked_idx = torch.multinomial(probs, n_adapt, replacement=False)
        pts_adapt = cand_pts[picked_idx].detach()

        pts_unif = pts_curr[:n_unif].to(device).detach()
        data["interior_points"] = torch.cat([pts_unif, pts_adapt], dim=0)
        data.pop("_cached_interior_phys", None)
        data.pop("_cached_interior_corner_w", None)

    if was_training:
        model.train()

    return domains_data
