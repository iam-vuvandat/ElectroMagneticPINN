import math
import time
import torch
import torch.optim as optim
from training_engine.compute_loss import build_subnetwork_label_map


def _compute_subnetwork_grad_norm(parameters):
    sq_sum = None
    for param in parameters:
        if param.grad is not None:
            param_sq = torch.sum(param.grad.detach() ** 2)
            sq_sum = param_sq if sq_sum is None else (sq_sum + param_sq)
    if sq_sum is None:
        return 0.0
    return float(torch.sqrt(sq_sum).item())


def _compute_subnetwork_grad_mean_tensor(parameters, device):
    abs_sum = None
    total_numel = 0
    for param in parameters:
        if param.grad is not None:
            param_abs = torch.sum(torch.abs(param.grad.detach()))
            abs_sum = param_abs if abs_sum is None else (abs_sum + param_abs)
            total_numel += param.grad.numel()
    if abs_sum is None or total_numel == 0:
        return torch.tensor(0.0, device=device)
    return abs_sum / float(total_numel)


def train_adam(
    training_manager_instance,
    epochs,
    domains_data,
    dynamic_resampling=False,
    resample_fn=None,
    resample_interval=100,
    lr_begin=None,
    lr_finish=None,
    enable_mu_r_continuation=None,
    mu_r_continuation_start=None,
    mu_r_continuation_ratio=None
):
    model = training_manager_instance.model
    model.train()
    device = next(model.parameters()).device

    if hasattr(model, 'nu_networks'):
        for p in model.nu_networks.parameters():
            p.requires_grad_(False)

    pinn = training_manager_instance.electro_magnetic_pinn
    t_cfg = getattr(pinn, 'training_config', None)

    default_lr_begin = float(getattr(t_cfg, 'adam_learning_rate', training_manager_instance.base_learning_rate_adam))
    default_lr_finish = float(getattr(t_cfg, 'adam_eta_min', 1e-6))

    base_lr = float(lr_begin) if lr_begin is not None else default_lr_begin
    eta_min = float(lr_finish) if lr_finish is not None else default_lr_finish

    max_clip_norm = float(getattr(t_cfg, 'grad_clip_max_norm', 1.0))
    max_non_finite_streak = int(getattr(t_cfg, 'max_non_finite_streak', 5))
    log_interval = int(getattr(t_cfg, 'adam_log_interval', 100))
    target_loss_threshold = getattr(
        t_cfg,
        'target_loss_threshold',
        getattr(training_manager_instance, 'target_loss_threshold', None)
    )

    for param_group in training_manager_instance.optimizer_adam.param_groups:
        param_group['initial_lr'] = base_lr
        param_group['lr'] = base_lr

    total_iters = max(int(epochs), 1)
    scheduler_adam = optim.lr_scheduler.CosineAnnealingLR(
        training_manager_instance.optimizer_adam,
        T_max=total_iters,
        eta_min=eta_min
    )

    net_keys = list(model.networks.keys())
    net_labels = build_subnetwork_label_map(model)

    window_raw_grad_max = {nk: 0.0 for nk in net_keys}
    window_clip_hits = {nk: 0 for nk in net_keys}
    window_grad_mean_sum = {nk: torch.tensor(0.0, device=device) for nk in net_keys}
    window_steps = 0

    current_fpi = int(getattr(training_manager_instance, 'current_fpi_step', 0))
    if enable_mu_r_continuation is None:
        enable_mu_r_continuation = bool(getattr(t_cfg, 'enable_mu_r_continuation', False)) and (current_fpi == 0)
    else:
        enable_mu_r_continuation = bool(enable_mu_r_continuation) and (current_fpi == 0)

    if mu_r_continuation_start is None:
        mu_r_cont_start = float(getattr(t_cfg, 'mu_r_continuation_start', 10.0))
    else:
        mu_r_cont_start = float(mu_r_continuation_start)

    if mu_r_continuation_ratio is None:
        mu_r_cont_ratio = float(getattr(t_cfg, 'mu_r_continuation_ratio', 0.5))
    else:
        mu_r_cont_ratio = float(mu_r_continuation_ratio)

    mu_r_cont_epochs = max(1, int(epochs * max(min(mu_r_cont_ratio, 1.0), 0.0)))
    cont_targets = {}
    if enable_mu_r_continuation:
        sim_domain = pinn.simulation_domain_engine_instance
        vacuum_nu = 795774.715459
        nu0_val = float(sim_domain.nu0)
        for nk, dom in getattr(model, 'domain_map', {}).items():
            if nk == 'background':
                continue
            target_mu_r = float(getattr(dom.physics_config, 'relative_permeability', 1.0))
            if getattr(dom.physics_config, 'is_nonlinear', False) and target_mu_r > mu_r_cont_start:
                cont_targets[nk] = (mu_r_cont_start, target_mu_r, vacuum_nu / nu0_val)
        if cont_targets:
            target_summary = ", ".join(f"{net_labels.get(nk, nk)}:{v[0]:.2g}->{v[1]:.2g}" for nk, v in cont_targets.items())
            print(f"Continuous log-scale mu_r continuation enabled over {mu_r_cont_epochs} epochs: [{target_summary}]")
        else:
            enable_mu_r_continuation = False

    stop_reason = f"completed all {epochs} epochs"
    non_finite_streak = 0
    training_manager_instance.completed_adam_epochs = 0

    for epoch in range(epochs):
        active_mu_r_log = {}
        if enable_mu_r_continuation:
            progress = min(float(epoch) / float(max(mu_r_cont_epochs - 1, 1)), 1.0)
            overrides = {}
            for nk, (mu_s, mu_t, vac_ratio) in cont_targets.items():
                curr_mu = math.exp(math.log(max(mu_s, 1e-6)) + progress * (math.log(max(mu_t, 1e-6)) - math.log(max(mu_s, 1e-6))))
                overrides[nk] = vac_ratio / max(curr_mu, 1e-6)
                active_mu_r_log[net_labels.get(nk, nk)] = curr_mu
            model.active_nu_star_overrides = overrides
        else:
            model.active_nu_star_overrides = None
        epoch_start_time = time.perf_counter()
        training_manager_instance.global_step += 1

        if dynamic_resampling and resample_fn and epoch > 0 and epoch % resample_interval == 0:
            domains_data = resample_fn()
            print(f"Adam epoch {epoch + 1:05d} | resampled collocation points")

        training_manager_instance.optimizer_adam.zero_grad(set_to_none=True)
        loss = training_manager_instance.compute_loss(domains_data)

        if not torch.isfinite(loss):
            non_finite_streak += 1
            print(
                f"Adam epoch {epoch + 1:05d} | warning: non-finite loss detected "
                f"(streak {non_finite_streak}/{max_non_finite_streak})"
            )
            if non_finite_streak >= max_non_finite_streak:
                stop_reason = f"stopped early due to non-finite loss (NaN or Inf) for {max_non_finite_streak} consecutive steps"
                break
            continue
        non_finite_streak = 0

        loss.backward()

        window_steps += 1
        step_grad_mean_tensors = {}
        for nk, sub_net in model.networks.items():
            sub_params = list(sub_net.parameters())
            grad_mean_t = _compute_subnetwork_grad_mean_tensor(sub_params, device)
            step_grad_mean_tensors[nk] = grad_mean_t
            window_grad_mean_sum[nk] = window_grad_mean_sum[nk] + grad_mean_t

            if max_clip_norm > 0.0:
                raw_norm = float(torch.nn.utils.clip_grad_norm_(sub_params, max_norm=max_clip_norm).item())
                if raw_norm > max_clip_norm:
                    window_clip_hits[nk] += 1
            else:
                raw_norm = _compute_subnetwork_grad_norm(sub_params)
            if raw_norm > window_raw_grad_max[nk]:
                window_raw_grad_max[nk] = raw_norm

        training_manager_instance.optimizer_adam.step()
        scheduler_adam.step()

        epoch_elapsed = time.perf_counter() - epoch_start_time
        training_manager_instance.completed_adam_epochs = epoch + 1

        is_log_step = ((epoch + 1) == 1 or (epoch + 1) % log_interval == 0)
        is_vis_frame_step = (
            training_manager_instance.visualizer is not None
            and (epoch + 1) % training_manager_instance.visualizer_update_interval == 0
        )
        need_breakdown = (
            is_log_step
            or is_vis_frame_step
            or training_manager_instance.visualizer is not None
        )

        sub_loss_bd = None
        sub_grad_mean = None
        sub_norm_ratios = None

        if need_breakdown:
            bd = training_manager_instance.get_loss_breakdown()
            current_loss_value = bd["total"]
            sub_loss_bd = training_manager_instance.get_subnetwork_loss_breakdown()
            sub_norm_ratios = training_manager_instance.get_subnetwork_norm_ratios()
            if net_keys:
                gm_vals = torch.stack([step_grad_mean_tensors[nk] for nk in net_keys]).tolist()
                sub_grad_mean = {net_labels[nk]: val for nk, val in zip(net_keys, gm_vals)}
            else:
                sub_grad_mean = {}
            training_manager_instance.last_subnetwork_grad_mean = sub_grad_mean
        else:
            bd = None
            current_loss_value = loss.item() if target_loss_threshold is not None else None

        if training_manager_instance.visualizer:
            training_manager_instance.visualizer.record_history(
                training_manager_instance.global_step,
                current_loss_value,
                loss_breakdown=bd,
                subnetwork_loss_breakdown=sub_loss_bd,
                subnetwork_grad_mean=sub_grad_mean,
                subnetwork_norm_ratios=sub_norm_ratios
            )

        reached_target = (
            target_loss_threshold is not None
            and current_loss_value is not None
            and current_loss_value <= float(target_loss_threshold)
        )

        if is_log_step or reached_target:
            if bd is None:
                bd = training_manager_instance.get_loss_breakdown()
                current_loss_value = bd["total"]
            if sub_loss_bd is None:
                sub_loss_bd = training_manager_instance.get_subnetwork_loss_breakdown()
            if sub_norm_ratios is None:
                sub_norm_ratios = training_manager_instance.get_subnetwork_norm_ratios()
            if sub_grad_mean is None:
                if net_keys:
                    gm_vals = torch.stack([step_grad_mean_tensors[nk] for nk in net_keys]).tolist()
                    sub_grad_mean = {net_labels[nk]: val for nk, val in zip(net_keys, gm_vals)}
                else:
                    sub_grad_mean = {}
                training_manager_instance.last_subnetwork_grad_mean = sub_grad_mean

            bc_val = bd.get('boundary_loss', 0.0)
            current_lr = training_manager_instance.optimizer_adam.param_groups[0]['lr']
            az_dom_bd = training_manager_instance.get_domain_az_breakdown()
            az_dom_str = ", ".join(f"{k}={v:.2e}" for k, v in az_dom_bd.items())
            denom_steps = max(window_steps, 1)
            grad_str = ", ".join(
                f"{net_labels[nk]}={window_raw_grad_max[nk]:.2e}({100.0 * window_clip_hits[nk] / denom_steps:.0f}%)"
                for nk in net_keys
            )
            mu_cont_str = ""
            if active_mu_r_log:
                mu_cont_str = " | mu_r_cont[" + ", ".join(f"{k}={v:.2f}" for k, v in active_mu_r_log.items()) + "]"
            print(
                f"Adam epoch {epoch + 1:05d} | lr = {current_lr:.2e}{mu_cont_str} | total = {current_loss_value:.4e} | "
                f"pde = {bd.get('pde_loss', 0.0):.3e} | "
                f"interface(Az/Bn/Ht) = {bd.get('interface_Az', 0.0):.2e}/{bd.get('interface_Bn', 0.0):.2e}/{bd.get('interface_Ht', 0.0):.2e} | "
                f"boundary = {bc_val:.2e} | Az_domains[{az_dom_str}] | "
                f"grad_raw_max[{grad_str}] | time = {epoch_elapsed * 1000.0:.2f} ms"
            )
            if net_keys:
                win_gm_vals = torch.stack([window_grad_mean_sum[nk] / float(denom_steps) for nk in net_keys]).tolist()
                for nk, win_gm in zip(net_keys, win_gm_vals):
                    lbl = net_labels[nk]
                    s_bd = sub_loss_bd.get(lbl, {})
                    s_rt = sub_norm_ratios.get(lbl, {})
                    cur_gm = sub_grad_mean.get(lbl, 0.0)
                    print(
                        f"  [subnetwork: {lbl}] total = {s_bd.get('total', 0.0):.3e} | "
                        f"pde = {s_bd.get('pde', 0.0):.3e} (raw = {s_bd.get('raw_pde', 0.0):.3e}) | "
                        f"if_w(Az/Bn/Ht) = {s_bd.get('az', 0.0):.2e}/{s_bd.get('bn', 0.0):.2e}/{s_bd.get('ht', 0.0):.2e} | "
                        f"bc = {s_bd.get('bc', 0.0):.2e} | "
                        f"grad_mean = {cur_gm:.2e} (win_avg = {win_gm:.2e}) | "
                        f"norm_max(Az*/B*/H*/nu*) = {s_rt.get('az_ratio', 0.0):.2e}/{s_rt.get('b_ratio', 0.0):.2e}/"
                        f"{s_rt.get('h_ratio', 0.0):.2e}/{s_rt.get('nu_ratio', 0.0):.2e}"
                    )
            for nk in net_keys:
                window_raw_grad_max[nk] = 0.0
                window_clip_hits[nk] = 0
                window_grad_mean_sum[nk] = torch.tensor(0.0, device=device)
            window_steps = 0

        if training_manager_instance.visualizer and (
            is_vis_frame_step
            or reached_target
        ):
            if bd is None:
                bd = training_manager_instance.get_loss_breakdown()
                current_loss_value = bd["total"]
            if sub_loss_bd is None:
                sub_loss_bd = training_manager_instance.get_subnetwork_loss_breakdown()
            if sub_norm_ratios is None:
                sub_norm_ratios = training_manager_instance.get_subnetwork_norm_ratios()
            if sub_grad_mean is None:
                sub_grad_mean = training_manager_instance.get_subnetwork_grad_mean()
            training_manager_instance.visualizer.save_frame(
                training_manager_instance.global_step,
                current_loss_value,
                domains_data,
                loss_breakdown=bd,
                fpi_step=getattr(training_manager_instance, 'current_fpi_step', 0),
                subnetwork_loss_breakdown=sub_loss_bd,
                subnetwork_grad_mean=sub_grad_mean,
                subnetwork_norm_ratios=sub_norm_ratios
            )

        if reached_target:
            stop_reason = f"stopped early at epoch {epoch + 1}: total loss ({current_loss_value:.4e}) reached target threshold ({float(target_loss_threshold):.4e})"
            break

    model.active_nu_star_overrides = None
    print(f"Adam optimization finished ({stop_reason}).")
    return domains_data
