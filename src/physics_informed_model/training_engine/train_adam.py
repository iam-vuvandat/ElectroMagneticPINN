import math
import time
import torch


def _compute_subnetwork_grad_norm(parameters):
    sq_sum = None
    for param in parameters:
        if param.grad is not None:
            param_sq = torch.sum(param.grad.detach() ** 2)
            sq_sum = param_sq if sq_sum is None else (sq_sum + param_sq)
    if sq_sum is None:
        return 0.0
    return float(torch.sqrt(sq_sum).item())


def train_adam(
    training_manager_instance,
    epochs,
    domains_data,
    dynamic_resampling=False,
    resample_fn=None,
    resample_interval=100,
    lr_begin=None,
    lr_finish=None
):
    model = training_manager_instance.model
    model.train()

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

    enable_lr_bal = bool(getattr(t_cfg, 'enable_subnetwork_lr_balancing', True))
    lr_ema_beta = float(getattr(t_cfg, 'subnetwork_lr_ema_beta', 0.1))
    lr_bal_power = float(getattr(t_cfg, 'subnetwork_lr_balance_power', 0.5))
    lr_min_scale = float(getattr(t_cfg, 'subnetwork_lr_min_scale', 0.1))
    lr_max_scale = float(getattr(t_cfg, 'subnetwork_lr_max_scale', 10.0))

    group_by_net_key = {}
    for pg in training_manager_instance.optimizer_adam.param_groups:
        pg['initial_lr'] = base_lr
        pg['lr'] = base_lr
        nk = pg.get('net_key')
        if nk is not None:
            group_by_net_key[nk] = pg

    total_iters = max(int(epochs), 1)

    domain_map = getattr(model, 'domain_map', {})
    net_labels = {}
    for nk in model.networks.keys():
        dom = domain_map.get(nk)
        net_labels[nk] = getattr(dom, 'domain_name', nk) if dom is not None else nk

    ema_grad_norms = {}
    current_lr_scales = {nk: 1.0 for nk in model.networks.keys()}
    window_raw_grad_max = {nk: 0.0 for nk in model.networks.keys()}
    window_clip_hits = {nk: 0 for nk in model.networks.keys()}
    window_steps = 0

    stop_reason = f"completed all {epochs} epochs"
    non_finite_streak = 0
    training_manager_instance.completed_adam_epochs = 0

    for epoch in range(epochs):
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
        step_raw_norms = {}
        for nk, sub_net in model.networks.items():
            if max_clip_norm > 0.0:
                raw_norm = float(torch.nn.utils.clip_grad_norm_(sub_net.parameters(), max_norm=max_clip_norm).item())
                if raw_norm > max_clip_norm:
                    window_clip_hits[nk] += 1
            else:
                raw_norm = _compute_subnetwork_grad_norm(sub_net.parameters())
            step_raw_norms[nk] = raw_norm
            if raw_norm > window_raw_grad_max[nk]:
                window_raw_grad_max[nk] = raw_norm

        progress = min(max(float(epoch) / float(total_iters), 0.0), 1.0)
        scheduled_lr = eta_min + 0.5 * (base_lr - eta_min) * (1.0 + math.cos(math.pi * progress))

        if enable_lr_bal and len(group_by_net_key) > 1:
            for nk, r_norm in step_raw_norms.items():
                if math.isfinite(r_norm) and r_norm > 1e-14:
                    if nk not in ema_grad_norms:
                        ema_grad_norms[nk] = r_norm
                    else:
                        ema_grad_norms[nk] = (1.0 - lr_ema_beta) * ema_grad_norms[nk] + lr_ema_beta * r_norm

            valid_emas = [v for v in ema_grad_norms.values() if v > 1e-14]
            if valid_emas:
                g_ref = math.exp(sum(math.log(max(v, 1e-12)) for v in valid_emas) / float(len(valid_emas)))
            else:
                g_ref = 1.0

            for nk, pg in group_by_net_key.items():
                g_val = ema_grad_norms.get(nk, g_ref)
                if g_val > 1e-14:
                    scale_m = (g_ref / g_val) ** lr_bal_power
                    scale_m = max(lr_min_scale, min(lr_max_scale, scale_m))
                else:
                    scale_m = 1.0
                pg['lr'] = scheduled_lr * scale_m
                current_lr_scales[nk] = scale_m
        else:
            for pg in training_manager_instance.optimizer_adam.param_groups:
                pg['lr'] = scheduled_lr
            for nk in current_lr_scales:
                current_lr_scales[nk] = 1.0

        training_manager_instance.last_subnetwork_lr_scales = dict(current_lr_scales)
        training_manager_instance.optimizer_adam.step()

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

        if need_breakdown:
            bd = training_manager_instance.get_loss_breakdown()
            current_loss_value = bd["total"]
        else:
            bd = None
            current_loss_value = loss.item() if target_loss_threshold is not None else None

        if training_manager_instance.visualizer:
            training_manager_instance.visualizer.record_history(
                training_manager_instance.global_step,
                current_loss_value,
                loss_breakdown=bd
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
            bc_val = bd.get('boundary_loss', 0.0)
            az_dom_bd = training_manager_instance.get_domain_az_breakdown()
            az_dom_str = ", ".join(f"{k}={v:.2e}" for k, v in az_dom_bd.items())
            denom_steps = max(window_steps, 1)
            grad_str = ", ".join(
                f"{net_labels[nk]}={window_raw_grad_max[nk]:.2e}({100.0 * window_clip_hits[nk] / denom_steps:.0f}%)"
                for nk in model.networks.keys()
            )
            lr_scale_part = ""
            if enable_lr_bal and len(group_by_net_key) > 1:
                lr_s_str = ", ".join(f"{net_labels[nk]}={current_lr_scales[nk]:.2f}x" for nk in model.networks.keys())
                lr_scale_part = f" | lr_scales[{lr_s_str}]"
            print(
                f"Adam epoch {epoch + 1:05d} | lr = {scheduled_lr:.2e} | total = {current_loss_value:.4e} | "
                f"pde = {bd.get('pde_loss', 0.0):.3e} | "
                f"interface(Az/Bn/Ht) = {bd.get('interface_Az', 0.0):.2e}/{bd.get('interface_Bn', 0.0):.2e}/{bd.get('interface_Ht', 0.0):.2e} | "
                f"boundary = {bc_val:.2e} | Az_domains[{az_dom_str}] | "
                f"grad_raw_max[{grad_str}]{lr_scale_part} | time = {epoch_elapsed * 1000.0:.2f} ms"
            )
            for nk in model.networks.keys():
                window_raw_grad_max[nk] = 0.0
                window_clip_hits[nk] = 0
            window_steps = 0

        if training_manager_instance.visualizer and (
            is_vis_frame_step
            or reached_target
        ):
            if bd is None:
                bd = training_manager_instance.get_loss_breakdown()
                current_loss_value = bd["total"]
            training_manager_instance.visualizer.save_frame(
                training_manager_instance.global_step,
                current_loss_value,
                domains_data,
                loss_breakdown=bd,
                fpi_step=getattr(training_manager_instance, 'current_fpi_step', 0)
            )

        if reached_target:
            stop_reason = f"stopped early at epoch {epoch + 1}: total loss ({current_loss_value:.4e}) reached target threshold ({float(target_loss_threshold):.4e})"
            break

    print(f"Adam optimization finished ({stop_reason}).")
    return domains_data
