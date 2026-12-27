import time
import torch
import torch.optim as optim
from training_engine.compute_loss import build_subnetwork_label_map


def _sync_timer(device, enabled):
    if enabled and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    return time.perf_counter()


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


def _apply_pcgrad_to_subnetwork(active_losses, sub_params, eps=1e-12, enable_grad_norm_balance=True, max_scale=100.0):
    num_tasks = len(active_losses)
    if num_tasks == 0:
        return False

    grads_per_task = []
    for task_idx, loss_t in enumerate(active_losses):
        retain = task_idx < (num_tasks - 1)
        g_list = torch.autograd.grad(
            outputs=loss_t,
            inputs=sub_params,
            retain_graph=retain,
            allow_unused=True
        )
        flat_parts = []
        for g, p in zip(g_list, sub_params):
            if g is None:
                flat_parts.append(torch.zeros(p.numel(), device=p.device, dtype=p.dtype))
            else:
                flat_parts.append(g.detach().reshape(-1))
        grads_per_task.append(torch.cat(flat_parts, dim=0))

    if enable_grad_norm_balance and num_tasks > 1:
        norms = [torch.linalg.norm(g) for g in grads_per_task]
        valid_norms = [n for n in norms if n.item() > eps]
        if len(valid_norms) > 1:
            target_norm = torch.stack(valid_norms).mean()
            balanced_grads = []
            for g, n in zip(grads_per_task, norms):
                if n.item() > eps:
                    scale = torch.clamp(target_norm / (n + eps), min=1.0 / max_scale, max=max_scale)
                    balanced_grads.append(g * scale)
                else:
                    balanced_grads.append(g)
            grads_per_task = balanced_grads

    if num_tasks > 1:
        pc_grads = [g.clone() for g in grads_per_task]
        order = torch.randperm(num_tasks).tolist()
        for i in range(num_tasks):
            for j in order:
                if i == j:
                    continue
                g_i = pc_grads[i]
                g_j = grads_per_task[j]
                dot_ij = torch.dot(g_i, g_j)
                if dot_ij.item() < 0.0:
                    denom = torch.dot(g_j, g_j) + eps
                    pc_grads[i] = g_i - (dot_ij / denom) * g_j
        merged_flat = torch.stack(pc_grads, dim=0).sum(dim=0)
    else:
        merged_flat = grads_per_task[0]

    offset = 0
    for p in sub_params:
        n = p.numel()
        p.grad = merged_flat[offset:offset + n].view_as(p).clone()
        offset += n

    return True


def train_adam(
    training_manager_instance,
    epochs,
    domains_data,
    dynamic_resampling=False,
    resample_fn=None,
    resample_interval=100,
    lr_begin=None,
    lr_finish=None,
    lr_scheduler_type=None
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
    default_scheduler_type = str(getattr(t_cfg, 'adam_lr_scheduler', 'cosine'))

    base_lr = float(lr_begin) if lr_begin is not None else default_lr_begin
    eta_min = float(lr_finish) if lr_finish is not None else default_lr_finish
    scheduler_mode = str(lr_scheduler_type if lr_scheduler_type is not None else default_scheduler_type).strip().lower()

    max_clip_norm = float(getattr(t_cfg, 'grad_clip_max_norm', 1.0))
    max_non_finite_streak = int(getattr(t_cfg, 'max_non_finite_streak', 5))
    log_interval = int(getattr(t_cfg, 'adam_log_interval', 100))
    enable_pcgrad = bool(getattr(t_cfg, 'enable_pcgrad', True))
    enable_task_profiling = bool(getattr(t_cfg, 'enable_task_profiling', True))
    enable_grad_norm_balance = bool(getattr(t_cfg, 'enable_grad_norm_balance', True))
    grad_norm_max_scale = float(getattr(t_cfg, 'grad_norm_max_scale', 100.0))
    target_loss_threshold = getattr(
        t_cfg,
        'target_loss_threshold',
        getattr(training_manager_instance, 'target_loss_threshold', None)
    )

    net_keys = list(model.networks.keys())
    net_labels = build_subnetwork_label_map(model)

    total_iters = max(int(epochs), 1)
    schedulers_adam = {}
    for nk in net_keys:
        opt_k = training_manager_instance.optimizers_adam[nk]
        for param_group in opt_k.param_groups:
            param_group['initial_lr'] = base_lr
            param_group['lr'] = base_lr
        if scheduler_mode == 'linear':
            end_factor = eta_min / base_lr if base_lr > 0.0 else 1.0
            end_factor = max(min(end_factor, 1.0), 1e-12)
            schedulers_adam[nk] = optim.lr_scheduler.LinearLR(
                opt_k,
                start_factor=1.0,
                end_factor=end_factor,
                total_iters=total_iters
            )
        elif scheduler_mode == 'constant':
            schedulers_adam[nk] = optim.lr_scheduler.LambdaLR(
                opt_k,
                lr_lambda=lambda _step: 1.0
            )
        else:
            schedulers_adam[nk] = optim.lr_scheduler.CosineAnnealingLR(
                opt_k,
                T_max=total_iters,
                eta_min=eta_min
            )

    sub_params_map = {nk: list(model.networks[nk].parameters()) for nk in net_keys}

    window_raw_grad_max = {nk: 0.0 for nk in net_keys}
    window_clip_hits = {nk: 0 for nk in net_keys}
    window_grad_mean_sum = {nk: torch.tensor(0.0, device=device) for nk in net_keys}
    window_steps = 0

    stop_reason = f"completed all {epochs} epochs"
    non_finite_streak = 0
    training_manager_instance.completed_adam_epochs = 0

    for epoch in range(epochs):
        epoch_start_time = time.perf_counter()
        training_manager_instance.global_step += 1

        is_log_step = ((epoch + 1) == 1 or (epoch + 1) % log_interval == 0)
        is_vis_frame_step = (
            training_manager_instance.visualizer is not None
            and (epoch + 1) % training_manager_instance.visualizer_update_interval == 0
        )
        profile_this_step = bool(enable_task_profiling and (is_log_step or is_vis_frame_step))
        training_manager_instance._profile_this_step = profile_this_step

        t_resample_ms = 0.0
        if dynamic_resampling and resample_fn and epoch > 0 and epoch % resample_interval == 0:
            _t_rs = _sync_timer(device, profile_this_step) if profile_this_step else 0.0
            domains_data = resample_fn()
            if profile_this_step:
                t_resample_ms = (_sync_timer(device, True) - _t_rs) * 1000.0
            print(f"Adam epoch {epoch + 1:05d} | resampled collocation points")

        for nk in net_keys:
            training_manager_instance.optimizers_adam[nk].zero_grad(set_to_none=True)

        per_domain_components, total_loss_det = training_manager_instance.compute_loss(domains_data)

        if not torch.isfinite(total_loss_det):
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

        _t_bwd = _sync_timer(device, profile_this_step) if profile_this_step else 0.0
        if enable_pcgrad:
            for nk in net_keys:
                comp_dict = per_domain_components[nk]
                active_losses = [
                    v for v in comp_dict.values()
                    if v.requires_grad and torch.isfinite(v).item() and v.detach().item() > 0.0
                ]
                _apply_pcgrad_to_subnetwork(
                    active_losses,
                    sub_params_map[nk],
                    enable_grad_norm_balance=enable_grad_norm_balance,
                    max_scale=grad_norm_max_scale
                )
        else:
            combined_losses = []
            for nk in net_keys:
                comp_dict = per_domain_components[nk]
                for v in comp_dict.values():
                    if v.requires_grad and torch.isfinite(v).item() and v.detach().item() > 0.0:
                        combined_losses.append(v)
            if combined_losses:
                torch.stack(combined_losses).sum().backward()
        t_backward_ms = (_sync_timer(device, True) - _t_bwd) * 1000.0 if profile_this_step else 0.0

        _t_opt = _sync_timer(device, profile_this_step) if profile_this_step else 0.0
        window_steps += 1
        step_grad_mean_tensors = {}
        for nk in net_keys:
            sub_params = sub_params_map[nk]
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

        for nk in net_keys:
            training_manager_instance.optimizers_adam[nk].step()
            schedulers_adam[nk].step()
        t_optim_ms = (_sync_timer(device, True) - _t_opt) * 1000.0 if profile_this_step else 0.0

        epoch_elapsed = time.perf_counter() - epoch_start_time
        training_manager_instance.completed_adam_epochs = epoch + 1

        _t_log = time.perf_counter() if profile_this_step else 0.0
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
            current_loss_value = total_loss_det.item() if target_loss_threshold is not None else None

        if profile_this_step:
            timings_ms = getattr(training_manager_instance, 'last_task_timings_ms', None)
            if not isinstance(timings_ms, dict):
                timings_ms = {}
            timings_ms["resample"] = t_resample_ms
            timings_ms["backward"] = t_backward_ms
            timings_ms["optim_step"] = t_optim_ms
            timings_ms["logging_vis"] = (time.perf_counter() - _t_log) * 1000.0
            training_manager_instance.last_task_timings_ms = timings_ms
        else:
            timings_ms = None

        if training_manager_instance.visualizer:
            training_manager_instance.visualizer.record_history(
                training_manager_instance.global_step,
                current_loss_value,
                loss_breakdown=bd,
                subnetwork_loss_breakdown=sub_loss_bd,
                subnetwork_grad_mean=sub_grad_mean,
                subnetwork_norm_ratios=sub_norm_ratios,
                task_timings_ms=timings_ms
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
            current_lr = training_manager_instance.optimizers_adam[net_keys[0]].param_groups[0]['lr'] if net_keys else base_lr
            az_dom_bd = training_manager_instance.get_domain_az_breakdown()
            az_dom_str = ", ".join(f"{k}={v:.2e}" for k, v in az_dom_bd.items())
            denom_steps = max(window_steps, 1)
            grad_str = ", ".join(
                f"{net_labels[nk]}={window_raw_grad_max[nk]:.2e}({100.0 * window_clip_hits[nk] / denom_steps:.0f}%)"
                for nk in net_keys
            )
            print(
                f"Adam epoch {epoch + 1:05d} | lr = {current_lr:.2e} | total = {current_loss_value:.4e} | "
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

    print(f"Adam optimization finished ({stop_reason}).")
    return domains_data
