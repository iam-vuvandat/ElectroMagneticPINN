import time
import torch
import torch.optim as optim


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

    for param_group in training_manager_instance.optimizer_adam.param_groups:
        param_group['initial_lr'] = base_lr
        param_group['lr'] = base_lr

    total_iters = max(int(epochs), 1)
    scheduler_adam = optim.lr_scheduler.CosineAnnealingLR(
        training_manager_instance.optimizer_adam,
        T_max=total_iters,
        eta_min=eta_min
    )

    stop_reason = f"completed all {epochs} epochs"
    non_finite_streak = 0
    training_manager_instance.completed_adam_epochs = 0

    for epoch in range(epochs):
        epoch_start_time = time.perf_counter()
        training_manager_instance.global_step += 1

        if dynamic_resampling and resample_fn and epoch > 0 and epoch % resample_interval == 0:
            domains_data = resample_fn()

        training_manager_instance.optimizer_adam.zero_grad(set_to_none=True)
        loss = training_manager_instance.compute_loss(domains_data)

        if not torch.isfinite(loss):
            non_finite_streak += 1
            if non_finite_streak >= max_non_finite_streak:
                stop_reason = f"stopped early due to non-finite loss (NaN or Inf) for {max_non_finite_streak} consecutive steps"
                break
            continue
        non_finite_streak = 0

        loss.backward()
        if max_clip_norm > 0.0:
            for sub_net in model.networks.values():
                torch.nn.utils.clip_grad_norm_(sub_net.parameters(), max_norm=max_clip_norm)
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
            current_lr = training_manager_instance.optimizer_adam.param_groups[0]['lr']
            az_dom_bd = training_manager_instance.get_domain_az_breakdown()
            az_dom_str = ", ".join(f"{k}={v:.2e}" for k, v in az_dom_bd.items())
            print(
                f"Adam epoch {epoch + 1:05d} | lr = {current_lr:.2e} | total = {current_loss_value:.4e} | "
                f"pde = {bd.get('pde_loss', 0.0):.3e} | "
                f"interface(Az/Bn/Ht) = {bd.get('interface_Az', 0.0):.2e}/{bd.get('interface_Bn', 0.0):.2e}/{bd.get('interface_Ht', 0.0):.2e} | "
                f"boundary = {bc_val:.2e} | Az_domains[{az_dom_str}] | "
                f"time = {epoch_elapsed * 1000.0:.2f} ms"
            )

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
