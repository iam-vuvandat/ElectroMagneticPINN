import time
import torch
import torch.optim as optim
from training_engine.config_optimizer import apply_per_subnetwork_config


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
    s_cfg = getattr(pinn, 'sampler_config', None)
    sampler = getattr(pinn, 'collocation_sampler_instance', None)

    enable_config = bool(getattr(t_cfg, 'enable_config_optimizer', True))
    config_w_pde = float(getattr(t_cfg, 'config_pde_weight', 1.0))
    config_w_if = float(getattr(t_cfg, 'config_interface_weight', 1.0))

    budget_mode = bool(getattr(s_cfg, 'enable_budget_incremental_sampling', False)) and sampler is not None
    inc_start_p = int(getattr(s_cfg, 'incremental_start_epoch', 2000))
    inc_interval_n = max(int(getattr(s_cfg, 'incremental_interval', 200)), 1)
    inc_step_m = int(getattr(s_cfg, 'incremental_step_points', 1000))
    total_budget_q = int(getattr(s_cfg, 'total_point_budget', 30000))

    default_lr_begin = float(getattr(t_cfg, 'adam_learning_rate', training_manager_instance.base_learning_rate_adam))
    default_lr_finish = float(getattr(t_cfg, 'adam_eta_min', 1e-6))

    base_lr = float(lr_begin) if lr_begin is not None else default_lr_begin
    eta_min = float(lr_finish) if lr_finish is not None else default_lr_finish

    max_clip_norm = getattr(t_cfg, 'grad_clip_max_norm', 1.0)
    max_non_finite_streak = getattr(t_cfg, 'max_non_finite_streak', 5)
    log_interval = getattr(t_cfg, 'adam_log_interval', 100)
    target_loss_threshold = getattr(
        t_cfg,
        'target_loss_threshold',
        getattr(training_manager_instance, 'target_loss_threshold', None)
    )

    enable_adam_l2 = bool(getattr(t_cfg, 'enable_adam_l2_evaluation', True))
    adam_eval_interval = max(int(getattr(t_cfg, 'adam_l2_eval_interval', 1000)), 1)
    adam_tracker = getattr(training_manager_instance, 'adam_tracker', None)
    if adam_tracker is not None and enable_adam_l2:
        adam_tracker.points_per_domain = int(getattr(t_cfg, 'adam_l2_eval_points_per_domain', adam_tracker.points_per_domain))
        adam_tracker.metric = str(getattr(t_cfg, 'adam_l2_metric', adam_tracker.metric)).lower()
        adam_tracker.tolerance = float(getattr(t_cfg, 'adam_l2_tolerance', adam_tracker.tolerance))
        adam_tracker.patience = max(int(getattr(t_cfg, 'adam_l2_patience', adam_tracker.patience)), 1)
        adam_tracker.eval_initial_snapshot = bool(getattr(t_cfg, 'adam_l2_eval_initial_snapshot', adam_tracker.eval_initial_snapshot))
        if not adam_tracker.eval_points:
            adam_tracker.initialize()
        adam_tracker.reset_anchors(record_initial=adam_tracker.eval_initial_snapshot)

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
        current_global_ep = training_manager_instance.global_step - 1

        if budget_mode:
            if current_global_ep < inc_start_p:
                if dynamic_resampling and current_global_ep > 0 and current_global_ep % resample_interval == 0:
                    domains_data = sampler.refresh_base_points()
            else:
                if (current_global_ep - inc_start_p) % inc_interval_n == 0:
                    active_before = sampler.get_active_total_points()
                    if active_before < total_budget_q:
                        domains_data = sampler.incremental_rad_step(step_points=inc_step_m)
                        active_after = sampler.get_active_total_points()
                        print(
                            f"RAD budget step at epoch {current_global_ep}: "
                            f"added {active_after - active_before} points (active: {active_after}/{total_budget_q})."
                        )
        elif dynamic_resampling and resample_fn and epoch > 0 and epoch % resample_interval == 0:
            domains_data = resample_fn()

        training_manager_instance.optimizer_adam.zero_grad(set_to_none=True)
        loss = training_manager_instance.compute_loss(domains_data, step=epoch)

        if not torch.isfinite(loss):
            non_finite_streak += 1
            if non_finite_streak >= max_non_finite_streak:
                stop_reason = f"stopped early due to non-finite loss (NaN or Inf) for {max_non_finite_streak} consecutive steps"
                break
            continue
        non_finite_streak = 0

        loss_components = getattr(training_manager_instance, 'last_loss_components', None)
        if enable_config and loss_components is not None:
            apply_per_subnetwork_config(
                model=model,
                optimizer=training_manager_instance.optimizer_adam,
                pde_loss=loss_components["pde"],
                interface_bc_loss=loss_components["interface_bc"],
                w_pde=config_w_pde,
                w_if=config_w_if
            )
        else:
            loss.backward()

        training_manager_instance.last_loss_components = None

        if max_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.networks.parameters(), max_norm=max_clip_norm)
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
            print(
                f"Adam epoch {epoch + 1:05d} | lr = {current_lr:.2e} | total = {current_loss_value:.4e} | "
                f"pde = {bd.get('pde_loss', 0.0):.3e} | "
                f"interface(Az/Bn/Ht) = {bd.get('interface_Az', 0.0):.2e}/{bd.get('interface_Bn', 0.0):.2e}/{bd.get('interface_Ht', 0.0):.2e} | "
                f"boundary = {bc_val:.2e} | "
                f"time = {epoch_elapsed * 1000.0:.2f} ms"
            )

        l2_should_stop = False
        l2_metric_val = None
        if adam_tracker is not None and enable_adam_l2 and (epoch + 1) % adam_eval_interval == 0:
            l2_should_stop, l2_metric_val, _ = adam_tracker.evaluate_step(
                global_step=training_manager_instance.global_step,
                stage_epoch=epoch + 1
            )

        if training_manager_instance.visualizer and (
            is_vis_frame_step
            or reached_target
            or l2_should_stop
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

        if l2_should_stop:
            stop_reason = (
                f"stopped early at epoch {epoch + 1}: Adam relative L2({adam_tracker.metric}) = "
                f"{l2_metric_val:.4e} < tolerance ({adam_tracker.tolerance:.4e}) "
                f"for {adam_tracker.patience} evaluation(s)"
            )
            break

    print(f"Adam optimization finished ({stop_reason}).")
    return domains_data
