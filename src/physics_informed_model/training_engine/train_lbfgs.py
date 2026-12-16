import time
import torch
import torch.optim as optim


def train_lbfgs(
    training_manager_instance,
    outer_iterations,
    domains_data,
    max_iter=None,
    history_size=None,
    lr=None,
    tolerance_grad=None,
    tolerance_change=None,
    log_interval=None
):
    model = training_manager_instance.model
    model.train()

    if hasattr(model, 'nu_networks'):
        for p in model.nu_networks.parameters():
            p.requires_grad_(False)

    trainable_params = [p for p in model.networks.parameters() if p.requires_grad]
    if not trainable_params or int(outer_iterations) <= 0:
        return domains_data

    pinn = training_manager_instance.electro_magnetic_pinn
    t_cfg = getattr(pinn, 'training_config', None)

    lbfgs_max_iter = int(max_iter) if max_iter is not None else int(getattr(t_cfg, 'lbfgs_max_iter', 25))
    lbfgs_history = int(history_size) if history_size is not None else int(getattr(t_cfg, 'lbfgs_history_size', 80))
    lbfgs_lr = float(lr) if lr is not None else float(getattr(t_cfg, 'lbfgs_lr', 1.0))
    tol_grad = float(tolerance_grad) if tolerance_grad is not None else float(getattr(t_cfg, 'lbfgs_tolerance_grad', 1e-7))
    tol_change = float(tolerance_change) if tolerance_change is not None else float(getattr(t_cfg, 'lbfgs_tolerance_change', 1e-9))
    l_interval = int(log_interval) if log_interval is not None else int(getattr(t_cfg, 'lbfgs_log_interval', 1))

    use_alm = bool(getattr(t_cfg, 'enable_alm_interface', True))
    target_loss_threshold = getattr(
        t_cfg,
        'target_loss_threshold',
        getattr(training_manager_instance, 'target_loss_threshold', None)
    )

    device = trainable_params[0].device
    dtype = trainable_params[0].dtype
    stop_reason = f"completed all {outer_iterations} ALM-LBFGS outer iterations"

    for outer_idx in range(int(outer_iterations)):
        outer_start = time.perf_counter()
        training_manager_instance.global_step += 1

        optimizer_lbfgs = optim.LBFGS(
            trainable_params,
            lr=lbfgs_lr,
            max_iter=lbfgs_max_iter,
            history_size=lbfgs_history,
            tolerance_grad=tol_grad,
            tolerance_change=tol_change,
            line_search_fn="strong_wolfe"
        )

        eval_counter = [0]

        def closure():
            eval_counter[0] += 1
            optimizer_lbfgs.zero_grad(set_to_none=True)
            loss_obj = training_manager_instance.compute_loss(domains_data)
            if not torch.isfinite(loss_obj):
                return torch.tensor(1e12, device=device, dtype=dtype)
            loss_obj.backward()
            return loss_obj

        optimizer_lbfgs.step(closure)

        if use_alm:
            alm_metrics = training_manager_instance.interface_evaluator.update_lagrange_multipliers(domains_data)
        else:
            alm_metrics = None

        bd = training_manager_instance.get_loss_breakdown()
        current_loss_value = bd["total"]
        outer_elapsed = time.perf_counter() - outer_start

        if training_manager_instance.visualizer:
            training_manager_instance.visualizer.record_history(
                training_manager_instance.global_step,
                current_loss_value,
                loss_breakdown=bd
            )

        reached_target = (
            target_loss_threshold is not None
            and current_loss_value <= float(target_loss_threshold)
        )

        if (outer_idx + 1) == 1 or (outer_idx + 1) % max(l_interval, 1) == 0 or reached_target:
            if alm_metrics is not None:
                alm_str = (
                    f" | alm_rms(Az/Bn/Ht) = {alm_metrics['rms_az']:.2e}/{alm_metrics['rms_bn']:.2e}/{alm_metrics['rms_ht']:.2e}"
                    f" | rho(Az/Bn/Ht) = {alm_metrics['rho_az']:.1f}/{alm_metrics['rho_bn']:.1f}/{alm_metrics['rho_ht']:.1f}"
                )
            else:
                alm_str = ""

            print(
                f"L-BFGS outer {outer_idx + 1:03d}/{int(outer_iterations):03d} (evals={eval_counter[0]:02d}) | "
                f"total = {current_loss_value:.4e} | alm_obj = {bd.get('alm_objective', current_loss_value):.4e} | "
                f"pde = {bd.get('pde_loss', 0.0):.3e} | "
                f"interface(Az/Bn/Ht) = {bd.get('interface_Az', 0.0):.2e}/{bd.get('interface_Bn', 0.0):.2e}/{bd.get('interface_Ht', 0.0):.2e} | "
                f"boundary = {bd.get('boundary_loss', 0.0):.2e}{alm_str} | "
                f"time = {outer_elapsed * 1000.0:.2f} ms"
            )

        if training_manager_instance.visualizer and (
            (outer_idx + 1) % max(l_interval, 1) == 0 or reached_target
        ):
            training_manager_instance.visualizer.save_frame(
                training_manager_instance.global_step,
                current_loss_value,
                domains_data,
                loss_breakdown=bd,
                fpi_step=getattr(training_manager_instance, 'current_fpi_step', 0)
            )

        if reached_target:
            stop_reason = f"stopped early at outer iteration {outer_idx + 1}: total loss ({current_loss_value:.4e}) reached target threshold ({float(target_loss_threshold):.4e})"
            break

    print(f"L-BFGS optimization finished ({stop_reason}).")
    return domains_data
