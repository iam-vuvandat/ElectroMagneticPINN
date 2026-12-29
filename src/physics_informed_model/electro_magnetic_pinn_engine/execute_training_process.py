from training_engine.adaptive_resample import apply_per_domain_rad


def _snapshot_model_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _restore_model_state(model, state_cpu):
    device = next(model.parameters()).device
    model.load_state_dict({k: v.to(device) for k, v in state_cpu.items()})


def execute_training_process(pinn_instance):
    if pinn_instance.pinn_architecture_instance is None:
        pinn_instance._build_system()

    def resample_data_fn():
        new_data = pinn_instance.collocation_sampler_instance.generate_all_domain_points()
        if getattr(pinn_instance.sampler_config, 'enable_adaptive_resampling', False):
            new_data = apply_per_domain_rad(pinn_instance, new_data)
        return new_data

    domains_data = pinn_instance.collocation_sampler_instance.generate_all_domain_points()
    t_cfg = pinn_instance.training_config
    tm = pinn_instance.training_manager_instance

    pre_ep = getattr(t_cfg, 'pretrain_nu_epochs', 300)
    pre_lr = getattr(t_cfg, 'pretrain_nu_lr', 1e-2)
    tm.pretrain_nu_networks(domains_data, epochs=pre_ep, lr=pre_lr)

    total_adam_epochs = t_cfg.number_of_adam_epochs
    warmup_ratio = float(getattr(t_cfg, 'linear_warmup_epochs_ratio', 0.3))
    epochs_warmup = int(total_adam_epochs * warmup_ratio) if getattr(t_cfg, 'enable_linear_warmup_stage', True) else 0
    epochs_adaptation = (total_adam_epochs - epochs_warmup) if getattr(t_cfg, 'enable_nonlinear_adaptation_stage', True) else 0

    if getattr(t_cfg, 'enable_linear_warmup_stage', True) and epochs_warmup > 0:
        tm.current_fpi_step = 0
        warmup_lr_begin = getattr(t_cfg, 'adam_learning_rate', 1e-3)
        warmup_lr_finish = getattr(t_cfg, 'adam_eta_min', 1e-6)
        warmup_lr_scheduler = getattr(t_cfg, 'adam_lr_scheduler', 'cosine')
        print(
            f"\nStage 1A: Adam linear warm-up ({epochs_warmup} epochs, "
            f"learning rate: {warmup_lr_begin} to {warmup_lr_finish}, scheduler: {warmup_lr_scheduler})."
        )
        domains_data = tm.train_adam(
            epochs=epochs_warmup,
            domains_data=domains_data,
            dynamic_resampling=pinn_instance.sampler_config.dynamic_resampling,
            resample_fn=resample_data_fn,
            resample_interval=pinn_instance.sampler_config.resample_interval,
            lr_begin=warmup_lr_begin,
            lr_finish=warmup_lr_finish,
            lr_scheduler_type=warmup_lr_scheduler
        )

    enable_fpi_l2 = bool(getattr(t_cfg, 'enable_fpi_l2_evaluation', True))

    if getattr(t_cfg, 'enable_nonlinear_adaptation_stage', True) and epochs_adaptation > 0:
        fpi_max_iters = getattr(t_cfg, 'fpi_max_iterations', None)
        if fpi_max_iters is None:
            fpi_max_iters = getattr(t_cfg, 'fpi_outer_iterations', 10)
        fpi_max_iters = int(fpi_max_iters)

        initial_alpha_damp = float(getattr(t_cfg, 'fpi_initial_alpha_damping', 1.0))
        alpha_damp = float(getattr(t_cfg, 'fpi_alpha_damping', 0.3))
        enable_backtracking = bool(getattr(t_cfg, 'fpi_enable_backtracking', True))
        relaxation_decay = float(getattr(t_cfg, 'fpi_relaxation_decay', 0.5))
        min_alpha_damp = float(getattr(t_cfg, 'fpi_min_alpha_damping', 0.1))
        backtrack_ratio = float(getattr(t_cfg, 'fpi_backtrack_ratio', 1.15))
        divergence_ratio = float(getattr(t_cfg, 'fpi_divergence_ratio', 2.0))
        max_backtracks = max(1, int(getattr(t_cfg, 'fpi_max_backtracks', 3)))
        fpi_tol = float(getattr(t_cfg, 'fpi_tolerance', 1e-2))
        fpi_b_tol = float(getattr(t_cfg, 'fpi_b_tolerance', 1e-2))
        fpi_net_fit_tol = float(getattr(t_cfg, 'fpi_net_fit_tolerance', 1e-2))
        fpi_patience = max(1, int(getattr(t_cfg, 'fpi_patience', 2)))
        fpi_metric_mode = str(getattr(t_cfg, 'fpi_convergence_metric', 'bh_mu_r')).lower()

        explicit_epochs_per_fpi = getattr(t_cfg, 'epochs_per_fpi', None)
        if explicit_epochs_per_fpi is not None:
            epochs_per_fpi = max(1, int(explicit_epochs_per_fpi))
        else:
            epochs_per_fpi = max(1, epochs_adaptation // max(1, fpi_max_iters))

        fpi_lr_begin = getattr(t_cfg, 'fpi_lr_begin', None)
        if fpi_lr_begin is None:
            fpi_lr_begin = getattr(t_cfg, 'adam_learning_rate', 1e-3)
        fpi_lr_finish = getattr(t_cfg, 'fpi_lr_finish', None)
        if fpi_lr_finish is None:
            fpi_lr_finish = getattr(t_cfg, 'adam_eta_min', 1e-6)
        fpi_lr_scheduler = getattr(t_cfg, 'fpi_lr_scheduler', 'cosine')

        fit_ep = getattr(t_cfg, 'fit_nu_epochs', 250)
        fit_lr = getattr(t_cfg, 'fit_nu_lr', 3e-3)

        if enable_fpi_l2 and getattr(tm, 'fpi_tracker', None) is not None:
            tm.fpi_tracker.points_per_domain = int(getattr(t_cfg, 'fpi_eval_points_per_domain', 2000))
            if not tm.fpi_tracker.eval_points:
                tm.fpi_tracker.initialize()

        print(
            f"\nStage 1B: Fixed-point iteration outer loop (max {fpi_max_iters} iterations, "
            f"{epochs_per_fpi} epochs per iteration, metric: {fpi_metric_mode}, "
            f"tol: {fpi_tol:.2e}, b_tol: {fpi_b_tol:.2e}, patience: {fpi_patience}, "
            f"backtracking: {enable_backtracking} (decay={relaxation_decay}, min_alpha={min_alpha_damp}), "
            f"learning rate: {fpi_lr_begin} to {fpi_lr_finish}, scheduler: {fpi_lr_scheduler})."
        )
        converged_streak = 0
        adaptive_alpha_damp = alpha_damp
        best_metric = float('inf')
        best_fpi_step = 0
        best_model_state = None
        backtrack_count = 0
        for f_iter in range(fpi_max_iters):
            tm.current_fpi_step = f_iter + 1
            current_alpha_damp = initial_alpha_damp if f_iter == 0 else adaptive_alpha_damp
            print(f"\nFixed-point iteration {f_iter + 1} of max {fpi_max_iters} (damping factor = {current_alpha_damp:.4f}).")

            if enable_fpi_l2 and getattr(tm, 'fpi_tracker', None) is not None:
                tm.fpi_tracker.snapshot_before_fpi_step()

            max_diff = tm.fit_nu_network_step(
                domains_data, alpha_damping=current_alpha_damp, epochs=fit_ep, lr=fit_lr
            )

            net_fit_dict = getattr(tm, 'last_nu_fit_metrics', {})
            max_net_fit_mu = max((v.get('net_rel_l2_mu', 0.0) for v in net_fit_dict.values()), default=0.0)
            max_net_fit_nu = max((v.get('net_rel_l2_nu', 0.0) for v in net_fit_dict.values()), default=0.0)

            if enable_fpi_l2 and getattr(tm, 'fpi_tracker', None) is not None and tm.fpi_tracker.eval_points:
                max_fpi_mu, max_fpi_nu, _ = tm.fpi_tracker.evaluate_after_fpi_step(
                    fpi_step=f_iter + 1,
                    net_fit_metrics=net_fit_dict
                )
                summary = getattr(tm.fpi_tracker, 'last_summary', {})
                max_bh_mu = float(summary.get('max_bh_rel_l2_mu', max_fpi_mu))
                max_bh_nu = float(summary.get('max_bh_rel_l2_nu', max_fpi_nu))
                max_b_rel = float(summary.get('max_b_rel_l2', float('nan')))
                b_ok = (max_b_rel == max_b_rel) and (max_b_rel < fpi_b_tol)

                if fpi_metric_mode == 'bh_nu_star':
                    convergence_metric = max_bh_nu
                    net_fit_ok = max_net_fit_nu < fpi_net_fit_tol
                elif fpi_metric_mode == 'bh_mu_r':
                    convergence_metric = max_bh_mu
                    net_fit_ok = max_net_fit_mu < fpi_net_fit_tol
                elif fpi_metric_mode == 'nu_star':
                    convergence_metric = max_fpi_nu
                    net_fit_ok = max_net_fit_nu < fpi_net_fit_tol
                elif fpi_metric_mode == 'max_diff':
                    convergence_metric = max_diff
                    net_fit_ok = True
                    b_ok = True
                else:
                    convergence_metric = max_fpi_mu
                    net_fit_ok = max_net_fit_mu < fpi_net_fit_tol

                b_disp = f"{max_b_rel:.4e}" if max_b_rel == max_b_rel else "n/a"
                print(
                    f"Outer FPI iteration {f_iter + 1} (damping = {current_alpha_damp}): "
                    f"metric({fpi_metric_mode}) = {convergence_metric:.4e}, "
                    f"max |B| change L2 = {b_disp}, "
                    f"max BH residual L2(mu_r/nu*) = {max_bh_mu:.4e}/{max_bh_nu:.4e}, "
                    f"max reluctivity diff = {max_diff:.4e}."
                )
            else:
                print(f"Outer FPI iteration {f_iter + 1} (damping = {current_alpha_damp}): max reluctivity difference = {max_diff:.4e}.")
                convergence_metric = max_diff
                net_fit_ok = True
                b_ok = True

            if f_iter > 0 and convergence_metric < fpi_tol and b_ok and net_fit_ok:
                converged_streak += 1
                print(
                    f"FPI convergence criterion met ({converged_streak}/{fpi_patience}): "
                    f"metric = {convergence_metric:.4e} < {fpi_tol:.4e}."
                )
                if converged_streak >= fpi_patience:
                    best_metric = min(best_metric, convergence_metric)
                    best_fpi_step = f_iter + 1
                    best_model_state = _snapshot_model_state(tm.model)
                    print(
                        f"FPI converged early at iteration {f_iter + 1} "
                        f"(metric = {convergence_metric:.4e} < tolerance = {fpi_tol:.4e}, patience = {fpi_patience})."
                    )
                    break
            else:
                converged_streak = 0

            if f_iter == 0 or convergence_metric < best_metric:
                best_metric = convergence_metric
                best_fpi_step = f_iter + 1
                best_model_state = _snapshot_model_state(tm.model)
                backtrack_count = 0
            elif enable_backtracking and best_model_state is not None:
                is_diverged = convergence_metric > best_metric * divergence_ratio
                should_backtrack = convergence_metric > best_metric * backtrack_ratio
                if should_backtrack:
                    backtrack_count += 1
                    reason = (
                        f"Severe divergence ({convergence_metric:.4e} > {divergence_ratio:.2f}x best {best_metric:.4e})"
                        if is_diverged
                        else f"Residual regression ({convergence_metric:.4e} > {backtrack_ratio:.2f}x best {best_metric:.4e})"
                    )
                    old_alpha = adaptive_alpha_damp
                    adaptive_alpha_damp = max(min_alpha_damp, adaptive_alpha_damp * relaxation_decay)
                    _restore_model_state(tm.model, best_model_state)
                    print(
                        f"--> [BACKTRACKING {backtrack_count}/{max_backtracks}] Reason: {reason}. "
                        f"Rolled back to FPI step {best_fpi_step} (best metric = {best_metric:.4e}) "
                        f"and decayed alpha_damping: {old_alpha:.4f} -> {adaptive_alpha_damp:.4f}."
                    )
                    if is_diverged and (backtrack_count >= max_backtracks or adaptive_alpha_damp <= min_alpha_damp):
                        print(
                            f"--> [TERMINATED] FPI stopped due to repeated divergence after {backtrack_count} backtrack(s). "
                            f"Keeping best state from FPI step {best_fpi_step} (metric = {best_metric:.4e})."
                        )
                        break
                    continue

            domains_data = tm.train_adam(
                epochs=epochs_per_fpi,
                domains_data=domains_data,
                dynamic_resampling=pinn_instance.sampler_config.dynamic_resampling,
                resample_fn=resample_data_fn,
                resample_interval=pinn_instance.sampler_config.resample_interval,
                lr_begin=fpi_lr_begin,
                lr_finish=fpi_lr_finish,
                lr_scheduler_type=fpi_lr_scheduler
            )

        if enable_backtracking and best_model_state is not None:
            _restore_model_state(tm.model, best_model_state)
            print(
                f"FPI finished: restored best model state from FPI step {best_fpi_step} "
                f"(best metric = {best_metric:.4e})."
            )

    if enable_fpi_l2 and getattr(tm, 'fpi_tracker', None) is not None:
        tm.fpi_tracker.evaluate_against_bh_reference()

    if pinn_instance.visualizer_instance:
        pinn_instance.visualizer_instance.generate_animations()
