def _apply_permeability_homotopy_step(pinn_instance, domains_data, target_mu_r):
    sim_domain = pinn_instance.simulation_domain_engine_instance
    model = pinn_instance.pinn_architecture_instance
    domains_dict = domains_data.get("domains", domains_data)

    changed = False
    for dom in sim_domain.domains_list:
        if getattr(dom, "domain_name", "") == "background":
            continue
        if bool(getattr(dom.physics_config, "is_nonlinear", False)):
            old_mu = float(getattr(dom.physics_config, "relative_permeability", 1000.0))
            if abs(old_mu - float(target_mu_r)) > 1e-6:
                dom.physics_config.relative_permeability = float(target_mu_r)
                changed = True

    if not changed:
        return

    for _, data in domains_dict.items():
        data.pop("_cached_interior_phys", None)

    if model is not None and hasattr(model, "nu_networks") and len(model.nu_networks) > 0:
        for dom in sim_domain.domains_list:
            if getattr(dom, "domain_name", "") == "background":
                continue
            if bool(getattr(dom.physics_config, "is_nonlinear", False)):
                net_key = f"domain_{dom.domain_id}"
                if net_key in model.nu_networks:
                    model._initialize_nu_network_constant(dom, net_key)
                    model.nu_networks[net_key].to(pinn_instance.computation_device)


def execute_training_process(pinn_instance):
    if pinn_instance.pinn_architecture_instance is None:
        pinn_instance._build_system()

    def resample_data_fn():
        return pinn_instance.collocation_sampler_instance.generate_all_domain_points()

    domains_data = resample_data_fn()
    t_cfg = pinn_instance.training_config
    tm = pinn_instance.training_manager_instance

    pre_ep = getattr(t_cfg, 'pretrain_nu_epochs', 300)
    pre_lr = getattr(t_cfg, 'pretrain_nu_lr', 1e-2)

    total_adam_epochs = t_cfg.number_of_adam_epochs
    warmup_ratio = float(getattr(t_cfg, 'linear_warmup_epochs_ratio', 0.3))
    epochs_warmup = int(total_adam_epochs * warmup_ratio) if getattr(t_cfg, 'enable_linear_warmup_stage', True) else 0
    epochs_adaptation = (total_adam_epochs - epochs_warmup) if getattr(t_cfg, 'enable_nonlinear_adaptation_stage', True) else 0

    if getattr(t_cfg, 'enable_linear_warmup_stage', True) and epochs_warmup > 0:
        tm.current_fpi_step = 0
        warmup_lr_begin = getattr(t_cfg, 'adam_learning_rate', 1e-3)
        warmup_lr_finish = getattr(t_cfg, 'adam_eta_min', 1e-6)

        homotopy_enabled = bool(getattr(t_cfg, 'enable_permeability_homotopy', True))
        homotopy_schedule = list(getattr(t_cfg, 'permeability_homotopy_schedule', [50.0, 250.0, 1000.0]))

        if homotopy_enabled and len(homotopy_schedule) > 1:
            n_stages = len(homotopy_schedule)
            stage_epochs = max(1, epochs_warmup // n_stages)
            print(f"
Stage 1A: Adam linear warm-up with permeability homotopy {homotopy_schedule} ({epochs_warmup} total epochs).")
            for s_idx, mu_stage in enumerate(homotopy_schedule):
                cur_epochs = stage_epochs if s_idx < n_stages - 1 else (epochs_warmup - stage_epochs * (n_stages - 1))
                if cur_epochs <= 0:
                    continue
                _apply_permeability_homotopy_step(pinn_instance, domains_data, mu_stage)
                if s_idx == 0:
                    tm.pretrain_nu_networks(domains_data, epochs=pre_ep, lr=pre_lr)
                else:
                    tm.pretrain_nu_networks(domains_data, epochs=max(200, pre_ep // 4), lr=pre_lr)
                stage_lr_begin = warmup_lr_begin * ((warmup_lr_finish / max(warmup_lr_begin, 1e-12)) ** (s_idx / float(n_stages)))
                stage_lr_finish = warmup_lr_begin * ((warmup_lr_finish / max(warmup_lr_begin, 1e-12)) ** ((s_idx + 1) / float(n_stages)))
                print(f"
Warm-up Homotopy Stage {s_idx + 1}/{n_stages}: mu_r = {mu_stage} ({cur_epochs} epochs, lr: {stage_lr_begin:.2e} to {stage_lr_finish:.2e}).")
                domains_data = tm.train_adam(
                    epochs=cur_epochs,
                    domains_data=domains_data,
                    dynamic_resampling=pinn_instance.sampler_config.dynamic_resampling,
                    resample_fn=resample_data_fn,
                    resample_interval=pinn_instance.sampler_config.resample_interval,
                    lr_begin=stage_lr_begin,
                    lr_finish=stage_lr_finish
                )
        else:
            tm.pretrain_nu_networks(domains_data, epochs=pre_ep, lr=pre_lr)
            print(f"
Stage 1A: Adam linear warm-up ({epochs_warmup} epochs, learning rate: {warmup_lr_begin} to {warmup_lr_finish}).")
            domains_data = tm.train_adam(
                epochs=epochs_warmup,
                domains_data=domains_data,
                dynamic_resampling=pinn_instance.sampler_config.dynamic_resampling,
                resample_fn=resample_data_fn,
                resample_interval=pinn_instance.sampler_config.resample_interval,
                lr_begin=warmup_lr_begin,
                lr_finish=warmup_lr_finish
            )
    else:
        tm.pretrain_nu_networks(domains_data, epochs=pre_ep, lr=pre_lr)

    enable_fpi_l2 = bool(getattr(t_cfg, 'enable_fpi_l2_evaluation', True))

    if getattr(t_cfg, 'enable_nonlinear_adaptation_stage', True) and epochs_adaptation > 0:
        fpi_iters = int(getattr(t_cfg, 'fpi_outer_iterations', 10))
        initial_alpha_damp = float(getattr(t_cfg, 'fpi_initial_alpha_damping', 1.0))
        alpha_damp = float(getattr(t_cfg, 'fpi_alpha_damping', 0.3))
        fpi_tol = float(getattr(t_cfg, 'fpi_tolerance', 1e-5))
        fpi_net_fit_tol = float(getattr(t_cfg, 'fpi_net_fit_tolerance', 1e-2))
        fpi_metric_mode = str(getattr(t_cfg, 'fpi_convergence_metric', 'mu_r')).lower()
        epochs_per_fpi = max(1, epochs_adaptation // fpi_iters)

        fpi_lr_begin = getattr(t_cfg, 'fpi_lr_begin', None)
        if fpi_lr_begin is None:
            fpi_lr_begin = getattr(t_cfg, 'adam_learning_rate', 1e-3)
        fpi_lr_finish = getattr(t_cfg, 'fpi_lr_finish', None)
        if fpi_lr_finish is None:
            fpi_lr_finish = getattr(t_cfg, 'adam_eta_min', 1e-6)

        fit_ep = getattr(t_cfg, 'fit_nu_epochs', 250)
        fit_lr = getattr(t_cfg, 'fit_nu_lr', 3e-3)

        if enable_fpi_l2 and getattr(tm, 'fpi_tracker', None) is not None:
            tm.fpi_tracker.points_per_domain = int(getattr(t_cfg, 'fpi_eval_points_per_domain', 2000))
            if not tm.fpi_tracker.eval_points:
                tm.fpi_tracker.initialize()

        print(f"
Stage 1B: Fixed-point iteration outer loop ({fpi_iters} iterations, {epochs_per_fpi} epochs per iteration, learning rate: {fpi_lr_begin} to {fpi_lr_finish}).")
        for f_iter in range(fpi_iters):
            tm.current_fpi_step = f_iter + 1
            current_alpha_damp = initial_alpha_damp if f_iter == 0 else alpha_damp
            print(f"
Fixed-point iteration {f_iter + 1} of {fpi_iters} (damping factor = {current_alpha_damp}).")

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
                print(
                    f"Outer FPI iteration {f_iter + 1} (damping = {current_alpha_damp}): "
                    f"max reluctivity difference = {max_diff:.4e}, max FPI relative L2 (mu_r) = {max_fpi_mu:.4e}, max FPI relative L2 (nu_star) = {max_fpi_nu:.4e}."
                )
                if fpi_metric_mode == 'nu_star':
                    convergence_metric = max_fpi_nu
                    net_fit_ok = max_net_fit_nu < fpi_net_fit_tol
                elif fpi_metric_mode == 'max_diff':
                    convergence_metric = max_diff
                    net_fit_ok = True
                else:
                    convergence_metric = max_fpi_mu
                    net_fit_ok = max_net_fit_mu < fpi_net_fit_tol
            else:
                print(f"Outer FPI iteration {f_iter + 1} (damping = {current_alpha_damp}): max reluctivity difference = {max_diff:.4e}.")
                convergence_metric = max_diff
                net_fit_ok = True

            if f_iter > 0 and convergence_metric < fpi_tol and net_fit_ok:
                print(
                    f"FPI converged early at iteration {f_iter + 1} "
                    f"(metric = {convergence_metric:.4e} < tolerance = {fpi_tol:.4e})."
                )
                break

            domains_data = tm.train_adam(
                epochs=epochs_per_fpi,
                domains_data=domains_data,
                dynamic_resampling=pinn_instance.sampler_config.dynamic_resampling,
                resample_fn=resample_data_fn,
                resample_interval=pinn_instance.sampler_config.resample_interval,
                lr_begin=fpi_lr_begin,
                lr_finish=fpi_lr_finish
            )

    if enable_fpi_l2 and getattr(tm, 'fpi_tracker', None) is not None:
        tm.fpi_tracker.evaluate_against_bh_reference()

    if pinn_instance.visualizer_instance:
        pinn_instance.visualizer_instance.generate_animations()
