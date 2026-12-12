from training_engine.adam_convergence_tracker import AdamConvergenceTracker


def execute_training_process(pinn_instance):
    if pinn_instance.pinn_architecture_instance is None:
        pinn_instance._build_system()

    def resample_data_fn():
        return pinn_instance.collocation_sampler_instance.generate_all_domain_points()

    domains_data = resample_data_fn()
    t_cfg = pinn_instance.training_config
    tm = pinn_instance.training_manager_instance

    enable_adam_l2 = bool(getattr(t_cfg, 'enable_adam_l2_evaluation', True))
    if enable_adam_l2:
        if getattr(tm, 'adam_tracker', None) is None:
            tm.adam_tracker = AdamConvergenceTracker(
                electro_magnetic_pinn=pinn_instance,
                points_per_domain=int(getattr(t_cfg, 'adam_l2_eval_points_per_domain', 2000)),
                metric=str(getattr(t_cfg, 'adam_l2_metric', 'B')),
                tolerance=float(getattr(t_cfg, 'adam_l2_tolerance', 1e-3)),
                patience=int(getattr(t_cfg, 'adam_l2_patience', 1)),
                eval_initial_snapshot=bool(getattr(t_cfg, 'adam_l2_eval_initial_snapshot', False))
            )
        tm.adam_tracker.points_per_domain = int(getattr(t_cfg, 'adam_l2_eval_points_per_domain', 2000))
        if not tm.adam_tracker.eval_points:
            tm.adam_tracker.initialize()