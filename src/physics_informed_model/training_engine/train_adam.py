import time
import torch
import torch.optim as optim


def _build_adam_scheduler(optimizer, scheduler_mode, start_lr, end_lr, total_iters):
    if scheduler_mode == 'linear':
        end_factor = min(max(end_lr / max(start_lr, 1e-12), 0.0), 1.0)
        return optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=end_factor,
            total_iters=total_iters
        )
    if scheduler_mode == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_iters,
            eta_min=end_lr
        )
    return None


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
    pinn = training_manager_instance.electro_magnetic_pinn
    t_cfg = getattr(pinn, 'training_config', None)
    s_cfg = getattr(pinn, 'sampler_config', None)
    sim_domain = pinn.simulation_domain_engine_instance

    enable_per_network_loss = bool(getattr(training_manager_instance, 'enable_per_network_loss', True))
    enable_adaptive_refinement = bool(getattr(s_cfg, 'enable_adaptive_refinement', False))
    adaptive_refinement_interval = max(int(getattr(s_cfg, 'adaptive_refinement_interval', 500)), 1)
    adaptive_max_total_points = int(getattr(s_cfg, 'adaptive_max_total_points', 30000))

    default_lr_begin = float(getattr(t_cfg, 'adam_learning_rate', training_manager_instance.base_learning_rate_adam))
    default_lr_finish = float(getattr(t_cfg, 'adam_eta_min', 1e-6))

    base_lr = float(lr_begin) if lr_begin is not None else default_lr_begin
    eta_min = float(lr_finish) if lr_finish is not None else default_lr_finish

    scheduler_mode = str(getattr(t_cfg, 'adam_lr_scheduler', getattr(training_manager_instance, 'adam_lr_scheduler', 'linear'))).lower()
    max_clip_norm = getattr(t_cfg, 'grad_clip_max_norm', 1.0)
    max_non_finite_streak = getattr(t_cfg, 'max_non_finite_streak', 5)
    log_interval = getattr(t_cfg, 'adam_log_interval', 100)
    target_loss_threshold = getattr(
        t_cfg,
        'target_loss_threshold',
        getattr(training_manager_instance, 'target_loss_threshold', None)
    )

    domain_name_map = {}
    domain_lr_override = {}
    if sim_domain is not None:
        from training_engine.resolve_domain_net_key import resolve_domain_net_key
        for dom in sim_domain.domains_list:
            d_key = resolve_domain_net_key(dom, model)
            domain_name_map[d_key] = getattr(dom, 'domain_name', d_key)
            if lr_begin is None:
                dom_lr = getattr(dom.training_config, 'adam_learning_rate', getattr(dom.training_config, 'learning_rate', None))
                if dom_lr is not None:
                    domain_lr_override[d_key] = float(dom_lr)

    total_iters = max(int(epochs), 1)
    optimizers_adam = training_manager_instance.optimizers_adam
    schedulers_adam = {}
    global_group_keys = getattr(training_manager_instance, 'global_param_group_net_keys', [])

    for opt_key, opt in optimizers_adam.items():
        if opt_key == "global":
            for idx, param_group in enumerate(opt.param_groups):
                group_net_key = global_group_keys[idx] if idx < len(global_group_keys) else None
                group_lr = domain_lr_override.get(group_net_key, base_lr) if group_net_key else base_lr
                param_group['initial_lr'] = group_lr
                param_group['lr'] = group_lr
            net_end_lr = min(eta_min, base_lr)
            schedulers_adam[opt_key] = _build_adam_scheduler(
                opt, scheduler_mode, base_lr, net_end_lr, total_iters
            )
        else:
            net_start_lr = domain_lr_override.get(opt_key, base_lr)
            net_end_lr = min(eta_min, net_start_lr)
            for param_group in opt.param_groups:
                param_group['initial_lr'] = net_start_lr
                param_group['lr'] = net_start_lr
            schedulers_adam[opt_key] = _build_adam_scheduler(
                opt, scheduler_mode, net_start_lr, net_end_lr, total_iters
            )

    stop_reason = f"Completed all {epochs} epochs."
    non_finite_streak = 0
    training_manager_instance.completed_adam_epochs = 0
    all_net_keys = list(model.networks.keys())

    for epoch in range(epochs):
        epoch_start_time = time.perf_counter()
        training_manager_instance.global_step += 1
        is_resampling_step = False
        if dynamic_resampling and resample_fn and epoch > 0 and epoch % resample_interval == 0:
            domains_data = resample_fn()
            is_resampling_step = True

        if (
            enable_adaptive_refinement
            and getattr(pinn, 'collocation_sampler_instance', None) is not None
            and epoch > 0
            and epoch % adaptive_refinement_interval == 0
        ):
            domains_data, added_pts = pinn.collocation_sampler_instance.refine_collocation_points(domains_data)
            if added_pts > 0:
                is_resampling_step = True
                total_int_pts = sum(
                    int(d["interior_points"].shape[0])
                    for d in domains_data.get("domains", {}).values()
                    if d.get("interior_points") is not None
                )
                print(
                    f"[*] Adaptive Refinement at Epoch {epoch + 1:05d}: "
                    f"Added {added_pts} high-error points (Interior: {total_int_pts}/{adaptive_max_total_points})."
                )

        use_moo = (
            getattr(training_manager_instance, 'is_moo_active_for_current_stage', None) is not None
            and training_manager_instance.is_moo_active_for_current_stage()
        )

        if use_moo:
            total_loss, losses_dict, raw_dict = training_manager_instance.compute_loss(
                domains_data,
                update_relobralo=False,
                is_resampling_step=is_resampling_step,
                return_per_network=True,
                return_raw_components=True
            )
            all_finite = (
                torch.isfinite(total_loss)
                and all(torch.isfinite(l_val) for l_val in losses_dict.values())
                and all(
                    torch.isfinite(c_val)
                    for comp_dict in raw_dict.values()
                    for c_val in comp_dict.values()
                )
            )
        else:
            total_loss, losses_dict = training_manager_instance.compute_loss(
                domains_data,
                update_relobralo=True,
                is_resampling_step=is_resampling_step,
                return_per_network=True,
                return_raw_components=False
            )
            all_finite = torch.isfinite(total_loss) and all(
                torch.isfinite(l_val) for l_val in losses_dict.values()
            )

        if not all_finite:
            non_finite_streak += 1
            if non_finite_streak >= max_non_finite_streak:
                stop_reason = f"Early stop due to non-finite Loss (NaN/Inf) for {max_non_finite_streak} consecutive steps."
                break
            continue
        non_finite_streak = 0

        for opt in optimizers_adam.values():
            opt.zero_grad(set_to_none=True)

        if enable_per_network_loss:
            net_keys = list(losses_dict.keys())
            if use_moo:
                moo_solver = training_manager_instance.moo_solver
                eff_weights_per_net = {}
                for idx, k in enumerate(net_keys):
                    eff_w = moo_solver.compute_and_assign_gradients(
                        net_key=k,
                        network=model.networks[k],
                        loss_components_dict=raw_dict[k],
                        retain_graph=(idx < len(net_keys) - 1)
                    )
                    eff_weights_per_net[k] = eff_w

                bd = training_manager_instance.last_loss_breakdown
                if eff_weights_per_net:
                    all_comp_keys = list(next(iter(eff_weights_per_net.values())).keys())
                    mean_eff_weights = {
                        ck: sum(eff_weights_per_net[nk].get(ck, 0.0) for nk in net_keys) / float(len(net_keys))
                        for ck in all_comp_keys
                    }
                    bd["relobralo_lambdas"] = mean_eff_weights
                    per_net_bd = bd.get("per_network", {})
                    for nk, ew in eff_weights_per_net.items():
                        if nk in per_net_bd:
                            per_net_bd[nk]["lambdas"] = dict(ew)
            else:
                for idx, k in enumerate(net_keys):
                    loss_k = losses_dict[k]
                    if loss_k.requires_grad:
                        loss_k.backward(retain_graph=(idx < len(net_keys) - 1))

            for k in net_keys:
                if max_clip_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        model.networks[k].parameters(),
                        max_norm=max_clip_norm
                    )
                optimizers_adam[k].step()
                if schedulers_adam[k] is not None:
                    schedulers_adam[k].step()
        else:
            if use_moo:
                moo_solver = training_manager_instance.moo_solver
                eff_w = moo_solver.compute_and_assign_gradients(
                    net_key="global",
                    network=model.networks,
                    loss_components_dict=raw_dict["global"],
                    retain_graph=False
                )
                bd = training_manager_instance.last_loss_breakdown
                bd["relobralo_lambdas"] = dict(eff_w)
                per_net_bd = bd.get("per_network", {})
                for nk in per_net_bd:
                    per_net_bd[nk]["lambdas"] = dict(eff_w)
            else:
                if total_loss.requires_grad:
                    total_loss.backward()

            if max_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    model.networks.parameters(),
                    max_norm=max_clip_norm
                )
            optimizers_adam["global"].step()
            if schedulers_adam["global"] is not None:
                schedulers_adam["global"].step()

        epoch_elapsed = time.perf_counter() - epoch_start_time

        training_manager_instance.completed_adam_epochs = epoch + 1
        current_loss_value = total_loss.item()

        if training_manager_instance.visualizer:
            training_manager_instance.visualizer.record_history(
                training_manager_instance.global_step,
                current_loss_value,
                loss_breakdown=training_manager_instance.last_loss_breakdown
            )

        reached_target = (
            target_loss_threshold is not None
            and current_loss_value <= float(target_loss_threshold)
        )

        if (epoch + 1) == 1 or (epoch + 1) % log_interval == 0 or reached_target:
            bd = training_manager_instance.last_loss_breakdown
            bc_val = bd.get('boundary_loss', 0.0)
            first_opt = next(iter(optimizers_adam.values()))
            current_lr = first_opt.param_groups[0]['lr']

            per_net_vals = bd.get('per_net_losses', {})
            per_net_str = " | ".join(
                f"{k}({domain_name_map.get(k, k)})={per_net_vals.get(k, 0.0):.2e}"
                if domain_name_map.get(k, k) != k
                else f"{k}={per_net_vals.get(k, 0.0):.2e}"
                for k in all_net_keys
            )

            mode_tag = "PerNet" if enable_per_network_loss else "Global"

            if use_moo:
                lmb = bd.get('relobralo_lambdas', {})
                has_bc = 'loss_bc' in lmb and bc_val > 0.0
                bc_str = f" | BC = {bc_val:.2e}" if has_bc else ""
                moo_tag = f"MOO-{training_manager_instance.moo_solver.method.upper()}"
                lmb_keys_label = f"{moo_tag}(pde/a/bn/ht/bc)" if has_bc else f"{moo_tag}(pde/a/bn/ht)"
                lmb_bc_str = f"/{lmb.get('loss_bc', 0.0):.2f}" if has_bc else ""
                print(
                    f"Adam Epoch {epoch + 1:05d} [{mode_tag}] | LR = {current_lr:.2e} | Total = {current_loss_value:.4e} | "
                    f"PDE = {bd.get('pde_loss', 0.0):.3e} | "
                    f"IF(Az/Bn/Ht) = {bd.get('interface_Az', 0.0):.2e}/{bd.get('interface_Bn', 0.0):.2e}/{bd.get('interface_Ht', 0.0):.2e}"
                    f"{bc_str} | "
                    f"{lmb_keys_label} = {lmb.get('loss_pde', 1.0):.2f}/{lmb.get('loss_a', 1.0):.2f}/{lmb.get('loss_bn', 1.0):.2f}/{lmb.get('loss_ht', 1.0):.2f}{lmb_bc_str} | "
                    f"Time = {epoch_elapsed * 1000.0:.2f}ms\n"
                    f"    SubNets: {per_net_str}"
                )
            elif getattr(training_manager_instance, 'relobralo_balancers', None):
                lmb = bd.get('relobralo_lambdas', {})
                has_bc = 'loss_bc' in lmb
                bc_str = f" | BC = {bc_val:.2e}" if has_bc else ""
                lmb_keys_label = "Lambda(pde/a/bn/ht/bc)" if has_bc else "Lambda(pde/a/bn/ht)"
                lmb_bc_str = f"/{lmb.get('loss_bc', 1.0):.2f}" if has_bc else ""
                print(
                    f"Adam Epoch {epoch + 1:05d} [{mode_tag}] | LR = {current_lr:.2e} | Total = {current_loss_value:.4e} | "
                    f"PDE = {bd.get('pde_loss', 0.0):.3e} | "
                    f"IF(Az/Bn/Ht) = {bd.get('interface_Az', 0.0):.2e}/{bd.get('interface_Bn', 0.0):.2e}/{bd.get('interface_Ht', 0.0):.2e}"
                    f"{bc_str} | "
                    f"{lmb_keys_label} = {lmb.get('loss_pde', 1.0):.2f}/{lmb.get('loss_a', 1.0):.2f}/{lmb.get('loss_bn', 1.0):.2f}/{lmb.get('loss_ht', 1.0):.2f}{lmb_bc_str} | "
                    f"Time = {epoch_elapsed * 1000.0:.2f}ms\n"
                    f"    SubNets: {per_net_str}"
                )
            else:
                print(
                    f"Adam Epoch {epoch + 1:05d} [{mode_tag}] | LR = {current_lr:.2e} | Total = {current_loss_value:.4e} | "
                    f"PDE = {bd.get('pde_loss', 0.0):.3e} | "
                    f"IF(Az/Bn/Ht) = {bd.get('interface_Az', 0.0):.2e}/{bd.get('interface_Bn', 0.0):.2e}/{bd.get('interface_Ht', 0.0):.2e} | "
                    f"BC = {bc_val:.2e} | "
                    f"Time = {epoch_elapsed * 1000.0:.2f}ms\n"
                    f"    SubNets: {per_net_str}"
                )

        if training_manager_instance.visualizer and (
            (epoch + 1) % training_manager_instance.visualizer_update_interval == 0 or reached_target
        ):
            training_manager_instance.visualizer.save_frame(
                training_manager_instance.global_step,
                current_loss_value,
                domains_data,
                loss_breakdown=training_manager_instance.last_loss_breakdown,
                fpi_step=getattr(training_manager_instance, 'current_fpi_step', 0)
            )

        if reached_target:
            stop_reason = f"Early stop at epoch {epoch + 1}: Total loss ({current_loss_value:.4e}) <= target_loss_threshold ({float(target_loss_threshold):.4e})."
            break

    print(f"[*] ADAM FINISHED. Reason: {stop_reason}")
    return domains_data