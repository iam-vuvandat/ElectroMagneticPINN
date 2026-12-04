import os
import math
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LogNorm, Normalize
from simulation_domain_engine.global_physical_properties_evaluation import VACUUM_RELUCTIVITY
from training_visualizer.resolve_domain_net_key import resolve_domain_net_key

ANSYS_FEM_HEX_COLORS = [
    '#0000FF', '#0036FF', '#006BFF', '#00A1FF', '#00D7FF',
    '#00FFF2', '#00FFBC', '#00FF86', '#00FF51', '#00FF1B',
    '#1BFF00', '#51FF00', '#86FF00', '#BCFF00', '#F2FF00',
    '#FFD700', '#FFA100', '#FF6B00', '#FF3600', '#FF0000'
]


def save_frame(visualizer_instance, epoch, loss_value, domains_data, loss_breakdown=None, fpi_step=None):
    tm = getattr(visualizer_instance.electro_magnetic_pinn, 'training_manager_instance', None)
    if loss_breakdown is None and tm is not None:
        loss_breakdown = getattr(tm, 'last_loss_breakdown', {})
    if loss_breakdown is None:
        loss_breakdown = {}
    if fpi_step is None:
        fpi_step = getattr(tm, 'current_fpi_step', 0) if tm is not None else 0

    if not visualizer_instance.epoch_history or visualizer_instance.epoch_history[-1] != int(epoch):
        visualizer_instance.record_history(epoch, loss_value, loss_breakdown=loss_breakdown)

    lmb = loss_breakdown.get('relobralo_lambdas', {})

    model = visualizer_instance.electro_magnetic_pinn.pinn_architecture_instance
    pde_evaluator = visualizer_instance.electro_magnetic_pinn.maxwell_pde_loss_instance
    interface_evaluator = visualizer_instance.electro_magnetic_pinn.interface_loss_instance
    sim_domain = visualizer_instance.electro_magnetic_pinn.simulation_domain_engine_instance
    vis_cfg = visualizer_instance.electro_magnetic_pinn.visualization_config

    model.eval()
    computation_device = next(model.parameters()).device
    eval_points = visualizer_instance.eval_points_tensor.to(computation_device).detach().clone().requires_grad_(True)

    phys_props = sim_domain.evaluate_global_physical_properties(eval_points)
    mat_id = phys_props["material_classification"]

    A_z_phys = torch.zeros((eval_points.shape[0], 1), device=computation_device)
    B_x_phys = torch.zeros((eval_points.shape[0], 1), device=computation_device)
    B_y_phys = torch.zeros((eval_points.shape[0], 1), device=computation_device)
    nu_phys_all = torch.zeros((eval_points.shape[0], 1), device=computation_device)
    residual_total = torch.zeros((eval_points.shape[0], 1), device=computation_device)

    for domain in sim_domain.domains_list:
        d_id = domain.domain_id
        net_key = resolve_domain_net_key(domain, model)
        mask_bool = (mat_id == float(d_id))
        if mask_bool.any():
            local_A0 = float(domain.A0)
            local_nu0 = float(domain.nu0)
            Az_sub_star = model.forward_network(net_key, eval_points)
            grad_sub_star = torch.autograd.grad(
                outputs=Az_sub_star, inputs=eval_points,
                grad_outputs=torch.ones_like(Az_sub_star), create_graph=True
            )[0]
            Az_sub_phys = Az_sub_star * local_A0
            Bx_sub_phys = grad_sub_star[:, 1:2] * local_A0
            By_sub_phys = -grad_sub_star[:, 0:1] * local_A0

            if getattr(domain.physics_config, 'is_nonlinear', False):
                if hasattr(model, 'nu_networks') and net_key in model.nu_networks:
                    with torch.no_grad():
                        nu_star_pred = model.forward_nu_network(net_key, eval_points)
                        nu_dom = nu_star_pred * local_nu0
                else:
                    B_mag_sub = torch.sqrt(Bx_sub_phys**2 + By_sub_phys**2 + 1e-12)
                    nu_dom = domain.evaluate_reluctivity(eval_points, B_magnitude_tensor=B_mag_sub, is_nonlinear=True).to(computation_device)
            else:
                nu_dom = domain.evaluate_reluctivity(eval_points, is_nonlinear=False).to(computation_device)

            hx_dom, hy_dom = domain.evaluate_magnetization_vector(eval_points)
            hx_dom, hy_dom = hx_dom.to(computation_device), hy_dom.to(computation_device)
            jz_dom = domain.evaluate_current_density(eval_points).to(computation_device)

            res_pde = pde_evaluator.compute_linear_pde_residual(
                eval_points, Az_sub_star, nu_dom, jz_dom, hx_dom, hy_dom, domain=domain
            )

            A_z_phys = torch.where(mask_bool, Az_sub_phys.detach(), A_z_phys)
            B_x_phys = torch.where(mask_bool, Bx_sub_phys.detach(), B_x_phys)
            B_y_phys = torch.where(mask_bool, By_sub_phys.detach(), B_y_phys)
            nu_phys_all = torch.where(mask_bool, nu_dom.detach(), nu_phys_all)
            residual_total = torch.where(mask_bool, torch.abs(res_pde.detach()), residual_total)

    A_z_numpy = A_z_phys.cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)
    B_x_numpy = B_x_phys.cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)
    B_y_numpy = B_y_phys.cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)
    B_mag_numpy = np.sqrt(B_x_numpy ** 2 + B_y_numpy ** 2)
    mu_r_numpy = (VACUUM_RELUCTIVITY / torch.clamp(nu_phys_all, min=1e-6)).cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)
    residual_numpy = residual_total.cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)

    domains_dict = domains_data.get("domains", domains_data)
    shared_dict = domains_data.get("shared_interfaces", {})
    bg_domain = sim_domain.background_domain

    if_coords_list = []
    err_az_list = []
    err_bn_list = []
    err_ht_list = []

    if interface_evaluator is not None:
        for key, d in domains_dict.items():
            domain = d["domain_object"]
            net_key = resolve_domain_net_key(domain, model)
            outer_pts = d.get("outer_surface_points", d.get("surface_points"))
            if outer_pts is not None and outer_pts.shape[0] > 0 and net_key != 'background':
                pts_req = outer_pts.to(computation_device).detach().clone().requires_grad_(True)
                e_az, e_bn, e_ht = interface_evaluator.compute_pointwise_pair_components(
                    key_a=net_key, domain_a=domain, key_b='background', domain_b=bg_domain, pts=pts_req
                )
                if_coords_list.append(pts_req.detach().cpu().numpy())
                err_az_list.append(e_az.detach().cpu().numpy().ravel())
                err_bn_list.append(e_bn.detach().cpu().numpy().ravel())
                err_ht_list.append(e_ht.detach().cpu().numpy().ravel())

        for pair_key, pair_data in shared_dict.items():
            s_pts = pair_data.get("interface_points")
            if s_pts is not None and s_pts.shape[0] > 0:
                pts_req = s_pts.to(computation_device).detach().clone().requires_grad_(True)
                e_az, e_bn, e_ht = interface_evaluator.compute_pointwise_pair_components(
                    key_a=pair_data["key_a"], domain_a=pair_data["domain_a"],
                    key_b=pair_data["key_b"], domain_b=pair_data["domain_b"], pts=pts_req
                )
                if_coords_list.append(pts_req.detach().cpu().numpy())
                err_az_list.append(e_az.detach().cpu().numpy().ravel())
                err_bn_list.append(e_bn.detach().cpu().numpy().ravel())
                err_ht_list.append(e_ht.detach().cpu().numpy().ravel())

    if if_coords_list:
        if_coords_all = np.vstack(if_coords_list)
        err_az_all = np.concatenate(err_az_list)
        err_bn_all = np.concatenate(err_bn_list)
        err_ht_all = np.concatenate(err_ht_list)
    else:
        if_coords_all = np.empty((0, 2))
        err_az_all = np.empty((0,))
        err_bn_all = np.empty((0,))
        err_ht_all = np.empty((0,))

    bc_pts = domains_data.get("boundary_points")
    bc_coords_np = np.empty((0, 2))
    err_bc_all = np.empty((0,))
    boundary_obj = getattr(sim_domain, 'boundary', None)
    enforce_method = getattr(boundary_obj.physics_config, 'enforce_method', 'hard_factor') if boundary_obj else 'hard_factor'

    if bc_pts is not None and bc_pts.shape[0] > 0:
        bc_pts_dev = bc_pts.to(computation_device)
        bc_coords_np = bc_pts.cpu().detach().numpy()
        pot_val_phys = float(getattr(boundary_obj.physics_config, 'potential_value', 0.0))
        bc_phys_props = sim_domain.evaluate_global_physical_properties(bc_pts_dev)
        bc_mat_id = bc_phys_props["material_classification"].view(-1)

        err_bc_list = []
        for domain in sim_domain.domains_list:
            d_id = domain.domain_id
            net_key = resolve_domain_net_key(domain, model)
            mask = (bc_mat_id == float(d_id))
            if mask.any():
                sub_pts = bc_pts_dev[mask]
                pot_val_star = pot_val_phys / max(float(domain.A0), 1e-12)
                with torch.no_grad():
                    Az_bc_pred = model.forward_network(net_key, sub_pts)
                    sq_err = (Az_bc_pred - pot_val_star) ** 2
                err_bc_list.append(sq_err.cpu().view(-1).numpy())
        if err_bc_list:
            err_bc_all = np.concatenate(err_bc_list)

    subdomain_entries = []
    seen_net_keys = set()
    for dom in sim_domain.domains_list:
        nk = resolve_domain_net_key(dom, model)
        if nk not in seen_net_keys:
            seen_net_keys.add(nk)
            subdomain_entries.append((nk, getattr(dom, 'domain_name', nk)))
    for nk in model.networks.keys():
        if nk not in seen_net_keys:
            seen_net_keys.add(nk)
            subdomain_entries.append((nk, nk))

    num_subdomains = len(subdomain_entries)
    extra_rows = math.ceil(num_subdomains / 4) if num_subdomains > 0 else 0
    total_rows = 3 + extra_rows

    fig, axs = plt.subplots(total_rows, 4, figsize=(24, 5 * total_rows), squeeze=False)
    n_levels = getattr(vis_cfg, 'contour_levels', 60)

    def draw_domain_outlines(ax_target, color='#111111', linestyle='-', linewidth=1.0, alpha=0.85):
        for dom in sim_domain.domains_list:
            if getattr(dom, 'domain_name', '') != 'background' and dom.geometry_config.outline is not None:
                outline = np.array(dom.geometry_config.outline)
                closed_poly = np.vstack([outline, outline[0]])
                ax_target.plot(
                    closed_poly[:, 0], closed_poly[:, 1],
                    color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha, zorder=5
                )
                holes_cfg = getattr(dom.geometry_config, 'holes', None)
                if holes_cfg:
                    for hole_outline in holes_cfg:
                        if hole_outline is not None and len(hole_outline) >= 3:
                            hole_arr = np.array(hole_outline)
                            closed_hole = np.vstack([hole_arr, hole_arr[0]])
                            ax_target.plot(
                                closed_hole[:, 0], closed_hole[:, 1],
                                color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha, zorder=5
                            )

    ax_pts = axs[0, 0]
    ax_pts.set_title("Collocation point", fontsize=11, fontweight='bold')
    domain_colors = ['#1a365d', '#742a2a', '#1c4532', '#4a5568', '#44337a', '#7b341e']
    pair_colors = ['#800000', '#004080', '#004d40', '#4a148c', '#bf360c']

    for idx, (key, d) in enumerate(domains_dict.items()):
        c_dom = domain_colors[idx % len(domain_colors)]
        int_pts = d.get("interior_points")
        if int_pts is not None and int_pts.shape[0] > 0:
            pts_np = int_pts.detach().cpu().numpy()
            ax_pts.scatter(pts_np[:, 0], pts_np[:, 1], s=0.6, color=c_dom, marker='o', linewidths=0, alpha=0.55)
        surf_pts = d.get("outer_surface_points", d.get("surface_points"))
        if surf_pts is not None and surf_pts.shape[0] > 0:
            pts_np = surf_pts.detach().cpu().numpy()
            ax_pts.scatter(pts_np[:, 0], pts_np[:, 1], s=1.2, color=c_dom, marker='o', linewidths=0, alpha=0.85)

    for p_idx, (pair_key, pair_data) in enumerate(shared_dict.items()):
        if_pts = pair_data.get("interface_points")
        if if_pts is not None and if_pts.shape[0] > 0:
            pts_np = if_pts.detach().cpu().numpy()
            c_pair = pair_colors[p_idx % len(pair_colors)]
            ax_pts.scatter(pts_np[:, 0], pts_np[:, 1], s=1.2, color=c_pair, marker='o', linewidths=0, alpha=0.95)

    if bc_pts is not None and bc_pts.shape[0] > 0:
        ax_pts.scatter(bc_coords_np[:, 0], bc_coords_np[:, 1], s=1.5, color='#000000', marker='o', linewidths=0, alpha=0.9)

    draw_domain_outlines(ax_pts, color='#555555', linestyle='--', linewidth=0.8, alpha=0.6)
    ax_pts.set_xlim(visualizer_instance.x_bounds)
    ax_pts.set_ylim(visualizer_instance.y_bounds)
    ax_pts.set_aspect('equal')

    disc_levels = getattr(vis_cfg, 'res_discrete_levels', [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0])
    res_min = vis_cfg.res_vmin if vis_cfg.res_vmin is not None else float(disc_levels[0])
    res_max = vis_cfg.res_vmax if vis_cfg.res_vmax is not None else float(disc_levels[-1])
    res_scale_mode = getattr(vis_cfg, 'res_scale', 'log')

    if res_scale_mode == 'log' and disc_levels is not None:
        base_cmap = plt.get_cmap(vis_cfg.res_cmap, len(disc_levels) - 1)
        norm_res = mcolors.BoundaryNorm(disc_levels, ncolors=base_cmap.N, clip=True)
        levels_res = disc_levels
    elif res_scale_mode == 'log':
        base_cmap = plt.get_cmap(vis_cfg.res_cmap)
        norm_res = LogNorm(vmin=res_min, vmax=res_max, clip=True)
        levels_res = np.logspace(np.log10(res_min), np.log10(res_max), n_levels)
    else:
        base_cmap = plt.get_cmap(vis_cfg.res_cmap)
        levels_res = np.linspace(res_min, res_max, n_levels)
        norm_res = Normalize(vmin=res_min, vmax=res_max, clip=True)

    res_abs = np.clip(np.abs(residual_numpy), res_min, res_max)
    contour_res = axs[0, 1].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, res_abs,
        levels=levels_res, cmap=base_cmap, norm=norm_res
    )
    cbar_res = fig.colorbar(
        contour_res,
        ax=axs[0, 1],
        ticks=disc_levels if (res_scale_mode == 'log' and disc_levels is not None) else None
    )
    if res_scale_mode == 'log':
        cbar_res.ax.set_yscale('log')
    cbar_res.set_label("Residual Magnitude", fontsize=9)
    draw_domain_outlines(axs[0, 1], color='#FFFFFF', linestyle='--', linewidth=0.7, alpha=0.5)
    axs[0, 1].set_title("PDE residual map", fontsize=11, fontweight='bold')
    axs[0, 1].set_aspect('equal')

    has_bc_plot = (enforce_method == 'soft_loss') or ('loss_bc' in lmb)
    ax_loss = axs[0, 2]
    steps = visualizer_instance.epoch_history
    ax_loss.plot(steps, visualizer_instance.pde_loss_history, label="PDE loss", linewidth=1.2)
    ax_loss.plot(steps, visualizer_instance.az_loss_history, label=r"$A_z$ loss", linewidth=1.2)
    ax_loss.plot(steps, visualizer_instance.bn_loss_history, label=r"$B_n$ loss", linewidth=1.2)
    ax_loss.plot(steps, visualizer_instance.ht_loss_history, label=r"$H_t$ loss", linewidth=1.2)
    if has_bc_plot:
        ax_loss.plot(steps, visualizer_instance.bc_loss_history, label="BC loss", linewidth=1.2)

    domain_label_map = {
        resolve_domain_net_key(dom, model): getattr(dom, 'domain_name', resolve_domain_net_key(dom, model))
        for dom in sim_domain.domains_list
    }
    per_net_hist = getattr(visualizer_instance, 'per_net_loss_history', {})
    for net_key, net_vals in per_net_hist.items():
        if len(net_vals) == len(steps):
            d_label = domain_label_map.get(net_key, net_key)
            legend_lbl = f"{net_key} ({d_label})" if d_label != net_key else net_key
            ax_loss.plot(steps, net_vals, linestyle="--", linewidth=1.0, alpha=0.85, label=legend_lbl)

    ax_loss.set_yscale('log')
    ax_loss.set_title("Loss optimization", fontsize=11, fontweight='bold')
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, which="both", ls="--", alpha=0.25)
    ax_loss.legend(loc="upper right", fontsize=7.5, ncol=2 if len(per_net_hist) > 0 else 1)

    ax_w = axs[0, 3]
    if len(getattr(visualizer_instance, 'w_pde_history', [])) == len(steps):
        ax_w.plot(steps, visualizer_instance.w_pde_history, label="PDE", linewidth=1.2)
    ax_w.plot(steps, visualizer_instance.w_az_history, label=r"$A_z$", linewidth=1.2)
    ax_w.plot(steps, visualizer_instance.w_bn_history, label=r"$B_n$", linewidth=1.2)
    ax_w.plot(steps, visualizer_instance.w_ht_history, label=r"$H_t$", linewidth=1.2)
    if has_bc_plot:
        ax_w.plot(steps, visualizer_instance.w_bc_history, label="BC", linewidth=1.2)
    ax_w.set_title("Loss weight", fontsize=11, fontweight='bold')
    ax_w.set_xlabel("Step")
    ax_w.set_ylabel("Weight")
    ax_w.grid(True, which="both", ls="--", alpha=0.25)
    ax_w.legend(loc="upper right", fontsize=8.5)

    if_levels = getattr(vis_cfg, 'if_discrete_levels', [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2])
    if_min = getattr(vis_cfg, 'if_vmin', None)
    if_min = float(if_min) if if_min is not None else float(if_levels[0])
    if_max = getattr(vis_cfg, 'if_vmax', None)
    if_max = float(if_max) if if_max is not None else float(if_levels[-1])

    if res_scale_mode == 'log' and if_levels is not None:
        if_cmap = plt.get_cmap(vis_cfg.res_cmap, len(if_levels) - 1)
        norm_if = mcolors.BoundaryNorm(if_levels, ncolors=if_cmap.N, clip=True)
    elif res_scale_mode == 'log':
        if_cmap = plt.get_cmap(vis_cfg.res_cmap)
        norm_if = LogNorm(vmin=if_min, vmax=if_max, clip=True)
    else:
        if_cmap = plt.get_cmap(vis_cfg.res_cmap)
        norm_if = Normalize(vmin=if_min, vmax=if_max, clip=True)

    def plot_scatter_loss_map(ax_target, coords, err_vals, title_str, cbar_label):
        draw_domain_outlines(ax_target, color='#888888', linestyle='--', linewidth=0.8, alpha=0.7)
        if coords.shape[0] > 0 and err_vals.shape[0] > 0:
            err_clamped = np.clip(err_vals, if_min, if_max)
            sc = ax_target.scatter(
                coords[:, 0], coords[:, 1],
                c=err_clamped, cmap=if_cmap, norm=norm_if,
                s=6.0, marker='o', linewidths=0
            )
            cbar_if = fig.colorbar(
                sc,
                ax=ax_target,
                ticks=if_levels if (res_scale_mode == 'log' and if_levels is not None) else None
            )
            if res_scale_mode == 'log':
                cbar_if.ax.set_yscale('log')
            cbar_if.set_label(cbar_label, fontsize=9)
        ax_target.set_xlim(visualizer_instance.x_bounds)
        ax_target.set_ylim(visualizer_instance.y_bounds)
        ax_target.set_title(title_str, fontsize=11, fontweight='bold')
        ax_target.set_aspect('equal')

    plot_scatter_loss_map(axs[1, 0], bc_coords_np, err_bc_all, r"Boundary loss map", r"$(A_{z}^* - A_{z,\mathrm{bc}}^*)^2$")
    plot_scatter_loss_map(axs[1, 1], if_coords_all, err_az_all, r"$A_z$ interface loss map", r"$(A_{z,a}^* - A_{z,b}^*)^2$")
    plot_scatter_loss_map(axs[1, 2], if_coords_all, err_bn_all, r"$B_n$ interface loss map", r"$w_c (B_{n,a}^* - B_{n,b}^*)^2$")
    plot_scatter_loss_map(axs[1, 3], if_coords_all, err_ht_all, r"$H_t$ interface loss map", r"$w_c (\Delta H_t^* / \nu)^2$")

    mur_min = vis_cfg.mur_vmin if vis_cfg.mur_vmin is not None else 0.0
    mur_max = vis_cfg.mur_vmax if vis_cfg.mur_vmax is not None else 3000.0
    mu_r_clamped = np.clip(mu_r_numpy, mur_min, mur_max)

    if getattr(vis_cfg, 'mur_scale', 'linear') == 'log':
        mur_min_clean = max(mur_min, 1e-3)
        mur_max_clean = max(mur_max, mur_min_clean * 2.0)
        norm_mur = LogNorm(vmin=mur_min_clean, vmax=mur_max_clean)
        levels_mur = np.logspace(np.log10(mur_min_clean), np.log10(mur_max_clean), n_levels)
        lbl_mur = r"$\mu_r$ (Log Scale)"
    else:
        norm_mur = Normalize(vmin=mur_min, vmax=mur_max)
        levels_mur = np.linspace(mur_min, mur_max, n_levels)
        lbl_mur = r"$\mu_r$ (Linear Scale: 0 - 3000)"

    contour_mur = axs[2, 0].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, mu_r_clamped, levels=levels_mur,
        cmap=vis_cfg.mur_cmap, norm=norm_mur
    )
    fig.colorbar(contour_mur, ax=axs[2, 0], label=lbl_mur)
    draw_domain_outlines(axs[2, 0], color='#111111', linestyle='--', linewidth=0.7, alpha=0.6)
    axs[2, 0].set_title("Permeability map", fontsize=11, fontweight='bold')
    axs[2, 0].set_aspect('equal')

    az_min = float(vis_cfg.az_vmin) if getattr(vis_cfg, 'az_vmin', None) is not None else float(np.min(A_z_numpy))
    az_max = float(vis_cfg.az_vmax) if getattr(vis_cfg, 'az_vmax', None) is not None else float(np.max(A_z_numpy))
    if az_min > az_max:
        az_min, az_max = az_max, az_min
    A_z_clamped = np.clip(A_z_numpy, az_min, az_max)

    if getattr(vis_cfg, 'az_scale', 'linear') == 'log' and az_min > 0.0 and az_max > az_min:
        levels_az = np.logspace(np.log10(az_min), np.log10(az_max), n_levels)
        norm_az = LogNorm(vmin=az_min, vmax=az_max)
    else:
        levels_az = np.linspace(az_min, az_max, n_levels) if az_min != az_max else n_levels
        norm_az = Normalize(vmin=az_min, vmax=az_max)

    contour_az = axs[2, 1].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, A_z_clamped, levels=levels_az,
        cmap=vis_cfg.az_cmap, norm=norm_az
    )
    fig.colorbar(contour_az, ax=axs[2, 1], label=r"$A_z$ (Wb/m)")
    draw_domain_outlines(axs[2, 1], color='#111111', linestyle='--', linewidth=0.7, alpha=0.6)
    axs[2, 1].set_title(r"Az map", fontsize=11, fontweight='bold')
    axs[2, 1].set_aspect('equal')

    b_unit = getattr(vis_cfg, 'b_mag_unit', 'Tesla')
    b_scale = 1000.0 if b_unit == "mTesla" else 1.0
    B_mag_plot = B_mag_numpy * b_scale
    unit_str = "mTesla" if b_unit == "mTesla" else "T"

    b_min = float(vis_cfg.b_mag_vmin) if getattr(vis_cfg, 'b_mag_vmin', None) is not None else 0.0
    b_max = float(vis_cfg.b_mag_vmax) if getattr(vis_cfg, 'b_mag_vmax', None) is not None else float(np.max(B_mag_plot))
    if b_max <= b_min:
        b_max = b_min + 1e-12
    b_mag_clamped = np.clip(B_mag_plot, b_min, b_max)
    num_div = getattr(vis_cfg, 'b_mag_number_of_division', None)

    if getattr(vis_cfg, 'b_mag_cmap', 'jet') == "ansys_fem":
        if num_div is not None and num_div > 0:
            cmap_b = mcolors.LinearSegmentedColormap.from_list("ansys_fem_interp", ANSYS_FEM_HEX_COLORS, N=num_div)
            levels_b = np.linspace(b_min, b_max, num_div + 1)
            norm_b = mcolors.BoundaryNorm(levels_b, ncolors=cmap_b.N, clip=True)
        else:
            cmap_b = mcolors.ListedColormap(ANSYS_FEM_HEX_COLORS)
            levels_b = np.linspace(b_min, b_max, 21)
            norm_b = mcolors.BoundaryNorm(levels_b, ncolors=cmap_b.N, clip=True)
    else:
        cmap_b = vis_cfg.b_mag_cmap
        levels_b = np.linspace(b_min, b_max, n_levels)
        norm_b = Normalize(vmin=b_min, vmax=b_max)

    contour_b = axs[2, 2].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, b_mag_clamped, levels=levels_b,
        cmap=cmap_b, norm=norm_b
    )
    fig.colorbar(contour_b, ax=axs[2, 2], label=f"|B| ({unit_str})")
    draw_domain_outlines(axs[2, 2], color='#111111', linestyle='--', linewidth=0.7, alpha=0.6)
    axs[2, 2].set_title(r"|B| map", fontsize=11, fontweight='bold')
    axs[2, 2].set_aspect('equal')

    contour_b_bg = axs[2, 3].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, b_mag_clamped, levels=levels_b,
        cmap=cmap_b, norm=norm_b, alpha=0.3
    )
    fig.colorbar(contour_b_bg, ax=axs[2, 3], label=f"|B| ({unit_str})")
    step = max(1, visualizer_instance.resolution // 20)
    B_sub = np.maximum(B_mag_numpy[::step, ::step], 1e-12)
    axs[2, 3].quiver(
        visualizer_instance.X_grid[::step, ::step], visualizer_instance.Y_grid[::step, ::step],
        B_x_numpy[::step, ::step] / B_sub, B_y_numpy[::step, ::step] / B_sub,
        scale=30.0, color='black', pivot='mid'
    )
    draw_domain_outlines(axs[2, 3], color='#111111', linestyle='--', linewidth=0.7, alpha=0.6)
    axs[2, 3].set_title("B vector map", fontsize=11, fontweight='bold')
    axs[2, 3].set_aspect('equal')

    per_net_comp_hist = getattr(visualizer_instance, 'per_net_component_history', {})
    for idx, (net_key, dom_name) in enumerate(subdomain_entries):
        row_idx = 3 + (idx // 4)
        col_idx = idx % 4
        ax_sub = axs[row_idx, col_idx]
        comp_dict = per_net_comp_hist.get(net_key, {})

        if comp_dict:
            if len(comp_dict.get("total", [])) == len(steps):
                ax_sub.plot(steps, comp_dict["total"], label="Total", color="#111111", linestyle="--", linewidth=1.3)
            if len(comp_dict.get("loss_pde", [])) == len(steps):
                ax_sub.plot(steps, comp_dict["loss_pde"], label="PDE", linewidth=1.2)
            if len(comp_dict.get("loss_a", [])) == len(steps):
                ax_sub.plot(steps, comp_dict["loss_a"], label=r"$A_z$", linewidth=1.2)
            if len(comp_dict.get("loss_bn", [])) == len(steps):
                ax_sub.plot(steps, comp_dict["loss_bn"], label=r"$B_n$", linewidth=1.2)
            if len(comp_dict.get("loss_ht", [])) == len(steps):
                ax_sub.plot(steps, comp_dict["loss_ht"], label=r"$H_t$", linewidth=1.2)
            if has_bc_plot and len(comp_dict.get("loss_bc", [])) == len(steps):
                ax_sub.plot(steps, comp_dict["loss_bc"], label="BC", linewidth=1.2)
        elif net_key in per_net_hist and len(per_net_hist[net_key]) == len(steps):
            ax_sub.plot(steps, per_net_hist[net_key], label="Total", color="#111111", linestyle="--", linewidth=1.3)

        title_label = f"{dom_name} ({net_key})" if dom_name != net_key else net_key
        ax_sub.set_yscale('log')
        ax_sub.set_title(f"Loss: {title_label}", fontsize=11, fontweight='bold')
        ax_sub.set_xlabel("Step")
        ax_sub.set_ylabel("Loss")
        ax_sub.grid(True, which="both", ls="--", alpha=0.25)
        ax_sub.legend(loc="upper right", fontsize=8.0, ncol=2)

    for empty_idx in range(num_subdomains, extra_rows * 4):
        row_idx = 3 + (empty_idx // 4)
        col_idx = empty_idx % 4
        axs[row_idx, col_idx].axis('off')

    fig.suptitle(f"Training process: Step {epoch}; FPI step {fpi_step}", fontsize=16)
    top_margin = 1.0 - (0.12 / float(total_rows))
    plt.tight_layout(rect=[0, 0, 1, top_margin])

    frame_name = os.path.join(visualizer_instance.output_directory, f"frame_{len(visualizer_instance.frame_paths) + 1:05d}.png")
    plt.savefig(frame_name, dpi=100)
    plt.close(fig)

    visualizer_instance.frame_paths.append(frame_name)
    model.train()

    if getattr(vis_cfg, 'display_colab_frames', False):
        try:
            from IPython.display import Image, display, clear_output
            clear_output(wait=True)
            print(f"[*] Live Colab Frame at Step {epoch} (FPI step {fpi_step}): {frame_name}")
            display(Image(filename=frame_name))
        except Exception:
            pass