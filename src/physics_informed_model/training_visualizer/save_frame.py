import os
import re
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import LogNorm, Normalize
from matplotlib.transforms import Bbox
from simulation_domain_engine.global_physical_properties_evaluation import VACUUM_RELUCTIVITY
from training_engine.resolve_domain_net_key import resolve_domain_net_key
from training_engine.compute_loss import build_subnetwork_label_map

ANSYS_FEM_HEX_COLORS = [
    '#0000FF', '#0036FF', '#006BFF', '#00A1FF', '#00D7FF',
    '#00FFF2', '#00FFBC', '#00FF86', '#00FF51', '#00FF1B',
    '#1BFF00', '#51FF00', '#86FF00', '#BCFF00', '#F2FF00',
    '#FFD700', '#FFA100', '#FF6B00', '#FF3600', '#FF0000'
]


def _get_subnetwork_color(index, total_count):
    cmap = plt.get_cmap('tab10' if total_count <= 10 else 'tab20')
    return cmap(index % cmap.N)


def _sanitize_filename(name):
    return re.sub(r'[^a-zA-Z0-9_-]+', '_', str(name)).strip('_').lower()


def _save_individual_subplots(fig, named_axes, output_dir, dpi=200):
    subplots_dir = os.path.join(output_dir, "subplots")
    os.makedirs(subplots_dir, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    saved_paths = []
    for name, ax, cbar in named_axes:
        if ax is None:
            continue
        boxes = [ax.get_tightbbox(renderer)]
        if cbar is not None and getattr(cbar, "ax", None) is not None:
            boxes.append(cbar.ax.get_tightbbox(renderer))
        full_bbox = Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted())
        full_bbox = full_bbox.padded(0.12)
        out_path = os.path.join(subplots_dir, f"{_sanitize_filename(name)}.png")
        fig.savefig(out_path, bbox_inches=full_bbox, dpi=dpi, facecolor='white')
        saved_paths.append(out_path)
    return saved_paths


def save_frame(
    visualizer_instance,
    epoch,
    loss_value,
    domains_data,
    loss_breakdown=None,
    fpi_step=None,
    subnetwork_loss_breakdown=None,
    subnetwork_grad_mean=None,
    subnetwork_norm_ratios=None
):
    tm = getattr(visualizer_instance.electro_magnetic_pinn, 'training_manager_instance', None)
    if loss_breakdown is None and tm is not None:
        loss_breakdown = getattr(tm, 'last_loss_breakdown', {})
    if loss_breakdown is None:
        loss_breakdown = {}
    if subnetwork_loss_breakdown is None and tm is not None:
        subnetwork_loss_breakdown = getattr(tm, 'last_subnetwork_loss_breakdown', {})
    if subnetwork_grad_mean is None and tm is not None:
        subnetwork_grad_mean = getattr(tm, 'last_subnetwork_grad_mean', {})
    if subnetwork_norm_ratios is None and tm is not None:
        subnetwork_norm_ratios = getattr(tm, 'last_subnetwork_norm_ratios', {})
    if fpi_step is None:
        fpi_step = getattr(tm, 'current_fpi_step', 0) if tm is not None else 0

    if not visualizer_instance.epoch_history or visualizer_instance.epoch_history[-1] != int(epoch):
        visualizer_instance.record_history(
            epoch,
            loss_value,
            loss_breakdown=loss_breakdown,
            subnetwork_loss_breakdown=subnetwork_loss_breakdown,
            subnetwork_grad_mean=subnetwork_grad_mean,
            subnetwork_norm_ratios=subnetwork_norm_ratios
        )

    model = visualizer_instance.electro_magnetic_pinn.pinn_architecture_instance
    pde_evaluator = visualizer_instance.electro_magnetic_pinn.maxwell_pde_loss_instance
    interface_evaluator = visualizer_instance.electro_magnetic_pinn.interface_loss_instance
    sim_domain = visualizer_instance.electro_magnetic_pinn.simulation_domain_engine_instance
    vis_cfg = visualizer_instance.electro_magnetic_pinn.visualization_config

    model.eval()
    computation_device = next(model.parameters()).device
    eval_points = visualizer_instance.eval_points_tensor.to(computation_device).detach().clone().requires_grad_(True)

    with torch.no_grad():
        phys_props = sim_domain.evaluate_global_physical_properties(eval_points)
        mat_id = phys_props["material_classification"].view(-1)

    A_z_phys = torch.zeros((eval_points.shape[0], 1), device=computation_device)
    B_x_phys = torch.zeros((eval_points.shape[0], 1), device=computation_device)
    B_y_phys = torch.zeros((eval_points.shape[0], 1), device=computation_device)
    nu_phys_all = torch.zeros((eval_points.shape[0], 1), device=computation_device)
    residual_total = torch.zeros((eval_points.shape[0], 1), device=computation_device)

    for domain in sim_domain.domains_list:
        d_id = domain.domain_id
        net_key = resolve_domain_net_key(domain, model)
        mask_flat = (mat_id == float(d_id))
        if mask_flat.any():
            sub_pts = eval_points[mask_flat].detach().clone().requires_grad_(True)
            Az_sub_star = model.forward_network(net_key, sub_pts)
            grad_sub_star = torch.autograd.grad(
                outputs=Az_sub_star, inputs=sub_pts,
                grad_outputs=torch.ones_like(Az_sub_star), create_graph=True
            )[0]
            Az_sub_phys = Az_sub_star * sim_domain.A0
            Bx_sub_phys = grad_sub_star[:, 1:2] * sim_domain.A0
            By_sub_phys = -grad_sub_star[:, 0:1] * sim_domain.A0

            nu_star_net = None
            if getattr(domain.physics_config, 'is_nonlinear', False):
                if hasattr(model, 'nu_networks') and net_key in model.nu_networks:
                    nu_star_net = model.forward_nu_network(net_key, sub_pts)
                    nu_dom = (nu_star_net * sim_domain.nu0).detach()
                else:
                    B_mag_sub = torch.sqrt(Bx_sub_phys**2 + By_sub_phys**2 + 1e-12)
                    nu_dom = domain.evaluate_reluctivity(sub_pts, B_magnitude_tensor=B_mag_sub, is_nonlinear=True).to(computation_device)
            else:
                nu_dom = domain.evaluate_reluctivity(sub_pts, is_nonlinear=False).to(computation_device)

            hx_dom, hy_dom = domain.evaluate_magnetization_vector(sub_pts)
            hx_dom, hy_dom = hx_dom.to(computation_device), hy_dom.to(computation_device)
            jz_dom = domain.evaluate_current_density(sub_pts).to(computation_device)

            res_pde = pde_evaluator.compute_linear_pde_residual(
                sub_pts, Az_sub_star, nu_dom, jz_dom, hx_dom, hy_dom, nu_star_net=nu_star_net
            )

            A_z_phys[mask_flat] = Az_sub_phys.detach()
            B_x_phys[mask_flat] = Bx_sub_phys.detach()
            B_y_phys[mask_flat] = By_sub_phys.detach()
            nu_phys_all[mask_flat] = nu_dom.detach()
            residual_total[mask_flat] = torch.abs(res_pde.detach())

    A_z_numpy = A_z_phys.cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)
    B_x_numpy = B_x_phys.cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)
    B_y_numpy = B_y_phys.cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)
    B_mag_numpy = np.sqrt(B_x_numpy ** 2 + B_y_numpy ** 2)
    mu_r_numpy = (VACUUM_RELUCTIVITY / torch.clamp(nu_phys_all, min=1e-6)).cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)
    residual_numpy = residual_total.cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)

    pde_w_numpy = getattr(visualizer_instance, '_cached_pde_corner_w_numpy', None)
    if pde_w_numpy is None or pde_w_numpy.shape != (visualizer_instance.resolution, visualizer_instance.resolution):
        with torch.no_grad():
            pde_w_tensor = torch.ones((eval_points.shape[0], 1), dtype=eval_points.dtype, device=computation_device)
            if pde_evaluator is not None and hasattr(pde_evaluator, 'compute_corner_weights'):
                for domain in sim_domain.domains_list:
                    d_id = domain.domain_id
                    mask_flat = (mat_id == float(d_id))
                    if mask_flat.any():
                        enable_damp = bool(getattr(domain.training_config, 'enable_pde_corner_damping', True))
                        if enable_damp:
                            damp_scale = float(getattr(domain.training_config, 'pde_corner_damping_scale', 25.0))
                            damp_power = float(getattr(domain.training_config, 'pde_corner_damping_power', 2.0))
                            pde_w_tensor[mask_flat] = pde_evaluator.compute_corner_weights(
                                eval_points[mask_flat], scale=damp_scale, power=damp_power
                            )
        pde_w_numpy = pde_w_tensor.detach().cpu().numpy().reshape(visualizer_instance.resolution, visualizer_instance.resolution)
        visualizer_instance._cached_pde_corner_w_numpy = pde_w_numpy

    domains_dict = domains_data.get("domains", domains_data)
    shared_dict = domains_data.get("shared_interfaces", {})
    bg_domain = sim_domain.background_domain

    if_coords_list = []
    err_az_list = []
    err_bn_list = []
    err_ht_list = []
    if_w_list = []

    if interface_evaluator is not None:
        for key, d in domains_dict.items():
            domain = d["domain_object"]
            net_key = resolve_domain_net_key(domain, model)
            outer_pts = d.get("outer_surface_points", d.get("surface_points"))
            if outer_pts is not None and outer_pts.shape[0] > 0 and net_key != 'background':
                pts_req = outer_pts.to(computation_device).detach().clone().requires_grad_(True)
                geom = interface_evaluator.precompute_pair_geometry(domain, bg_domain, pts_req)
                e_az, e_bn, e_ht = interface_evaluator.compute_pointwise_pair_components(
                    key_a=net_key, domain_a=domain, key_b='background', domain_b=bg_domain, pts=pts_req,
                    precomputed_geom=geom
                )
                if_coords_list.append(pts_req.detach().cpu().numpy())
                err_az_list.append(e_az.detach().cpu().numpy().ravel())
                err_bn_list.append(e_bn.detach().cpu().numpy().ravel())
                err_ht_list.append(e_ht.detach().cpu().numpy().ravel())
                if_w_list.append(geom[4].detach().cpu().numpy().ravel())

        for pair_key, pair_data in shared_dict.items():
            s_pts = pair_data.get("interface_points")
            if s_pts is not None and s_pts.shape[0] > 0:
                pts_req = s_pts.to(computation_device).detach().clone().requires_grad_(True)
                geom = interface_evaluator.precompute_pair_geometry(
                    pair_data["domain_a"], pair_data["domain_b"], pts_req
                )
                e_az, e_bn, e_ht = interface_evaluator.compute_pointwise_pair_components(
                    key_a=pair_data["key_a"], domain_a=pair_data["domain_a"],
                    key_b=pair_data["key_b"], domain_b=pair_data["domain_b"], pts=pts_req,
                    precomputed_geom=geom
                )
                if_coords_list.append(pts_req.detach().cpu().numpy())
                err_az_list.append(e_az.detach().cpu().numpy().ravel())
                err_bn_list.append(e_bn.detach().cpu().numpy().ravel())
                err_ht_list.append(e_ht.detach().cpu().numpy().ravel())
                if_w_list.append(geom[4].detach().cpu().numpy().ravel())

    if if_coords_list:
        if_coords_all = np.vstack(if_coords_list)
        err_az_all = np.concatenate(err_az_list)
        err_bn_all = np.concatenate(err_bn_list)
        err_ht_all = np.concatenate(err_ht_list)
        if_w_all = np.concatenate(if_w_list)
    else:
        if_coords_all = np.empty((0, 2))
        err_az_all = np.empty((0,))
        err_bn_all = np.empty((0,))
        err_ht_all = np.empty((0,))
        if_w_all = np.empty((0,))

    bc_pts = domains_data.get("boundary_points")
    bc_coords_np = np.empty((0, 2))
    err_bc_all = np.empty((0,))
    boundary_obj = getattr(sim_domain, 'boundary', None)

    if bc_pts is not None and bc_pts.shape[0] > 0:
        bc_pts_dev = bc_pts.to(computation_device)
        bc_coords_np = bc_pts.cpu().detach().numpy()
        pot_val_star = float(getattr(boundary_obj.physics_config, 'potential_value', 0.0)) / max(sim_domain.A0, 1e-12)
        bc_phys_props = sim_domain.evaluate_global_physical_properties(bc_pts_dev)
        bc_mat_id = bc_phys_props["material_classification"].view(-1)

        err_bc_list = []
        for domain in sim_domain.domains_list:
            d_id = domain.domain_id
            net_key = resolve_domain_net_key(domain, model)
            mask = (bc_mat_id == float(d_id))
            if mask.any():
                sub_pts = bc_pts_dev[mask]
                with torch.no_grad():
                    Az_bc_pred = model.forward_network(net_key, sub_pts)
                    sq_err = (Az_bc_pred - pot_val_star) ** 2
                err_bc_list.append(sq_err.cpu().view(-1).numpy())
        if err_bc_list:
            err_bc_all = np.concatenate(err_bc_list)

    subnet_labels = list(getattr(visualizer_instance, 'subnetwork_labels', []))
    if not subnet_labels:
        subnet_labels = list(build_subnetwork_label_map(model).values())
    num_subnets = len(subnet_labels)
    extra_rows = (num_subnets + 1) // 2
    total_rows = 6 + extra_rows
    fig_height = 5 * total_rows

    fig = plt.figure(figsize=(28, fig_height))
    gs = fig.add_gridspec(total_rows, 12)
    axs = [
        [fig.add_subplot(gs[r, c * 3:(c + 1) * 3]) for c in range(4)]
        for r in range(4)
    ]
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

    ax_pts = axs[0][0]
    ax_pts.set_title("Collocation points", fontsize=11, fontweight='bold')
    point_color = '#000000'

    for key, d in domains_dict.items():
        int_pts = d.get("interior_points")
        if int_pts is not None and int_pts.shape[0] > 0:
            pts_np = int_pts.detach().cpu().numpy()
            ax_pts.scatter(pts_np[:, 0], pts_np[:, 1], s=0.6, color=point_color, marker='o', linewidths=0, alpha=0.55)
        surf_pts = d.get("outer_surface_points", d.get("surface_points"))
        if surf_pts is not None and surf_pts.shape[0] > 0:
            pts_np = surf_pts.detach().cpu().numpy()
            ax_pts.scatter(pts_np[:, 0], pts_np[:, 1], s=1.2, color=point_color, marker='o', linewidths=0, alpha=0.85)

    for pair_key, pair_data in shared_dict.items():
        if_pts = pair_data.get("interface_points")
        if if_pts is not None and if_pts.shape[0] > 0:
            pts_np = if_pts.detach().cpu().numpy()
            ax_pts.scatter(pts_np[:, 0], pts_np[:, 1], s=1.2, color=point_color, marker='o', linewidths=0, alpha=0.95)

    if bc_pts is not None and bc_pts.shape[0] > 0:
        ax_pts.scatter(bc_coords_np[:, 0], bc_coords_np[:, 1], s=1.5, color=point_color, marker='o', linewidths=0, alpha=0.9)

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
    contour_res = axs[0][1].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, res_abs,
        levels=levels_res, cmap=base_cmap, norm=norm_res
    )
    cbar_res = fig.colorbar(
        contour_res,
        ax=axs[0][1],
        ticks=disc_levels if (res_scale_mode == 'log' and disc_levels is not None) else None
    )
    if res_scale_mode == 'log':
        cbar_res.ax.set_yscale('log')
    cbar_res.set_label("Residual Magnitude", fontsize=9)
    draw_domain_outlines(axs[0][1], color='#FFFFFF', linestyle='--', linewidth=0.7, alpha=0.5)
    axs[0][1].set_title("PDE residual map", fontsize=11, fontweight='bold')
    axs[0][1].set_aspect('equal')

    steps = visualizer_instance.epoch_history
    marker_kw = {'marker': 'o', 'markersize': 3} if len(steps) == 1 else {}

    ax_loss = axs[0][2]
    ax_loss.plot(steps, visualizer_instance.pde_loss_history, label="PDE loss", linewidth=1.2, **marker_kw)
    ax_loss.plot(steps, visualizer_instance.az_loss_history, label=r"$A_z$ loss", linewidth=1.2, **marker_kw)
    ax_loss.plot(steps, visualizer_instance.bn_loss_history, label=r"$B_n$ loss", linewidth=1.2, **marker_kw)
    ax_loss.plot(steps, visualizer_instance.ht_loss_history, label=r"$H_t$ loss", linewidth=1.2, **marker_kw)
    ax_loss.plot(steps, visualizer_instance.bc_loss_history, label="BC loss", linewidth=1.2, **marker_kw)
    ax_loss.set_yscale('log')
    ax_loss.set_title("Component loss history", fontsize=11, fontweight='bold')
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, which="both", ls="--", alpha=0.25)
    ax_loss.legend(loc="upper right", fontsize=8.5)

    ax_tot = axs[0][3]
    ax_tot.plot(steps, visualizer_instance.loss_history, label="Total loss", color="#111111", linewidth=1.4, **marker_kw)
    ax_tot.set_yscale('log')
    ax_tot.set_title("Total loss history", fontsize=11, fontweight='bold')
    ax_tot.set_xlabel("Step")
    ax_tot.set_ylabel("Total Loss")
    ax_tot.grid(True, which="both", ls="--", alpha=0.25)
    ax_tot.legend(loc="upper right", fontsize=8.5)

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
        cbar_if = None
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
        return cbar_if

    cbar_bc = plot_scatter_loss_map(axs[1][0], bc_coords_np, err_bc_all, r"Boundary loss map", r"$(A_{z}^* - A_{z,\mathrm{bc}}^*)^2$")
    cbar_az_if = plot_scatter_loss_map(axs[1][1], if_coords_all, err_az_all, r"$A_z$ interface loss map", r"$(A_{z,a}^* - A_{z,b}^*)^2$")
    cbar_bn_if = plot_scatter_loss_map(axs[1][2], if_coords_all, err_bn_all, r"$B_n$ interface loss map", r"$w_c (B_{n,a}^* - B_{n,b}^*)^2$")
    cbar_ht_if = plot_scatter_loss_map(axs[1][3], if_coords_all, err_ht_all, r"$H_t$ interface loss map", r"$w_c (\Delta H_t^*)^2$")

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

    contour_mur = axs[2][0].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, mu_r_clamped, levels=levels_mur,
        cmap=vis_cfg.mur_cmap, norm=norm_mur
    )
    cbar_mur = fig.colorbar(contour_mur, ax=axs[2][0], label=lbl_mur)
    draw_domain_outlines(axs[2][0], color='#111111', linestyle='--', linewidth=0.7, alpha=0.6)
    axs[2][0].set_title("Permeability map", fontsize=11, fontweight='bold')
    axs[2][0].set_aspect('equal')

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

    contour_az = axs[2][1].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, A_z_clamped, levels=levels_az,
        cmap=vis_cfg.az_cmap, norm=norm_az
    )
    cbar_az = fig.colorbar(contour_az, ax=axs[2][1], label=r"$A_z$ (Wb/m)")
    draw_domain_outlines(axs[2][1], color='#111111', linestyle='--', linewidth=0.7, alpha=0.6)
    axs[2][1].set_title(r"Az map", fontsize=11, fontweight='bold')
    axs[2][1].set_aspect('equal')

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

    contour_b = axs[2][2].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, b_mag_clamped, levels=levels_b,
        cmap=cmap_b, norm=norm_b
    )
    cbar_b = fig.colorbar(contour_b, ax=axs[2][2], label=f"|B| ({unit_str})")
    draw_domain_outlines(axs[2][2], color='#111111', linestyle='--', linewidth=0.7, alpha=0.6)
    axs[2][2].set_title(r"|B| map", fontsize=11, fontweight='bold')
    axs[2][2].set_aspect('equal')

    contour_b_bg = axs[2][3].contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid, b_mag_clamped, levels=levels_b,
        cmap=cmap_b, norm=norm_b, alpha=0.3
    )
    cbar_b_vec = fig.colorbar(contour_b_bg, ax=axs[2][3], label=f"|B| ({unit_str})")
    step = max(1, visualizer_instance.resolution // 20)
    B_sub = np.maximum(B_mag_numpy[::step, ::step], 1e-12)
    axs[2][3].quiver(
        visualizer_instance.X_grid[::step, ::step], visualizer_instance.Y_grid[::step, ::step],
        B_x_numpy[::step, ::step] / B_sub, B_y_numpy[::step, ::step] / B_sub,
        scale=30.0, color='black', pivot='mid'
    )
    draw_domain_outlines(axs[2][3], color='#111111', linestyle='--', linewidth=0.7, alpha=0.6)
    axs[2][3].set_title("B vector map", fontsize=11, fontweight='bold')
    axs[2][3].set_aspect('equal')

    ax_wcomp = axs[3][0]
    w_az_hist = getattr(visualizer_instance, 'weighted_az_loss_history', [])
    w_bn_hist = getattr(visualizer_instance, 'weighted_bn_loss_history', [])
    w_ht_hist = getattr(visualizer_instance, 'weighted_ht_loss_history', [])
    weighted_series = [
        ("PDE (w)", visualizer_instance.pde_loss_history),
        (r"$A_z$ (w)", w_az_hist if len(w_az_hist) == len(steps) else visualizer_instance.az_loss_history),
        (r"$B_n$ (w)", w_bn_hist if len(w_bn_hist) == len(steps) else visualizer_instance.bn_loss_history),
        (r"$H_t$ (w)", w_ht_hist if len(w_ht_hist) == len(steps) else visualizer_instance.ht_loss_history),
        ("BC (w)", visualizer_instance.bc_loss_history)
    ]
    plotted_w = False
    for s_label, s_vals in weighted_series:
        if len(s_vals) == len(steps) and len(s_vals) > 0 and max(s_vals) > 1e-15:
            ax_wcomp.plot(steps, s_vals, label=s_label, linewidth=1.2, **marker_kw)
            plotted_w = True
    if not plotted_w and len(steps) > 0:
        ax_wcomp.plot(steps, visualizer_instance.loss_history, label="Total", color="#111111", linewidth=1.2, **marker_kw)
    ax_wcomp.set_yscale('log')
    ax_wcomp.set_title("Weighted component loss history", fontsize=11, fontweight='bold')
    ax_wcomp.set_xlabel("Step")
    ax_wcomp.set_ylabel("Weighted Loss")
    ax_wcomp.grid(True, which="both", ls="--", alpha=0.25)
    ax_wcomp.legend(loc="upper right", fontsize=8.0)

    sub_loss_hist = getattr(visualizer_instance, 'subnetwork_loss_history', {})
    sub_grad_hist = getattr(visualizer_instance, 'subnetwork_grad_mean_history', {})
    sub_ratio_hist = getattr(visualizer_instance, 'subnetwork_norm_ratio_history', {})

    ax_sub_tot = axs[3][1]
    for s_idx, lbl in enumerate(subnet_labels):
        vals = sub_loss_hist.get(lbl, {}).get("total", [])
        if len(vals) == len(steps) and len(vals) > 0:
            ax_sub_tot.plot(
                steps, vals,
                label=lbl,
                color=_get_subnetwork_color(s_idx, num_subnets),
                linewidth=1.2,
                **marker_kw
            )
    ax_sub_tot.set_yscale('log')
    ax_sub_tot.set_title("All sub-networks total loss", fontsize=11, fontweight='bold')
    ax_sub_tot.set_xlabel("Step")
    ax_sub_tot.set_ylabel("Sub-network Total Loss")
    ax_sub_tot.grid(True, which="both", ls="--", alpha=0.25)
    if num_subnets > 0:
        ax_sub_tot.legend(loc="upper right", fontsize=8.0, ncol=1 if num_subnets <= 5 else 2)

    ax_sub_pde = axs[3][2]
    for s_idx, lbl in enumerate(subnet_labels):
        vals = sub_loss_hist.get(lbl, {}).get("raw_pde", [])
        if len(vals) == len(steps) and len(vals) > 0:
            ax_sub_pde.plot(
                steps, vals,
                label=lbl,
                color=_get_subnetwork_color(s_idx, num_subnets),
                linewidth=1.2,
                **marker_kw
            )
    ax_sub_pde.set_yscale('log')
    ax_sub_pde.set_title("All sub-networks raw PDE loss", fontsize=11, fontweight='bold')
    ax_sub_pde.set_xlabel("Step")
    ax_sub_pde.set_ylabel("Raw PDE MSE")
    ax_sub_pde.grid(True, which="both", ls="--", alpha=0.25)
    if num_subnets > 0:
        ax_sub_pde.legend(loc="upper right", fontsize=8.0, ncol=1 if num_subnets <= 5 else 2)

    ax_sub_grad = axs[3][3]
    for s_idx, lbl in enumerate(subnet_labels):
        vals = sub_grad_hist.get(lbl, [])
        if len(vals) == len(steps) and len(vals) > 0:
            ax_sub_grad.plot(
                steps, vals,
                label=lbl,
                color=_get_subnetwork_color(s_idx, num_subnets),
                linewidth=1.2,
                **marker_kw
            )
    ax_sub_grad.set_yscale('log')
    ax_sub_grad.set_title("All sub-networks mean gradient", fontsize=11, fontweight='bold')
    ax_sub_grad.set_xlabel("Step")
    ax_sub_grad.set_ylabel("Mean |grad|")
    ax_sub_grad.grid(True, which="both", ls="--", alpha=0.25)
    if num_subnets > 0:
        ax_sub_grad.legend(loc="upper right", fontsize=8.0, ncol=1 if num_subnets <= 5 else 2)

    norm_damp = Normalize(vmin=0.0, vmax=1.0)
    levels_damp = np.linspace(0.0, 1.0, 51)

    ax_pde_damp = fig.add_subplot(gs[4, 0:6])
    contour_pde_damp = ax_pde_damp.contourf(
        visualizer_instance.X_grid, visualizer_instance.Y_grid,
        np.clip(pde_w_numpy, 0.0, 1.0),
        levels=levels_damp, cmap="viridis", norm=norm_damp
    )
    cbar_pde_damp = fig.colorbar(contour_pde_damp, ax=ax_pde_damp)
    cbar_pde_damp.set_label(r"PDE corner weight $w_{\mathrm{PDE}}$", fontsize=9)
    draw_domain_outlines(ax_pde_damp, color='#FFFFFF', linestyle='--', linewidth=0.8, alpha=0.75)
    ax_pde_damp.set_xlim(visualizer_instance.x_bounds)
    ax_pde_damp.set_ylim(visualizer_instance.y_bounds)
    ax_pde_damp.set_title("PDE corner damping map", fontsize=11, fontweight='bold')
    ax_pde_damp.set_aspect('equal')

    cbar_if_damp = None
    ax_if_damp = fig.add_subplot(gs[4, 6:12])
    draw_domain_outlines(ax_if_damp, color='#888888', linestyle='--', linewidth=0.8, alpha=0.7)
    if if_coords_all.shape[0] > 0 and if_w_all.shape[0] > 0:
        sc_if_damp = ax_if_damp.scatter(
            if_coords_all[:, 0], if_coords_all[:, 1],
            c=np.clip(if_w_all, 0.0, 1.0),
            cmap="viridis", norm=norm_damp,
            s=6.0, marker='o', linewidths=0
        )
        cbar_if_damp = fig.colorbar(sc_if_damp, ax=ax_if_damp)
        cbar_if_damp.set_label(r"Interface corner weight $w_c$", fontsize=9)
    ax_if_damp.set_xlim(visualizer_instance.x_bounds)
    ax_if_damp.set_ylim(visualizer_instance.y_bounds)
    ax_if_damp.set_title(r"Interface corner damping map ($B_n, H_t$)", fontsize=11, fontweight='bold')
    ax_if_damp.set_aspect('equal')

    subnetwork_axes_entries = []
    for s_idx, lbl in enumerate(subnet_labels):
        row_idx = 6 + (s_idx // 2)
        base_col = (s_idx % 2) * 6
        dom_color = _get_subnetwork_color(s_idx, num_subnets)

        ax_dl = fig.add_subplot(gs[row_idx, base_col:base_col + 2])
        s_entry = sub_loss_hist.get(lbl, {})
        tot_vals = s_entry.get("total", [])
        if len(tot_vals) == len(steps) and len(tot_vals) > 0:
            ax_dl.plot(steps, tot_vals, label="Total", color="#111111", linewidth=1.4, **marker_kw)

        comp_specs = [
            ("pde", "PDE (w)", "#1f77b4", "-"),
            ("raw_pde", "PDE (raw)", "#1f77b4", "--"),
            ("az", r"$A_z$ (w)", "#ff7f0e", "-"),
            ("bn", r"$B_n$ (w)", "#2ca02c", "-"),
            ("ht", r"$H_t$ (w)", "#d62728", "-"),
            ("bc", "BC (w)", "#9467bd", "-")
        ]
        for mk, m_label, m_color, m_style in comp_specs:
            vals = s_entry.get(mk, [])
            if len(vals) == len(steps) and len(vals) > 0 and max(vals) > 1e-15:
                ax_dl.plot(
                    steps, vals,
                    label=m_label,
                    color=m_color,
                    linestyle=m_style,
                    linewidth=1.15,
                    **marker_kw
                )

        ax_dl.set_yscale('log')
        ax_dl.set_title(f"[{lbl}] Loss components", fontsize=10.5, fontweight='bold')
        ax_dl.set_xlabel("Step")
        ax_dl.set_ylabel("Loss")
        ax_dl.grid(True, which="both", ls="--", alpha=0.25)
        ax_dl.legend(loc="upper right", fontsize=7.0, ncol=2)

        ax_dg = fig.add_subplot(gs[row_idx, base_col + 2:base_col + 4])
        g_vals = sub_grad_hist.get(lbl, [])
        if len(g_vals) == len(steps) and len(g_vals) > 0:
            last_g = g_vals[-1]
            ax_dg.plot(
                steps, g_vals,
                label=f"mean(|g|) = {last_g:.2e}",
                color=dom_color,
                linewidth=1.35,
                **marker_kw
            )
        ax_dg.set_yscale('log')
        ax_dg.set_title(f"[{lbl}] Mean gradient", fontsize=10.5, fontweight='bold')
        ax_dg.set_xlabel("Step")
        ax_dg.set_ylabel("Mean |grad|")
        ax_dg.grid(True, which="both", ls="--", alpha=0.25)
        if len(g_vals) > 0:
            ax_dg.legend(loc="upper right", fontsize=8.0)

        ax_dr = fig.add_subplot(gs[row_idx, base_col + 4:base_col + 6])
        r_entry = sub_ratio_hist.get(lbl, {})
        ratio_specs = [
            ("az_ratio", r"$\max|A_z^*|$", "#ff7f0e"),
            ("b_ratio", r"$\max|B^*|$", "#1f77b4"),
            ("h_ratio", r"$\max|H^*|$", "#d62728"),
            ("nu_ratio", r"$\max(\nu^*)$", "#2ca02c"),
        ]
        plotted_r = False
        for rk, r_label, r_color in ratio_specs:
            vals = r_entry.get(rk, [])
            if len(vals) == len(steps) and len(vals) > 0 and max(vals) > 1e-15:
                last_r_val = vals[-1]
                ax_dr.plot(
                    steps, vals,
                    label=f"{r_label}={last_r_val:.2g}",
                    color=r_color,
                    linewidth=1.2,
                    **marker_kw
                )
                plotted_r = True
        ax_dr.axhline(1.0, color="#222222", linestyle="--", linewidth=1.0, alpha=0.75, label="ref=1")
        ax_dr.axhline(10.0, color="#b22222", linestyle=":", linewidth=1.0, alpha=0.75, label="ref=10")
        ax_dr.set_yscale('log')
        ax_dr.set_title(f"[{lbl}] Normalized ratios", fontsize=10.5, fontweight='bold')
        ax_dr.set_xlabel("Step")
        ax_dr.set_ylabel("max(|q|) / q0")
        ax_dr.grid(True, which="both", ls="--", alpha=0.25)
        if plotted_r:
            ax_dr.legend(loc="upper right", fontsize=6.8, ncol=2)

        subnetwork_axes_entries.extend([
            (f"subnetwork_{lbl}_loss_components", ax_dl, None),
            (f"subnetwork_{lbl}_mean_gradient", ax_dg, None),
            (f"subnetwork_{lbl}_normalized_ratios", ax_dr, None),
        ])

    # Row 5: Task timing breakdown (latest bar chart + history trend)
    task_keys = list(getattr(visualizer_instance, 'task_timing_keys', [
        "resample", "forward_pde", "forward_interface_bg", "forward_interface_shared",
        "forward_bc", "backward", "optim_step", "logging_vis"
    ]))
    task_steps = getattr(visualizer_instance, 'task_timing_steps', [])
    task_hist = getattr(visualizer_instance, 'task_timing_history', {})
    last_timings = getattr(visualizer_instance, 'last_task_timings_ms', {}) or {}
    task_colors = {
        "resample": "#7f7f7f",
        "forward_pde": "#1f77b4",
        "forward_interface_bg": "#ff7f0e",
        "forward_interface_shared": "#e377c2",
        "forward_bc": "#9467bd",
        "backward": "#d62728",
        "optim_step": "#2ca02c",
        "logging_vis": "#17becf",
    }

    ax_tbar = fig.add_subplot(gs[5, 0:4])
    bar_vals = [float(last_timings.get(k, 0.0)) for k in task_keys]
    bar_sum = sum(bar_vals)
    y_pos = np.arange(len(task_keys))
    bars = ax_tbar.barh(
        y_pos, bar_vals,
        color=[task_colors.get(k, "#555555") for k in task_keys],
        alpha=0.88
    )
    ax_tbar.set_yticks(y_pos)
    ax_tbar.set_yticklabels(task_keys, fontsize=9)
    ax_tbar.invert_yaxis()
    ax_tbar.set_xlabel("Time per epoch (ms)")
    ax_tbar.set_title(f"Task timing breakdown (latest total: {bar_sum:.1f} ms)", fontsize=11, fontweight='bold')
    ax_tbar.grid(True, axis='x', ls="--", alpha=0.3)
    if bar_sum > 0.0:
        x_lim_max = max(bar_vals) * 1.28
        ax_tbar.set_xlim(0.0, max(x_lim_max, 1.0))
        for rect, val in zip(bars, bar_vals):
            pct = 100.0 * val / bar_sum
            ax_tbar.text(
                val + 0.015 * x_lim_max,
                rect.get_y() + rect.get_height() / 2.0,
                f"{val:.1f} ms ({pct:.1f}%)",
                va='center', fontsize=8.5
            )

    ax_thist = fig.add_subplot(gs[5, 4:8])
    if task_steps:
        for k in task_keys:
            vals = task_hist.get(k, [])
            if len(vals) == len(task_steps) and max(vals) > 0.0:
                ax_thist.plot(
                    task_steps, vals,
                    label=k,
                    color=task_colors.get(k, "#555555"),
                    linewidth=1.25,
                    **({'marker': 'o', 'markersize': 3} if len(task_steps) == 1 else {})
                )
        ax_thist.legend(loc="upper right", fontsize=8.0, ncol=2)
    ax_thist.set_title("Task timing history (ms / profiled epoch)", fontsize=11, fontweight='bold')
    ax_thist.set_xlabel("Step")
    ax_thist.set_ylabel("Time (ms)")
    ax_thist.grid(True, which="both", ls="--", alpha=0.25)

    # Row 5 (right): FPI L2 convergence history across nonlinear domains
    ax_fpi = fig.add_subplot(gs[5, 8:12])
    tm_obj = getattr(visualizer_instance.electro_magnetic_pinn, 'training_manager_instance', None)
    tracker = getattr(tm_obj, 'fpi_tracker', None)
    fpi_hist = getattr(tracker, 'history', {}) if tracker is not None else {}
    t_cfg_vis = getattr(visualizer_instance.electro_magnetic_pinn, 'training_config', None)
    fpi_tol_vis = float(getattr(t_cfg_vis, 'fpi_tolerance', 1e-2))

    series_specs = [
        ("bh_rel_l2_mu", r"BH residual $L_2$ ($\mu_r$)", "#d62728", "-", 1.8, 0.95),
        ("bh_rel_l2_nu", r"BH residual $L_2$ ($\nu^*$)", "#1f77b4", "--", 1.5, 0.90),
        ("b_rel_l2", r"$|B|$ change $L_2$", "#2ca02c", "-", 1.5, 0.90),
        ("fpi_rel_l2_mu", r"FPI step $L_2$ ($\mu_r$)", "#ff7f0e", ":", 1.2, 0.70),
        ("net_rel_l2_mu", r"$\nu$-net fit $L_2$ ($\mu_r$)", "#9467bd", "-.", 1.2, 0.75),
    ]
    plotted_fpi = False
    if fpi_hist:
        max_len = max((len(d.get("bh_rel_l2_mu", d.get("fpi_rel_l2_mu", []))) for d in fpi_hist.values()), default=0)
        if max_len > 0:
            x_fpi = list(range(1, max_len + 1))
            fpi_marker = {'marker': 'o', 'markersize': 3.5} if max_len <= 10 else {}
            for key_name, lbl_txt, color_hex, ls_str, lw_val, alpha_val in series_specs:
                y_max = []
                for idx in range(max_len):
                    vals_at_idx = []
                    for d in fpi_hist.values():
                        seq = d.get(key_name, [])
                        if idx < len(seq):
                            v = float(seq[idx])
                            if np.isfinite(v) and v > 0.0:
                                vals_at_idx.append(v)
                    y_max.append(max(vals_at_idx) if vals_at_idx else np.nan)
                if any(np.isfinite(y_max)):
                    ax_fpi.plot(
                        x_fpi, y_max,
                        label=lbl_txt, color=color_hex, linestyle=ls_str,
                        linewidth=lw_val, alpha=alpha_val, **fpi_marker
                    )
                    plotted_fpi = True
            if fpi_tol_vis > 0.0:
                ax_fpi.axhline(fpi_tol_vis, color="#111111", linestyle="--", linewidth=1.0, alpha=0.6, label=f"tol = {fpi_tol_vis:.1e}")
            ax_fpi.set_yscale("log")
            ax_fpi.set_xticks(x_fpi if max_len <= 15 else np.linspace(1, max_len, 10, dtype=int))
            ax_fpi.legend(loc="upper right", fontsize=7.5, ncol=2)
    if not plotted_fpi:
        ax_fpi.text(0.5, 0.5, "FPI disabled or no FPI step yet", ha="center", va="center", transform=ax_fpi.transAxes, fontsize=9.5, color="#666666")
    ax_fpi.set_title("FPI L2 convergence (max over nonlinear domains)", fontsize=11, fontweight='bold')
    ax_fpi.set_xlabel("FPI iteration")
    ax_fpi.set_ylabel(r"Relative $L_2$ error")
    ax_fpi.grid(True, which="both", ls="--", alpha=0.25)

    fig.suptitle(f"Training process: Step {epoch}; FPI step {fpi_step}", fontsize=16)
    top_rect = max(0.95, 1.0 - 0.65 / float(fig_height))
    plt.tight_layout(rect=[0, 0, 1, top_rect])

    frame_name = os.path.join(visualizer_instance.output_directory, f"frame_{len(visualizer_instance.frame_paths) + 1:05d}.png")
    plt.savefig(frame_name, dpi=100)

    if getattr(vis_cfg, 'save_individual_subplots', True):
        named_axes = [
            ("01_collocation_points", axs[0][0], None),
            ("02_pde_residual_map", axs[0][1], cbar_res),
            ("03_component_loss_history", axs[0][2], None),
            ("04_total_loss_history", axs[0][3], None),
            ("05_boundary_loss_map", axs[1][0], cbar_bc),
            ("06_az_interface_loss_map", axs[1][1], cbar_az_if),
            ("07_bn_interface_loss_map", axs[1][2], cbar_bn_if),
            ("08_ht_interface_loss_map", axs[1][3], cbar_ht_if),
            ("09_permeability_map", axs[2][0], cbar_mur),
            ("10_az_map", axs[2][1], cbar_az),
            ("11_b_mag_map", axs[2][2], cbar_b),
            ("12_b_vector_map", axs[2][3], cbar_b_vec),
            ("13_weighted_component_loss_history", axs[3][0], None),
            ("14_all_subnetworks_total_loss", axs[3][1], None),
            ("15_all_subnetworks_raw_pde_loss", axs[3][2], None),
            ("16_all_subnetworks_mean_gradient", axs[3][3], None),
            ("17_pde_corner_damping_map", ax_pde_damp, cbar_pde_damp),
            ("18_interface_corner_damping_map", ax_if_damp, cbar_if_damp),
            ("19_task_timing_breakdown", ax_tbar, None),
            ("20_task_timing_history", ax_thist, None),
            ("21_fpi_l2_convergence", ax_fpi, None),
        ] + subnetwork_axes_entries
        visualizer_instance.subplot_paths = _save_individual_subplots(
            fig, named_axes, visualizer_instance.output_directory, dpi=getattr(vis_cfg, 'subplot_dpi', 200)
        )

    plt.close(fig)

    visualizer_instance.frame_paths.append(frame_name)
    model.train()

    if getattr(vis_cfg, 'display_colab_frames', False):
        try:
            from IPython.display import Image, display, clear_output
            clear_output(wait=True)
            print(f"Live Colab frame saved at step {epoch} (FPI step {fpi_step}): {frame_name}")
            display(Image(filename=frame_name))
        except Exception:
            pass