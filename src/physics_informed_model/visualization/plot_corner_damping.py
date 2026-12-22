import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from physics_domain.physical_equations.maxwell_pde_loss import MaxwellPDELoss
from physics_domain.physical_equations.interface_loss import InterfaceLoss


def _draw_domain_outlines(ax_target, sim_domain, color='#111111', linestyle='--', linewidth=0.9, alpha=0.8):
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


def plot_corner_damping(pinn_instance, domains_data=None, resolution=200, save_path=None, show=True):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5
    })

    sim_domain = pinn_instance.simulation_domain_engine_instance
    device = getattr(
        pinn_instance,
        'computation_device',
        torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    )

    pde_eval = getattr(pinn_instance, 'maxwell_pde_loss_instance', None)
    if pde_eval is None:
        pde_eval = MaxwellPDELoss(electro_magnetic_pinn=pinn_instance)

    if_eval = getattr(pinn_instance, 'interface_loss_instance', None)
    if if_eval is None:
        if_eval = InterfaceLoss(electro_magnetic_pinn=pinn_instance)

    if domains_data is None:
        if pinn_instance.collocation_sampler_instance is None:
            from physics_domain.collocation_sampler import CollocationSampler
            pinn_instance.collocation_sampler_instance = CollocationSampler(
                electro_magnetic_pinn=pinn_instance,
                device=device
            )
        domains_data = pinn_instance.collocation_sampler_instance.generate_all_domain_points()

    x_bounds = sim_domain.x_boundaries_tuple
    y_bounds = sim_domain.y_boundaries_tuple
    x_coords = np.linspace(x_bounds[0], x_bounds[1], int(resolution))
    y_coords = np.linspace(y_bounds[0], y_bounds[1], int(resolution))
    X_grid, Y_grid = np.meshgrid(x_coords, y_coords)
    grid_pts = torch.tensor(
        np.column_stack((X_grid.ravel(), Y_grid.ravel())),
        dtype=torch.float32,
        device=device
    )

    with torch.no_grad():
        phys_props = sim_domain.evaluate_global_physical_properties(grid_pts)
        mat_id = phys_props["material_classification"].view(-1)
        pde_w_tensor = torch.ones((grid_pts.shape[0], 1), dtype=torch.float32, device=device)

        for domain in sim_domain.domains_list:
            d_id = domain.domain_id
            mask = (mat_id == float(d_id))
            if mask.any():
                enable_damp = bool(getattr(domain.training_config, 'enable_pde_corner_damping', True))
                if enable_damp:
                    damp_scale = float(getattr(domain.training_config, 'pde_corner_damping_scale', 25.0))
                    damp_power = float(getattr(domain.training_config, 'pde_corner_damping_power', 2.0))
                    pde_w_tensor[mask] = pde_eval.compute_corner_weights(
                        grid_pts[mask], scale=damp_scale, power=damp_power
                    )

    pde_w_grid = pde_w_tensor.detach().cpu().numpy().reshape(int(resolution), int(resolution))

    domains_dict = domains_data.get("domains", domains_data)
    shared_dict = domains_data.get("shared_interfaces", {})
    bg_domain = sim_domain.background_domain

    if_coords_list = []
    if_w_list = []

    with torch.no_grad():
        for key, d in domains_dict.items():
            domain = d["domain_object"]
            if getattr(domain, 'domain_name', '') == 'background':
                continue
            outer_pts = d.get("outer_surface_points", d.get("surface_points"))
            if outer_pts is not None and outer_pts.shape[0] > 0:
                pts_dev = outer_pts.to(device).detach()
                geom = if_eval.precompute_pair_geometry(domain, bg_domain, pts_dev)
                corner_w = geom[4]
                if_coords_list.append(pts_dev.cpu().numpy())
                if_w_list.append(corner_w.cpu().numpy().ravel())

        for pair_key, pair_data in shared_dict.items():
            s_pts = pair_data.get("interface_points")
            if s_pts is not None and s_pts.shape[0] > 0:
                pts_dev = s_pts.to(device).detach()
                geom = if_eval.precompute_pair_geometry(
                    pair_data["domain_a"], pair_data["domain_b"], pts_dev
                )
                corner_w = geom[4]
                if_coords_list.append(pts_dev.cpu().numpy())
                if_w_list.append(corner_w.cpu().numpy().ravel())

    if if_coords_list:
        if_coords_all = np.vstack(if_coords_list)
        if_w_all = np.concatenate(if_w_list)
    else:
        if_coords_all = np.empty((0, 2))
        if_w_all = np.empty((0,))

    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5), dpi=150)
    norm = Normalize(vmin=0.0, vmax=1.0)
    levels = np.linspace(0.0, 1.0, 51)

    c0 = axs[0].contourf(X_grid, Y_grid, np.clip(pde_w_grid, 0.0, 1.0), levels=levels, cmap="viridis", norm=norm)
    cbar0 = fig.colorbar(c0, ax=axs[0])
    cbar0.set_label(r"PDE corner weight $w_{\mathrm{PDE}}$")
    _draw_domain_outlines(axs[0], sim_domain, color='#FFFFFF', linestyle='--', linewidth=0.9, alpha=0.8)
    axs[0].set_xlim(x_bounds)
    axs[0].set_ylim(y_bounds)
    axs[0].set_xlabel("x (m)")
    axs[0].set_ylabel("y (m)")
    axs[0].set_title("PDE Corner Damping Factor", fontweight="bold")
    axs[0].set_aspect("equal")

    _draw_domain_outlines(axs[1], sim_domain, color='#666666', linestyle='--', linewidth=0.9, alpha=0.7)
    if if_coords_all.shape[0] > 0:
        sc = axs[1].scatter(
            if_coords_all[:, 0], if_coords_all[:, 1],
            c=np.clip(if_w_all, 0.0, 1.0),
            cmap="viridis",
            norm=norm,
            s=8.0,
            marker="o",
            linewidths=0
        )
        cbar1 = fig.colorbar(sc, ax=axs[1])
        cbar1.set_label(r"Interface corner weight $w_c$")
    axs[1].set_xlim(x_bounds)
    axs[1].set_ylim(y_bounds)
    axs[1].set_xlabel("x (m)")
    axs[1].set_ylabel("y (m)")
    axs[1].set_title(r"Interface Corner Damping Factor ($B_n, H_t$)", fontweight="bold")
    axs[1].set_aspect("equal")
    axs[1].grid(True, linestyle=":", alpha=0.35)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Corner damping visualization saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, axs
