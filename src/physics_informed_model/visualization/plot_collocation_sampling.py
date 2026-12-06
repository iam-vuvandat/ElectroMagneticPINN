import matplotlib.pyplot as plt
import torch


def plot_collocation_sampling(domains_data, save_path=None, show=True):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5
    })

    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)

    domain_colors = ['#1a365d', '#742a2a', '#1c4532', '#4a5568', '#44337a', '#7b341e']
    pair_colors = ['#800000', '#004080', '#004d40', '#4a148c', '#bf360c']
    added_color = '#FF0000'

    domains_dict = domains_data.get("domains", {})
    shared_dict = domains_data.get("shared_interfaces", {})

    for idx, (domain_key, data) in enumerate(domains_dict.items()):
        domain_obj = data.get("domain_object")
        d_name = getattr(domain_obj, "domain_name", domain_key)
        c_dom = domain_colors[idx % len(domain_colors)]

        interior_pts = data.get("interior_points")
        surface_pts = data.get("outer_surface_points", data.get("surface_points"))

        if interior_pts is not None and interior_pts.shape[0] > 0:
            if hasattr(interior_pts, "cpu"):
                interior_pts = interior_pts.cpu().detach().numpy()
            init_int = int(data.get("initial_interior_count", interior_pts.shape[0]))
            if init_int > 0:
                ax.scatter(
                    interior_pts[:init_int, 0], interior_pts[:init_int, 1],
                    s=0.5, color=c_dom, marker='o', linewidths=0, alpha=0.55
                )
            if interior_pts.shape[0] > init_int:
                ax.scatter(
                    interior_pts[init_int:, 0], interior_pts[init_int:, 1],
                    s=0.9, color=added_color, marker='o', linewidths=0, alpha=0.85, zorder=4
                )

        if surface_pts is not None and surface_pts.shape[0] > 0:
            if hasattr(surface_pts, "cpu"):
                surface_pts = surface_pts.cpu().detach().numpy()
            init_surf = int(data.get("initial_surface_count", surface_pts.shape[0]))
            if init_surf > 0:
                ax.scatter(
                    surface_pts[:init_surf, 0], surface_pts[:init_surf, 1],
                    s=1.5, color=c_dom, marker='o', linewidths=0, alpha=0.75
                )
            if surface_pts.shape[0] > init_surf:
                ax.scatter(
                    surface_pts[init_surf:, 0], surface_pts[init_surf:, 1],
                    s=2.0, color=added_color, marker='o', linewidths=0, alpha=0.95, zorder=4
                )

    for p_idx, (pair_key, pair_data) in enumerate(shared_dict.items()):
        if_pts = pair_data.get("interface_points")
        if if_pts is not None and if_pts.shape[0] > 0:
            if hasattr(if_pts, "cpu"):
                if_pts = if_pts.cpu().detach().numpy()
            c_pair = pair_colors[p_idx % len(pair_colors)]
            init_if = int(pair_data.get("initial_interface_count", if_pts.shape[0]))
            if init_if > 0:
                ax.scatter(
                    if_pts[:init_if, 0], if_pts[:init_if, 1],
                    s=1.0, color=c_pair, marker='o', linewidths=0, alpha=0.95
                )
            if if_pts.shape[0] > init_if:
                ax.scatter(
                    if_pts[init_if:, 0], if_pts[init_if:, 1],
                    s=1.6, color=added_color, marker='o', linewidths=0, alpha=0.95, zorder=4
                )

    bc_pts = domains_data.get("boundary_points")
    if bc_pts is not None and bc_pts.shape[0] > 0:
        if hasattr(bc_pts, "cpu"):
            bc_pts = bc_pts.cpu().detach().numpy()
        init_bc = int(domains_data.get("initial_boundary_count", bc_pts.shape[0]))
        if init_bc > 0:
            ax.scatter(
                bc_pts[:init_bc, 0], bc_pts[:init_bc, 1],
                s=2.0, color='#000000', marker='o', linewidths=0, alpha=0.9
            )
        if bc_pts.shape[0] > init_bc:
            ax.scatter(
                bc_pts[init_bc:, 0], bc_pts[init_bc:, 1],
                s=2.4, color=added_color, marker='o', linewidths=0, alpha=0.95, zorder=4
            )

    ax.set_title("Categorized Collocation Points", fontsize=13, fontweight="bold")
    ax.set_xlabel("x (m)", fontsize=11)
    ax.set_ylabel("y (m)", fontsize=11)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.4)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[*] Saved categorized collocation points plot to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, ax