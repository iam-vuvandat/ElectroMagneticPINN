import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import csv
import zipfile
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import torch

torch.set_float32_matmul_precision("high")

current_directory = os.path.dirname(os.path.abspath(__file__))
parent_directory = os.path.abspath(os.path.join(current_directory, ".."))
pinn_module_path = os.path.join(parent_directory, "src", "physics_informed_model")

if parent_directory not in sys.path:
    sys.path.insert(0, parent_directory)
if pinn_module_path not in sys.path:
    sys.path.insert(0, pinn_module_path)

from src.physics_informed_model.electro_magnetic_pinn import ElectroMagneticPINN
from src.physics_informed_model.checkpoint_engine.save_checkpoint import resolve_checkpoint_filepath
from src.physics_informed_model.training_engine.resolve_domain_net_key import resolve_domain_net_key

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5
})


def find_checkpoint_file(checkpoint_name, checkpoints_dir):
    candidates = [
        checkpoints_dir / checkpoint_name,
        checkpoints_dir / f"{checkpoint_name}.pkl",
        checkpoints_dir / f"{checkpoint_name}.pt",
        checkpoints_dir / f"{checkpoint_name}.pth",
        resolve_checkpoint_filepath(checkpoint_name),
        Path(f"{resolve_checkpoint_filepath(checkpoint_name)}.pkl")
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    raise FileNotFoundError(f"Checkpoint not found for '{checkpoint_name}' in '{checkpoints_dir}'.")


def load_pinn_from_checkpoint(checkpoint_name, checkpoints_dir):
    ckpt_path = find_checkpoint_file(checkpoint_name, checkpoints_dir)
    print(f"[*] Loading checkpoint: {ckpt_path}")
    return ElectroMagneticPINN.from_checkpoint(str(ckpt_path))


def compute_domain_field_and_gradients(pinn_arch, net_key, pts_tensor, scale_L0, scale_A0):
    pts_scaled = pts_tensor / scale_L0
    az_scaled = pinn_arch.forward_network(net_key, pts_scaled)
    if az_scaled.ndim == 1:
        az_scaled = az_scaled.unsqueeze(-1)
    az_phys = az_scaled * scale_A0
    grads = torch.autograd.grad(
        outputs=az_phys,
        inputs=pts_tensor,
        grad_outputs=torch.ones_like(az_phys),
        create_graph=False,
        retain_graph=False
    )[0]
    daz_dx = grads[:, 0:1]
    daz_dy = grads[:, 1:2]
    bx = daz_dy
    by = -daz_dx
    return (
        az_phys.detach().cpu().numpy().ravel(),
        bx.detach().cpu().numpy().ravel(),
        by.detach().cpu().numpy().ravel()
    )


def get_domain_by_candidates(sim_domain, candidate_names, fallback_index=None):
    domains_list = getattr(sim_domain, "domains_list", None) or []
    for name in candidate_names:
        if name == "background" and getattr(sim_domain, "background_domain", None) is not None:
            return sim_domain.background_domain
        for d in domains_list:
            if getattr(d, "domain_name", None) == name:
                return d
    material_domains = [d for d in domains_list if getattr(d, "domain_name", "") != "background"]
    if fallback_index is not None and 0 <= fallback_index < len(material_domains):
        return material_domains[fallback_index]
    return None


def get_domain_nu_values(pinn_arch, dom_obj, net_key, pts_tensor, scale_L0, scale_nu0):
    mu0 = 4.0 * np.pi * 1e-7
    phys = getattr(dom_obj, "physics_config", None)
    is_nonlinear = bool(getattr(phys, "is_nonlinear", False))
    if is_nonlinear and hasattr(pinn_arch, "nu_networks") and net_key in pinn_arch.nu_networks:
        pts_scaled = pts_tensor / scale_L0
        with torch.no_grad():
            nu_scaled = pinn_arch.forward_nu_network(net_key, pts_scaled)
        return (nu_scaled.detach().cpu().numpy().ravel()) * scale_nu0
    mu_r = float(getattr(phys, "relative_permeability", 1.0)) if phys is not None else 1.0
    return np.full(pts_tensor.shape[0], 1.0 / (mu_r * mu0), dtype=np.float64)


def evaluate_interface_jumps(pinn_model, num_pts=400):
    sim_domain = pinn_model.simulation_domain_engine_instance
    pinn_arch = pinn_model.pinn_architecture_instance
    device = pinn_model.computation_device

    scale_L0 = float(pinn_model.L0)
    scale_nu0 = float(pinn_model.nu0)
    scale_A0 = float(pinn_model.A0)

    iron_dom = get_domain_by_candidates(sim_domain, ("iron_yoke", "domain_1"), fallback_index=0)
    mag_l_dom = get_domain_by_candidates(sim_domain, ("magnet_left", "domain_2"), fallback_index=1)
    mag_r_dom = get_domain_by_candidates(sim_domain, ("magnet_right", "domain_3"), fallback_index=2)
    bg_dom = get_domain_by_candidates(sim_domain, ("background",))

    if any(d is None for d in (iron_dom, mag_l_dom, mag_r_dom, bg_dom)) or pinn_arch is None:
        return {
            "rms_delta_az": np.nan,
            "rms_delta_bn": np.nan,
            "rms_delta_ht": np.nan
        }

    key_iron = resolve_domain_net_key(iron_dom, pinn_arch)
    key_mag_l = resolve_domain_net_key(mag_l_dom, pinn_arch)
    key_mag_r = resolve_domain_net_key(mag_r_dom, pinn_arch)
    key_bg = resolve_domain_net_key(bg_dom, pinn_arch)

    for k in (key_iron, key_mag_l, key_mag_r, key_bg):
        if k not in pinn_arch.networks:
            return {
                "rms_delta_az": np.nan,
                "rms_delta_bn": np.nan,
                "rms_delta_ht": np.nan
            }

    pinn_arch.eval()

    delta_az_list = []
    delta_bn_list = []
    delta_ht_list = []

    def accumulate_segment(p1, p2, normal_vec, dom_a, key_a, dom_b, key_b):
        t = np.linspace(0.02, 0.98, num_pts, dtype=np.float32)[:, None]
        xy = (1.0 - t) * np.array(p1, dtype=np.float32) + t * np.array(p2, dtype=np.float32)
        nx, ny = normal_vec
        tx, ty = -ny, nx

        pts_a = torch.tensor(xy, dtype=torch.float32, device=device, requires_grad=True)
        az_a, bx_a, by_a = compute_domain_field_and_gradients(pinn_arch, key_a, pts_a, scale_L0, scale_A0)
        nu_a = get_domain_nu_values(pinn_arch, dom_a, key_a, pts_a, scale_L0, scale_nu0)

        pts_b = torch.tensor(xy, dtype=torch.float32, device=device, requires_grad=True)
        az_b, bx_b, by_b = compute_domain_field_and_gradients(pinn_arch, key_b, pts_b, scale_L0, scale_A0)
        nu_b = get_domain_nu_values(pinn_arch, dom_b, key_b, pts_b, scale_L0, scale_nu0)

        bn_a = bx_a * nx + by_a * ny
        bn_b = bx_b * nx + by_b * ny

        ht_a = nu_a * (bx_a * tx + by_a * ty)
        ht_b = nu_b * (bx_b * tx + by_b * ty)

        delta_az_list.append(az_a - az_b)
        delta_bn_list.append(bn_a - bn_b)
        delta_ht_list.append(ht_a - ht_b)

    accumulate_segment([-0.06, -0.03], [0.06, -0.03], (0.0, -1.0), iron_dom, key_iron, bg_dom, key_bg)
    accumulate_segment([-0.06, -0.03], [-0.06, 0.0], (-1.0, 0.0), iron_dom, key_iron, bg_dom, key_bg)
    accumulate_segment([0.06, -0.03], [0.06, 0.0], (1.0, 0.0), iron_dom, key_iron, bg_dom, key_bg)
    accumulate_segment([-0.06, 0.0], [-0.05, 0.0], (0.0, 1.0), iron_dom, key_iron, bg_dom, key_bg)
    accumulate_segment([-0.005, 0.0], [0.005, 0.0], (0.0, 1.0), iron_dom, key_iron, bg_dom, key_bg)
    accumulate_segment([0.05, 0.0], [0.06, 0.0], (0.0, 1.0), iron_dom, key_iron, bg_dom, key_bg)

    accumulate_segment([-0.05, 0.0], [-0.005, 0.0], (0.0, 1.0), iron_dom, key_iron, mag_l_dom, key_mag_l)
    accumulate_segment([0.005, 0.0], [0.05, 0.0], (0.0, 1.0), iron_dom, key_iron, mag_r_dom, key_mag_r)

    accumulate_segment([-0.05, 0.0], [-0.05, 0.018], (-1.0, 0.0), mag_l_dom, key_mag_l, bg_dom, key_bg)
    accumulate_segment([-0.005, 0.0], [-0.005, 0.018], (1.0, 0.0), mag_l_dom, key_mag_l, bg_dom, key_bg)
    accumulate_segment([-0.05, 0.018], [-0.005, 0.018], (0.0, 1.0), mag_l_dom, key_mag_l, bg_dom, key_bg)

    accumulate_segment([0.005, 0.0], [0.005, 0.018], (-1.0, 0.0), mag_r_dom, key_mag_r, bg_dom, key_bg)
    accumulate_segment([0.05, 0.0], [0.05, 0.018], (1.0, 0.0), mag_r_dom, key_mag_r, bg_dom, key_bg)
    accumulate_segment([0.005, 0.018], [0.05, 0.018], (0.0, 1.0), mag_r_dom, key_mag_r, bg_dom, key_bg)

    all_daz = np.concatenate(delta_az_list)
    all_dbn = np.concatenate(delta_bn_list)
    all_dht = np.concatenate(delta_ht_list)

    return {
        "rms_delta_az": float(np.sqrt(np.mean(all_daz**2))),
        "rms_delta_bn": float(np.sqrt(np.mean(all_dbn**2))),
        "rms_delta_ht": float(np.sqrt(np.mean(all_dht**2)))
    }


def evaluate_checkpoint_case(stage_id, w_pde, checkpoint_name, checkpoints_dir, grid_x_mm, grid_y_mm):
    pinn_model = load_pinn_from_checkpoint(checkpoint_name, checkpoints_dir)

    vis = getattr(pinn_model, "visualizer_instance", None)
    has_history = vis is not None and len(getattr(vis, "epoch_history", [])) > 0

    if has_history:
        epochs_arr = np.array(vis.epoch_history, dtype=np.int64)
        total_loss_arr = np.array(vis.loss_history, dtype=np.float64)
        pde_loss_arr = np.array(vis.pde_loss_history, dtype=np.float64)
        az_loss_arr = np.array(vis.az_loss_history, dtype=np.float64)
        bn_loss_arr = np.array(vis.bn_loss_history, dtype=np.float64)
        ht_loss_arr = np.array(vis.ht_loss_history, dtype=np.float64)
        bc_loss_arr = np.array(vis.bc_loss_history, dtype=np.float64)
        interface_total_arr = az_loss_arr + bn_loss_arr + ht_loss_arr
    else:
        epochs_arr = np.array([], dtype=np.int64)
        total_loss_arr = np.array([], dtype=np.float64)
        pde_loss_arr = np.array([], dtype=np.float64)
        az_loss_arr = np.array([], dtype=np.float64)
        bn_loss_arr = np.array([], dtype=np.float64)
        ht_loss_arr = np.array([], dtype=np.float64)
        bc_loss_arr = np.array([], dtype=np.float64)
        interface_total_arr = np.array([], dtype=np.float64)

    res_x = len(grid_x_mm)
    res_y = len(grid_y_mm)
    x_m = grid_x_mm / 1000.0
    y_m = grid_y_mm / 1000.0
    X_m, Y_m = np.meshgrid(x_m, y_m)

    eval_pts = torch.tensor(
        np.column_stack((X_m.ravel(), Y_m.ravel())),
        dtype=torch.float32,
        device=pinn_model.computation_device
    ).requires_grad_(True)

    A_z_pinn, B_x_pinn, B_y_pinn = pinn_model.evaluate_fields(eval_pts, return_numpy=True)
    az_map = A_z_pinn.reshape(res_y, res_x)
    bx_map = B_x_pinn.reshape(res_y, res_x)
    by_map = B_y_pinn.reshape(res_y, res_x)
    b_mag_map = np.sqrt(bx_map**2 + by_map**2)

    line_x_mm = np.linspace(-100.0, 100.0, 501)
    line_x_m = line_x_mm / 1000.0

    pts_gap_line = torch.tensor(
        np.column_stack((line_x_m, np.full_like(line_x_m, 0.009))),
        dtype=torch.float32,
        device=pinn_model.computation_device
    ).requires_grad_(True)
    az_gap, bx_gap, by_gap = pinn_model.evaluate_fields(pts_gap_line, return_numpy=True)
    b_gap = np.sqrt(bx_gap**2 + by_gap**2)

    pts_iron_line = torch.tensor(
        np.column_stack((line_x_m, np.full_like(line_x_m, -0.015))),
        dtype=torch.float32,
        device=pinn_model.computation_device
    ).requires_grad_(True)
    az_iron, bx_iron, by_iron = pinn_model.evaluate_fields(pts_iron_line, return_numpy=True)
    b_iron = np.sqrt(bx_iron**2 + by_iron**2)

    iron_mask = (X_m >= -0.06) & (X_m <= 0.06) & (Y_m >= -0.03) & (Y_m <= 0.0)
    gap_mask = (X_m >= -0.005) & (X_m <= 0.005) & (Y_m >= 0.0) & (Y_m <= 0.018)

    max_b_iron = float(np.max(b_mag_map[iron_mask]))
    mean_b_iron = float(np.mean(b_mag_map[iron_mask]))
    max_b_gap = float(np.max(b_mag_map[gap_mask]))
    mean_b_gap = float(np.mean(b_mag_map[gap_mask]))

    jumps = evaluate_interface_jumps(pinn_model, num_pts=400)

    del pinn_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "stage": stage_id,
        "iron_pde_weight": float(w_pde),
        "checkpoint_name": checkpoint_name,
        "has_history": has_history,
        "epochs": epochs_arr,
        "total_loss": total_loss_arr,
        "pde_loss": pde_loss_arr,
        "az_loss": az_loss_arr,
        "bn_loss": bn_loss_arr,
        "ht_loss": ht_loss_arr,
        "bc_loss": bc_loss_arr,
        "interface_total": interface_total_arr,
        "az_map": az_map,
        "b_mag_map": b_mag_map,
        "line_x_mm": line_x_mm,
        "az_gap_line": az_gap.ravel(),
        "b_gap_line": b_gap.ravel(),
        "az_iron_line": az_iron.ravel(),
        "b_iron_line": b_iron.ravel(),
        "max_b_iron": max_b_iron,
        "mean_b_iron": mean_b_iron,
        "max_b_gap": max_b_gap,
        "mean_b_gap": mean_b_gap,
        "rms_delta_az": jumps["rms_delta_az"],
        "rms_delta_bn": jumps["rms_delta_bn"],
        "rms_delta_ht": jumps["rms_delta_ht"]
    }


def draw_geometry_outlines(ax):
    yoke_poly = np.array([[-60.0, -30.0], [60.0, -30.0], [60.0, 0.0], [-60.0, 0.0], [-60.0, -30.0]])
    mag_l_poly = np.array([[-50.0, 0.0], [-5.0, 0.0], [-5.0, 18.0], [-50.0, 18.0], [-50.0, 0.0]])
    mag_r_poly = np.array([[5.0, 0.0], [50.0, 0.0], [50.0, 18.0], [5.0, 18.0], [5.0, 0.0]])
    for poly in (yoke_poly, mag_l_poly, mag_r_poly):
        ax.plot(poly[:, 0], poly[:, 1], color="#111111", linestyle="--", linewidth=0.9, alpha=0.75)


def smooth_curve(values, window=50):
    if len(values) < window or window <= 1:
        return values
    kernel = np.ones(window, dtype=np.float64) / float(window)
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def main():
    checkpoints_dir = Path(parent_directory) / "checkpoints"
    output_dir = Path(parent_directory) / "figure_checkpoint_comparison_wpde_1_100_1000_15k"
    output_dir.mkdir(parents=True, exist_ok=True)

    stage_specs = [
        (1, 1.0, "toymodel1_stage1_warmup15k_iron_wpde_1"),
        (2, 100.0, "toymodel1_stage2_warmup15k_iron_wpde_100"),
        (3, 1000.0, "toymodel1_stage3_warmup15k_iron_wpde_1000")
    ]

    grid_x_mm = np.linspace(-120.0, 120.0, 241)
    grid_y_mm = np.linspace(-120.0, 120.0, 241)

    results = []
    for stage_id, w_pde, ckpt_name in stage_specs:
        res = evaluate_checkpoint_case(
            stage_id=stage_id,
            w_pde=w_pde,
            checkpoint_name=ckpt_name,
            checkpoints_dir=checkpoints_dir,
            grid_x_mm=grid_x_mm,
            grid_y_mm=grid_y_mm
        )
        results.append(res)

    colors = ["#1565C0", "#E65100", "#2E7D32"]
    linestyles = ["-", "--", "-."]

    if all(r["has_history"] for r in results):
        fig_loss, axs_loss = plt.subplots(1, 3, figsize=(18, 5.2), dpi=140)
        for res, color in zip(results, colors):
            w_val = int(res["iron_pde_weight"])
            ep = res["epochs"]
            lbl = rf"$w_{{\mathrm{{PDE,iron}}}} = {w_val}$"
            axs_loss[0].plot(ep, smooth_curve(res["total_loss"], 50), color=color, lw=1.5, label=lbl)
            axs_loss[1].plot(ep, smooth_curve(res["pde_loss"], 50), color=color, lw=1.5, label=lbl)
            axs_loss[2].plot(ep, smooth_curve(res["interface_total"], 50), color=color, lw=1.5, label=lbl)

        titles_loss = [
            "Total Loss (Smoothed)",
            "Weighted PDE Loss (All Domains)",
            r"Total Interface Loss ($A_z + B_n + H_t$)"
        ]
        for ax, title_str in zip(axs_loss, titles_loss):
            ax.set_yscale("log")
            ax.set_title(title_str, fontweight="bold")
            ax.set_xlabel("Adam Warm-up Epoch")
            ax.set_ylabel("Loss")
            ax.grid(True, which="both", linestyle="--", alpha=0.3)
            ax.legend(loc="upper right", fontsize=9.5)

        fig_loss.suptitle(
            "Checkpoint Loss Comparison Across Iron Domain PDE Weights (1, 100, 1000) - 15k Epochs",
            fontsize=13,
            fontweight="bold"
        )
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        loss_fig_path = output_dir / "comparison_loss_from_checkpoints_15k.png"
        fig_loss.savefig(loss_fig_path, dpi=300)
        print(f"[*] Saved loss comparison figure to: {loss_fig_path}")

        fig_iface, axs_iface = plt.subplots(1, 3, figsize=(18, 5.2), dpi=140)
        for res, color in zip(results, colors):
            w_val = int(res["iron_pde_weight"])
            ep = res["epochs"]
            lbl = rf"$w_{{\mathrm{{PDE,iron}}}} = {w_val}$"
            axs_iface[0].plot(ep, smooth_curve(res["az_loss"], 50), color=color, lw=1.5, label=lbl)
            axs_iface[1].plot(ep, smooth_curve(res["bn_loss"], 50), color=color, lw=1.5, label=lbl)
            axs_iface[2].plot(ep, smooth_curve(res["ht_loss"], 50), color=color, lw=1.5, label=lbl)

        titles_iface = [
            r"Potential Continuity Loss ($\mathcal{L}_{A_z}$)",
            r"Normal Flux Continuity Loss ($\mathcal{L}_{B_n}$)",
            r"Tangential Field Continuity Loss ($\mathcal{L}_{H_t}$)"
        ]
        for ax, title_str in zip(axs_iface, titles_iface):
            ax.set_yscale("log")
            ax.set_title(title_str, fontweight="bold")
            ax.set_xlabel("Adam Warm-up Epoch")
            ax.set_ylabel("Interface Loss Component")
            ax.grid(True, which="both", linestyle="--", alpha=0.3)
            ax.legend(loc="upper right", fontsize=9.5)

        fig_iface.suptitle(
            "Interface Loss Component Breakdown Across Iron Domain PDE Weights (1, 100, 1000) - 15k Epochs",
            fontsize=13,
            fontweight="bold"
        )
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        iface_fig_path = output_dir / "comparison_interface_breakdown_from_checkpoints_15k.png"
        fig_iface.savefig(iface_fig_path, dpi=300)
        print(f"[*] Saved interface breakdown comparison figure to: {iface_fig_path}")
    else:
        loss_fig_path = None
        iface_fig_path = None
        print("[!] Loss history arrays not found inside checkpoints; skipping loss curve plots.")

    fig_fields, axs_fields = plt.subplots(2, 3, figsize=(18, 10.5), dpi=140)
    levels_b = np.linspace(0.0, 2.0, 101)
    cmap_b = plt.get_cmap("turbo", 100)
    norm_b = mcolors.BoundaryNorm(levels_b, ncolors=cmap_b.N, clip=True)
    az_vmin, az_vmax = -0.02, 0.01
    extent = [grid_x_mm.min(), grid_x_mm.max(), grid_y_mm.min(), grid_y_mm.max()]

    for col_idx, res in enumerate(results):
        w_val = int(res["iron_pde_weight"])
        ax_az = axs_fields[0, col_idx]
        im_az = ax_az.imshow(
            np.clip(res["az_map"], az_vmin, az_vmax),
            extent=extent,
            origin="lower",
            cmap="RdBu_r",
            vmin=az_vmin,
            vmax=az_vmax,
            aspect="equal"
        )
        ax_az.contour(
            grid_x_mm,
            grid_y_mm,
            res["az_map"],
            levels=25,
            colors="black",
            linewidths=0.45,
            alpha=0.55
        )
        draw_geometry_outlines(ax_az)
        ax_az.axhline(9.0, color="#0D47A1", linestyle=":", linewidth=0.9, alpha=0.8)
        ax_az.axhline(-15.0, color="#B71C1C", linestyle=":", linewidth=0.9, alpha=0.8)
        ax_az.set_title(rf"$A_z$ (Wb/m) | $w_{{\mathrm{{PDE,iron}}}} = {w_val}$", fontweight="bold")
        ax_az.set_xlabel("X (mm)")
        ax_az.set_ylabel("Y (mm)")
        cbar_az = fig_fields.colorbar(im_az, ax=ax_az, fraction=0.046, pad=0.03)
        cbar_az.set_label(r"$A_z$ (Wb/m)")

        ax_b = axs_fields[1, col_idx]
        im_b = ax_b.imshow(
            res["b_mag_map"],
            extent=extent,
            origin="lower",
            cmap=cmap_b,
            norm=norm_b,
            aspect="equal"
        )
        draw_geometry_outlines(ax_b)
        ax_b.axhline(9.0, color="white", linestyle=":", linewidth=0.9, alpha=0.85)
        ax_b.axhline(-15.0, color="white", linestyle=":", linewidth=0.9, alpha=0.85)
        ax_b.set_title(rf"$|B|$ (Tesla) | $w_{{\mathrm{{PDE,iron}}}} = {w_val}$", fontweight="bold")
        ax_b.set_xlabel("X (mm)")
        ax_b.set_ylabel("Y (mm)")
        cbar_b = fig_fields.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.03)
        cbar_b.set_label(r"$|B|$ (T)")

    fig_fields.suptitle(
        "2D Field Distribution Comparison from Saved Checkpoints ($w_{\\mathrm{PDE,iron}} \\in \\{1, 100, 1000\\}$) - 15k Epochs",
        fontsize=13,
        fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fields_fig_path = output_dir / "comparison_2d_fields_from_checkpoints_15k.png"
    fig_fields.savefig(fields_fig_path, dpi=300)
    print(f"[*] Saved 2D field comparison figure to: {fields_fig_path}")

    fig_lines, axs_lines = plt.subplots(2, 2, figsize=(15, 9.2), dpi=140)
    for res, color, ls in zip(results, colors, linestyles):
        w_val = int(res["iron_pde_weight"])
        lbl = rf"$w_{{\mathrm{{PDE,iron}}}} = {w_val}$"
        lx = res["line_x_mm"]

        axs_lines[0, 0].plot(lx, res["az_gap_line"], color=color, linestyle=ls, lw=1.7, label=lbl)
        axs_lines[0, 1].plot(lx, res["b_gap_line"], color=color, linestyle=ls, lw=1.7, label=lbl)
        axs_lines[1, 0].plot(lx, res["az_iron_line"], color=color, linestyle=ls, lw=1.7, label=lbl)
        axs_lines[1, 1].plot(lx, res["b_iron_line"], color=color, linestyle=ls, lw=1.7, label=lbl)

    for col_idx in range(2):
        for bound_x in (-50.0, -5.0, 5.0, 50.0):
            axs_lines[0, col_idx].axvline(bound_x, color="#555555", linestyle=":", linewidth=0.8, alpha=0.6)
        for bound_x in (-60.0, 60.0):
            axs_lines[1, col_idx].axvline(bound_x, color="#555555", linestyle=":", linewidth=0.8, alpha=0.6)

    axs_lines[0, 0].set_title(r"$A_z(x)$ Cut Across Magnets & Air Gap ($y = 9\text{ mm}$)", fontweight="bold")
    axs_lines[0, 0].set_ylabel(r"$A_z$ (Wb/m)")
    axs_lines[0, 1].set_title(r"$|B|(x)$ Cut Across Magnets & Air Gap ($y = 9\text{ mm}$)", fontweight="bold")
    axs_lines[0, 1].set_ylabel(r"$|B|$ (T)")
    axs_lines[1, 0].set_title(r"$A_z(x)$ Cut Inside Iron Yoke ($y = -15\text{ mm}$)", fontweight="bold")
    axs_lines[1, 0].set_ylabel(r"$A_z$ (Wb/m)")
    axs_lines[1, 1].set_title(r"$|B|(x)$ Cut Inside Iron Yoke ($y = -15\text{ mm}$)", fontweight="bold")
    axs_lines[1, 1].set_ylabel(r"$|B|$ (T)")

    for ax in axs_lines.ravel():
        ax.set_xlabel("X (mm)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=9.5)

    fig_lines.suptitle(
        "1D Quantitative Line Profile Comparison Across Iron PDE Weights (1, 100, 1000) - 15k Epochs",
        fontsize=13,
        fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    lines_fig_path = output_dir / "comparison_1d_profiles_from_checkpoints_15k.png"
    fig_lines.savefig(lines_fig_path, dpi=300)
    print(f"[*] Saved 1D line profiles figure to: {lines_fig_path}")

    csv_path = output_dir / "comparison_metrics_summary_15k.csv"
    header = [
        "stage",
        "iron_pde_weight",
        "final_total_loss",
        "final_pde_loss",
        "final_interface_loss",
        "rms_delta_az",
        "rms_delta_bn",
        "rms_delta_ht",
        "max_b_iron_T",
        "mean_b_iron_T",
        "max_b_gap_T",
        "mean_b_gap_T"
    ]

    print("\n=========================================================================================================")
    print("STAGE | w_PDE_iron | Final Total | Final PDE  | Final Iface | RMS dAz    | RMS dBn   | RMS dHt   | Max |B| Iron")
    print("=========================================================================================================")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for res in results:
            f_tot = float(res["total_loss"][-1]) if res["has_history"] else np.nan
            f_pde = float(res["pde_loss"][-1]) if res["has_history"] else np.nan
            f_ifc = float(res["interface_total"][-1]) if res["has_history"] else np.nan
            row = [
                res["stage"],
                res["iron_pde_weight"],
                f_tot,
                f_pde,
                f_ifc,
                res["rms_delta_az"],
                res["rms_delta_bn"],
                res["rms_delta_ht"],
                res["max_b_iron"],
                res["mean_b_iron"],
                res["max_b_gap"],
                res["mean_b_gap"]
            ]
            writer.writerow(row)
            print(
                f"  {res['stage']}   | {res['iron_pde_weight']:10.1f} | "
                f"{f_tot:11.3e} | {f_pde:10.3e} | {f_ifc:11.3e} | "
                f"{res['rms_delta_az']:10.3e} | {res['rms_delta_bn']:9.3e} | "
                f"{res['rms_delta_ht']:9.3e} | {res['max_b_iron']:9.4f} T"
            )
    print("=========================================================================================================")
    print(f"[*] Saved quantitative summary table to: {csv_path}")

    if "google.colab" in sys.modules:
        from IPython.display import Image, display
        if loss_fig_path is not None and loss_fig_path.exists():
            display(Image(filename=str(loss_fig_path)))
        if iface_fig_path is not None and iface_fig_path.exists():
            display(Image(filename=str(iface_fig_path)))
        display(Image(filename=str(fields_fig_path)))
        display(Image(filename=str(lines_fig_path)))

        zip_path = Path(parent_directory) / "toymodel1_checkpoint_comparison_wpde_1_100_1000_15k.zip"
        print(f"[*] Google Colab environment detected. Archiving comparison results to: {zip_path}...")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file_item in output_dir.rglob("*"):
                if file_item.is_file():
                    zf.write(file_item, arcname=f"{output_dir.name}/{file_item.relative_to(output_dir)}")

        print(f"[*] Preparing download: {zip_path}...")
        from google.colab import files
        files.download(str(zip_path))


if __name__ == "__main__":
    main()