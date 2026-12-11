import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import pickle
import argparse
import traceback
import zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import torch
import torch.nn as nn
import torch.multiprocessing as mp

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

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5
})

STAGE_PDE_WEIGHTS = {
    1: 0.01,
    2: 1.0
}


def format_weight_tag(weight_val):
    return f"{float(weight_val):g}".replace(".", "p")


def set_deterministic_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _ensure_default_training_weights(training_cfg):
    weight_defaults = {
        "interface_potential_weight": 1.0,
        "interface_normal_flux_weight": 1.0,
        "interface_tangential_field_weight": 1.0,
    }
    for attr_name, default_val in weight_defaults.items():
        if getattr(training_cfg, attr_name, None) is None:
            setattr(training_cfg, attr_name, default_val)
    for attr_name, attr_val in vars(training_cfg).items():
        if attr_name.endswith("_weight") and attr_val is None:
            setattr(training_cfg, attr_name, 1.0)


def run_single_total_pde_weight_experiment(run_stage, total_pde_weight, warmup_epochs=15000, seed=42, output_dir=None):
    set_deterministic_seed(seed)

    w_tag = format_weight_tag(total_pde_weight)
    checkpoint_name = f"toymodel1_stage{run_stage}_warmup15k_total_wpde_{w_tag}.pkl"

    yoke_outline = [[-0.06, -0.03], [0.06, -0.03], [0.06, 0.0], [-0.06, 0.0]]
    magnet_left_outline = [[-0.05, 0.0], [-0.005, 0.0], [-0.005, 0.018], [-0.05, 0.018]]
    magnet_right_outline = [[0.005, 0.0], [0.05, 0.0], [0.05, 0.018], [0.005, 0.018]]

    magnet_left_coercive_dir = (0, 1)
    magnet_right_coercive_dir = (0, -1)

    magnet_material_name = "NdFe30"
    yoke_material_name = "steel_1008"

    device_label = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    print(f"\n======================================================================")
    print(f"[*] RUNNING CASE {run_stage} [{device_label}]: total pde_weight = {total_pde_weight} (Adam Warm-up: {warmup_epochs} steps)")
    print(f"======================================================================")

    pinn_model = ElectroMagneticPINN()
    sim_domain = pinn_model.simulation_domain_engine_instance

    sim_domain.physics_config.scale_L0 = 0.12
    sim_domain.physics_config.scale_H0 = 960000.0
    sim_domain.physics_config.scale_nu0 = 795774.715459
    sim_domain.physics_config.allow_overlapping_domains = False
    sim_domain.x_boundaries_tuple = (-0.12, 0.12)
    sim_domain.y_boundaries_tuple = (-0.12, 0.12)

    sim_domain.boundary.physics_config.enforce_method = "soft_loss"
    sim_domain.boundary.physics_config.potential_value = 0.0
    sim_domain.boundary.training_config.number_of_boundary_points = 2000
    sim_domain.boundary.training_config.boundary_loss_weight = 1.0

    pinn_model.sampler_config.dynamic_resampling = True
    pinn_model.sampler_config.resample_interval = 500
    pinn_model.sampler_config.resample_points_before_lbfgs_stage = False

    vis_sub_dir = (
        output_dir / f"frames_case{run_stage}_total_wpde_{w_tag}"
        if output_dir is not None
        else Path(f"frames_case{run_stage}_total_wpde_{w_tag}")
    )
    pinn_model.visualization_config.active = True
    pinn_model.visualization_config.output_directory = str(vis_sub_dir)
    pinn_model.visualization_config.display_colab_frames = False
    pinn_model.visualization_config.generate_gif_animation = False
    pinn_model.visualization_config.generate_mp4_video = False
    pinn_model.visualization_config.update_interval = warmup_epochs
    pinn_model.visualization_config.resolution = 120
    pinn_model.visualization_config.az_scale = "linear"
    pinn_model.visualization_config.az_vmin = -0.02
    pinn_model.visualization_config.az_vmax = 0.01

    pinn_model.training_config.enable_curriculum_weighting = False
    pinn_model.training_config.enable_relobralo = False

    pinn_model.training_config.enable_linear_warmup_stage = True
    pinn_model.training_config.enable_nonlinear_adaptation_stage = False
    pinn_model.training_config.enable_lbfgs_refinement_stage = False
    pinn_model.training_config.enable_lbfgs_after_warmup = False
    pinn_model.training_config.enable_lbfgs_after_fpi_step = False
    pinn_model.training_config.lbfgs_warmup_iterations = 0
    pinn_model.training_config.lbfgs_fpi_step_iterations = 0
    pinn_model.training_config.number_of_lbfgs_iterations = 0

    pinn_model.training_config.number_of_adam_epochs = warmup_epochs
    pinn_model.training_config.linear_warmup_epochs_ratio = 1.0
    pinn_model.training_config.fpi_outer_iterations = 0

    pinn_model.training_config.adam_learning_rate = 5e-4
    pinn_model.training_config.adam_eta_min = 5e-5
    pinn_model.training_config.adam_lr_scheduler = "linear"
    pinn_model.training_config.target_loss_threshold = 1e-16
    pinn_model.training_config.grad_clip_max_norm = 1.0
    pinn_model.training_config.max_non_finite_streak = 5
    pinn_model.training_config.adam_log_interval = 500

    pinn_model.training_config.pretrain_nu_epochs = 5000
    pinn_model.training_config.pretrain_nu_lr = 1e-3

    iron_yoke = sim_domain.create_material_domain(
        domain_name="iron_yoke",
        material_name=yoke_material_name,
        outline=yoke_outline
    )
    iron_yoke.physics_config.relative_permeability = 1000.0
    iron_yoke.physics_config.coercive = [0.0, 0.0]
    iron_yoke.physics_config.current = 0.0
    iron_yoke.physics_config.is_nonlinear = True

    iron_yoke.training_config.pde_weight = float(total_pde_weight)
    iron_yoke.training_config.pde_fading_beta = 0.0
    iron_yoke.training_config.sampling_density_multiplier = 1.0
    iron_yoke.training_config.number_of_interior_points = 3000
    iron_yoke.training_config.number_of_surface_points = 6000
    _ensure_default_training_weights(iron_yoke.training_config)

    iron_yoke.network_config.hidden_layers = 4
    iron_yoke.network_config.hidden_neurons = 128
    iron_yoke.network_config.activation_function = nn.Tanh()
    iron_yoke.network_config.fourier_features = True
    iron_yoke.network_config.fourier_sigma = 1.2
    iron_yoke.network_config.fourier_mapping_size = 128

    iron_yoke.nu_network_config.hidden_layers = 4
    iron_yoke.nu_network_config.hidden_neurons = 64
    iron_yoke.nu_network_config.activation_function = nn.Tanh()
    iron_yoke.nu_network_config.fourier_features = True
    iron_yoke.nu_network_config.fourier_sigma = 0.9
    iron_yoke.nu_network_config.fourier_mapping_size = 128
    iron_yoke.build_domain()

    magnet_left = sim_domain.create_material_domain(
        domain_name="magnet_left",
        material_name=magnet_material_name,
        outline=magnet_left_outline,
        coercive_direction=magnet_left_coercive_dir
    )
    magnet_left.physics_config.is_nonlinear = False
    magnet_left.training_config.pde_weight = float(total_pde_weight)
    magnet_left.training_config.number_of_interior_points = 1000
    magnet_left.training_config.number_of_surface_points = 4000
    _ensure_default_training_weights(magnet_left.training_config)
    magnet_left.network_config.hidden_layers = 4
    magnet_left.network_config.hidden_neurons = 64
    magnet_left.network_config.activation_function = nn.Tanh()
    magnet_left.network_config.fourier_features = True
    magnet_left.network_config.fourier_sigma = 1.2
    magnet_left.network_config.fourier_mapping_size = 128
    magnet_left.build_domain()

    magnet_right = sim_domain.create_material_domain(
        domain_name="magnet_right",
        material_name=magnet_material_name,
        outline=magnet_right_outline,
        coercive_direction=magnet_right_coercive_dir
    )
    magnet_right.physics_config.is_nonlinear = False
    magnet_right.training_config.pde_weight = float(total_pde_weight)
    magnet_right.training_config.number_of_interior_points = 1000
    magnet_right.training_config.number_of_surface_points = 4000
    _ensure_default_training_weights(magnet_right.training_config)
    magnet_right.network_config.hidden_layers = 4
    magnet_right.network_config.hidden_neurons = 64
    magnet_right.network_config.activation_function = nn.Tanh()
    magnet_right.network_config.fourier_features = True
    magnet_right.network_config.fourier_sigma = 1.2
    magnet_right.network_config.fourier_mapping_size = 128
    magnet_right.build_domain()

    bg_training_cfg = SimpleNamespace(
        pde_weight=float(total_pde_weight),
        pde_fading_beta=0.0,
        sampling_density_multiplier=1.0,
        number_of_interior_points=10000,
        number_of_surface_points=0,
        interface_potential_weight=1.0,
        interface_normal_flux_weight=1.0,
        interface_tangential_field_weight=1.0
    )
    bg_network_cfg = SimpleNamespace(
        hidden_layers=4,
        hidden_neurons=256,
        activation_function=nn.Tanh(),
        fourier_features=True,
        fourier_sigma=1.5,
        fourier_mapping_size=128
    )
    sim_domain.build_background_domain(
        domain_name="background",
        training_config=bg_training_cfg,
        network_config=bg_network_cfg
    )

    pinn_model.update_electromagnetic_pinn()
    pinn_model.execute_training_process()
    pinn_model.save_checkpoint(checkpoint_name)

    vis = pinn_model.visualizer_instance
    epochs_arr = np.array(vis.epoch_history, dtype=np.int64)
    total_loss_arr = np.array(vis.loss_history, dtype=np.float64)
    pde_loss_arr = np.array(vis.pde_loss_history, dtype=np.float64)
    unweighted_pde_arr = pde_loss_arr / max(float(total_pde_weight), 1e-16)
    az_loss_arr = np.array(vis.az_loss_history, dtype=np.float64)
    bn_loss_arr = np.array(vis.bn_loss_history, dtype=np.float64)
    ht_loss_arr = np.array(vis.ht_loss_history, dtype=np.float64)
    bc_loss_arr = np.array(vis.bc_loss_history, dtype=np.float64)
    interface_total_arr = az_loss_arr + bn_loss_arr + ht_loss_arr

    grid_x_mm = np.linspace(-120.0, 120.0, 241)
    grid_y_mm = np.linspace(-120.0, 120.0, 241)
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
    b_mag_map = np.sqrt(B_x_pinn**2 + B_y_pinn**2).reshape(res_y, res_x)

    del pinn_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "run_stage": int(run_stage),
        "total_pde_weight": float(total_pde_weight),
        "w_tag": w_tag,
        "checkpoint_name": checkpoint_name,
        "epochs": epochs_arr,
        "total_loss": total_loss_arr,
        "pde_loss": pde_loss_arr,
        "unweighted_pde_loss": unweighted_pde_arr,
        "az_loss": az_loss_arr,
        "bn_loss": bn_loss_arr,
        "ht_loss": ht_loss_arr,
        "bc_loss": bc_loss_arr,
        "interface_total": interface_total_arr,
        "grid_x_mm": grid_x_mm,
        "grid_y_mm": grid_y_mm,
        "az_map": az_map,
        "b_mag_map": b_mag_map
    }


def _parallel_experiment_worker(run_stage, total_pde_weight, warmup_epochs, seed, output_dir_str, device_index, error_queue):
    try:
        if torch.cuda.is_available() and device_index is not None:
            torch.cuda.set_device(int(device_index))
        out_dir = Path(output_dir_str)
        res = run_single_total_pde_weight_experiment(
            run_stage=run_stage,
            total_pde_weight=total_pde_weight,
            warmup_epochs=warmup_epochs,
            seed=seed,
            output_dir=out_dir
        )
        result_file = out_dir / f"_worker_result_case{run_stage}.pkl"
        with open(result_file, "wb") as f:
            pickle.dump(res, f)
    except Exception:
        error_queue.put((run_stage, traceback.format_exc()))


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


def parse_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run_stage", type=int, default=None)
    parser.add_argument("--warmup_epochs", type=int, default=15000)
    parser.add_argument("--sequential", action="store_true")
    args, _ = parser.parse_known_args()
    if args.run_stage is not None and args.run_stage not in STAGE_PDE_WEIGHTS:
        raise ValueError(f"Invalid run_stage={args.run_stage}. Must be one of {list(STAGE_PDE_WEIGHTS.keys())}.")
    return args


def plot_individual_case(res, warmup_epochs, output_dir):
    w_pde = res["total_pde_weight"]
    w_tag = res["w_tag"]
    run_stage = res["run_stage"]

    fig_loss, axs_loss = plt.subplots(1, 3, figsize=(18, 5.2), dpi=140)
    ep = res["epochs"]

    axs_loss[0].plot(ep, smooth_curve(res["total_loss"], 50), color="#1565C0", lw=1.5, label="Total Loss")
    axs_loss[1].plot(ep, smooth_curve(res["pde_loss"], 50), color="#E65100", lw=1.5, label="Weighted PDE Loss")
    axs_loss[1].plot(ep, smooth_curve(res["unweighted_pde_loss"], 50), color="#00838F", lw=1.3, linestyle="--", label="Raw PDE Loss")
    axs_loss[2].plot(ep, smooth_curve(res["az_loss"], 50), color="#2E7D32", lw=1.3, label=r"$A_z$ Interface")
    axs_loss[2].plot(ep, smooth_curve(res["bn_loss"], 50), color="#6A1B9A", lw=1.3, label=r"$B_n$ Interface")
    axs_loss[2].plot(ep, smooth_curve(res["ht_loss"], 50), color="#C62828", lw=1.3, label=r"$H_t$ Interface")
    axs_loss[2].plot(ep, smooth_curve(res["bc_loss"], 50), color="#37474F", lw=1.3, linestyle="--", label="Outer BC")

    titles_loss = [
        "Total Loss (Smoothed)",
        "PDE Loss (Weighted vs Raw)",
        "Interface & Boundary Losses"
    ]
    for ax, title_str in zip(axs_loss, titles_loss):
        ax.set_yscale("log")
        ax.set_title(title_str, fontweight="bold")
        ax.set_xlabel("Adam Warm-up Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, which="both", linestyle="--", alpha=0.3)
        ax.legend(loc="upper right", fontsize=9.5)

    fig_loss.suptitle(
        rf"Case {run_stage}: Loss History for Total $w_{{\mathrm{{PDE}}}} = {w_pde:g}$ (Adam Warm-up: {warmup_epochs} Steps)",
        fontsize=13,
        fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    loss_fig_path = output_dir / f"loss_case{run_stage}_total_wpde_{w_tag}_15k.png"
    fig_loss.savefig(loss_fig_path, dpi=300)
    plt.close(fig_loss)
    print(f"[*] Saved loss plot to: {loss_fig_path}")

    fig_fields, axs_fields = plt.subplots(1, 2, figsize=(13, 5.6), dpi=140)
    levels_b = np.linspace(0.0, 2.0, 101)
    cmap_b = plt.get_cmap("turbo", 100)
    norm_b = mcolors.BoundaryNorm(levels_b, ncolors=cmap_b.N, clip=True)

    az_vmin, az_vmax = -0.02, 0.01
    grid_x = res["grid_x_mm"]
    grid_y = res["grid_y_mm"]
    extent = [grid_x.min(), grid_x.max(), grid_y.min(), grid_y.max()]

    ax_az = axs_fields[0]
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
        grid_x,
        grid_y,
        res["az_map"],
        levels=25,
        colors="black",
        linewidths=0.45,
        alpha=0.55
    )
    draw_geometry_outlines(ax_az)
    ax_az.set_title(rf"$A_z$ (Wb/m) | Total $w_{{\mathrm{{PDE}}}} = {w_pde:g}$", fontweight="bold")
    ax_az.set_xlabel("X (mm)")
    ax_az.set_ylabel("Y (mm)")
    cbar_az = fig_fields.colorbar(im_az, ax=ax_az, fraction=0.046, pad=0.03)
    cbar_az.set_label(r"$A_z$ (Wb/m)")

    ax_b = axs_fields[1]
    im_b = ax_b.imshow(
        res["b_mag_map"],
        extent=extent,
        origin="lower",
        cmap=cmap_b,
        norm=norm_b,
        aspect="equal"
    )
    draw_geometry_outlines(ax_b)
    ax_b.set_title(rf"$|B|$ (Tesla) | Total $w_{{\mathrm{{PDE}}}} = {w_pde:g}$", fontweight="bold")
    ax_b.set_xlabel("X (mm)")
    ax_b.set_ylabel("Y (mm)")
    cbar_b = fig_fields.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.03)
    cbar_b.set_label(r"$|B|$ (T)")

    fig_fields.suptitle(
        rf"Case {run_stage}: $A_z$ and $|B|$ Distributions (Total $w_{{\mathrm{{PDE}}}} = {w_pde:g}$, Warm-up: {warmup_epochs} Steps)",
        fontsize=13,
        fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fields_fig_path = output_dir / f"fields_az_b_case{run_stage}_total_wpde_{w_tag}_15k.png"
    fig_fields.savefig(fields_fig_path, dpi=300)
    plt.close(fig_fields)
    print(f"[*] Saved A_z and |B| plot to: {fields_fig_path}")

    return loss_fig_path, fields_fig_path


def plot_comparison(res_low, res_high, warmup_epochs, output_dir):
    fig_cmp_loss, axs = plt.subplots(2, 3, figsize=(18, 9.6), dpi=140)
    metrics = [
        ("total_loss", "Total Loss"),
        ("pde_loss", "Weighted PDE Loss"),
        ("unweighted_pde_loss", "Raw (Unweighted) PDE Loss"),
        ("interface_total", r"Total Interface Loss ($A_z + B_n + H_t$)"),
        ("ht_loss", r"Tangential $H_t$ Interface Loss"),
        ("bc_loss", "Outer Boundary Loss")
    ]

    for ax, (key, title_str) in zip(axs.ravel(), metrics):
        ax.plot(
            res_low["epochs"],
            smooth_curve(res_low[key], 50),
            color="#1565C0",
            lw=1.6,
            label=rf"Total $w_{{\mathrm{{PDE}}}} = {res_low['total_pde_weight']:g}$"
        )
        ax.plot(
            res_high["epochs"],
            smooth_curve(res_high[key], 50),
            color="#D84315",
            lw=1.6,
            label=rf"Total $w_{{\mathrm{{PDE}}}} = {res_high['total_pde_weight']:g}$"
        )
        ax.set_yscale("log")
        ax.set_title(title_str, fontweight="bold")
        ax.set_xlabel("Adam Warm-up Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, which="both", linestyle="--", alpha=0.3)
        ax.legend(loc="upper right", fontsize=9.5)

    fig_cmp_loss.suptitle(
        rf"Loss Comparison: Total $w_{{\mathrm{{PDE}}}} = 0.01$ vs $w_{{\mathrm{{PDE}}}} = 1.0$ (Adam Warm-up: {warmup_epochs} Steps)",
        fontsize=14,
        fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    cmp_loss_path = output_dir / "comparison_loss_total_wpde_0p01_vs_1_15k.png"
    fig_cmp_loss.savefig(cmp_loss_path, dpi=300)
    plt.close(fig_cmp_loss)
    print(f"[*] Saved comparison loss plot to: {cmp_loss_path}")

    fig_cmp_fields, axs_f = plt.subplots(2, 3, figsize=(18.5, 10.6), dpi=140)
    grid_x = res_low["grid_x_mm"]
    grid_y = res_low["grid_y_mm"]
    extent = [grid_x.min(), grid_x.max(), grid_y.min(), grid_y.max()]

    az_vmin, az_vmax = -0.02, 0.01
    levels_b = np.linspace(0.0, 2.0, 101)
    cmap_b = plt.get_cmap("turbo", 100)
    norm_b = mcolors.BoundaryNorm(levels_b, ncolors=cmap_b.N, clip=True)

    for idx, res in enumerate([res_low, res_high]):
        w_val = res["total_pde_weight"]
        im_az = axs_f[0, idx].imshow(
            np.clip(res["az_map"], az_vmin, az_vmax),
            extent=extent,
            origin="lower",
            cmap="RdBu_r",
            vmin=az_vmin,
            vmax=az_vmax,
            aspect="equal"
        )
        axs_f[0, idx].contour(grid_x, grid_y, res["az_map"], levels=25, colors="black", linewidths=0.45, alpha=0.55)
        draw_geometry_outlines(axs_f[0, idx])
        axs_f[0, idx].set_title(rf"$A_z$ (Wb/m) | Total $w_{{\mathrm{{PDE}}}} = {w_val:g}$", fontweight="bold")
        axs_f[0, idx].set_xlabel("X (mm)")
        axs_f[0, idx].set_ylabel("Y (mm)")
        cbar_az = fig_cmp_fields.colorbar(im_az, ax=axs_f[0, idx], fraction=0.046, pad=0.03)
        cbar_az.set_label(r"$A_z$ (Wb/m)")

        im_b = axs_f[1, idx].imshow(
            res["b_mag_map"],
            extent=extent,
            origin="lower",
            cmap=cmap_b,
            norm=norm_b,
            aspect="equal"
        )
        draw_geometry_outlines(axs_f[1, idx])
        axs_f[1, idx].set_title(rf"$|B|$ (T) | Total $w_{{\mathrm{{PDE}}}} = {w_val:g}$", fontweight="bold")
        axs_f[1, idx].set_xlabel("X (mm)")
        axs_f[1, idx].set_ylabel("Y (mm)")
        cbar_b = fig_cmp_fields.colorbar(im_b, ax=axs_f[1, idx], fraction=0.046, pad=0.03)
        cbar_b.set_label(r"$|B|$ (T)")

    diff_az = np.abs(res_high["az_map"] - res_low["az_map"])
    im_diff_az = axs_f[0, 2].imshow(
        diff_az,
        extent=extent,
        origin="lower",
        cmap="magma",
        aspect="equal"
    )
    draw_geometry_outlines(axs_f[0, 2])
    axs_f[0, 2].set_title(r"$|\Delta A_z|$ ($|A_{z,1} - A_{z,0.01}|$, Wb/m)", fontweight="bold")
    axs_f[0, 2].set_xlabel("X (mm)")
    axs_f[0, 2].set_ylabel("Y (mm)")
    cbar_daz = fig_cmp_fields.colorbar(im_diff_az, ax=axs_f[0, 2], fraction=0.046, pad=0.03)
    cbar_daz.set_label(r"$|\Delta A_z|$ (Wb/m)")

    diff_b = np.abs(res_high["b_mag_map"] - res_low["b_mag_map"])
    im_diff_b = axs_f[1, 2].imshow(
        diff_b,
        extent=extent,
        origin="lower",
        cmap="inferno",
        aspect="equal"
    )
    draw_geometry_outlines(axs_f[1, 2])
    axs_f[1, 2].set_title(r"$|\Delta |B||$ ($||B|_1 - |B|_{0.01}|$, T)", fontweight="bold")
    axs_f[1, 2].set_xlabel("X (mm)")
    axs_f[1, 2].set_ylabel("Y (mm)")
    cbar_db = fig_cmp_fields.colorbar(im_diff_b, ax=axs_f[1, 2], fraction=0.046, pad=0.03)
    cbar_db.set_label(r"$|\Delta |B||$ (T)")

    fig_cmp_fields.suptitle(
        rf"Field Comparison: Total $w_{{\mathrm{{PDE}}}} = 0.01$ vs $w_{{\mathrm{{PDE}}}} = 1.0$ (Warm-up: {warmup_epochs} Steps)",
        fontsize=14,
        fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    cmp_fields_path = output_dir / "comparison_fields_total_wpde_0p01_vs_1_15k.png"
    fig_cmp_fields.savefig(cmp_fields_path, dpi=300)
    plt.close(fig_cmp_fields)
    print(f"[*] Saved comparison fields plot to: {cmp_fields_path}")

    print("\n======================================================================")
    print("[*] FINAL METRICS SUMMARY (TOTAL w_PDE = 0.01 vs 1.0)")
    print("======================================================================")
    for res in [res_low, res_high]:
        print(
            f"Total w_PDE = {res['total_pde_weight']:<5g} | "
            f"Total Loss: {res['total_loss'][-1]:.4e} | "
            f"Weighted PDE: {res['pde_loss'][-1]:.4e} | "
            f"Raw PDE: {res['unweighted_pde_loss'][-1]:.4e} | "
            f"Interface: {res['interface_total'][-1]:.4e} | "
            f"BC: {res['bc_loss'][-1]:.4e} | "
            f"Max |B|: {np.max(res['b_mag_map']):.4f} T"
        )
    print(
        f"Max |Delta A_z|: {np.max(diff_az):.4e} Wb/m | "
        f"Mean |Delta A_z|: {np.mean(diff_az):.4e} Wb/m | "
        f"Max |Delta |B||: {np.max(diff_b):.4f} T | "
        f"Mean |Delta |B||: {np.mean(diff_b):.4f} T"
    )

    return cmp_loss_path, cmp_fields_path


def main():
    args = parse_args()
    warmup_epochs = args.warmup_epochs

    if args.run_stage is not None:
        stages_to_run = [args.run_stage]
        output_dir = Path(parent_directory) / f"figure_case{args.run_stage}_total_wpde_{format_weight_tag(STAGE_PDE_WEIGHTS[args.run_stage])}"
    else:
        stages_to_run = [1, 2]
        output_dir = Path(parent_directory) / "figure_comparison_total_wpde_0p01_vs_1"

    output_dir.mkdir(parents=True, exist_ok=True)

    results_by_stage = {}
    generated_images = []

    if len(stages_to_run) > 1 and not args.sequential:
        main_module = sys.modules.get("__main__")
        if main_module is not None and not hasattr(main_module, "__spec__"):
            main_module.__spec__ = None

        ctx = mp.get_context("spawn")
        error_queue = ctx.Queue()
        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        processes = []

        print(f"[*] Launching {len(stages_to_run)} cases concurrently (detected GPUs: {num_gpus})...")
        for idx, stg in enumerate(stages_to_run):
            w_pde = STAGE_PDE_WEIGHTS[stg]
            device_idx = (idx % num_gpus) if num_gpus > 0 else None
            proc = ctx.Process(
                target=_parallel_experiment_worker,
                args=(stg, w_pde, warmup_epochs, 42, str(output_dir), device_idx, error_queue)
            )
            proc.start()
            processes.append((stg, proc))

        for stg, proc in processes:
            proc.join()

        errors = []
        while not error_queue.empty():
            errors.append(error_queue.get())
        if errors:
            for err_stg, err_tb in errors:
                print(f"[!] Worker for Case {err_stg} failed:\n{err_tb}")
            raise RuntimeError("One or more parallel experiment workers failed.")

        for stg, proc in processes:
            if proc.exitcode != 0:
                raise RuntimeError(f"Worker for Case {stg} exited with code {proc.exitcode}.")
            result_file = output_dir / f"_worker_result_case{stg}.pkl"
            with open(result_file, "rb") as f:
                results_by_stage[stg] = pickle.load(f)
            result_file.unlink(missing_ok=True)
    else:
        for stg in stages_to_run:
            w_pde = STAGE_PDE_WEIGHTS[stg]
            res = run_single_total_pde_weight_experiment(
                run_stage=stg,
                total_pde_weight=w_pde,
                warmup_epochs=warmup_epochs,
                seed=42,
                output_dir=output_dir
            )
            results_by_stage[stg] = res

    for stg in stages_to_run:
        loss_img, field_img = plot_individual_case(results_by_stage[stg], warmup_epochs, output_dir)
        generated_images.extend([loss_img, field_img])

    if 1 in results_by_stage and 2 in results_by_stage:
        cmp_loss_img, cmp_field_img = plot_comparison(
            results_by_stage[1],
            results_by_stage[2],
            warmup_epochs,
            output_dir
        )
        generated_images.extend([cmp_loss_img, cmp_field_img])

    if "google.colab" in sys.modules:
        from IPython.display import Image, display
        for img_path in generated_images:
            if Path(img_path).exists():
                display(Image(filename=str(img_path)))

        zip_stem = (
            f"toymodel1_case{args.run_stage}_total_wpde_{format_weight_tag(STAGE_PDE_WEIGHTS[args.run_stage])}_15k.zip"
            if args.run_stage is not None
            else "toymodel1_comparison_total_wpde_0p01_vs_1_15k.zip"
        )
        zip_path = Path(parent_directory) / zip_stem
        print(f"[*] Google Colab environment detected. Archiving results to: {zip_path}...")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for res in results_by_stage.values():
                ckpt_path = resolve_checkpoint_filepath(res["checkpoint_name"])
                if not ckpt_path.exists() and Path(f"{ckpt_path}.pkl").exists():
                    ckpt_path = Path(f"{ckpt_path}.pkl")
                if ckpt_path.exists():
                    zf.write(ckpt_path, arcname=f"checkpoints/{ckpt_path.name}")
            if output_dir.exists():
                for file_item in output_dir.rglob("*"):
                    if file_item.is_file():
                        zf.write(file_item, arcname=f"{output_dir.name}/{file_item.relative_to(output_dir)}")

        print(f"[*] Preparing download: {zip_path}...")
        from google.colab import files
        files.download(str(zip_path))


if __name__ == "__main__":
    main()