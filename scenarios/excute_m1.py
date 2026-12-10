import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import argparse
import zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import torch
import torch.nn as nn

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
    1: 1.0,
    2: 100.0,
    3: 1000.0
}


def set_deterministic_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_single_iron_pde_weight_experiment(run_stage, iron_pde_weight, warmup_epochs=15000, seed=42, output_dir=None):
    set_deterministic_seed(seed)

    checkpoint_name = f"toymodel1_stage{run_stage}_warmup15k_iron_wpde_{int(iron_pde_weight)}.pkl"

    yoke_outline = [[-0.06, -0.03], [0.06, -0.03], [0.06, 0.0], [-0.06, 0.0]]
    magnet_left_outline = [[-0.05, 0.0], [-0.005, 0.0], [-0.005, 0.018], [-0.05, 0.018]]
    magnet_right_outline = [[0.005, 0.0], [0.05, 0.0], [0.05, 0.018], [0.005, 0.018]]

    magnet_left_coercive_dir = (0, 1)
    magnet_right_coercive_dir = (0, -1)

    magnet_material_name = "NdFe30"
    yoke_material_name = "steel_1008"

    print(f"\n======================================================================")
    print(f"[*] RUNNING STAGE {run_stage}: iron_yoke pde_weight = {iron_pde_weight} (Adam Warm-up: {warmup_epochs} steps)")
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

    vis_sub_dir = output_dir / f"frames_stage{run_stage}_wpde_{int(iron_pde_weight)}" if output_dir is not None else Path(f"frames_stage{run_stage}_wpde_{int(iron_pde_weight)}")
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

    iron_yoke.training_config.pde_weight = float(iron_pde_weight)
    iron_yoke.training_config.pde_fading_beta = 0.0
    iron_yoke.training_config.sampling_density_multiplier = 1.0
    iron_yoke.training_config.number_of_interior_points = 3000
    iron_yoke.training_config.number_of_surface_points = 6000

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
    magnet_left.training_config.pde_weight = 1.0
    magnet_left.training_config.number_of_interior_points = 1000
    magnet_left.training_config.number_of_surface_points = 4000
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
    magnet_right.training_config.pde_weight = 1.0
    magnet_right.training_config.number_of_interior_points = 1000
    magnet_right.training_config.number_of_surface_points = 4000
    magnet_right.network_config.hidden_layers = 4
    magnet_right.network_config.hidden_neurons = 64
    magnet_right.network_config.activation_function = nn.Tanh()
    magnet_right.network_config.fourier_features = True
    magnet_right.network_config.fourier_sigma = 1.2
    magnet_right.network_config.fourier_mapping_size = 128
    magnet_right.build_domain()

    bg_training_cfg = SimpleNamespace(
        pde_weight=1.0,
        pde_fading_beta=0.0,
        sampling_density_multiplier=1.0,
        number_of_interior_points=10000,
        number_of_surface_points=0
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
        "iron_pde_weight": float(iron_pde_weight),
        "checkpoint_name": checkpoint_name,
        "epochs": epochs_arr,
        "total_loss": total_loss_arr,
        "pde_loss": pde_loss_arr,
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


def parse_run_stage(default_stage=1):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run_stage", type=int, default=default_stage)
    args, _ = parser.parse_known_args()
    if args.run_stage not in STAGE_PDE_WEIGHTS:
        raise ValueError(f"Invalid run_stage={args.run_stage}. Must be one of {list(STAGE_PDE_WEIGHTS.keys())}.")
    return args.run_stage


def main():
    RUN_STAGE = 1
    run_stage = parse_run_stage(default_stage=RUN_STAGE)
    w_pde = STAGE_PDE_WEIGHTS[run_stage]
    w_val = int(w_pde)
    warmup_epochs = 15000

    output_dir = Path(parent_directory) / f"figure_stage{run_stage}_iron_wpde_{w_val}"
    output_dir.mkdir(parents=True, exist_ok=True)

    res = run_single_iron_pde_weight_experiment(
        run_stage=run_stage,
        iron_pde_weight=w_pde,
        warmup_epochs=warmup_epochs,
        seed=42,
        output_dir=output_dir
    )

    print("\n======================================================================")
    print(f"[*] PLOTTING LOSS CURVES FOR STAGE {run_stage} (IRON PDE WEIGHT = {w_val})")
    print("======================================================================")

    fig_loss, axs_loss = plt.subplots(1, 3, figsize=(18, 5.2), dpi=140)
    ep = res["epochs"]

    axs_loss[0].plot(ep, smooth_curve(res["total_loss"], 50), color="#1565C0", lw=1.5, label="Total Loss")
    axs_loss[1].plot(ep, smooth_curve(res["pde_loss"], 50), color="#E65100", lw=1.5, label="Weighted PDE Loss")
    axs_loss[2].plot(ep, smooth_curve(res["az_loss"], 50), color="#2E7D32", lw=1.3, label=r"$A_z$ Interface")
    axs_loss[2].plot(ep, smooth_curve(res["bn_loss"], 50), color="#6A1B9A", lw=1.3, label=r"$B_n$ Interface")
    axs_loss[2].plot(ep, smooth_curve(res["ht_loss"], 50), color="#C62828", lw=1.3, label=r"$H_t$ Interface")
    axs_loss[2].plot(ep, smooth_curve(res["bc_loss"], 50), color="#37474F", lw=1.3, linestyle="--", label="Outer BC")

    titles_loss = [
        "Total Loss (Smoothed)",
        "Weighted PDE Loss (All Domains)",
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
        rf"Stage {run_stage}: Loss History for $w_{{\mathrm{{PDE,iron}}}} = {w_val}$ (Pure Adam Warm-up: {warmup_epochs} Steps)",
        fontsize=13,
        fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    loss_fig_path = output_dir / f"loss_stage{run_stage}_iron_wpde_{w_val}_15k.png"
    fig_loss.savefig(loss_fig_path, dpi=300)
    print(f"[*] Saved loss plot to: {loss_fig_path}")

    print("\n======================================================================")
    print(f"[*] PLOTTING A_z AND |B| FIELDS FOR STAGE {run_stage} (IRON PDE WEIGHT = {w_val})")
    print("======================================================================")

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
    ax_az.set_title(rf"$A_z$ (Wb/m) | Stage {run_stage} ($w_{{\mathrm{{PDE,iron}}}} = {w_val}$)", fontweight="bold")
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
    ax_b.set_title(rf"$|B|$ (Tesla) | Stage {run_stage} ($w_{{\mathrm{{PDE,iron}}}} = {w_val}$)", fontweight="bold")
    ax_b.set_xlabel("X (mm)")
    ax_b.set_ylabel("Y (mm)")
    cbar_b = fig_fields.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.03)
    cbar_b.set_label(r"$|B|$ (T)")

    fig_fields.suptitle(
        rf"Stage {run_stage}: $A_z$ and $|B|$ Distributions ($w_{{\mathrm{{PDE,iron}}}} = {w_val}$, Warm-up: {warmup_epochs} Steps)",
        fontsize=13,
        fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fields_fig_path = output_dir / f"fields_az_b_stage{run_stage}_iron_wpde_{w_val}_15k.png"
    fig_fields.savefig(fields_fig_path, dpi=300)
    print(f"[*] Saved A_z and |B| plot to: {fields_fig_path}")

    if "google.colab" in sys.modules:
        from IPython.display import Image, display
        display(Image(filename=str(loss_fig_path)))
        display(Image(filename=str(fields_fig_path)))

        zip_path = Path(parent_directory) / f"toymodel1_stage{run_stage}_iron_wpde_{w_val}_15k.zip"
        print(f"[*] Google Colab environment detected. Archiving stage {run_stage} results to: {zip_path}...")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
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