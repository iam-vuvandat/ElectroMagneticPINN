import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import csv
import gc
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

torch.set_float32_matmul_precision("high")

re_train_pinn = True

current_directory = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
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

H0_VALUES = [9000.0, 22500.0, 45000.0, 90000.0, 240000.0]
SELECTED_H0 = 9000.0  # Change this value (or pass --h0 / env H0_VALUE) to run a single H0 configuration


def create_rect_polygon(center_x, center_y, width, height):
    half_w = 0.5 * width
    half_h = 0.5 * height
    return [
        [float(center_x - half_w), float(center_y - half_h)],
        [float(center_x + half_w), float(center_y - half_h)],
        [float(center_x + half_w), float(center_y + half_h)],
        [float(center_x - half_w), float(center_y + half_h)],
    ]


def run_single_h0(h0_value: float):
    h0_tag = f"h0_{int(h0_value)}"
    run_name = f"square_core_split_hole_{h0_tag}_linear"
    output_dir = Path(parent_directory) / f"figure_split_hole_{h0_tag}"
    vis_dir = Path(parent_directory) / f"animation_frames_split_hole_{h0_tag}"
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"STARTING SPLIT-HOLE RUN: H0 = {h0_value:.1f} A/m ({h0_value / 4500.0:.2f}x 4500) | checkpoint = {run_name}")
    print("=" * 80)

    outer_side = 0.020
    inner_side = 0.012
    wire_width = 0.0030
    wire_height = 0.0080
    air_clearance = 0.001

    half_inner = 0.5 * inner_side
    half_outer = 0.5 * outer_side
    limb_thickness = half_outer - half_inner

    iron_core_outer_outline = create_rect_polygon(0.0, 0.0, outer_side, outer_side)
    iron_core_hole_outline = create_rect_polygon(0.0, 0.0, inner_side, inner_side)

    coil_turn_current = 50.0

    x_in = -(half_inner - air_clearance - 0.5 * wire_width)
    inner_coil_outline = create_rect_polygon(x_in, 0.0, wire_width, wire_height)

    x_out = -(half_outer + air_clearance + 0.5 * wire_width)
    outer_coil_outline = create_rect_polygon(x_out, 0.0, wire_width, wire_height)

    coil_specs = [
        ("coil_inner_left", inner_coil_outline, coil_turn_current),
        ("coil_outer_left", outer_coil_outline, -coil_turn_current),
    ]

    core_material_name = "steel_1008"
    coil_material_name = "copper"

    pinn_model = ElectroMagneticPINN()
    sim_domain = pinn_model.simulation_domain_engine_instance

    sim_domain.physics_config.auto_scale = False
    sim_domain.physics_config.auto_scale_box_factor = 1.5
    sim_domain.physics_config.auto_scale_field_factor = 1.5
    sim_domain.physics_config.scale_L0 = 0.020
    sim_domain.physics_config.scale_H0 = float(h0_value)
    sim_domain.physics_config.scale_nu0 = 795774.715459
    sim_domain.physics_config.allow_overlapping_domains = False
    sim_domain.clear_scale_cache()

    sim_domain.x_boundaries_tuple = (-0.020, 0.020)
    sim_domain.y_boundaries_tuple = (-0.020, 0.020)

    sim_domain.boundary.physics_config.potential_value = 0.0
    sim_domain.boundary.training_config.number_of_boundary_points = 6000
    sim_domain.boundary.training_config.boundary_loss_weight = 1.0

    pinn_model.sampler_config.dynamic_resampling = True
    pinn_model.sampler_config.resample_interval = 100

    pinn_model.visualization_config.active = True
    pinn_model.visualization_config.display_colab_frames = True
    pinn_model.visualization_config.output_directory = str(vis_dir)
    pinn_model.visualization_config.update_interval = 2000
    pinn_model.visualization_config.resolution = 150
    pinn_model.visualization_config.az_scale = "linear"
    pinn_model.visualization_config.az_vmin = None
    pinn_model.visualization_config.az_vmax = None
    pinn_model.visualization_config.b_mag_vmin = 0.0
    pinn_model.visualization_config.b_mag_vmax = 1.7

    pinn_model.training_config.enable_linear_warmup_stage = True
    pinn_model.training_config.enable_nonlinear_adaptation_stage = False

    epochs_warmup_target = 25000
    fpi_iterations = 0
    epochs_per_fpi = 5000
    total_adam_epochs = epochs_warmup_target + fpi_iterations * epochs_per_fpi

    pinn_model.training_config.fpi_outer_iterations = fpi_iterations
    pinn_model.training_config.fpi_initial_alpha_damping = 0.5
    pinn_model.training_config.fpi_alpha_damping = 0.5
    pinn_model.training_config.fpi_tolerance = 1e-6
    pinn_model.training_config.enable_fpi_l2_evaluation = True
    pinn_model.training_config.fpi_eval_points_per_domain = 3000
    pinn_model.training_config.fpi_convergence_metric = "mu_r"
    pinn_model.training_config.fpi_net_fit_tolerance = 3e-2

    pinn_model.training_config.number_of_adam_epochs = total_adam_epochs
    pinn_model.training_config.linear_warmup_epochs_ratio = epochs_warmup_target / total_adam_epochs

    pinn_model.training_config.adam_learning_rate = 1e-3
    pinn_model.training_config.adam_eta_min = 5e-5
    pinn_model.training_config.adam_lr_scheduler = "linear"
    pinn_model.training_config.fpi_lr_begin = 2.5e-5
    pinn_model.training_config.fpi_lr_finish = 2.5e-5
    pinn_model.training_config.fpi_lr_scheduler = "constant"
    pinn_model.training_config.target_loss_threshold = 1e-6
    pinn_model.training_config.grad_clip_max_norm = 10.0
    pinn_model.training_config.max_non_finite_streak = 5
    pinn_model.training_config.adam_log_interval = 50
    pinn_model.training_config.enable_grad_norm_balance = False
    pinn_model.training_config.grad_norm_max_scale = 100.0

    pinn_model.training_config.pretrain_nu_epochs = 6000
    pinn_model.training_config.pretrain_nu_lr = 5e-4
    pinn_model.training_config.fit_nu_epochs = 6000
    pinn_model.training_config.fit_nu_lr = 5e-4

    iron_core = sim_domain.create_material_domain(
        domain_name="iron_core",
        material_name=core_material_name,
        outline=iron_core_outer_outline
    )
    iron_core.add_hole(iron_core_hole_outline)
    iron_core.physics_config.relative_permeability = 1000.0
    iron_core.physics_config.coercive = [0.0, 0.0]
    iron_core.physics_config.current = 0.0
    iron_core.physics_config.is_nonlinear = True

    iron_core.training_config.pde_weight = 1.0
    iron_core.training_config.enable_pde_corner_damping = True
    iron_core.training_config.pde_corner_damping_scale = 25.0
    iron_core.training_config.pde_corner_damping_power = 2.0
    iron_core.training_config.interface_weight = 1.0
    iron_core.training_config.interface_potential_weight = 1.0
    iron_core.training_config.interface_bn_weight = 1.0
    iron_core.training_config.interface_ht_weight = 1.0
    iron_core.training_config.sampling_density_multiplier = 1.0
    iron_core.training_config.number_of_interior_points = 5000
    iron_core.training_config.number_of_surface_points = 5000

    iron_core.network_config.hidden_layers = 4
    iron_core.network_config.hidden_neurons = 128
    iron_core.network_config.activation_function = nn.Tanh()
    iron_core.network_config.fourier_features = True
    iron_core.network_config.fourier_sigma = 1.2
    iron_core.network_config.fourier_mapping_size = 128

    iron_core.nu_network_config.hidden_layers = 4
    iron_core.nu_network_config.hidden_neurons = 128
    iron_core.nu_network_config.activation_function = nn.Tanh()
    iron_core.nu_network_config.fourier_features = True
    iron_core.nu_network_config.fourier_sigma = 1.2
    iron_core.nu_network_config.fourier_mapping_size = 128
    iron_core.build_domain()

    air_hole = sim_domain.create_material_domain(
        domain_name="air_hole",
        material_name="air",
        outline=iron_core_hole_outline
    )
    air_hole.add_hole(inner_coil_outline)
    air_hole.physics_config.coercive = [0.0, 0.0]
    air_hole.physics_config.current = 0.0
    air_hole.physics_config.is_nonlinear = False

    air_hole.training_config.pde_weight = 1.0
    air_hole.training_config.enable_pde_corner_damping = True
    air_hole.training_config.pde_corner_damping_scale = 25.0
    air_hole.training_config.pde_corner_damping_power = 2.0
    air_hole.training_config.interface_weight = 1.0
    air_hole.training_config.interface_potential_weight = 1.0
    air_hole.training_config.interface_bn_weight = 1.0
    air_hole.training_config.interface_ht_weight = 1.0
    air_hole.training_config.sampling_density_multiplier = 1.0
    air_hole.training_config.number_of_interior_points = 9000
    air_hole.training_config.number_of_surface_points = 0

    air_hole.network_config.hidden_layers = 4
    air_hole.network_config.hidden_neurons = 128
    air_hole.network_config.activation_function = nn.Tanh()
    air_hole.network_config.fourier_features = True
    air_hole.network_config.fourier_sigma = 1.2
    air_hole.network_config.fourier_mapping_size = 128
    air_hole.build_domain()

    for c_name, c_outline, c_current in coil_specs:
        coil_dom = sim_domain.create_material_domain(
            domain_name=c_name,
            material_name=coil_material_name,
            outline=c_outline
        )
        coil_dom.physics_config.coercive = [0.0, 0.0]
        coil_dom.physics_config.current = c_current
        coil_dom.physics_config.is_nonlinear = False

        coil_dom.training_config.pde_weight = 1.0
        coil_dom.training_config.enable_pde_corner_damping = True
        coil_dom.training_config.pde_corner_damping_scale = 25.0
        coil_dom.training_config.pde_corner_damping_power = 2.0
        coil_dom.training_config.interface_weight = 1.0
        coil_dom.training_config.interface_potential_weight = 1.0
        coil_dom.training_config.interface_bn_weight = 1.0
        coil_dom.training_config.interface_ht_weight = 1.0
        coil_dom.training_config.sampling_density_multiplier = 1.0
        coil_dom.training_config.number_of_interior_points = 4000
        coil_dom.training_config.number_of_surface_points = 4000

        coil_dom.network_config.hidden_layers = 4
        coil_dom.network_config.hidden_neurons = 128
        coil_dom.network_config.activation_function = nn.Tanh()
        coil_dom.network_config.fourier_features = True
        coil_dom.network_config.fourier_sigma = 1.2
        coil_dom.network_config.fourier_mapping_size = 128
        coil_dom.build_domain()

    bg_domain = sim_domain.build_background_domain(domain_name="background")
    bg_domain.training_config.pde_weight = 1.0
    bg_domain.training_config.enable_pde_corner_damping = True
    bg_domain.training_config.pde_corner_damping_scale = 25.0
    bg_domain.training_config.pde_corner_damping_power = 2.0
    bg_domain.training_config.interface_weight = 1.0
    bg_domain.training_config.interface_potential_weight = 1.0
    bg_domain.training_config.interface_bn_weight = 1.0
    bg_domain.training_config.interface_ht_weight = 1.0
    bg_domain.training_config.sampling_density_multiplier = 1.0
    bg_domain.training_config.number_of_interior_points = 9000
    bg_domain.training_config.number_of_surface_points = 0

    bg_domain.network_config.hidden_layers = 4
    bg_domain.network_config.hidden_neurons = 128
    bg_domain.network_config.activation_function = nn.Tanh()
    bg_domain.network_config.fourier_features = True
    bg_domain.network_config.fourier_sigma = 1.2
    bg_domain.network_config.fourier_mapping_size = 128

    pinn_model.update_electromagnetic_pinn()
    pinn_model.display_training_points_count()

    pinn_model.visualize_collocation_sampling(
        save_path=str(output_dir / f"collocation_points_{h0_tag}.png"),
        show=False
    )
    pinn_model.visualize_corner_damping(
        resolution=200,
        save_path=str(output_dir / f"corner_damping_{h0_tag}.png"),
        show=False
    )

    t0 = time.perf_counter()
    if re_train_pinn:
        pinn_model.execute_training_process()
        pinn_model.save_checkpoint(run_name)
    else:
        pinn_model.load_checkpoint(run_name)
    train_elapsed_s = time.perf_counter() - t0

    pinn_model.evaluate_permeability_l2_error()
    save_fig_path = output_dir / f"pinn_fields_{h0_tag}.png"
    pinn_model.plot_fields(resolution=240, save_path=str(save_fig_path), show=False)

    tm = getattr(pinn_model, "training_manager_instance", None)
    last_bd = getattr(tm, "last_loss_breakdown", {}) or {}
    last_ratios = getattr(tm, "last_subnetwork_norm_ratios", {}) or {}
    iron_ratios = last_ratios.get("iron_core", {})

    checkpoint_path = resolve_checkpoint_filepath(run_name)
    if not checkpoint_path.exists() and Path(f"{checkpoint_path}.pkl").exists():
        checkpoint_path = Path(f"{checkpoint_path}.pkl")

    b_star_max = float(iron_ratios.get("b_ratio", -1.0))
    az_star_max = float(iron_ratios.get("az_ratio", -1.0))
    h_star_max = float(iron_ratios.get("h_ratio", -1.0))

    summary = {
        "H0": float(h0_value),
        "multiplier_vs_4500": round(float(h0_value) / 4500.0, 2),
        "B0": float(sim_domain.B0),
        "A0": float(sim_domain.A0),
        "J0": float(h0_value) / float(sim_domain.L0),
        "checkpoint_name": run_name,
        "checkpoint_path": str(checkpoint_path),
        "output_dir": str(output_dir),
        "vis_dir": str(vis_dir),
        "train_elapsed_s": round(train_elapsed_s, 2),
        "final_total_loss": float(last_bd.get("total", -1.0)),
        "final_pde_loss": float(last_bd.get("pde_loss", -1.0)),
        "final_az_loss": float(last_bd.get("interface_Az", -1.0)),
        "final_bn_loss": float(last_bd.get("interface_Bn", -1.0)),
        "final_ht_loss": float(last_bd.get("interface_Ht", -1.0)),
        "final_bc_loss": float(last_bd.get("boundary_loss", -1.0)),
        "iron_max_az_star": az_star_max,
        "iron_max_b_star": b_star_max,
        "iron_max_h_star": h_star_max,
        "iron_max_nu_star": float(iron_ratios.get("nu_ratio", -1.0)),
        "iron_max_az_phys_Wbm": az_star_max * float(sim_domain.A0) if az_star_max >= 0 else -1.0,
        "iron_max_b_phys_T": b_star_max * float(sim_domain.B0) if b_star_max >= 0 else -1.0,
        "iron_max_h_phys_Am": h_star_max * float(h0_value) if h_star_max >= 0 else -1.0,
    }

    plt.close("all")
    del pinn_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"FINISHED H0 = {h0_value:.1f} A/m in {train_elapsed_s / 60.0:.2f} min | "
        f"final_total_loss = {summary['final_total_loss']:.4e} | "
        f"max|B*| = {b_star_max:.2f} ({summary['iron_max_b_phys_T']:.3f} T)"
    )
    return summary


def parse_target_h0_values():
    parser = argparse.ArgumentParser(description="Run split-hole ToyModel 2 for a single H0 configuration.")
    parser.add_argument(
        "--h0",
        type=float,
        default=None,
        help=f"Single H0 value to run (e.g., one of {H0_VALUES}). Defaults to env H0_VALUE or SELECTED_H0 ({SELECTED_H0})."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all H0 values in H0_VALUES sequentially."
    )
    args, _ = parser.parse_known_args()

    if args.all:
        return list(H0_VALUES)
    if args.h0 is not None:
        return [float(args.h0)]
    env_h0 = os.environ.get("H0_VALUE")
    if env_h0 is not None and env_h0.strip() != "":
        return [float(env_h0)]
    return [float(SELECTED_H0)]


def main():
    target_h0_values = parse_target_h0_values()
    if len(target_h0_values) == 1:
        h0_tag = f"h0_{int(target_h0_values[0])}"
        sweep_dir = Path(parent_directory) / f"test_model2_split_hole_{h0_tag}_summary"
        zip_path = Path(parent_directory) / f"square_core_split_hole_{h0_tag}_linear_results.zip"
    else:
        sweep_dir = Path(parent_directory) / "test_model2_split_hole_h0_sweep_summary"
        zip_path = Path(parent_directory) / "test_model2_split_hole_h0_sweep_results.zip"

    sweep_dir.mkdir(parents=True, exist_ok=True)
    summaries = []

    print(f"Configured H0 run(s): {target_h0_values}")
    for h0_val in target_h0_values:
        summaries.append(run_single_h0(h0_val))

    json_path = sweep_dir / "summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    csv_path = sweep_dir / "summary.csv"
    if summaries:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)

    print(f"\nArchiving {len(summaries)} split-hole H0 run(s) into: {zip_path} ...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_item in sweep_dir.rglob("*"):
            if file_item.is_file():
                zf.write(file_item, arcname=f"summary/{file_item.relative_to(sweep_dir)}")

        for s in summaries:
            h0_tag = f"h0_{int(s['H0'])}"
            ckpt_p = Path(s["checkpoint_path"])
            if ckpt_p.exists():
                zf.write(ckpt_p, arcname=f"{h0_tag}/checkpoints/{ckpt_p.name}")

            out_d = Path(s["output_dir"])
            if out_d.exists():
                for file_item in out_d.rglob("*"):
                    if file_item.is_file():
                        zf.write(file_item, arcname=f"{h0_tag}/{out_d.name}/{file_item.relative_to(out_d)}")

            vis_d = Path(s["vis_dir"])
            if vis_d.exists():
                for file_item in vis_d.rglob("*"):
                    if file_item.is_file():
                        zf.write(file_item, arcname=f"{h0_tag}/{vis_d.name}/{file_item.relative_to(vis_d)}")

    print(f"Created combined zip archive: {zip_path} ({zip_path.stat().st_size / (1024 ** 2):.2f} MB)")

    if os.path.isdir("/content/drive/MyDrive"):
        drive_data_dir = Path("/content/drive/MyDrive/data/checkpoints")
        target_dir = drive_data_dir if drive_data_dir.parent.exists() else Path("/content/drive/MyDrive/ElectroMagneticPINN_results")
        target_dir.mkdir(parents=True, exist_ok=True)
        dst = target_dir / zip_path.name
        shutil.copy2(zip_path, dst)
        print(f"Also copied combined zip to Google Drive: {dst}")

    if "google.colab" in sys.modules:
        print(f"Downloading combined zip archive: {zip_path} ...")
        from google.colab import files
        files.download(str(zip_path))


if __name__ == "__main__":
    main()
