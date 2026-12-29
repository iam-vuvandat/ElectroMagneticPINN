import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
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


def create_rect_polygon(center_x, center_y, width, height):
    half_w = 0.5 * width
    half_h = 0.5 * height
    return [
        [float(center_x - half_w), float(center_y - half_h)],
        [float(center_x + half_w), float(center_y - half_h)],
        [float(center_x + half_w), float(center_y + half_h)],
        [float(center_x - half_w), float(center_y + half_h)],
    ]


def main():
    output_dir = Path(parent_directory) / "figure_square_core_rect_winding_split_hole"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = "toymodel2_split_hole_rad_slim_fpi"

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
    y_in = 0.0
    inner_coil_outline = create_rect_polygon(x_in, y_in, wire_width, wire_height)

    x_out = -(half_outer + air_clearance + 0.5 * wire_width)
    y_out = 0.0
    outer_coil_outline = create_rect_polygon(x_out, y_out, wire_width, wire_height)

    coil_specs = [
        ("coil_inner_left", inner_coil_outline, coil_turn_current),
        ("coil_outer_left", outer_coil_outline, -coil_turn_current),
    ]

    core_material_name = "steel_1008"
    coil_material_name = "copper"

    print("Step 1 of 4: Setting up Pure XPINN (split-hole, slim nets, sparse points + per-domain RAD, auto_scale=source, PCGrad=True, FPI+backtracking).")
    pinn_model = ElectroMagneticPINN()
    sim_domain = pinn_model.simulation_domain_engine_instance

    sim_domain.physics_config.auto_scale = True
    sim_domain.physics_config.auto_scale_mode = "source"
    sim_domain.physics_config.auto_scale_box = False
    sim_domain.physics_config.scale_L0 = 0.020
    sim_domain.physics_config.allow_overlapping_domains = False
    sim_domain.clear_scale_cache()

    sim_domain.x_boundaries_tuple = (-0.020, 0.020)
    sim_domain.y_boundaries_tuple = (-0.020, 0.020)

    sim_domain.boundary.physics_config.potential_value = 0.0
    sim_domain.boundary.training_config.number_of_boundary_points = 2000
    sim_domain.boundary.training_config.boundary_loss_weight = 1.0

    pinn_model.sampler_config.dynamic_resampling = True
    pinn_model.sampler_config.resample_interval = 200
    pinn_model.sampler_config.enable_adaptive_resampling = True
    pinn_model.sampler_config.adaptive_ratio = 0.25
    pinn_model.sampler_config.adaptive_candidate_multiplier = 3
    pinn_model.sampler_config.adaptive_power = 1.0

    pinn_model.visualization_config.active = True
    pinn_model.visualization_config.display_colab_frames = True
    pinn_model.visualization_config.update_interval = 2000
    pinn_model.visualization_config.resolution = 150
    pinn_model.visualization_config.az_scale = "linear"
    pinn_model.visualization_config.az_vmin = None
    pinn_model.visualization_config.az_vmax = None
    pinn_model.visualization_config.b_mag_vmin = 0.0
    pinn_model.visualization_config.b_mag_vmax = 1.7

    pinn_model.training_config.enable_linear_warmup_stage = True
    pinn_model.training_config.enable_nonlinear_adaptation_stage = True

    epochs_warmup_target = 20000
    fpi_max_iterations = 10
    epochs_per_fpi = 5000
    total_adam_epochs = epochs_warmup_target + fpi_max_iterations * epochs_per_fpi

    pinn_model.training_config.fpi_max_iterations = fpi_max_iterations
    pinn_model.training_config.epochs_per_fpi = epochs_per_fpi
    pinn_model.training_config.fpi_initial_alpha_damping = 0.5
    pinn_model.training_config.fpi_alpha_damping = 0.5
    pinn_model.training_config.fpi_tolerance = 1e-2
    pinn_model.training_config.fpi_b_tolerance = 1e-2
    pinn_model.training_config.fpi_patience = 2
    pinn_model.training_config.fpi_enable_backtracking = True
    pinn_model.training_config.fpi_relaxation_decay = 0.5
    pinn_model.training_config.enable_fpi_l2_evaluation = True
    pinn_model.training_config.fpi_eval_points_per_domain = 3000
    pinn_model.training_config.fpi_convergence_metric = "bh_mu_r"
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
    pinn_model.training_config.enable_pcgrad = True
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
    iron_core.training_config.number_of_interior_points = 4000
    iron_core.training_config.number_of_surface_points = 4000

    iron_core.network_config.hidden_layers = 4
    iron_core.network_config.hidden_neurons = 128
    iron_core.network_config.activation_function = nn.Tanh()
    iron_core.network_config.fourier_features = True
    iron_core.network_config.fourier_sigma = 1.2
    iron_core.network_config.fourier_mapping_size = 128

    iron_core.nu_network_config.hidden_layers = 4
    iron_core.nu_network_config.hidden_neurons = 64
    iron_core.nu_network_config.activation_function = nn.Tanh()
    iron_core.nu_network_config.fourier_features = True
    iron_core.nu_network_config.fourier_sigma = 1.2
    iron_core.nu_network_config.fourier_mapping_size = 64
    iron_core.build_domain()
    print(f"Domain 'iron_core' section area: {iron_core.section_area:.6e} m^2 (limb thickness: {limb_thickness:.6e} m).")

    # Dedicated air subdomain for the core hole (same training & network parameters as background)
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
    air_hole.training_config.number_of_interior_points = 1500
    air_hole.training_config.number_of_surface_points = 0

    air_hole.network_config.hidden_layers = 3
    air_hole.network_config.hidden_neurons = 32
    air_hole.network_config.activation_function = nn.Tanh()
    air_hole.network_config.fourier_features = True
    air_hole.network_config.fourier_sigma = 1.2
    air_hole.network_config.fourier_mapping_size = 32
    air_hole.build_domain()
    print(f"Domain 'air_hole' section area: {air_hole.section_area:.6e} m^2.")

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
        coil_dom.training_config.number_of_interior_points = 1500
        coil_dom.training_config.number_of_surface_points = 2000

        coil_dom.network_config.hidden_layers = 3
        coil_dom.network_config.hidden_neurons = 32
        coil_dom.network_config.activation_function = nn.Tanh()
        coil_dom.network_config.fourier_features = True
        coil_dom.network_config.fourier_sigma = 1.2
        coil_dom.network_config.fourier_mapping_size = 32
        coil_dom.build_domain()
        print(f"Domain '{c_name}' section area: {coil_dom.section_area:.6e} m^2, current density Jz: {coil_dom.current_density:.6e} A/m^2.")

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
    bg_domain.training_config.number_of_interior_points = 4000
    bg_domain.training_config.number_of_surface_points = 0

    bg_domain.network_config.hidden_layers = 4
    bg_domain.network_config.hidden_neurons = 64
    bg_domain.network_config.activation_function = nn.Tanh()
    bg_domain.network_config.fourier_features = True
    bg_domain.network_config.fourier_sigma = 1.2
    bg_domain.network_config.fourier_mapping_size = 64

    pinn_model.update_electromagnetic_pinn()

    print("\nStep 2 of 4: Verifying geometry and collocation sampling.")
    sim_domain.display(resolution=200)
    pinn_model.display_training_points_count()
    pinn_model.visualize_collocation_sampling(
        save_path=str(output_dir / "collocation_points_split_hole.png"),
        show=True
    )
    pinn_model.visualize_corner_damping(
        resolution=200,
        save_path=str(output_dir / "corner_damping_split_hole.png"),
        show=True
    )

    print("\nStep 3 of 4: Executing Pure XPINN training or loading checkpoint.")
    if re_train_pinn:
        print("Training Pure XPINN (split-hole) model on square core with rectangular left-side winding...")
        pinn_model.execute_training_process()
        print(f"Saving PINN checkpoint '{checkpoint_name}'...")
        pinn_model.save_checkpoint(checkpoint_name)
    else:
        print(f"Loading existing PINN checkpoint '{checkpoint_name}'...")
        pinn_model.load_checkpoint(checkpoint_name)

    print("\nStep 4 of 4: Evaluating permeability L2 error and plotting fields.")
    pinn_model.evaluate_permeability_l2_error()
    save_fig_path = output_dir / "pinn_fields_split_hole.png"
    pinn_model.plot_fields(resolution=240, save_path=str(save_fig_path), show=True)
    print(f"Saved field solution plot to: {save_fig_path}")

    if "google.colab" in sys.modules:
        zip_path = Path(parent_directory) / f"{checkpoint_name}_results.zip"
        checkpoint_path = resolve_checkpoint_filepath(checkpoint_name)
        if not checkpoint_path.exists() and Path(f"{checkpoint_path}.pkl").exists():
            checkpoint_path = Path(f"{checkpoint_path}.pkl")

        vis_dir = Path(pinn_model.visualization_config.output_directory)
        if not vis_dir.is_absolute() and not vis_dir.exists():
            alt_vis_dir = Path(parent_directory) / vis_dir
            if alt_vis_dir.exists():
                vis_dir = alt_vis_dir

        print(f"Google Colab environment detected. Archiving results to: {zip_path}...")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            if checkpoint_path.exists():
                zf.write(checkpoint_path, arcname=f"checkpoints/{checkpoint_path.name}")
            if output_dir.exists():
                for file_item in output_dir.rglob("*"):
                    if file_item.is_file():
                        zf.write(file_item, arcname=f"{output_dir.name}/{file_item.relative_to(output_dir)}")
            if vis_dir.exists():
                for file_item in vis_dir.rglob("*"):
                    if file_item.is_file():
                        zf.write(file_item, arcname=f"{vis_dir.name}/{file_item.relative_to(vis_dir)}")

        print(f"Preparing download: {zip_path}...")
        from google.colab import files
        files.download(str(zip_path))


if __name__ == "__main__":
    main()
