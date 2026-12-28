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


def main():
    output_dir = Path(parent_directory) / "figure_pure_xpinn_simulation"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = "toymodel1_pure_xpinn_fpi_paper"

    yoke_outline = [[-0.06, -0.03], [0.06, -0.03], [0.06, 0.0], [-0.06, 0.0]]
    magnet_left_outline = [[-0.05, 0.0], [-0.005, 0.0], [-0.005, 0.018], [-0.05, 0.018]]
    magnet_right_outline = [[0.005, 0.0], [0.05, 0.0], [0.05, 0.018], [0.005, 0.018]]

    magnet_left_coercive_dir = (0, 1)
    magnet_right_coercive_dir = (0, -1)

    magnet_material_name = "NdFe30"
    yoke_material_name = "steel_1008"

    print("[1/4] PURE XPINN MODEL & GEOMETRY SETUP")
    pinn_model = ElectroMagneticPINN()
    sim_domain = pinn_model.simulation_domain_engine_instance

    sim_domain.physics_config.auto_scale = True
    sim_domain.physics_config.auto_scale_mode = "source"
    sim_domain.physics_config.auto_scale_box = False
    sim_domain.physics_config.scale_L0 = 0.12
    sim_domain.physics_config.allow_overlapping_domains = False
    sim_domain.clear_scale_cache()
    sim_domain.x_boundaries_tuple = (-0.12, 0.12)
    sim_domain.y_boundaries_tuple = (-0.12, 0.12)

    sim_domain.boundary.physics_config.potential_value = 0.0
    sim_domain.boundary.training_config.number_of_boundary_points = 6000
    sim_domain.boundary.training_config.boundary_loss_weight = 1.0

    pinn_model.sampler_config.dynamic_resampling = True
    pinn_model.sampler_config.resample_interval = 100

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
    total_adam_epochs = epochs_warmup_target + (fpi_max_iterations * epochs_per_fpi)

    pinn_model.training_config.fpi_max_iterations = fpi_max_iterations
    pinn_model.training_config.epochs_per_fpi = epochs_per_fpi
    pinn_model.training_config.fpi_initial_alpha_damping = 0.5
    pinn_model.training_config.fpi_alpha_damping = 0.5
    pinn_model.training_config.fpi_tolerance = 1e-2
    pinn_model.training_config.fpi_b_tolerance = 1e-2
    pinn_model.training_config.fpi_patience = 2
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

    iron_yoke = sim_domain.create_material_domain(
        domain_name="iron_yoke",
        material_name=yoke_material_name,
        outline=yoke_outline
    )
    iron_yoke.physics_config.relative_permeability = 1000.0
    iron_yoke.physics_config.coercive = [0.0, 0.0]
    iron_yoke.physics_config.current = 0.0
    iron_yoke.physics_config.is_nonlinear = True

    iron_yoke.training_config.pde_weight = 1.0
    iron_yoke.training_config.enable_pde_corner_damping = True
    iron_yoke.training_config.pde_corner_damping_scale = 25.0
    iron_yoke.training_config.pde_corner_damping_power = 2.0
    iron_yoke.training_config.interface_weight = 1.0
    iron_yoke.training_config.interface_potential_weight = 1.0
    iron_yoke.training_config.interface_bn_weight = 1.0
    iron_yoke.training_config.interface_ht_weight = 1.0
    iron_yoke.training_config.sampling_density_multiplier = 1.0
    iron_yoke.training_config.number_of_interior_points = 3000
    iron_yoke.training_config.number_of_surface_points = 6000

    iron_yoke.network_config.hidden_layers = 4
    iron_yoke.network_config.hidden_neurons = 128
    iron_yoke.network_config.activation_function = nn.Tanh()
    iron_yoke.network_config.fourier_features = True
    iron_yoke.network_config.fourier_sigma = 0.5
    iron_yoke.network_config.fourier_mapping_size = 128

    iron_yoke.nu_network_config.hidden_layers = 4
    iron_yoke.nu_network_config.hidden_neurons = 64
    iron_yoke.nu_network_config.activation_function = nn.Tanh()
    iron_yoke.nu_network_config.fourier_features = True
    iron_yoke.nu_network_config.fourier_sigma = 0.9
    iron_yoke.nu_network_config.fourier_mapping_size = 256
    iron_yoke.build_domain()

    magnet_left = sim_domain.create_material_domain(
        domain_name="magnet_left",
        material_name=magnet_material_name,
        outline=magnet_left_outline,
        coercive_direction=magnet_left_coercive_dir
    )
    magnet_left.physics_config.is_nonlinear = False
    magnet_left.training_config.pde_weight = 1.0
    magnet_left.training_config.enable_pde_corner_damping = True
    magnet_left.training_config.pde_corner_damping_scale = 25.0
    magnet_left.training_config.pde_corner_damping_power = 2.0
    magnet_left.training_config.interface_weight = 1.0
    magnet_left.training_config.interface_potential_weight = 1.0
    magnet_left.training_config.interface_bn_weight = 1.0
    magnet_left.training_config.interface_ht_weight = 1.0
    magnet_left.training_config.sampling_density_multiplier = 1.0
    magnet_left.training_config.number_of_interior_points = 1000
    magnet_left.training_config.number_of_surface_points = 4000
    magnet_left.network_config.hidden_layers = 4
    magnet_left.network_config.hidden_neurons = 64
    magnet_left.network_config.activation_function = nn.Tanh()
    magnet_left.network_config.fourier_features = True
    magnet_left.network_config.fourier_sigma = 0.5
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
    magnet_right.training_config.enable_pde_corner_damping = True
    magnet_right.training_config.pde_corner_damping_scale = 25.0
    magnet_right.training_config.pde_corner_damping_power = 2.0
    magnet_right.training_config.interface_weight = 1.0
    magnet_right.training_config.interface_potential_weight = 1.0
    magnet_right.training_config.interface_bn_weight = 1.0
    magnet_right.training_config.interface_ht_weight = 1.0
    magnet_right.training_config.sampling_density_multiplier = 1.0
    magnet_right.training_config.number_of_interior_points = 1000
    magnet_right.training_config.number_of_surface_points = 4000
    magnet_right.network_config.hidden_layers = 4
    magnet_right.network_config.hidden_neurons = 64
    magnet_right.network_config.activation_function = nn.Tanh()
    magnet_right.network_config.fourier_features = True
    magnet_right.network_config.fourier_sigma = 0.5
    magnet_right.network_config.fourier_mapping_size = 128
    magnet_right.build_domain()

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
    bg_domain.training_config.number_of_interior_points = 10000
    bg_domain.training_config.number_of_surface_points = 0

    bg_domain.network_config.hidden_layers = 4
    bg_domain.network_config.hidden_neurons = 256
    bg_domain.network_config.activation_function = nn.Tanh()
    bg_domain.network_config.fourier_features = True
    bg_domain.network_config.fourier_sigma = 0.6
    bg_domain.network_config.fourier_mapping_size = 128

    pinn_model.update_electromagnetic_pinn()

    print("\n[2/4] VERIFYING GEOMETRY & COLLOCATION SAMPLING")
    sim_domain.display(resolution=180)
    pinn_model.display_training_points_count()
    pinn_model.visualize_collocation_sampling(
        save_path=str(output_dir / "collocation_points_pure_xpinn.png"),
        show=True
    )
    pinn_model.visualize_corner_damping(
        resolution=200,
        save_path=str(output_dir / "corner_damping_pure_xpinn.png"),
        show=True
    )

    print("\n[3/4] EXECUTING PURE XPINN TRAINING / CHECKPOINT LOADING")
    if re_train_pinn:
        print("[*] re_train_pinn = True: Training Pure XPINN model...")
        pinn_model.execute_training_process()
        print(f"[*] Saving PINN checkpoint: '{checkpoint_name}'...")
        pinn_model.save_checkpoint(checkpoint_name)
    else:
        print(f"[*] re_train_pinn = False: Loading existing PINN checkpoint '{checkpoint_name}'...")
        pinn_model.load_checkpoint(checkpoint_name)

    print("\n[4/4] EVALUATING PERMEABILITY L2 & PLOTTING FIELDS")
    pinn_model.evaluate_permeability_l2_error()
    save_fig_path = output_dir / "pure_xpinn_fields.png"
    pinn_model.plot_fields(resolution=200, save_path=str(save_fig_path), show=True)
    print(f"[*] Saved field solution plot to: {save_fig_path}")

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

        print(f"[*] Google Colab environment detected. Archiving all results to: {zip_path}...")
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

        print(f"[*] Preparing download: {zip_path}...")
        from google.colab import files
        files.download(str(zip_path))


if __name__ == "__main__":
    main()