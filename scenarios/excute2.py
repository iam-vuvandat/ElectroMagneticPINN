import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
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
    output_dir = Path(parent_directory) / "figure_closed_core_coil_excute4"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_name = "closed_core_coil_excute4_model"

    iron_core_outline = [[-0.03, -0.05], [0.07, -0.05], [0.07, 0.05], [-0.03, 0.05]]
    iron_core_hole = [[-0.015, -0.035], [0.055, -0.035], [0.055, 0.035], [-0.015, 0.035]]

    coil_left_outline = [[-0.040, -0.025], [-0.034, -0.025], [-0.034, 0.025], [-0.040, 0.025]]
    coil_right_outline = [[-0.011, -0.025], [-0.005, -0.025], [-0.005, 0.025], [-0.011, 0.025]]

    core_material_name = "steel_1008"
    coil_material_name = "air"
    coil_total_current = 600.0

    print("[1/4] PINN MODEL & CLOSED-CORE COIL GEOMETRY SETUP")
    pinn_model = ElectroMagneticPINN()
    sim_domain = pinn_model.simulation_domain_engine_instance

    sim_domain.physics_config.scale_L0 = 0.12
    sim_domain.physics_config.scale_H0 = 450000.0
    sim_domain.physics_config.scale_nu0 = 795774.715459
    sim_domain.physics_config.allow_overlapping_domains = False
    sim_domain.x_boundaries_tuple = (-0.12, 0.12)
    sim_domain.y_boundaries_tuple = (-0.12, 0.12)

    sim_domain.boundary.physics_config.enforce_method = "soft_loss"
    sim_domain.boundary.physics_config.potential_value = 0.0
    sim_domain.boundary.training_config.number_of_boundary_points = 2000
    sim_domain.boundary.training_config.boundary_loss_weight = 1.0

    pinn_model.sampler_config.dynamic_resampling = True
    pinn_model.sampler_config.resample_interval = 10
    pinn_model.sampler_config.resample_points_before_lbfgs_stage = False

    pinn_model.visualization_config.active = True
    pinn_model.visualization_config.display_colab_frames = True
    pinn_model.visualization_config.update_interval = 1000
    pinn_model.visualization_config.resolution = 120
    pinn_model.visualization_config.az_scale = "linear"
    pinn_model.visualization_config.az_vmin = None
    pinn_model.visualization_config.az_vmax = None
    pinn_model.visualization_config.b_mag_vmin = None
    pinn_model.visualization_config.b_mag_vmax = None

    pinn_model.training_config.enable_curriculum_weighting = False
    pinn_model.training_config.curriculum_steepness = 15.0
    pinn_model.training_config.curriculum_order = ("loss_ht", "loss_a", "loss_bn", "loss_pde")
    pinn_model.training_config.curriculum_min_weights = {
        "loss_ht": 1.0,
        "loss_a": 0.02,
        "loss_bc": 0.05,
        "loss_bn": 0.01,
        "loss_pde": 1e-3
    }
    pinn_model.training_config.curriculum_max_weights = {
        "loss_ht": 1.0,
        "loss_a": 1.0,
        "loss_bc": 1.0,
        "loss_bn": 1.0,
        "loss_pde": 1.0
    }

    pinn_model.training_config.enable_relobralo = False
    pinn_model.training_config.relobralo_alpha = 0.999
    pinn_model.training_config.relobralo_rho = 0.999
    pinn_model.training_config.relobralo_temperature = 1.0

    pinn_model.training_config.enable_linear_warmup_stage = True
    pinn_model.training_config.enable_nonlinear_adaptation_stage = True
    pinn_model.training_config.enable_lbfgs_refinement_stage = False

    pinn_model.training_config.enable_lbfgs_after_warmup = False
    pinn_model.training_config.lbfgs_warmup_iterations = 0

    pinn_model.training_config.enable_lbfgs_after_fpi_step = False
    pinn_model.training_config.lbfgs_fpi_step_iterations = 0

    epochs_warmup_target = 10000
    fpi_iterations = 10
    epochs_per_fpi = 8000

    pinn_model.training_config.fpi_outer_iterations = fpi_iterations
    pinn_model.training_config.fpi_initial_alpha_damping = 0.5
    pinn_model.training_config.fpi_alpha_damping = 0.5
    pinn_model.training_config.fpi_tolerance = 1e-6
    pinn_model.training_config.enable_fpi_l2_evaluation = True
    pinn_model.training_config.fpi_eval_points_per_domain = 2000
    pinn_model.training_config.fpi_convergence_metric = "mu_r"
    pinn_model.training_config.fpi_net_fit_tolerance = 3e-2

    pinn_model.training_config.number_of_adam_epochs = epochs_warmup_target + (fpi_iterations * epochs_per_fpi)
    pinn_model.training_config.linear_warmup_epochs_ratio = epochs_warmup_target / pinn_model.training_config.number_of_adam_epochs

    pinn_model.training_config.adam_learning_rate = 5e-4
    pinn_model.training_config.adam_eta_min = 5e-5
    pinn_model.training_config.fpi_lr_begin = 5e-5
    pinn_model.training_config.fpi_lr_finish = 5e-5
    pinn_model.training_config.adam_lr_scheduler = "linear"
    pinn_model.training_config.target_loss_threshold = 5e-4
    pinn_model.training_config.grad_clip_max_norm = 1.0
    pinn_model.training_config.max_non_finite_streak = 5
    pinn_model.training_config.adam_log_interval = 100

    pinn_model.training_config.pretrain_nu_epochs = 5000
    pinn_model.training_config.pretrain_nu_lr = 1e-3
    pinn_model.training_config.fit_nu_epochs = 5000
    pinn_model.training_config.fit_nu_lr = 1e-3

    pinn_model.training_config.number_of_lbfgs_iterations = 0
    pinn_model.training_config.lbfgs_learning_rate = 0.5

    iron_core = sim_domain.create_material_domain(
        domain_name="iron_core",
        material_name=core_material_name,
        outline=iron_core_outline,
        holes=[iron_core_hole]
    )
    iron_core.physics_config.relative_permeability = 1000.0
    iron_core.physics_config.coercive = [0.0, 0.0]
    iron_core.physics_config.current = 0.0
    iron_core.physics_config.is_nonlinear = True

    iron_core.training_config.pde_fading_beta = 0.0
    iron_core.training_config.sampling_density_multiplier = 1.0
    iron_core.training_config.number_of_interior_points = 5000
    iron_core.training_config.number_of_surface_points = 10000

    iron_core.network_config.hidden_layers = 4
    iron_core.network_config.hidden_neurons = 128
    iron_core.network_config.activation_function = nn.Tanh()
    iron_core.network_config.fourier_features = True
    iron_core.network_config.fourier_sigma = 1.2
    iron_core.network_config.fourier_mapping_size = 256

    iron_core.nu_network_config.hidden_layers = 4
    iron_core.nu_network_config.hidden_neurons = 64
    iron_core.nu_network_config.activation_function = nn.Tanh()
    iron_core.nu_network_config.fourier_features = True
    iron_core.nu_network_config.fourier_sigma = 0.9
    iron_core.nu_network_config.fourier_mapping_size = 256
    iron_core.build_domain()
    print(f"[*] iron_core net section area (with hole subtracted): {iron_core.section_area:.6e} m^2")

    coil_left = sim_domain.create_material_domain(
        domain_name="coil_left",
        material_name=coil_material_name,
        outline=coil_left_outline
    )
    coil_left.physics_config.relative_permeability = 1.0
    coil_left.physics_config.coercive = [0.0, 0.0]
    coil_left.physics_config.current = coil_total_current
    coil_left.physics_config.is_nonlinear = False

    coil_left.training_config.pde_fading_beta = 0.0
    coil_left.training_config.sampling_density_multiplier = 1.0
    coil_left.training_config.number_of_interior_points = 1000
    coil_left.training_config.number_of_surface_points = 3000

    coil_left.network_config.hidden_layers = 4
    coil_left.network_config.hidden_neurons = 64
    coil_left.network_config.activation_function = nn.Tanh()
    coil_left.network_config.fourier_features = True
    coil_left.network_config.fourier_sigma = 1.2
    coil_left.network_config.fourier_mapping_size = 256
    coil_left.build_domain()
    print(f"[*] coil_left area: {coil_left.section_area:.6e} m^2 | Jz: {coil_left.current_density:.6e} A/m^2")

    coil_right = sim_domain.create_material_domain(
        domain_name="coil_right",
        material_name=coil_material_name,
        outline=coil_right_outline
    )
    coil_right.physics_config.relative_permeability = 1.0
    coil_right.physics_config.coercive = [0.0, 0.0]
    coil_right.physics_config.current = -coil_total_current
    coil_right.physics_config.is_nonlinear = False

    coil_right.training_config.pde_fading_beta = 0.0
    coil_right.training_config.sampling_density_multiplier = 1.0
    coil_right.training_config.number_of_interior_points = 1000
    coil_right.training_config.number_of_surface_points = 3000

    coil_right.network_config.hidden_layers = 4
    coil_right.network_config.hidden_neurons = 64
    coil_right.network_config.activation_function = nn.Tanh()
    coil_right.network_config.fourier_features = True
    coil_right.network_config.fourier_sigma = 1.2
    coil_right.network_config.fourier_mapping_size = 256
    coil_right.build_domain()
    print(f"[*] coil_right area: {coil_right.section_area:.6e} m^2 | Jz: {coil_right.current_density:.6e} A/m^2")

    bg_training_cfg = SimpleNamespace(
        pde_fading_beta=0.0,
        sampling_density_multiplier=1.0,
        number_of_interior_points=12000,
        number_of_surface_points=0
    )
    bg_network_cfg = SimpleNamespace(
        hidden_layers=4,
        hidden_neurons=256,
        activation_function=nn.Tanh(),
        fourier_features=True,
        fourier_sigma=1.5,
        fourier_mapping_size=256
    )
    sim_domain.build_background_domain(
        domain_name="background",
        training_config=bg_training_cfg,
        network_config=bg_network_cfg
    )

    pinn_model.update_electromagnetic_pinn()

    print("\n[2/4] VERIFYING GEOMETRY & COLLOCATION SAMPLING")
    sim_domain.display(resolution=180)
    pinn_model.display_training_points_count()
    pinn_model.visualize_collocation_sampling(
        save_path=str(output_dir / "collocation_points_closed_core_coil.png"),
        show=True
    )

    print("\n[3/4] EXECUTING PINN TRAINING / CHECKPOINT LOADING")
    if re_train_pinn:
        print("[*] re_train_pinn = True: Training PINN model on closed-core coil geometry...")
        pinn_model.execute_training_process()
        print(f"[*] Saving PINN checkpoint: '{checkpoint_name}'...")
        pinn_model.save_checkpoint(checkpoint_name)
    else:
        print(f"[*] re_train_pinn = False: Loading existing PINN checkpoint '{checkpoint_name}'...")
        pinn_model.load_checkpoint(checkpoint_name)

    print("\n[4/4] EVALUATING PERMEABILITY L2 & PLOTTING FIELDS")
    pinn_model.evaluate_permeability_l2_error()
    save_fig_path = output_dir / "pinn_fields_closed_core_coil.png"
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