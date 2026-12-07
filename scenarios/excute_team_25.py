import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PINN_SRC_DIR = PROJECT_ROOT / "src" / "physics_informed_model"
if str(PINN_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(PINN_SRC_DIR))

from electro_magnetic_pinn import ElectroMagneticPINN


def create_circle_outline(radius, num_vertices=48):
    angles = np.linspace(0.0, 2.0 * np.pi, num_vertices, endpoint=False)
    return [[float(radius * np.cos(a)), float(radius * np.sin(a))] for a in angles]


def create_outer_die_outline(side=1, l2=0.015, l3=0.025, l4=0.010, y_top=0.0125, x_outer=0.020, num_arc_pts=25):
    y_vals = np.linspace(-y_top, y_top, num_arc_pts)
    x_ellipse = l2 * np.sqrt(np.maximum(0.0, 1.0 - (y_vals / l3) ** 2))
    x_cap = min(float(x_ellipse[-1]), x_outer - l4)

    pts = []
    if x_cap < float(x_ellipse[0]):
        pts.append([side * x_cap, -y_top])
    for xe, ye in zip(x_ellipse, y_vals):
        pts.append([side * float(xe), float(ye)])
    if x_cap < float(x_ellipse[-1]):
        pts.append([side * x_cap, y_top])
    pts.append([side * x_outer, y_top])
    pts.append([side * x_outer, -y_top])

    if side < 0:
        pts.reverse()
    return pts


def main():
    output_dir = PROJECT_ROOT / "figure_team25_simulation"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = PROJECT_ROOT / "checkpoints" / "team25_xpinn_fpi.pkl"

    ampere_turns = 4253.0
    r1 = 0.007
    l2 = 0.015
    l3 = 0.025
    l4 = 0.010

    pinn = ElectroMagneticPINN()
    sim = pinn.simulation_domain_engine_instance

    sim.x_boundaries_tuple = (-0.20, 0.20)
    sim.y_boundaries_tuple = (-0.22, 0.22)
    sim.physics_config.scale_L0 = 0.20
    sim.physics_config.scale_H0 = 10000.0
    sim.clear_scale_cache()

    sim.boundary.physics_config.enforce_method = "soft_loss"
    sim.boundary.physics_config.potential_value = 0.0
    sim.boundary.training_config.boundary_loss_weight = 50.0
    sim.boundary.training_config.number_of_boundary_points = 1600

    yoke_outer_outline = [
        [-0.163, -0.180],
        [0.163, -0.180],
        [0.163, 0.180],
        [-0.163, 0.180]
    ]
    yoke_h_hole = [
        [-0.113, -0.130],
        [-0.025, -0.130],
        [-0.025, -0.025],
        [0.025, -0.025],
        [0.025, -0.130],
        [0.113, -0.130],
        [0.113, 0.130],
        [0.025, 0.130],
        [0.025, 0.025],
        [-0.025, 0.025],
        [-0.025, 0.130],
        [-0.113, 0.130]
    ]

    yoke = sim.create_material_domain(
        domain_name="electromagnet_yoke",
        material_name="team25_steel",
        outline=yoke_outer_outline,
        holes=[yoke_h_hole]
    )
    yoke.training_config.number_of_interior_points = 6000
    yoke.training_config.number_of_surface_points = 3200
    yoke.training_config.pde_fading_beta = 80.0
    yoke.network_config.hidden_layers = 4
    yoke.network_config.hidden_neurons = 96
    yoke.network_config.activation_function = nn.SiLU()
    yoke.network_config.fourier_features = True
    yoke.network_config.fourier_sigma = 1.5
    yoke.network_config.fourier_mapping_size = 128

    inner_die = sim.create_material_domain(
        domain_name="inner_die_mold",
        material_name="team25_steel",
        outline=create_circle_outline(radius=r1, num_vertices=48)
    )
    inner_die.training_config.number_of_interior_points = 1500
    inner_die.training_config.number_of_surface_points = 1000
    inner_die.training_config.pde_fading_beta = 80.0
    inner_die.network_config.hidden_layers = 3
    inner_die.network_config.hidden_neurons = 64

    outer_die_right = sim.create_material_domain(
        domain_name="outer_die_mold_right",
        material_name="team25_steel",
        outline=create_outer_die_outline(side=1, l2=l2, l3=l3, l4=l4)
    )
    outer_die_right.training_config.number_of_interior_points = 2000
    outer_die_right.training_config.number_of_surface_points = 1200
    outer_die_right.training_config.pde_fading_beta = 80.0
    outer_die_right.network_config.hidden_layers = 3
    outer_die_right.network_config.hidden_neurons = 64

    outer_die_left = sim.create_material_domain(
        domain_name="outer_die_mold_left",
        material_name="team25_steel",
        outline=create_outer_die_outline(side=-1, l2=l2, l3=l3, l4=l4)
    )
    outer_die_left.training_config.number_of_interior_points = 2000
    outer_die_left.training_config.number_of_surface_points = 1200
    outer_die_left.training_config.pde_fading_beta = 80.0
    outer_die_left.network_config.hidden_layers = 3
    outer_die_left.network_config.hidden_neurons = 64

    coil_definitions = [
        ("coil_top_left", [[-0.113, 0.0575], [-0.025, 0.0575], [-0.025, 0.0965], [-0.113, 0.0965]], ampere_turns),
        ("coil_top_right", [[0.025, 0.0575], [0.113, 0.0575], [0.113, 0.0965], [0.025, 0.0965]], -ampere_turns),
        ("coil_bottom_left", [[-0.113, -0.0965], [-0.025, -0.0965], [-0.025, -0.0575], [-0.113, -0.0575]], ampere_turns),
        ("coil_bottom_right", [[0.025, -0.0965], [0.113, -0.0965], [0.113, -0.0575], [0.025, -0.0575]], -ampere_turns),
    ]

    for c_name, c_outline, c_current in coil_definitions:
        coil = sim.create_material_domain(
            domain_name=c_name,
            material_name="copper",
            outline=c_outline
        )
        coil.physics_config.current = c_current
        coil.build_domain()
        coil.training_config.number_of_interior_points = 1200
        coil.training_config.number_of_surface_points = 800
        coil.training_config.pde_fading_beta = 80.0
        coil.network_config.hidden_layers = 3
        coil.network_config.hidden_neurons = 64

    bg_train_cfg = type(yoke.training_config)(
        pde_fading_beta=80.0,
        sampling_density_multiplier=1.0,
        number_of_interior_points=8000,
        number_of_surface_points=0
    )
    bg_net_cfg = type(yoke.network_config)(
        hidden_layers=4,
        hidden_neurons=128,
        activation_function=nn.SiLU(),
        fourier_features=True,
        fourier_sigma=1.5,
        fourier_mapping_size=128
    )
    sim.build_background_domain(
        domain_name="background",
        training_config=bg_train_cfg,
        network_config=bg_net_cfg
    )

    pinn.sampler_config.dynamic_resampling = True
    pinn.sampler_config.resample_interval = 100
    pinn.sampler_config.enable_budget_incremental_sampling = True
    pinn.sampler_config.total_point_budget = 45000
    pinn.sampler_config.initial_budget_ratio = 0.5
    pinn.sampler_config.incremental_start_epoch = 1500
    pinn.sampler_config.incremental_interval = 250
    pinn.sampler_config.incremental_step_points = 1500

    pinn.training_config.enable_linear_warmup_stage = True
    pinn.training_config.enable_nonlinear_adaptation_stage = True
    pinn.training_config.enable_lbfgs_refinement_stage = False
    pinn.training_config.linear_warmup_epochs_ratio = 0.25
    pinn.training_config.number_of_adam_epochs = 6000
    pinn.training_config.adam_learning_rate = 1e-3
    pinn.training_config.adam_eta_min = 1e-5
    pinn.training_config.adam_lr_scheduler = "cosine"
    pinn.training_config.fpi_outer_iterations = 8
    pinn.training_config.fpi_initial_alpha_damping = 0.8
    pinn.training_config.fpi_alpha_damping = 0.3
    pinn.training_config.fpi_lr_begin = 3e-4
    pinn.training_config.fpi_lr_finish = 1e-5
    pinn.training_config.pretrain_nu_epochs = 300
    pinn.training_config.fit_nu_epochs = 250
    pinn.training_config.enable_relobralo = True

    pinn.visualization_config.active = True
    pinn.visualization_config.update_interval = 500
    pinn.visualization_config.output_directory = str(output_dir / "frames")
    pinn.visualization_config.resolution = 160
    pinn.visualization_config.b_mag_vmin = 0.0
    pinn.visualization_config.b_mag_vmax = 1.8
    pinn.visualization_config.b_mag_cmap = "ansys_fem"
    pinn.visualization_config.mur_vmin = 1.0
    pinn.visualization_config.mur_vmax = 1000.0
    pinn.visualization_config.display_colab_frames = False

    print("[*] Building XPINN-FPI system for TEAM Workshop Problem 25 (2D)...")
    pinn.update_electromagnetic_pinn()
    pinn.display_training_points_count()

    print("[*] Starting XPINN-FPI training process...")
    pinn.execute_training_process()

    pinn.save_checkpoint(str(checkpoint_path))

    full_field_fig_path = output_dir / "team25_xpinn_fields.png"
    pinn.plot_fields(resolution=240, save_path=str(full_field_fig_path), show=False, figsize=(13, 11))
    print(f"[*] Saved full-domain field visualization to: {full_field_fig_path}")

    angles_deg = np.arange(5.0, 50.0, 5.0)
    angles_rad = np.deg2rad(angles_deg)
    r_eval = 0.01175
    arc_pts_np = np.column_stack([r_eval * np.cos(angles_rad), r_eval * np.sin(angles_rad)])
    arc_pts_tensor = torch.tensor(arc_pts_np, dtype=torch.float32, device=pinn.computation_device).requires_grad_(True)

    _, bx_arc, by_arc = pinn.evaluate_fields(arc_pts_tensor, return_numpy=True)
    b_mag_arc = np.sqrt(bx_arc.ravel() ** 2 + by_arc.ravel() ** 2)
    b_ang_arc = np.rad2deg(np.arctan2(by_arc.ravel(), bx_arc.ravel()))

    print("\n[*] Evaluation along cavity arc e-f (R = 11.75 mm):")
    print(f"{'No.':<5} {'Theta(deg)':<12} {'Bx(T)':<12} {'By(T)':<12} {'|B|(T)':<12} {'Angle(deg)':<12}")
    for idx, theta_d in enumerate(angles_deg):
        print(
            f"{idx + 1:<5d} {theta_d:<12.1f} {bx_arc[idx, 0]:<12.5f} "
            f"{by_arc[idx, 0]:<12.5f} {b_mag_arc[idx]:<12.5f} {b_ang_arc[idx]:<12.2f}"
        )


if __name__ == "__main__":
    main()