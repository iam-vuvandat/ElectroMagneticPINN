import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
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

output_dir = Path(parent_directory) / "figure_team25_simulation"
output_dir.mkdir(parents=True, exist_ok=True)
checkpoint_name = "team25_die_press_model"


def create_circle_outline(radius, num_vertices=48):
    angles = np.linspace(0.0, 2.0 * np.pi, num_vertices, endpoint=False)
    return [[float(radius * np.cos(a)), float(radius * np.sin(a))] for a in angles]


def create_outer_die_outline(side=1, l2=0.015, l3=0.025, l4=0.010, x_half=0.0125, y_outer=0.020, num_arc_pts=25):
    u_vals = np.linspace(-x_half, x_half, num_arc_pts)
    v_ellipse = l2 * np.sqrt(np.maximum(0.0, 1.0 - (u_vals / l3) ** 2))
    v_cap = min(float(v_ellipse[-1]), y_outer - l4)

    raw_pts = []
    if v_cap < float(v_ellipse[0]):
        raw_pts.append([side * v_cap, -x_half])
    for ve, ue in zip(v_ellipse, u_vals):
        raw_pts.append([side * float(ve), float(ue)])
    if v_cap < float(v_ellipse[-1]):
        raw_pts.append([side * v_cap, x_half])
    raw_pts.append([side * y_outer, x_half])
    raw_pts.append([side * y_outer, -x_half])

    if side < 0:
        raw_pts.reverse()

    return [[-py, px] for px, py in raw_pts]


r1 = 0.007
l2 = 0.015
l3 = 0.025
l4 = 0.010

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

inner_die_outline = create_circle_outline(radius=r1, num_vertices=48)
outer_die_top_outline = create_outer_die_outline(side=1, l2=l2, l3=l3, l4=l4)
outer_die_bottom_outline = create_outer_die_outline(side=-1, l2=l2, l3=l3, l4=l4)

coil_top_left_outline = [[-0.113, 0.0575], [-0.025, 0.0575], [-0.025, 0.0965], [-0.113, 0.0965]]
coil_top_right_outline = [[0.025, 0.0575], [0.113, 0.0575], [0.113, 0.0965], [0.025, 0.0965]]
coil_bottom_left_outline = [[-0.113, -0.0965], [-0.025, -0.0965], [-0.025, -0.0575], [-0.113, -0.0575]]
coil_bottom_right_outline = [[0.025, -0.0965], [0.113, -0.0965], [0.113, -0.0575], [0.025, -0.0575]]

steel_material_name = "team25_steel"
coil_material_name = "copper"
coil_total_current = 4253.0

print("[1/4] PINN MODEL & TEAM PROBLEM 25 DIE PRESS GEOMETRY SETUP")
pinn_model = ElectroMagneticPINN()
sim_domain = pinn_model.simulation_domain_engine_instance

sim_domain.physics_config.scale_L0 = 0.22
sim_domain.physics_config.scale_H0 = 275000
sim_domain.physics_config.scale_nu0 = 795774.715459
sim_domain.physics_config.allow_overlapping_domains = False
sim_domain.x_boundaries_tuple = (-0.20, 0.20)
sim_domain.y_boundaries_tuple = (-0.22, 0.22)

sim_domain.boundary.physics_config.enforce_method = "soft_loss"
sim_domain.boundary.physics_config.potential_value = 0.0
sim_domain.boundary.training_config.number_of_boundary_points = 1000
sim_domain.boundary.training_config.boundary_loss_weight = 1.0

pinn_model.sampler_config.dynamic_resampling = True
pinn_model.sampler_config.resample_interval = 1000
pinn_model.sampler_config.resample_points_before_lbfgs_stage = False
pinn_model.sampler_config.enable_budget_incremental_sampling = False
pinn_model.sampler_config.total_point_budget = 65000
pinn_model.sampler_config.initial_budget_ratio = 0.65
pinn_model.sampler_config.incremental_start_epoch = 2000
pinn_model.sampler_config.incremental_interval = 200
pinn_model.sampler_config.incremental_step_points = 1000
pinn_model.sampler_config.rad_gamma = 1.0
pinn_model.sampler_config.rad_floor_constant = 1.2
pinn_model.sampler_config.adaptive_candidate_multiplier = 4

pinn_model.visualization_config.active = True
pinn_model.visualization_config.display_colab_frames = True
pinn_model.visualization_config.update_interval = 1000
pinn_model.visualization_config.output_directory = str(output_dir / "animation_frames")
pinn_model.visualization_config.resolution = 150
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
    "loss_a": 0.05,
    "loss_bc": 0.05,
    "loss_bn": 0.02,
    "loss_pde": 5e-3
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

epochs_warmup_target = 20000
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

pinn_model.training_config.adam_learning_rate = 5e-4
pinn_model.training_config.adam_eta_min = 5e-5
pinn_model.training_config.fpi_lr_begin = 5e-5
pinn_model.training_config.fpi_lr_finish = 2e-5
pinn_model.training_config.adam_lr_scheduler = "linear"
pinn_model.training_config.target_loss_threshold = 1e-6
pinn_model.training_config.grad_clip_max_norm = 1.0
pinn_model.training_config.max_non_finite_streak = 5
pinn_model.training_config.adam_log_interval = 100

pinn_model.training_config.pretrain_nu_epochs = 6000
pinn_model.training_config.pretrain_nu_lr = 1e-3
pinn_model.training_config.fit_nu_epochs = 6000
pinn_model.training_config.fit_nu_lr = 1e-3

pinn_model.training_config.number_of_lbfgs_iterations = 0
pinn_model.training_config.lbfgs_learning_rate = 0.5

electromagnet_yoke = sim_domain.create_material_domain(
    domain_name="electromagnet_yoke",
    material_name=steel_material_name,
    outline=yoke_outer_outline
)
electromagnet_yoke.add_hole(yoke_h_hole)
electromagnet_yoke.physics_config.coercive = [0.0, 0.0]
electromagnet_yoke.physics_config.current = 0.0
electromagnet_yoke.physics_config.is_nonlinear = True

electromagnet_yoke.training_config.pde_weight = 1000.0
electromagnet_yoke.training_config.pde_fading_beta = 0.0
electromagnet_yoke.training_config.sampling_density_multiplier = 1.0
electromagnet_yoke.training_config.number_of_interior_points = 10000
electromagnet_yoke.training_config.number_of_surface_points = 7000

electromagnet_yoke.network_config.hidden_layers = 5
electromagnet_yoke.network_config.hidden_neurons = 256
electromagnet_yoke.network_config.activation_function = nn.Tanh()
electromagnet_yoke.network_config.fourier_features = True
electromagnet_yoke.network_config.fourier_sigma = 1.2
electromagnet_yoke.network_config.fourier_mapping_size = 128

electromagnet_yoke.nu_network_config.hidden_layers = 4
electromagnet_yoke.nu_network_config.hidden_neurons = 64
electromagnet_yoke.nu_network_config.activation_function = nn.Tanh()
electromagnet_yoke.nu_network_config.fourier_features = True
electromagnet_yoke.nu_network_config.fourier_sigma = 1.0
electromagnet_yoke.nu_network_config.fourier_mapping_size = 128
electromagnet_yoke.build_domain()
print(f"[*] electromagnet_yoke section area: {electromagnet_yoke.section_area:.6e} m^2")

die_mold_specs = [
    ("inner_die_mold", inner_die_outline, 2500, 2000),
    ("outer_die_mold_top", outer_die_top_outline, 3000, 2500),
    ("outer_die_mold_bottom", outer_die_bottom_outline, 3000, 2500),
]

for d_name, d_outline, n_int, n_surf in die_mold_specs:
    die_dom = sim_domain.create_material_domain(
        domain_name=d_name,
        material_name=steel_material_name,
        outline=d_outline
    )
    die_dom.physics_config.coercive = [0.0, 0.0]
    die_dom.physics_config.current = 0.0
    die_dom.physics_config.is_nonlinear = True

    die_dom.training_config.pde_weight = 500.0
    die_dom.training_config.pde_fading_beta = 0.0
    die_dom.training_config.sampling_density_multiplier = 1.0
    die_dom.training_config.number_of_interior_points = n_int
    die_dom.training_config.number_of_surface_points = n_surf

    die_dom.network_config.hidden_layers = 4
    die_dom.network_config.hidden_neurons = 64
    die_dom.network_config.activation_function = nn.Tanh()
    die_dom.network_config.fourier_features = True
    die_dom.network_config.fourier_sigma = 1.0
    die_dom.network_config.fourier_mapping_size = 128

    die_dom.nu_network_config.hidden_layers = 4
    die_dom.nu_network_config.hidden_neurons = 64
    die_dom.nu_network_config.activation_function = nn.Tanh()
    die_dom.nu_network_config.fourier_features = True
    die_dom.nu_network_config.fourier_sigma = 1.0
    die_dom.nu_network_config.fourier_mapping_size = 128
    die_dom.build_domain()
    print(f"[*] {d_name} section area: {die_dom.section_area:.6e} m^2")

coil_specs = [
    ("coil_top_left", coil_top_left_outline, coil_total_current),
    ("coil_top_right", coil_top_right_outline, -coil_total_current),
    ("coil_bottom_left", coil_bottom_left_outline, coil_total_current),
    ("coil_bottom_right", coil_bottom_right_outline, -coil_total_current),
]

for c_name, c_outline, c_current in coil_specs:
    coil_dom = sim_domain.create_material_domain(
        domain_name=c_name,
        material_name=coil_material_name,
        outline=c_outline
    )
    coil_dom.physics_config.coercive = [0.0, 0.0]
    coil_dom.physics_config.current = c_current
    coil_dom.physics_config.is_nonlinear = False

    coil_dom.training_config.pde_weight = 0.01
    coil_dom.training_config.pde_fading_beta = 0.0
    coil_dom.training_config.sampling_density_multiplier = 1.0
    coil_dom.training_config.number_of_interior_points = 700
    coil_dom.training_config.number_of_surface_points = 1400

    coil_dom.network_config.hidden_layers = 4
    coil_dom.network_config.hidden_neurons = 64
    coil_dom.network_config.activation_function = nn.Tanh()
    coil_dom.network_config.fourier_features = True
    coil_dom.network_config.fourier_sigma = 1.2
    coil_dom.network_config.fourier_mapping_size = 128
    coil_dom.build_domain()
    print(f"[*] {c_name} area: {coil_dom.section_area:.6e} m^2 | Jz: {coil_dom.current_density:.6e} A/m^2")

bg_training_cfg = SimpleNamespace(
    pde_weight=0.01,
    pde_fading_beta=0.0,
    sampling_density_multiplier=1.0,
    number_of_interior_points=4000,
    number_of_surface_points=0
)
bg_network_cfg = SimpleNamespace(
    hidden_layers=5,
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

print("\n[2/4] VERIFYING GEOMETRY & COLLOCATION SAMPLING")
sim_domain.display(resolution=200)
pinn_model.display_training_points_count()
pinn_model.visualize_collocation_sampling(
    save_path=str(output_dir / "collocation_points_team25_die_press.png"),
    show=True
)

print("\n[3/4] EXECUTING PINN TRAINING / CHECKPOINT LOADING")
if re_train_pinn:
    print("[*] re_train_pinn = True: Training PINN model on TEAM Problem 25 die press...")
    pinn_model.execute_training_process()
    print(f"[*] Saving PINN checkpoint: '{checkpoint_name}'...")
    pinn_model.save_checkpoint(checkpoint_name)
else:
    print(f"[*] re_train_pinn = False: Loading existing PINN checkpoint '{checkpoint_name}'...")
    pinn_model.load_checkpoint(checkpoint_name)

print("\n[4/4] EVALUATING PERMEABILITY L2 & PLOTTING FIELDS")
pinn_model.evaluate_permeability_l2_error()
save_fig_path = output_dir / "pinn_fields_team25_die_press.png"
pinn_model.plot_fields(resolution=240, save_path=str(save_fig_path), show=True)
print(f"[*] Saved field solution plot to: {save_fig_path}")

angles_deg = np.arange(45.0, 90.0, 5.0)
angles_rad = np.deg2rad(angles_deg)
r_eval = 0.01175
arc_pts_np = np.column_stack([r_eval * np.cos(angles_rad), r_eval * np.sin(angles_rad)])
arc_pts_tensor = torch.tensor(arc_pts_np, dtype=torch.float32, device=pinn_model.computation_device).requires_grad_(True)

_, bx_arc, by_arc = pinn_model.evaluate_fields(arc_pts_tensor, return_numpy=True)
b_mag_arc = np.sqrt(bx_arc.ravel() ** 2 + by_arc.ravel() ** 2)
b_ang_arc = np.rad2deg(np.arctan2(by_arc.ravel(), bx_arc.ravel()))

print("\n[*] Evaluation along cavity arc e-f (R = 11.75 mm):")
print(f"{'No.':<5} {'Theta(deg)':<12} {'Bx(T)':<12} {'By(T)':<12} {'|B|(T)':<12} {'Angle(deg)':<12}")
for idx, theta_d in enumerate(angles_deg):
    print(
        f"{idx + 1:<5d} {theta_d:<12.1f} {bx_arc[idx, 0]:<12.5f} "
        f"{by_arc[idx, 0]:<12.5f} {b_mag_arc[idx]:<12.5f} {b_ang_arc[idx]:<12.2f}"
    )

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