import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from types import SimpleNamespace
from simulation_domain_engine.simulation_domain import SimulationDomain
from training_engine.resolve_domain_net_key import resolve_domain_net_key

from electro_magnetic_pinn_engine.build_system import _build_system
from electro_magnetic_pinn_engine.evaluate_fields import evaluate_fields
from electro_magnetic_pinn_engine.plot_fields import plot_fields
from electro_magnetic_pinn_engine.execute_training_process import execute_training_process

from checkpoint_engine.save_checkpoint import save_checkpoint
from checkpoint_engine.load_checkpoint import load_checkpoint


class ElectroMagneticPINN:
    def __init__(self):
        self.sampler_config = SimpleNamespace(
            dynamic_resampling=True,
            resample_interval=100,
            enable_adaptive_resampling=False,
            adaptive_ratio=0.25,
            adaptive_candidate_multiplier=3,
            adaptive_power=1.0
        )

        self.training_config = SimpleNamespace(
            enable_linear_warmup_stage=True,
            enable_nonlinear_adaptation_stage=True,
            linear_warmup_epochs_ratio=0.3,

            adam_learning_rate=1e-3,
            adam_eta_min=1e-6,
            adam_lr_scheduler="cosine",
            fpi_lr_begin=3e-4,
            fpi_lr_finish=1e-5,
            fpi_lr_scheduler="cosine",
            number_of_adam_epochs=2500,
            target_loss_threshold=1e-5,

            fpi_max_iterations=10,
            fpi_outer_iterations=None,
            epochs_per_fpi=None,
            fpi_initial_alpha_damping=1.0,
            fpi_alpha_damping=0.3,
            fpi_enable_backtracking=True,
            fpi_relaxation_decay=0.5,
            fpi_min_alpha_damping=0.1,
            fpi_backtrack_ratio=1.15,
            fpi_divergence_ratio=2.0,
            fpi_max_backtracks=3,
            fpi_tolerance=1e-2,
            fpi_b_tolerance=1e-2,
            fpi_patience=2,
            enable_fpi_l2_evaluation=True,
            fpi_eval_points_per_domain=2000,
            fpi_convergence_metric="bh_mu_r",
            fpi_net_fit_tolerance=1e-2,

            pretrain_nu_epochs=300,
            pretrain_nu_lr=1e-2,
            fit_nu_epochs=250,
            fit_nu_lr=3e-3,

            grad_clip_max_norm=1.0,
            max_non_finite_streak=5,
            adam_log_interval=100
        )

        self.visualization_config = SimpleNamespace(
            active=False,
            update_interval=200,
            output_directory="animation_frames",
            resolution=80,
            generate_gif_animation=True,
            gif_filename="training_process.gif",
            generate_mp4_video=True,
            mp4_filename="training_process.mp4",
            animation_fps=5,
            mp4_codec="libx264",
            mp4_quality=8,
            display_colab_frames=True,

            contour_levels=60,

            res_scale="log",
            res_vmin=1e-4,
            res_vmax=10.0,
            res_cmap="inferno",
            res_discrete_levels=[1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],

            if_vmin=1e-7,
            if_vmax=1e-2,
            if_discrete_levels=[1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2],

            mur_scale="linear",
            mur_vmin=0.0,
            mur_vmax=3000.0,
            mur_cmap="turbo",

            az_scale="linear",
            az_vmin=-0.02,
            az_vmax=0.01,
            az_cmap="jet",

            b_mag_scale="linear",
            b_mag_vmin=0.0,
            b_mag_vmax=1.8,
            b_mag_cmap="ansys_fem",
            b_mag_unit="Tesla",
            b_mag_number_of_division=100,

            by_scale="linear",
            by_vmin=None,
            by_vmax=None,
            by_cmap="coolwarm"
        )

        self.simulation_domain_engine_instance = SimulationDomain(electro_magnetic_pinn=self)
        self.pinn_architecture_instance = None
        self.training_manager_instance = None
        self.maxwell_pde_loss_instance = None
        self.interface_loss_instance = None
        self.collocation_sampler_instance = None
        self.visualizer_instance = None

    @property
    def physics_config(self):
        return self.simulation_domain_engine_instance.physics_config

    @property
    def L0(self):
        return self.simulation_domain_engine_instance.L0

    @property
    def H0(self):
        return self.simulation_domain_engine_instance.H0

    @property
    def nu0(self):
        return self.simulation_domain_engine_instance.nu0

    @property
    def A0(self):
        return self.simulation_domain_engine_instance.A0

    def update_electromagnetic_pinn(self):
        self._build_system()

    def _build_system(self):
        return _build_system(self)

    def evaluate_fields(self, points_tensor, return_numpy=False):
        return evaluate_fields(self, points_tensor, return_numpy=return_numpy)

    def evaluate_permeability_l2_error(self, points_per_domain=None):
        if self.training_manager_instance is None:
            self._build_system()
        return self.training_manager_instance.fpi_tracker.evaluate_against_bh_reference(
            points_per_domain=points_per_domain
        )

    def plot_fields(self, resolution=180, save_path=None, show=False, figsize=(12, 10)):
        return plot_fields(self, resolution=resolution, save_path=save_path, show=show, figsize=figsize)

    def execute_training_process(self):
        return execute_training_process(self)

    def save_checkpoint(self, filepath=None):
        return save_checkpoint(self, filepath=filepath)

    def load_checkpoint(self, filepath=None):
        return load_checkpoint(self, filepath=filepath)

    @classmethod
    def from_checkpoint(cls, filepath=None):
        instance = cls()
        return instance.load_checkpoint(filepath=filepath)

    def visualize_collocation_sampling(self, domains_data=None, save_path=None, show=True):
        if domains_data is None:
            if self.collocation_sampler_instance is None:
                from physics_domain.collocation_sampler import CollocationSampler
                self.collocation_sampler_instance = CollocationSampler(
                    electro_magnetic_pinn=self,
                    device=getattr(self, 'computation_device', torch.device('cuda'))
                )
            domains_data = self.collocation_sampler_instance.generate_all_domain_points()

        from visualization.plot_collocation_sampling import plot_collocation_sampling
        return plot_collocation_sampling(domains_data=domains_data, save_path=save_path, show=show)

    def visualize_corner_damping(self, domains_data=None, resolution=200, save_path=None, show=True):
        from visualization.plot_corner_damping import plot_corner_damping
        return plot_corner_damping(
            pinn_instance=self,
            domains_data=domains_data,
            resolution=resolution,
            save_path=save_path,
            show=show
        )

    def display_training_points_count(self, domains_data=None):
        if self.collocation_sampler_instance is None:
            from physics_domain.collocation_sampler import CollocationSampler
            self.collocation_sampler_instance = CollocationSampler(
                electro_magnetic_pinn=self,
                device=getattr(self, 'computation_device', torch.device('cuda'))
            )
        return self.collocation_sampler_instance.get_training_points_count(domains_data=domains_data)
