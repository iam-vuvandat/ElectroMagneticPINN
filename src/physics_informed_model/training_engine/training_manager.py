import time
import torch
import torch.optim as optim

from training_engine.resolve_domain_net_key import resolve_domain_net_key
from training_engine.pretrain_nu_networks import pretrain_nu_networks
from training_engine.fit_nu_network_step import fit_nu_network_step
from training_engine.compute_loss import compute_loss, materialize_loss_breakdown
from training_engine.train_adam import train_adam
from training_engine.fpi_convergence_tracker import FPIConvergenceTracker
from training_engine.adam_convergence_tracker import AdamConvergenceTracker


class TrainingManager:
    def __init__(self, electro_magnetic_pinn):
        self.electro_magnetic_pinn = electro_magnetic_pinn

        t_cfg = self.electro_magnetic_pinn.training_config

        self.base_learning_rate_adam = getattr(t_cfg, 'adam_learning_rate', 1e-3)
        self.target_loss_threshold = getattr(t_cfg, 'target_loss_threshold', 1e-5)

        model = self.electro_magnetic_pinn.pinn_architecture_instance

        self.optimizer_adam = optim.Adam(
            model.networks.parameters(),
            lr=self.base_learning_rate_adam,
            fused=True
        )

        fpi_eval_pts = int(getattr(t_cfg, 'fpi_eval_points_per_domain', 2000))
        self.fpi_tracker = FPIConvergenceTracker(
            electro_magnetic_pinn=self.electro_magnetic_pinn,
            points_per_domain=fpi_eval_pts
        )

        self.last_loss_breakdown = {}
        self.last_loss_tensors = {}
        self.last_nu_fit_metrics = {}
        self.completed_adam_epochs = 0
        self.global_step = 0
        self.current_fpi_step = 0

        self.enable_adam_l2_evaluation = bool(getattr(t_cfg, 'enable_adam_l2_evaluation', True))
        self.adam_tracker = None
        if self.enable_adam_l2_evaluation:
            self.adam_tracker = AdamConvergenceTracker(
                electro_magnetic_pinn=self.electro_magnetic_pinn,
                points_per_domain=int(getattr(t_cfg, 'adam_l2_eval_points_per_domain', 2000)),
                metric=str(getattr(t_cfg, 'adam_l2_metric', 'B')),
                tolerance=float(getattr(t_cfg, 'adam_l2_tolerance', 1e-3)),
                patience=int(getattr(t_cfg, 'adam_l2_patience', 1)),
                eval_initial_snapshot=bool(getattr(t_cfg, 'adam_l2_eval_initial_snapshot', False))
            )

    @property
    def model(self):
        return self.electro_magnetic_pinn.pinn_architecture_instance

    @property
    def pde_evaluator(self):
        return self.electro_magnetic_pinn.maxwell_pde_loss_instance

    @property
    def interface_evaluator(self):
        return self.electro_magnetic_pinn.interface_loss_instance

    @property
    def visualizer(self):
        return self.electro_magnetic_pinn.visualizer_instance

    @property
    def visualizer_update_interval(self):
        return self.electro_magnetic_pinn.visualization_config.update_interval

    def get_loss_breakdown(self):
        return materialize_loss_breakdown(self)

    def pretrain_nu_networks(self, domains_data, epochs=None, lr=None):
        return pretrain_nu_networks(self, domains_data, epochs=epochs, lr=lr)

    def fit_nu_network_step(self, domains_data, alpha_damping=None, epochs=None, lr=None):
        return fit_nu_network_step(self, domains_data, alpha_damping=alpha_damping, epochs=epochs, lr=lr)

    def compute_loss(self, domains_data, step=None, update_relobralo=False, is_resampling_step=False):
        return compute_loss(
            self,
            domains_data,
            step=step,
            update_relobralo=update_relobralo,
            is_resampling_step=is_resampling_step
        )

    def train_adam(
        self,
        epochs,
        domains_data,
        dynamic_resampling=False,
        resample_fn=None,
        resample_interval=100,
        lr_begin=None,
        lr_finish=None
    ):
        return train_adam(
            self,
            epochs,
            domains_data,
            dynamic_resampling=dynamic_resampling,
            resample_fn=resample_fn,
            resample_interval=resample_interval,
            lr_begin=lr_begin,
            lr_finish=lr_finish
        )
