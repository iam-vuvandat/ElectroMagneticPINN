import torch.optim as optim

from training_engine.pretrain_nu_networks import pretrain_nu_networks
from training_engine.fit_nu_network_step import fit_nu_network_step
from training_engine.compute_loss import (
    compute_loss,
    materialize_loss_breakdown,
    materialize_domain_az_breakdown,
    materialize_subnetwork_loss_breakdown,
    materialize_subnetwork_norm_ratios
)
from training_engine.train_adam import train_adam
from training_engine.fpi_convergence_tracker import FPIConvergenceTracker


class TrainingManager:
    def __init__(self, electro_magnetic_pinn):
        self.electro_magnetic_pinn = electro_magnetic_pinn

        t_cfg = self.electro_magnetic_pinn.training_config

        self.base_learning_rate_adam = getattr(t_cfg, 'adam_learning_rate', 1e-3)
        self.target_loss_threshold = getattr(t_cfg, 'target_loss_threshold', 1e-5)

        model = self.electro_magnetic_pinn.pinn_architecture_instance

        self.optimizers_adam = {
            nk: optim.Adam(sub_net.parameters(), lr=self.base_learning_rate_adam, fused=True)
            for nk, sub_net in model.networks.items()
        }
        self.optimizer_adam = None

        fpi_eval_pts = int(getattr(t_cfg, 'fpi_eval_points_per_domain', 2000))
        self.fpi_tracker = FPIConvergenceTracker(
            electro_magnetic_pinn=self.electro_magnetic_pinn,
            points_per_domain=fpi_eval_pts
        )

        self.last_loss_breakdown = {}
        self.last_loss_tensors = {}
        self.last_domain_az_tensors = {}
        self.last_domain_az_breakdown = {}
        self.last_subnetwork_loss_tensors = {}
        self.last_subnetwork_loss_breakdown = {}
        self.last_subnetwork_norm_ratio_tensors = {}
        self.last_subnetwork_norm_ratios = {}
        self.last_subnetwork_grad_mean = {}
        self.last_nu_fit_metrics = {}
        self.completed_adam_epochs = 0
        self.global_step = 0
        self.current_fpi_step = 0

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

    def get_domain_az_breakdown(self):
        return materialize_domain_az_breakdown(self)

    def get_subnetwork_loss_breakdown(self):
        return materialize_subnetwork_loss_breakdown(self)

    def get_subnetwork_norm_ratios(self):
        return materialize_subnetwork_norm_ratios(self)

    def get_subnetwork_grad_mean(self):
        return dict(getattr(self, 'last_subnetwork_grad_mean', {}))

    def pretrain_nu_networks(self, domains_data, epochs=None, lr=None):
        return pretrain_nu_networks(self, domains_data, epochs=epochs, lr=lr)

    def fit_nu_network_step(self, domains_data, alpha_damping=None, epochs=None, lr=None):
        return fit_nu_network_step(self, domains_data, alpha_damping=alpha_damping, epochs=epochs, lr=lr)

    def compute_loss(self, domains_data):
        return compute_loss(self, domains_data)

    def train_adam(
        self,
        epochs,
        domains_data,
        dynamic_resampling=False,
        resample_fn=None,
        resample_interval=100,
        lr_begin=None,
        lr_finish=None,
        lr_scheduler_type=None
    ):
        return train_adam(
            self,
            epochs,
            domains_data,
            dynamic_resampling=dynamic_resampling,
            resample_fn=resample_fn,
            resample_interval=resample_interval,
            lr_begin=lr_begin,
            lr_finish=lr_finish,
            lr_scheduler_type=lr_scheduler_type
        )
