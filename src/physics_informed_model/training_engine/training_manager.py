import time
import torch
import torch.optim as optim

from training_engine.resolve_domain_net_key import resolve_domain_net_key
from training_engine.pretrain_nu_networks import pretrain_nu_networks
from training_engine.fit_nu_network_step import fit_nu_network_step
from training_engine.compute_loss import compute_loss
from training_engine.train_adam import train_adam
from training_engine.train_lbfgs import train_lbfgs
from training_engine.relobralo_balancer import ReLoBRaLoBalancer
from training_engine.curriculum_scheduler import CurriculumWeightScheduler
from training_engine.fpi_convergence_tracker import FPIConvergenceTracker
from training_engine.interface_weight_balancer import InterfaceWeightBalancer
from training_engine.moo_gradient_solver import MOOGradientSolver


class TrainingManager:
    def __init__(self, electro_magnetic_pinn):
        self.electro_magnetic_pinn = electro_magnetic_pinn

        t_cfg = self.electro_magnetic_pinn.training_config

        self.enable_per_network_loss = bool(getattr(t_cfg, 'enable_per_network_loss', True))
        self.base_learning_rate_adam = getattr(t_cfg, 'adam_learning_rate', getattr(t_cfg, 'learning_rate_adam', 1e-3))
        self.adam_lr_scheduler = getattr(t_cfg, 'adam_lr_scheduler', 'linear')
        self.target_loss_threshold = getattr(t_cfg, 'target_loss_threshold', getattr(t_cfg, 'target_loss', 1e-5))
        self.lbfgs_learning_rate = getattr(t_cfg, 'lbfgs_learning_rate', 0.5)
        self.lbfgs_maximum_iterations = getattr(t_cfg, 'number_of_lbfgs_iterations', getattr(t_cfg, 'lbfgs_maximum_iterations', 1500))
        self.lbfgs_maximum_evaluations = getattr(t_cfg, 'lbfgs_maximum_evaluations', 2500)
        self.lbfgs_tolerance_gradient = getattr(t_cfg, 'lbfgs_tolerance_gradient', 1e-12)
        self.lbfgs_tolerance_change = getattr(t_cfg, 'lbfgs_tolerance_change', 1e-12)
        self.lbfgs_history_size = getattr(t_cfg, 'lbfgs_history_size', 50)

        model = self.electro_magnetic_pinn.pinn_architecture_instance
        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance

        domain_lr_map = {}
        for dom in sim_domain.domains_list:
            d_key = resolve_domain_net_key(dom, model)
            dom_lr = getattr(dom.training_config, 'adam_learning_rate', getattr(dom.training_config, 'learning_rate', None))
            if dom_lr is not None:
                domain_lr_map[d_key] = float(dom_lr)

        self.global_param_group_net_keys = []
        if self.enable_per_network_loss:
            self.optimizers_adam = {
                net_key: optim.Adam(
                    sub_net.parameters(),
                    lr=domain_lr_map.get(net_key, self.base_learning_rate_adam)
                )
                for net_key, sub_net in model.networks.items()
            }
        else:
            param_groups = []
            for net_key, sub_net in model.networks.items():
                params = list(sub_net.parameters())
                if params:
                    self.global_param_group_net_keys.append(net_key)
                    param_groups.append({
                        "params": params,
                        "lr": domain_lr_map.get(net_key, self.base_learning_rate_adam)
                    })
            if param_groups:
                self.optimizers_adam = {
                    "global": optim.Adam(param_groups, lr=self.base_learning_rate_adam)
                }
            else:
                self.optimizers_adam = {
                    "global": optim.Adam(model.networks.parameters(), lr=self.base_learning_rate_adam)
                }

        loss_mode_label = "Per-Network" if self.enable_per_network_loss else "Global"
        print(f"[*] Training loss mode: {loss_mode_label}")

        self.optimizer_lbfgs = optim.LBFGS(
            model.networks.parameters(),
            lr=self.lbfgs_learning_rate,
            max_iter=self.lbfgs_maximum_iterations,
            max_eval=self.lbfgs_maximum_evaluations,
            tolerance_grad=self.lbfgs_tolerance_gradient,
            tolerance_change=self.lbfgs_tolerance_change,
            history_size=self.lbfgs_history_size,
            line_search_fn="strong_wolfe"
        )

        boundary_obj = getattr(sim_domain, 'boundary', None)
        enforce_method = getattr(boundary_obj.physics_config, 'enforce_method', 'hard_factor') if boundary_obj else 'hard_factor'
        balancer_keys = ("loss_pde", "loss_a", "loss_bn", "loss_ht", "loss_bc") if enforce_method == 'soft_loss' else ("loss_pde", "loss_a", "loss_bn", "loss_ht")

        self.enable_moo = bool(getattr(t_cfg, 'enable_moo', False))
        self.moo_apply_to_warmup = bool(getattr(t_cfg, 'moo_apply_to_warmup', True))
        self.moo_apply_to_fpi = bool(getattr(t_cfg, 'moo_apply_to_fpi', True))
        self.moo_solver = None

        if self.enable_moo:
            self.moo_solver = MOOGradientSolver(
                method=str(getattr(t_cfg, 'moo_method', 'config')),
                eps=float(getattr(t_cfg, 'moo_eps', 1e-12)),
                rescale_magnitude=bool(getattr(t_cfg, 'moo_rescale_magnitude', True)),
                track_effective_weights=True,
                mgda_max_iters=int(getattr(t_cfg, 'moo_mgda_max_iters', 20)),
                min_component_weight=float(getattr(t_cfg, 'moo_min_component_weight', 1e-4))
            )
            print(f"[*] Multi-Objective Optimization (MOO) ENABLED: method='{self.moo_solver.method}' ({loss_mode_label})")

        self.enable_interface_balancing = False if self.enable_moo else bool(getattr(t_cfg, 'enable_interface_balancing', True))
        self.interface_balancer = None
        if self.enable_interface_balancing:
            self.interface_balancer = InterfaceWeightBalancer(
                ema_beta=float(getattr(t_cfg, 'interface_balance_ema_beta', 0.9)),
                update_interval=int(getattr(t_cfg, 'interface_balance_interval', 25)),
                min_weight=float(getattr(t_cfg, 'interface_balance_min_weight', 0.05)),
                max_weight=float(getattr(t_cfg, 'interface_balance_max_weight', 50.0))
            )

        self.enable_curriculum_weighting = False if self.enable_moo else bool(getattr(t_cfg, 'enable_curriculum_weighting', False))
        self.curriculum_scheduler = None
        if self.enable_curriculum_weighting:
            total_adam = int(getattr(t_cfg, 'number_of_adam_epochs', 0))
            warmup_ratio = float(getattr(t_cfg, 'linear_warmup_epochs_ratio', 0.3))
            warmup_epochs = int(total_adam * warmup_ratio) if getattr(t_cfg, 'enable_linear_warmup_stage', True) else 0
            self.curriculum_scheduler = CurriculumWeightScheduler(
                total_warmup_epochs=warmup_epochs,
                stage_order=getattr(t_cfg, 'curriculum_order', ("loss_ht", "loss_a", "loss_bn", "loss_pde")),
                steepness=float(getattr(t_cfg, 'curriculum_steepness', 15.0)),
                min_weights=getattr(t_cfg, 'curriculum_min_weights', None),
                max_weights=getattr(t_cfg, 'curriculum_max_weights', None)
            )

        self.enable_relobralo = False if self.enable_moo else bool(getattr(t_cfg, 'enable_relobralo', False))
        self.relobralo_balancers = {}
        if self.enable_relobralo:
            relobralo_flag_map = {
                "loss_pde": bool(getattr(t_cfg, 'relobralo_enable_pde', True)),
                "loss_bc": bool(getattr(t_cfg, 'relobralo_enable_bc', True)),
                "loss_a": bool(getattr(t_cfg, 'relobralo_enable_az', True)),
                "loss_ht": bool(getattr(t_cfg, 'relobralo_enable_ht', True)),
                "loss_bn": bool(getattr(t_cfg, 'relobralo_enable_bn', True)),
            }
            enabled_relobralo_keys = tuple(
                k for k in balancer_keys if relobralo_flag_map.get(k, True)
            )
            balancer_target_keys = list(model.networks.keys()) if self.enable_per_network_loss else ["global"]
            self.relobralo_balancers = {
                bal_key: ReLoBRaLoBalancer(
                    keys=balancer_keys,
                    enabled_keys=enabled_relobralo_keys,
                    alpha=float(getattr(t_cfg, 'relobralo_alpha', 0.999)),
                    temperature=float(getattr(t_cfg, 'relobralo_temperature', 0.1)),
                    rho=float(getattr(t_cfg, 'relobralo_rho', 0.999)),
                    anchor_step=int(getattr(t_cfg, 'relobralo_anchor_step', 200)),
                    use_log_loss=bool(getattr(t_cfg, 'relobralo_use_log_loss', False)),
                    log_ema_beta=float(getattr(t_cfg, 'relobralo_log_ema_beta', 0.99)),
                    min_weight=getattr(t_cfg, 'relobralo_min_weight', None),
                    max_weight=getattr(t_cfg, 'relobralo_max_weight', None)
                )
                for bal_key in balancer_target_keys
            }

        fpi_eval_pts = int(getattr(t_cfg, 'fpi_eval_points_per_domain', 2000))
        self.fpi_tracker = FPIConvergenceTracker(
            electro_magnetic_pinn=self.electro_magnetic_pinn,
            points_per_domain=fpi_eval_pts
        )

        self.last_loss_breakdown = {}
        self.last_nu_fit_metrics = {}
        self.completed_adam_epochs = 0
        self.global_step = 0
        self.current_fpi_step = 0

    def is_moo_active_for_current_stage(self):
        if not getattr(self, 'enable_moo', False) or getattr(self, 'moo_solver', None) is None:
            return False
        if int(getattr(self, 'current_fpi_step', 0)) == 0:
            return bool(getattr(self, 'moo_apply_to_warmup', True))
        return bool(getattr(self, 'moo_apply_to_fpi', True))

    @property
    def optimizer_adam(self):
        if self.optimizers_adam:
            return next(iter(self.optimizers_adam.values()))
        return None

    @property
    def relobralo_balancer(self):
        if self.relobralo_balancers:
            return next(iter(self.relobralo_balancers.values()))
        return None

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

    def pretrain_nu_networks(self, domains_data, epochs=None, lr=None):
        return pretrain_nu_networks(self, domains_data, epochs=epochs, lr=lr)

    def fit_nu_network_step(self, domains_data, alpha_damping=None, epochs=None, lr=None):
        return fit_nu_network_step(self, domains_data, alpha_damping=alpha_damping, epochs=epochs, lr=lr)

    def compute_loss(
        self,
        domains_data,
        update_relobralo=True,
        is_resampling_step=False,
        return_per_network=False,
        return_raw_components=False
    ):
        return compute_loss(
            self,
            domains_data,
            update_relobralo=update_relobralo,
            is_resampling_step=is_resampling_step,
            return_per_network=return_per_network,
            return_raw_components=return_raw_components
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

    def train_lbfgs(self, max_iterations, domains_data):
        return train_lbfgs(self, max_iterations, domains_data)