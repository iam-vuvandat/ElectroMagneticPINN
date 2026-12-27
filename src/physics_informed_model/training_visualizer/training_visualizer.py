import os
import torch
import numpy as np

from training_engine.compute_loss import (
    SUBNETWORK_LOSS_KEYS,
    SUBNETWORK_RATIO_KEYS,
    build_subnetwork_label_map
)
from training_visualizer.save_frame import save_frame
from training_visualizer.generate_gif import generate_gif
from training_visualizer.generate_mp4 import generate_mp4
from training_visualizer.generate_animations import generate_animations


class TrainingVisualizer:
    def __init__(self, electro_magnetic_pinn=None, parent_pinn=None):
        self.electro_magnetic_pinn = electro_magnetic_pinn if electro_magnetic_pinn is not None else parent_pinn
        self.parent_pinn = self.electro_magnetic_pinn

        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        vis_cfg = self.electro_magnetic_pinn.visualization_config

        self.output_directory = vis_cfg.output_directory
        self.x_bounds = sim_domain.x_boundaries_tuple
        self.y_bounds = sim_domain.y_boundaries_tuple
        self.resolution = vis_cfg.resolution

        self.frame_paths = []
        self.loss_history = []
        self.epoch_history = []
        self.pde_loss_history = []
        self.az_loss_history = []
        self.bn_loss_history = []
        self.ht_loss_history = []
        self.bc_loss_history = []
        self.weighted_az_loss_history = []
        self.weighted_bn_loss_history = []
        self.weighted_ht_loss_history = []

        self.subnetwork_labels = []
        self.subnetwork_loss_history = {}
        self.subnetwork_grad_mean_history = {}
        self.subnetwork_norm_ratio_history = {}

        self.task_timing_keys = [
            "resample",
            "forward_pde",
            "forward_interface_bg",
            "forward_interface_shared",
            "forward_bc",
            "backward",
            "optim_step",
            "logging_vis",
        ]
        self.task_timing_steps = []
        self.task_timing_history = {k: [] for k in self.task_timing_keys}
        self.last_task_timings_ms = {}

        model = getattr(self.electro_magnetic_pinn, 'pinn_architecture_instance', None)
        for lbl in build_subnetwork_label_map(model).values():
            self._ensure_subnetwork_slot(lbl, pad_len=0)

        if not os.path.exists(self.output_directory):
            os.makedirs(self.output_directory)

        x_coords = np.linspace(self.x_bounds[0], self.x_bounds[1], self.resolution)
        y_coords = np.linspace(self.y_bounds[0], self.y_bounds[1], self.resolution)
        self.X_grid, self.Y_grid = np.meshgrid(x_coords, y_coords)
        self.eval_points_tensor = torch.tensor(
            np.column_stack((self.X_grid.ravel(), self.Y_grid.ravel())),
            dtype=torch.float32
        )

    def _ensure_subnetwork_slot(self, label, pad_len):
        if label not in self.subnetwork_labels:
            self.subnetwork_labels.append(label)
        if label not in self.subnetwork_loss_history:
            self.subnetwork_loss_history[label] = {
                mk: [1e-16] * pad_len for mk in SUBNETWORK_LOSS_KEYS
            }
        else:
            for mk in SUBNETWORK_LOSS_KEYS:
                if mk not in self.subnetwork_loss_history[label]:
                    self.subnetwork_loss_history[label][mk] = [1e-16] * pad_len
        if label not in self.subnetwork_grad_mean_history:
            self.subnetwork_grad_mean_history[label] = [1e-16] * pad_len
        if label not in self.subnetwork_norm_ratio_history:
            self.subnetwork_norm_ratio_history[label] = {
                rk: [1e-16] * pad_len for rk in SUBNETWORK_RATIO_KEYS
            }
        else:
            for rk in SUBNETWORK_RATIO_KEYS:
                if rk not in self.subnetwork_norm_ratio_history[label]:
                    self.subnetwork_norm_ratio_history[label][rk] = [1e-16] * pad_len

    def record_history(
        self,
        epoch,
        loss_value,
        loss_breakdown=None,
        subnetwork_loss_breakdown=None,
        subnetwork_grad_mean=None,
        subnetwork_norm_ratios=None,
        task_timings_ms=None
    ):
        tm = getattr(self.electro_magnetic_pinn, 'training_manager_instance', None)
        if loss_breakdown is None:
            loss_breakdown = getattr(tm, 'last_loss_breakdown', {}) if tm is not None else {}
        if loss_breakdown is None:
            loss_breakdown = {}
        if subnetwork_loss_breakdown is None and tm is not None:
            subnetwork_loss_breakdown = getattr(tm, 'last_subnetwork_loss_breakdown', {})
        if subnetwork_loss_breakdown is None:
            subnetwork_loss_breakdown = {}
        if subnetwork_grad_mean is None and tm is not None:
            subnetwork_grad_mean = getattr(tm, 'last_subnetwork_grad_mean', {})
        if subnetwork_grad_mean is None:
            subnetwork_grad_mean = {}
        if subnetwork_norm_ratios is None and tm is not None:
            subnetwork_norm_ratios = getattr(tm, 'last_subnetwork_norm_ratios', {})
        if subnetwork_norm_ratios is None:
            subnetwork_norm_ratios = {}

        prev_len = len(self.epoch_history)

        self.loss_history.append(max(float(loss_value), 1e-16))
        self.epoch_history.append(int(epoch))

        pde_val = max(float(loss_breakdown.get('pde_loss', loss_value)), 1e-16)
        az_val = max(float(loss_breakdown.get('interface_Az', 1e-16)), 1e-16)
        bn_val = max(float(loss_breakdown.get('interface_Bn', 1e-16)), 1e-16)
        ht_val = max(float(loss_breakdown.get('interface_Ht', 1e-16)), 1e-16)
        bc_val = max(float(loss_breakdown.get('boundary_loss', 1e-16)), 1e-16)
        w_az_val = max(float(loss_breakdown.get('weighted_az', az_val)), 1e-16)
        w_bn_val = max(float(loss_breakdown.get('weighted_bn', bn_val)), 1e-16)
        w_ht_val = max(float(loss_breakdown.get('weighted_ht', ht_val)), 1e-16)

        self.pde_loss_history.append(pde_val)
        self.az_loss_history.append(az_val)
        self.bn_loss_history.append(bn_val)
        self.ht_loss_history.append(ht_val)
        self.bc_loss_history.append(bc_val)
        self.weighted_az_loss_history.append(w_az_val)
        self.weighted_bn_loss_history.append(w_bn_val)
        self.weighted_ht_loss_history.append(w_ht_val)

        model = getattr(self.electro_magnetic_pinn, 'pinn_architecture_instance', None)
        for lbl in build_subnetwork_label_map(model).values():
            self._ensure_subnetwork_slot(lbl, pad_len=prev_len)
        for lbl in subnetwork_loss_breakdown.keys():
            self._ensure_subnetwork_slot(lbl, pad_len=prev_len)
        for lbl in subnetwork_grad_mean.keys():
            self._ensure_subnetwork_slot(lbl, pad_len=prev_len)
        for lbl in subnetwork_norm_ratios.keys():
            self._ensure_subnetwork_slot(lbl, pad_len=prev_len)

        for lbl in self.subnetwork_labels:
            s_entry = subnetwork_loss_breakdown.get(lbl, {})
            hist_entry = self.subnetwork_loss_history[lbl]
            for mk in SUBNETWORK_LOSS_KEYS:
                hist_entry[mk].append(max(float(s_entry.get(mk, 1e-16)), 1e-16))
            gm_val = max(float(subnetwork_grad_mean.get(lbl, 1e-16)), 1e-16)
            self.subnetwork_grad_mean_history[lbl].append(gm_val)

            r_entry = subnetwork_norm_ratios.get(lbl, {})
            r_hist = self.subnetwork_norm_ratio_history[lbl]
            for rk in SUBNETWORK_RATIO_KEYS:
                r_hist[rk].append(max(float(r_entry.get(rk, 1e-16)), 1e-16))

        if isinstance(task_timings_ms, dict) and task_timings_ms:
            self.last_task_timings_ms = {
                k: float(task_timings_ms.get(k, 0.0)) for k in self.task_timing_keys
            }
            self.task_timing_steps.append(int(epoch))
            for k in self.task_timing_keys:
                self.task_timing_history[k].append(self.last_task_timings_ms[k])

    def save_frame(
        self,
        epoch,
        loss_value,
        domains_data,
        loss_breakdown=None,
        fpi_step=None,
        subnetwork_loss_breakdown=None,
        subnetwork_grad_mean=None,
        subnetwork_norm_ratios=None
    ):
        return save_frame(
            self,
            epoch,
            loss_value,
            domains_data,
            loss_breakdown=loss_breakdown,
            fpi_step=fpi_step,
            subnetwork_loss_breakdown=subnetwork_loss_breakdown,
            subnetwork_grad_mean=subnetwork_grad_mean,
            subnetwork_norm_ratios=subnetwork_norm_ratios
        )

    def generate_gif(self):
        return generate_gif(self)

    def generate_mp4(self):
        return generate_mp4(self)

    def generate_animations(self):
        return generate_animations(self)
