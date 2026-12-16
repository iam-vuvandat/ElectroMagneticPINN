import torch
import torch.nn as nn
import numpy as np
from types import SimpleNamespace

from .build_single_network import _build_single_network
from .initialize_weights import _initialize_weights
from .forward_network import forward_network, forward_nu_network
from .forward import forward


def _resolve_length_scale_params(sim_domain, domain, net_cfg):
    p_cfg = getattr(sim_domain, 'physics_config', None)
    global_flag = bool(getattr(p_cfg, 'auto_scale_length', False))
    local_flag = getattr(net_cfg, 'auto_scale_length', None) if net_cfg is not None else None
    use_local = global_flag if local_flag is None else bool(local_flag)

    if not use_local:
        return False, None, None

    global_aniso = bool(getattr(p_cfg, 'auto_scale_length_anisotropic', True))
    local_aniso = getattr(net_cfg, 'auto_scale_length_anisotropic', None) if net_cfg is not None else None
    use_aniso = global_aniso if local_aniso is None else bool(local_aniso)

    outline = getattr(getattr(domain, 'geometry_config', None), 'outline', None)
    if outline is not None and len(outline) >= 3:
        arr = np.asarray(outline, dtype=np.float64)
        x_min, x_max = float(np.min(arr[:, 0])), float(np.max(arr[:, 0]))
        y_min, y_max = float(np.min(arr[:, 1])), float(np.max(arr[:, 1]))
    else:
        x_min, x_max = sim_domain.x_boundaries_tuple
        y_min, y_max = sim_domain.y_boundaries_tuple

    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    hx = max(0.5 * (x_max - x_min), 1e-12)
    hy = max(0.5 * (y_max - y_min), 1e-12)

    if use_aniso:
        sx, sy = hx, hy
    else:
        s_iso = max(hx, hy)
        sx, sy = s_iso, s_iso

    center_tensor = torch.tensor([[cx, cy]], dtype=torch.float32)
    scale_tensor = torch.tensor([[sx, sy]], dtype=torch.float32)
    return True, center_tensor, scale_tensor


class XPINNArchitecture(nn.Module):
    _build_single_network = _build_single_network
    _initialize_weights = _initialize_weights
    forward_network = forward_network
    forward_nu_network = forward_nu_network
    forward = forward

    def __init__(self, electro_magnetic_pinn, input_dim=2, output_dim=1, domain_scale=None):
        super().__init__()

        self.electro_magnetic_pinn = electro_magnetic_pinn
        self.input_dim = input_dim
        self.output_dim = output_dim

        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        self.domain_scale = domain_scale if domain_scale is not None else sim_domain.L0

        self.networks = nn.ModuleDict()
        self.nu_networks = nn.ModuleDict()
        self.domain_map = {}
        self.key_alias_map = {}

        self.domain_count = sim_domain.get_domain_count()
        domains_list = sim_domain.domains_list

        for domain in domains_list:
            d_name = getattr(domain, 'domain_name', '')
            if d_name == 'background':
                net_key = 'background'
            else:
                net_key = f'domain_{domain.domain_id}'

            self.domain_map[net_key] = domain
            self.key_alias_map[net_key] = net_key
            if d_name:
                self.key_alias_map[d_name] = net_key
            if getattr(domain, 'domain_id', None) is not None:
                self.key_alias_map[f'domain_{domain.domain_id}'] = net_key

            config = domain.network_config
            use_local, center_t, scale_t = _resolve_length_scale_params(sim_domain, domain, config)
            if use_local:
                self.register_buffer(f'coord_center_{net_key}', center_t)
                self.register_buffer(f'coord_scale_{net_key}', scale_t)
                cx_v, cy_v = float(center_t[0, 0].item()), float(center_t[0, 1].item())
                sx_v, sy_v = float(scale_t[0, 0].item()), float(scale_t[0, 1].item())
                print(
                    f"Domain '{d_name or net_key}' ({net_key}): local coordinate normalization enabled "
                    f"(center = [{cx_v:.6g}, {cy_v:.6g}] m, scale = [{sx_v:.6g}, {sy_v:.6g}] m)."
                )

            if config.fourier_features:
                actual_input_dim = config.fourier_mapping_size * 2
                B_mat = torch.randn((config.fourier_mapping_size, self.input_dim)) * config.fourier_sigma
                self.register_buffer(f'B_matrix_{net_key}', B_mat)
            else:
                actual_input_dim = self.input_dim

            sub_net = self._build_single_network(actual_input_dim, config)
            self.networks[net_key] = sub_net

            is_nonlinear = bool(getattr(domain.physics_config, 'is_nonlinear', False))
            if net_key != 'background' and is_nonlinear:
                nu_config = getattr(domain, 'nu_network_config', SimpleNamespace(
                    hidden_layers=2, hidden_neurons=32, activation_function=nn.SiLU(), fourier_features=False
                ))

                use_local_nu, center_nu_t, scale_nu_t = _resolve_length_scale_params(sim_domain, domain, nu_config)
                if use_local_nu:
                    self.register_buffer(f'coord_center_nu_{net_key}', center_nu_t)
                    self.register_buffer(f'coord_scale_nu_{net_key}', scale_nu_t)

                if getattr(nu_config, 'fourier_features', False):
                    actual_nu_input_dim = nu_config.fourier_mapping_size * 2
                    B_mat_nu = torch.randn((nu_config.fourier_mapping_size, self.input_dim)) * nu_config.fourier_sigma
                    self.register_buffer(f'B_matrix_nu_{net_key}', B_mat_nu)
                else:
                    actual_nu_input_dim = self.input_dim

                nu_net = self._build_single_network(actual_nu_input_dim, nu_config)
                self.nu_networks[net_key] = nu_net

                self._initialize_nu_network_constant(domain, net_key)

        self._initialize_weights()

    def _initialize_nu_network_constant(self, domain, net_key):
        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        dummy_pts = torch.zeros((1, 2))
        nu_target_phys = domain.evaluate_reluctivity(dummy_pts, is_nonlinear=False).item()
        nu_target_star = max(nu_target_phys / sim_domain.nu0, 1e-6)

        if nu_target_star < 20.0:
            target_raw = np.log(max(np.expm1(nu_target_star), 1e-12))
        else:
            target_raw = nu_target_star

        net = self.nu_networks[net_key]
        for module in net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight, gain=0.50)
                nn.init.zeros_(module.bias)

        last_linear = [m for m in net if isinstance(m, nn.Linear)][-1]
        nn.init.constant_(last_linear.bias, target_raw)
