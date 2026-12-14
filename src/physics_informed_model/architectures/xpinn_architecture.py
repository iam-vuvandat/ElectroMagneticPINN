import torch
import torch.nn as nn
import numpy as np
from types import SimpleNamespace

from .build_single_network import _build_single_network
from .initialize_weights import _initialize_weights
from .forward_network import forward_network, forward_nu_network
from .forward import forward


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

        max_mapping_size = 0
        for domain in domains_list:
            cfg = domain.network_config
            if getattr(cfg, 'fourier_features', False):
                max_mapping_size = max(max_mapping_size, int(getattr(cfg, 'fourier_mapping_size', 128)))

        if max_mapping_size > 0:
            shared_base = torch.randn((max_mapping_size, self.input_dim))
            self.register_buffer('_shared_fourier_base', shared_base)
        else:
            self._shared_fourier_base = None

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
            if config.fourier_features:
                m_size = int(config.fourier_mapping_size)
                actual_input_dim = m_size * 2
                B_mat = self._shared_fourier_base[:m_size].clone() * float(config.fourier_sigma)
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
