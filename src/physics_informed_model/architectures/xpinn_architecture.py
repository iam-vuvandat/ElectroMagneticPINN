import torch
import torch.nn as nn
import numpy as np
from types import SimpleNamespace

from .build_single_network import _build_single_network
from .initialize_weights import _initialize_weights
from .boundary_factor import boundary_factor
from .forward_network import forward_network, forward_nu_network
from .forward import forward


class XPINNArchitecture(nn.Module):
    _build_single_network = _build_single_network
    _initialize_weights = _initialize_weights
    boundary_factor = boundary_factor
    forward_network = forward_network
    forward_nu_network = forward_nu_network
    forward = forward

    def __init__(self, electro_magnetic_pinn, input_dim=2, output_dim=1, domain_scale=None):
        super().__init__()
        
        self.electro_magnetic_pinn = electro_magnetic_pinn
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        sim_domain.compute_domain_scales(verbose=True)
        self.domain_scale = domain_scale if domain_scale is not None else sim_domain.L0
        
        self.networks = nn.ModuleDict()
        self.nu_networks = nn.ModuleDict()
        
        self.domain_count = sim_domain.get_domain_count()
        domains_list = sim_domain.domains_list
        
        for domain in domains_list:
            if getattr(domain, 'domain_name', '') == 'background':
                net_key = 'background'
            else:
                net_key = f'domain_{domain.domain_id}'

            cx, cy = getattr(domain, 'coord_center', (0.0, 0.0))
            local_L0 = float(getattr(domain, 'L0', sim_domain.L0))
            local_A0 = float(getattr(domain, 'A0', sim_domain.A0))
            local_B0 = float(getattr(domain, 'B0', sim_domain.B0))
            local_H0 = float(getattr(domain, 'H0', sim_domain.H0))
            local_nu0 = float(getattr(domain, 'nu0', sim_domain.nu0))

            self.register_buffer(f'coord_center_{net_key}', torch.tensor([[cx, cy]], dtype=torch.float32))
            self.register_buffer(f'coord_scale_{net_key}', torch.tensor(local_L0, dtype=torch.float32))
            self.register_buffer(f'scale_L0_{net_key}', torch.tensor(local_L0, dtype=torch.float32))
            self.register_buffer(f'scale_A0_{net_key}', torch.tensor(local_A0, dtype=torch.float32))
            self.register_buffer(f'scale_B0_{net_key}', torch.tensor(local_B0, dtype=torch.float32))
            self.register_buffer(f'scale_H0_{net_key}', torch.tensor(local_H0, dtype=torch.float32))
            self.register_buffer(f'scale_nu0_{net_key}', torch.tensor(local_nu0, dtype=torch.float32))
                
            config = domain.network_config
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

    def refresh_domain_scale_buffers(self):
        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        sim_domain.compute_domain_scales(verbose=False)
        for domain in sim_domain.domains_list:
            net_key = 'background' if getattr(domain, 'domain_name', '') == 'background' else f'domain_{domain.domain_id}'
            cx, cy = getattr(domain, 'coord_center', (0.0, 0.0))
            center_buf = getattr(self, f'coord_center_{net_key}', None)
            if center_buf is not None:
                center_buf.copy_(torch.tensor([[cx, cy]], dtype=center_buf.dtype, device=center_buf.device))
            for buf_prefix, attr_name in (
                ('coord_scale_', 'L0'),
                ('scale_L0_', 'L0'),
                ('scale_A0_', 'A0'),
                ('scale_B0_', 'B0'),
                ('scale_H0_', 'H0'),
                ('scale_nu0_', 'nu0'),
            ):
                buf = getattr(self, f'{buf_prefix}{net_key}', None)
                if buf is not None:
                    buf.fill_(float(getattr(domain, attr_name)))

    def _initialize_nu_network_constant(self, domain, net_key):
        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        local_nu0 = float(getattr(domain, 'nu0', sim_domain.nu0))
        dummy_pts = torch.zeros((1, 2))
        nu_target_phys = domain.evaluate_reluctivity(dummy_pts, is_nonlinear=False).item()
        nu_target_star = max(nu_target_phys / max(local_nu0, 1e-12), 1e-6)
        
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