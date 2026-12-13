import math
import torch

TWO_PI = 2.0 * math.pi


def forward_network(self, network_key, xy):
    actual_key = self.key_alias_map.get(network_key, network_key)
    if actual_key not in self.networks:
        raise ValueError(f"Error: Sub-network '{network_key}' not found in XPINNArchitecture.")

    sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
    xy_normalized = xy / sim_domain.L0
    target_domain = self.domain_map.get(actual_key)

    if target_domain is None:
        raise ValueError(f"Error: Domain corresponding to network_key '{actual_key}' not found.")

    config = target_domain.network_config

    if config.fourier_features:
        B_matrix = getattr(self, f'B_matrix_{actual_key}', None)
        if B_matrix is not None:
            projected = (TWO_PI * xy_normalized) @ B_matrix.T
            x_input = torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)
        else:
            x_input = xy_normalized
    else:
        x_input = xy_normalized

    return self.networks[actual_key](x_input)


def forward_nu_network(self, network_key, xy):
    actual_key = self.key_alias_map.get(network_key, network_key)
    if actual_key not in self.nu_networks:
        return None

    sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
    xy_normalized = xy / sim_domain.L0
    target_domain = self.domain_map.get(actual_key)
    nu_config = getattr(target_domain, 'nu_network_config', None) if target_domain else None

    if nu_config and getattr(nu_config, 'fourier_features', False):
        B_matrix_nu = getattr(self, f'B_matrix_nu_{actual_key}', None)
        if B_matrix_nu is not None:
            projected = (TWO_PI * xy_normalized) @ B_matrix_nu.T
            x_input = torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)
        else:
            x_input = xy_normalized
    else:
        x_input = xy_normalized

    raw_nu = self.nu_networks[actual_key](x_input)
    nu_star = torch.nn.functional.softplus(raw_nu) + 1e-6
    return nu_star
