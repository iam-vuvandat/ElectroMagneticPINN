import math
import torch

TWO_PI = 2.0 * math.pi


def forward_network(self, network_key, xy):
    actual_key = self.key_alias_map.get(network_key, network_key)
    if actual_key not in self.networks:
        raise ValueError(f"Sub-network '{network_key}' was not found in XPINNArchitecture.")

    sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
    center_buf = getattr(self, f'coord_center_{actual_key}', None)
    scale_buf = getattr(self, f'coord_scale_{actual_key}', None)
    if center_buf is not None and scale_buf is not None:
        xy_normalized = (xy - center_buf) / scale_buf
    else:
        xy_normalized = xy / sim_domain.L0

    target_domain = self.domain_map.get(actual_key)

    if target_domain is None:
        raise ValueError(f"Domain corresponding to network key '{actual_key}' was not found.")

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
    center_nu_buf = getattr(self, f'coord_center_nu_{actual_key}', None)
    scale_nu_buf = getattr(self, f'coord_scale_nu_{actual_key}', None)
    if center_nu_buf is not None and scale_nu_buf is not None:
        xy_normalized = (xy - center_nu_buf) / scale_nu_buf
    else:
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
