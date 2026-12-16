import math
import torch

TWO_PI = 2.0 * math.pi


def forward_network(self, network_key, xy):
    actual_key = self.key_alias_map.get(network_key, network_key)
    if actual_key not in self.networks:
        raise ValueError(f"Sub-network '{network_key}' was not found in XPINNArchitecture.")

    sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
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

    out = self.networks[actual_key](x_input)

    if actual_key == 'background':
        t_cfg = getattr(self.electro_magnetic_pinn, 'training_config', None)
        if getattr(t_cfg, 'enable_hard_outer_bc', False):
            x_min, x_max = sim_domain.x_boundaries_tuple
            y_min, y_max = sim_domain.y_boundaries_tuple
            inv_l0_sq = 1.0 / max(sim_domain.L0 * sim_domain.L0, 1e-24)
            dist_x = (xy[:, 0:1] - x_min) * (x_max - xy[:, 0:1]) * inv_l0_sq
            dist_y = (xy[:, 1:2] - y_min) * (y_max - xy[:, 1:2]) * inv_l0_sq
            boundary_obj = getattr(sim_domain, 'boundary', None)
            pot_phys = float(getattr(boundary_obj.physics_config, 'potential_value', 0.0)) if boundary_obj is not None else 0.0
            pot_star = pot_phys / max(sim_domain.A0, 1e-12)
            out = pot_star + (dist_x * dist_y) * out

    return out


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
