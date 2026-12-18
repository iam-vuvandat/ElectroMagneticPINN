import math
import torch

TWO_PI = 2.0 * math.pi


def _normalize_coordinates(arch_instance, sim_domain, xy):
    pinn = getattr(arch_instance, 'electro_magnetic_pinn', None)
    t_cfg = getattr(pinn, 'training_config', None) if pinn is not None else None
    use_centering = bool(getattr(t_cfg, 'center_network_inputs', True))

    if not use_centering:
        return xy / sim_domain.L0

    if hasattr(sim_domain, 'xy_center'):
        center_tuple = sim_domain.xy_center
    else:
        xb = sim_domain.x_boundaries_tuple
        yb = sim_domain.y_boundaries_tuple
        center_tuple = (0.5 * (float(xb[0]) + float(xb[1])), 0.5 * (float(yb[0]) + float(yb[1])))

    cached_tuple = getattr(arch_instance, '_cached_xy_center_tuple', None)
    center_tensor = getattr(arch_instance, '_cached_xy_center_tensor', None)
    if (
        center_tensor is None
        or cached_tuple != center_tuple
        or center_tensor.device != xy.device
        or center_tensor.dtype != xy.dtype
    ):
        center_tensor = torch.tensor(
            [[center_tuple[0], center_tuple[1]]],
            dtype=xy.dtype,
            device=xy.device
        )
        arch_instance._cached_xy_center_tuple = center_tuple
        arch_instance._cached_xy_center_tensor = center_tensor

    return (xy - center_tensor) / sim_domain.L0


def forward_network(self, network_key, xy):
    actual_key = self.key_alias_map.get(network_key, network_key)
    if actual_key not in self.networks:
        raise ValueError(f"Sub-network '{network_key}' was not found in XPINNArchitecture.")

    sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
    xy_normalized = _normalize_coordinates(self, sim_domain, xy)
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
    xy_normalized = _normalize_coordinates(self, sim_domain, xy)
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
