import torch
import torch.nn as nn
import numpy as np


def _normalize_domain_coordinates(arch_instance, actual_key, target_domain, sim_domain, xy):
    center_buf = getattr(arch_instance, f'coord_center_{actual_key}', None)
    scale_buf = getattr(arch_instance, f'coord_scale_{actual_key}', None)
    if center_buf is not None and scale_buf is not None:
        if center_buf.device != xy.device:
            center_buf = center_buf.to(xy.device)
        if scale_buf.device != xy.device:
            scale_buf = scale_buf.to(xy.device)
        return (xy - center_buf) / torch.clamp(scale_buf, min=1e-12)

    cx, cy = getattr(target_domain, 'coord_center', (0.0, 0.0))
    local_l0 = float(getattr(target_domain, 'L0', sim_domain.L0))
    center_t = torch.tensor([[cx, cy]], dtype=xy.dtype, device=xy.device)
    return (xy - center_t) / max(local_l0, 1e-12)


def forward_network(self, network_key, xy):
    actual_key = network_key
    if actual_key not in self.networks:
        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        for domain in sim_domain.domains_list:
            d_name = getattr(domain, 'domain_name', '')
            d_id = getattr(domain, 'domain_id', None)
            if d_name == network_key or f"domain_{d_id}" == network_key:
                if f"domain_{d_id}" in self.networks:
                    actual_key = f"domain_{d_id}"
                    break
                elif d_name in self.networks:
                    actual_key = d_name
                    break

    if actual_key not in self.networks:
        raise ValueError(f"Lỗi: Không tìm thấy mạng con '{network_key}' trong XPINNArchitecture.")
        
    sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
    
    target_domain = None
    for domain in sim_domain.domains_list:
        if getattr(domain, 'domain_name', '') == actual_key or f"domain_{domain.domain_id}" == actual_key:
            target_domain = domain
            break
            
    if target_domain is None:
        raise ValueError(f"Lỗi: Không tìm thấy domain tương ứng với network_key '{actual_key}'.")

    xy_normalized = _normalize_domain_coordinates(self, actual_key, target_domain, sim_domain, xy)
    config = target_domain.network_config
    
    if config.fourier_features:
        B_matrix = getattr(self, f'B_matrix_{actual_key}', None)
        if B_matrix is not None:
            if B_matrix.device != xy.device:
                B_matrix = B_matrix.to(xy.device)
            projected = (2.0 * np.pi * xy_normalized) @ B_matrix.T
            x_input = torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)
        else:
            x_input = xy_normalized
    else:
        x_input = xy_normalized
        
    raw_output = self.networks[actual_key](x_input)
    
    if actual_key == 'background' or getattr(target_domain, 'domain_name', '') == 'background':
        boundary_obj = sim_domain.boundary
        enforce_method = getattr(boundary_obj.physics_config, 'enforce_method', 'hard_factor')
        local_A0 = float(getattr(target_domain, 'A0', sim_domain.A0))
        pot_val_star = float(getattr(boundary_obj.physics_config, 'potential_value', 0.0)) / max(local_A0, 1e-12)
        if enforce_method == 'hard_factor':
            A_z_star = raw_output * self.boundary_factor(xy) + pot_val_star
        else:
            A_z_star = raw_output
    else:
        A_z_star = raw_output
        
    return A_z_star


def forward_nu_network(self, network_key, xy):
    actual_key = network_key
    if actual_key not in self.nu_networks:
        sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
        for domain in sim_domain.domains_list:
            d_name = getattr(domain, 'domain_name', '')
            d_id = getattr(domain, 'domain_id', None)
            if d_name == network_key or f"domain_{d_id}" == network_key:
                if f"domain_{d_id}" in self.nu_networks:
                    actual_key = f"domain_{d_id}"
                    break
                elif d_name in self.nu_networks:
                    actual_key = d_name
                    break

    if actual_key not in self.nu_networks:
        return None

    sim_domain = self.electro_magnetic_pinn.simulation_domain_engine_instance
    
    target_domain = None
    for domain in sim_domain.domains_list:
        if getattr(domain, 'domain_name', '') == actual_key or f"domain_{domain.domain_id}" == actual_key:
            target_domain = domain
            break

    xy_normalized = _normalize_domain_coordinates(self, actual_key, target_domain, sim_domain, xy)
    nu_config = getattr(target_domain, 'nu_network_config', None) if target_domain else None

    if nu_config and getattr(nu_config, 'fourier_features', False):
        B_matrix_nu = getattr(self, f'B_matrix_nu_{actual_key}', None)
        if B_matrix_nu is not None:
            if B_matrix_nu.device != xy.device:
                B_matrix_nu = B_matrix_nu.to(xy.device)
            projected = (2.0 * np.pi * xy_normalized) @ B_matrix_nu.T
            x_input = torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)
        else:
            x_input = xy_normalized
    else:
        x_input = xy_normalized

    raw_nu = self.nu_networks[actual_key](x_input)
    nu_star = torch.nn.functional.softplus(raw_nu) + 1e-6
    return nu_star