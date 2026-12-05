import torch
from simulation_domain_engine.global_physical_properties_evaluation import VACUUM_RELUCTIVITY


def _compute_polygon_edges(poly_tensor, outward=True):
    starts = poly_tensor
    ends = torch.roll(poly_tensor, shifts=-1, dims=0)
    edge_vecs = ends - starts
    edge_lens = torch.sqrt(torch.sum(edge_vecs ** 2, dim=1, keepdim=True) + 1e-12)

    signed_area = 0.5 * torch.sum(starts[:, 0] * ends[:, 1] - ends[:, 0] * starts[:, 1])
    orient = 1.0 if signed_area.item() >= 0.0 else -1.0
    if not outward:
        orient = -orient

    unit_tangents = orient * (edge_vecs / edge_lens)
    unit_normals = torch.cat([unit_tangents[:, 1:2], -unit_tangents[:, 0:1]], dim=1)
    return starts, edge_vecs, edge_lens, unit_tangents, unit_normals


def _estimate_domain_characteristic_nu0(domain):
    is_nonlinear = bool(getattr(domain.physics_config, 'is_nonlinear', False))
    bh_data = getattr(domain.physics_config, 'bh_curve_data', None)
    if is_nonlinear and isinstance(bh_data, (list, tuple)) and len(bh_data) == 2 and len(bh_data[0]) >= 2:
        b_list = [float(b) for b in bh_data[0]]
        b_max_curve = max(b_list)
        b_ref = min(max(0.55 * b_max_curve, 0.8), 1.5)
        b_ref = min(max(b_ref, b_list[1]), b_max_curve)
        b_tensor = torch.tensor([[b_ref]], dtype=torch.float32)
        nu_ref = domain.evaluate_reluctivity(b_tensor, B_magnitude_tensor=b_tensor, is_nonlinear=True).item()
        if nu_ref > 1e-12:
            return float(nu_ref)

    mu_r = float(getattr(domain.physics_config, 'relative_permeability', 1.0))
    return float(VACUUM_RELUCTIVITY / max(mu_r, 1e-6))


def build_domain(self):
    if self.geometry_config.outline is not None:
        if len(self.geometry_config.outline) < 3:
            raise ValueError(f"Error: Outline of domain '{self.domain_name}' must have at least 3 vertices.")
        
        self.outline_tensor = torch.tensor(self.geometry_config.outline, dtype=torch.float32)

        x_min = float(torch.min(self.outline_tensor[:, 0]).item())
        x_max = float(torch.max(self.outline_tensor[:, 0]).item())
        y_min = float(torch.min(self.outline_tensor[:, 1]).item())
        y_max = float(torch.max(self.outline_tensor[:, 1]).item())

        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * (y_min + y_max)
        half_span = max(0.5 * (x_max - x_min), 0.5 * (y_max - y_min), 1e-9)

        sim_domain = getattr(self, 'simulation_domain', None)
        auto_scales = bool(getattr(sim_domain.physics_config, 'auto_domain_scales', True)) if sim_domain is not None else True
        use_center_when_fixed = bool(getattr(sim_domain.physics_config, 'auto_domain_coord_centering', True)) if sim_domain is not None else True

        if auto_scales:
            self.coord_center = (cx, cy)
            self._auto_L0 = half_span
        else:
            self.coord_center = (cx, cy) if use_center_when_fixed else (0.0, 0.0)
            self._auto_L0 = float(sim_domain.L0) if sim_domain is not None else half_span

        self.coord_scale = self.L0

        self.hole_tensors = []
        holes_cfg = getattr(self.geometry_config, 'holes', None)
        if holes_cfg:
            for idx, hole_outline in enumerate(holes_cfg):
                if hole_outline is None or len(hole_outline) < 3:
                    raise ValueError(f"Error: Hole #{idx} of domain '{self.domain_name}' must have at least 3 vertices.")
                self.hole_tensors.append(torch.tensor(hole_outline, dtype=torch.float32))

        if self.hole_tensors:
            self.all_vertices_tensor = torch.cat([self.outline_tensor] + self.hole_tensors, dim=0)
        else:
            self.all_vertices_tensor = self.outline_tensor

        self._compute_section_area()
        if self.section_area <= 1e-12:
            raise ValueError(f"Error: Net area of domain '{self.domain_name}' is zero or degenerate.")
        self._compute_current_density()

        starts_list = []
        vecs_list = []
        lens_list = []
        tangents_list = []
        normals_list = []

        s_out, v_out, l_out, t_out, n_out = _compute_polygon_edges(self.outline_tensor, outward=True)
        starts_list.append(s_out)
        vecs_list.append(v_out)
        lens_list.append(l_out)
        tangents_list.append(t_out)
        normals_list.append(n_out)

        for hole_tensor in self.hole_tensors:
            s_h, v_h, l_h, t_h, n_h = _compute_polygon_edges(hole_tensor, outward=False)
            starts_list.append(s_h)
            vecs_list.append(v_h)
            lens_list.append(l_h)
            tangents_list.append(t_h)
            normals_list.append(n_h)

        self.precomputed_edge_starts = torch.cat(starts_list, dim=0)
        self.precomputed_edge_vecs = torch.cat(vecs_list, dim=0)
        self.precomputed_edge_lens = torch.cat(lens_list, dim=0)
        self.precomputed_unit_tangents = torch.cat(tangents_list, dim=0)
        self.precomputed_unit_normals = torch.cat(normals_list, dim=0)

        coercive_cfg = self.physics_config.coercive
        if isinstance(coercive_cfg, (list, tuple)) and len(coercive_cfg) == 2:
            self.coercive_magnitude = float((coercive_cfg[0]**2 + coercive_cfg[1]**2) ** 0.5)
    else:
        raise ValueError(f"Error: Domain '{self.domain_name}' has no outline in geometry_config.")
        
    if self.physics_config.bh_curve_data is None:
        self._compute_constant_bh_curve()

    sim_domain = getattr(self, 'simulation_domain', None)
    auto_scales = bool(getattr(sim_domain.physics_config, 'auto_domain_scales', True)) if sim_domain is not None else True

    if auto_scales:
        self._auto_nu0 = _estimate_domain_characteristic_nu0(self)
    elif sim_domain is not None:
        self._auto_nu0 = float(sim_domain.nu0)
        self._auto_B0 = float(sim_domain.B0)
        self._auto_H0 = float(sim_domain.H0)
        self._auto_A0 = float(sim_domain.A0)
    else:
        self._auto_nu0 = _estimate_domain_characteristic_nu0(self)

    return self