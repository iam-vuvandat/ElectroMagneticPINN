import math
from typing import List, Tuple, Dict, Any, Optional
from types import SimpleNamespace
import torch

from simulation_domain_engine.boundary.boundary import Boundary
from simulation_domain_engine.material_domain.material_domain import MaterialDomain
from simulation_domain_engine.material_library.material_data import MaterialData
from simulation_domain_engine.global_signed_distance_field import compute_global_signed_distance_field
from simulation_domain_engine.global_physical_properties_evaluation import (
    evaluate_global_physical_properties,
    VACUUM_RELUCTIVITY
)

from simulation_domain_engine import set_boundary as _set_boundary_fn
from simulation_domain_engine import validate_non_overlapping_domains as _validate_domains_fn
from simulation_domain_engine import add_material_domain_method as _add_material_domain_fn
from simulation_domain_engine import create_material_domain as _create_material_domain_fn
from simulation_domain_engine import build_background_domain as _build_bg_domain_fn
from simulation_domain_engine import get_domain_count as _get_domain_count_fn
from simulation_domain_engine import display_methods as _display_methods_module


class SimulationDomain:

    def __init__(
        self,
        electro_magnetic_pinn: Optional[Any] = None,
        x_boundaries_tuple: Tuple[float, float] = (-0.05, 0.05),
        y_boundaries_tuple: Tuple[float, float] = (-0.05, 0.05)
    ) -> None:
        self.electro_magnetic_pinn = electro_magnetic_pinn
        self.material_data = MaterialData()

        self.physics_config = SimpleNamespace(
            scale_L0=0.1,
            scale_H0=800000.0,
            scale_nu0=VACUUM_RELUCTIVITY,
            allow_overlapping_domains=False,
            auto_domain_scales=True,
            auto_domain_coord_centering=True
        )

        self.boundary = Boundary(simulation_domain=self)
        self.boundary.geometry_config.x_boundaries_tuple = x_boundaries_tuple
        self.boundary.geometry_config.y_boundaries_tuple = y_boundaries_tuple
        self.boundary.build_boundary()

        self.domains_list: List[MaterialDomain] = []
        self.background_domain: Optional[MaterialDomain] = None

    @property
    def L0(self) -> float:
        return max(float(self.physics_config.scale_L0), 1e-12)

    @property
    def H0(self) -> float:
        return max(float(self.physics_config.scale_H0), 1e-12)

    @property
    def nu0(self) -> float:
        return max(float(self.physics_config.scale_nu0), 1e-12)

    @property
    def A0(self) -> float:
        return (self.H0 * self.L0) / self.nu0

    @property
    def B0(self) -> float:
        return self.H0 / self.nu0

    def clear_scale_cache(self) -> None:
        self.__dict__.pop('A0', None)
        self.__dict__.pop('B0', None)

    def _estimate_domain_source_fields(self, domain: MaterialDomain) -> Tuple[float, float]:
        if domain.outline_tensor is None:
            return 0.0, 0.0

        x_min = float(torch.min(domain.outline_tensor[:, 0]).item())
        x_max = float(torch.max(domain.outline_tensor[:, 0]).item())
        y_min = float(torch.min(domain.outline_tensor[:, 1]).item())
        y_max = float(torch.max(domain.outline_tensor[:, 1]).item())
        sample_pts = torch.tensor([
            domain.coord_center,
            (0.5 * (x_min + domain.coord_center[0]), domain.coord_center[1]),
            (0.5 * (x_max + domain.coord_center[0]), domain.coord_center[1]),
            (domain.coord_center[0], 0.5 * (y_min + domain.coord_center[1])),
            (domain.coord_center[0], 0.5 * (y_max + domain.coord_center[1]))
        ], dtype=torch.float32)

        jz_vals = domain.evaluate_current_density(sample_pts).abs()
        jz_char = float(torch.max(jz_vals).item())

        hx_vals, hy_vals = domain.evaluate_magnetization_vector(sample_pts)
        hc_mag = torch.sqrt(hx_vals ** 2 + hy_vals ** 2)
        hc_char = float(torch.max(hc_mag).item())

        return jz_char, hc_char

    def compute_domain_scales(self, verbose: bool = True) -> Dict[str, Dict[str, float]]:
        if not self.domains_list:
            return {}

        self.clear_scale_cache()
        auto_scales = bool(getattr(self.physics_config, 'auto_domain_scales', True))
        use_center_when_fixed = bool(getattr(self.physics_config, 'auto_domain_coord_centering', True))

        for dom in self.domains_list:
            if dom.outline_tensor is None:
                dom.build_domain()

        if not auto_scales:
            global_L0 = self.L0
            global_nu0 = self.nu0
            global_B0 = self.B0
            global_H0 = self.H0
            global_A0 = self.A0

            for dom in self.domains_list:
                x_min = float(torch.min(dom.outline_tensor[:, 0]).item())
                x_max = float(torch.max(dom.outline_tensor[:, 0]).item())
                y_min = float(torch.min(dom.outline_tensor[:, 1]).item())
                y_max = float(torch.max(dom.outline_tensor[:, 1]).item())
                cx = 0.5 * (x_min + x_max)
                cy = 0.5 * (y_min + y_max)

                dom.coord_center = (cx, cy) if use_center_when_fixed else (0.0, 0.0)
                dom._auto_L0 = global_L0
                dom._auto_nu0 = global_nu0
                dom._auto_B0 = global_B0
                dom._auto_H0 = global_H0
                dom._auto_A0 = global_A0
                dom.coord_scale = dom.L0

            mode_label = "Global Fixed Scales"
        else:
            for dom in self.domains_list:
                x_min = float(torch.min(dom.outline_tensor[:, 0]).item())
                x_max = float(torch.max(dom.outline_tensor[:, 0]).item())
                y_min = float(torch.min(dom.outline_tensor[:, 1]).item())
                y_max = float(torch.max(dom.outline_tensor[:, 1]).item())
                cx = 0.5 * (x_min + x_max)
                cy = 0.5 * (y_min + y_max)
                half_span = max(0.5 * (x_max - x_min), 0.5 * (y_max - y_min), 1e-9)

                dom.coord_center = (cx, cy)
                dom._auto_L0 = half_span
                dom.coord_scale = dom.L0

            active_sources = []
            for dom in self.domains_list:
                if getattr(dom, 'domain_name', '') == 'background':
                    continue
                jz_char, hc_char = self._estimate_domain_source_fields(dom)
                l_eff = min(dom.L0, math.sqrt(max(dom.section_area, 1e-12)))
                h_from_j = jz_char * l_eff
                h_src = max(h_from_j, hc_char)

                if h_src > 1e-9:
                    b_src = h_src / max(dom.nu0, 1e-12)
                    dom._auto_B0 = max(b_src, 1e-6)
                    dom._auto_H0 = dom.nu0 * dom.B0
                    dom._auto_A0 = dom.B0 * dom.L0
                    active_sources.append((dom, dom.H0, dom.B0, dom.L0))

            if not active_sources:
                fallback_b0 = max(self.B0, 1e-4)
                for dom in self.domains_list:
                    dom._auto_B0 = fallback_b0
                    dom._auto_H0 = dom.nu0 * dom.B0
                    dom._auto_A0 = dom.B0 * dom.L0
            else:
                for dom in self.domains_list:
                    is_bg = (getattr(dom, 'domain_name', '') == 'background')
                    jz_char, hc_char = self._estimate_domain_source_fields(dom)
                    if not is_bg and max(jz_char, hc_char) > 1e-9:
                        continue

                    cx, cy = dom.coord_center
                    d_x_min = float(torch.min(dom.outline_tensor[:, 0]).item())
                    d_x_max = float(torch.max(dom.outline_tensor[:, 0]).item())
                    d_y_min = float(torch.min(dom.outline_tensor[:, 1]).item())
                    d_y_max = float(torch.max(dom.outline_tensor[:, 1]).item())

                    h_incident = 0.0
                    b_ambient = 0.0
                    for src_dom, src_h0, src_b0, src_l0 in active_sources:
                        scx, scy = src_dom.coord_center
                        dist = math.hypot(cx - scx, cy - scy)
                        encloses_src = (d_x_min <= scx <= d_x_max) and (d_y_min <= scy <= d_y_max)

                        if is_bg:
                            geom_factor = min(1.0, src_l0 / max(dom.L0, 1e-12))
                        elif encloses_src:
                            geom_factor = min(1.0, src_l0 / max(0.5 * (dom.L0 + src_l0), 1e-12))
                        else:
                            geom_factor = min(1.0, (src_l0 + dom.L0) / max(dist, src_l0 + dom.L0, 1e-12))

                        h_incident = max(h_incident, src_h0 * geom_factor)
                        b_ambient = max(b_ambient, src_b0 * geom_factor)

                    if is_bg:
                        b_est = max(b_ambient, 1e-5)
                    else:
                        b_from_h = h_incident / max(dom.nu0, 1e-12)
                        b_est = max(b_from_h, b_ambient, 1e-5)
                        bh_data = getattr(dom.physics_config, 'bh_curve_data', None)
                        if bool(getattr(dom.physics_config, 'is_nonlinear', False)) and isinstance(bh_data, (list, tuple)) and len(bh_data) == 2:
                            b_sat = float(max(bh_data[0]))
                            b_est = min(b_est, 0.85 * b_sat)

                    dom._auto_B0 = b_est
                    dom._auto_H0 = dom.nu0 * dom.B0
                    dom._auto_A0 = dom.B0 * dom.L0

            mode_label = "Auto-Normalized"

        summary = {}
        if verbose:
            print(f"[*] Per-Domain Characteristic Physical Scales ({mode_label}):")
        for dom in self.domains_list:
            d_name = getattr(dom, 'domain_name', f'domain_{dom.domain_id}')
            summary[d_name] = {
                "center_x": dom.coord_center[0],
                "center_y": dom.coord_center[1],
                "L0": dom.L0,
                "A0": dom.A0,
                "B0": dom.B0,
                "H0": dom.H0,
                "nu0": dom.nu0
            }
            if verbose:
                print(
                    f"    - {d_name:<14} | center=({dom.coord_center[0]:+.4f}, {dom.coord_center[1]:+.4f}) "
                    f"| L0={dom.L0:.4e} | A0={dom.A0:.4e} | B0={dom.B0:.4e} | H0={dom.H0:.4e} | nu0={dom.nu0:.4e}"
                )
        return summary

    @property
    def x_boundaries_tuple(self) -> Tuple[float, float]:
        return self.boundary.geometry_config.x_boundaries_tuple

    @x_boundaries_tuple.setter
    def x_boundaries_tuple(self, bounds: Tuple[float, float]) -> None:
        self.boundary.geometry_config.x_boundaries_tuple = bounds
        self.boundary.build_boundary()

    @property
    def y_boundaries_tuple(self) -> Tuple[float, float]:
        return self.boundary.geometry_config.y_boundaries_tuple

    @y_boundaries_tuple.setter
    def y_boundaries_tuple(self, bounds: Tuple[float, float]) -> None:
        self.boundary.geometry_config.y_boundaries_tuple = bounds
        self.boundary.build_boundary()

    def set_boundary(self, boundary_object: Boundary) -> "SimulationDomain":
        return _set_boundary_fn.set_boundary(self, boundary_object)

    def validate_non_overlapping_domains(
        self,
        candidate_domain: Optional[MaterialDomain] = None,
        check_resolution: int = 80
    ) -> bool:
        return _validate_domains_fn.validate_non_overlapping_domains(
            self, candidate_domain=candidate_domain, check_resolution=check_resolution
        )

    def add_material_domain(self, domain_object: MaterialDomain) -> "SimulationDomain":
        return _add_material_domain_fn.add_material_domain(self, domain_object)

    def create_material_domain(
        self,
        domain_name: str,
        material_name: Optional[str] = None,
        outline: Optional[list] = None,
        coercive_direction: Optional[Tuple[float, float]] = None,
        holes: Optional[list] = None
    ) -> MaterialDomain:
        return _create_material_domain_fn.create_material_domain(
            self,
            domain_name=domain_name,
            material_name=material_name,
            outline=outline,
            coercive_direction=coercive_direction,
            holes=holes
        )

    def build_background_domain(
        self,
        domain_name: str = "background",
        training_config: Optional[Any] = None,
        network_config: Optional[Any] = None
    ) -> MaterialDomain:
        return _build_bg_domain_fn.build_background_domain(
            self,
            domain_name=domain_name,
            training_config=training_config,
            network_config=network_config
        )

    def get_domain_count(self) -> int:
        return _get_domain_count_fn.get_domain_count(self)

    def compute_global_signed_distance_field(self, points_tensor: torch.Tensor) -> torch.Tensor:
        return compute_global_signed_distance_field(self.domains_list, points_tensor)

    def evaluate_global_physical_properties(self, points_tensor: torch.Tensor) -> Dict[str, torch.Tensor]:
        return evaluate_global_physical_properties(self.domains_list, points_tensor)

    def plot_problem_definition(self, resolution: int = 100) -> None:
        _display_methods_module.plot_problem_definition(self, resolution=resolution)

    def display(
        self,
        x_boundaries_tuple: Optional[Tuple[float, float]] = None,
        y_boundaries_tuple: Optional[Tuple[float, float]] = None,
        resolution: int = 150
    ) -> None:
        _display_methods_module.display(
            self,
            x_boundaries_tuple=x_boundaries_tuple,
            y_boundaries_tuple=y_boundaries_tuple,
            resolution=resolution
        )