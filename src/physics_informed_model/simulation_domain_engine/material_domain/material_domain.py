from typing import Tuple, Union, List, Optional, Any
from types import SimpleNamespace
import torch
import torch.nn as nn

from simulation_domain_engine.material_domain.polygon_signed_distance_field import compute_polygon_signed_distance_field
from simulation_domain_engine.material_domain import assign_material as _assign_material_module
from simulation_domain_engine.material_domain import assign_coercive_direction as _assign_coercive_direction_module
from simulation_domain_engine.material_domain import build_domain as _build_domain_module
from simulation_domain_engine.material_domain import compute_constant_bh_curve as _compute_constant_bh_curve_module
from simulation_domain_engine.material_domain import compute_section_area as _compute_section_area_module
from simulation_domain_engine.material_domain import compute_current_density as _compute_current_density_module
from simulation_domain_engine.material_domain import evaluate_reluctivity as _evaluate_reluctivity_module
from simulation_domain_engine.material_domain import evaluate_magnetization_vector as _evaluate_magnetization_vector_module
from simulation_domain_engine.material_domain import evaluate_current_density as _evaluate_current_density_module
from simulation_domain_engine.global_physical_properties_evaluation import VACUUM_RELUCTIVITY


class MaterialDomain:

    def __init__(self, domain_name: str = "air_domain", simulation_domain: Optional[Any] = None) -> None:
        self.simulation_domain = simulation_domain
        self.domain_id: Optional[int] = None
        self.domain_name = domain_name
        
        self.geometry_config = SimpleNamespace(
            outline=None,
            holes=None
        )
        
        self.physics_config = SimpleNamespace(
            relative_permeability=1.0,
            coercive=[0.0, 0.0],
            current=0.0,
            bh_curve_data=None,
            is_nonlinear=False,
            scale_L0=None,
            scale_B0=None,
            scale_H0=None,
            scale_A0=None,
            scale_nu0=None
        )
        
        self.training_config = SimpleNamespace(
            pde_fading_beta=100.0,
            sampling_density_multiplier=1.0,
            number_of_interior_points=2000,
            number_of_surface_points=1200
        )
        
        self.network_config = SimpleNamespace(
            hidden_layers=4,
            hidden_neurons=64,
            activation_function=nn.SiLU(),
            fourier_features=True,
            fourier_sigma=1.2,
            fourier_mapping_size=128
        )

        self.nu_network_config = SimpleNamespace(
            hidden_layers=2,
            hidden_neurons=32,
            activation_function=nn.SiLU(),
            fourier_features=False,
            fourier_sigma=1.0,
            fourier_mapping_size=32
        )
        
        self.outline_tensor: Optional[torch.Tensor] = None
        self.hole_tensors: List[torch.Tensor] = []
        self.all_vertices_tensor: Optional[torch.Tensor] = None
        self.section_area: float = 0.0
        self.current_density: Union[float, Any] = 0.0
        self.coercive_magnitude: float = 0.0

        self.coord_center: Tuple[float, float] = (0.0, 0.0)
        self.coord_scale: float = 0.1
        self._auto_L0: float = 0.1
        self._auto_nu0: float = VACUUM_RELUCTIVITY
        self._auto_B0: float = 1.0
        self._auto_H0: float = VACUUM_RELUCTIVITY
        self._auto_A0: float = 0.1

        self.precomputed_edge_starts: Optional[torch.Tensor] = None
        self.precomputed_edge_vecs: Optional[torch.Tensor] = None
        self.precomputed_edge_lens: Optional[torch.Tensor] = None
        self.precomputed_unit_tangents: Optional[torch.Tensor] = None
        self.precomputed_unit_normals: Optional[torch.Tensor] = None

    @property
    def L0(self) -> float:
        val = getattr(self.physics_config, 'scale_L0', None)
        return float(val) if val is not None else float(self._auto_L0)

    @property
    def nu0(self) -> float:
        val = getattr(self.physics_config, 'scale_nu0', None)
        return float(val) if val is not None else float(self._auto_nu0)

    @property
    def B0(self) -> float:
        val = getattr(self.physics_config, 'scale_B0', None)
        if val is not None:
            return float(val)
        h_override = getattr(self.physics_config, 'scale_H0', None)
        if h_override is not None:
            return float(h_override) / max(self.nu0, 1e-12)
        a_override = getattr(self.physics_config, 'scale_A0', None)
        if a_override is not None:
            return float(a_override) / max(self.L0, 1e-12)
        return float(self._auto_B0)

    @property
    def H0(self) -> float:
        val = getattr(self.physics_config, 'scale_H0', None)
        return float(val) if val is not None else float(self.nu0 * self.B0)

    @property
    def A0(self) -> float:
        val = getattr(self.physics_config, 'scale_A0', None)
        return float(val) if val is not None else float(self.B0 * self.L0)

    def add_hole(self, hole: Union["MaterialDomain", list]) -> "MaterialDomain":
        if hasattr(hole, "geometry_config"):
            hole_outline = hole.geometry_config.outline
        else:
            hole_outline = hole

        if hole_outline is None or len(hole_outline) < 3:
            raise ValueError(f"Error: Hole outline for domain '{self.domain_name}' must have at least 3 vertices.")

        if self.geometry_config.holes is None:
            self.geometry_config.holes = []
        self.geometry_config.holes.append(hole_outline)

        if self.outline_tensor is not None:
            self.build_domain()
        return self

    def assign_material(self, material_name: str = "air") -> "MaterialDomain":
        return _assign_material_module.assign_material(self, material_name=material_name)

    def assign_coercive_direction(self, direction: Tuple[float, float] = (0, 1)) -> "MaterialDomain":
        return _assign_coercive_direction_module.assign_coercive_direction(self, direction=direction)

    def build_domain(self) -> "MaterialDomain":
        return _build_domain_module.build_domain(self)

    def update_material_domain(self) -> "MaterialDomain":
        return self.build_domain()

    def _compute_constant_bh_curve(self) -> Any:
        return _compute_constant_bh_curve_module.compute_constant_bh_curve(self)

    def _compute_section_area(self) -> float:
        return _compute_section_area_module.compute_section_area(self)

    def _compute_current_density(self) -> Union[float, Any]:
        return _compute_current_density_module.compute_current_density(self)

    def compute_signed_distance_field(self, points_tensor: torch.Tensor) -> torch.Tensor:
        if self.outline_tensor is None:
            raise RuntimeError(f"Domain '{self.domain_name}' has not called build_domain().")
        sdf_outer = compute_polygon_signed_distance_field(self.outline_tensor, points_tensor)
        if not self.hole_tensors:
            return sdf_outer
        hole_sdfs = [
            compute_polygon_signed_distance_field(hole_tensor, points_tensor)
            for hole_tensor in self.hole_tensors
        ]
        min_hole_sdf = torch.stack(hole_sdfs, dim=0).min(dim=0).values
        return torch.maximum(sdf_outer, -min_hole_sdf)

    def evaluate_reluctivity(
        self,
        points_tensor: torch.Tensor,
        B_magnitude_tensor: Optional[torch.Tensor] = None,
        is_nonlinear: Optional[bool] = None
    ) -> torch.Tensor:
        return _evaluate_reluctivity_module.evaluate_reluctivity(
            self, points_tensor, B_magnitude_tensor=B_magnitude_tensor, is_nonlinear=is_nonlinear
        )

    def evaluate_magnetization_vector(self, points_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return _evaluate_magnetization_vector_module.evaluate_magnetization_vector(self, points_tensor)

    def evaluate_current_density(self, points_tensor: torch.Tensor) -> torch.Tensor:
        return _evaluate_current_density_module.evaluate_current_density(self, points_tensor)