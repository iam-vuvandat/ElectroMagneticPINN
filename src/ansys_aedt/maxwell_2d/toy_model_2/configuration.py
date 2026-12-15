from pathlib import Path
from types import SimpleNamespace


def _create_rect_polygon(center_x, center_y, width, height):
    half_w = 0.5 * width
    half_h = 0.5 * height
    return [
        [float(center_x - half_w), float(center_y - half_h)],
        [float(center_x + half_w), float(center_y - half_h)],
        [float(center_x + half_w), float(center_y + half_h)],
        [float(center_x - half_w), float(center_y + half_h)],
    ]


class Configuration:
    def __init__(self):
        self.name = "toy_model_2"
        self.version = "2025.2"
        self.solution_type = "Magnetostatic"

        outer_side = 0.020
        inner_side = 0.012
        wire_width = 0.0012
        wire_height = 0.0024
        air_clearance = 0.001

        half_inner = 0.5 * inner_side
        half_outer = 0.5 * outer_side

        x_in = -(half_inner - air_clearance - 0.5 * wire_width)
        x_out = -(half_outer + air_clearance + 0.5 * wire_width)

        coil_current = 1200.0

        all_x = [-half_outer, half_outer, x_out - 0.5 * wire_width]
        all_y = [-half_outer, half_outer]
        x_min, x_max = min(all_x), max(all_x)
        y_min, y_max = min(all_y), max(all_y)
        x_mid = 0.5 * (x_min + x_max)
        y_mid = 0.5 * (y_min + y_max)
        w_max = max(x_max - x_min, y_max - y_min)
        half_box = 0.5 * 1.5 * w_max

        reg_x_min = x_mid - half_box
        reg_x_max = x_mid + half_box
        reg_y_min = y_mid - half_box
        reg_y_max = y_mid + half_box

        self.geometry = SimpleNamespace(
            iron_core=SimpleNamespace(
                outline=_create_rect_polygon(0.0, 0.0, outer_side, outer_side),
                hole_outline=_create_rect_polygon(0.0, 0.0, inner_side, inner_side)
            ),
            coil_inner_left=SimpleNamespace(
                outline=_create_rect_polygon(x_in, 0.0, wire_width, wire_height),
                current=coil_current
            ),
            coil_outer_left=SimpleNamespace(
                outline=_create_rect_polygon(x_out, 0.0, wire_width, wire_height),
                current=-coil_current
            ),
            region=SimpleNamespace(
                outline=[
                    [reg_x_min, reg_y_min],
                    [reg_x_max, reg_y_min],
                    [reg_x_max, reg_y_max],
                    [reg_x_min, reg_y_max]
                ]
            )
        )

        self.materials = SimpleNamespace(
            core_material="steel_1008_xpinn",
            nonlinear_bh=True,
            linear_relative_permeability=1000.0,
            bh_curve_data=[
                [0.0, 0.2402, 0.8654, 1.1106, 1.2458, 1.331, 1.5, 1.6, 1.683,
                 1.741, 1.78, 1.905, 2.025, 2.085, 2.13, 2.165, 2.28, 2.485, 2.5851],
                [0.0, 159.2, 318.3, 477.5, 636.6, 795.8, 1591.5, 3183.1, 4774.6,
                 6366.2, 7957.7, 15915.5, 31831.0, 47746.5, 63662.0, 79577.5,
                 159155.0, 318310.0, 397887.0]
            ],
            coil_material="copper",
            region_material="vacuum"
        )

        default_b_fld_path = str(Path(__file__).resolve().parent / "flux_density.fld")
        grid_res = 240
        step_x_mm = ((reg_x_max - reg_x_min) * 1000.0) / float(grid_res - 1)
        step_y_mm = ((reg_y_max - reg_y_min) * 1000.0) / float(grid_res - 1)

        self.analysis = SimpleNamespace(
            setup_name="Setup1",
            boundary_type="dirichlet",
            boundary_potential=0.0,
            max_passes=15,
            min_passes=2,
            percent_error=0.1,
            nonlinear_residual=0.0001,
            core_max_element_length="0.2mm",
            coil_max_element_length="0.15mm",
            region_max_element_length="0.5mm",
            b_fld_path=default_b_fld_path,
            grid_min=[f"{reg_x_min * 1000.0:.6f}mm", f"{reg_y_min * 1000.0:.6f}mm", "0mm"],
            grid_max=[f"{reg_x_max * 1000.0:.6f}mm", f"{reg_y_max * 1000.0:.6f}mm", "0mm"],
            grid_step=[f"{step_x_mm:.6f}mm", f"{step_y_mm:.6f}mm", "0mm"]
        )
