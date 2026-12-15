import os
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

current_directory = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
parent_directory = os.path.abspath(os.path.join(current_directory, ".."))
src_directory = os.path.join(parent_directory, "src")

if parent_directory not in sys.path:
    sys.path.insert(0, parent_directory)
if src_directory not in sys.path:
    sys.path.insert(0, src_directory)

from src.ansys_aedt.maxwell_2d.toy_model_2.toy_model_2 import ToyModel2
from src.ansys_aedt.maxwell_2d.toy_model_2.plot_flux_density import ANSYS_FEM_HEX_COLORS

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5
})


def create_rect_polygon(center_x, center_y, width, height):
    half_w = 0.5 * width
    half_h = 0.5 * height
    return [
        [float(center_x - half_w), float(center_y - half_h)],
        [float(center_x + half_w), float(center_y - half_h)],
        [float(center_x + half_w), float(center_y + half_h)],
        [float(center_x - half_w), float(center_y + half_h)],
    ]


def draw_domain_outlines(ax, outer_outline, hole_outline, inner_coil_outline, outer_coil_outline):
    for poly in (outer_outline, hole_outline, inner_coil_outline, outer_coil_outline):
        arr = np.asarray(poly, dtype=float)
        closed = np.vstack([arr, arr[0]])
        ax.plot(closed[:, 0] * 1000.0, closed[:, 1] * 1000.0, color="#111111", linestyle="--", linewidth=0.9, alpha=0.8)


def main():
    run_ansys_fem = True
    use_nonlinear_bh = True
    grid_resolution = 240

    output_dir = Path(parent_directory) / "figure_square_core_rect_winding_test"
    output_dir.mkdir(parents=True, exist_ok=True)

    outer_side = 0.020
    inner_side = 0.012
    wire_width = 0.0012
    wire_height = 0.0024
    air_clearance = 0.001

    half_inner = 0.5 * inner_side
    half_outer = 0.5 * outer_side

    iron_core_outer_outline = create_rect_polygon(0.0, 0.0, outer_side, outer_side)
    iron_core_hole_outline = create_rect_polygon(0.0, 0.0, inner_side, inner_side)

    coil_turn_current = 50.0

    x_in = -(half_inner - air_clearance - 0.5 * wire_width)
    inner_coil_outline = create_rect_polygon(x_in, 0.0, wire_width, wire_height)

    x_out = -(half_outer + air_clearance + 0.5 * wire_width)
    outer_coil_outline = create_rect_polygon(x_out, 0.0, wire_width, wire_height)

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

    print("Step 1 of 3: Configuring ToyModel2 geometry, nonlinear materials, and current excitation.")
    fem_model = ToyModel2()
    cfg = fem_model.configuration

    cfg.name = "toy_model_2_square_core"
    cfg.version = "2025.2"
    cfg.solution_type = "Magnetostatic"

    cfg.geometry.iron_core.outline = iron_core_outer_outline
    cfg.geometry.iron_core.hole_outline = iron_core_hole_outline

    cfg.geometry.coil_inner_left.outline = inner_coil_outline
    cfg.geometry.coil_inner_left.current = coil_turn_current

    cfg.geometry.coil_outer_left.outline = outer_coil_outline
    cfg.geometry.coil_outer_left.current = -coil_turn_current

    cfg.geometry.region.outline = [
        [reg_x_min, reg_y_min],
        [reg_x_max, reg_y_min],
        [reg_x_max, reg_y_max],
        [reg_x_min, reg_y_max]
    ]

    cfg.materials.core_material = "steel_1008_xpinn"
    cfg.materials.nonlinear_bh = use_nonlinear_bh
    cfg.materials.linear_relative_permeability = 1000.0
    cfg.materials.bh_curve_data = [
        [0.0, 0.2402, 0.8654, 1.1106, 1.2458, 1.331, 1.5, 1.6, 1.683,
         1.741, 1.78, 1.905, 2.025, 2.085, 2.13, 2.165, 2.28, 2.485, 2.5851],
        [0.0, 159.2, 318.3, 477.5, 636.6, 795.8, 1591.5, 3183.1, 4774.6,
         6366.2, 7957.7, 15915.5, 31831.0, 47746.5, 63662.0, 79577.5,
         159155.0, 318310.0, 397887.0]
    ]
    cfg.materials.coil_material = "copper"
    cfg.materials.region_material = "vacuum"

    fld_path = output_dir / "ansys_fem_flux_density.fld"
    step_x_mm = ((reg_x_max - reg_x_min) * 1000.0) / float(grid_resolution - 1)
    step_y_mm = ((reg_y_max - reg_y_min) * 1000.0) / float(grid_resolution - 1)

    cfg.analysis.setup_name = "Setup1"
    cfg.analysis.boundary_type = "dirichlet"
    cfg.analysis.boundary_potential = 0.0
    cfg.analysis.max_passes = 15
    cfg.analysis.min_passes = 2
    cfg.analysis.percent_error = 0.1
    cfg.analysis.nonlinear_residual = 0.0001
    cfg.analysis.core_max_element_length = "0.2mm"
    cfg.analysis.coil_max_element_length = "0.15mm"
    cfg.analysis.region_max_element_length = "0.5mm"
    cfg.analysis.b_fld_path = str(fld_path)
    cfg.analysis.grid_min = [f"{reg_x_min * 1000.0:.6f}mm", f"{reg_y_min * 1000.0:.6f}mm", "0mm"]
    cfg.analysis.grid_max = [f"{reg_x_max * 1000.0:.6f}mm", f"{reg_y_max * 1000.0:.6f}mm", "0mm"]
    cfg.analysis.grid_step = [f"{step_x_mm:.6f}mm", f"{step_y_mm:.6f}mm", "0mm"]

    print(
        f"Region bounds: x = ({reg_x_min:.6f}, {reg_x_max:.6f}) m, "
        f"y = ({reg_y_min:.6f}, {reg_y_max:.6f}) m | "
        f"Current = +/-{coil_turn_current:.1f} A | nonlinear_bh = {use_nonlinear_bh}"
    )

    print("\nStep 2 of 3: Running Ansys Maxwell 2D FEM simulation and exporting B-field grid.")
    if run_ansys_fem:
        fem_model.create_model()
        fem_model.run_simulation()
    fem_model.export_flux_density(export_path=str(fld_path))

    fem_field = fem_model.record.flux_density_field
    b_max_val = max(float(np.max(fem_field.b_mag)), 1e-6)

    print("\nStep 3 of 3: Plotting Ansys Maxwell 2D FEM field distributions.")
    fem_bmag_plot_path = output_dir / "ansys_fem_bmag_square_core_rect_winding.png"
    fem_model.plot_flux_density(
        fld_path=str(fld_path),
        save_path=str(fem_bmag_plot_path),
        vmin=0.0,
        vmax=b_max_val,
        cmap="ansys_fem",
        num_divisions=100,
        show=True
    )

    cmap_b = mcolors.LinearSegmentedColormap.from_list("ansys_fem_interp", ANSYS_FEM_HEX_COLORS, N=100)
    levels_b = np.linspace(0.0, b_max_val, 101)
    norm_b = mcolors.BoundaryNorm(levels_b, ncolors=cmap_b.N, clip=True)
    extent_mm = [fem_field.x.min(), fem_field.x.max(), fem_field.y.min(), fem_field.y.max()]

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)

    im0 = axs[0].imshow(fem_field.b_mag, extent=extent_mm, origin="lower", cmap=cmap_b, norm=norm_b, aspect="equal")
    fig.colorbar(im0, ax=axs[0], label="|B| (T)")
    draw_domain_outlines(axs[0], iron_core_outer_outline, iron_core_hole_outline, inner_coil_outline, outer_coil_outline)
    axs[0].set_title("Ansys FEM: |B| (T)")
    axs[0].set_xlabel("X (mm)")
    axs[0].set_ylabel("Y (mm)")

    bx_abs_max = max(float(np.max(np.abs(fem_field.bx))), 1e-6)
    im1 = axs[1].imshow(
        fem_field.bx, extent=extent_mm, origin="lower", cmap="coolwarm",
        vmin=-bx_abs_max, vmax=bx_abs_max, aspect="equal"
    )
    fig.colorbar(im1, ax=axs[1], label="Bx (T)")
    draw_domain_outlines(axs[1], iron_core_outer_outline, iron_core_hole_outline, inner_coil_outline, outer_coil_outline)
    axs[1].set_title("Ansys FEM: Bx (T)")
    axs[1].set_xlabel("X (mm)")
    axs[1].set_ylabel("Y (mm)")

    by_abs_max = max(float(np.max(np.abs(fem_field.by))), 1e-6)
    im2 = axs[2].imshow(
        fem_field.by, extent=extent_mm, origin="lower", cmap="coolwarm",
        vmin=-by_abs_max, vmax=by_abs_max, aspect="equal"
    )
    fig.colorbar(im2, ax=axs[2], label="By (T)")
    draw_domain_outlines(axs[2], iron_core_outer_outline, iron_core_hole_outline, inner_coil_outline, outer_coil_outline)
    axs[2].set_title("Ansys FEM: By (T)")
    axs[2].set_xlabel("X (mm)")
    axs[2].set_ylabel("Y (mm)")

    plt.tight_layout()
    components_plot_path = output_dir / "ansys_fem_components_square_core_rect_winding.png"
    plt.savefig(components_plot_path, dpi=150)
    plt.show()
    print(f"Saved FEM field components plot to: {components_plot_path}")


if __name__ == "__main__":
    main()