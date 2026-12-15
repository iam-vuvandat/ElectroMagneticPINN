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

from src.ansys_aedt.maxwell_2d.toy_model_1.toy_model_1 import ToyModel1
from src.ansys_aedt.maxwell_2d.toy_model_1.plot_flux_density import ANSYS_FEM_HEX_COLORS

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5
})


def draw_domain_outlines(ax, outlines):
    for poly in outlines:
        arr = np.asarray(poly, dtype=float)
        closed = np.vstack([arr, arr[0]])
        ax.plot(closed[:, 0] * 1000.0, closed[:, 1] * 1000.0, color="#111111", linestyle="--", linewidth=0.9, alpha=0.85)


def main():
    run_ansys_fem = True

    output_dir = Path(parent_directory) / "figure_toy_model_1_fem"
    output_dir.mkdir(parents=True, exist_ok=True)
    fld_path = output_dir / "ansys_fem_toy_model_1.fld"

    print("Step 1 of 3: Initializing ToyModel1 configuration.")
    fem_model = ToyModel1()
    cfg = fem_model.configuration
    cfg.analysis.b_fld_path = str(fld_path)

    print("Step 2 of 3: Running Ansys Maxwell 2D simulation and exporting B-field grid.")
    if run_ansys_fem:
        fem_model.create_model()
        fem_model.run_simulation()
    fem_model.export_flux_density(export_path=str(fld_path))

    fem_field = fem_model.record.flux_density_field
    b_max_val = max(float(np.max(fem_field.b_mag)), 1e-6)

    print("Step 3 of 3: Plotting Ansys Maxwell 2D field distributions for ToyModel1.")
    bmag_plot_path = output_dir / "ansys_fem_bmag_toy_model_1.png"
    fig_bmag = fem_model.plot_flux_density(
        fld_path=str(fld_path),
        vmin=0.0,
        vmax=b_max_val,
        cmap="ansys_fem",
        num_divisions=100,
        show=True
    )
    fig_bmag.savefig(bmag_plot_path, dpi=150)
    print(f"Saved |B| heatmap to: {bmag_plot_path}")

    outlines = [
        cfg.geometry.yoke.outline,
        cfg.geometry.magnet_left.outline,
        cfg.geometry.magnet_right.outline
    ]

    cmap_b = mcolors.LinearSegmentedColormap.from_list("ansys_fem_interp", ANSYS_FEM_HEX_COLORS, N=100)
    levels_b = np.linspace(0.0, b_max_val, 101)
    norm_b = mcolors.BoundaryNorm(levels_b, ncolors=cmap_b.N, clip=True)
    extent_mm = [fem_field.x.min(), fem_field.x.max(), fem_field.y.min(), fem_field.y.max()]

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)

    im0 = axs[0].imshow(fem_field.b_mag, extent=extent_mm, origin="lower", cmap=cmap_b, norm=norm_b, aspect="equal")
    fig.colorbar(im0, ax=axs[0], label="|B| (T)")
    draw_domain_outlines(axs[0], outlines)
    axs[0].set_title("Ansys FEM ToyModel1: |B| (T)")
    axs[0].set_xlabel("X (mm)")
    axs[0].set_ylabel("Y (mm)")

    bx_abs_max = max(float(np.max(np.abs(fem_field.bx))), 1e-6)
    im1 = axs[1].imshow(
        fem_field.bx, extent=extent_mm, origin="lower", cmap="coolwarm",
        vmin=-bx_abs_max, vmax=bx_abs_max, aspect="equal"
    )
    fig.colorbar(im1, ax=axs[1], label="Bx (T)")
    draw_domain_outlines(axs[1], outlines)
    axs[1].set_title("Ansys FEM ToyModel1: Bx (T)")
    axs[1].set_xlabel("X (mm)")
    axs[1].set_ylabel("Y (mm)")

    by_abs_max = max(float(np.max(np.abs(fem_field.by))), 1e-6)
    im2 = axs[2].imshow(
        fem_field.by, extent=extent_mm, origin="lower", cmap="coolwarm",
        vmin=-by_abs_max, vmax=by_abs_max, aspect="equal"
    )
    fig.colorbar(im2, ax=axs[2], label="By (T)")
    draw_domain_outlines(axs[2], outlines)
    axs[2].set_title("Ansys FEM ToyModel1: By (T)")
    axs[2].set_xlabel("X (mm)")
    axs[2].set_ylabel("Y (mm)")

    plt.tight_layout()
    components_plot_path = output_dir / "ansys_fem_components_toy_model_1.png"
    plt.savefig(components_plot_path, dpi=150)
    plt.show()
    print(f"Saved field components plot to: {components_plot_path}")


if __name__ == "__main__":
    main()