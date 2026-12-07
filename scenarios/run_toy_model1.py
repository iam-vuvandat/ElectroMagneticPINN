import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ansys_aedt.maxwell_2d.toy_model_1.toy_model_1 import ToyModel1


def main():
    output_dir = PROJECT_ROOT / "figure_high_precision_simulation_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    fld_output_path = output_dir / "toy_model_1_flux_density.fld"
    png_output_path = output_dir / "toy_model_1_flux_density.png"

    toy_model = ToyModel1()
    toy_model.configuration.analysis.b_fld_path = str(fld_output_path)

    print("[*] Initializing and building Ansys Maxwell 2D model for ToyModel1...")
    toy_model.create_model()

    print("[*] Running magnetostatic FEM simulation...")
    toy_model.run_simulation()

    print(f"[*] Exporting magnetic flux density grid data to: {fld_output_path}")
    toy_model.export_flux_density(export_path=str(fld_output_path))

    print("[*] Plotting magnetic flux density distribution...")
    fig = toy_model.plot_flux_density(
        fld_path=str(fld_output_path),
        title="Ansys Maxwell 2D FEM - ToyModel1 |B| (T)",
        target_resolution=1500,
        vmin=0.0,
        vmax=2.0,
        cmap="ansys_fem",
        num_divisions=100,
        figsize=(8.0, 6.0),
        dpi=300,
        show=True
    )
    fig.savefig(str(png_output_path), dpi=300, bbox_inches="tight")
    print(f"[*] Saved flux density figure to: {png_output_path}")


if __name__ == "__main__":
    main()