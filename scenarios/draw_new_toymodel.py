import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path


def create_compound_polygon_patch(outer_pts, holes_pts_list, **kwargs):
    vertices = []
    codes = []

    outer = np.asarray(outer_pts, dtype=float)
    vertices.extend(outer)
    codes.extend([Path.MOVETO] + [Path.LINETO] * (len(outer) - 1))
    vertices.append(outer[0])
    codes.append(Path.CLOSEPOLY)

    for hole_pts in holes_pts_list:
        hole = np.asarray(hole_pts[::-1], dtype=float)
        vertices.extend(hole)
        codes.extend([Path.MOVETO] + [Path.LINETO] * (len(hole) - 1))
        vertices.append(hole[0])
        codes.append(Path.CLOSEPOLY)

    compound_path = Path(vertices, codes)
    return PathPatch(compound_path, **kwargs)


def plot_single_phase_ei_transformer_geometry():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5
    })

    core_outer = [
        [-0.060, -0.050],
        [0.060, -0.050],
        [0.060, 0.050],
        [-0.060, 0.050]
    ]

    window_left = [
        [-0.048, -0.038],
        [-0.012, -0.038],
        [-0.012, 0.038],
        [-0.048, 0.038]
    ]

    window_right = [
        [0.012, -0.038],
        [0.048, -0.038],
        [0.048, 0.038],
        [0.012, 0.038]
    ]

    primary_left = (-0.024, -0.032, 0.010, 0.064)
    primary_right = (0.014, -0.032, 0.010, 0.064)

    w_max = 0.120
    half_box = 0.75 * w_max

    fig, ax = plt.subplots(figsize=(8.2, 8.2), dpi=150)

    bg_rect = Rectangle(
        (-half_box, -half_box),
        2.0 * half_box,
        2.0 * half_box,
        facecolor="#F2F4F7",
        edgecolor="#222222",
        linestyle="-",
        linewidth=1.5,
        label="Background Air ($A_z = 0$ on outer boundary)",
        zorder=1
    )
    ax.add_patch(bg_rect)

    core_patch = create_compound_polygon_patch(
        core_outer,
        [window_left, window_right],
        facecolor="#4E79A7",
        edgecolor="#111111",
        linewidth=1.2,
        alpha=0.92,
        label="Single-Phase EI Iron Core (steel_1008)",
        zorder=3
    )
    ax.add_patch(core_patch)

    for idx, (x0, y0, w, h) in enumerate([primary_left, primary_right]):
        rect = Rectangle(
            (x0, y0),
            w,
            h,
            facecolor="#D97724",
            edgecolor="#111111",
            linewidth=1.1,
            label="Primary Winding ($\\pm I_1$)" if idx == 0 else None,
            zorder=4
        )
        ax.add_patch(rect)
        cx, cy = x0 + 0.5 * w, y0 + 0.5 * h
        if idx == 0:
            ax.scatter([cx], [cy], s=22, color="#FFFFFF", edgecolor="#111111", linewidth=0.8, zorder=5)
            ax.scatter([cx], [cy], s=4, color="#111111", zorder=6)
        else:
            ax.scatter([cx], [cy], s=32, color="#111111", marker="x", linewidths=1.2, zorder=5)

    ax.annotate(
        "",
        xy=(0.012, 0.0),
        xytext=(-0.012, 0.0),
        arrowprops=dict(arrowstyle="<->", color="#FFFFFF", lw=1.1),
        zorder=6
    )
    ax.text(
        0.0,
        0.0025,
        "24 mm",
        color="#FFFFFF",
        fontsize=8.5,
        fontweight="bold",
        ha="center",
        zorder=6
    )

    ax.annotate(
        "",
        xy=(0.060, -0.056),
        xytext=(-0.060, -0.056),
        arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.1),
        zorder=6
    )
    ax.text(
        0.0,
        -0.061,
        "Core Width = 120 mm",
        color="#111111",
        fontsize=9,
        ha="center",
        zorder=6
    )

    ax.annotate(
        "",
        xy=(0.066, 0.050),
        xytext=(0.066, -0.050),
        arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.1),
        zorder=6
    )
    ax.text(
        0.070,
        0.0,
        "Core Height = 100 mm",
        color="#111111",
        fontsize=9,
        va="center",
        rotation=90,
        zorder=6
    )

    ax.set_xlim(-half_box * 1.05, half_box * 1.05)
    ax.set_ylim(-half_box * 1.05, half_box * 1.05)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Geometry: Single-Phase EI-Core Transformer (No-Load)", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45, zorder=0)
    ax.legend(loc="upper right", framealpha=0.95, fontsize=9)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_single_phase_ei_transformer_geometry()