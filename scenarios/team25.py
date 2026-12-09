import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Wedge, Arc


def build_outer_die_polygon(l2=15.0, l3=25.0, l4=10.0, y_top=12.5, x_right=20.0, num_pts=200):
    y_vals = np.linspace(0.0, y_top, num_pts)
    x_ellipse = l2 * np.sqrt(np.maximum(0.0, 1.0 - (y_vals / l3) ** 2))
    x_top_left = min(x_ellipse[-1], x_right - l4)
    pts = []
    for x_e, y_e in zip(x_ellipse, y_vals):
        pts.append((x_e, y_e))
    if x_top_left < x_ellipse[-1]:
        pts.append((x_top_left, y_top))
    pts.append((x_right, y_top))
    pts.append((x_right, 0.0))
    pts.append((l2, 0.0))
    return np.array(pts)


def rotate_90_ccw(poly):
    return np.column_stack([-poly[:, 1], poly[:, 0]])


def mirror_quadrant_polygons(poly_q1):
    q1 = poly_q1
    q2 = np.column_stack([-poly_q1[:, 0], poly_q1[:, 1]])
    q3 = np.column_stack([-poly_q1[:, 0], -poly_q1[:, 1]])
    q4 = np.column_stack([poly_q1[:, 0], -poly_q1[:, 1]])
    return [q1, q2, q3, q4]


def plot_team25_geometry(r1=7.0, l2=15.0, l3=25.0, l4=10.0, save_path=None):
    steel_color = "#B0BEC5"
    steel_edge = "#263238"
    coil_color = "#FFCC80"
    coil_edge = "#E65100"
    cavity_color = "#B3E5FC"
    cavity_edge = "#01579B"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5), dpi=150)

    outer_yoke = Rectangle((-163.0, -180.0), 326.0, 360.0, facecolor=steel_color, edgecolor=steel_edge, lw=1.5, zorder=1)
    ax1.add_patch(outer_yoke)

    window_left = Rectangle((-113.0, -130.0), 88.0, 260.0, facecolor="white", edgecolor="none", zorder=2)
    window_right = Rectangle((25.0, -130.0), 88.0, 260.0, facecolor="white", edgecolor="none", zorder=2)
    center_gap = Rectangle((-25.0, -25.0), 50.0, 50.0, facecolor="white", edgecolor="none", zorder=2)
    ax1.add_patch(window_left)
    ax1.add_patch(window_right)
    ax1.add_patch(center_gap)

    core_outline_x = [-113.0, -25.0, -25.0, 25.0, 25.0, 113.0, 113.0, 25.0, 25.0, -25.0, -25.0, -113.0, -113.0]
    core_outline_y = [130.0, 130.0, 25.0, 25.0, 130.0, 130.0, -130.0, -130.0, -25.0, -25.0, -130.0, -130.0, 130.0]
    ax1.plot(core_outline_x, core_outline_y, color=steel_edge, lw=1.2, zorder=3)

    coil_specs = [
        (-113.0, 57.5, "Coil (+J)"),
        (25.0, 57.5, "Coil (-J)"),
        (-113.0, -96.5, "Coil (+J)"),
        (25.0, -96.5, "Coil (-J)"),
    ]
    for cx, cy, label in coil_specs:
        rect = Rectangle((cx, cy), 88.0, 39.0, facecolor=coil_color, edgecolor=coil_edge, lw=1.3, zorder=4)
        ax1.add_patch(rect)
        ax1.plot([cx, cx + 88.0], [cy, cy + 39.0], color=coil_edge, lw=0.8, zorder=5)
        ax1.plot([cx, cx + 88.0], [cy + 39.0, cy], color=coil_edge, lw=0.8, zorder=5)
        ax1.text(cx + 44.0, cy + 19.5, label, ha="center", va="center", fontsize=8, fontweight="bold", color="#BF360C",
                 bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8), zorder=6)

    theta_full = np.linspace(0.0, 2.0 * np.pi, 200)
    ax1.fill(r1 * np.cos(theta_full), r1 * np.sin(theta_full), facecolor=steel_color, edgecolor=steel_edge, lw=1.0, zorder=4)

    outer_die_base = build_outer_die_polygon(l2=l2, l3=l3, l4=l4)
    outer_die_rot = rotate_90_ccw(outer_die_base)
    for poly in mirror_quadrant_polygons(outer_die_rot):
        ax1.add_patch(Polygon(poly, closed=True, facecolor=steel_color, edgecolor=steel_edge, lw=1.0, zorder=4))

    for deg_start in [45.0, 90.0, 225.0, 270.0]:
        cav = Wedge((0.0, 0.0), 12.5, deg_start, deg_start + 45.0, width=3.0,
                    facecolor=cavity_color, edgecolor=cavity_edge, lw=0.8, zorder=4)
        ax1.add_patch(cav)

    ax1.axhline(0.0, color="#546E7A", ls="-.", lw=0.8, zorder=6)
    ax1.axvline(0.0, color="#546E7A", ls="-.", lw=0.8, zorder=6)
    ax1.set_xlim(-180.0, 180.0)
    ax1.set_ylim(-195.0, 195.0)
    ax1.set_aspect("equal")
    ax1.set_xlabel("x (mm)", fontsize=10)
    ax1.set_ylabel("y (mm)", fontsize=10)
    ax1.set_title("TEAM Problem 25: Full 2D Electromagnet Cross-Section", fontsize=11, fontweight="bold")
    ax1.grid(True, ls=":", alpha=0.4)

    inner_die_q1 = Wedge((0.0, 0.0), r1, 0.0, 90.0, facecolor=steel_color, edgecolor=steel_edge, lw=1.5, zorder=3)
    ax2.add_patch(inner_die_q1)
    ax2.text(r1 * 0.42, r1 * 0.42, f"Inner Die\n(R1={r1} mm)", ha="center", va="center", fontsize=8.5, fontweight="bold", zorder=6)

    cavity_q1 = Wedge((0.0, 0.0), 12.5, 45.0, 90.0, width=3.0, facecolor=cavity_color, edgecolor=cavity_edge, lw=1.4, zorder=3)
    ax2.add_patch(cavity_q1)

    eval_arc = Arc((0.0, 0.0), 2.0 * 11.75, 2.0 * 11.75, angle=0.0, theta1=45.0, theta2=90.0,
                   color="#D50000", ls="--", lw=1.6, zorder=5)
    ax2.add_patch(eval_arc)
    angles_deg = np.arange(45.0, 90.0, 5.0)
    angles_rad = np.deg2rad(angles_deg)
    ax2.scatter(11.75 * np.cos(angles_rad), 11.75 * np.sin(angles_rad), color="#D50000", s=22, zorder=6, label="Eval Arc e-f (R=11.75 mm)")

    outer_die_q1_rot = np.column_stack([outer_die_base[:, 1], outer_die_base[:, 0]])
    ax2.add_patch(Polygon(outer_die_q1_rot, closed=True, facecolor=steel_color, edgecolor=steel_edge, lw=1.5, zorder=3))
    ax2.text(5.5, 0.5 * (l2 + 20.0), "Outer Die Mold", ha="center", va="center", fontsize=8.5, fontweight="bold", zorder=6)

    pole_q1 = Rectangle((0.0, 25.0), 22.0, 4.0, facecolor=steel_color, edgecolor=steel_edge, lw=1.5, zorder=3)
    ax2.add_patch(pole_q1)
    ax2.text(11.0, 27.0, "Pole Piece", rotation=0, ha="center", va="center", fontsize=8.5, fontweight="bold", zorder=6)

    ax2.annotate("", xy=(2.0, 25.0), xytext=(2.0, 20.0), arrowprops=dict(arrowstyle="<->", color="black", lw=1.0))
    ax2.text(2.6, 22.5, "5 mm", ha="left", va="center", fontsize=8)

    ax2.annotate("", xy=(13.3, 20.0), xytext=(13.3, 20.0 - l4), arrowprops=dict(arrowstyle="<->", color="black", lw=1.0))
    ax2.text(13.8, 20.0 - 0.5 * l4, f"L4={l4} mm", ha="left", va="center", fontsize=8)

    ax2.text(3.6, 10.2, "Cavity\n(9.5-12.5 mm)", ha="center", va="center", fontsize=7.5, color="#01579B", fontweight="bold", zorder=6)

    ax2.set_xlim(-1.0, 22.0)
    ax2.set_ylim(-1.0, 31.0)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x (mm)", fontsize=10)
    ax2.set_ylabel("y (mm)", fontsize=10)
    ax2.set_title("Enlarged Quadrant-I Die Mold & Cavity Detail", fontsize=11, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(True, ls=":", alpha=0.4)

    plt.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved TEAM Problem 25 geometry figure to: {save_path}")
    plt.show()


if __name__ == "__main__":
    plot_team25_geometry(r1=7.0, l2=15.0, l3=25.0, l4=10.0)