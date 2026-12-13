import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Annulus, Circle

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5
})

r_inner = 7.0
r_outer = 10.0

wire_radius = 0.6
air_clearance = 0.2
r_coil_inner = r_inner - air_clearance - wire_radius
r_coil_outer = r_outer + air_clearance + wire_radius

angles_deg = [-18.0, 0.0, 18.0]
angles_rad = np.deg2rad(angles_deg)

fig, ax = plt.subplots(figsize=(7.5, 7.5), dpi=150)

core_ring = Annulus(
    xy=(0.0, 0.0),
    r=r_outer,
    width=r_outer - r_inner,
    facecolor="#9aa5b1",
    edgecolor="#1f2933",
    linewidth=1.4,
    label="Iron Core ($R_{in}=7\\,\\mathrm{mm},\\ R_{out}=10\\,\\mathrm{mm}$)"
)
ax.add_patch(core_ring)

for idx, theta in enumerate(angles_rad):
    x_in = r_coil_inner * np.cos(theta)
    y_in = r_coil_inner * np.sin(theta)
    coil_in = Circle(
        xy=(x_in, y_in),
        radius=wire_radius,
        facecolor="#e07a5f",
        edgecolor="#7f2704",
        linewidth=1.1,
        label="Inner Coil Sections ($+I$)" if idx == 0 else None
    )
    ax.add_patch(coil_in)
    ax.plot(x_in, y_in, marker=".", color="#3d0c02", markersize=4.5)

    x_out = r_coil_outer * np.cos(theta)
    y_out = r_coil_outer * np.sin(theta)
    coil_out = Circle(
        xy=(x_out, y_out),
        radius=wire_radius,
        facecolor="#3d85c6",
        edgecolor="#0b3954",
        linewidth=1.1,
        label="Outer Coil Sections ($-I$)" if idx == 0 else None
    )
    ax.add_patch(coil_out)
    ax.plot(x_out, y_out, marker="x", color="#072233", markersize=5.0, markeredgewidth=1.2)

ax.axhline(0.0, color="#6b7280", linestyle="--", linewidth=0.7, alpha=0.6)
ax.axvline(0.0, color="#6b7280", linestyle="--", linewidth=0.7, alpha=0.6)

ax.set_aspect("equal", adjustable="box")
ax.set_xlim(-14.0, 14.0)
ax.set_ylim(-14.0, 14.0)
ax.set_xlabel("$x$ (mm)")
ax.set_ylabel("$y$ (mm)")
ax.set_title("Toroidal Iron Core with 6-Section Single-Side Winding")
ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.5)
ax.legend(loc="upper left", frameon=True, fontsize=9.5)

plt.tight_layout()
plt.savefig("toroidal_core_winding_geometry.png", dpi=300)
plt.show()