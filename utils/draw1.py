import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9
})

# 1. Điểm đầu vào duy nhất x0 = (x0, y0)
x0 = np.array([0.30, -0.20])

# 4 vectơ sóng đại diện k_i = (bx_i, by_i)
k_vectors = np.array([
    [1.0,  0.0],   # Sóng ngang tần số thấp
    [0.0, -1.5],   # Sóng dọc
    [1.2, -1.2],   # Sóng chéo cùng hướng x0
    [-2.0, 1.0]    # Sóng chéo ngược hướng tần số cao
])
colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]

fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=200)
plt.subplots_adjust(wspace=0.32)

# --- PANEL 1: Không gian 2D - Điểm x0 và các vectơ sóng k_i ---
ax1 = axes[0]
ax1.axhline(0, color="gray", lw=0.8, ls="--", alpha=0.5)
ax1.axvline(0, color="gray", lw=0.8, ls="--", alpha=0.5)

# Vẽ các vectơ sóng k_i từ gốc tọa độ
for i, (k, c) in enumerate(zip(k_vectors, colors)):
    ax1.annotate(
        "", xy=(k[0] * 0.42, k[1] * 0.42), xytext=(0, 0),
        arrowprops=dict(arrowstyle="->", color=c, lw=2.0)
    )
    ax1.text(
        k[0] * 0.45, k[1] * 0.45,
        rf"$\mathbf{{k}}_{i+1}=({k[0]:.1f},{k[1]:.1f})$",
        color=c, fontsize=8.5, fontweight="bold"
    )

# Vẽ điểm x0 và hình chiếu lên k_3
ax1.scatter(*x0, color="black", s=70, zorder=6)
ax1.annotate(
    "", xy=x0, xytext=(0, 0),
    arrowprops=dict(arrowstyle="->", color="black", lw=1.6, ls=":")
)
ax1.text(x0[0] + 0.04, x0[1] - 0.08, rf"$\mathbf{{x}}_0 = ({x0[0]:.2f}, {x0[1]:.2f})$", fontsize=9.5, fontweight="bold")

ax1.set_xlim(-1.05, 1.05)
ax1.set_ylim(-1.05, 1.05)
ax1.set_aspect("equal")
ax1.set_xlabel(r"$x^*$")
ax1.set_ylabel(r"$y^*$")
ax1.set_title(r"1. Input Point $\mathbf{x}_0$ & Wave Vectors $\mathbf{k}_i$")
ax1.grid(True, ls=":", alpha=0.4)

# --- PANEL 2: Giá trị sóng tại điểm x0 trên 4 sóng thành phần ---
ax2 = axes[1]
s = np.linspace(-1.0, 1.0, 400)  # Tọa độ dọc theo phương truyền sóng

for i, (k, c) in enumerate(zip(k_vectors, colors)):
    k_norm = np.linalg.norm(k)
    u = k / k_norm                          # Vectơ đơn vị hướng sóng
    s0 = np.dot(u, x0)                      # Vị trí chiếu của x0 trên phương sóng i
    phase0 = 2.0 * np.pi * np.dot(k, x0)    # Pha sóng tại x0
    val0 = np.cos(phase0)                   # Giá trị cos tại x0

    offset = (3 - i) * 2.4                  # Tách các đường sóng theo trục dọc để dễ nhìn
    wave_curve = np.cos(2.0 * np.pi * k_norm * s) + offset

    ax2.axhline(offset, color="gray", lw=0.6, ls="--", alpha=0.5)
    ax2.plot(s, wave_curve, color=c, lw=1.6, label=rf"$\cos(2\pi \mathbf{{k}}_{i+1}\cdot\mathbf{{x}})$")
    ax2.scatter([s0], [val0 + offset], color=c, edgecolor="black", s=55, zorder=5)
    ax2.plot([s0, s0], [offset, val0 + offset], color="black", lw=1.0, ls=":")
    ax2.text(
        0.52, offset + 0.65,
        rf"$\cos(\phi_{i+1}) = {val0:+.2f}$",
        color=c, fontsize=8.5, fontweight="bold"
    )

ax2.set_xlim(-1.0, 1.05)
ax2.set_ylim(-1.3, 8.6)
ax2.set_yticks([i * 2.4 for i in range(4)])
ax2.set_yticklabels([r"Wave 4", r"Wave 3", r"Wave 2", r"Wave 1"])
ax2.set_xlabel(r"Projection coordinate $s_i = \hat{\mathbf{k}}_i \cdot \mathbf{x}$")
ax2.set_title(r"2. Sampling Each Wave at $\mathbf{x}_0$")
ax2.grid(True, axis="x", ls=":", alpha=0.4)

# --- PANEL 3: Vector đặc trưng sóng đầu ra gamma(x0) ---
ax3 = axes[2]
rng = np.random.default_rng(7)
m = 16  # 16 cặp sóng (cos, sin) -> 32 chiều
B = rng.normal(0.0, 1.3, size=(m, 2))
proj_all = 2.0 * np.pi * (B @ x0)
cos_vals = np.cos(proj_all)
sin_vals = np.sin(proj_all)

idx_cos = np.arange(1, m + 1)
idx_sin = np.arange(m + 1, 2 * m + 1)

ax3.axhline(0, color="black", lw=0.9)
ax3.vlines(idx_cos, 0, cos_vals, color="#1f77b4", lw=2.0, label=r"$\cos(2\pi \mathbf{B}\mathbf{x}_0)$")
ax3.scatter(idx_cos, cos_vals, color="#1f77b4", s=28, zorder=4)

ax3.vlines(idx_sin, 0, sin_vals, color="#d62728", lw=2.0, label=r"$\sin(2\pi \mathbf{B}\mathbf{x}_0)$")
ax3.scatter(idx_sin, sin_vals, color="#d62728", s=28, zorder=4)

ax3.axvline(m + 0.5, color="gray", lw=1.0, ls="--")
ax3.set_xlim(0, 2 * m + 1)
ax3.set_ylim(-1.25, 1.35)
ax3.set_xlabel(r"Feature index ($1 \dots 2m$)")
ax3.set_ylabel("Wave amplitude at $\mathbf{x}_0$")
ax3.set_title(rf"3. Output Wave Vector $\gamma(\mathbf{{x}}_0) \in \mathbb{{R}}^{{{2*m}}}$")
ax3.legend(loc="upper right", frameon=True, fontsize=8.5)
ax3.grid(True, ls=":", alpha=0.4)

plt.savefig("point_to_waves_mechanism.png", dpi=300, bbox_inches="tight")
print("Saved to point_to_waves_mechanism.png")
plt.show()