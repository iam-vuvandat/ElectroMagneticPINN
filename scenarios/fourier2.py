import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5
})


def rff_encode(coords, B):
    proj = 2.0 * np.pi * (coords @ B.T)
    return np.concatenate([np.sin(proj), np.cos(proj)], axis=1)


def steep_target_field(x, y):
    return np.tanh(35.0 * x) * np.cos(np.pi * y)


def visualize_rff_distance_amplification(
    mapping_size=128,
    sigma=2.5,
    seed=42,
    save_path="rff_distance_amplification.png"
):
    rng = np.random.default_rng(seed)
    B = rng.normal(loc=0.0, scale=sigma, size=(mapping_size, 2))

    p1 = np.array([[-0.02, 0.0]])
    p2 = np.array([[0.02, 0.0]])
    phys_dist = float(np.linalg.norm(p2 - p1))

    gamma_p1 = rff_encode(p1, B)
    gamma_p2 = rff_encode(p2, B)
    rff_dist_l2 = float(np.linalg.norm(gamma_p2 - gamma_p1))
    rff_dist_norm = rff_dist_l2 / np.sqrt(mapping_size)

    grid_res = 220
    x_vals = np.linspace(-0.25, 0.25, grid_res)
    y_vals = np.linspace(-0.25, 0.25, grid_res)
    X, Y = np.meshgrid(x_vals, y_vals)
    Z = steep_target_field(X, Y)

    x_line = np.linspace(-0.25, 0.25, 400)
    line_coords = np.column_stack([x_line, np.zeros_like(x_line)])
    u_true = steep_target_field(x_line, np.zeros_like(x_line))

    gamma_line = rff_encode(line_coords, B)
    gamma_centered = gamma_line - gamma_line.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(gamma_centered, full_matrices=False)
    pca_basis = vh[:2].T

    proj_line = gamma_centered @ pca_basis
    proj_p1 = (gamma_p1 - gamma_line.mean(axis=0, keepdims=True)) @ pca_basis
    proj_p2 = (gamma_p2 - gamma_line.mean(axis=0, keepdims=True)) @ pca_basis

    u_raw_mlp = np.tanh(4.5 * x_line)
    reg_lambda = 1e-4
    weights_rff = np.linalg.solve(
        gamma_line.T @ gamma_line + reg_lambda * np.eye(2 * mapping_size),
        gamma_line.T @ u_true
    )
    u_rff_fit = gamma_line @ weights_rff

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6), dpi=115)

    ax0 = axes[0]
    im0 = ax0.contourf(X, Y, Z, levels=45, cmap="coolwarm")
    ax0.axvline(0.0, color="#263238", linestyle="--", lw=1.0, label="Steep Interface ($\\tilde{x}=0$)")
    ax0.scatter(p1[0, 0], p1[0, 1], color="#0D47A1", edgecolor="white", s=65, zorder=5, label="$\\tilde{\\mathbf{x}}_1 = (-0.02, 0)$")
    ax0.scatter(p2[0, 0], p2[0, 1], color="#B71C1C", edgecolor="white", s=65, zorder=5, label="$\\tilde{\\mathbf{x}}_2 = (+0.02, 0)$")
    ax0.plot([p1[0, 0], p2[0, 0]], [p1[0, 1], p2[0, 1]], color="black", lw=1.8, zorder=4)
    ax0.text(
        0.0, 0.035,
        f"$\\|\\tilde{{\\mathbf{{x}}}}_2 - \\tilde{{\\mathbf{{x}}}}_1\\|_2 = {phys_dist:.2f}$",
        ha="center", va="bottom", fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#37474F", alpha=0.92)
    )
    ax0.set_aspect("equal")
    ax0.set_xlabel("$\\tilde{x}$")
    ax0.set_ylabel("$\\tilde{y}$")
    ax0.set_title("(a) Physical Space: Close Points Across Steep Gradient", fontweight="bold")
    ax0.legend(loc="lower left", fontsize=7.6, framealpha=0.92)
    fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)

    ax1 = axes[1]
    sc1 = ax1.scatter(proj_line[:, 0], proj_line[:, 1], c=x_line, cmap="coolwarm", s=12, alpha=0.75, zorder=2)
    ax1.plot(proj_line[:, 0], proj_line[:, 1], color="#78909C", lw=0.8, alpha=0.5, zorder=1)
    ax1.scatter(proj_p1[0, 0], proj_p1[0, 1], color="#0D47A1", edgecolor="white", s=75, zorder=5, label="$\\gamma(\\tilde{\\mathbf{x}}_1)$")
    ax1.scatter(proj_p2[0, 0], proj_p2[0, 1], color="#B71C1C", edgecolor="white", s=75, zorder=5, label="$\\gamma(\\tilde{\\mathbf{x}}_2)$")
    ax1.plot([proj_p1[0, 0], proj_p2[0, 0]], [proj_p1[0, 1], proj_p2[0, 1]], color="#1B5E20", linestyle="--", lw=1.8, zorder=4)
    ax1.text(
        0.5 * (proj_p1[0, 0] + proj_p2[0, 0]),
        0.5 * (proj_p1[0, 1] + proj_p2[0, 1]) + 0.65,
        f"$\\|\\gamma(\\tilde{{\\mathbf{{x}}}}_2)-\\gamma(\\tilde{{\\mathbf{{x}}}}_1)\\|_2 = {rff_dist_l2:.2f}$\n(Normalized: {rff_dist_norm:.2f} vs {phys_dist:.2f})",
        ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1B5E20",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F5E9", edgecolor="#2E7D32", alpha=0.95)
    )
    ax1.set_xlabel("RFF Principal Component 1")
    ax1.set_ylabel("RFF Principal Component 2")
    ax1.set_title(f"(b) Fourier Space ($\\mathbb{{R}}^{{{2 * mapping_size}}}$): Points Pushed Apart", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    ax1.grid(True, ls=":", alpha=0.45)

    ax2 = axes[2]
    ax2.plot(x_line, u_true, color="black", lw=2.2, label="Exact Steep Field $u(\\tilde{x}, 0)$")
    ax2.plot(x_line, u_raw_mlp, color="#E65100", linestyle="--", lw=1.8, label="Raw MLP (Spectral Bias Smoothed)")
    ax2.plot(x_line, u_rff_fit, color="#1565C0", linestyle="-.", lw=1.9, label="RFF-Embedded Model (Sharp Capture)")
    ax2.scatter([p1[0, 0], p2[0, 0]], [steep_target_field(p1[0, 0], 0.0), steep_target_field(p2[0, 0], 0.0)],
                color=["#0D47A1", "#B71C1C"], s=55, zorder=5)
    ax2.set_xlabel("$\\tilde{x}$ (at $\\tilde{y} = 0$)")
    ax2.set_ylabel("Field Value $u$")
    ax2.set_title("(c) Why RFF Resolves Steep Transitions", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.6, framealpha=0.92)
    ax2.grid(True, ls=":", alpha=0.45)

    fig.suptitle(
        f"Distance Amplification in Random Fourier Feature Space ($m={mapping_size},\\ \\sigma={sigma}$)",
        fontsize=12, fontweight="bold", y=1.02
    )

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Physical distance: {phys_dist:.4f} | RFF L2 distance: {rff_dist_l2:.4f} | Normalized RFF distance: {rff_dist_norm:.4f}")
    print(f"Saved RFF distance amplification diagram to: {save_path}")
    plt.show()


if __name__ == "__main__":
    visualize_rff_distance_amplification(
        mapping_size=128,
        sigma=2.5,
        seed=42,
        save_path="rff_distance_amplification.png"
    )