import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix"
})


def draw_rff_subnetwork_architecture(
    mapping_size=128,
    sigma=1.2,
    hidden_layers=4,
    hidden_neurons=64,
    save_path="rff_subnetwork_architecture.png"
):
    fig, ax = plt.subplots(figsize=(13.5, 6.2), dpi=120)
    ax.set_xlim(0.0, 14.0)
    ax.set_ylim(0.0, 7.0)
    ax.axis("off")

    c_input = "#E3F2FD"
    e_input = "#1565C0"
    c_rff = "#FFF3E0"
    e_rff = "#EF6C00"
    c_mlp = "#E8F5E9"
    e_mlp = "#2E7D32"
    c_out = "#F3E5F5"
    e_out = "#6A1B9A"

    y_center = 3.6

    input_box = FancyBboxPatch(
        (0.4, 2.1), 1.4, 3.0,
        boxstyle="round,pad=0.1,rounding_size=0.15",
        facecolor=c_input, edgecolor=e_input, lw=1.5, zorder=2
    )
    ax.add_patch(input_box)
    ax.text(1.1, 5.45, "Input\n($\\mathbb{R}^2$)", ha="center", va="bottom", fontsize=10, fontweight="bold", color=e_input)

    input_ys = [4.2, 3.0]
    input_labels = ["$\\tilde{x}$", "$\\tilde{y}$"]
    for y_pos, lbl in zip(input_ys, input_labels):
        circ = Circle((1.1, y_pos), 0.26, facecolor="white", edgecolor=e_input, lw=1.4, zorder=4)
        ax.add_patch(circ)
        ax.text(1.1, y_pos, lbl, ha="center", va="center", fontsize=11, fontweight="bold", color="#0D47A1", zorder=5)

    rff_box = FancyBboxPatch(
        (2.5, 1.2), 2.5, 4.8,
        boxstyle="round,pad=0.1,rounding_size=0.18",
        facecolor=c_rff, edgecolor=e_rff, lw=1.6, linestyle="-", zorder=2
    )
    ax.add_patch(rff_box)
    ax.text(
        3.75, 6.3,
        f"Random Fourier Features\n($m={mapping_size},\\ \\sigma={sigma}$)",
        ha="center", va="bottom", fontsize=10, fontweight="bold", color=e_rff
    )

    b_box = FancyBboxPatch(
        (2.75, 4.7), 2.0, 0.95,
        boxstyle="round,pad=0.06,rounding_size=0.1",
        facecolor="white", edgecolor=e_rff, lw=1.2, linestyle="--", zorder=3
    )
    ax.add_patch(b_box)
    ax.text(
        3.75, 5.18,
        f"Frozen Matrix $\\mathbf{{B}} \\in \\mathbb{{R}}^{{{mapping_size}\\times 2}}$\n$\\mathbf{{B}}_{{ij}} \\sim \\mathcal{{N}}(0, \\sigma^2)$",
        ha="center", va="center", fontsize=8.8, color="#BF360C", zorder=4
    )

    sin_box = FancyBboxPatch(
        (2.75, 3.15), 2.0, 1.0,
        boxstyle="round,pad=0.06,rounding_size=0.1",
        facecolor="white", edgecolor=e_rff, lw=1.2, zorder=3
    )
    ax.add_patch(sin_box)
    ax.text(
        3.75, 3.65,
        f"$\\sin(2\\pi \\mathbf{{B}}\\tilde{{\\mathbf{{x}}}})$\n($\\mathbb{{R}}^{{{mapping_size}}}$)",
        ha="center", va="center", fontsize=9.2, fontweight="bold", color="#E65100", zorder=4
    )

    cos_box = FancyBboxPatch(
        (2.75, 1.65), 2.0, 1.0,
        boxstyle="round,pad=0.06,rounding_size=0.1",
        facecolor="white", edgecolor=e_rff, lw=1.2, zorder=3
    )
    ax.add_patch(cos_box)
    ax.text(
        3.75, 2.15,
        f"$\\cos(2\\pi \\mathbf{{B}}\\tilde{{\\mathbf{{x}}}})$\n($\\mathbb{{R}}^{{{mapping_size}}}$)",
        ha="center", va="center", fontsize=9.2, fontweight="bold", color="#E65100", zorder=4
    )

    ax.text(
        3.75, 0.72,
        f"$\\gamma(\\tilde{{\\mathbf{{x}}}}) = [\\sin(2\\pi\\mathbf{{B}}\\tilde{{\\mathbf{{x}}}}),\\ \\cos(2\\pi\\mathbf{{B}}\\tilde{{\\mathbf{{x}}}})]^T \\in \\mathbb{{R}}^{{{2 * mapping_size}}}$",
        ha="center", va="center", fontsize=9.2, color="#BF360C",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF8E1", edgecolor=e_rff, lw=0.9)
    )

    mlp_box = FancyBboxPatch(
        (5.7, 1.4), 5.6, 4.4,
        boxstyle="round,pad=0.1,rounding_size=0.18",
        facecolor=c_mlp, edgecolor=e_mlp, lw=1.5, zorder=2
    )
    ax.add_patch(mlp_box)
    ax.text(
        8.5, 6.1,
        f"Trainable MLP Backbone ({hidden_layers} $\\times$ {hidden_neurons}, Tanh)",
        ha="center", va="bottom", fontsize=10, fontweight="bold", color=e_mlp
    )

    layer_xs = np.linspace(6.4, 10.6, hidden_layers)
    node_ys = [4.9, 4.15, 3.4, 2.35]
    all_layer_coords = []

    for l_idx, lx in enumerate(layer_xs):
        coords = []
        for ny in node_ys:
            circ = Circle((lx, ny), 0.21, facecolor="white", edgecolor=e_mlp, lw=1.3, zorder=4)
            ax.add_patch(circ)
            coords.append((lx, ny))
        ax.text(lx, 2.88, "$\\vdots$", ha="center", va="center", fontsize=12, fontweight="bold", color=e_mlp, zorder=4)
        ax.text(lx, 1.72, f"H{l_idx + 1}\n({hidden_neurons})", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1B5E20", zorder=4)
        all_layer_coords.append(coords)

    for l_idx in range(hidden_layers - 1):
        for x1, y1 in all_layer_coords[l_idx]:
            for x2, y2 in all_layer_coords[l_idx + 1]:
                ax.plot([x1 + 0.21, x2 - 0.21], [y1, y2], color="#81C784", lw=0.65, alpha=0.75, zorder=3)

    out_box = FancyBboxPatch(
        (12.0, 2.4), 1.5, 2.4,
        boxstyle="round,pad=0.1,rounding_size=0.15",
        facecolor=c_out, edgecolor=e_out, lw=1.5, zorder=2
    )
    ax.add_patch(out_box)
    ax.text(12.75, 5.15, "Output\n($\\mathbb{R}^1$)", ha="center", va="bottom", fontsize=10, fontweight="bold", color=e_out)

    out_circ = Circle((12.75, y_center), 0.3, facecolor="white", edgecolor=e_out, lw=1.5, zorder=4)
    ax.add_patch(out_circ)
    ax.text(12.75, y_center, "$\\tilde{A}_z$", ha="center", va="center", fontsize=12, fontweight="bold", color="#4A148C", zorder=5)

    for y_in in input_ys:
        for y_target in [3.65, 2.15]:
            arrow = FancyArrowPatch(
                (1.36, y_in), (2.72, y_target),
                arrowstyle="-|>", mutation_scale=11, lw=1.1, color="#546E7A", zorder=3
            )
            ax.add_patch(arrow)

    arrow_b_sin = FancyArrowPatch((3.75, 4.7), (3.75, 4.18), arrowstyle="-|>", mutation_scale=10, lw=1.1, color=e_rff, zorder=4)
    ax.add_patch(arrow_b_sin)

    for y_src in [3.65, 2.15]:
        for _, y_dst in all_layer_coords[0]:
            arrow = FancyArrowPatch(
                (4.78, y_src), (all_layer_coords[0][0][0] - 0.22, y_dst),
                arrowstyle="-|>", mutation_scale=9, lw=0.8, color="#FB8C00", alpha=0.8, zorder=3
            )
            ax.add_patch(arrow)

    for _, y_src in all_layer_coords[-1]:
        arrow = FancyArrowPatch(
            (all_layer_coords[-1][0][0] + 0.22, y_src), (12.43, y_center),
            arrowstyle="-|>", mutation_scale=11, lw=1.0, color="#66BB6A", zorder=3
        )
        ax.add_patch(arrow)

    ax.set_title(
        "Sub-Network Architecture with Random Fourier Feature (RFF) Embedding",
        fontsize=12.5, fontweight="bold", pad=12, color="#212121"
    )

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Saved sub-network architecture diagram to: {save_path}")
    plt.show()


if __name__ == "__main__":
    draw_rff_subnetwork_architecture(
        mapping_size=128,
        sigma=1.2,
        hidden_layers=4,
        hidden_neurons=64,
        save_path="rff_subnetwork_architecture.png"
    )