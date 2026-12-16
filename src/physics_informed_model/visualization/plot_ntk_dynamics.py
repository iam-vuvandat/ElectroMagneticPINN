import os
import numpy as np
import matplotlib.pyplot as plt


def _resolve_readable_label(key, domain_map):
    if key.startswith("pde:"):
        nk = key.split(":", 1)[1]
        dom = domain_map.get(nk)
        d_name = getattr(dom, "domain_name", nk) if dom is not None else nk
        return f"PDE ({d_name})"
    mapping = {
        "interface_Az": r"Interface ($A_z$)",
        "interface_Bn": r"Interface ($B_n$)",
        "interface_Ht": r"Interface ($H_t$)",
        "boundary": "Outer Boundary"
    }
    return mapping.get(key, key)


def plot_ntk_dynamics(pinn_instance, domains_data=None, subsample_size=48, save_path=None, show=True, figsize=(15, 11)):
    if pinn_instance.training_manager_instance is None:
        pinn_instance._build_system()

    tm = pinn_instance.training_manager_instance
    ntk_tracker = getattr(tm, "ntk_tracker", None)
    if ntk_tracker is None:
        raise RuntimeError("EmpiricalNTKTracker is not initialized on TrainingManager.")

    if not ntk_tracker.last_gram_snapshot:
        if domains_data is None:
            domains_data = pinn_instance.collocation_sampler_instance.generate_all_domain_points()
        ntk_tracker.evaluate_ntk_traces(
            domains_data=domains_data,
            subsample_size=subsample_size,
            compute_spectrum=True,
            save_gram_snapshot=True
        )

    hist = ntk_tracker.history
    steps = hist.get("steps", [])
    traces_hist = hist.get("traces", {})
    weights_hist = hist.get("weights", {})
    spectrum_hist = hist.get("spectrum", [])
    gram_snap = ntk_tracker.last_gram_snapshot

    model = pinn_instance.pinn_architecture_instance
    domain_map = getattr(model, "domain_map", {}) if model is not None else {}

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9
    })

    fig, axs = plt.subplots(2, 2, figsize=figsize, dpi=150)

    ax_tr = axs[0, 0]
    if steps and traces_hist:
        for k, vals in traces_hist.items():
            n_len = min(len(steps), len(vals))
            if n_len > 0:
                y_arr = np.maximum(np.asarray(vals[:n_len], dtype=float), 1e-16)
                ax_tr.plot(steps[:n_len], y_arr, marker="o", markersize=2.5, linewidth=1.3, label=_resolve_readable_label(k, domain_map))
        ax_tr.set_yscale("log")
        ax_tr.set_xlabel("Training Step")
        ax_tr.set_ylabel(r"NTK Trace $\mathrm{Tr}(\mathbf{K}_k)$")
        ax_tr.set_title("1. Empirical NTK Trace Evolution", fontweight="bold")
        ax_tr.grid(True, which="both", linestyle="--", alpha=0.3)
        ax_tr.legend(loc="best", fontsize=8, ncol=2)
    else:
        ax_tr.text(0.5, 0.5, "No NTK trace history recorded", ha="center", va="center", transform=ax_tr.transAxes)
        ax_tr.set_title("1. Empirical NTK Trace Evolution", fontweight="bold")

    ax_w = axs[0, 1]
    if steps and weights_hist:
        for k, vals in weights_hist.items():
            n_len = min(len(steps), len(vals))
            if n_len > 0:
                y_arr = np.maximum(np.asarray(vals[:n_len], dtype=float), 1e-6)
                ax_w.plot(steps[:n_len], y_arr, marker="s", markersize=2.5, linewidth=1.3, label=_resolve_readable_label(k, domain_map))
        ax_w.set_yscale("log")
        ax_w.set_xlabel("Training Step")
        ax_w.set_ylabel(r"Adaptive Weight $\lambda_k$")
        ax_w.set_title("2. NTK Adaptive Weights Trajectory", fontweight="bold")
        ax_w.grid(True, which="both", linestyle="--", alpha=0.3)
        ax_w.legend(loc="best", fontsize=8, ncol=2)
    else:
        ax_w.text(0.5, 0.5, "No NTK weight history recorded", ha="center", va="center", transform=ax_w.transAxes)
        ax_w.set_title("2. NTK Adaptive Weights Trajectory", fontweight="bold")

    ax_spec = axs[1, 0]
    if spectrum_hist:
        n_snaps = len(spectrum_hist)
        pick_indices = sorted(list({0, n_snaps // 2, n_snaps - 1}))
        palette = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        for c_idx, s_idx in enumerate(pick_indices):
            entry = spectrum_hist[s_idx]
            eigs = entry.get("all_eigenvalues", entry.get("top_eigenvalues", []))
            if eigs:
                eig_arr = np.maximum(np.asarray(eigs, dtype=float), 1e-12)
                ranks = np.arange(1, len(eig_arr) + 1)
                cond_num = entry.get("condition_number", eig_arr[0] / eig_arr[-1])
                st = entry.get("step", s_idx)
                ax_spec.plot(
                    ranks,
                    eig_arr,
                    marker="o",
                    markersize=3.0,
                    linewidth=1.4,
                    color=palette[c_idx % len(palette)],
                    label=f"Step {st} ($\kappa={cond_num:.1e}$)"
                )
        ax_spec.set_yscale("log")
        ax_spec.set_xlabel("Eigenvalue Index (Descending)")
        ax_spec.set_ylabel(r"Eigenvalue $\sigma_i(\mathbf{K})$")
        ax_spec.set_title("3. NTK Gram Eigenvalue Spectrum", fontweight="bold")
        ax_spec.grid(True, which="both", linestyle="--", alpha=0.3)
        ax_spec.legend(loc="upper right", fontsize=8.5)
    elif gram_snap and gram_snap.get("eigenvalues"):
        eig_arr = np.maximum(np.asarray(gram_snap["eigenvalues"], dtype=float), 1e-12)
        ranks = np.arange(1, len(eig_arr) + 1)
        cond_num = eig_arr[0] / eig_arr[-1]
        ax_spec.plot(ranks, eig_arr, marker="o", markersize=3.0, linewidth=1.4, label=f"Current ($\kappa={cond_num:.1e}$)")
        ax_spec.set_yscale("log")
        ax_spec.set_xlabel("Eigenvalue Index (Descending)")
        ax_spec.set_ylabel(r"Eigenvalue $\sigma_i(\mathbf{K})$")
        ax_spec.set_title("3. NTK Gram Eigenvalue Spectrum", fontweight="bold")
        ax_spec.grid(True, which="both", linestyle="--", alpha=0.3)
        ax_spec.legend(loc="upper right", fontsize=8.5)
    else:
        ax_spec.text(0.5, 0.5, "Enable ntk_compute_spectrum=True to plot spectrum", ha="center", va="center", transform=ax_spec.transAxes)
        ax_spec.set_title("3. NTK Gram Eigenvalue Spectrum", fontweight="bold")

    ax_heat = axs[1, 1]
    if gram_snap and "K_cosine" in gram_snap:
        k_cos = np.asarray(gram_snap["K_cosine"], dtype=float)
        b_labels = gram_snap.get("block_labels", [])
        b_sizes = gram_snap.get("block_sizes", [])

        im = ax_heat.imshow(k_cos, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="equal")
        cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)
        cbar.set_label(r"Cosine Similarity $	ilde{K}_{ij}$")

        if b_sizes and len(b_sizes) == len(b_labels):
            cum_edges = np.cumsum(b_sizes)
            starts = np.concatenate([[0], cum_edges[:-1]])
            centers = 0.5 * (starts + cum_edges - 1)
            for edge in cum_edges[:-1]:
                ax_heat.axhline(edge - 0.5, color="#111111", linewidth=0.8, alpha=0.75)
                ax_heat.axvline(edge - 0.5, color="#111111", linewidth=0.8, alpha=0.75)
            ax_heat.set_xticks(centers)
            ax_heat.set_xticklabels(b_labels, rotation=45, ha="right", fontsize=8)
            ax_heat.set_yticks(centers)
            ax_heat.set_yticklabels(b_labels, fontsize=8)

        ax_heat.set_title("4. Normalized Block-NTK Correlation Matrix", fontweight="bold")
    else:
        ax_heat.text(0.5, 0.5, "No NTK Gram matrix snapshot available", ha="center", va="center", transform=ax_heat.transAxes)
        ax_heat.set_title("4. Normalized Block-NTK Correlation Matrix", fontweight="bold")

    fig.suptitle("Empirical Neural Tangent Kernel (NTK) Dynamics Diagnostics", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"NTK dynamics diagnostic plot saved to: {save_path}")

    if show:
        try:
            from IPython.display import Image, display
            if save_path and os.path.exists(save_path):
                display(Image(filename=save_path))
            else:
                plt.show()
        except Exception:
            plt.show()
    else:
        plt.close(fig)

    return fig, axs
