import torch
from training_engine.resolve_domain_net_key import resolve_domain_net_key


class EmpiricalNTKTracker:
    def __init__(self, electro_magnetic_pinn):
        self.pinn = electro_magnetic_pinn
        self.weights = {}
        self.last_traces = {}
        self.last_domain_if_traces = {}
        self.last_per_net_if_traces = {}
        self.last_spectrum = {}
        self.last_gram_snapshot = {}
        self.history = {
            "steps": [],
            "traces": {},
            "weights": {},
            "spectrum": []
        }

    def _get_all_trainable_params(self, model):
        params = []
        param_slices = {}
        offset = 0
        for nk, net in model.networks.items():
            net_params = [p for p in net.parameters() if p.requires_grad]
            numel = sum(p.numel() for p in net_params)
            param_slices[nk] = (offset, offset + numel, net_params)
            params.extend(net_params)
            offset += numel
        return params, param_slices, offset

    @staticmethod
    def _subsample_points(pts, n_sub):
        if pts is None or pts.shape[0] == 0:
            return None
        if pts.shape[0] <= n_sub:
            return pts.detach().clone().requires_grad_(True)
        idx = torch.randperm(pts.shape[0], device=pts.device)[:n_sub]
        return pts[idx].detach().clone().requires_grad_(True)

    @staticmethod
    def _mean_grad_norm_sq(residuals, params):
        if residuals is None or residuals.numel() == 0 or not params:
            return 0.0
        flat_res = residuals.reshape(-1)
        n_pts = flat_res.shape[0]
        total_sq = 0.0
        for i in range(n_pts):
            grads = torch.autograd.grad(
                outputs=flat_res[i],
                inputs=params,
                retain_graph=True,
                allow_unused=True
            )
            pt_sq = 0.0
            for g in grads:
                if g is not None:
                    pt_sq = pt_sq + float(torch.sum(g.detach() ** 2).item())
            total_sq += pt_sq
        return total_sq / float(n_pts)

    @staticmethod
    def _per_network_grad_norm_sq(residuals, param_slices):
        per_net = {nk: 0.0 for nk in param_slices.keys()}
        if residuals is None or residuals.numel() == 0:
            return per_net

        all_params = []
        owner_map = []
        for nk, (_, _, net_params) in param_slices.items():
            for p in net_params:
                all_params.append(p)
                owner_map.append(nk)

        if not all_params:
            return per_net

        flat_res = residuals.reshape(-1)
        n_pts = flat_res.shape[0]
        for i in range(n_pts):
            grads = torch.autograd.grad(
                outputs=flat_res[i],
                inputs=all_params,
                retain_graph=True,
                allow_unused=True
            )
            for nk, g in zip(owner_map, grads):
                if g is not None:
                    per_net[nk] += float(torch.sum(g.detach() ** 2).item())

        inv_n = 1.0 / float(n_pts)
        for nk in per_net:
            per_net[nk] *= inv_n
        return per_net

    @staticmethod
    def _is_passive_high_mu_domain(domain):
        if domain is None or getattr(domain, "domain_name", "") == "background":
            return False
        mu_r = float(getattr(domain.physics_config, "relative_permeability", 1.0))
        is_nl = bool(getattr(domain.physics_config, "is_nonlinear", False))
        cur = getattr(domain.physics_config, "current", 0.0)
        has_cur = callable(cur) or abs(float(cur)) > 1e-12
        coercive = getattr(domain.physics_config, "coercive", [0.0, 0.0])
        if callable(coercive):
            has_hc = True
        elif isinstance(coercive, (list, tuple)) and len(coercive) >= 2:
            has_hc = (float(coercive[0]) ** 2 + float(coercive[1]) ** 2) > 1e-12
        else:
            has_hc = False
        return (is_nl or mu_r > 10.0) and (not has_cur) and (not has_hc)

    def _collect_residual_groups(self, domains_data, n_sub):
        model = self.pinn.pinn_architecture_instance
        sim_domain = self.pinn.simulation_domain_engine_instance
        bg_domain = sim_domain.background_domain
        pde_eval = self.pinn.maxwell_pde_loss_instance
        if_eval = self.pinn.interface_loss_instance
        device = next(model.parameters()).device

        domains_dict = domains_data.get("domains", domains_data)
        shared_dict = domains_data.get("shared_interfaces", {})

        pde_residuals = {}
        az_res_list = []
        bn_res_list = []
        ht_res_list = []

        for key, data in domains_dict.items():
            domain = data["domain_object"]
            net_key = resolve_domain_net_key(domain, model)
            pts_sub = self._subsample_points(data.get("interior_points"), n_sub)
            if pts_sub is not None and pts_sub.shape[0] > 0:
                pts_sub = pts_sub.to(device).detach().clone().requires_grad_(True)
                az_star = model.forward_network(net_key, pts_sub)
                nu_star_net = model.forward_nu_network(net_key, pts_sub) if net_key in model.nu_networks else None
                with torch.no_grad():
                    nu_phys = domain.evaluate_reluctivity(pts_sub, is_nonlinear=False).to(device)
                    hx, hy = domain.evaluate_magnetization_vector(pts_sub)
                    hx, hy = hx.to(device), hy.to(device)
                    jz = domain.evaluate_current_density(pts_sub).to(device)
                res_pde = pde_eval.compute_linear_pde_residual(
                    xy=pts_sub, A_z_star=az_star, nu_phys=nu_phys,
                    J_z=jz, H_cx=hx, H_cy=hy, nu_star_net=nu_star_net
                )
                pde_residuals[net_key] = (domain, res_pde.reshape(-1))

            outer_pts = data.get("outer_surface_points", data.get("surface_points"))
            if outer_pts is not None and outer_pts.shape[0] > 0 and net_key != "background":
                s_sub = self._subsample_points(outer_pts.to(device), max(8, n_sub // 2))
                if s_sub is not None and s_sub.shape[0] > 0:
                    e_az, e_bn, e_ht = if_eval.compute_pointwise_pair_components(
                        key_a=net_key, domain_a=domain,
                        key_b="background", domain_b=bg_domain,
                        pts=s_sub
                    )
                    az_res_list.append(torch.sqrt(torch.clamp(e_az, min=1e-18)).reshape(-1))
                    bn_res_list.append(torch.sqrt(torch.clamp(e_bn, min=1e-18)).reshape(-1))
                    ht_res_list.append(torch.sqrt(torch.clamp(e_ht, min=1e-18)).reshape(-1))

        for _, pair_data in shared_dict.items():
            if_pts = pair_data.get("interface_points")
            if if_pts is not None and if_pts.shape[0] > 0:
                if_sub = self._subsample_points(if_pts.to(device), max(8, n_sub // 2))
                if if_sub is not None and if_sub.shape[0] > 0:
                    e_az, e_bn, e_ht = if_eval.compute_pointwise_pair_components(
                        key_a=pair_data["key_a"], domain_a=pair_data["domain_a"],
                        key_b=pair_data["key_b"], domain_b=pair_data["domain_b"],
                        pts=if_sub
                    )
                    az_res_list.append(torch.sqrt(torch.clamp(e_az, min=1e-18)).reshape(-1))
                    bn_res_list.append(torch.sqrt(torch.clamp(e_bn, min=1e-18)).reshape(-1))
                    ht_res_list.append(torch.sqrt(torch.clamp(e_ht, min=1e-18)).reshape(-1))

        bc_res = None
        boundary_obj = getattr(sim_domain, "boundary", None)
        bc_pts = domains_data.get("boundary_points")
        if boundary_obj is not None and bc_pts is not None and bc_pts.shape[0] > 0:
            bc_sub = self._subsample_points(bc_pts.to(device), n_sub)
            if bc_sub is not None and bc_sub.shape[0] > 0:
                pot_val_star = float(getattr(boundary_obj.physics_config, "potential_value", 0.0)) / max(sim_domain.A0, 1e-12)
                with torch.no_grad():
                    phys_props = sim_domain.evaluate_global_physical_properties(bc_sub)
                    mat_id = phys_props["material_classification"].view(-1)
                bc_parts = []
                for domain in sim_domain.domains_list:
                    net_key = resolve_domain_net_key(domain, model)
                    mask = (mat_id == float(domain.domain_id))
                    if mask.any():
                        pred_bc = model.forward_network(net_key, bc_sub[mask])
                        bc_parts.append((pred_bc - pot_val_star).reshape(-1))
                if bc_parts:
                    bc_res = torch.cat(bc_parts, dim=0)

        interface_residuals = {
            "interface_Az": torch.cat(az_res_list, dim=0) if az_res_list else None,
            "interface_Bn": torch.cat(bn_res_list, dim=0) if bn_res_list else None,
            "interface_Ht": torch.cat(ht_res_list, dim=0) if ht_res_list else None,
        }
        return pde_residuals, interface_residuals, bc_res

    def evaluate_ntk_traces(self, domains_data, subsample_size=None, compute_spectrum=False, save_gram_snapshot=False):
        model = self.pinn.pinn_architecture_instance
        t_cfg = getattr(self.pinn, "training_config", None)
        n_sub = int(subsample_size) if subsample_size is not None else int(getattr(t_cfg, "ntk_subsample_size", 48))

        was_training = model.training
        model.eval()

        with torch.enable_grad():
            params, param_slices, total_params = self._get_all_trainable_params(model)
            pde_residuals, interface_residuals, bc_res = self._collect_residual_groups(domains_data, n_sub)

            traces = {}
            domain_if_traces = {nk: 0.0 for nk in param_slices.keys()}
            per_net_if_traces = {}

            for nk, (domain, res_pde) in pde_residuals.items():
                _, _, net_params = param_slices[nk]
                tr_val = self._mean_grad_norm_sq(res_pde, net_params)
                traces[f"pde:{nk}"] = tr_val

            for if_name, res_if in interface_residuals.items():
                if res_if is not None and res_if.numel() > 0:
                    per_net = self._per_network_grad_norm_sq(res_if, param_slices)
                    per_net_if_traces[if_name] = per_net
                    traces[if_name] = sum(per_net.values())
                    for nk, val in per_net.items():
                        domain_if_traces[nk] += val
                else:
                    per_net_if_traces[if_name] = {nk: 0.0 for nk in param_slices.keys()}
                    traces[if_name] = 0.0

            if bc_res is not None and bc_res.numel() > 0:
                traces["boundary"] = self._mean_grad_norm_sq(bc_res, params)
            else:
                traces["boundary"] = 0.0

            spectrum_info = {}
            if (compute_spectrum or save_gram_snapshot) and total_params > 0:
                spec_cap = max(8, min(16, n_sub // 3))
                res_chunks = []
                block_labels = []
                block_sizes = []

                for nk, (dom, res_pde) in pde_residuals.items():
                    chunk = res_pde[:spec_cap]
                    if chunk.numel() > 0:
                        res_chunks.append(chunk)
                        d_lbl = getattr(dom, "domain_name", nk) if dom is not None else nk
                        block_labels.append(f"PDE:{d_lbl}")
                        block_sizes.append(int(chunk.numel()))

                for if_name, res_if in interface_residuals.items():
                    if res_if is not None and res_if.numel() > 0:
                        chunk = res_if[:spec_cap]
                        res_chunks.append(chunk)
                        block_labels.append(if_name.replace("interface_", "IF:"))
                        block_sizes.append(int(chunk.numel()))

                if bc_res is not None and bc_res.numel() > 0:
                    chunk = bc_res[:spec_cap]
                    res_chunks.append(chunk)
                    block_labels.append("BC")
                    block_sizes.append(int(chunk.numel()))

                if res_chunks:
                    r_vec = torch.cat(res_chunks, dim=0)
                    m_rows = r_vec.shape[0]
                    jac_rows = []
                    for i in range(m_rows):
                        grads = torch.autograd.grad(
                            outputs=r_vec[i],
                            inputs=params,
                            retain_graph=True,
                            allow_unused=True
                        )
                        flat_g = torch.cat([
                            (g.detach().reshape(-1) if g is not None else torch.zeros(p.numel(), device=p.device))
                            for g, p in zip(grads, params)
                        ])
                        jac_rows.append(flat_g)
                    J = torch.stack(jac_rows, dim=0)
                    K_mat = J @ J.T
                    eigvals = torch.linalg.eigvalsh(K_mat)
                    eigvals_pos = torch.clamp(eigvals, min=1e-12)
                    eig_desc = eigvals_pos.flip(0)
                    max_eig = float(eig_desc[0].item())
                    min_eig = float(eig_desc[-1].item())
                    spectrum_info = {
                        "max_eigenvalue": max_eig,
                        "min_eigenvalue": min_eig,
                        "condition_number": max_eig / max(min_eig, 1e-12),
                        "trace_gram": float(torch.trace(K_mat).item()),
                        "all_eigenvalues": [float(v) for v in eig_desc.tolist()],
                        "top_eigenvalues": [float(v) for v in eig_desc[:5].tolist()]
                    }

                    if save_gram_snapshot:
                        diag_k = torch.sqrt(torch.clamp(torch.diag(K_mat), min=1e-18))
                        K_cos = K_mat / (diag_k.unsqueeze(1) * diag_k.unsqueeze(0))
                        K_cos = torch.clamp(K_cos, -1.0, 1.0)
                        self.last_gram_snapshot = {
                            "K_raw": K_mat.detach().cpu().numpy(),
                            "K_cosine": K_cos.detach().cpu().numpy(),
                            "block_labels": block_labels,
                            "block_sizes": block_sizes,
                            "eigenvalues": spectrum_info["all_eigenvalues"]
                        }

        self.last_traces = traces
        self.last_domain_if_traces = domain_if_traces
        self.last_per_net_if_traces = per_net_if_traces
        if spectrum_info:
            self.last_spectrum = spectrum_info

        if was_training:
            model.train()

        return traces, domain_if_traces, spectrum_info

    def update_weights(self, domains_data, step=0):
        t_cfg = getattr(self.pinn, "training_config", None)
        n_sub = int(getattr(t_cfg, "ntk_subsample_size", 48))
        mode = str(getattr(t_cfg, "ntk_balancing_mode", "per_network")).lower()
        ema_beta = float(getattr(t_cfg, "ntk_ema_beta", 0.25))
        w_min = float(getattr(t_cfg, "ntk_min_weight", 0.05))
        w_max = float(getattr(t_cfg, "ntk_max_weight", 500.0))
        coupling_floor = float(getattr(t_cfg, "ntk_interface_coupling_floor", 2.0))
        passive_pde_cap = float(getattr(t_cfg, "ntk_passive_core_pde_max_weight", 1.0))
        compute_spec = bool(getattr(t_cfg, "ntk_compute_spectrum", True))

        traces, domain_if_traces, spectrum_info = self.evaluate_ntk_traces(
            domains_data=domains_data,
            subsample_size=n_sub,
            compute_spectrum=compute_spec,
            save_gram_snapshot=compute_spec
        )

        model = self.pinn.pinn_architecture_instance
        domain_map = getattr(model, "domain_map", {}) if model is not None else {}

        active_traces = []
        for k, v in traces.items():
            if v <= 1e-14:
                continue
            if k.startswith("pde:"):
                nk = k.split(":", 1)[1]
                if self._is_passive_high_mu_domain(domain_map.get(nk)):
                    continue
            active_traces.append(v)

        if not active_traces:
            active_traces = [v for v in traces.values() if v > 1e-14]
        if not active_traces:
            return self.weights

        ref_trace = sum(active_traces) / float(len(active_traces))
        raw_targets = {}

        for k, tr_val in traces.items():
            if k.startswith("pde:"):
                nk = k.split(":", 1)[1]
                dom = domain_map.get(nk)
                if self._is_passive_high_mu_domain(dom):
                    tr_if_dom = domain_if_traces.get(nk, 0.0)
                    if tr_val > 1e-14 and tr_if_dom > 1e-14:
                        ratio_w = tr_if_dom / (coupling_floor * tr_val)
                        raw_targets[k] = max(w_min, min(passive_pde_cap, ratio_w))
                    else:
                        raw_targets[k] = min(passive_pde_cap, 1.0)
                else:
                    if tr_val > 1e-14:
                        raw_targets[k] = max(w_min, min(w_max, ref_trace / tr_val))
                    else:
                        raw_targets[k] = self.weights.get(k, 1.0)
            else:
                if tr_val > 1e-14:
                    raw_targets[k] = max(w_min, min(w_max, ref_trace / tr_val))
                else:
                    raw_targets[k] = self.weights.get(k, 1.0)

        if mode in ("per_network", "coupled_interface"):
            passive_keys = [
                nk for nk, dom in domain_map.items()
                if self._is_passive_high_mu_domain(dom)
            ]
            for if_name in ("interface_Az", "interface_Bn", "interface_Ht"):
                per_net_map = self.last_per_net_if_traces.get(if_name, {})
                for nk in passive_keys:
                    tr_pde_core = traces.get(f"pde:{nk}", 0.0)
                    tr_if_core = per_net_map.get(nk, 0.0)
                    w_pde_core = raw_targets.get(f"pde:{nk}", 1.0)
                    if tr_pde_core > 1e-14 and tr_if_core > 1e-14:
                        req_if_w = (coupling_floor * w_pde_core * tr_pde_core) / tr_if_core
                        raw_targets[if_name] = max(
                            raw_targets.get(if_name, 1.0),
                            min(w_max, req_if_w)
                        )

        for k, target_w in raw_targets.items():
            if k not in self.weights:
                self.weights[k] = target_w
            else:
                self.weights[k] = (1.0 - ema_beta) * self.weights[k] + ema_beta * target_w

        self.history["steps"].append(int(step))
        for k, v in traces.items():
            self.history["traces"].setdefault(k, []).append(float(v))
        for k, v in self.weights.items():
            self.history["weights"].setdefault(k, []).append(float(v))
        if spectrum_info:
            self.history["spectrum"].append({"step": int(step), **spectrum_info})

        return self.weights

    def format_diagnostics_summary(self):
        if not self.last_traces:
            return ""
        model = self.pinn.pinn_architecture_instance
        domain_map = getattr(model, "domain_map", {}) if model is not None else {}

        parts = []
        for k, tr_v in self.last_traces.items():
            if k.startswith("pde:"):
                nk = k.split(":", 1)[1]
                dom = domain_map.get(nk)
                lbl = f"pde_{getattr(dom, 'domain_name', nk)}"
            else:
                lbl = k
            w_v = self.weights.get(k, 1.0)
            parts.append(f"{lbl}:Tr={tr_v:.2e}/w={w_v:.2f}")
        return ", ".join(parts)

    def state_dict(self):
        return {
            "weights": dict(self.weights),
            "last_traces": dict(self.last_traces),
            "last_domain_if_traces": dict(self.last_domain_if_traces),
            "last_per_net_if_traces": {k: dict(v) for k, v in self.last_per_net_if_traces.items()},
            "last_spectrum": dict(self.last_spectrum),
            "last_gram_snapshot": dict(self.last_gram_snapshot),
            "history": {
                "steps": list(self.history["steps"]),
                "traces": {k: list(v) for k, v in self.history["traces"].items()},
                "weights": {k: list(v) for k, v in self.history["weights"].items()},
                "spectrum": list(self.history["spectrum"]),
            }
        }

    def load_state_dict(self, state):
        if not state:
            return
        self.weights = dict(state.get("weights", {}))
        self.last_traces = dict(state.get("last_traces", {}))
        self.last_domain_if_traces = dict(state.get("last_domain_if_traces", {}))
        self.last_per_net_if_traces = {k: dict(v) for k, v in state.get("last_per_net_if_traces", {}).items()}
        self.last_spectrum = dict(state.get("last_spectrum", {}))
        self.last_gram_snapshot = dict(state.get("last_gram_snapshot", {}))
        hist = state.get("history", {})
        self.history = {
            "steps": list(hist.get("steps", [])),
            "traces": {k: list(v) for k, v in hist.get("traces", {}).items()},
            "weights": {k: list(v) for k, v in hist.get("weights", {}).items()},
            "spectrum": list(hist.get("spectrum", [])),
        }
