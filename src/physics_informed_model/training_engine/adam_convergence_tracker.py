import torch
from training_engine.resolve_domain_net_key import resolve_domain_net_key


class AdamConvergenceTracker:
    def __init__(
        self,
        electro_magnetic_pinn,
        points_per_domain=2000,
        metric="B",
        tolerance=1e-3,
        patience=1,
        eval_initial_snapshot=False,
        eps=1e-12
    ):
        self.pinn = electro_magnetic_pinn
        self.points_per_domain = int(points_per_domain)
        self.metric = str(metric).lower()
        self.tolerance = float(tolerance)
        self.patience = max(int(patience), 1)
        self.eval_initial_snapshot = bool(eval_initial_snapshot)
        self.eps = float(eps)

        self.eval_points = {}
        self.domain_names = {}
        self.prev_az = {}
        self.prev_b = {}
        self.patience_counter = 0
        self.history = []

    def initialize(self):
        sim_domain = self.pinn.simulation_domain_engine_instance
        model = self.pinn.pinn_architecture_instance
        sampler = self.pinn.collocation_sampler_instance
        device = next(model.parameters()).device
        bb = (sim_domain.x_boundaries_tuple, sim_domain.y_boundaries_tuple)

        self.eval_points.clear()
        self.domain_names.clear()
        self.prev_az.clear()
        self.prev_b.clear()
        self.patience_counter = 0
        self.history.clear()

        for domain in sim_domain.domains_list:
            d_name = getattr(domain, "domain_name", "")
            net_key = resolve_domain_net_key(domain, model)
            if d_name == "background":
                pts = sampler.sample_background_interior_points(
                    sim_domain, self.points_per_domain
                ).to(device).detach()
            else:
                pts = sampler.sample_domain_interior_points(
                    domain, bb, self.points_per_domain
                ).to(device).detach()

            if pts.shape[0] > 0:
                self.eval_points[net_key] = pts
                self.domain_names[net_key] = d_name if d_name else net_key

    @staticmethod
    def relative_l2(current_tensor, reference_tensor, eps=1e-12):
        curr = current_tensor.reshape(-1)
        ref = reference_tensor.reshape(-1)
        num = torch.linalg.norm(curr - ref)
        den = torch.linalg.norm(ref)
        return (num / (den + eps)).item()

    def _evaluate_domain_fields(self, net_key, pts):
        model = self.pinn.pinn_architecture_instance
        sim_domain = self.pinn.simulation_domain_engine_instance
        pts_grad = pts.detach().clone().requires_grad_(True)
        az_star = model.forward_network(net_key, pts_grad)
        grad_az = torch.autograd.grad(
            outputs=az_star,
            inputs=pts_grad,
            grad_outputs=torch.ones_like(az_star),
            create_graph=False
        )[0]
        bx_star = grad_az[:, 1:2] * sim_domain.L0
        by_star = -grad_az[:, 0:1] * sim_domain.L0
        b_star = torch.cat([bx_star, by_star], dim=-1)
        return az_star.detach(), b_star.detach()

    def reset_anchors(self, record_initial=None):
        if not self.eval_points:
            self.initialize()

        self.prev_az.clear()
        self.prev_b.clear()
        self.patience_counter = 0

        use_initial = self.eval_initial_snapshot if record_initial is None else bool(record_initial)
        if use_initial:
            model = self.pinn.pinn_architecture_instance
            was_training = model.training
            model.eval()
            for net_key, pts in self.eval_points.items():
                az_curr, b_curr = self._evaluate_domain_fields(net_key, pts)
                self.prev_az[net_key] = az_curr
                self.prev_b[net_key] = b_curr
            if was_training:
                model.train()

    def evaluate_step(self, global_step, stage_epoch):
        if not self.eval_points:
            self.initialize()

        model = self.pinn.pinn_architecture_instance
        was_training = model.training
        model.eval()

        has_anchor = all(k in self.prev_az and k in self.prev_b for k in self.eval_points.keys())
        if not has_anchor:
            for net_key, pts in self.eval_points.items():
                az_curr, b_curr = self._evaluate_domain_fields(net_key, pts)
                self.prev_az[net_key] = az_curr
                self.prev_b[net_key] = b_curr
            print(
                f"Adam L2 evaluation (step {global_step:05d}, stage epoch {stage_epoch:05d}): "
                f"recorded initial reference field snapshot across {len(self.eval_points)} domains."
            )
            if was_training:
                model.train()
            return False, None, {}

        per_domain_metrics = {}
        global_max_az = 0.0
        global_max_b = 0.0

        for net_key, pts in self.eval_points.items():
            az_curr, b_curr = self._evaluate_domain_fields(net_key, pts)
            rel_az = self.relative_l2(az_curr, self.prev_az[net_key], self.eps)
            rel_b = self.relative_l2(b_curr, self.prev_b[net_key], self.eps)

            self.prev_az[net_key] = az_curr
            self.prev_b[net_key] = b_curr

            d_name = self.domain_names.get(net_key, net_key)
            per_domain_metrics[d_name] = {
                "adam_rel_l2_az": rel_az,
                "adam_rel_l2_b": rel_b
            }
            global_max_az = max(global_max_az, rel_az)
            global_max_b = max(global_max_b, rel_b)

            print(
                f"Adam L2 evaluation (epoch {stage_epoch:05d}, domain '{d_name}'): "
                f"relative L2(Az) = {rel_az:.4e} ({rel_az * 100.0:.2f}%), "
                f"relative L2(B) = {rel_b:.4e} ({rel_b * 100.0:.2f}%)."
            )

        if self.metric == "az":
            monitored_val = global_max_az
        elif self.metric == "both":
            monitored_val = max(global_max_az, global_max_b)
        else:
            monitored_val = global_max_b

        if monitored_val < self.tolerance:
            self.patience_counter += 1
        else:
            self.patience_counter = 0

        should_stop = self.patience_counter >= self.patience

        self.history.append({
            "global_step": int(global_step),
            "stage_epoch": int(stage_epoch),
            "max_rel_l2_az": float(global_max_az),
            "max_rel_l2_b": float(global_max_b),
            "monitored_metric": self.metric,
            "monitored_value": float(monitored_val),
            "patience_counter": int(self.patience_counter),
            "per_domain": per_domain_metrics
        })

        print(
            f"Adam L2 summary (epoch {stage_epoch:05d}): "
            f"max relative L2(Az) = {global_max_az:.4e}, max relative L2(B) = {global_max_b:.4e}, "
            f"monitored metric ({self.metric}) = {monitored_val:.4e} (tolerance = {self.tolerance:.4e}, "
            f"patience = {self.patience_counter}/{self.patience})."
        )

        if was_training:
            model.train()

        return should_stop, monitored_val, per_domain_metrics

    def state_dict(self):
        return {
            "points_per_domain": int(self.points_per_domain),
            "metric": str(self.metric),
            "tolerance": float(self.tolerance),
            "patience": int(self.patience),
            "eval_initial_snapshot": bool(self.eval_initial_snapshot),
            "eps": float(self.eps),
            "eval_points": {k: v.detach().cpu() for k, v in self.eval_points.items()},
            "domain_names": dict(self.domain_names),
            "prev_az": {k: v.detach().cpu() for k, v in self.prev_az.items()},
            "prev_b": {k: v.detach().cpu() for k, v in self.prev_b.items()},
            "patience_counter": int(self.patience_counter),
            "history": list(self.history)
        }

    def load_state_dict(self, state):
        if not state:
            return
        model = self.pinn.pinn_architecture_instance
        device = next(model.parameters()).device if model is not None else torch.device("cpu")
        self.points_per_domain = int(state.get("points_per_domain", self.points_per_domain))
        self.metric = str(state.get("metric", self.metric)).lower()
        self.tolerance = float(state.get("tolerance", self.tolerance))
        self.patience = max(int(state.get("patience", self.patience)), 1)
        self.eval_initial_snapshot = bool(state.get("eval_initial_snapshot", self.eval_initial_snapshot))
        self.eps = float(state.get("eps", self.eps))
        self.eval_points = {k: v.to(device) for k, v in state.get("eval_points", {}).items()}
        self.domain_names = dict(state.get("domain_names", {}))
        self.prev_az = {k: v.to(device) for k, v in state.get("prev_az", {}).items()}
        self.prev_b = {k: v.to(device) for k, v in state.get("prev_b", {}).items()}
        self.patience_counter = int(state.get("patience_counter", 0))
        self.history = list(state.get("history", []))
