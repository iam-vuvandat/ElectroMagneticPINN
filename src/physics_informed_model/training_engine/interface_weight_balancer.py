import math
import torch


class InterfaceWeightBalancer:
    def __init__(
        self,
        ema_beta=0.9,
        update_interval=25,
        min_weight=0.05,
        max_weight=50.0,
        eps=1e-12
    ):
        self.ema_beta = float(ema_beta)
        self.update_interval = max(int(update_interval), 1)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.eps = float(eps)
        self.pair_weights = {}
        self.step_count = 0

    def _compute_grad_norm(self, loss_tensor, params):
        if not isinstance(loss_tensor, torch.Tensor) or not loss_tensor.requires_grad:
            return 0.0
        grads = torch.autograd.grad(
            outputs=loss_tensor,
            inputs=params,
            retain_graph=True,
            allow_unused=True
        )
        sq_sum = 0.0
        for g in grads:
            if g is not None:
                val = float(torch.sum(g.detach() ** 2).item())
                if math.isfinite(val):
                    sq_sum += val
        return math.sqrt(sq_sum)

    def get_pair_weights(self, pair_id, domain_a=None, domain_b=None):
        if pair_id not in self.pair_weights:
            init_az, init_bn, init_ht = 1.0, 1.0, 1.0
            if domain_a is not None and domain_b is not None:
                a_ratio = max(float(domain_a.A0), 1e-12) / max(float(domain_b.A0), 1e-12)
                b_ratio = max(float(domain_a.B0), 1e-12) / max(float(domain_b.B0), 1e-12)
                h_ratio = max(float(domain_a.H0), 1e-12) / max(float(domain_b.H0), 1e-12)
                init_az = min(max(1.0 / math.sqrt(max(a_ratio, 1.0 / a_ratio)), self.min_weight), self.max_weight)
                init_bn = min(max(1.0 / math.sqrt(max(b_ratio, 1.0 / b_ratio)), self.min_weight), self.max_weight)
                init_ht = min(max(1.0 / math.sqrt(max(h_ratio, 1.0 / h_ratio)), self.min_weight), self.max_weight)

            self.pair_weights[pair_id] = {
                "w_az": init_az,
                "w_bn": init_bn,
                "w_ht": init_ht
            }
        return dict(self.pair_weights[pair_id])

    def update(self, pde_loss_tensor, interface_entries, model_networks):
        if not interface_entries:
            return

        should_update = (self.step_count % self.update_interval == 0)
        self.step_count += 1
        if not should_update:
            return

        is_network_dict = hasattr(model_networks, "keys") and hasattr(model_networks, "__getitem__")
        fallback_params = [] if is_network_dict else [p for p in model_networks if p.requires_grad]

        for pair_id, entry in interface_entries.items():
            if is_network_dict:
                key_a = entry.get("key_a")
                key_b = entry.get("key_b")
                pair_params = []
                if key_a in model_networks:
                    pair_params.extend(p for p in model_networks[key_a].parameters() if p.requires_grad)
                if key_b in model_networks and key_b != key_a:
                    pair_params.extend(p for p in model_networks[key_b].parameters() if p.requires_grad)
            else:
                pair_params = fallback_params

            if not pair_params:
                continue

            g_pde = self._compute_grad_norm(pde_loss_tensor, pair_params)
            if g_pde <= self.eps or not math.isfinite(g_pde):
                continue

            cur_w = self.get_pair_weights(pair_id, entry.get("domain_a"), entry.get("domain_b"))
            for comp_key, w_key in (("loss_az", "w_az"), ("loss_bn", "w_bn"), ("loss_ht", "w_ht")):
                loss_comp = entry.get(comp_key)
                g_comp = self._compute_grad_norm(loss_comp, pair_params)
                if g_comp > self.eps and math.isfinite(g_comp):
                    target_w = g_pde / g_comp
                    target_w = min(max(target_w, self.min_weight), self.max_weight)
                    cur_w[w_key] = self.ema_beta * cur_w[w_key] + (1.0 - self.ema_beta) * target_w
            self.pair_weights[pair_id] = cur_w

    def state_dict(self):
        return {
            "ema_beta": self.ema_beta,
            "update_interval": self.update_interval,
            "min_weight": self.min_weight,
            "max_weight": self.max_weight,
            "eps": self.eps,
            "pair_weights": {k: dict(v) for k, v in self.pair_weights.items()},
            "step_count": int(self.step_count)
        }

    def load_state_dict(self, state):
        if not state:
            return
        self.ema_beta = float(state.get("ema_beta", self.ema_beta))
        self.update_interval = int(state.get("update_interval", self.update_interval))
        self.min_weight = float(state.get("min_weight", self.min_weight))
        self.max_weight = float(state.get("max_weight", self.max_weight))
        self.eps = float(state.get("eps", self.eps))
        if "pair_weights" in state and state["pair_weights"] is not None:
            self.pair_weights = {k: dict(v) for k, v in state["pair_weights"].items()}
        self.step_count = int(state.get("step_count", 0))