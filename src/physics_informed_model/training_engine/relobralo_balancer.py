import math
import random


class ReLoBRaLoBalancer:
    def __init__(
        self,
        keys=("loss_pde", "loss_a", "loss_bn", "loss_ht"),
        enabled_keys=None,
        alpha=0.999,
        temperature=0.1,
        rho=0.999,
        anchor_step=200,
        eps=1e-12,
        use_log_loss=False,
        log_ema_beta=0.99,
        min_weight=None,
        max_weight=None
    ):
        self.keys = tuple(keys)
        self.enabled_keys = set(enabled_keys) if enabled_keys is not None else set(self.keys)
        self.alpha = float(alpha)
        self.temperature = float(temperature)
        self.rho = float(rho)
        self.anchor_step = max(int(anchor_step), 0)
        self.eps = float(eps)
        self.use_log_loss = bool(use_log_loss)
        self.log_ema_beta = float(log_ema_beta)
        self.min_weight = float(min_weight) if min_weight is not None else None
        self.max_weight = float(max_weight) if max_weight is not None else None

        self.lambdas = {k: 1.0 for k in self.keys}
        self.loss_init = None
        self.loss_prev = None
        self.log_ema = None
        self.step_count = 0

    def _to_scalar(self, val):
        if hasattr(val, "detach"):
            return float(val.detach().item())
        return float(val)

    def _scaled_softmax(self, ratios):
        k_count = len(ratios)
        if k_count == 0:
            return []
        if k_count == 1:
            return [1.0]
        tau = max(self.temperature, self.eps)
        scaled = [max(-50.0, min(50.0, r / tau)) for r in ratios]
        max_val = max(scaled)
        exps = [math.exp(s - max_val) for s in scaled]
        sum_exp = max(sum(exps), self.eps)
        base_weights = [float(k_count) * (e / sum_exp) for e in exps]

        if self.max_weight is not None and self.max_weight > 1.0:
            gamma = math.log(self.max_weight) / math.log(float(k_count))
            base_weights = [
                (max(w, 0.0) ** gamma) for w in base_weights
            ]

        result = []
        for w in base_weights:
            val = float(w)
            if self.min_weight is not None:
                val = max(val, self.min_weight)
            if self.max_weight is not None:
                val = min(val, self.max_weight)
            result.append(val)
        return result

    def reset_anchors(self, reset_weights=False):
        self.loss_init = None
        self.loss_prev = None
        self.log_ema = None
        self.step_count = 0
        if reset_weights:
            self.lambdas = {k: 1.0 for k in self.keys}

    def get_weights(self, keys=None):
        target_keys = tuple(keys) if keys is not None else self.keys
        return {k: float(self.lambdas.get(k, 1.0)) for k in target_keys}

    def _update_log_ema(self, current_vals, current_keys):
        if self.log_ema is None:
            self.log_ema = {}
        beta = min(max(self.log_ema_beta, 0.0), 1.0)
        for k in current_keys:
            z_t = math.log(max(current_vals[k], self.eps))
            if k not in self.log_ema:
                self.log_ema[k] = z_t
            else:
                self.log_ema[k] = beta * self.log_ema[k] + (1.0 - beta) * z_t

    def _update_log_scale(self, current_vals, current_keys, is_resampling_step):
        if is_resampling_step and self.log_ema is not None:
            for k in current_keys:
                if k not in self.enabled_keys:
                    self.lambdas[k] = 1.0
            self.loss_prev = dict(self.log_ema)
            self.step_count += 1
            return self.get_weights(current_keys)

        self._update_log_ema(current_vals, current_keys)

        if self.step_count < self.anchor_step:
            for k in current_keys:
                self.lambdas[k] = 1.0
            self.step_count += 1
            return self.get_weights(current_keys)

        if self.step_count == self.anchor_step or self.loss_init is None or self.loss_prev is None:
            for k in current_keys:
                self.lambdas[k] = 1.0
            self.loss_init = dict(self.log_ema)
            self.loss_prev = dict(self.log_ema)
            self.step_count += 1
            return self.get_weights(current_keys)

        for k in current_keys:
            if k not in self.loss_init:
                self.loss_init[k] = self.log_ema[k]
            if k not in self.loss_prev:
                self.loss_prev[k] = self.log_ema[k]

        active_keys = [
            k for k in current_keys
            if k in self.enabled_keys and current_vals[k] > self.eps
        ]
        if len(active_keys) <= 1:
            for k in current_keys:
                self.lambdas[k] = 1.0
            self.loss_prev = dict(self.log_ema)
            self.step_count += 1
            return self.get_weights(current_keys)

        delta_short = [self.log_ema[k] - self.loss_prev[k] for k in active_keys]
        delta_long = [self.log_ema[k] - self.loss_init[k] for k in active_keys]

        hat_short = self._scaled_softmax(delta_short)
        hat_long = self._scaled_softmax(delta_long)

        w_long = min(max(1.0 - self.rho, 0.0), 1.0)

        for idx, k in enumerate(active_keys):
            prev_lambda = float(self.lambdas.get(k, 1.0))
            target_lambda = w_long * hat_long[idx] + (1.0 - w_long) * hat_short[idx]
            new_lambda = self.alpha * prev_lambda + (1.0 - self.alpha) * target_lambda
            if self.min_weight is not None:
                new_lambda = max(new_lambda, self.min_weight)
            if self.max_weight is not None:
                new_lambda = min(new_lambda, self.max_weight)
            self.lambdas[k] = float(new_lambda)

        for k in current_keys:
            if k not in active_keys:
                self.lambdas[k] = 1.0

        self.loss_prev = dict(self.log_ema)
        self.step_count += 1
        return self.get_weights(current_keys)

    def update(self, losses_dict, is_resampling_step=False):
        current_keys = tuple(losses_dict.keys())
        for k in current_keys:
            if k not in self.lambdas:
                self.lambdas[k] = 1.0

        current_vals = {k: self._to_scalar(losses_dict[k]) for k in current_keys}

        for v in current_vals.values():
            if not math.isfinite(v):
                return self.get_weights(current_keys)

        if self.use_log_loss:
            return self._update_log_scale(current_vals, current_keys, is_resampling_step)

        if self.step_count < self.anchor_step:
            for k in current_keys:
                self.lambdas[k] = 1.0
            self.step_count += 1
            return self.get_weights(current_keys)

        if self.step_count == self.anchor_step or self.loss_init is None or self.loss_prev is None:
            for k in current_keys:
                self.lambdas[k] = 1.0
            self.loss_init = dict(current_vals)
            self.loss_prev = dict(current_vals)
            self.step_count += 1
            return self.get_weights(current_keys)

        for k, v in current_vals.items():
            if k not in self.loss_init or self.loss_init[k] <= self.eps:
                self.loss_init[k] = v
            if k not in self.loss_prev or self.loss_prev[k] <= self.eps:
                self.loss_prev[k] = v

        if is_resampling_step:
            for k in current_keys:
                if k not in self.enabled_keys:
                    self.lambdas[k] = 1.0
            self.loss_prev = dict(current_vals)
            self.step_count += 1
            return self.get_weights(current_keys)

        active_keys = [
            k for k in current_keys
            if k in self.enabled_keys and current_vals[k] > self.eps
        ]
        if len(active_keys) <= 1:
            for k in current_keys:
                self.lambdas[k] = 1.0
            self.loss_prev = dict(current_vals)
            self.step_count += 1
            return self.get_weights(current_keys)

        short_ratios = [
            current_vals[k] / max(self.loss_prev[k], self.eps)
            for k in active_keys
        ]
        long_ratios = [
            current_vals[k] / max(self.loss_init[k], self.eps)
            for k in active_keys
        ]

        hat_short = self._scaled_softmax(short_ratios)
        hat_long = self._scaled_softmax(long_ratios)

        rho_sample = 1.0 if random.random() < self.rho else 0.0

        for idx, k in enumerate(active_keys):
            prev_lambda = float(self.lambdas.get(k, 1.0))
            hist_lambda = rho_sample * prev_lambda + (1.0 - rho_sample) * hat_long[idx]
            new_lambda = self.alpha * hist_lambda + (1.0 - self.alpha) * hat_short[idx]
            if self.min_weight is not None:
                new_lambda = max(new_lambda, self.min_weight)
            if self.max_weight is not None:
                new_lambda = min(new_lambda, self.max_weight)
            self.lambdas[k] = float(new_lambda)

        for k in current_keys:
            if k not in active_keys:
                self.lambdas[k] = 1.0

        self.loss_prev = dict(current_vals)
        self.step_count += 1
        return self.get_weights(current_keys)

    def state_dict(self):
        return {
            "keys": list(self.keys),
            "enabled_keys": list(self.enabled_keys),
            "alpha": self.alpha,
            "temperature": self.temperature,
            "rho": self.rho,
            "anchor_step": int(self.anchor_step),
            "eps": self.eps,
            "use_log_loss": bool(self.use_log_loss),
            "log_ema_beta": float(self.log_ema_beta),
            "min_weight": self.min_weight,
            "max_weight": self.max_weight,
            "lambdas": dict(self.lambdas),
            "loss_init": dict(self.loss_init) if self.loss_init is not None else None,
            "loss_prev": dict(self.loss_prev) if self.loss_prev is not None else None,
            "log_ema": dict(self.log_ema) if self.log_ema is not None else None,
            "step_count": int(self.step_count)
        }

    def load_state_dict(self, state):
        if not state:
            return
        if "keys" in state:
            self.keys = tuple(state["keys"])
        if "enabled_keys" in state and state["enabled_keys"] is not None:
            self.enabled_keys = set(state["enabled_keys"])
        else:
            self.enabled_keys = set(self.keys)
        self.alpha = float(state.get("alpha", self.alpha))
        self.temperature = float(state.get("temperature", self.temperature))
        self.rho = float(state.get("rho", self.rho))
        self.anchor_step = max(int(state.get("anchor_step", self.anchor_step)), 0)
        self.eps = float(state.get("eps", self.eps))
        self.use_log_loss = bool(state.get("use_log_loss", self.use_log_loss))
        self.log_ema_beta = float(state.get("log_ema_beta", self.log_ema_beta))
        self.min_weight = float(state["min_weight"]) if state.get("min_weight") is not None else self.min_weight
        self.max_weight = float(state["max_weight"]) if state.get("max_weight") is not None else self.max_weight
        if "lambdas" in state and state["lambdas"] is not None:
            self.lambdas = {k: float(v) for k, v in state["lambdas"].items()}
        self.loss_init = (
            {k: float(v) for k, v in state["loss_init"].items()}
            if state.get("loss_init") is not None else None
        )
        self.loss_prev = (
            {k: float(v) for k, v in state["loss_prev"].items()}
            if state.get("loss_prev") is not None else None
        )
        self.log_ema = (
            {k: float(v) for k, v in state["log_ema"].items()}
            if state.get("log_ema") is not None else None
        )
        self.step_count = int(state.get("step_count", 0))