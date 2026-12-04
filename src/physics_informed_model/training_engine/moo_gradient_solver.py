import math
import random
import torch


class MOOGradientSolver:
    """
    Bộ giải tối ưu hóa đa mục tiêu (Multi-Objective Optimization - MOO)
    độc lập cho từng mạng con trong kiến trúc XPINN-FPI.
    Hỗ trợ:
      - "config": Conflict-Free Inverse Gradients (Liu et al., 2024)
      - "pcgrad": Projecting Conflicting Gradients (Yu et al., 2020)
      - "mgda": Multiple Gradient Descent Algorithm via Frank-Wolfe (Sener & Koltun, 2018)
    """

    def __init__(
        self,
        method="config",
        eps=1e-12,
        rescale_magnitude=True,
        track_effective_weights=True,
        mgda_max_iters=20,
        min_component_weight=1e-4
    ):
        self.method = str(method).lower().strip()
        if self.method not in ("config", "pcgrad", "mgda"):
            raise ValueError(
                f"MOOGradientSolver: phương pháp '{method}' không hợp lệ. "
                f"Chọn một trong: 'config', 'pcgrad', 'mgda'."
            )
        self.eps = float(eps)
        self.rescale_magnitude = bool(rescale_magnitude)
        self.track_effective_weights = bool(track_effective_weights)
        self.mgda_max_iters = max(int(mgda_max_iters), 5)
        self.min_component_weight = float(min_component_weight)
        self.last_effective_weights = {}

    def _flatten_grads(self, grads, params, device, dtype):
        flat_parts = []
        for g, p in zip(grads, params):
            if g is not None:
                flat_parts.append(g.detach().reshape(-1))
            else:
                flat_parts.append(torch.zeros(p.numel(), device=device, dtype=dtype))
        if not flat_parts:
            return torch.zeros(0, device=device, dtype=dtype)
        return torch.cat(flat_parts, dim=0)

    def _assign_flat_grad_to_params(self, flat_grad, params):
        offset = 0
        for p in params:
            numel = p.numel()
            chunk = flat_grad[offset:offset + numel].view_as(p)
            if p.grad is None:
                p.grad = chunk.clone()
            else:
                p.grad.copy_(chunk)
            offset += numel

    def _solve_config_weights(self, G_hat):
        """
        G_hat: tensor kích thước (K, D) chứa K vector gradient đơn vị.
        Tìm vector trọng số w sao cho G_hat @ d = 1_K (hướng đồng thuận không xung đột).
        """
        K = G_hat.shape[0]
        device = G_hat.device
        dtype = G_hat.dtype

        M = G_hat @ G_hat.T  # (K, K)
        # Regularization nhẹ trên đường chéo để chống suy biến hạng
        reg = 1e-6 * torch.eye(K, device=device, dtype=dtype)
        ones = torch.ones((K, 1), device=device, dtype=dtype)

        try:
            w = torch.linalg.solve(M + reg, ones).squeeze(-1)
        except RuntimeError:
            w = (torch.linalg.pinv(M + reg) @ ones).squeeze(-1)

        # Chiếu đảm bảo không có mục tiêu nào nhận trọng số âm quá mức gây triệt tiêu ngược
        w = torch.clamp(w, min=self.min_component_weight)
        w_sum = torch.sum(w)
        if w_sum <= self.eps or not torch.isfinite(w_sum):
            w = torch.full((K,), 1.0 / float(K), device=device, dtype=dtype)
        else:
            w = w / w_sum * float(K)
        return w

    def _solve_mgda_frank_wolfe(self, G_hat):
        """
        Tìm tổ hợp lồi alpha (alpha_i >= 0, sum(alpha_i) = 1) cực tiểu hóa ||sum(alpha_i * g_hat_i)||_2^2
        trên ma trận Gram K x K bằng Frank-Wolfe.
        """
        K = G_hat.shape[0]
        device = G_hat.device
        dtype = G_hat.dtype

        M = G_hat @ G_hat.T  # (K, K)
        alpha = torch.full((K,), 1.0 / float(K), device=device, dtype=dtype)

        for _ in range(self.mgda_max_iters):
            grad_alpha = M @ alpha  # (K,)
            t_idx = int(torch.argmin(grad_alpha).item())
            e_t = torch.zeros(K, device=device, dtype=dtype)
            e_t[t_idx] = 1.0

            diff = e_t - alpha
            denom = torch.dot(diff, M @ diff)
            if denom <= self.eps:
                break
            gamma = torch.clamp(-torch.dot(grad_alpha, diff) / denom, 0.0, 1.0)
            alpha = (1.0 - gamma) * alpha + gamma * e_t
            if gamma <= 1e-6:
                break

        alpha = torch.clamp(alpha, min=self.min_component_weight)
        alpha = alpha / torch.clamp(torch.sum(alpha), min=self.eps) * float(K)
        return alpha

    def _solve_pcgrad_direction(self, grads_list, norms_list):
        """
        Projecting Conflicting Gradients trên tập K vector gradient.
        """
        K = len(grads_list)
        device = grads_list[0].device
        dtype = grads_list[0].dtype

        # Chuẩn hóa đơn vị trước khi chiếu để tránh thành phần có chuẩn lớn áp đảo phép chiếu
        unit_grads = [
            g / max(n, self.eps) for g, n in zip(grads_list, norms_list)
        ]
        proj_grads = [g.clone() for g in unit_grads]

        indices = list(range(K))
        for i in range(K):
            shuffled = indices.copy()
            random.shuffle(shuffled)
            for j in shuffled:
                if i == j:
                    continue
                g_j = unit_grads[j]
                dot_ij = torch.dot(proj_grads[i], g_j)
                if dot_ij < 0.0:
                    denom_j = torch.dot(g_j, g_j) + self.eps
                    proj_grads[i] = proj_grads[i] - (dot_ij / denom_j) * g_j

        d_unit = torch.stack(proj_grads, dim=0).sum(dim=0)
        eff_w = torch.ones(K, device=device, dtype=dtype)
        return d_unit, eff_w

    def compute_and_assign_gradients(
        self,
        net_key,
        network,
        loss_components_dict,
        retain_graph=True
    ):
        params = [p for p in network.parameters() if p.requires_grad]
        all_keys = list(loss_components_dict.keys())
        eff_weights_out = {k: 1.0 for k in all_keys}

        if not params:
            self.last_effective_weights[net_key] = eff_weights_out
            return eff_weights_out

        device = params[0].device
        dtype = params[0].dtype

        active_names = []
        active_grads = []
        active_norms = []

        for comp_name, loss_tensor in loss_components_dict.items():
            if not isinstance(loss_tensor, torch.Tensor) or not loss_tensor.requires_grad:
                eff_weights_out[comp_name] = 0.0
                continue
            val = float(loss_tensor.detach().item())
            if not math.isfinite(val) or val <= self.eps:
                eff_weights_out[comp_name] = 0.0
                continue

            grads = torch.autograd.grad(
                outputs=loss_tensor,
                inputs=params,
                retain_graph=True,
                allow_unused=True
            )
            g_flat = self._flatten_grads(grads, params, device, dtype)
            g_norm = float(torch.linalg.vector_norm(g_flat, ord=2).item())

            if not math.isfinite(g_norm) or g_norm <= self.eps:
                eff_weights_out[comp_name] = 0.0
                continue

            active_names.append(comp_name)
            active_grads.append(g_flat)
            active_norms.append(g_norm)

        K = len(active_names)
        if K == 0:
            self.last_effective_weights[net_key] = eff_weights_out
            return eff_weights_out

        if K == 1:
            d_final = active_grads[0]
            eff_weights_out[active_names[0]] = 1.0
            self._assign_flat_grad_to_params(d_final, params)
            self.last_effective_weights[net_key] = eff_weights_out
            return eff_weights_out

        # Chuẩn hóa từng vector gradient về đơn vị trên mặt cầu L2
        G_hat = torch.stack(
            [g / max(n, self.eps) for g, n in zip(active_grads, active_norms)],
            dim=0
        )  # (K, D)

        if self.method == "config":
            w = self._solve_config_weights(G_hat)
            d_dir = torch.mv(G_hat.T, w)
        elif self.method == "mgda":
            w = self._solve_mgda_frank_wolfe(G_hat)
            d_dir = torch.mv(G_hat.T, w)
        else:  # "pcgrad"
            d_dir, w = self._solve_pcgrad_direction(active_grads, active_norms)

        # Điều chỉnh thang độ lớn hướng cập nhật để tương thích với tốc độ học của Adam
        if self.rescale_magnitude:
            mean_norm = sum(active_norms) / float(K)
            d_norm = float(torch.linalg.vector_norm(d_dir, ord=2).item())
            if d_norm > self.eps and math.isfinite(d_norm):
                scale_factor = mean_norm / d_norm
                d_final = d_dir * scale_factor
            else:
                d_final = torch.stack(active_grads, dim=0).mean(dim=0)
        else:
            d_final = d_dir

        self._assign_flat_grad_to_params(d_final, params)

        if self.track_effective_weights:
            for idx, name in enumerate(active_names):
                eff_weights_out[name] = float(w[idx].item())

        self.last_effective_weights[net_key] = eff_weights_out
        return eff_weights_out

    def state_dict(self):
        return {
            "method": self.method,
            "eps": self.eps,
            "rescale_magnitude": self.rescale_magnitude,
            "track_effective_weights": self.track_effective_weights,
            "mgda_max_iters": self.mgda_max_iters,
            "min_component_weight": self.min_component_weight,
            "last_effective_weights": {
                k: dict(v) for k, v in self.last_effective_weights.items()
            }
        }

    def load_state_dict(self, state):
        if not state:
            return
        self.method = str(state.get("method", self.method))
        self.eps = float(state.get("eps", self.eps))
        self.rescale_magnitude = bool(state.get("rescale_magnitude", self.rescale_magnitude))
        self.track_effective_weights = bool(state.get("track_effective_weights", self.track_effective_weights))
        self.mgda_max_iters = int(state.get("mgda_max_iters", self.mgda_max_iters))
        self.min_component_weight = float(state.get("min_component_weight", self.min_component_weight))
        if "last_effective_weights" in state and state["last_effective_weights"] is not None:
            self.last_effective_weights = {
                k: dict(v) for k, v in state["last_effective_weights"].items()
            }
