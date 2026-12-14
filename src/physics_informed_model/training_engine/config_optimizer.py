import torch


def _extract_subnetwork_grads(params):
    grads = []
    sq_norm = None
    for p in params:
        if p.grad is not None:
            g = p.grad.detach().clone()
        else:
            g = torch.zeros_like(p)
        grads.append(g)
        term = torch.sum(g * g)
        sq_norm = term if sq_norm is None else (sq_norm + term)
    norm = torch.sqrt(sq_norm) if sq_norm is not None else torch.tensor(0.0)
    return grads, norm


def _compute_two_vector_config_direction(g1_list, norm1, g2_list, norm2, w1=1.0, w2=1.0, eps=1e-12):
    has_g1 = norm1.item() > eps
    has_g2 = norm2.item() > eps

    if not has_g1 and not has_g2:
        return [torch.zeros_like(g) for g in g1_list]
    if has_g1 and not has_g2:
        return g1_list
    if has_g2 and not has_g1:
        return g2_list

    inv_n1 = 1.0 / norm1
    inv_n2 = 1.0 / norm2

    cos_phi = torch.zeros_like(norm1)
    for g1, g2 in zip(g1_list, g2_list):
        cos_phi = cos_phi + torch.sum((g1 * inv_n1) * (g2 * inv_n2))
    cos_phi = torch.clamp(cos_phi, min=-1.0 + 1e-7, max=1.0 - 1e-7)

    if abs(w1 - w2) <= 1e-8:
        alpha1 = 1.0
        alpha2 = 1.0
    else:
        alpha1 = max(w1 - cos_phi.item() * w2, 1e-6)
        alpha2 = max(w2 - cos_phi.item() * w1, 1e-6)

    d_sq_norm = torch.zeros_like(norm1)
    d_raw_list = []
    for g1, g2 in zip(g1_list, g2_list):
        u1 = g1 * inv_n1
        u2 = g2 * inv_n2
        d_raw = alpha1 * u1 + alpha2 * u2
        d_raw_list.append(d_raw)
        d_sq_norm = d_sq_norm + torch.sum(d_raw * d_raw)

    d_norm = torch.sqrt(d_sq_norm)
    if d_norm.item() <= eps:
        return [0.5 * (g1 + g2) for g1, g2 in zip(g1_list, g2_list)]

    inv_d = 1.0 / d_norm
    proj_sum = torch.zeros_like(norm1)
    for g1, g2, d_raw in zip(g1_list, g2_list, d_raw_list):
        u_d = d_raw * inv_d
        proj_sum = proj_sum + torch.sum((g1 + g2) * u_d)

    min_proj = 0.25 * (norm1 + norm2)
    effective_proj = torch.maximum(proj_sum, min_proj)
    scale = effective_proj * inv_d
    return [scale * d_raw for d_raw in d_raw_list]


def apply_per_subnetwork_config(model, optimizer, pde_loss, interface_bc_loss, w_pde=1.0, w_if=1.0, eps=1e-12):
    sub_params_map = {}
    for net_key, sub_net in model.networks.items():
        params = [p for p in sub_net.parameters() if p.requires_grad]
        if params:
            sub_params_map[net_key] = params

    optimizer.zero_grad(set_to_none=True)
    if pde_loss.requires_grad:
        pde_loss.backward(retain_graph=True)

    g1_store = {}
    for net_key, params in sub_params_map.items():
        g1_store[net_key] = _extract_subnetwork_grads(params)

    optimizer.zero_grad(set_to_none=True)
    if interface_bc_loss.requires_grad:
        interface_bc_loss.backward()

    g2_store = {}
    for net_key, params in sub_params_map.items():
        g2_store[net_key] = _extract_subnetwork_grads(params)

    for net_key, params in sub_params_map.items():
        g1_list, norm1 = g1_store[net_key]
        g2_list, norm2 = g2_store[net_key]
        d_list = _compute_two_vector_config_direction(
            g1_list, norm1, g2_list, norm2, w1=w_pde, w2=w_if, eps=eps
        )
        for p, d_grad in zip(params, d_list):
            p.grad = d_grad
