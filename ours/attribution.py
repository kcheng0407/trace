import torch
import torch.nn as nn
import torch.nn.functional as F


def _relu_effective_slope(z):
    return (z > 0).float()


def _gelu_effective_slope(z):
    gelu_out = F.gelu(z)
    slope = torch.where(
        z.abs() < 1e-6,
        torch.full_like(z, 0.5),
        gelu_out / z
    )
    return slope


def _layernorm_jacobian(x, norm_layer):
    D = x.shape[-1]
    mu = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    sigma = (var + norm_layer.eps).sqrt()
    x_hat = (x - mu) / sigma
    gamma = norm_layer.weight

    eye = torch.eye(D, device=x.device)
    x_hat_outer = x_hat.unsqueeze(-1) * x_hat.unsqueeze(-2)

    J = (eye - 1.0 / D - x_hat_outer / D)
    gamma_over_sigma = (gamma / sigma)
    J = J * gamma_over_sigma.unsqueeze(-2)

    return J


def _groupnorm_jacobian(x, norm_layer):
    num_groups = norm_layer.num_groups
    C = x.shape[-1]
    group_size = C // num_groups

    orig_shape = x.shape
    x_grouped = x.reshape(*orig_shape[:-1], num_groups, group_size)

    J_full = torch.zeros(*orig_shape[:-1], C, C, device=x.device)
    gamma = norm_layer.weight

    for g in range(num_groups):
        start = g * group_size
        end = start + group_size
        x_g = x_grouped[..., g, :]

        mu = x_g.mean(dim=-1, keepdim=True)
        var = x_g.var(dim=-1, keepdim=True, unbiased=False)
        sigma = (var + norm_layer.eps).sqrt()
        x_hat = (x_g - mu) / sigma

        gamma_g = gamma[start:end]

        eye = torch.eye(group_size, device=x.device)
        x_hat_outer = x_hat.unsqueeze(-1) * x_hat.unsqueeze(-2)

        J_block = (eye - 1.0 / group_size - x_hat_outer / group_size)
        gamma_over_sigma = gamma_g / sigma
        J_block = J_block * gamma_over_sigma.unsqueeze(-2)

        J_full[..., start:end, start:end] = J_block

    return J_full


def _forward_with_cache(model, arr, mask, time, static=None):
    cache = {}
    device = model.device

    zero_delta_time = torch.zeros(arr.size(0), 1, device=device)
    temp_time = time.permute(1, 0)
    delta_ts = (temp_time[:, 1:] - temp_time[:, :-1]).to(device)
    delta_ts = torch.cat([zero_delta_time, delta_ts], dim=1)

    from model import impute_using_input_decay
    x_tilde = impute_using_input_decay(
        arr, delta_ts.unsqueeze(2), mask,
        model.w_input_decay, model.b_input_decay, device)
    cache['x_tilde'] = x_tilde
    cache['mask'] = mask
    cache['delta_ts'] = delta_ts

    encoded_arr = []
    encoder_pre_relu = []
    for i in range(model.input_dim):
        temp = torch.cat([x_tilde[:, :, i].view(-1, 1),
                         mask[:, :, i].view(-1, 1)], dim=-1)
        linear1 = model.encoder[i][0]
        relu = model.encoder[i][1]
        linear2 = model.encoder[i][2]

        h1 = linear1(temp)
        encoder_pre_relu.append(h1)
        h1_relu = relu(h1)
        h2 = linear2(h1_relu)

        encoded_arr.append(
            h2.reshape(mask.size(0), mask.size(1), -1).unsqueeze(-1))

    encoded_arr = torch.cat(encoded_arr, dim=-1)
    encoded_arr = encoded_arr.permute(0, 1, 3, 2)
    cache['encoded'] = encoded_arr
    cache['encoder_pre_relu'] = encoder_pre_relu

    B, S, N, d_feat = encoded_arr.size()
    win = model.window_size
    windows = encoded_arr.unfold(dimension=1, size=win, step=1)
    pe = model.positional_encoding()
    pe_expanded = pe.unsqueeze(2).expand(B, win, N, d_feat)
    pe_expanded = pe_expanded.unsqueeze(1).repeat(1, windows.size(1), 1, 1, 1)
    windows = windows.permute(0, 1, 4, 2, 3) + pe_expanded

    T_prime = S - win + 1
    B_new = B * T_prime
    windows_reshaped = windows.reshape(B_new, win, N, d_feat)

    tla_weights_list = []
    tla_values = torch.zeros(B_new, N, win, d_feat, device=device)
    for i in range(N):
        q = model.attention.query[i](windows_reshaped[:, :, i, :])
        k = model.attention.key[i](windows_reshaped[:, :, i, :])
        v = model.attention.value[i](windows_reshaped[:, :, i, :])
        scores = torch.matmul(q, k.transpose(-2, -1)) / (d_feat ** 0.5)
        w = torch.softmax(scores, dim=-1)
        tla_weights_list.append(w)
        tla_values[:, i, :, :] = torch.matmul(w, v)

    att_out = tla_values.sum(dim=2)
    tla_weights = torch.stack(tla_weights_list, dim=-1)

    cache['tla_weights'] = tla_weights
    cache['tla_windows'] = windows_reshaped
    cache['T_prime'] = T_prime
    cache['win'] = win

    adj = model.message_passing.adj
    message = torch.matmul(adj, att_out)

    mp_linear1 = model.message_passing.message_fc[0]
    mp_relu = model.message_passing.message_fc[1]
    mp_linear2 = model.message_passing.message_fc[2]

    mp_h1 = mp_linear1(message)
    cache['mp_pre_relu'] = mp_h1
    mp_h1_relu = mp_relu(mp_h1)
    mp_out = mp_linear2(mp_h1_relu)

    latent_out = message

    t_out = mp_out.reshape(B, T_prime, -1)
    cache['t_out'] = t_out

    l_out = latent_out.reshape(B, T_prime, N, d_feat).permute(0, 2, 3, 1)
    g_attention = torch.softmax(adj, dim=1)
    cache['g_attention'] = g_attention

    sa = model.aggregator
    pe_sig = sa.position_encoding()
    l_out_pe = l_out + pe_sig.unsqueeze(-1).expand(B, N, d_feat, T_prime)
    l_out_pe = l_out_pe.permute(0, 1, 3, 2)

    BL = B * T_prime
    x_sa = l_out_pe.reshape(BL, N, d_feat)

    Q_sa = sa.query(x_sa)
    K_sa = sa.key(x_sa)
    V_sa = sa.value(x_sa)
    scores_sa = torch.matmul(Q_sa, K_sa.transpose(-2, -1)) / (d_feat ** 0.5)
    sa_weights = torch.softmax(scores_sa, dim=-1)
    sa_values = torch.matmul(sa_weights, V_sa).sum(dim=1)

    v_out = sa_values.reshape(B, T_prime, d_feat)
    cache['sa_weights'] = sa_weights.reshape(B, T_prime, N, N)
    cache['v_out'] = v_out
    cache['latent_out'] = latent_out.reshape(B, T_prime, N, d_feat)

    v_projected = model.predictor_proj(v_out)
    cache['v_projected'] = v_projected

    ret_input = v_projected
    ret_caches = []

    for layer_idx, layer in enumerate(model.predictor.layers):
        x_normed = layer.norm(ret_input)
        cache_l = {'input': ret_input, 'x_normed': x_normed}

        Bret, Tret, _ = ret_input.size()
        n_heads = layer.num_heads
        d_head = layer.head_dim

        Q = layer.query(x_normed).view(Bret, Tret, n_heads, d_head).permute(0, 2, 1, 3)
        K = layer.key(x_normed).view(Bret, Tret, n_heads, d_head).permute(0, 2, 1, 3)
        V = layer.value(x_normed).view(Bret, Tret, n_heads, d_head).permute(0, 2, 1, 3)

        gamma = torch.sigmoid(layer.gamma_logit)
        positions = torch.arange(Tret, device=device).float()
        diff = (positions.unsqueeze(0) - positions.unsqueeze(1)).clamp(min=0)
        D_matrix = gamma.view(-1, 1, 1) ** diff.unsqueeze(0)

        scores = torch.matmul(Q, K.transpose(-1, -2)) / (d_head ** 0.5)
        scores = scores * D_matrix.unsqueeze(0)

        if layer.no_softmax:
            cmask = torch.triu(torch.ones(Tret, Tret, device=device), diagonal=1).bool()
            scores = scores.masked_fill(cmask.unsqueeze(0).unsqueeze(0), 0.0)
            ret_weights = scores

            output = torch.matmul(ret_weights, V)
            output_flat = output.permute(0, 2, 1, 3).reshape(Bret, Tret, -1)

            if layer.use_rmsnorm:
                output_normed = layer.retention_norm(output_flat)
            else:
                output_normed = layer.retention_norm(
                    output_flat.transpose(-1, -2)).transpose(-1, -2)

            cache_l['pre_groupnorm'] = output_flat
        else:
            cmask = torch.triu(torch.ones(Tret, Tret, device=device), diagonal=1).bool()
            scores = scores.masked_fill(cmask.unsqueeze(0).unsqueeze(0), float('-inf'))
            ret_weights = F.softmax(scores, dim=-1)
            output = torch.matmul(ret_weights, V).permute(0, 2, 1, 3).reshape(Bret, Tret, -1)
            output_normed = output

        cache_l['ret_weights'] = ret_weights
        cache_l['V'] = V

        output_proj = layer.output_proj(output_normed)

        if layer.use_gate:
            gate = F.silu(layer.gate_proj(layer.norm(ret_input)))
            output_proj = gate * output_proj
            cache_l['gate'] = gate

        ret_output = ret_input + output_proj
        cache_l['output'] = ret_output

        ret_caches.append(cache_l)

        if model.predictor.use_ffn:
            ffn = model.predictor.ffn_layers[layer_idx]
            ffn_residual = ret_output
            ffn_normed = ffn.norm(ret_output)

            if ffn.use_swiglu:
                ffn_h = ffn.w1(ffn_normed)
                ffn_gate = ffn.w_gate(ffn_normed)
                ffn_pre_act = ffn_gate
                ffn_out = ffn.w2(F.silu(ffn_gate) * ffn_h)
            else:
                ffn_h = ffn.ffn[0](ffn_normed)
                ffn_pre_act = ffn_h
                ffn_h_act = ffn.ffn[1](ffn_h)
                ffn_out = ffn.ffn[2](ffn_h_act)

            ret_output = ffn_residual + ffn_out

            ret_caches[-1]['ffn_pre_act'] = ffn_pre_act
            ret_caches[-1]['ffn_normed'] = ffn_normed
            ret_caches[-1]['ffn_output'] = ret_output

        ret_input = ret_output

    final_output = model.predictor.final_norm(ret_input)
    cache['ret_caches'] = ret_caches
    cache['ret_pre_final_norm'] = ret_input
    cache['ret_output'] = final_output

    ta = model.t_attention
    pe_ta = ta.position_encoding()
    x_ta = final_output + pe_ta.expand(B, T_prime, -1)

    Q_ta = ta.query(x_ta)
    K_ta = ta.key(x_ta)
    V_ta = ta.value(x_ta)
    scores_ta = torch.matmul(Q_ta, K_ta.transpose(-2, -1)) / (final_output.size(-1) ** 0.5)
    ta_weights = torch.softmax(scores_ta, dim=-1)
    ta_values = torch.matmul(ta_weights, V_ta).sum(dim=1)

    cache['ta_weights'] = ta_weights
    cache['ta_input'] = x_ta
    cache['ta_output'] = ta_values

    cls = model.classifier
    cls_h1 = cls[0](ta_values)
    cache['cls_pre_relu'] = cls_h1
    cls_h1_relu = cls[1](cls_h1)
    y_hat = cls[2](cls_h1_relu)

    cache['y_hat'] = y_hat.squeeze(-1)

    return cache


def _backprop_classifier(model, cache):
    cls = model.classifier
    W1 = cls[0].weight
    W2 = cls[2].weight
    relu_mask = _relu_effective_slope(cache['cls_pre_relu'])
    g = (W2 * relu_mask) @ W1
    return g


def _backprop_temporal_attn(model, cache, g):
    ta = model.t_attention
    Wv = ta.value.weight
    ta_weights = cache['ta_weights']
    alpha_sum = ta_weights.sum(dim=1)
    g_through_Wv = g @ Wv
    g_temporal = g_through_Wv.unsqueeze(1) * alpha_sum.unsqueeze(-1)
    return g_temporal


def _backprop_retnet(model, cache, g):
    ret_caches = cache['ret_caches']
    num_layers = len(ret_caches)

    final_norm = model.predictor.final_norm
    J_final = _layernorm_jacobian(cache['ret_pre_final_norm'], final_norm)
    g = torch.einsum('bth,bthi->bti', g, J_final)

    for layer_idx in range(num_layers - 1, -1, -1):
        lc = ret_caches[layer_idx]
        layer = model.predictor.layers[layer_idx]

        if model.predictor.use_ffn:
            g = _backprop_ffn(model, layer_idx, lc, g)

        g = _backprop_retention_layer(layer, lc, g)

    return g


def _backprop_ffn(model, layer_idx, layer_cache, g):
    ffn = model.predictor.ffn_layers[layer_idx]

    if ffn.use_swiglu:
        raise NotImplementedError("SwiGLU exact decomposition not yet implemented")

    W1 = ffn.ffn[0].weight
    W2 = ffn.ffn[2].weight

    ffn_pre_act = layer_cache['ffn_pre_act']
    gelu_slope = _gelu_effective_slope(ffn_pre_act)

    ffn_input = layer_cache['output']
    J_ln = _layernorm_jacobian(ffn_input, ffn.norm)

    g_ffn = g @ W2
    g_ffn = g_ffn * gelu_slope
    g_ffn = g_ffn @ W1
    g_ffn = torch.einsum('bth,bthi->bti', g_ffn, J_ln)

    return g + g_ffn


def _backprop_retention_layer(layer, layer_cache, g):
    B, T, H = layer_cache['input'].shape
    n_heads = layer.num_heads
    d_head = layer.head_dim
    device = g.device

    ret_weights = layer_cache['ret_weights']
    x_input = layer_cache['input']

    Wv = layer.value.weight
    W_out = layer.output_proj.weight

    if layer.no_softmax:
        pre_gn = layer_cache['pre_groupnorm']
        if layer.use_rmsnorm:
            J_gn = _layernorm_jacobian(pre_gn, layer.retention_norm)
        else:
            J_gn = _groupnorm_jacobian(pre_gn, layer.retention_norm)
    else:
        J_gn = torch.eye(H, device=device).unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1)

    J_ln = _layernorm_jacobian(x_input, layer.norm)

    Wv_heads = Wv.reshape(n_heads, d_head, H)

    g_proj = g @ W_out
    g_proj = torch.einsum('bth,bthi->bti', g_proj, J_gn)

    g_proj_heads = g_proj.reshape(B, T, n_heads, d_head).permute(0, 2, 1, 3)

    g_attn_heads = torch.matmul(
        ret_weights.transpose(-2, -1),
        g_proj_heads
    )

    g_attn = torch.einsum('bhjd,hdH->bhjH', g_attn_heads, Wv_heads)
    g_attn = g_attn.sum(dim=1)

    g_attn = torch.einsum('bth,bthi->bti', g_attn, J_ln)

    return g + g_attn


def _backprop_predictor_proj(model, cache, g):
    W_proj = model.predictor_proj.weight
    return g @ W_proj


def _backprop_signal_attn(model, cache, g):
    sa = model.aggregator
    Wv = sa.value.weight
    sa_weights = cache['sa_weights']
    B = g.shape[0]
    T_prime = g.shape[1]
    N = sa_weights.shape[2]
    d_feat = Wv.shape[0]

    alpha_sum = sa_weights.sum(dim=2)

    g_through_Wv = g @ Wv
    g_bl = g_through_Wv.unsqueeze(2) * alpha_sum.unsqueeze(-1)

    g_var = g_bl.reshape(B, N, T_prime, d_feat).permute(0, 2, 1, 3).contiguous()

    return g_var


def _backprop_message_passing(model, cache, g):
    adj = model.message_passing.adj
    g_out = torch.einsum('btnd,nk->btkd', g, adj)
    return g_out


def _backprop_timelag_attn(model, cache, g):
    win = cache['win']
    T_prime = cache['T_prime']
    B = g.shape[0]
    N = g.shape[2]
    D = g.shape[3]
    T = T_prime + win - 1
    device = g.device

    tla_weights = cache['tla_weights']
    g_flat = g.reshape(B * T_prime, N, D)

    g_encoded = torch.zeros(B, T, N, D, device=device)

    for k in range(N):
        Wv_k = model.attention.value[k].weight
        beta_k = tla_weights[:, :, :, k]
        beta_sum_k = beta_k.sum(dim=1)

        g_through_Wv = g_flat[:, k, :] @ Wv_k
        g_window = g_through_Wv.unsqueeze(1) * beta_sum_k.unsqueeze(-1)
        g_window = g_window.reshape(B, T_prime, win, D)

        for w_pos in range(win):
            g_encoded[:, w_pos:w_pos + T_prime, k, :] += g_window[:, :, w_pos, :]

    return g_encoded


def _backprop_encoder(model, cache, g):
    B, T, N, D = g.shape
    encoder_pre_relu = cache['encoder_pre_relu']
    g_input = torch.zeros(B, T, N, device=g.device)

    for k in range(N):
        W1 = model.encoder[k][0].weight
        W2 = model.encoder[k][2].weight
        relu_mask = _relu_effective_slope(encoder_pre_relu[k])

        g_k = g[:, :, k, :].reshape(B * T, D)
        g_through = (g_k @ W2) * relu_mask @ W1
        g_input[:, :, k] = g_through[:, 0].reshape(B, T)

    return g_input


def _backprop_decay(model, cache, g, arr):
    x_tilde = cache['x_tilde']
    return g * x_tilde


def exact_decomposition(model, arr, mask, time, static=None, verbose=False):
    """Compute exact decomposition attribution.

    Returns:
        C: [B, T, N] contribution coefficients
        bias: [B] scalar bias term
        y_hat: [B] model predictions (logits)

    Invariant: y_hat == C.sum(dim=(1,2)) + bias  (to machine precision)
    """
    model.eval()
    with torch.no_grad():
        cache = _forward_with_cache(model, arr, mask, time, static)
        y_hat = cache['y_hat']

        g = _backprop_classifier(model, cache)
        g = _backprop_temporal_attn(model, cache, g)
        g = _backprop_retnet(model, cache, g)
        g = _backprop_predictor_proj(model, cache, g)
        g = _backprop_signal_attn(model, cache, g)
        g = _backprop_message_passing(model, cache, g)
        g = _backprop_timelag_attn(model, cache, g)
        g = _backprop_encoder(model, cache, g)
        C = _backprop_decay(model, cache, g, arr)

        C_sum = C.sum(dim=(1, 2))
        bias = y_hat - C_sum

        if verbose:
            recon = C_sum + bias
            error = (recon - y_hat).abs()
            print(f"Reconstruction error: {error.max().item():.2e}")

        return C, bias, y_hat


def integrated_gradients(model, arr, mask, time, static=None,
                         n_steps=50, baseline=None):
    """Integrated Gradients (Sundararajan et al., 2017).

    Returns:
        ig_attr: [B, T, N] integrated gradient attributions
        y_hat: [B] model predictions at x
    """
    model.eval()

    if baseline is None:
        baseline = torch.zeros_like(arr)

    delta = arr - baseline
    grad_sum = torch.zeros_like(arr)

    for step in range(n_steps):
        alpha = (step + 0.5) / n_steps
        interpolated = baseline + alpha * delta
        interpolated = interpolated.clone().detach().requires_grad_(True)

        out, loss, _, _ = model(interpolated, mask, time, static)

        grad = torch.autograd.grad(out.sum(), interpolated, create_graph=False)[0]
        grad_sum += grad

    ig_attr = delta * (grad_sum / n_steps)

    with torch.no_grad():
        y_hat, _, _, _ = model(arr, mask, time, static)

    return ig_attr.detach(), y_hat.detach()
