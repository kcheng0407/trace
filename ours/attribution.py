"""Exact decomposition of the TRACE logit into per-measurement contributions.

C already includes the input product: logit = C.sum((1, 2)) + bias.
Attention and retention maps are held at their evaluated values. Layer biases,
positional terms, mask-path terms and normalization intercepts are accumulated
independently by the default public API, so the identity can be checked against
an ordinary forward pass. By default the credit of every imputed entry is passed
on to the measurements it was computed from (target='observed').
"""

import torch
import torch.nn as nn
import torch.nn.functional as F



def _impute_with_cache(data, delta_ts, mask, w_input_decay, b_input_decay):
    """Same arithmetic as model.impute_using_input_decay. Also returns the decay
    factor and the time index of the carried-forward observation, which the
    backward sweep needs to pass credit through the imputation."""
    n_traj, n_tp, n_dims = data.size()
    missing_mask = (mask == 0)
    cum_delta_ts = delta_ts.expand(-1, -1, n_dims).clone()
    data_last_obsv = data.clone()
    last_idx = torch.zeros(n_traj, n_tp, n_dims, dtype=torch.long, device=data.device)
    for t in range(1, n_tp):
        cum_delta_ts[:, t, :] += cum_delta_ts[:, t - 1, :] * missing_mask[:, t, :]
        data_last_obsv[:, t, :] = torch.where(
            missing_mask[:, t, :], data_last_obsv[:, t - 1, :], data_last_obsv[:, t, :])
        last_idx[:, t, :] = torch.where(
            missing_mask[:, t, :], last_idx[:, t - 1, :], torch.full_like(last_idx[:, t, :], t))
    cum_delta_ts = cum_delta_ts / cum_delta_ts.max()
    decay = torch.exp(
        -torch.clamp(w_input_decay * cum_delta_ts + b_input_decay, min=0, max=1000))
    data_means = torch.mean(data, dim=1, keepdim=True)
    x_tilde = data * mask + (1 - mask) * (decay * data_last_obsv + (1 - decay) * data_means)
    return x_tilde, decay, last_idx


def _relu_effective_slope(z):
    return (z > 0).to(z.dtype)


def _gelu_effective_slope(z):
    gelu_out = F.gelu(z)
    slope = torch.where(
        z.abs() < 1e-6,
        torch.full_like(z, 0.5),
        gelu_out / z
    )
    return slope


def _layernorm_jacobian(x, norm_layer):
    """Compute LayerNorm Jacobian matrix for input x.

    LayerNorm(x)_i = γ_i · (x_i - μ) / σ + β_i
    Jacobian J[i,j] = γ_i/σ · (δ_{ij} - 1/d - x̂_i·x̂_j/d)
    where x̂ = (x - μ)/σ

    Args:
        x: [..., D] input tensor (last dim is normalized)
        norm_layer: nn.LayerNorm module
    Returns:
        J: [..., D, D] Jacobian matrix
    """
    D = x.shape[-1]
    mu = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    sigma = (var + norm_layer.eps).sqrt()
    x_hat = (x - mu) / sigma  # [..., D]
    gamma = norm_layer.weight  # [D]

    # First matrix axis is output; second is input.
    eye = torch.eye(D, device=x.device, dtype=x.dtype)  # [D, D]
    x_hat_outer = x_hat.unsqueeze(-1) * x_hat.unsqueeze(-2)  # [..., D, D]

    J = (eye - 1.0 / D - x_hat_outer / D)  # [..., D, D]
    # Scale rows by gamma/sigma: J[..., h, i] = gamma[h]/sigma * Sym[h, i]
    # (out_h = gamma_h * x_hat_h + beta_h  =>  d out_h / d x_i carries gamma_h,
    #  i.e. the OUTPUT index h, not the input index i.)
    gamma_over_sigma = (gamma / sigma)  # [..., D]
    J = J * gamma_over_sigma.unsqueeze(-1)  # scale output (row) dim

    return J


def _groupnorm_stats(x, norm_layer):
    """Shared stats for GroupNorm as used in the model: x is [B, T, C] and the
    model applies GN on x.transpose(-1,-2) = [B, C, T], so the statistics pool
    over (group_size x T) elements per (batch, group) — they COUPLE time steps.
    Returns (x_hat, sigma, G, S) with x viewed as [B, T, G, S]."""
    B, T, C = x.shape
    G = norm_layer.num_groups
    S = C // G
    xg = x.reshape(B, T, G, S)
    mu = xg.mean(dim=(1, 3), keepdim=True)                        # [B,1,G,1]
    var = xg.var(dim=(1, 3), keepdim=True, unbiased=False)
    sigma = (var + norm_layer.eps).sqrt()
    x_hat = (xg - mu) / sigma
    return x_hat, sigma, G, S

def _groupnorm_vjp(g, x, norm_layer):
    """Exact vector-Jacobian product for the model's GroupNorm usage.

    g, x: [B, T, C] (attribution layout; model transposes to [B, C, T]).
    g_in[c',t'] = sum_{c,t} g[c,t] * dGN[c,t]/dx[c',t'], computed in closed form:
        u = g * gamma ;  g_in = (u - mean_g(u) - x_hat * mean_g(u * x_hat)) / sigma
    where mean_g pools over (T x group_size), matching the forward statistics.
    """
    x_hat, sigma, G, S = _groupnorm_stats(x, norm_layer)
    B, T, C = x.shape
    gamma = norm_layer.weight.reshape(G, S)
    u = g.reshape(B, T, G, S) * gamma
    u_mean = u.mean(dim=(1, 3), keepdim=True)
    ux_mean = (u * x_hat).mean(dim=(1, 3), keepdim=True)
    g_in = (u - u_mean - x_hat * ux_mean) / sigma
    return g_in.reshape(B, T, C)

def _groupnorm_jvp(v, x, norm_layer):
    """Exact Jacobian-vector product (forward-mode) for the same GN usage.
    Used to recover the affine intercept: GN(x0) - J . x0."""
    x_hat, sigma, G, S = _groupnorm_stats(x, norm_layer)
    B, T, C = x.shape
    gamma = norm_layer.weight.reshape(G, S)
    vg = v.reshape(B, T, G, S)
    v_mean = vg.mean(dim=(1, 3), keepdim=True)
    vx_mean = (vg * x_hat).mean(dim=(1, 3), keepdim=True)
    out = gamma * (vg - v_mean - x_hat * vx_mean) / sigma
    return out.reshape(B, T, C)

def _layernorm_jvp(v, x, norm_layer):
    """Exact JVP for per-position LayerNorm (last-dim stats)."""
    mu = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    sigma = (var + norm_layer.eps).sqrt()
    x_hat = (x - mu) / sigma
    v_mean = v.mean(dim=-1, keepdim=True)
    vx_mean = (v * x_hat).mean(dim=-1, keepdim=True)
    return norm_layer.weight * (v - v_mean - x_hat * vx_mean) / sigma


def _forward_with_cache(model, arr, mask, time, static=None):
    cache = {}
    device = model.device

    zero_delta_time = arr.new_zeros(arr.size(0), 1)
    temp_time = time.permute(1, 0)
    delta_ts = (temp_time[:, 1:] - temp_time[:, :-1]).to(device)
    delta_ts = torch.cat([zero_delta_time, delta_ts], dim=1)

    x_tilde, decay, last_idx = _impute_with_cache(
        arr, delta_ts.unsqueeze(2), mask,
        model.w_input_decay, model.b_input_decay)
    cache['x_tilde'] = x_tilde
    cache['decay'] = decay
    cache['last_idx'] = last_idx
    cache['arr'] = arr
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
    tla_values = arr.new_zeros(B_new, N, win, d_feat)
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

    # One attention group per (patient, time step), holding its N variable tokens.
    BL = B * T_prime
    x_sa = l_out_pe.permute(0, 3, 1, 2).reshape(BL, N, d_feat)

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

        D_matrix = layer.decay_matrix(Tret, device, x_normed.dtype)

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
    """Backprop through a single RetentionLayer.

    Forward:
        x_normed = LN(x_in)
        Q, K, V = projections(x_normed) → multi-head
        scores = (QK^T / √d) * D   (no softmax, causal; D[t, j] = gamma_h^(t-j), a learned parameter)
        output = GroupNorm(scores · V)
        output = output_proj(output)
        x_out = x_in + output   (residual)

    Backward applies the full cross-time GroupNorm VJP first, then R^T
    within each head, Wv, and the per-position LayerNorm Jacobian. The
    residual contributes g directly. GroupNorm couples time positions even
    when R is lower triangular; it cannot be represented by a local J_GN[t].
    """
    B, T, H = layer_cache['input'].shape
    n_heads = layer.num_heads
    d_head = layer.head_dim
    device = g.device

    ret_weights = layer_cache['ret_weights']  # [B, n_heads, T, T]
    x_input = layer_cache['input']

    Wv = layer.value.weight    # [H, H]
    W_out = layer.output_proj.weight  # [H, H]

    # LayerNorm Jacobian
    J_ln = _layernorm_jacobian(x_input, layer.norm)  # [B, T, H, H]

    # Wv split into heads: [n_heads, d_head, H]
    Wv_heads = Wv.reshape(n_heads, d_head, H)

    # Step 1: g → W_out^T → GroupNorm VJP
    # NOTE: the model applies GN on [B, H, T], so its statistics pool over
    # (group_size × T) and the Jacobian couples time steps. A per-timestep
    # [H, H] Jacobian cannot represent this — use the exact closed-form VJP.
    g_proj = g @ W_out  # [B, T, H]
    if layer.no_softmax:
        pre_gn = layer_cache['pre_groupnorm']
        if layer.use_rmsnorm:
            J_gn = _layernorm_jacobian(pre_gn, layer.retention_norm)
            g_proj = torch.einsum('bth,bthi->bti', g_proj, J_gn)
        else:
            g_proj = _groupnorm_vjp(g_proj, pre_gn, layer.retention_norm)

    # Step 2: Split into heads [B, n_heads, T, d_head]
    g_proj_heads = g_proj.reshape(B, T, n_heads, d_head).permute(0, 2, 1, 3)

    # Step 3: R^T @ g_proj_heads (retention-weighted temporal aggregation)
    # ret_weights[b,h,t,j] = R_{t,j}^h
    # g_attn[j] = Σ_{t≥j} R_{t,j} · g_proj[t]  =  R^T @ g_proj
    g_attn_heads = torch.matmul(
        ret_weights.transpose(-2, -1),  # [B, n_heads, T(j), T(t)]
        g_proj_heads                     # [B, n_heads, T(t), d_head]
    )  # [B, n_heads, T(j), d_head]

    # Step 4: Wv per head → sum over heads
    g_attn = torch.einsum('bhjd,hdH->bhjH', g_attn_heads, Wv_heads)
    g_attn = g_attn.sum(dim=1)  # [B, T, H]

    # Step 5: J_LN
    g_attn = torch.einsum('bth,bthi->bti', g_attn, J_ln)  # [B, T, H]

    # Residual + attention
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

    alpha_sum = sa_weights.sum(dim=2)                              # [B, T', N]

    g_through_Wv = g @ Wv                                          # [B, T', D]
    # Each group is one time step and each token one variable, so the result is
    # already indexed [B, T', N, D].
    return (g_through_Wv.unsqueeze(2) * alpha_sum.unsqueeze(-1)).contiguous()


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

    g_encoded = g.new_zeros(B, T, N, D)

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
    g_input = g.new_zeros(B, T, N)

    for k in range(N):
        W1 = model.encoder[k][0].weight
        W2 = model.encoder[k][2].weight
        relu_mask = _relu_effective_slope(encoder_pre_relu[k])

        g_k = g[:, :, k, :].reshape(B * T, D)
        g_through = (g_k @ W2) * relu_mask @ W1
        g_input[:, :, k] = g_through[:, 0].reshape(B, T)

    return g_input


def _backprop_decay(cache, g, target='observed'):
    """Turn the input covector g [B, T, N] into contributions C [B, T, N].

    target='imputed' : C = g * x_tilde, so imputed entries carry credit.
    target='observed': pass g through the imputation first. For a fixed mask and
        time grid the imputation is linear in the measurements x, with no constant,
            x_tilde[t] = x[t]                                         (observed)
            x_tilde[t] = d[t] * x[p(t)] + (1 - d[t]) * mean_s x[s]    (missing)
        where p(t) is the last observed step. C then lands only on real
        measurements, and its total equals the total of the 'imputed' variant.
    """
    if target == 'imputed':
        return g * cache['x_tilde']
    if target != 'observed':
        raise ValueError("target must be 'observed' or 'imputed'")
    mask, decay, last_idx = cache['mask'], cache['decay'], cache['last_idx']
    missing = 1 - mask
    g_x = g * mask
    g_x = g_x.scatter_add(1, last_idx, g * missing * decay)
    g_x = g_x + (g * missing * (1 - decay)).sum(dim=1, keepdim=True) / g.shape[1]
    return g_x * cache['arr']


def _independent_bias_decomposition(model, arr, mask, time, static=None, target='observed'):
    """One backward sweep with an independently accumulated affine intercept.

    Returns C [B,T,N], bias [B], logit [B]. Bias is not logit - sum(C).
    """

    model.eval()
    with torch.no_grad():
        cache = _forward_with_cache(model, arr, mask, time, static)
        y_hat = cache['y_hat']
        B = y_hat.shape[0]
        T_prime = cache['T_prime']
        bias = y_hat.new_zeros(B)

        # ---- Step 7: classifier  y = W2 (S . (W1 x + b1)) + b2 ----------
        cls = model.classifier
        W1c, b1c = cls[0].weight, cls[0].bias
        W2c, b2c = cls[2].weight, cls[2].bias
        relu_mask = _relu_effective_slope(cache['cls_pre_relu'])   # [B,H]
        bias += b2c.squeeze()                                       # scalar
        cov_h1 = W2c * relu_mask                                    # [B,H]
        bias += cov_h1 @ b1c
        g = cov_h1 @ W1c                                            # [B,H]

        # ---- Step 6: temporal attention ---------------------------------
        ta = model.t_attention
        Wv_ta, bv_ta = ta.value.weight, ta.value.bias
        ta_weights = cache['ta_weights']                            # [B,T',T']
        alpha_sum = ta_weights.sum(dim=1)                           # [B,T']
        H = g.shape[-1]
        pe_ta = ta.position_encoding().expand(1, T_prime, H).reshape(T_prime, H)
        const_V = pe_ta @ Wv_ta.T + bv_ta                           # [T',H]
        cov_V = g.unsqueeze(1) * alpha_sum.unsqueeze(-1)            # [B,T',H]
        bias += torch.einsum('bjh,jh->b', cov_V, const_V)
        g_temporal = (g @ Wv_ta).unsqueeze(1) * alpha_sum.unsqueeze(-1)

        # ---- final LayerNorm --------------------------------------------
        fn = model.predictor.final_norm
        x0 = cache['ret_pre_final_norm']
        c_fin = fn(x0) - _layernorm_jvp(x0, x0, fn)
        bias += torch.einsum('bth,bth->b', g_temporal, c_fin)
        J_fin = _layernorm_jacobian(x0, fn)
        g = torch.einsum('bth,bthi->bti', g_temporal, J_fin)

        # ---- Step 5: retention layers (reverse) -------------------------
        ret_caches = cache['ret_caches']
        for li in range(len(ret_caches) - 1, -1, -1):
            lc = ret_caches[li]
            layer = model.predictor.layers[li]

            if model.predictor.use_ffn:
                ffn = model.predictor.ffn_layers[li]
                W1f, b1f = ffn.ffn[0].weight, ffn.ffn[0].bias
                W2f, b2f = ffn.ffn[2].weight, ffn.ffn[2].bias
                bias += torch.einsum('bth,h->b', g, b2f)
                slope = _gelu_effective_slope(lc['ffn_pre_act'])
                cov_h = (g @ W2f) * slope
                bias += torch.einsum('btf,f->b', cov_h, b1f)
                cov_normed = cov_h @ W1f                            # [B,T,H]
                x0f = lc['output']
                c_lnf = ffn.norm(x0f) - _layernorm_jvp(x0f, x0f, ffn.norm)
                bias += torch.einsum('bth,bth->b', cov_normed, c_lnf)
                J_lnf = _layernorm_jacobian(x0f, ffn.norm)
                g = g + torch.einsum('bth,bthi->bti', cov_normed, J_lnf)

            n_heads, d_head = layer.num_heads, layer.head_dim
            Wv, bv = layer.value.weight, layer.value.bias
            Wo, bo = layer.output_proj.weight, layer.output_proj.bias
            bias += torch.einsum('bth,h->b', g, bo)
            cov_gn_out = g @ Wo                                     # [B,T,H]
            if layer.no_softmax:
                pre_gn = lc['pre_groupnorm']
                gnorm = layer.retention_norm
                gn_fwd = gnorm(pre_gn.transpose(-1, -2)).transpose(-1, -2)
                c_gn = gn_fwd - _groupnorm_jvp(pre_gn, pre_gn, gnorm)
                bias += torch.einsum('bth,bth->b', cov_gn_out, c_gn)
                g_proj = _groupnorm_vjp(cov_gn_out, pre_gn, gnorm)
            else:
                g_proj = cov_gn_out

            Bb, T, Hh = g_proj.shape
            g_proj_heads = g_proj.reshape(Bb, T, n_heads, d_head).permute(0, 2, 1, 3)
            R = lc['ret_weights']                                   # [B,nh,T,T]
            g_attn_heads = torch.matmul(R.transpose(-2, -1), g_proj_heads)

            x0l = lc['input']
            c_lnl = layer.norm(x0l) - _layernorm_jvp(x0l, x0l, layer.norm)
            const_V = c_lnl @ Wv.T + bv                             # [B,T,H]
            const_V_heads = const_V.reshape(Bb, T, n_heads, d_head).permute(0, 2, 1, 3)
            bias += torch.einsum('bhtd,bhtd->b', g_attn_heads, const_V_heads)

            Wv_heads = Wv.reshape(n_heads, d_head, Hh)
            g_attn = torch.einsum('bhjd,hdH->bhjH', g_attn_heads, Wv_heads).sum(dim=1)
            J_lnl = _layernorm_jacobian(x0l, layer.norm)
            g_attn = torch.einsum('bth,bthi->bti', g_attn, J_lnl)
            g = g + g_attn

        # ---- Step 4b: predictor projection ------------------------------
        bias += torch.einsum('bth,h->b', g, model.predictor_proj.bias)
        g = g @ model.predictor_proj.weight                         # [B,T',D]

        # ---- Step 4a: signal attention ----------------------------------
        sa = model.aggregator
        Wv_sa, bv_sa = sa.value.weight, sa.value.bias
        sa_w = cache['sa_weights']                                  # [B,T',N,N]
        N = sa_w.shape[2]
        d_feat = Wv_sa.shape[0]
        BL = B * T_prime
        alpha_sum_bl = sa_w.reshape(BL, N, N).sum(dim=1)            # [BL,N]
        pe_sig = sa.position_encoding()                             # [N,D]
        pe_expand = pe_sig.unsqueeze(-1).expand(B, N, d_feat, T_prime)
        pe_bl = pe_expand.permute(0, 3, 1, 2).reshape(BL, N, d_feat)  # token n of every group carries pe[n]
        const_V_bl = pe_bl @ Wv_sa.T + bv_sa                        # [BL,N,D]
        g_bl = g.reshape(BL, d_feat)
        cov_V_bl = g_bl.unsqueeze(1) * alpha_sum_bl.unsqueeze(-1)   # [BL,N,D]
        bias += torch.einsum('bnd,bnd->b', cov_V_bl, const_V_bl).reshape(B, T_prime).sum(dim=1)
        g = _backprop_signal_attn(model, cache, g)                  # [B,T',N,D]

        # ---- Step 3: message passing (no additive constant) -------------
        g = _backprop_message_passing(model, cache, g)

        # ---- Step 2: time-lag attention ---------------------------------
        win = cache['win']
        tla_weights = cache['tla_weights']                          # [B*T',win,win,N]
        pe_tl = model.positional_encoding().reshape(-1, d_feat)[:win]
        g_flat = g.reshape(B * T_prime, N, d_feat)
        for k in range(N):
            Wv_k = model.attention.value[k].weight
            bv_k = model.attention.value[k].bias
            beta_sum_k = tla_weights[:, :, :, k].sum(dim=1)         # [B*T',win]
            cov_V = g_flat[:, k, :].unsqueeze(1) * beta_sum_k.unsqueeze(-1)
            const_V = pe_tl @ Wv_k.T + bv_k                          # [win,D]
            bias += torch.einsum('bwd,wd->b', cov_V, const_V).reshape(B, T_prime).sum(dim=1)
        g = _backprop_timelag_attn(model, cache, g)                 # [B,T,N,D]

        # ---- Step 1: per-variable encoder -------------------------------
        Tfull = g.shape[1]
        for k in range(N):
            W1e, b1e = model.encoder[k][0].weight, model.encoder[k][0].bias
            W2e, b2e = model.encoder[k][2].weight, model.encoder[k][2].bias
            S = _relu_effective_slope(cache['encoder_pre_relu'][k])  # [B*T,D]
            m_bt = cache['mask'][:, :, k].reshape(-1, 1)             # [B*T,1]
            inner = S * (W1e[:, 1].unsqueeze(0) * m_bt + b1e.unsqueeze(0))
            c_e = inner @ W2e.T + b2e                                # [B*T,D]
            cov_e = g[:, :, k, :].reshape(B * Tfull, -1)
            bias += (cov_e * c_e).sum(dim=-1).reshape(B, Tfull).sum(dim=1)
        g_input = _backprop_encoder(model, cache, g)                # [B,T,N]

        # ---- final attribution ------------------------------------------
        C = _backprop_decay(cache, g_input, target)
        return C, bias, y_hat


def exact_decomposition(model, arr, mask, time, static=None, verbose=False,
                        *, bias_mode='independent', target='observed'):
    """Decompose the logit exactly into signed per-measurement contributions.

    Returns:
        C: [B, T, N], already multiplied by the input.
        bias: [B], including layer/PE/mask terms and normalization intercepts.
        logit: [B], before sigmoid.

    target='observed' (default) credits only real measurements: the credit of an
    imputed entry is passed on to the measurements it was computed from.
    target='imputed' keeps the credit on the imputed input x_tilde. Both have the
    same total, so the completeness identity is unchanged.

    By default bias is accumulated independently, so the completeness check
    is falsifiable. bias_mode='residual' preserves the previous faster API's
    bias convention, but then equality holds by construction and cannot
    validate the attribution operators. Both modes return the same C.
    """
    if bias_mode not in {'independent', 'residual'}:
        raise ValueError("bias_mode must be 'independent' or 'residual'")
    for layer in model.predictor.layers:
        if not layer.causal or layer.use_gate or layer.use_rmsnorm:
            raise NotImplementedError(
                "Exact attribution supports causal, ungated retention with "
                "GroupNorm (or the softmax ablation), not RMSNorm.")
    if model.predictor.use_ffn and any(f.use_swiglu for f in model.predictor.ffn_layers):
        raise NotImplementedError("SwiGLU exact decomposition is not implemented")
    if target not in {'observed', 'imputed'}:
        raise ValueError("target must be 'observed' or 'imputed'")
    if bias_mode == 'independent':
        result = _independent_bias_decomposition(model, arr, mask, time, static, target)
    else:
        result = _residual_bias_decomposition(model, arr, mask, time, static, target)
    if verbose:
        C, bias, logit = result
        error = (C.sum(dim=(1, 2)) + bias - logit).abs().max()
        print(f"Completeness max absolute gap ({bias_mode} bias): {error.item():.2e}")
    return result


def _residual_bias_decomposition(model, arr, mask, time, static=None, target='observed'):
    """Compatibility path; residual bias is not a correctness check."""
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
        C = _backprop_decay(cache, g, target)

        C_sum = C.sum(dim=(1, 2))
        bias = y_hat - C_sum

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
