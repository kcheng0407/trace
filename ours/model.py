import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


def _env(key, default=''):
    return os.environ.get(key, default)

def _env_bool(key, default=False):
    val = os.environ.get(key, str(default)).lower()
    return val in ('true', '1', 'yes')


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class RetentionLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads=8, causal=True, use_gate=False,
                 no_softmax=False, use_rmsnorm=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.hidden_dim = hidden_dim
        self.causal = causal
        self.use_gate = use_gate
        self.no_softmax = no_softmax
        self.use_rmsnorm = use_rmsnorm
        assert hidden_dim % num_heads == 0

        self.norm = nn.LayerNorm(hidden_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        self.gamma_logit = nn.Parameter(torch.linspace(1.7, 6.9, num_heads))
        if use_gate:
            self.gate_proj = nn.Linear(hidden_dim, hidden_dim)
        if no_softmax:
            if use_rmsnorm:
                self.retention_norm = RMSNorm(hidden_dim)
            else:
                self.retention_norm = nn.GroupNorm(num_heads, hidden_dim)

    def decay_matrix(self, T, device, dtype):
        """D[h, t, j] = gamma_h ** (t - j) for j <= t, with gamma_h = sigmoid(gamma_logit[h]).

        The decay is a learned parameter per head and does not depend on the
        input. Entries with j > t are removed by the causal mask in forward.
        """
        positions = torch.arange(T, device=device, dtype=dtype)
        if self.causal:
            exponent = (positions.unsqueeze(1) - positions.unsqueeze(0)).clamp(min=0)
        else:
            exponent = (positions.unsqueeze(1) - positions.unsqueeze(0)).abs()
        gamma = torch.sigmoid(self.gamma_logit).to(dtype)
        return gamma.view(-1, 1, 1) ** exponent.unsqueeze(0)

    def forward(self, x):
        B, T, _ = x.size()
        residual = x
        x = self.norm(x)

        Q = self.query(x).view(B, T, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        K = self.key(x).view(B, T, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = self.value(x).view(B, T, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        D = self.decay_matrix(T, x.device, x.dtype).unsqueeze(0)

        scores = torch.matmul(Q, K.transpose(-1, -2)) / (self.head_dim ** 0.5)
        scores = scores * D

        if self.no_softmax:
            if self.causal:
                cmask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
                scores = scores.masked_fill(cmask.unsqueeze(0).unsqueeze(0), 0.0)
            weights = scores
            output = torch.matmul(weights, V)
            output = output.permute(0, 2, 1, 3).reshape(B, T, -1)
            if self.use_rmsnorm:
                output = self.retention_norm(output)
            else:
                output = self.retention_norm(output.transpose(-1, -2)).transpose(-1, -2)
        else:
            if self.causal:
                cmask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
                scores = scores.masked_fill(cmask.unsqueeze(0).unsqueeze(0), float('-inf'))
            weights = F.softmax(scores, dim=-1)
            output = torch.matmul(weights, V).permute(0, 2, 1, 3).reshape(B, T, -1)

        output = self.output_proj(output)

        if self.use_gate:
            gate = F.silu(self.gate_proj(self.norm(residual)))
            output = gate * output

        return residual + output, weights


class RetentionFFN(nn.Module):
    def __init__(self, hidden_dim, ffn_mult=4, use_swiglu=False):
        super().__init__()
        self.use_swiglu = use_swiglu
        self.norm = nn.LayerNorm(hidden_dim)
        ffn_dim = hidden_dim * ffn_mult
        if use_swiglu:
            self.w1 = nn.Linear(hidden_dim, ffn_dim, bias=False)
            self.w_gate = nn.Linear(hidden_dim, ffn_dim, bias=False)
            self.w2 = nn.Linear(ffn_dim, hidden_dim, bias=False)
        else:
            self.ffn = nn.Sequential(
                nn.Linear(hidden_dim, ffn_dim),
                nn.GELU(),
                nn.Linear(ffn_dim, hidden_dim),
            )

    def forward(self, x):
        residual = x
        x = self.norm(x)
        if self.use_swiglu:
            x = self.w2(F.silu(self.w_gate(x)) * self.w1(x))
        else:
            x = self.ffn(x)
        return residual + x


class StackedRetention(nn.Module):
    def __init__(self, hidden_dim, num_heads=8, num_layers=2, causal=True,
                 use_gate=False, no_softmax=False, use_rmsnorm=False,
                 use_ffn=False, use_swiglu=False, **_kwargs):
        super().__init__()
        self.use_ffn = use_ffn
        self.layers = nn.ModuleList([
            RetentionLayer(hidden_dim, num_heads, causal, use_gate, no_softmax,
                           use_rmsnorm=use_rmsnorm)
            for _ in range(num_layers)
        ])
        if use_ffn:
            self.ffn_layers = nn.ModuleList([
                RetentionFFN(hidden_dim, use_swiglu=use_swiglu)
                for _ in range(num_layers)
            ])
        self.final_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x, w = layer(x)
            if self.use_ffn:
                x = self.ffn_layers[i](x)
        return self.final_norm(x), w


class Model(nn.Module):
    def __init__(self, input_dim=34, feature_dim=16, hidden_size=64,
                 window_size=4, length=49, device='cuda:0', static_dim=0,
                 aux_mode='none', aux_l1=1e-3, detach_aux=True,
                 aux_branch='step1'):
        num_heads = int(_env('TRACE_HEADS', '8'))
        num_layers = int(_env('TRACE_LAYERS', '2'))
        no_softmax = _env_bool('TRACE_NO_SOFTMAX', default=True)
        use_ffn = _env_bool('TRACE_FFN', default=True)

        super().__init__()
        self.device = device
        self.input_dim = input_dim
        self.feature_dim = feature_dim
        self.window_size = window_size
        self.hidden_size = hidden_size
        self.length = length

        self.attention = TimeLagAttentionLayer(feature_dim, input_dim, window_size).to(device)
        self.positional_encoding = PositionalEncoding(feature_dim, window_size)
        self.message_passing = MessagePassingLayer(feature_dim, 1, input_dim).to(device)
        self.encoder = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2, feature_dim), nn.ReLU(), nn.Linear(feature_dim, feature_dim)
            ).to(device) for _ in range(input_dim)
        ])
        self.aggregator = SignalAttentionLayer(feature_dim, max_len=input_dim)

        self.predictor_proj = nn.Linear(feature_dim, hidden_size)
        self.predictor = StackedRetention(
            hidden_size, num_heads, num_layers, causal=True,
            no_softmax=no_softmax, use_ffn=use_ffn)

        self.t_attention = TemporalAttention(hidden_size, max_len=length - window_size + 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, 1)
        )

        self.w_input_decay = nn.Parameter(torch.Tensor(1, input_dim))
        self.b_input_decay = nn.Parameter(torch.Tensor(1, input_dim))
        nn.init.constant_(self.w_input_decay, 0.1)
        nn.init.zeros_(self.b_input_decay)

        self.aux_mode = aux_mode
        self.aux_l1 = aux_l1
        self.detach_aux = detach_aux
        self.aux_branch = aux_branch
        self.aux_head = None

    def _get_encoded_arr(self, arr, mask, time, static=None):
        zero_delta_time = arr.new_zeros(arr.size(0), 1)
        temp_time = time.permute(1, 0)
        delta_ts = (temp_time[:, 1:] - temp_time[:, :-1]).to(self.device)
        delta_ts = torch.cat([zero_delta_time, delta_ts], dim=1)
        x_tilde = impute_using_input_decay(
            arr, delta_ts.unsqueeze(2), mask,
            self.w_input_decay, self.b_input_decay, self.device)

        encoded_arr = []
        for i in range(self.input_dim):
            temp = torch.cat([x_tilde[:, :, i].view(-1, 1), mask[:, :, i].view(-1, 1)], dim=-1)
            encoded_arr.append(
                self.encoder[i](temp).reshape(mask.size(0), mask.size(1), -1).unsqueeze(-1))
        encoded_arr = torch.cat(encoded_arr, dim=-1)
        encoded_arr = encoded_arr.permute(0, 1, 3, 2)
        return encoded_arr, x_tilde

    def forward(self, arr, mask, time, static=None, expl=False):
        encoded_arr, arr = self._get_encoded_arr(arr, mask, time, static)

        aux_logit = None

        B, S, N, d_feat = encoded_arr.size()
        win = self.window_size
        windows = encoded_arr.unfold(dimension=1, size=win, step=1)
        pe = self.positional_encoding()
        pe_expanded = pe.unsqueeze(2).expand(
            arr.size(0), win, self.input_dim, self.feature_dim)
        pe_expanded = pe_expanded.unsqueeze(1).repeat(1, windows.size(1), 1, 1, 1)
        windows = windows.permute(0, 1, 4, 2, 3) + pe_expanded
        B_new = B * (S - win + 1)
        windows_reshaped = windows.reshape(B_new, win, N, d_feat)
        att_out, t_attention = self.attention(windows_reshaped)
        mp_out, latent_out = self.message_passing(att_out)
        t_out = mp_out.reshape(B, S - win + 1, -1)

        l_out = latent_out.reshape(B, S - win + 1, N, d_feat).permute(0, 2, 3, 1)
        g_attention = torch.softmax(self.message_passing.adj, dim=1)
        v_out, v_attention = self.aggregator(l_out)

        v_projected = self.predictor_proj(v_out)
        output, _ = self.predictor(v_projected)
        output, f_attention = self.t_attention(output)

        out = self.classifier(output).squeeze(-1)
        ori = arr.squeeze(-1)[:, win - 1:, :][mask[:, win - 1:, :].bool()]
        pred = t_out[mask[:, win - 1:, :].bool()]
        loss = nn.MSELoss(reduction='mean')(ori, pred) / torch.mean(mask)

        return out, loss, None, aux_logit


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=10):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self):
        return self.pe


class SignalAttentionLayer(nn.Module):
    """Attention across the N variables of one time step.

    Input x: [B, N, D, L]. Every attention group holds the N variable tokens of
    a single time step, and the layer returns one token per time step, [B, L, D],
    in time order.
    """

    def __init__(self, input_dim, max_len=10):
        super().__init__()
        self.query = nn.Linear(input_dim, input_dim)
        self.key = nn.Linear(input_dim, input_dim)
        self.value = nn.Linear(input_dim, input_dim)
        self.softmax = nn.Softmax(dim=-1)
        self.position_encoding = PositionalEncoding(input_dim, max_len)

    def forward(self, x):
        pe = self.position_encoding()
        x = x + pe.unsqueeze(-1).expand(x.size(0), x.size(1), x.size(2), x.size(3))
        x = x.permute(0, 3, 1, 2)                 # [B, L, N, D]
        B, L, N, D = x.size()
        x = x.reshape(B * L, N, D)                # one group per (patient, time step)
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (D ** 0.5)
        weights = self.softmax(scores)
        values = torch.matmul(weights, V).sum(dim=1)
        weights = weights.view(B, L, N, N)
        values = values.view(B, L, -1)
        return values, weights


class TemporalAttention(nn.Module):
    def __init__(self, input_dim, max_len=10):
        super().__init__()
        self.query = nn.Linear(input_dim, input_dim)
        self.key = nn.Linear(input_dim, input_dim)
        self.value = nn.Linear(input_dim, input_dim)
        self.softmax = nn.Softmax(dim=-1)
        self.position_encoding = PositionalEncoding(input_dim, max_len)

    def forward(self, x):
        pe = self.position_encoding()
        x = x + pe.expand(x.size(0), x.size(1), x.size(2))
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (x.size(-1) ** 0.5)
        weights = self.softmax(scores)
        values = torch.matmul(weights, V).sum(dim=1)
        return values, weights


class TimeLagAttentionLayer(nn.Module):
    def __init__(self, input_dim, num_variables, max_len):
        super().__init__()
        self.query = nn.ModuleList(
            [nn.Linear(input_dim, input_dim) for _ in range(num_variables)])
        self.key = nn.ModuleList(
            [nn.Linear(input_dim, input_dim) for _ in range(num_variables)])
        self.value = nn.ModuleList(
            [nn.Linear(input_dim, input_dim) for _ in range(num_variables)])
        self.position_encoding = PositionalEncoding(input_dim, max_len)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, L, V, D = x.size()
        weighted_values = x.new_zeros(B, V, L, D)
        attention_weights = []
        for i in range(V):
            q = self.query[i](x[:, :, i, :])
            k = self.key[i](x[:, :, i, :])
            v = self.value[i](x[:, :, i, :])
            scores = torch.matmul(q, k.transpose(-2, -1)) / (D ** 0.5)
            weight = self.softmax(scores)
            attention_weights.append(weight)
            weighted_values[:, i, :, :] = torch.matmul(weight, v)
        out = weighted_values.sum(dim=2)
        attention_weights = torch.stack(attention_weights, dim=-1)
        return out, attention_weights


class MessagePassingLayer(nn.Module):
    def __init__(self, input_dim, output_dim, num_nodes, alpha=0.2):
        super().__init__()
        self.adj = nn.Parameter(
            torch.eye(num_nodes) + torch.ones(num_nodes, num_nodes) * alpha)
        self.message_fc = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, output_dim)
        )

    def forward(self, x):
        message = torch.matmul(self.adj, x)
        return self.message_fc(message), message


def impute_using_input_decay(data, delta_ts, mask, w_input_decay, b_input_decay, device):
    n_traj, n_tp, n_dims = data.size()
    missing_mask = (mask == 0)
    cum_delta_ts = delta_ts.expand(-1, -1, n_dims).clone()
    data_last_obsv = data.clone()
    for t in range(1, n_tp):
        cum_delta_ts[:, t, :] += cum_delta_ts[:, t - 1, :] * missing_mask[:, t, :]
        data_last_obsv[:, t, :] = torch.where(
            missing_mask[:, t, :], data_last_obsv[:, t - 1, :], data_last_obsv[:, t, :])
    cum_delta_ts = cum_delta_ts / cum_delta_ts.max()
    decay = torch.exp(
        -torch.clamp(w_input_decay * cum_delta_ts + b_input_decay, min=0, max=1000))
    data_means = torch.mean(data, dim=1, keepdim=True)
    return data * mask + (1 - mask) * (decay * data_last_obsv + (1 - decay) * data_means)
