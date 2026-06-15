#!/usr/bin/env python3

import math
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import grad

TASK_NAMES = ('phys', 'ic', 'bc', 'data')
TASK_PAIRS = (
    ('phys', 'ic'),
    ('phys', 'bc'),
    ('phys', 'data'),
    ('ic', 'bc'),
    ('ic', 'data'),
    ('bc', 'data'),
)

# ---------------------------
# Default configuration (edit these values directly to change training)
# ---------------------------
DEFAULT_CONFIG = {
    'epochs':500,
    'lr': 1e-3,
    'Nf': 400,
    'Ni': 100,
    'Nb': 100,
    'T': 0.5,
    'seq_len': 6,
    'w_phys': 1.0,
    'w_ic': 100.0,
    'w_bc': 10.0,
    'use_dataset': False,
    'Ndata': 500,
    'kx': 2.0 * math.pi,
    'ky': 2.0 * math.pi,
    'w_data': 100.0,
    'load_checkpoint': '',
    'log_every': 50,
    'seed': 1234,
}



# ---------------------------
# Utility modules
# ---------------------------


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=64, n_layers=3, activation=nn.Tanh):
        super().__init__()
        layers = []
        layers.append(nn.Linear(in_dim, hidden))
        layers.append(activation())
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(hidden, hidden))
            layers.append(activation())
        layers.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def get_activation(name_or_cls):
    if isinstance(name_or_cls, str):
        key = name_or_cls.lower()
        mapping = {
            'tanh': nn.Tanh,
            'relu': nn.ReLU,
            'gelu': nn.GELU,
            'silu': nn.SiLU,
            'swish': nn.SiLU,
        }
        if key not in mapping:
            raise ValueError(f"Unsupported activation '{name_or_cls}'. Choose from: {', '.join(mapping)}")
        return mapping[key]
    return name_or_cls


# ---------------------------
# PINN + LSTM model
# ---------------------------


class PINN_LSTM(nn.Module):
    def __init__(self, latent_dim=16, lstm_hidden=32, device='cpu'):
        super().__init__()
        self.device = device
        # encoder: (x,y) -> z
        self.encoder = MLP(2, latent_dim, hidden=64, n_layers=3)
        # LSTM: input is [z, t_embed]
        time_emb_dim = 4
        self.time_proj = nn.Sequential(nn.Linear(1, time_emb_dim), nn.Tanh())
        self.lstm = nn.LSTM(input_size=latent_dim + time_emb_dim, hidden_size=lstm_hidden, num_layers=1)
        # project lstm hidden -> latent space
        self.latent_proj = nn.Linear(lstm_hidden, latent_dim)
        # decoder: latent_t -> (E, Hx, Hy)
        self.decoder = MLP(latent_dim, 3, hidden=64, n_layers=3)

    def forward_sequence(self, x, y, t_seq):
        """
        x: (N,1), y: (N,1)
        t_seq: (seq_len,) or (seq_len,1)
        returns: u: (N, seq_len, 3)
        """
        N = x.shape[0]
        seq_len = t_seq.shape[0]

        # encoder
        xy = torch.cat([x, y], dim=-1)  # (N,2)
        z = self.encoder(xy)  # (N, latent_dim)

        # prepare LSTM inputs: for each time step, input = [z, time_emb]
        t_seq_in = t_seq.view(seq_len, 1)  # (seq_len,1)
        t_emb = self.time_proj(t_seq_in)  # (seq_len, time_emb_dim)

        # build inputs of shape (seq_len, batch, input_size)
        # repeat z across time
        z_time = z.unsqueeze(0).repeat(seq_len, 1, 1)  # (seq_len, N, latent_dim)
        t_emb_time = t_emb.unsqueeze(1).repeat(1, N, 1)  # (seq_len, N, time_emb_dim)
        lstm_in = torch.cat([z_time, t_emb_time], dim=-1)  # (seq_len, N, latent+time)

        # run LSTM
        h_seq, _ = self.lstm(lstm_in)  # (seq_len, N, lstm_hidden)
        latent_t = self.latent_proj(h_seq)  # (seq_len, N, latent_dim)

        # decode per time step
        seq_decoded = []
        for i in range(seq_len):
            out = self.decoder(latent_t[i])  # (N,3)
            seq_decoded.append(out.unsqueeze(1))
        out_seq = torch.cat(seq_decoded, dim=1)  # (N, seq_len, 3)
        return out_seq

    def forward(self, x, y, t):
        # convenience: t can be (N,1) single time -> return (N,1,3)
        if t.dim() == 1 or (t.dim() == 2 and t.shape[1] == 1 and t.shape[0] != x.shape[0]):
            # assume t is sequence
            return self.forward_sequence(x, y, t)
        else:
            # t is paired with x/y, one time per sample. Evaluate by time groups
            # so boundary/data losses do not accidentally form an N x N grid.
            t_flat = t.view(-1)
            out = torch.zeros((x.shape[0], 1, 3), dtype=x.dtype, device=x.device)
            for tt in torch.unique(t_flat.detach(), sorted=True):
                mask = torch.isclose(t_flat, tt)
                pred = self.forward_sequence(x[mask], y[mask], tt.view(1).to(x.device))
                out[mask] = pred
            return out


class PINN_MLP(nn.Module):
    """Standard PINN baseline: a direct MLP mapping (x, y, t) -> (E, Hx, Hy)."""

    def __init__(self, hidden=64, n_layers=4, activation='tanh', device='cpu'):
        super().__init__()
        self.device = device
        self.net = MLP(3, 3, hidden=hidden, n_layers=n_layers, activation=get_activation(activation))

    def forward_sequence(self, x, y, t_seq):
        N = x.shape[0]
        seq_len = t_seq.shape[0]
        x_rep = x.unsqueeze(1).repeat(1, seq_len, 1).view(-1, 1)
        y_rep = y.unsqueeze(1).repeat(1, seq_len, 1).view(-1, 1)
        t_rep = t_seq.view(1, seq_len, 1).repeat(N, 1, 1).view(-1, 1)
        out = self.net(torch.cat([x_rep, y_rep, t_rep], dim=1))
        return out.view(N, seq_len, 3)

    def forward(self, x, y, t):
        if t.dim() == 1 or (t.dim() == 2 and t.shape[1] == 1 and t.shape[0] != x.shape[0]):
            return self.forward_sequence(x, y, t)
        return self.net(torch.cat([x, y, t.view(-1, 1)], dim=1)).view(-1, 1, 3)


# Simple hypernetwork that outputs positive scaling factors for loss terms
class HyperNet(nn.Module):
    def __init__(self, hidden=32, n_layers=2, activation='relu', out_dim=4, device='cpu'):
        super().__init__()
        act = get_activation(activation)
        layers = []
        in_dim = 1
        n_layers = int(n_layers)
        if n_layers <= 0:
            layers.append(nn.Linear(in_dim, out_dim))
        else:
            for _ in range(n_layers):
                layers.append(nn.Linear(in_dim, hidden))
                layers.append(act())
                in_dim = hidden
            layers.append(nn.Linear(in_dim, out_dim))  # [w_phys, w_ic, w_bc, w_data]
        self.net = nn.Sequential(*layers)
        self.device = device

    def forward(self, ep_norm, active_mask=None):
        # ep_norm: tensor shape (1,) or (batch,1)
        out = self.net(ep_norm)
        # produce positive scalars using softplus and add small epsilon
        out = torch.nn.functional.softplus(out) + 1e-6
        out = out.view(-1)
        if active_mask is None:
            return out / (out.mean() + 1e-12)
        active_mask = active_mask.to(dtype=torch.bool, device=out.device)
        normalized = torch.zeros_like(out)
        active = out[active_mask]
        normalized[active_mask] = active / (active.mean() + 1e-12)
        return normalized


# ---------------------------
# PDE residuals and losses
# ---------------------------


def compute_Jz(x, y, t_seq, args, device='cpu'):
    """
    Compute Jz(x,y,t) source term for a few source scenarios.
    Returns tensor shape (N, seq_len) on the same device.
    """
    N = x.shape[0]
    seq_len = t_seq.shape[0]
    J = torch.zeros((N, seq_len), device=device)
    src = getattr(args, 'source', 'none') if args is not None else 'none'
    # temporal factor
    omega = float(getattr(args, 'source_omega', 2.0 * math.pi)) if args is not None else 2.0 * math.pi
    t_vals = t_seq.detach().cpu().numpy() if isinstance(t_seq, torch.Tensor) else np.array(t_seq)
    sin_t = torch.tensor(np.sin(omega * t_vals), dtype=torch.float32, device=device).view(1, seq_len)

    if src == 'line_current':
        x0 = float(getattr(args, 'source_x', 0.5))
        y0 = float(getattr(args, 'source_y', 0.5))
        amp = float(getattr(args, 'source_amp', 1.0))
        sigma = float(getattr(args, 'source_sigma', 0.02))
        # spatial Gaussian centered at (x0,y0)
        dx2 = ((x.view(-1) - x0) ** 2 + (y.view(-1) - y0) ** 2)
        g = amp * torch.exp(-dx2 / (2.0 * sigma ** 2)).view(-1, 1)
        J = g * sin_t

    elif src == 'multi_tanh':
        # multiple vertical stripe currents located at x positions
        xs = getattr(args, 'source_xs', None)
        if xs is None:
            xs = [0.3, 0.5, 0.7]
        else:
            # allow comma-separated string
            if isinstance(xs, str):
                xs = [float(s) for s in xs.split(',') if s.strip()]
        amp = float(getattr(args, 'source_amp', 1.0))
        width = float(getattr(args, 'line_width', 0.02))
        smooth = max(width * 0.1, 1e-4)
        Jsp = torch.zeros((x.shape[0], 1), device=device)
        for xi in xs:
            left = 0.5 * (torch.tanh((x.view(-1, 1) - (xi - width/2)) / smooth) + 1.0)
            right = 0.5 * (torch.tanh(((xi + width/2) - x.view(-1, 1)) / smooth) + 1.0)
            stripe = left * right
            Jsp = Jsp + stripe
        J = amp * Jsp * sin_t

    elif src == 'helical_magnetic':
        # No Jz driving; we'll set initial Hx/Hy to a helical pattern elsewhere
        J = torch.zeros((N, seq_len), device=device)

    else:
        J = torch.zeros((N, seq_len), device=device)

    return J


def pde_residuals(model, x, y, t_seq, device='cpu', args=None):
    """
    Compute PDE residuals at collocation points (vectorized).

    Inputs:
      x: (N,1) requires_grad=True
      y: (N,1) requires_grad=True
      t_seq: (seq_len,) requires_grad=True

    We evaluate model at all (x,y,t) combinations (N*seq_len points) and compute
    derivatives via autograd.
    Returns residuals flattened shape (N*seq_len, 3)
    """
    N = x.shape[0]
    seq_len = t_seq.shape[0]

    # Ensure inputs require grad for spatial derivatives
    x_in = x.clone().detach().requires_grad_(True)
    y_in = y.clone().detach().requires_grad_(True)

    # Evaluate model on full time sequence. Disable cuDNN for the LSTM forward
    # when we need higher-order derivatives (double-backward) because cuDNN
    # RNNs don't support double-backward.
    with torch.backends.cudnn.flags(enabled=False):
        out = model.forward_sequence(x_in, y_in, t_seq)  # (N, seq_len, 3)

    # We'll compute time derivatives numerically (finite differences) to avoid
    # complications differentiating through the LSTM time-embedding across shared t.
    dt = float(t_seq[1].item() - t_seq[0].item()) if seq_len > 1 else 1.0

    # prepare tensors to store residuals
    rE_list = []
    rHx_list = []
    rHy_list = []

    # helper to get spatial derivatives for a given time index j
    def spatial_grads(u_j):
        # u_j: (N,) tensor (single field at time j)
        s = u_j.sum()
        du_dx = grad(s, x_in, create_graph=True)[0]
        du_dy = grad(s, y_in, create_graph=True)[0]
        return du_dx, du_dy

    # compute time derivatives via finite differences along seq axis
    E = out[:, :, 0]  # (N, seq_len)
    Hx = out[:, :, 1]
    Hy = out[:, :, 2]

    # central differences for interior, forward/backward for boundaries
    dE_dt = torch.zeros_like(E)
    dHx_dt = torch.zeros_like(Hx)
    dHy_dt = torch.zeros_like(Hy)

    if seq_len == 1:
        # cannot compute time derivative, set zeros
        pass
    else:
        # interior
        for j in range(1, seq_len - 1):
            dE_dt[:, j] = (E[:, j + 1] - E[:, j - 1]) / (2.0 * dt)
            dHx_dt[:, j] = (Hx[:, j + 1] - Hx[:, j - 1]) / (2.0 * dt)
            dHy_dt[:, j] = (Hy[:, j + 1] - Hy[:, j - 1]) / (2.0 * dt)
        # endpoints
        dE_dt[:, 0] = (E[:, 1] - E[:, 0]) / dt
        dE_dt[:, -1] = (E[:, -1] - E[:, -2]) / dt
        dHx_dt[:, 0] = (Hx[:, 1] - Hx[:, 0]) / dt
        dHx_dt[:, -1] = (Hx[:, -1] - Hx[:, -2]) / dt
        dHy_dt[:, 0] = (Hy[:, 1] - Hy[:, 0]) / dt
        dHy_dt[:, -1] = (Hy[:, -1] - Hy[:, -2]) / dt

    # compute spatial derivatives per time step using autograd
    dE_dx = torch.zeros_like(E)
    dE_dy = torch.zeros_like(E)
    dHx_dy = torch.zeros_like(Hx)
    dHy_dx = torch.zeros_like(Hy)

    for j in range(seq_len):
        # E spatial grads
        du_dx, du_dy = spatial_grads(E[:, j])
        dE_dx[:, j] = du_dx.view(-1)
        dE_dy[:, j] = du_dy.view(-1)

        # Hx spatial derivative w.r.t y
        du_dx_hx, du_dy_hx = spatial_grads(Hx[:, j])
        dHx_dy[:, j] = du_dy_hx.view(-1)

        # Hy spatial derivative w.r.t x
        du_dx_hy, du_dy_hy = spatial_grads(Hy[:, j])
        dHy_dx[:, j] = du_dx_hy.view(-1)

    # residuals (ε=μ=1), shape (N, seq_len)
    # include source term Jz if provided
    if args is not None and getattr(args, 'source', 'none') != 'none':
        Jz = compute_Jz(x_in, y_in, t_seq, args, device=device)
        # ensure same dtype/device
        Jz = Jz.to(dE_dt.dtype)
        rE = dE_dt - (dHy_dx - dHx_dy) - Jz
    else:
        rE = dE_dt - (dHy_dx - dHx_dy)
    rHx = dHx_dt + dE_dy
    rHy = dHy_dt - dE_dx

    # flatten to (N*seq_len, 3)
    res = torch.stack([rE, rHx, rHy], dim=-1).view(-1, 3)
    return res


def mse(a, b):
    return torch.mean((a - b) ** 2)


def build_model(args, device):
    model_type = getattr(args, 'model', 'pinn_lstm')
    if model_type == 'pinn_mlp':
        return PINN_MLP(
            hidden=getattr(args, 'pinn_hidden', 64),
            n_layers=getattr(args, 'pinn_layers', 4),
            activation=getattr(args, 'pinn_activation', 'tanh'),
            device=device,
        ).to(device)
    return PINN_LSTM(latent_dim=32, lstm_hidden=64, device=device).to(device)


def active_task_mask(dataset, device):
    return torch.tensor([True, True, True, dataset is not None], dtype=torch.bool, device=device)


def normalize_active_scales(scales, active_mask):
    active_mask = active_mask.to(dtype=torch.bool, device=scales.device)
    normalized = torch.zeros_like(scales)
    active = scales[active_mask]
    normalized[active_mask] = active / (active.mean() + 1e-12)
    return normalized


def clamp_and_normalize_scales(scales, active_mask, min_value=0.05, max_value=20.0):
    active_bool = active_mask.to(dtype=torch.bool, device=scales.device)
    min_value = float(min_value)
    max_value = float(max_value)
    scales = scales.clone()
    # Project a few times because normalizing active scales to mean 1 can move a
    # previously clamped value slightly outside the requested range.
    for _ in range(4):
        scales[active_bool] = torch.clamp(scales[active_bool], min=min_value, max=max_value)
        scales = normalize_active_scales(scales, active_mask)
    scales[active_bool] = torch.clamp(scales[active_bool], min=min_value, max=max_value)
    return scales


def component_tensor(loss_terms, device):
    return torch.stack([loss_terms[name] for name in TASK_NAMES]).to(device)


def compute_grad_vectors(model, loss_terms, active_mask):
    params = [p for p in model.parameters() if p.requires_grad]
    vectors = {}
    for idx, name in enumerate(TASK_NAMES):
        if not bool(active_mask[idx].item()):
            vectors[name] = None
            continue
        loss_value = loss_terms[name]
        if not getattr(loss_value, 'requires_grad', False):
            vectors[name] = None
            continue
        grads = torch.autograd.grad(
            loss_value,
            params,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        pieces = []
        for p, g in zip(params, grads):
            if g is None:
                pieces.append(torch.zeros(p.numel(), dtype=p.dtype, device=p.device))
            else:
                pieces.append(g.detach().reshape(-1))
        vectors[name] = torch.cat(pieces) if pieces else None
    return vectors


def gradient_diagnostics_from_vectors(vectors):
    diag = {}
    norms = {}
    for name in TASK_NAMES:
        vec = vectors.get(name)
        if vec is None:
            norms[name] = float('nan')
        else:
            norms[name] = float(torch.linalg.vector_norm(vec).item())
        diag[f'grad_{name}'] = norms[name]

    cos_values = []
    for left, right in TASK_PAIRS:
        v_left = vectors.get(left)
        v_right = vectors.get(right)
        key = f'cos_{left}_{right}'
        if v_left is None or v_right is None:
            diag[key] = float('nan')
            continue
        denom = torch.linalg.vector_norm(v_left) * torch.linalg.vector_norm(v_right)
        if float(denom.item()) <= 1e-20:
            diag[key] = float('nan')
            continue
        cos_val = float((torch.dot(v_left, v_right) / denom).clamp(-1.0, 1.0).item())
        diag[key] = cos_val
        cos_values.append(cos_val)

    if cos_values:
        diag['conflict_fraction'] = sum(1 for v in cos_values if v < 0.0) / len(cos_values)
        diag['min_cosine'] = min(cos_values)
    else:
        diag['conflict_fraction'] = float('nan')
        diag['min_cosine'] = float('nan')
    return diag


def compute_gradient_diagnostics(model, loss_terms, active_mask):
    vectors = compute_grad_vectors(model, loss_terms, active_mask)
    return gradient_diagnostics_from_vectors(vectors), vectors


def grad_based_scales(vectors, active_mask, mode, device):
    values = []
    for idx, name in enumerate(TASK_NAMES):
        vec = vectors.get(name)
        if not bool(active_mask[idx].item()) or vec is None:
            values.append(torch.tensor(0.0, dtype=torch.float32, device=device))
            continue
        norm = torch.linalg.vector_norm(vec).to(device).float() + 1e-12
        if mode == 'ntk':
            values.append(1.0 / (norm ** 2))
        else:
            values.append(1.0 / norm)
    scales = torch.stack(values)
    return normalize_active_scales(scales, active_mask)


def softadapt_scales(
    current_losses,
    previous_losses,
    active_mask,
    beta,
    device,
    ratio_min=0.0,
    ratio_max=0.0,
):
    if previous_losses is None:
        return normalize_active_scales(torch.ones(len(TASK_NAMES), device=device), active_mask)
    current = torch.tensor(current_losses, dtype=torch.float32, device=device)
    previous = torch.tensor(previous_losses, dtype=torch.float32, device=device)
    ratios = current / (previous + 1e-12)
    if float(ratio_min) > 0.0 or float(ratio_max) > 0.0:
        lo = float(ratio_min) if float(ratio_min) > 0.0 else -float('inf')
        hi = float(ratio_max) if float(ratio_max) > 0.0 else float('inf')
        ratios = torch.clamp(ratios, min=lo, max=hi)
    raw = torch.zeros_like(ratios)
    active_idx = active_mask.to(dtype=torch.bool, device=device)
    active_ratios = ratios[active_idx]
    active_ratios = active_ratios - active_ratios.mean()
    raw[active_idx] = torch.softmax(float(beta) * active_ratios, dim=0)
    raw[active_idx] = raw[active_idx] * active_idx.sum().float()
    return normalize_active_scales(raw + 1e-12, active_mask)


def stabilize_adaptive_scales(scales, previous_scales, active_mask, ep, args, device):
    """Apply warmup, per-step change limits, and EMA smoothing to loss scales."""
    warmup_epochs = max(0, int(getattr(args, 'adaptive_warmup_epochs', 0)))
    ramp_epochs = max(0, int(getattr(args, 'adaptive_ramp_epochs', 0)))
    fixed_scales = normalize_active_scales(torch.ones(len(TASK_NAMES), device=device), active_mask)

    if ep <= warmup_epochs:
        return fixed_scales

    if ramp_epochs > 0 and ep <= warmup_epochs + ramp_epochs:
        ramp = (ep - warmup_epochs) / float(ramp_epochs)
        scales = normalize_active_scales((1.0 - ramp) * fixed_scales + ramp * scales, active_mask)

    max_change = float(getattr(args, 'max_scale_change', 0.0))
    if previous_scales is not None and max_change > 1.0:
        active_bool = active_mask.to(dtype=torch.bool, device=device)
        lower = previous_scales / max_change
        upper = previous_scales * max_change
        scales = scales.clone()
        scales[active_bool] = torch.minimum(torch.maximum(scales[active_bool], lower[active_bool]), upper[active_bool])
        scales = normalize_active_scales(scales, active_mask)

    ema_alpha = float(getattr(args, 'scale_ema_alpha', 1.0))
    if previous_scales is not None and 0.0 < ema_alpha < 1.0:
        scales = normalize_active_scales(
            (1.0 - ema_alpha) * previous_scales.to(device) + ema_alpha * scales,
            active_mask,
        )

    return scales


def sample_domain_ha(model, Nf, t_seq, args, device='cpu'):
    """Hybrid adaptive sampling: random exploration plus high-residual exploitation."""
    fraction = min(max(float(getattr(args, 'ha_fraction', 0.5)), 0.0), 1.0)
    candidate_factor = max(1, int(getattr(args, 'ha_candidate_factor', 4)))
    n_adapt = int(round(Nf * fraction))
    n_random = max(0, Nf - n_adapt)

    if n_adapt == 0:
        return sample_domain(Nf, device=device)

    x_cand, y_cand = sample_domain(max(Nf, candidate_factor * Nf), device=device)
    res = pde_residuals(model, x_cand, y_cand, t_seq, device=device, args=args)
    score = torch.mean(res.detach().view(x_cand.shape[0], t_seq.shape[0], 3) ** 2, dim=(1, 2))
    top_idx = torch.topk(score, k=min(n_adapt, score.numel()), largest=True).indices
    x_adapt = x_cand[top_idx].detach()
    y_adapt = y_cand[top_idx].detach()

    if n_random > 0:
        x_rand, y_rand = sample_domain(n_random, device=device)
        x = torch.cat([x_adapt, x_rand], dim=0)
        y = torch.cat([y_adapt, y_rand], dim=0)
    else:
        x, y = x_adapt, y_adapt
    return x[:Nf], y[:Nf]


# ---------------------------
# Training / dataset creation
# ---------------------------


def sample_domain(N, x_lb=0.0, x_ub=1.0, y_lb=0.0, y_ub=1.0, device='cpu'):
    x = torch.rand(N, 1, device=device) * (x_ub - x_lb) + x_lb
    y = torch.rand(N, 1, device=device) * (y_ub - y_lb) + y_lb
    return x, y


def sample_boundary(Nb, t_seq, device='cpu'):
    # sample points on boundary of unit square
    # choose randomly one of four edges
    edges = torch.randint(0, 4, (Nb,), device=device)
    s = torch.rand(Nb, 1, device=device)
    x = torch.zeros(Nb, 1, device=device)
    y = torch.zeros(Nb, 1, device=device)
    # left (x=0)
    mask = edges == 0
    x[mask] = 0.0
    y[mask] = s[mask]
    # right (x=1)
    mask = edges == 1
    x[mask] = 1.0
    y[mask] = s[mask]
    # bottom (y=0)
    mask = edges == 2
    x[mask] = s[mask]
    y[mask] = 0.0
    # top (y=1)
    mask = edges == 3
    x[mask] = s[mask]
    y[mask] = 1.0

    # replicate across time sequence for BC enforcement
    Nb = x.shape[0]
    seq_len = t_seq.shape[0]
    x_rep = x.unsqueeze(1).repeat(1, seq_len, 1).view(-1, 1)
    y_rep = y.unsqueeze(1).repeat(1, seq_len, 1).view(-1, 1)
    t_rep = t_seq.view(1, seq_len, 1).repeat(Nb, 1, 1).view(-1, 1)
    return x_rep, y_rep, t_rep


def initial_condition(x, y, args=None, device='cpu'):
    # Gaussian E_z initial pulse centered at (0.5,0.5)
    x0 = 0.5
    y0 = 0.5
    sigma = 0.02
    E0 = torch.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2.0 * sigma)).to(device)
    # default zero magnetic field
    Hx0 = torch.zeros_like(E0)
    Hy0 = torch.zeros_like(E0)

    # if helical magnetic source requested, initialize H fields as a spiral
    if args is not None and getattr(args, 'source', 'none') == 'helical_magnetic':
        # center and spiral parameters
        cx = 0.5
        cy = 0.5
        A = float(getattr(args, 'source_amp', 1.0))
        k = float(getattr(args, 'helix_k', 10.0))
        # compute polar coords
        xr = (x - cx).view(-1)
        yr = (y - cy).view(-1)
        theta = torch.atan2(yr, xr)
        r = torch.sqrt(xr ** 2 + yr ** 2) + 1e-6
        # spiral angle = theta + k * r
        phi = theta + k * r
        # define H as tangential spiral field
        Hx_sp = A * (-torch.sin(phi)).view(-1, 1)
        Hy_sp = A * (torch.cos(phi)).view(-1, 1)
        Hx0 = Hx_sp
        Hy0 = Hy_sp

    return torch.cat([E0, Hx0, Hy0], dim=1)


def analytic_tmz_fields(x, y, t, kx, ky):
    """Manufactured source-free TMz solution used for supervised validation."""
    kx_t = float(kx)
    ky_t = float(ky)
    omega = math.sqrt(kx_t ** 2 + ky_t ** 2)
    if not torch.is_tensor(t):
        t = torch.tensor(t, dtype=x.dtype, device=x.device)
    t = t.to(dtype=x.dtype, device=x.device)
    if t.dim() == 0:
        t = torch.full_like(x, float(t.item()))
    elif t.shape != x.shape:
        t = t.view(-1, 1)
    E = torch.cos(kx_t * x) * torch.cos(ky_t * y) * torch.cos(omega * t)
    Hx = (ky_t / omega) * torch.cos(kx_t * x) * torch.sin(ky_t * y) * torch.sin(omega * t)
    Hy = -(kx_t / omega) * torch.sin(kx_t * x) * torch.cos(ky_t * y) * torch.sin(omega * t)
    return torch.cat([E, Hx, Hy], dim=1)


def train(args):
    seed = int(getattr(args, 'seed', 1234))
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(args, device)
    # support different training methods: fixed, anneal, hyper
    method = getattr(args, 'method', 'fixed')
    hyper = None
    if method == 'hyper':
        # create a small hypernetwork that predicts positive scaling factors
        hyper = HyperNet(
            hidden=getattr(args, 'hyper_hidden', 32),
            n_layers=getattr(args, 'hyper_layers', 2),
            activation=getattr(args, 'hyper_activation', 'relu'),
            device=device,
        ).to(device)
        # joint optimization of model and hypernetwork
        optimizer = optim.AdamW(
            list(model.parameters()) + list(hyper.parameters()),
            lr=args.lr,
            weight_decay=float(getattr(args, 'weight_decay', 0.0)),
        )
    else:
        optimizer = optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=float(getattr(args, 'weight_decay', 0.0)),
        )
    scheduler = None
    if getattr(args, 'lr_scheduler', 'none') == 'cosine' and int(getattr(args, 'epochs', 0)) > 0:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(args.epochs)),
            eta_min=float(getattr(args, 'min_lr', 0.0)),
        )

    # prepare results directory and checkpointing
    import os, time, csv
    results_root = getattr(args, 'results_root', '')
    if results_root:
        out_dir = results_root if os.path.isabs(results_root) else os.path.join(os.path.dirname(__file__), results_root)
    else:
        out_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(out_dir, exist_ok=True)
    # create a run-specific output folder to avoid overwriting
    run_start_time = time.time()
    stamp = time.strftime('%Y%m%d_%H%M%S')
    src_name = getattr(args, 'source', 'none')
    method = getattr(args, 'method', 'fixed')
    # include method in run folder name for easier identification
    run_dir = os.path.join(out_dir, f"run_{src_name}_{method}_{stamp}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)
    print(f"Run directory: {run_dir}")
    checkpoint_interval = max(50, args.log_every * 10)

    # time sequence (shared across samples)
    seq_len = args.seq_len
    t_seq = torch.linspace(0.0, args.T, seq_len, device=device)
    constraint_mode = getattr(args, 'constraint_mode', 'legacy')
    use_analytic_constraints = args.use_dataset and constraint_mode == 'analytic'

    validation_grid = None
    eval_every = int(getattr(args, 'eval_every', 0))
    if args.use_dataset and eval_every > 0:
        eval_grid = max(8, int(getattr(args, 'eval_grid', 32)))
        xs_val = torch.linspace(0.0, 1.0, eval_grid, device=device)
        ys_val = torch.linspace(0.0, 1.0, eval_grid, device=device)
        X_val, Y_val = torch.meshgrid(xs_val, ys_val, indexing='xy')
        x_val = X_val.reshape(-1, 1)
        y_val = Y_val.reshape(-1, 1)
        t_val = torch.full_like(x_val, float(args.T))
        u_val = analytic_tmz_fields(x_val, y_val, t_val, args.kx, args.ky)
        validation_grid = (x_val, y_val, t_val, u_val)

    # load checkpoint if requested
    if hasattr(args, 'load_checkpoint') and args.load_checkpoint:
        ckpt_path = args.load_checkpoint
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device)
            if 'model_state' in ckpt:
                model.load_state_dict(ckpt['model_state'])
            else:
                model.load_state_dict(ckpt)
            if 'optim_state' in ckpt and isinstance(optimizer, optim.Optimizer):
                try:
                    optimizer.load_state_dict(ckpt['optim_state'])
                except Exception:
                    pass
            # load hypernetwork state if present and hyper was created
            if hyper is not None and isinstance(ckpt, dict) and 'hyper_state' in ckpt:
                try:
                    hyper.load_state_dict(ckpt['hyper_state'])
                except Exception:
                    pass
            print(f"Loaded checkpoint: {ckpt_path}")
        else:
            print(f"Checkpoint not found: {ckpt_path}")

    # optionally generate a manufactured (analytic) dataset that satisfies Maxwell eqs
    dataset = None
    if args.use_dataset:
        def gen_analytic_dataset(Ndata, kx_val, ky_val, Tval, t_sequence):
            # sample x,y,t uniformly in domain
            x = torch.rand(Ndata, 1, device=device)
            y = torch.rand(Ndata, 1, device=device)
            if getattr(args, 'data_time_mode', 'random') == 'sequence':
                idx = torch.randint(0, t_sequence.shape[0], (Ndata, 1), device=device)
                t = t_sequence[idx.view(-1)].view(Ndata, 1)
            else:
                t = torch.rand(Ndata, 1, device=device) * Tval
            # analytic fields
            u = analytic_tmz_fields(x, y, t, kx_val, ky_val)
            noise_std = float(getattr(args, 'data_noise_std', 0.0))
            if noise_std > 0.0:
                scale = torch.std(u, dim=0, keepdim=True).clamp_min(1e-6)
                u = u + noise_std * scale * torch.randn_like(u)
            return x, y, t, u

        x_data, y_data, t_data, u_data = gen_analytic_dataset(args.Ndata, args.kx, args.ky, args.T, t_seq)
        # save dataset
        import os
        np.savez_compressed(os.path.join(out_dir, 'dataset.npz'), x=x_data.cpu().numpy(), y=y_data.cpu().numpy(), t=t_data.cpu().numpy(), u=u_data.cpu().numpy())
        print(f"Saved analytic dataset to: {os.path.join(out_dir, 'dataset.npz')}")
        dataset = (x_data, y_data, t_data, u_data)

    # prepare initial condition points
    Ni = args.Ni
    x_ic, y_ic = sample_domain(Ni, device=device)
    if use_analytic_constraints:
        u_ic = analytic_tmz_fields(x_ic, y_ic, torch.zeros_like(x_ic), args.kx, args.ky)
    else:
        u_ic = initial_condition(x_ic, y_ic, args=args, device=device)

    # boundary points
    Nb = args.Nb
    x_bc, y_bc, t_bc = sample_boundary(Nb, t_seq, device=device)

    # collocation points
    Nf = args.Nf

    active_mask = active_task_mask(dataset, device)
    previous_softadapt_losses = None
    cached_grad_scales = normalize_active_scales(torch.ones(len(TASK_NAMES), device=device), active_mask)
    previous_adaptive_scales = None
    ha_points = None

    loss_history = []
    if args.epochs > 0:
        for ep in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad()

            # sample collocation points
            sampling = getattr(args, 'sampling', 'random')
            if sampling == 'ha':
                ha_every = max(1, int(getattr(args, 'ha_every', 1)))
                if ha_points is None or ep == 1 or ep % ha_every == 0:
                    ha_points = sample_domain_ha(model, Nf, t_seq, args, device=device)
                x_f, y_f = ha_points
            else:
                x_f, y_f = sample_domain(Nf, device=device)

            # compute PDE residuals (includes optional Jz sources)
            res = pde_residuals(model, x_f, y_f, t_seq, device=device, args=args)
            loss_phys = torch.mean(res ** 2)

            # initial condition loss (t=0)
            t0 = torch.tensor([0.0], device=device)
            pred_ic = model.forward(x_ic, y_ic, t0)  # (Ni,1,3)
            pred_ic = pred_ic[:, 0, :]
            loss_ic = mse(pred_ic, u_ic)

            # boundary loss (we enforce fields ~ 0 on boundary for all times)
            x_bc_in = x_bc.requires_grad_(False)
            y_bc_in = y_bc.requires_grad_(False)
            # t_bc needs require_grad if used in residual; for BC just evaluate
            pred_bc = model.forward(x_bc_in.view(-1, 1), y_bc_in.view(-1, 1), t_bc.view(-1, 1))
            pred_bc = pred_bc.view(-1, 3)
            if use_analytic_constraints:
                target_bc = analytic_tmz_fields(
                    x_bc_in.view(-1, 1),
                    y_bc_in.view(-1, 1),
                    t_bc.view(-1, 1),
                    args.kx,
                    args.ky,
                )
                loss_bc = mse(pred_bc, target_bc)
            else:
                loss_bc = torch.mean(pred_bc ** 2)

            # supervised dataset loss (if dataset provided)
            loss_data = torch.tensor(0.0, device=device)
            if dataset is not None:
                x_d, y_d, t_d, u_d = dataset
                preds = []
                # evaluate per-sample to allow different times per sample
                for i in range(x_d.shape[0]):
                    xi = x_d[i:i+1]
                    yi = y_d[i:i+1]
                    ti = t_d[i:i+1]
                    p = model.forward(xi, yi, ti)  # (1,1,3)
                    preds.append(p.view(3))
                preds = torch.stack(preds, dim=0)
                loss_data = mse(preds, u_d)

            loss_terms = {
                'phys': loss_phys,
                'ic': loss_ic,
                'bc': loss_bc,
                'data': loss_data,
            }
            loss_barrier = torch.tensor(0.0, device=device)
            current_loss_values = [float(loss_terms[name].detach().item()) for name in TASK_NAMES]
            base_weights = torch.tensor(
                [
                    float(args.w_phys),
                    float(args.w_ic),
                    float(args.w_bc),
                    float(args.w_data) if dataset is not None else 0.0,
                ],
                dtype=torch.float32,
                device=device,
            )
            diag = {}
            grad_vectors = None
            need_grad_vectors = (
                method in ('gradnorm', 'ntk')
                and (ep == 1 or ep % max(1, int(getattr(args, 'adapt_every', 1))) == 0)
            )
            diagnostics_every = int(getattr(args, 'diagnostics_every', 0))
            need_diagnostics = diagnostics_every > 0 and (ep == 1 or ep % diagnostics_every == 0)
            if need_grad_vectors or need_diagnostics:
                diag, grad_vectors = compute_gradient_diagnostics(model, loss_terms, active_mask)

            # determine effective weights depending on chosen method
            if method == 'fixed':
                scales = normalize_active_scales(torch.ones(len(TASK_NAMES), device=device), active_mask)
            elif method == 'anneal':
                # simple annealing: ramp up physics weight over early epochs
                tau = max(1.0, args.epochs / 5.0)
                ramp = 1.0 - math.exp(-ep / tau)
                scales = normalize_active_scales(torch.tensor([ramp, 1.0, 1.0, 1.0], dtype=torch.float32, device=device), active_mask)
            elif method == 'hyper' and hyper is not None:
                # hypernetwork produces scaling factors (positive)
                ep_norm = torch.tensor([[float(ep) / max(1.0, float(args.epochs))]], dtype=torch.float32, device=device)
                scales = hyper(ep_norm, active_mask=active_mask)
                gamma = float(getattr(args, 'hyper_barrier_gamma', 0.0))
                if gamma > 0.0:
                    active_scales = scales[active_mask.to(dtype=torch.bool, device=device)]
                    loss_barrier = gamma * torch.mean(-torch.log(active_scales + 1e-8))
            elif method == 'softadapt':
                scales = softadapt_scales(
                    current_loss_values,
                    previous_softadapt_losses,
                    active_mask,
                    beta=float(getattr(args, 'softadapt_beta', 10.0)),
                    device=device,
                    ratio_min=float(getattr(args, 'softadapt_ratio_min', 0.0)),
                    ratio_max=float(getattr(args, 'softadapt_ratio_max', 0.0)),
                )
            elif method in ('gradnorm', 'ntk'):
                if need_grad_vectors and grad_vectors is not None:
                    cached_grad_scales = grad_based_scales(grad_vectors, active_mask, mode=method, device=device)
                    cached_grad_scales = clamp_and_normalize_scales(
                        cached_grad_scales,
                        active_mask,
                        min_value=float(getattr(args, 'weight_min', 0.05)),
                        max_value=float(getattr(args, 'weight_max', 20.0)),
                    )
                scales = cached_grad_scales.detach()
            else:
                # fallback to fixed
                scales = normalize_active_scales(torch.ones(len(TASK_NAMES), device=device), active_mask)

            if getattr(args, 'clip_scales', False) and method != 'fixed':
                scales = clamp_and_normalize_scales(
                    scales,
                    active_mask,
                    min_value=float(getattr(args, 'weight_min', 0.05)),
                    max_value=float(getattr(args, 'weight_max', 20.0)),
                )

            if method != 'fixed':
                scales = stabilize_adaptive_scales(
                    scales,
                    previous_adaptive_scales,
                    active_mask,
                    ep,
                    args,
                    device,
                )
                if getattr(args, 'clip_scales', False):
                    scales = clamp_and_normalize_scales(
                        scales,
                        active_mask,
                        min_value=float(getattr(args, 'weight_min', 0.05)),
                        max_value=float(getattr(args, 'weight_max', 20.0)),
                    )

            effective_weights = base_weights * scales
            losses_vec = component_tensor(loss_terms, device)
            loss = torch.sum(effective_weights * losses_vec) + loss_barrier

            loss.backward()
            grad_clip = float(getattr(args, 'grad_clip', 0.0))
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(
                    [p for group in optimizer.param_groups for p in group['params'] if p.grad is not None],
                    max_norm=grad_clip,
                )
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            previous_softadapt_losses = current_loss_values
            previous_adaptive_scales = scales.detach()

            val_metrics = {
                'val_E_l2_rel': float('nan'),
                'val_field_l2_rel': float('nan'),
                'val_E_mape_pct': float('nan'),
            }
            if validation_grid is not None and (ep == 1 or ep % eval_every == 0 or ep == args.epochs):
                model.eval()
                x_val, y_val, t_val, u_val = validation_grid
                with torch.no_grad():
                    pred_val = model.forward(x_val, y_val, t_val)[:, 0, :]
                err_val = pred_val - u_val
                e_err = err_val[:, 0]
                e_ref = u_val[:, 0]
                val_metrics['val_E_l2_rel'] = float(
                    torch.linalg.vector_norm(e_err) / (torch.linalg.vector_norm(e_ref) + 1e-12)
                )
                val_metrics['val_field_l2_rel'] = float(
                    torch.linalg.vector_norm(err_val) / (torch.linalg.vector_norm(u_val) + 1e-12)
                )
                val_metrics['val_E_mape_pct'] = float(
                    100.0 * torch.mean(torch.abs(e_err)) / (torch.mean(torch.abs(e_ref)) + 1e-12)
                )
                model.train()

            # record losses for this epoch
            # record weights used for debugging/plotting, include method name
            row = {
                'epoch': ep,
                'loss': float(loss.detach().item()),
                'phys': float(loss_phys.detach().item()),
                'ic': float(loss_ic.detach().item()),
                'bc': float(loss_bc.detach().item()),
                'data': float(loss_data.detach().item()),
                'barrier': float(loss_barrier.detach().item()),
                'w_phys': float(effective_weights[0].detach().item()),
                'w_ic': float(effective_weights[1].detach().item()),
                'w_bc': float(effective_weights[2].detach().item()),
                'w_data': float(effective_weights[3].detach().item()),
                'scale_phys': float(scales[0].detach().item()),
                'scale_ic': float(scales[1].detach().item()),
                'scale_bc': float(scales[2].detach().item()),
                'scale_data': float(scales[3].detach().item()),
                'method': method,
                'sampling': sampling,
                'model': getattr(args, 'model', 'pinn_lstm'),
                'hyper_hidden': getattr(args, 'hyper_hidden', 32),
                'hyper_layers': getattr(args, 'hyper_layers', 2),
                'hyper_activation': getattr(args, 'hyper_activation', 'relu'),
                'hyper_barrier_gamma': getattr(args, 'hyper_barrier_gamma', 0.0),
                'data_noise_std': getattr(args, 'data_noise_std', 0.0),
                'seed': seed,
                'lr': optimizer.param_groups[0]['lr'],
            }
            row.update(val_metrics)
            row.update(diag)
            loss_history.append(row)

            # save periodic checkpoints
            if ep % checkpoint_interval == 0:
                ckpt_path = os.path.join(run_dir, f'checkpoint_epoch{ep}.pth')
                ckpt_dict = {
                    'epoch': ep,
                    'model_state': model.state_dict(),
                    'optim_state': optimizer.state_dict(),
                    'model_type': getattr(args, 'model', 'pinn_lstm'),
                    'model_config': {
                        'pinn_hidden': getattr(args, 'pinn_hidden', 64),
                        'pinn_layers': getattr(args, 'pinn_layers', 4),
                        'pinn_activation': getattr(args, 'pinn_activation', 'tanh'),
                    },
                }
                if hyper is not None:
                    ckpt_dict['hyper_state'] = hyper.state_dict()
                torch.save(ckpt_dict, ckpt_path)
                print(f"Saved checkpoint: {ckpt_path}")

            if ep % args.log_every == 0 or ep == 1:
                val_text = ''
                if math.isfinite(val_metrics['val_E_l2_rel']):
                    val_text = f" val_E_l2={val_metrics['val_E_l2_rel']:.3e}"
                print(f"Epoch {ep:05d}: loss={loss.item():.6e} phys={loss_phys.item():.3e} ic={loss_ic.item():.3e} bc={loss_bc.item():.3e}{val_text}")

    # after training, save loss history CSV and plot
    csv_path = os.path.join(run_dir, 'loss_history.csv')
    with open(csv_path, 'w', newline='') as cf:
        # include weight columns and method so user can inspect annealing/hyper choices over epochs
        diag_fields = (
            [f'grad_{name}' for name in TASK_NAMES]
            + [f'cos_{left}_{right}' for left, right in TASK_PAIRS]
            + ['conflict_fraction', 'min_cosine']
        )
        fieldnames = [
            'epoch', 'loss', 'phys', 'ic', 'bc', 'data',
            'barrier',
            'w_phys', 'w_ic', 'w_bc', 'w_data',
            'scale_phys', 'scale_ic', 'scale_bc', 'scale_data',
            'method', 'sampling', 'model',
            'hyper_hidden', 'hyper_layers', 'hyper_activation',
            'hyper_barrier_gamma', 'data_noise_std', 'seed', 'lr',
            'val_E_l2_rel', 'val_field_l2_rel', 'val_E_mape_pct',
        ] + diag_fields
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        for row in loss_history:
            writer.writerow(row)
    # plot loss
    try:
        epochs_list = [r['epoch'] for r in loss_history]
        losses_list = [r['loss'] for r in loss_history]
        plt.figure(figsize=(6,4))
        plt.plot(epochs_list, losses_list, '-o')
        plt.xlabel('Epoch')
        plt.ylabel('Training loss')
        plt.title('Training loss vs Epoch')
        plt.grid(True)
        loss_plot_path = os.path.join(run_dir, 'loss_curve.png')
        plt.savefig(loss_plot_path, dpi=200)
        print(f"Saved loss curve to: {loss_plot_path}")
    except Exception:
        pass

    # after training, visualize E at final time
    model.eval()
    nx = ny = 64
    xs = np.linspace(0, 1, nx)
    ys = np.linspace(0, 1, ny)
    X, Y = np.meshgrid(xs, ys)
    x_grid = torch.tensor(X.flatten(), dtype=torch.float32, device=device).unsqueeze(-1)
    y_grid = torch.tensor(Y.flatten(), dtype=torch.float32, device=device).unsqueeze(-1)
    t_final = torch.tensor([args.T], device=device)
    with torch.no_grad():
        out = model.forward(x_grid, y_grid, t_final)  # (N,1,3)
    E_final = out[:, 0, 0].cpu().numpy().reshape(nx, ny)
    Hx_final = out[:, 0, 1].cpu().numpy().reshape(nx, ny)
    Hy_final = out[:, 0, 2].cpu().numpy().reshape(nx, ny)

    plt.figure(figsize=(6,5))
    plt.pcolormesh(X, Y, E_final, shading='auto')
    plt.colorbar()
    plt.title('E_z at final time')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.tight_layout()
    # save figure to results directory
    import os
    out_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(run_dir, f'E_final_{src_name}.png')
    plt.savefig(out_path, dpi=200)
    print(f"Saved final field image to: {out_path}")

    # If analytic dataset was used, compute true field and error maps at final time
    if dataset is not None:
        kx_t = float(args.kx)
        ky_t = float(args.ky)
        omega = math.sqrt(kx_t ** 2 + ky_t ** 2)
        E_true = np.cos(kx_t * X) * np.cos(ky_t * Y) * math.cos(omega * args.T)
        E_err = np.abs(E_true - E_final)
        # save true, pred, error images
        true_path = os.path.join(run_dir, 'E_true.png')
        pred_path = os.path.join(run_dir, 'E_pred.png')
        err_path = os.path.join(run_dir, 'E_error.png')

        plt.figure(figsize=(6,5))
        plt.pcolormesh(X, Y, E_true, shading='auto')
        plt.colorbar()
        plt.title('E_z true at final time')
        plt.tight_layout()
        plt.savefig(true_path, dpi=200)

        plt.figure(figsize=(6,5))
        plt.pcolormesh(X, Y, E_final, shading='auto')
        plt.colorbar()
        plt.title('E_z pred at final time')
        plt.tight_layout()
        plt.savefig(pred_path, dpi=200)

        plt.figure(figsize=(6,5))
        plt.pcolormesh(X, Y, E_err, shading='auto')
        plt.colorbar()
        plt.title('E_z absolute error at final time')
        plt.tight_layout()
        plt.savefig(err_path, dpi=200)
        print(f"Saved true/pred/error images to: {true_path}, {pred_path}, {err_path}")

    # save Hx/Hy maps and H magnitude + quiver
    try:
        # H heatmaps
        hx_path = os.path.join(run_dir, f'Hx_final_{src_name}.png')
        hy_path = os.path.join(run_dir, f'Hy_final_{src_name}.png')
        plt.figure(figsize=(6,5))
        plt.pcolormesh(X, Y, Hx_final, shading='auto')
        plt.colorbar()
        plt.title('Hx at final time')
        plt.tight_layout()
        plt.savefig(hx_path, dpi=200)

        plt.figure(figsize=(6,5))
        plt.pcolormesh(X, Y, Hy_final, shading='auto')
        plt.colorbar()
        plt.title('Hy at final time')
        plt.tight_layout()
        plt.savefig(hy_path, dpi=200)

        # H magnitude and quiver (downsample for clarity)
        Hmag = np.sqrt(Hx_final ** 2 + Hy_final ** 2)
        hm_path = os.path.join(run_dir, f'H_mag_{src_name}.png')
        plt.figure(figsize=(6,5))
        plt.pcolormesh(X, Y, Hmag, shading='auto')
        plt.colorbar()
        plt.title('H magnitude at final time')
        plt.tight_layout()
        plt.savefig(hm_path, dpi=200)

        q_path = os.path.join(run_dir, f'H_quiver_{src_name}.png')
        plt.figure(figsize=(6,6))
        step = max(1, nx // 20)
        plt.quiver(X[::step, ::step], Y[::step, ::step], Hx_final.reshape(nx, ny)[::step, ::step], Hy_final.reshape(nx, ny)[::step, ::step])
        plt.title('H vector field (quiver)')
        plt.tight_layout()
        plt.savefig(q_path, dpi=200)
        print(f"Saved H visualizations to: {hx_path}, {hy_path}, {hm_path}, {q_path}")
    except Exception:
        pass

    # save final checkpoint and metrics
    ckpt_path = os.path.join(run_dir, f'checkpoint_final_{src_name}.pth')
    ckpt_dict = {
        'epoch': args.epochs,
        'model_state': model.state_dict(),
        'optim_state': optimizer.state_dict(),
        'model_type': getattr(args, 'model', 'pinn_lstm'),
        'model_config': {
            'pinn_hidden': getattr(args, 'pinn_hidden', 64),
            'pinn_layers': getattr(args, 'pinn_layers', 4),
            'pinn_activation': getattr(args, 'pinn_activation', 'tanh'),
        },
    }
    if hyper is not None:
        ckpt_dict['hyper_state'] = hyper.state_dict()
    torch.save(ckpt_dict, ckpt_path)
    print(f"Saved final checkpoint to: {ckpt_path}")

    # compute simple metrics and save
    metrics_path = os.path.join(run_dir, 'metrics.txt')
    try:
        with open(metrics_path, 'w') as mf:
            mf.write(f"Runtime_seconds: {time.time() - run_start_time:.6f}\n")
            mf.write(f"Device: {device}\n")
            mf.write(f"Model: {getattr(args, 'model', 'pinn_lstm')}\n")
            mf.write(f"Method: {method}\n")
            mf.write(f"Sampling: {getattr(args, 'sampling', 'random')}\n")
            if dataset is not None:
                kx_t = float(args.kx)
                ky_t = float(args.ky)
                omega = math.sqrt(kx_t ** 2 + ky_t ** 2)
                E_true = np.cos(kx_t * X) * np.cos(ky_t * Y) * math.cos(omega * args.T)
                Hx_true = (ky_t / omega) * np.cos(kx_t * X) * np.sin(ky_t * Y) * math.sin(omega * args.T)
                Hy_true = -(kx_t / omega) * np.sin(kx_t * X) * np.cos(ky_t * Y) * math.sin(omega * args.T)
                for name, pred, true in (
                    ('E', E_final, E_true),
                    ('Hx', Hx_final, Hx_true),
                    ('Hy', Hy_final, Hy_true),
                ):
                    l2_rel = np.linalg.norm(true - pred) / (np.linalg.norm(true) + 1e-12)
                    max_abs = np.max(np.abs(true - pred))
                    mf.write(f"{name}_l2_rel: {l2_rel:.6e}\n{name}_max_abs: {max_abs:.6e}\n")
            else:
                mf.write(f"Final_loss: {loss_history[-1]['loss'] if loss_history else 0.0}\n")
        print(f"Saved metrics to: {metrics_path}")
    except Exception as e:
        print(f"Could not save metrics to {metrics_path}: {e}")

    # ---- Integrate figure generation (non-fatal, opt-in) ----
    if getattr(args, 'make_figs', False):
        try:
            import os
            figs_out = os.path.join(os.path.dirname(__file__), 'figs_out')
            os.makedirs(figs_out, exist_ok=True)
            try:
                import fig as figmod
                for fname in ('plot_physical_model', 'plot_1d_comparison', 'plot_loss_ablation'):
                    if hasattr(figmod, fname):
                        try:
                            getattr(figmod, fname)(out_dir=figs_out, show=False)
                        except Exception as e:
                            print(f"fig.{fname} raised during generation: {e}")
                print(f"Generated publication figures (if fig.py available) into: {figs_out}")
            except Exception as e:
                print(f"Could not import or run fig.py plot helpers: {e}")
        except Exception:
            # keep silent - figure generation is optional
            pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # Use conservative defaults from DEFAULT_CONFIG to reduce OOM risk when run without arguments
    parser.add_argument('--epochs', type=int, default=DEFAULT_CONFIG.get('epochs', 100), help='training epochs')
    parser.add_argument('--lr', type=float, default=DEFAULT_CONFIG.get('lr', 1e-3))
    parser.add_argument('--weight_decay', type=float, default=0.0, help='AdamW weight decay; 0 keeps Adam-style behavior')
    parser.add_argument('--lr_scheduler', type=str, choices=['none', 'cosine'], default='none', help='learning-rate schedule')
    parser.add_argument('--min_lr', type=float, default=0.0, help='minimum learning rate for cosine scheduler')
    parser.add_argument('--Nf', type=int, default=DEFAULT_CONFIG.get('Nf', 400), help='collocation points per epoch')
    parser.add_argument('--Ni', type=int, default=DEFAULT_CONFIG.get('Ni', 100), help='initial condition points')
    parser.add_argument('--Nb', type=int, default=DEFAULT_CONFIG.get('Nb', 100), help='boundary points')
    parser.add_argument('--T', type=float, default=DEFAULT_CONFIG.get('T', 0.5), help='final time')
    parser.add_argument('--seq_len', type=int, default=DEFAULT_CONFIG.get('seq_len', 6), help='time sequence length')
    parser.add_argument('--w_phys', type=float, default=DEFAULT_CONFIG.get('w_phys', 1.0))
    parser.add_argument('--w_ic', type=float, default=DEFAULT_CONFIG.get('w_ic', 100.0))
    parser.add_argument('--w_bc', type=float, default=DEFAULT_CONFIG.get('w_bc', 10.0))
    parser.add_argument('--use_dataset', action='store_true', help='use analytic manufactured dataset for supervised loss')
    parser.add_argument('--Ndata', type=int, default=DEFAULT_CONFIG.get('Ndata', 500), help='number of analytic dataset samples')
    parser.add_argument('--data_time_mode', type=str, choices=['random', 'sequence'], default='random', help='time sampling mode for analytic supervised data')
    parser.add_argument('--constraint_mode', type=str, choices=['legacy', 'analytic'], default='legacy', help='initial/boundary target mode when using analytic data')
    parser.add_argument('--eval_every', type=int, default=0, help='epoch interval for analytic validation metrics; 0 disables validation logging')
    parser.add_argument('--eval_grid', type=int, default=32, help='grid size for analytic validation metrics')
    parser.add_argument('--data_noise_std', type=float, default=0.0, help='relative Gaussian noise std added to supervised data labels')
    parser.add_argument('--kx', type=float, default=DEFAULT_CONFIG.get('kx', 2.0 * math.pi), help='wave number kx for analytic solution')
    parser.add_argument('--ky', type=float, default=DEFAULT_CONFIG.get('ky', 2.0 * math.pi), help='wave number ky for analytic solution')
    parser.add_argument('--w_data', type=float, default=DEFAULT_CONFIG.get('w_data', 100.0), help='weight for supervised data loss')
    parser.add_argument('--load_checkpoint', type=str, default=DEFAULT_CONFIG.get('load_checkpoint', ''), help='path to checkpoint to load before training/eval')
    parser.add_argument('--log_every', type=int, default=DEFAULT_CONFIG.get('log_every', 50))
    parser.add_argument('--seed', type=int, default=DEFAULT_CONFIG.get('seed', 1234), help='random seed for reproducible experiments')
    parser.add_argument('--results_root', type=str, default='', help='directory where run folders and datasets are written')
    parser.add_argument('--model', type=str, choices=['pinn_lstm', 'pinn_mlp'], default='pinn_lstm', help='model architecture: PINN-LSTM or standard MLP PINN')
    parser.add_argument('--pinn_hidden', type=int, default=64, help='hidden width for standard MLP PINN baseline')
    parser.add_argument('--pinn_layers', type=int, default=4, help='hidden layer count for standard MLP PINN baseline')
    parser.add_argument('--pinn_activation', type=str, choices=['tanh', 'relu', 'gelu', 'silu', 'swish'], default='tanh', help='activation for standard MLP PINN baseline')
    parser.add_argument('--method', type=str, choices=['fixed', 'anneal', 'hyper', 'softadapt', 'gradnorm', 'ntk'], default='fixed', help='loss weighting method')
    parser.add_argument('--sampling', type=str, choices=['random', 'ha'], default='random', help='collocation sampling method')
    parser.add_argument('--hyper_hidden', type=int, default=32, help='hidden width of the hypernetwork weight generator')
    parser.add_argument('--hyper_layers', type=int, default=2, help='hidden layer count of the hypernetwork weight generator')
    parser.add_argument('--hyper_activation', type=str, choices=['tanh', 'relu', 'gelu', 'silu', 'swish'], default='relu', help='activation of the hypernetwork')
    parser.add_argument('--hyper_barrier_gamma', type=float, default=0.0, help='log-barrier regularization coefficient for hypernetwork weight collapse sensitivity')
    parser.add_argument('--softadapt_beta', type=float, default=10.0, help='SoftAdapt sharpness for loss-ratio weighting')
    parser.add_argument('--softadapt_ratio_min', type=float, default=0.0, help='minimum SoftAdapt loss ratio before softmax; 0 disables lower clipping')
    parser.add_argument('--softadapt_ratio_max', type=float, default=0.0, help='maximum SoftAdapt loss ratio before softmax; 0 disables upper clipping')
    parser.add_argument('--adapt_every', type=int, default=1, help='epoch interval for GradNorm/NTK-style gradient-based weight updates')
    parser.add_argument('--weight_min', type=float, default=0.05, help='minimum normalized adaptive scale for gradient-based methods')
    parser.add_argument('--weight_max', type=float, default=20.0, help='maximum normalized adaptive scale for gradient-based methods')
    parser.add_argument('--clip_scales', action='store_true', help='clip and renormalize adaptive scales for all adaptive weighting methods')
    parser.add_argument('--adaptive_warmup_epochs', type=int, default=0, help='epochs using fixed loss scales before adaptive weighting starts')
    parser.add_argument('--adaptive_ramp_epochs', type=int, default=0, help='epochs used to blend from fixed to adaptive scales after warmup')
    parser.add_argument('--scale_ema_alpha', type=float, default=1.0, help='EMA update rate for adaptive scales; 1 disables smoothing')
    parser.add_argument('--max_scale_change', type=float, default=0.0, help='maximum per-epoch multiplicative change in adaptive scales; <=1 disables')
    parser.add_argument('--grad_clip', type=float, default=0.0, help='global gradient norm clipping threshold; 0 disables clipping')
    parser.add_argument('--diagnostics_every', type=int, default=0, help='epoch interval for gradient norm/cosine diagnostics; 0 disables extra diagnostics')
    parser.add_argument('--ha_fraction', type=float, default=0.5, help='fraction of collocation points selected from high-residual HA candidates')
    parser.add_argument('--ha_candidate_factor', type=int, default=4, help='candidate pool multiplier for HA sampling')
    parser.add_argument('--ha_every', type=int, default=1, help='epoch interval for refreshing HA collocation points')
    parser.add_argument('--make_figs', action='store_true', help='also regenerate publication figures after training')
    # Source configuration: none | line_current | multi_tanh | helical_magnetic
    parser.add_argument('--source', type=str, default='none', choices=['none', 'line_current', 'multi_tanh', 'helical_magnetic'], help='type of source to apply')
    parser.add_argument('--source_x', type=float, default=0.5, help='x position for line/point current')
    parser.add_argument('--source_y', type=float, default=0.5, help='y position for line/point current')
    parser.add_argument('--source_amp', type=float, default=1.0, help='amplitude of source')
    parser.add_argument('--source_sigma', type=float, default=0.02, help='spatial width for Gaussian source')
    parser.add_argument('--source_omega', type=float, default=2.0 * math.pi, help='temporal frequency of source')
    parser.add_argument('--source_xs', type=str, default='0.3,0.5,0.7', help='comma-separated x positions for multi_tanh')
    parser.add_argument('--line_width', type=float, default=0.02, help='width for tanh multi-line sources')
    parser.add_argument('--helix_k', type=float, default=10.0, help='helix winding parameter for helical magnetic init')
    args = parser.parse_args()

    # Run and catch CUDA OOM to provide actionable advice instead of hard crash
    try:
        train(args)
    except RuntimeError as e:
        msg = str(e).lower()
        if 'out of memory' in msg or 'cuda out of memory' in msg:
            print('\nERROR: CUDA out of memory during training.')
            print('Actionable suggestions:')
            print('  1) Reduce --Nf, --seq_len, --Ni, --Nb (e.g. --Nf 400 --seq_len 6).')
            print('  2) Run on CPU by setting environment variable CUDA_VISIBLE_DEVICES= to hide GPUs (will be slower).')
            print('  3) Enable smaller model sizes in the script (reduce latent/lstm hidden dims).')
            print("I'll attempt to free cached GPU memory and exit so you can re-run with smaller settings.")
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            raise
        else:
            raise
