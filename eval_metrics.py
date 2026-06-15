#!/usr/bin/env python3
"""Evaluate a saved PINN/PINN-LSTM checkpoint against the analytic TMz solution."""

import argparse
import glob
import math
import os
from pathlib import Path

import numpy as np
import torch

from pinn_lstm_maxwell import PINN_LSTM, PINN_MLP


def find_checkpoint(args, root):
    if args.checkpoint:
        return args.checkpoint
    if args.run_dir:
        run_dir = args.run_dir if os.path.isabs(args.run_dir) else os.path.join(root, args.run_dir)
        candidates = glob.glob(os.path.join(run_dir, 'checkpoint_final_*.pth'))
        candidates += glob.glob(os.path.join(run_dir, 'checkpoint_epoch*.pth'))
        if candidates:
            return sorted(candidates)[-1]
    runs = sorted(glob.glob(os.path.join(root, 'results', 'run_*')), key=os.path.getmtime, reverse=True)
    for run_dir in runs:
        candidates = glob.glob(os.path.join(run_dir, 'checkpoint_final_*.pth'))
        candidates += glob.glob(os.path.join(run_dir, 'checkpoint_epoch*.pth'))
        if candidates:
            return sorted(candidates)[-1]
    raise FileNotFoundError('No checkpoint found. Provide --checkpoint or --run_dir.')


def build_model_from_checkpoint(ckpt, device):
    model_type = ckpt.get('model_type', 'pinn_lstm') if isinstance(ckpt, dict) else 'pinn_lstm'
    model_config = ckpt.get('model_config', {}) if isinstance(ckpt, dict) else {}
    if model_type == 'pinn_mlp':
        model = PINN_MLP(
            hidden=model_config.get('pinn_hidden', 64),
            n_layers=model_config.get('pinn_layers', 4),
            activation=model_config.get('pinn_activation', 'tanh'),
            device=device,
        ).to(device)
    else:
        model = PINN_LSTM(latent_dim=32, lstm_hidden=64, device=device).to(device)
    state = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def analytic_fields(x, y, t_final, kx, ky, device):
    omega = math.sqrt(kx ** 2 + ky ** 2)
    E = torch.cos(kx * x) * torch.cos(ky * y) * math.cos(omega * t_final)
    Hx = (ky / omega) * torch.cos(kx * x) * torch.sin(ky * y) * math.sin(omega * t_final)
    Hy = -(kx / omega) * torch.sin(kx * x) * torch.cos(ky * y) * math.sin(omega * t_final)
    return E.to(device), Hx.to(device), Hy.to(device)


def evaluate(args):
    root = str(Path(__file__).resolve().parent)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    checkpoint = find_checkpoint(args, root)
    ckpt = torch.load(checkpoint, map_location=device)
    model = build_model_from_checkpoint(ckpt, device)

    xs = np.linspace(0, 1, args.grid)
    ys = np.linspace(0, 1, args.grid)
    X, Y = np.meshgrid(xs, ys)
    x_grid = torch.tensor(X.flatten(), dtype=torch.float32, device=device).unsqueeze(-1)
    y_grid = torch.tensor(Y.flatten(), dtype=torch.float32, device=device).unsqueeze(-1)

    with torch.no_grad():
        pred = model.forward(x_grid, y_grid, torch.tensor([args.T], dtype=torch.float32, device=device))[:, 0, :]
    true = torch.cat(analytic_fields(x_grid, y_grid, args.T, args.kx, args.ky, device), dim=1)

    lines = [f'Checkpoint: {checkpoint}', f'T: {args.T}', f'grid: {args.grid}x{args.grid}']
    for idx, name in enumerate(('E', 'Hx', 'Hy')):
        err = (pred[:, idx] - true[:, idx]).detach().cpu().numpy()
        ref = true[:, idx].detach().cpu().numpy()
        l2_rel = np.linalg.norm(err.ravel()) / (np.linalg.norm(ref.ravel()) + 1e-12)
        max_abs = np.max(np.abs(err))
        lines.append(f'{name}: L2_rel={l2_rel:.6e}, max_abs={max_abs:.6e}')

    text = '\n'.join(lines)
    if args.out:
        out_path = args.out if os.path.isabs(args.out) else os.path.join(root, args.out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w') as f:
            f.write(text + '\n')
    print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate checkpoint metrics against analytic Maxwell solution')
    parser.add_argument('--checkpoint', default='', help='checkpoint path')
    parser.add_argument('--run_dir', default='', help='run directory containing checkpoint_final_*.pth')
    parser.add_argument('--grid', type=int, default=64)
    parser.add_argument('--T', type=float, default=0.5)
    parser.add_argument('--kx', type=float, default=2.0 * math.pi)
    parser.add_argument('--ky', type=float, default=2.0 * math.pi)
    parser.add_argument('--out', default='', help='optional metrics output file')
    parser.add_argument('--cpu', action='store_true', help='force CPU evaluation')
    args = parser.parse_args(argv)
    evaluate(args)


if __name__ == '__main__':
    main()
