#!/usr/bin/env python3
"""
Helper script to run `pinn_lstm_maxwell.py` inside this project.

Features:
- Uses the project's virtualenv `.venv` python if present.
- Builds a safe command line with sensible defaults.
- Writes combined stdout/stderr to a timestamped logfile under `results/`.
- Optionally runs in background (daemon) or waits and streams output.
- Optionally resumes from checkpoint or runs evaluation-only (epochs=0).

Usage examples:

# short test (foreground, prints start info and waits until done):
python3 run_experiment.py --mode train --epochs 10 --Nf 200 --seq_len 6

# run in background and return immediately:
python3 run_experiment.py --mode train --epochs 1000 --Nf 1000 --background

# evaluation using a checkpoint:
python3 run_experiment.py --mode eval --epochs 0 --load_checkpoint results/checkpoint_epoch200.pth --use_dataset

"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
import math


def find_venv_python(proj_root):
    venv_py = os.path.join(proj_root, '.venv', 'bin', 'python')
    if os.path.exists(venv_py):
        return venv_py
    # fallback to system python3
    return sys.executable or 'python3'


def build_cmd(python_exec, args):
    cmd = [python_exec, os.path.join(os.path.dirname(__file__), 'pinn_lstm_maxwell.py')]
    # common numeric args
    for name in ('epochs', 'Nf', 'Ni', 'Nb', 'Ndata', 'seq_len', 'seed'):
        val = getattr(args, name)
        if val is not None:
            cmd += [f'--{name}', str(val)]
    # floats
    for name in ('T', 'lr', 'w_phys', 'w_ic', 'w_bc', 'w_data', 'kx', 'ky'):
        val = getattr(args, name)
        if val is not None:
            cmd += [f'--{name}', str(val)]
    # model, adaptive method, sampling
    if hasattr(args, 'model') and args.model:
        cmd += ['--model', str(args.model)]
    if hasattr(args, 'method') and args.method:
        cmd += ['--method', str(args.method)]
    if hasattr(args, 'sampling') and args.sampling:
        cmd += ['--sampling', str(args.sampling)]
    for name in ('pinn_hidden', 'pinn_layers', 'hyper_hidden', 'hyper_layers', 'adapt_every', 'diagnostics_every', 'ha_candidate_factor', 'ha_every'):
        val = getattr(args, name, None)
        if val is not None:
            cmd += [f'--{name}', str(val)]
    for name in ('softadapt_beta', 'weight_min', 'weight_max', 'ha_fraction', 'data_noise_std', 'hyper_barrier_gamma'):
        val = getattr(args, name, None)
        if val is not None:
            cmd += [f'--{name}', str(val)]
    for name in ('pinn_activation', 'hyper_activation'):
        val = getattr(args, name, None)
        if val is not None:
            cmd += [f'--{name}', str(val)]
    # booleans
    if args.use_dataset:
        cmd.append('--use_dataset')
    if getattr(args, 'make_figs', False):
        cmd.append('--make_figs')
    # load checkpoint
    if args.load_checkpoint:
        cmd += ['--load_checkpoint', args.load_checkpoint]
    # log verbosity
    if args.log_every is not None:
        cmd += ['--log_every', str(args.log_every)]
    return cmd


def ensure_results_dir():
    out_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def start_process(cmd, log_path, background=False):
    print('Running command:')
    print(' '.join(cmd))
    print(f'Logging to: {log_path}')
    logfile = open(log_path, 'a')
    env = os.environ.copy()
    env.setdefault('MPLCONFIGDIR', '/tmp/matplotlib-codex')
    # start process
    if background:
        # detach
        p = subprocess.Popen(cmd, stdout=logfile, stderr=subprocess.STDOUT, close_fds=True, env=env)
        print(f'Process started (pid={p.pid}) in background')
        return p
    else:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1, text=True, env=env)
        # stream to both stdout and logfile
        try:
            for line in p.stdout:
                sys.stdout.write(line)
                logfile.write(line)
            p.wait()
        finally:
            logfile.close()
        return p


def parse_args():
    p = argparse.ArgumentParser(description='Run pinn_lstm_maxwell helper')
    p.add_argument('--mode', choices=['train', 'eval'], default='train')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--Nf', type=int, default=400)
    p.add_argument('--Ni', type=int, default=100)
    p.add_argument('--Nb', type=int, default=100)
    p.add_argument('--seq_len', type=int, default=6)
    p.add_argument('--T', type=float, default=0.5)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--w_phys', type=float, default=1.0)
    p.add_argument('--w_ic', type=float, default=100.0)
    p.add_argument('--w_bc', type=float, default=10.0)
    p.add_argument('--w_data', type=float, default=100.0)
    p.add_argument('--use_dataset', action='store_true')
    p.add_argument('--make_figs', action='store_true')
    p.add_argument('--Ndata', type=int, default=500)
    p.add_argument('--kx', type=float, default=2.0 * math.pi)
    p.add_argument('--ky', type=float, default=2.0 * math.pi)
    p.add_argument('--load_checkpoint', type=str, default='')
    p.add_argument('--log_every', type=int, default=50)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--background', action='store_true', help='Run process in background')
    p.add_argument('--note', type=str, default='', help='Short note to include in log filename')
    p.add_argument('--model', type=str, choices=['pinn_lstm', 'pinn_mlp'], default='pinn_lstm')
    p.add_argument('--pinn_hidden', type=int, default=None)
    p.add_argument('--pinn_layers', type=int, default=None)
    p.add_argument('--pinn_activation', type=str, choices=['tanh', 'relu', 'gelu', 'silu', 'swish'], default=None)
    p.add_argument('--method', type=str, choices=['fixed', 'anneal', 'hyper', 'softadapt', 'gradnorm', 'ntk'], default='fixed', help='training method to pass to pinn_lstm_maxwell')
    p.add_argument('--sampling', type=str, choices=['random', 'ha'], default='random')
    p.add_argument('--hyper_hidden', type=int, default=None)
    p.add_argument('--hyper_layers', type=int, default=None)
    p.add_argument('--hyper_activation', type=str, choices=['tanh', 'relu', 'gelu', 'silu', 'swish'], default=None)
    p.add_argument('--hyper_barrier_gamma', type=float, default=None)
    p.add_argument('--data_noise_std', type=float, default=None)
    p.add_argument('--softadapt_beta', type=float, default=None)
    p.add_argument('--adapt_every', type=int, default=None)
    p.add_argument('--weight_min', type=float, default=None)
    p.add_argument('--weight_max', type=float, default=None)
    p.add_argument('--diagnostics_every', type=int, default=None)
    p.add_argument('--ha_fraction', type=float, default=None)
    p.add_argument('--ha_candidate_factor', type=int, default=None)
    p.add_argument('--ha_every', type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    proj_root = os.path.dirname(__file__)
    python_exec = find_venv_python(proj_root)
    cmd = build_cmd(python_exec, args)

    out_dir = ensure_results_dir()
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    note = f"_{args.note}" if args.note else ''
    log_path = os.path.join(out_dir, f'train_{ts}{note}.log')

    # write header to log
    with open(log_path, 'w') as f:
        f.write(f'Command: {" ".join(cmd)}\n')
        f.write(f'Start time: {ts}\n')
        f.write('\n')

    proc = start_process(cmd, log_path, background=args.background)
    if not args.background:
        if proc.returncode == 0:
            print('Process finished successfully')
        else:
            print(f'Process finished with return code: {proc.returncode}')


if __name__ == '__main__':
    main()
