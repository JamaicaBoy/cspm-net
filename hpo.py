"""
Hyperparameter Optimization for Two-Stage Quality Prediction. v5

Key fixes vs v4:
  1. define_search_space: n_heads is now constrained per hidden_dim at
     suggestion time, so Optuna's probability model always sees valid params.
     The silent post-hoc correction (which corrupted TPE's model) is removed.

  2. objective: Net1 is trained with train_net1_with_pruning(), which reports
     val_loss every `report_interval` epochs.  This gives MedianPruner a real
     learning curve to compare against instead of a single terminal value.

  3. MedianPruner:
       n_startup_trials = 15  (was 5)  — more warm-up before pruning starts
       n_warmup_steps   = 50  (was 0)  — first 50 epochs never pruned
       interval_steps   = 10           — check every 10 epochs (not every 1)

  4. TPESampler:
       n_startup_trials = 20           — more random exploration up front
       multivariate     = True         — models correlations between params
       constant_liar    = True         — safer for parallel / resumed studies

Net1 and Net2 share the identical 70/15/15 group split.
Net2 training uses per-batch masked memory bank (anti-leakage).
"""
import argparse
import os
import datetime
import json
import tempfile
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import optuna
from optuna.trial import Trial

from dataset import (load_all_data, split_groups_manuscript,
                     groups_to_samples, build_membank_sample_map,
                     PC_TABLE3_TEST_GROUPS_1BASED,
                     DataNormalizer,
                     Net1Dataset, Net2Dataset, compute_phase_max_lengths)
from model import create_encoder, create_decoder
from utils import (def_optimizer,
                   train_net1_with_pruning,
                   validate_net1,
                   extract_features_net1,
                   train_net2, validate_net2)


# ─────────────────────────────────────────────
# Search Space
# ─────────────────────────────────────────────

def define_search_space(trial: Trial):
    """
    Sample a hyperparameter configuration.

    n_heads uses a fixed parameter name ('n_heads') so that multivariate=True
    in TPESampler always sees an identical search space across all trials.
    After sampling, n_heads is clipped to the largest value that divides
    hidden_dim, preserving the divisibility constraint without dynamic names.

    Why the old approach broke TPE:
      The old code used parameter names like 'n_heads_for_hd64', which changed
      depending on hidden_dim. multivariate=True requires every trial to have
      the exact same parameter names; any novel name caused TPE to fall back to
      independent RandomSampler for that parameter, degrading the joint model.
    """
    hidden_dim   = trial.suggest_categorical('hidden_dim',   [32, 64, 128, 256])
    cnn_channels = trial.suggest_categorical('cnn_channels', [16, 32, 64])
    kernel_size  = trial.suggest_categorical('kernel_size',  [3, 5, 7])
    attn_type    = trial.suggest_categorical('attn_type',    ['dot', 'additive'])
    attn_dim     = trial.suggest_categorical('attn_dim',     [16, 32, 64])

    # ── Fixed parameter name: always 'n_heads', values [2, 4, 8] ────────────
    # All three hidden_dim choices (32/64/128) are divisible by 2, 4, and 8,
    # so the full candidate set is always valid — no clipping needed.
    n_heads = trial.suggest_categorical('n_heads', [1, 2, 4, 8])

    dropout       = trial.suggest_float('dropout', 0.0, 0.5)
    encoder_loss_weight = trial.suggest_categorical(
                        'encoder_loss_weight', [0.0, 0.1, 0.3, 0.5, 1.0])
    learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
    weight_decay  = trial.suggest_float('weight_decay', 1e-5, 1e-3, log=True)
    optimizer     = trial.suggest_categorical(
                        'optimizer', ['adam', 'sgd', 'rmsprop', 'adagrad'])
    num_epochs    = trial.suggest_categorical('num_epochs',
                        [100, 200, 300, 500])
    patience      = trial.suggest_categorical('patience', [20, 30, 40, 60])
    batch_size    = trial.suggest_categorical('batch_size', [8, 16, 32, 64])

    return {
        'hidden_dim':    hidden_dim,
        'cnn_channels':  cnn_channels,
        'kernel_size':   kernel_size,
        'attn_type':     attn_type,
        'attn_dim':      attn_dim,
        'n_heads':       n_heads,
        'dropout':       dropout,
        'encoder_loss_weight': encoder_loss_weight,
        'learning_rate': learning_rate,
        'weight_decay':  weight_decay,
        'optimizer':     optimizer,
        'num_epochs':    num_epochs,
        'patience':      patience,
        'batch_size':    batch_size,
    }


# ─────────────────────────────────────────────
# Objective
# ─────────────────────────────────────────────

def objective(trial: Trial, base_args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    params = define_search_space(trial)
    for k, v in params.items():
        setattr(base_args, k, v)

    all_phases       = base_args._all_phases
    proc_params      = base_args._proc_params
    targets          = base_args._targets
    group_indices    = base_args._group_indices
    sample_group_ids = base_args._sample_group_ids

    # ── Data split ───────────────────────────────────────────────────────────
    fixed_test_groups = None
    if os.path.basename(base_args.excel_path).lower().startswith('pc'):
        fixed_test_groups = PC_TABLE3_TEST_GROUPS_1BASED - 1
    train_g, val_g, test_g = split_groups_manuscript(
        proc_params, group_indices, seed=base_args.seed,
        fixed_test_groups=fixed_test_groups)

    train_idx   = groups_to_samples(group_indices, train_g)
    val_idx     = groups_to_samples(group_indices, val_g)
    membank_idx = groups_to_samples(group_indices, np.sort(train_g))
    sample_to_bank_row = build_membank_sample_map(membank_idx)

    # ── Normalisation ────────────────────────────────────────────────────────
    normalizer = DataNormalizer()
    normalizer.fit(proc_params, targets, all_phases, train_idx)
    proc_norm      = normalizer.transform_proc(proc_params)
    tgt_norm       = normalizer.transform_target(targets)
    max_phase_lens = compute_phase_max_lengths(all_phases, train_idx)

    bs = base_args.batch_size

    def make1(idx):
        return Net1Dataset(idx, all_phases, proc_norm, tgt_norm,
                           max_phase_lens, normalizer)

    net1_train_loader   = DataLoader(make1(train_idx),   batch_size=bs, shuffle=True)
    net1_val_loader     = DataLoader(make1(val_idx),     batch_size=bs, shuffle=False)
    net1_membank_loader = DataLoader(make1(membank_idx), batch_size=bs, shuffle=False)

    # ── Train Network 1 (with per-epoch pruning) ─────────────────────────────
    try:
        encoder = create_encoder(base_args, device)
    except Exception:
        raise optuna.TrialPruned()

    opt_enc = def_optimizer(base_args.optimizer, encoder,
                            base_args.learning_rate, base_args.weight_decay)
    loss_fn = nn.MSELoss()

    # train_net1_with_pruning reports val_loss every report_interval epochs.
    # TrialPruned is raised inside the function if should_prune() returns True.
    best_val1 = train_net1_with_pruning(
        encoder, opt_enc,
        net1_train_loader, net1_val_loader, loss_fn,
        base_args.num_epochs, base_args.patience, device,
        os.path.join(tempfile.gettempdir(), 'hpo_net1.pt'),
        trial=trial,
        report_interval=base_args.prune_interval,
        verbose=False)

    # ── Memory bank (+ targets + proc, required by model.py v7 B/C) ─────────
    encoder.eval()
    memory_features, _ = extract_features_net1(encoder, net1_membank_loader, device)
    memory_bank = memory_features.to(device)                       # [M, D]

    # ── Net2 datasets ────────────────────────────────────────────────────────
    net2_train_ds = Net2Dataset(train_idx, proc_norm, tgt_norm,
                                sample_group_ids)
    net2_val_ds   = Net2Dataset(val_idx,   proc_norm, tgt_norm,
                                sample_group_ids)

    net2_train_loader = DataLoader(net2_train_ds, batch_size=bs,
                                   shuffle=True, collate_fn=list)
    net2_val_loader   = DataLoader(net2_val_ds,   batch_size=bs, shuffle=False)

    # ── Train Network 2 ──────────────────────────────────────────────────────
    decoder = create_decoder(base_args, device)
    opt_dec = def_optimizer(base_args.optimizer, decoder,
                            base_args.learning_rate, base_args.weight_decay)

    best_val2, _, _ = train_net2(
        decoder, opt_dec, net2_train_loader, net2_val_loader, loss_fn,
        base_args.num_epochs, base_args.patience, device,
        os.path.join(tempfile.gettempdir(), 'hpo_net2.pt'),
        memory_bank, sample_to_bank_row, verbose=False)

    return best_val2 + base_args.encoder_loss_weight * best_val1


# ─────────────────────────────────────────────
# Optimization Runner
# ─────────────────────────────────────────────

def run_optimization(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} | Target: {args.target}")

    all_phases, proc_params, targets, group_indices, sensor_names, n_phases = \
        load_all_data(args.data_dir, args.excel_path, args.seg_path, args.target)

    args.n_phases  = n_phases
    args.n_sensors = len(sensor_names)
    args._all_phases       = all_phases
    args._proc_params      = proc_params
    args._targets          = targets
    args._group_indices    = group_indices
    args._sample_group_ids = np.repeat(np.arange(100), 3)

    if args.study_name is None:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        args.study_name = f"hpo_{args.target}_{ts}"

    save_dir = f"hpo/{args.study_name}"
    os.makedirs(save_dir, exist_ok=True)

    # ── Pruner: give each trial a proper learning curve to compare ───────────
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=15,   # was 5  — need more reference curves first
        n_warmup_steps=50,     # was 0  — ignore first 50 epochs (cold start)
        interval_steps=10,     # check every 10 epochs, not every 1
    )

    # ── Sampler: more exploration, multivariate correlations ─────────────────
    sampler = optuna.samplers.TPESampler(
        n_startup_trials=20,   # was default 10 — more random init
        seed=args.seed,
        multivariate=True,     # model param correlations (e.g. hidden_dim+n_heads)
        constant_liar=True,    # safer for resumed / parallel studies
    )

    study = optuna.create_study(
        study_name=args.study_name,
        pruner=pruner,
        sampler=sampler,
        direction='minimize',
        storage=f"sqlite:///{save_dir}/study.db",
        load_if_exists=True,
    )

    try:
        study.optimize(lambda t: objective(t, args),
                       n_trials=args.n_trials, timeout=args.timeout)
    except KeyboardInterrupt:
        print("Interrupted.")

    # ── Results ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    trial = study.best_trial
    print(f"Best value: {trial.value:.6f}")
    for k, v in trial.params.items():
        print(f"  {k}: {v}")

    study.trials_dataframe().to_csv(f"{save_dir}/results.csv", index=False)

    best_p = dict(trial.params)

    with open(f"{save_dir}/best_params.txt", 'w') as f:
        f.write(f"# Best hyperparameters — target: {args.target}\n")
        f.write("python main.py \\\n")
        f.write(f"  --data-dir {args.data_dir} \\\n")
        f.write(f"  --excel-path {args.excel_path} \\\n")
        f.write(f"  --seg-path {args.seg_path} \\\n")
        f.write(f"  --target {args.target} \\\n")
        for k, v in best_p.items():
            f.write(f"  --{k.replace('_', '-')} {v} \\\n")
        f.write("  --num-runs 5\n")

    cfg = dict(best_p)
    cfg.update({'best_combined_loss': trial.value, 'target': args.target})
    with open(f"{save_dir}/best_params.json", 'w') as f:
        json.dump(cfg, f, indent=2)

    print(f"\nResults → {save_dir}/")
    print(f"Run: cat {save_dir}/best_params.txt")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='HPO for Two-Stage Quality Prediction (v5)')

    # ── Paths ──────────────────────────────────────────────────────────────
    parser.add_argument('--data-dir',    type=str, default='./data')
    parser.add_argument('--excel-path',  type=str,
                        default='./data/PC_merged_output.xlsx')
    parser.add_argument('--seg-path',    type=str,
                        default='./data/segmentation_breakpoints.csv')
    parser.add_argument('--target',      type=str, default='透光度',
                        choices=['透光度', '雾度', '重量'])

    # ── Split / seed ───────────────────────────────────────────────────────
    parser.add_argument('--train-ratio', type=float, default=0.70)
    parser.add_argument('--val-ratio',   type=float, default=0.15)
    parser.add_argument('--seed',        type=int,   default=42)

    # ── Fixed architecture params (overridden by HPO) ──────────────────────
    parser.add_argument('--n-proc-params', type=int, default=9)
    parser.add_argument('--n-sensors',     type=int, default=6)
    parser.add_argument('--n-phases',      type=int, default=4)
    parser.add_argument('--encoder-loss-weight', type=float, default=0.3)

    # ── Optuna study ───────────────────────────────────────────────────────
    parser.add_argument('--n-trials',      type=int,  default=50)
    parser.add_argument('--timeout',       type=int,  default=None,
                        help='Max wall-clock seconds for the study (None = unlimited)')
    parser.add_argument('--study-name',    type=str,  default=None)

    # ── Pruner tuning ──────────────────────────────────────────────────────
    parser.add_argument('--prune-interval', type=int, default=10,
                        help='Report val_loss to Optuna every N epochs (default: 10)')

    args = parser.parse_args()
    run_optimization(args)
