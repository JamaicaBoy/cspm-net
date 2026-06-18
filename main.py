"""
Main entry point for CSPM-Net.

The implementation follows the manuscript: group-isolated maximum-dispersion
test split, stage-wise encoder with auxiliary quality supervision, and a
parameter-queryable process memory decoder for pre-cycle prediction.
"""
import argparse
import os
import json
import shutil
import secrets
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


# ── CJK font auto-configuration ────────────────────────────────────────────
# 先扫描系统是否装了常见中日韩字体；找到就用它，找不到就把中文的 target
# 名称翻译成英文再绘图，避免 matplotlib 的 "Glyph missing" 警告。
def _configure_cjk_font():
    candidates = [
        'Noto Sans CJK SC', 'Noto Sans CJK JP', 'Noto Sans CJK TC',
        'Noto Sans SC', 'Noto Serif CJK SC',
        'Source Han Sans SC', 'Source Han Sans CN', 'Source Han Serif SC',
        'WenQuanYi Micro Hei', 'WenQuanYi Zen Hei',
        'SimHei', 'Microsoft YaHei', 'Microsoft JhengHei',
        'PingFang SC', 'Hiragino Sans GB', 'STHeiti',
        'AR PL UMing CN', 'AR PL UKai CN',
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for c in candidates:
        if c in available:
            existing = plt.rcParams.get('font.sans-serif', [])
            plt.rcParams['font.sans-serif'] = [c] + [x for x in existing if x != c]
            plt.rcParams['axes.unicode_minus'] = False
            print(f"[matplotlib] Using CJK font: {c}")
            return True
    print("[matplotlib] No CJK font found on system. Chinese target labels "
          "will be rendered in English on plots.")
    print("[matplotlib] Tip: `apt install fonts-noto-cjk` (or "
          "`fonts-wqy-microhei`) to display Chinese directly.")
    return False

_HAS_CJK_FONT = _configure_cjk_font()

# 当系统没有中文字体时，用英文等价物替换目标名（仅影响图表显示，
# 不影响目录名 / CSV / JSON 等其他输出）
_TARGET_EN = {
    '透光度': 'Transparency',
    '雾度':   'Haze',
    '重量':   'Weight',
}

def _label(s):
    """Plot-safe label: 系统有中文字体就原样返回；没有就回退为英文。"""
    if _HAS_CJK_FONT:
        return s
    return _TARGET_EN.get(s, s)


from dataset import (load_all_data, split_groups_manuscript,
                     groups_to_samples, build_membank_sample_map,
                     PC_TABLE3_TEST_GROUPS_1BASED,
                     DataNormalizer,
                     Net1Dataset, Net2Dataset, compute_phase_max_lengths)
from model import create_encoder, create_decoder
from utils import (def_optimizer,
                   train_net1, validate_net1,
                   extract_features_net1, extract_attention_net1,
                   train_net2, validate_net2,
                   extract_attention_net2, compute_metrics)


# ═══════════════════════════════════════════════════════════════════════════
# Plot / Table helpers
# ═══════════════════════════════════════════════════════════════════════════

FIGW  = 3.5
FSIZE = 10
MANUSCRIPT_PHASE_LABELS = ['Injection', 'Packing', 'Cooling', 'Mold opening']


def _phase_labels(n_phases, short=False):
    if n_phases == 4:
        return MANUSCRIPT_PHASE_LABELS
    prefix = 'P' if short else 'Phase '
    return [f'{prefix}{i+1}' for i in range(n_phases)]


def _sample_std(values):
    values = np.asarray(values, dtype=float)
    ddof = 1 if values.size > 1 else 0
    return float(np.std(values, ddof=ddof))

def _style():
    plt.rcParams.update({
        'font.size':        FSIZE,
        'axes.titlesize':   FSIZE,
        'axes.labelsize':   FSIZE,
        'xtick.labelsize':  FSIZE,
        'ytick.labelsize':  FSIZE,
        'legend.fontsize':  FSIZE - 1,
        'axes.unicode_minus': False,
    })

def _savefig(fig, path):
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def _save_csv(df, path):
    df.to_csv(path, encoding='utf-8-sig')


# ── 1. Prediction line chart ────────────────────────────────────────────────

def plot_pred_line(pred, true, net_label, target, save_path):
    _style()
    pred = np.asarray(pred).flatten()
    true = np.asarray(true).flatten()
    rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
    x = np.arange(1, len(pred) + 1)
    fig, ax = plt.subplots(figsize=(FIGW * 2.2, FIGW * 0.9))
    ax.plot(x, true, color='red',  linewidth=1.0, marker='o',
            markersize=2.5, label='Actual value',    zorder=3)
    ax.plot(x, pred, color='blue', linewidth=1.0, marker='s',
            linestyle='--', markersize=2.5, label='Predicted value', zorder=2)
    ax.set_xlabel('Sample index')
    ax.set_ylabel(_label(target))
    ax.set_title(f'{net_label}', pad=4)
    ax.legend(loc='upper left', framealpha=0.7)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.text(0.98, 0.97, f'RMSE={rmse:.4f}',
            transform=ax.transAxes, ha='right', va='top', fontsize=FSIZE - 1,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.8))
    fig.tight_layout()
    _savefig(fig, save_path)
    df = pd.DataFrame({'Sample': x, 'Actual': true, 'Predicted': pred,
                       'Error': pred - true})
    _save_csv(df.set_index('Sample'), save_path.replace('.png', '_table.csv'))


def plot_error_boxplot(pred, true, net_label, save_path):
    _style()
    pred = np.asarray(pred).flatten()
    true = np.asarray(true).flatten()
    errors = pred - true
    fig, ax = plt.subplots(figsize=(FIGW * 0.75, FIGW * 1.1))
    ax.boxplot(errors, patch_artist=True, widths=0.5,
               medianprops=dict(color='red',   linewidth=1.5),
               whiskerprops=dict(color='blue', linewidth=1.0),
               capprops=dict(color='blue',     linewidth=1.0),
               flierprops=dict(marker='o', color='blue',
                               markersize=3, linestyle='none'),
               boxprops=dict(facecolor='white', color='blue', linewidth=1.0))
    ax.set_xticklabels([net_label])
    ax.set_ylabel('Prediction error')
    ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
    ax.grid(axis='y', alpha=0.3, linewidth=0.5)
    fig.tight_layout()
    _savefig(fig, save_path)


def plot_cross_attn(ca, sensor_names, phase_labels, title, save_path):
    _style()
    n_phases, n_sensors = ca.shape
    fig, ax = plt.subplots(figsize=(FIGW, FIGW * 0.9))
    im = ax.imshow(ca, cmap='YlOrRd', aspect='auto', vmin=0)
    short = [s.split('.')[-1][:10] for s in sensor_names]
    ax.set_xticks(np.arange(n_sensors))
    ax.set_xticklabels(short, rotation=45, ha='right', fontsize=FSIZE - 2)
    ax.set_yticks(np.arange(n_phases))
    ax.set_yticklabels(phase_labels)
    ax.set_title(title)
    ax.set_xlabel('Sensor')
    ax.set_ylabel('Phase')
    for i in range(n_phases):
        for j in range(n_sensors):
            val = ca[i, j]
            c = 'white' if val > ca.max() * 0.7 else 'black'
            ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                    fontsize=FSIZE - 3, color=c)
    plt.colorbar(im, ax=ax, label='Weight', shrink=0.85)
    fig.tight_layout()
    _savefig(fig, save_path)
    df = pd.DataFrame(ca, index=phase_labels, columns=short)
    _save_csv(df, save_path.replace('.png', '_table.csv'))


def plot_temporal_attn(ta_vec, ta_std, phase_labels, title, save_path):
    _style()
    n = len(ta_vec)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, n))
    fig, ax = plt.subplots(figsize=(FIGW, FIGW * 0.85))
    yerr = ta_std if ta_std is not None else None
    bars = ax.bar(np.arange(n), ta_vec, yerr=yerr, capsize=4,
                  color=colors, edgecolor='black', linewidth=0.5, alpha=0.85)
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(phase_labels)
    ax.set_ylabel('Attention weight')
    ax.set_title(title)
    ax.grid(axis='y', alpha=0.3, linewidth=0.5)
    for bar, val in zip(bars, ta_vec):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=FSIZE - 2)
    fig.tight_layout()
    _savefig(fig, save_path)
    cols = {'Weight': ta_vec}
    if ta_std is not None:
        cols['Std'] = ta_std
    df = pd.DataFrame(cols, index=phase_labels)
    _save_csv(df, save_path.replace('.png', '_table.csv'))


# ── Experience attention — TOP-K with mold labels ──────────────────────────

def _bank_row_label(row, bank_row_to_mold):
    if bank_row_to_mold is None:
        return f'#{row}'
    mold, shot = bank_row_to_mold[int(row)]
    return f'M{mold}/s{shot}'


def plot_exp_attn_topk(ea_vec, save_path, *,
                       title, k=15, total_M=None,
                       bank_row_to_mold=None,
                       current_mold=None, current_shot=None,
                       current_sample_orig=None):
    _style()
    ea_vec = np.asarray(ea_vec).flatten()
    M = len(ea_vec)
    k = min(k, M)

    sorted_idx = np.argsort(ea_vec)[::-1]
    top_idx    = sorted_idx[:k]
    top_vals   = ea_vec[top_idx]

    fig, ax = plt.subplots(figsize=(FIGW * 1.6, FIGW * 0.95))
    colors = plt.cm.viridis(np.linspace(0.85, 0.25, k))
    x = np.arange(k)
    bars = ax.bar(x, top_vals, color=colors,
                  edgecolor='black', linewidth=0.4, alpha=0.92)

    tick_labels = [_bank_row_label(r, bank_row_to_mold) for r in top_idx]
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, rotation=45, ha='right',
                       fontsize=FSIZE - 2)
    ax.set_xlabel(f'Top-{k} memory bank entries (rank order)')
    ax.set_ylabel('Attention weight')

    full_title = title
    if current_sample_orig is not None or current_mold is not None:
        parts = []
        if current_sample_orig is not None:
            parts.append(f'Test shot #{current_sample_orig}')
        if current_mold is not None:
            mold_str = f'Mold {current_mold}'
            if current_shot is not None:
                mold_str += f', shot {current_shot}'
            parts.append(mold_str)
        full_title = f'{title}\n' + ' — '.join(parts)
    ax.set_title(full_title)

    total_M = total_M if total_M is not None else M
    uniform = 1.0 / total_M
    ax.axhline(uniform, color='gray', linestyle='--', linewidth=0.8,
               alpha=0.7, zorder=0,
               label=f'Uniform = 1/{total_M} = {uniform:.4f}')
    ax.legend(loc='upper right', fontsize=FSIZE - 2, framealpha=0.75)

    y_top = max(top_vals.max() * 1.15, uniform * 1.5)
    ax.set_ylim(0, y_top)

    ax.grid(axis='y', alpha=0.25, linewidth=0.5)

    for bar, val in zip(bars, top_vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + y_top * 0.01,
                f'{val:.4f}', ha='center', va='bottom',
                fontsize=FSIZE - 4, color='black')

    fig.tight_layout()
    _savefig(fig, save_path)

    rows_data = {
        'Rank':    np.arange(1, k + 1),
        'BankRow': top_idx.astype(int),
        'Weight':  top_vals,
    }
    if bank_row_to_mold is not None:
        rows_data['Mold'] = [bank_row_to_mold[int(r)][0] for r in top_idx]
        rows_data['Shot'] = [bank_row_to_mold[int(r)][1] for r in top_idx]
    df = pd.DataFrame(rows_data).set_index('Rank')
    _save_csv(df, save_path.replace('.png', '_table.csv'))


def plot_training_curves_single(train_loss, val_loss, net_label, save_path):
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(FIGW * 2, FIGW * 0.9))
    axes[0].plot(train_loss, color='steelblue',  linewidth=0.9)
    axes[0].set_title(f'{net_label} Train Loss')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
    axes[0].grid(alpha=0.3, linewidth=0.5)
    axes[1].plot(val_loss,   color='darkorange', linewidth=0.9)
    axes[1].set_title(f'{net_label} Val Loss')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
    axes[1].grid(alpha=0.3, linewidth=0.5)
    fig.tight_layout()
    _savefig(fig, save_path)


def plot_summary_error_bars(all_run_metrics, target, save_dir):
    _style()
    labels = ['Net1', 'Net2']
    colors = ['#3498db', '#e74c3c']
    for m_name in ['MAE', 'MAPE', 'RMSE']:
        display = f'{m_name}(%)' if m_name == 'MAPE' else m_name
        means, stds = [], []
        for net_name in ['net1', 'net2']:
            vals = [m[net_name][m_name] for m in all_run_metrics]
            means.append(float(np.mean(vals)))
            stds.append(_sample_std(vals))
        fig, ax = plt.subplots(figsize=(FIGW, FIGW * 0.9))
        x = np.arange(len(labels))
        bars = ax.bar(x, means, yerr=stds, capsize=5,
                      color=colors, edgecolor='black', linewidth=0.5, alpha=0.85)
        ax.set_ylabel(display)
        ax.set_title(f'{display} — {_label(target)}  (n={len(all_run_metrics)} runs)')
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.grid(axis='y', alpha=0.3, linewidth=0.5)
        for bar, mean, std in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + std + 0.005 * max(means),
                    f'{mean:.4f}', ha='center', va='bottom', fontsize=FSIZE - 2)
        fig.tight_layout()
        path = os.path.join(save_dir, f'summary_error_bar_{m_name}.png')
        _savefig(fig, path)
        df = pd.DataFrame({'Model': labels, 'Mean': means, 'Std': stds})
        _save_csv(df.set_index('Model'), path.replace('.png', '_table.csv'))


# ═══════════════════════════════════════════════════════════════════════════
# Master per-run plotting function (unchanged)
# ═══════════════════════════════════════════════════════════════════════════

def generate_run_plots(run_dir, target, run_idx,
                       net1_preds, net1_targets,
                       net2_preds, net2_targets,
                       net1_attn, net2_attn,
                       net1_train_losses, net1_val_losses,
                       net2_train_losses, net2_val_losses,
                       sensor_names,
                       test_sample_indices=None,
                       bank_row_to_mold=None):
    phase_labels   = _phase_labels(net1_attn['temporal_weights'].shape[1])
    p_labels_short = _phase_labels(len(phase_labels), short=True)

    print(f"\n  [Plots] Generating all figures for run {run_idx}...")

    for net_name, preds, trues, label in [
        ('net1', net1_preds, net1_targets, 'Net1 (Encoder)'),
        ('net2', net2_preds, net2_targets, 'Net2 (Decoder)'),
    ]:
        plot_pred_line(preds, trues, label, target,
                       os.path.join(run_dir, f'{net_name}_pred_line.png'))
        plot_error_boxplot(preds, trues, label,
                           os.path.join(run_dir, f'{net_name}_error_boxplot.png'))

    if 'cross_attn_maps' in net1_attn:
        ca_all = net1_attn['cross_attn_maps']
        ca_avg = ca_all.mean(axis=0)
        plot_cross_attn(
            ca_avg, sensor_names, phase_labels,
            f'Cross-Attn avg (run {run_idx})',
            os.path.join(run_dir, 'net1_cross_attn_avg.png'))
        for idx in range(len(ca_all)):
            plot_cross_attn(
                ca_all[idx], sensor_names, phase_labels,
                f'Cross-Attn sample {idx+1}',
                os.path.join(run_dir, f'net1_cross_attn_s{idx+1:02d}.png'))

    ta_all = net1_attn['temporal_weights']
    plot_temporal_attn(
        ta_all.mean(axis=0), ta_all.std(axis=0), p_labels_short,
        f'Temporal Attn avg (run {run_idx})',
        os.path.join(run_dir, 'net1_temporal_attn_avg.png'))
    for idx in range(len(ta_all)):
        plot_temporal_attn(
            ta_all[idx], None, p_labels_short,
            f'Temporal Attn sample {idx+1}',
            os.path.join(run_dir, f'net1_temporal_attn_s{idx+1:02d}.png'))

    ea_all = net2_attn['exp_attn_weights']
    ea_avg = ea_all.mean(axis=0)
    M = ea_all.shape[1]

    plot_exp_attn_topk(
        ea_avg,
        os.path.join(run_dir, 'net2_exp_attn_avg.png'),
        title=f'Exp. Attn avg  (run {run_idx}, M={M})',
        k=15, total_M=M, bank_row_to_mold=bank_row_to_mold)

    for idx in range(len(ea_all)):
        if test_sample_indices is not None:
            orig = int(test_sample_indices[idx])
            mold = orig // 3 + 1
            shot = orig % 3 + 1
            orig_1based = orig + 1
        else:
            mold = shot = orig_1based = None
        plot_exp_attn_topk(
            ea_all[idx],
            os.path.join(run_dir, f'net2_exp_attn_s{idx+1:02d}.png'),
            title=f'Exp. Attn — test sample {idx+1}',
            k=15, total_M=M, bank_row_to_mold=bank_row_to_mold,
            current_mold=mold, current_shot=shot,
            current_sample_orig=orig_1based)

    plot_training_curves_single(
        net1_train_losses, net1_val_losses, 'Net1',
        os.path.join(run_dir, 'net1_training_curves.png'))
    plot_training_curves_single(
        net2_train_losses, net2_val_losses, 'Net2',
        os.path.join(run_dir, 'net2_training_curves.png'))

    print(f"  [Plots] Run {run_idx} figures saved to {run_dir}/")


# ═══════════════════════════════════════════════════════════════════════════
# Core training logic
# ═══════════════════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(description='Two-Stage Quality Prediction v7')
    parser.add_argument('--data-dir',   type=str, default='./data')
    parser.add_argument('--excel-path', type=str, default='./data/PC_merged_output.xlsx')
    parser.add_argument('--seg-path',   type=str, default='./data/segmentation_breakpoints.csv')
    parser.add_argument('--num-runs', type=int, default=5,
                        help='Number of independent runs used to report mean '
                             'and standard deviation. Default: 5.')
    parser.add_argument('--seed',     type=int, default=None,
                        help='Optional. If given, seeds both the data split and '
                             'each run (run i gets seed+i*1000). If omitted '
                             '(default), every run uses fresh OS randomness.')
    parser.add_argument('--save-dir', type=str, default='./results')
    parser.add_argument('--target',   type=str, default='透光度',
                        choices=['透光度', '雾度', '重量'])
    parser.add_argument('--train-ratio', type=float, default=0.70)
    parser.add_argument('--val-ratio',   type=float, default=0.15)
    parser.add_argument('--hidden-dim',   type=int,   default=64)
    parser.add_argument('--cnn-channels', type=int,   default=32)
    parser.add_argument('--kernel-size',  type=int,   default=5)
    parser.add_argument('--attn-type',    type=str,   default='dot',
                        choices=['dot', 'additive'])
    parser.add_argument('--attn-dim',     type=int,   default=32)
    parser.add_argument('--n-heads',      type=int,   default=4)
    parser.add_argument('--dropout',      type=float, default=0.2)
    parser.add_argument('--encoder-loss-weight', type=float, default=0.3,
                        help='Weight for encoder quality supervision in HPO/reporting.')
    parser.add_argument('--batch-size',    type=int,   default=8)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--weight-decay',  type=float, default=1e-4)
    parser.add_argument('--num-epochs',    type=int,   default=300)
    parser.add_argument('--patience',      type=int,   default=40)
    parser.add_argument('--optimizer',     type=str,   default='adam')
    parser.add_argument('--n-proc-params', type=int, default=9)
    parser.add_argument('--n-sensors',     type=int, default=6)
    parser.add_argument('--n-phases',      type=int, default=4)
    return parser


def _save_run_artifacts(run_dir, artifacts, target, sensor_names,
                        display_run_idx):
    """
    Write every CSV / NPY / JSON file and render every plot for one run,
    using the pre-computed `artifacts` dict produced by run_single().
    """
    os.makedirs(run_dir, exist_ok=True)

    net1_preds        = artifacts['net1_preds']
    net1_targets      = artifacts['net1_targets']
    net2_preds        = artifacts['net2_preds']
    net2_targets      = artifacts['net2_targets']
    net1_attn         = artifacts['net1_attn']
    net2_attn         = artifacts['net2_attn']
    net1_train_losses = artifacts['net1_train_losses']
    net1_val_losses   = artifacts['net1_val_losses']
    net2_train_losses = artifacts['net2_train_losses']
    net2_val_losses   = artifacts['net2_val_losses']
    test_idx          = artifacts['test_idx']
    bank_row_to_mold  = artifacts['bank_row_to_mold']
    all_metrics       = artifacts['metrics']
    split_info        = artifacts['split_info']

    np.savetxt(os.path.join(run_dir, 'net1_pred.csv'),       net1_preds,        delimiter=',')
    np.savetxt(os.path.join(run_dir, 'net1_true.csv'),       net1_targets,      delimiter=',')
    np.savetxt(os.path.join(run_dir, 'net1_train_loss.csv'), net1_train_losses, delimiter=',')
    np.savetxt(os.path.join(run_dir, 'net1_val_loss.csv'),   net1_val_losses,   delimiter=',')
    np.savetxt(os.path.join(run_dir, 'net2_pred.csv'),       net2_preds,        delimiter=',')
    np.savetxt(os.path.join(run_dir, 'net2_true.csv'),       net2_targets,      delimiter=',')
    np.savetxt(os.path.join(run_dir, 'net2_train_loss.csv'), net2_train_losses, delimiter=',')
    np.savetxt(os.path.join(run_dir, 'net2_val_loss.csv'),   net2_val_losses,   delimiter=',')
    np.save(os.path.join(run_dir, 'net1_temporal_attn.npy'), net1_attn['temporal_weights'])
    if 'cross_attn_maps' in net1_attn:
        np.save(os.path.join(run_dir, 'net1_cross_attn.npy'), net1_attn['cross_attn_maps'])
    np.save(os.path.join(run_dir, 'net2_exp_attn.npy'), net2_attn['exp_attn_weights'])

    np.save(os.path.join(run_dir, 'test_sample_indices.npy'),
            np.asarray(test_idx, dtype=np.int64))
    with open(os.path.join(run_dir, 'bank_row_to_mold.json'), 'w') as f:
        json.dump({str(k): list(v) for k, v in bank_row_to_mold.items()}, f)

    with open(os.path.join(run_dir, 'metrics.json'), 'w') as f:
        json.dump(all_metrics, f, indent=2)
    with open(os.path.join(run_dir, 'split_info.json'), 'w') as f:
        json.dump(split_info, f, indent=2)

    # Copy checkpoints into run_dir if they currently live elsewhere (temp dir).
    for key, fname in [('net1_best_pt_path', 'net1_best.pt'),
                       ('net2_best_pt_path', 'net2_best.pt')]:
        src = artifacts.get(key)
        if src is None:
            continue
        dst = os.path.join(run_dir, fname)
        if os.path.abspath(src) == os.path.abspath(dst):
            continue
        if os.path.isfile(src):
            shutil.copyfile(src, dst)

    generate_run_plots(
        run_dir, target, display_run_idx,
        net1_preds, net1_targets,
        net2_preds, net2_targets,
        net1_attn, net2_attn,
        net1_train_losses, net1_val_losses,
        net2_train_losses, net2_val_losses,
        sensor_names,
        test_sample_indices=test_idx,
        bank_row_to_mold=bank_row_to_mold)


def run_single(args, run_idx, all_phases, proc_params, targets,
               group_indices, sensor_names, device):
    """
    Run one training trial.

    Returns
    -------
    dict
        Artifacts dict with keys: 'metrics', 'net1_preds', 'net1_targets',
        'net2_preds', 'net2_targets', 'net1_attn', 'net2_attn',
        'net1_train_losses', 'net1_val_losses', 'net2_train_losses',
        'net2_val_losses', 'test_idx', 'bank_row_to_mold', 'split_info',
        'net1_best_pt_path', 'net2_best_pt_path'.
    """
    print(f"\n{'='*60}")
    print(f"Run {run_idx + 1}/{args.num_runs} | Target: {args.target}")
    print(f"{'='*60}")

    if args.seed is not None:
        run_seed = args.seed + run_idx * 1000
    else:
        run_seed = secrets.randbits(32)
    torch.manual_seed(run_seed)
    np.random.seed(run_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(run_seed)
    split_seed = run_seed

    fixed_test_groups = None
    if os.path.basename(args.excel_path).lower().startswith('pc'):
        fixed_test_groups = PC_TABLE3_TEST_GROUPS_1BASED - 1
    train_g, val_g, test_g = split_groups_manuscript(
        proc_params, group_indices, seed=split_seed,
        fixed_test_groups=fixed_test_groups)

    train_idx = groups_to_samples(group_indices, train_g)
    val_idx   = groups_to_samples(group_indices, val_g)
    test_idx  = groups_to_samples(group_indices, test_g)

    sample_group_ids   = np.repeat(np.arange(100), 3)
    membank_idx        = groups_to_samples(group_indices, np.sort(train_g))
    sample_to_bank_row = build_membank_sample_map(membank_idx)

    bank_row_to_mold = {}
    for bank_pos, g in enumerate(sorted(train_g.tolist())):
        for sub in range(3):
            bank_row_to_mold[bank_pos * 3 + sub] = (int(g) + 1, sub + 1)

    print(f"  Split : train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    normalizer = DataNormalizer()
    normalizer.fit(proc_params, targets, all_phases, train_idx)
    proc_norm      = normalizer.transform_proc(proc_params)
    tgt_norm       = normalizer.transform_target(targets)
    max_phase_lens = compute_phase_max_lengths(all_phases, train_idx)

    def make_net1(idx):
        return Net1Dataset(idx, all_phases, proc_norm, tgt_norm,
                           max_phase_lens, normalizer)

    bs = args.batch_size
    net1_train_loader   = DataLoader(make_net1(train_idx),   batch_size=bs, shuffle=True)
    net1_val_loader     = DataLoader(make_net1(val_idx),     batch_size=bs, shuffle=False)
    net1_test_loader    = DataLoader(make_net1(test_idx),    batch_size=bs, shuffle=False)
    net1_membank_loader = DataLoader(make_net1(membank_idx), batch_size=bs, shuffle=False)

    run_dir = os.path.join(args.save_dir, args.target, f'run_{run_idx+1}')
    os.makedirs(run_dir, exist_ok=True)
    work_dir = run_dir

    encoder = create_encoder(args, device)
    opt_enc = def_optimizer(args.optimizer, encoder,
                            args.learning_rate, args.weight_decay)
    loss_fn = nn.MSELoss()

    print("\n  Training Network 1 (Feature Encoder)...")
    _, net1_train_losses, net1_val_losses = train_net1(
        encoder, opt_enc, net1_train_loader, net1_val_loader, loss_fn,
        args.num_epochs, args.patience, device,
        os.path.join(work_dir, 'net1_best.pt'))

    encoder.load_state_dict(
        torch.load(os.path.join(work_dir, 'net1_best.pt'), map_location=device))
    _, net1_preds_norm, net1_tgt_norm = validate_net1(
        encoder, net1_test_loader, loss_fn, device)
    net1_preds   = normalizer.inverse_target(net1_preds_norm)
    net1_targets = normalizer.inverse_target(net1_tgt_norm)
    net1_metrics = compute_metrics(net1_preds, net1_targets)
    print(f"  Net1 Test: MAE={net1_metrics['MAE']:.4f}, "
          f"MAPE={net1_metrics['MAPE']:.4f}%, RMSE={net1_metrics['RMSE']:.4f}")

    net1_attn = extract_attention_net1(encoder, net1_test_loader, device)
    net1_attn['preds_orig']   = normalizer.inverse_target(net1_attn['preds'])
    net1_attn['targets_orig'] = normalizer.inverse_target(net1_attn['targets'])

    # ─────────────────────────────────────────────────────────────────────
    # Build the process memory bank from encoded training samples.
    # Validation and test queries retrieve from this full frozen train bank.
    #
    # ─────────────────────────────────────────────────────────────────────
    print(f"  Building memory bank ({len(membank_idx)} samples)...")
    encoder.eval()
    memory_features, _ = extract_features_net1(encoder, net1_membank_loader, device)
    memory_bank = memory_features.to(device)                       # [M, D]

    net2_train_ds = Net2Dataset(train_idx, proc_norm, tgt_norm,
                                sample_group_ids)
    net2_val_ds   = Net2Dataset(val_idx,   proc_norm, tgt_norm,
                                sample_group_ids)
    net2_test_ds  = Net2Dataset(test_idx,  proc_norm, tgt_norm,
                                sample_group_ids)

    net2_train_loader = DataLoader(net2_train_ds, batch_size=bs,
                                   shuffle=True, collate_fn=list)
    net2_val_loader   = DataLoader(net2_val_ds,   batch_size=bs, shuffle=False)
    net2_test_loader  = DataLoader(net2_test_ds,  batch_size=bs, shuffle=False)

    decoder = create_decoder(args, device)
    opt_dec = def_optimizer(args.optimizer, decoder,
                            args.learning_rate, args.weight_decay)

    print("\n  Training Network 2 (CSPM-Net memory decoder, leave-one-out bank)...")
    _, net2_train_losses, net2_val_losses = train_net2(
        decoder, opt_dec, net2_train_loader, net2_val_loader, loss_fn,
        args.num_epochs, args.patience, device,
        os.path.join(work_dir, 'net2_best.pt'),
        memory_bank, sample_to_bank_row)

    decoder.load_state_dict(
        torch.load(os.path.join(work_dir, 'net2_best.pt'), map_location=device))
    _, net2_preds_norm, net2_tgt_norm = validate_net2(
        decoder, net2_test_loader, loss_fn, device,
        memory_bank)
    net2_preds   = normalizer.inverse_target(net2_preds_norm)
    net2_targets = normalizer.inverse_target(net2_tgt_norm)
    net2_metrics = compute_metrics(net2_preds, net2_targets)
    print(f"  Net2 Test: MAE={net2_metrics['MAE']:.4f}, "
          f"MAPE={net2_metrics['MAPE']:.4f}%, RMSE={net2_metrics['RMSE']:.4f}")
    net2_attn = extract_attention_net2(
        decoder, net2_test_loader, device, memory_bank)
    net2_attn['preds_orig']   = normalizer.inverse_target(net2_attn['preds'])
    net2_attn['targets_orig'] = normalizer.inverse_target(net2_attn['targets'])

    all_metrics = {'net1': net1_metrics, 'net2': net2_metrics}
    split_info = {
        'train_n': int(len(train_idx)), 'val_n': int(len(val_idx)),
        'test_n':  int(len(test_idx)),  'membank_n': int(len(membank_idx)),
        'train_groups': train_g.astype(int).tolist(),
        'val_groups': val_g.astype(int).tolist(),
        'test_groups': test_g.astype(int).tolist(),
        'group_numbering': 'zero_based',
        'run_seed': int(run_seed),
        'net2_masked_rows_per_train_sample': 1,
    }

    artifacts = {
        'run_idx':           run_idx,
        'metrics':           all_metrics,
        'net1_preds':        net1_preds,
        'net1_targets':      net1_targets,
        'net2_preds':        net2_preds,
        'net2_targets':      net2_targets,
        'net1_attn':         net1_attn,
        'net2_attn':         net2_attn,
        'net1_train_losses': net1_train_losses,
        'net1_val_losses':   net1_val_losses,
        'net2_train_losses': net2_train_losses,
        'net2_val_losses':   net2_val_losses,
        'test_idx':          np.asarray(test_idx, dtype=np.int64),
        'bank_row_to_mold':  bank_row_to_mold,
        'split_info':        split_info,
        'net1_best_pt_path': os.path.join(work_dir, 'net1_best.pt'),
        'net2_best_pt_path': os.path.join(work_dir, 'net2_best.pt'),
    }

    _save_run_artifacts(run_dir, artifacts, args.target,
                        sensor_names, run_idx + 1)

    return artifacts


def main():
    parser = parse_args()
    args   = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device} | Target: {args.target}")

    all_phases, proc_params, targets, group_indices, sensor_names, n_phases = \
        load_all_data(args.data_dir, args.excel_path, args.seg_path, args.target)

    args.n_phases  = n_phases
    args.n_sensors = len(sensor_names)
    print(f"Data: {n_phases} phases, {args.n_sensors} sensors")

    target_dir = os.path.join(args.save_dir, args.target)
    os.makedirs(target_dir, exist_ok=True)
    with open(os.path.join(target_dir, 'sensor_names.json'), 'w') as f:
        json.dump(sensor_names, f, indent=2)

    print(f"\n{'#'*60}")
    print(f"Running {args.num_runs} independent runs; all runs are included "
          "in the reported mean/std.")
    print(f"{'#'*60}")

    all_run_metrics = []
    for run_idx in range(args.num_runs):
        a = run_single(args, run_idx, all_phases, proc_params, targets,
                       group_indices, sensor_names, device)
        all_run_metrics.append(a['metrics'])

    print(f"\n{'='*60}")
    print(f"Final Results ({args.num_runs} runs) | Target: {args.target}")
    print(f"{'='*60}")
    for net_name in ['net1', 'net2']:
        mae  = [m[net_name]['MAE']  for m in all_run_metrics]
        mape = [m[net_name]['MAPE'] for m in all_run_metrics]
        rmse = [m[net_name]['RMSE'] for m in all_run_metrics]
        print(f"  {net_name.upper()}:")
        print(f"    MAE:     {np.mean(mae):.4f} ± {_sample_std(mae):.4f}")
        print(f"    MAPE(%): {np.mean(mape):.4f} ± {_sample_std(mape):.4f}")
        print(f"    RMSE:    {np.mean(rmse):.4f} ± {_sample_std(rmse):.4f}")

    plot_summary_error_bars(all_run_metrics, args.target, target_dir)

    summary = {
        'target':          args.target,
        'num_runs':        args.num_runs,
        # Mean/std over all repeated runs.
    }
    for net_name in ['net1', 'net2']:
        mae  = [m[net_name]['MAE']  for m in all_run_metrics]
        mape = [m[net_name]['MAPE'] for m in all_run_metrics]
        rmse = [m[net_name]['RMSE'] for m in all_run_metrics]
        summary[net_name] = {
            'MAE_mean':  float(np.mean(mae)),   'MAE_std':  _sample_std(mae),
            'MAPE_mean': float(np.mean(mape)),  'MAPE_std': _sample_std(mape),
            'RMSE_mean': float(np.mean(rmse)),  'RMSE_std': _sample_std(rmse),
        }
    summary['all_runs']           = all_run_metrics
    with open(os.path.join(target_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    args_dict = {k: v for k, v in vars(args).items()
                 if isinstance(v, (int, float, str, bool))}
    with open(os.path.join(target_dir, 'args.json'), 'w') as f:
        json.dump(args_dict, f, indent=2)

    print(f"\nAll results + plots saved to {args.save_dir}/{args.target}/")


if __name__ == '__main__':
    main()

