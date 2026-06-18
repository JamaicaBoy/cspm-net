"""
Error calculation, visualization, and attention map plotting.  v6

Changes vs v5:
  • plot_net2_experience_attention() now renders a per-sample TOP-15 bar
    chart whose title carries the current test shot's mold number, and
    whose x-tick labels read "M{mold}/s{shot}" (read from the per-run
    bank_row_to_mold.json written by main.py).
  • If bank_row_to_mold.json or test_sample_indices.npy are missing (legacy
    runs), the function falls back gracefully to "#<row>" labels.
  • All other plot functions are unchanged from v5.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import argparse


# ─────────────────────────────────────────────
# Global style
# ─────────────────────────────────────────────

FIGW   = 3.5
FSIZE  = 10
DPI    = 300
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


def setup_chinese_font():
    candidates = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei',
                  'Noto Sans CJK SC', 'DejaVu Sans']
    for name in candidates:
        try:
            fm.findfont(name, fallback_to_default=False)
            plt.rcParams['font.sans-serif'] = [name] + plt.rcParams['font.sans-serif']
            return
        except Exception:
            continue


setup_chinese_font()
_style()


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _savefig(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def _save_table(df, path):
    df.to_csv(path, index=True, encoding='utf-8-sig')


def _compute_rmse(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def load_run_metrics(results_dir, target, num_runs):
    all_metrics = []
    for i in range(1, num_runs + 1):
        p = os.path.join(results_dir, target, f'run_{i}', 'metrics.json')
        if not os.path.exists(p):
            continue
        with open(p) as f:
            all_metrics.append(json.load(f))
    return all_metrics


def compute_summary(all_metrics, target):
    print(f"\n  Summary for {target}  (n={len(all_metrics)} runs)")
    for net in ['net1', 'net2']:
        for m in ['MAE', 'MAPE', 'RMSE']:
            vals = [x[net][m] for x in all_metrics]
            print(f"    {net} {m:5s}: {np.mean(vals):.4f} ± {_sample_std(vals):.4f}")


def _load_bank_row_to_mold(run_dir):
    """Return {bank_row: (mold, shot)} or None if the metadata isn't there."""
    p = os.path.join(run_dir, 'bank_row_to_mold.json')
    if not os.path.exists(p):
        return None
    with open(p) as f:
        raw = json.load(f)
    # keys were stringified to satisfy JSON
    return {int(k): tuple(v) for k, v in raw.items()}


def _load_test_sample_indices(run_dir):
    """Return ndarray[N_test] of original 0-indexed sample indices, or None."""
    p = os.path.join(run_dir, 'test_sample_indices.npy')
    if not os.path.exists(p):
        return None
    return np.load(p)


# ─────────────────────────────────────────────
# 1. Prediction line chart  (unchanged)
# ─────────────────────────────────────────────

def plot_pred_line(pred, true, label, target, save_path):
    _style()
    pred = np.asarray(pred).flatten()
    true = np.asarray(true).flatten()
    rmse = _compute_rmse(pred, true)
    x = np.arange(1, len(pred) + 1)
    fig, ax = plt.subplots(figsize=(FIGW * 2.2, FIGW * 0.9))
    ax.plot(x, true, color='red',  linewidth=1.0, marker='o',
            markersize=2.5, label='Actual value',    zorder=3)
    ax.plot(x, pred, color='blue', linewidth=1.0, marker='s',
            linestyle='--', markersize=2.5, label='Predicted value', zorder=2)
    ax.set_xlabel('Sample index'); ax.set_ylabel(target)
    ax.set_title(label, pad=4)
    ax.legend(loc='upper left', framealpha=0.7)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.text(0.98, 0.97, f'RMSE={rmse:.4f}',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=FSIZE - 1,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.8))
    fig.tight_layout()
    _savefig(fig, save_path)
    df = pd.DataFrame({'Sample': x, 'Actual': true, 'Predicted': pred,
                       'Error': pred - true})
    _save_table(df, save_path.replace('.png', '_table.csv'))


# ─────────────────────────────────────────────
# 2. Prediction error box-plot  (unchanged)
# ─────────────────────────────────────────────

def plot_error_boxplot(pred, true, label, save_path):
    _style()
    errors = pred - true
    fig, ax = plt.subplots(figsize=(FIGW * 0.7, FIGW * 1.1))
    ax.boxplot(errors, patch_artist=True, widths=0.5,
               medianprops=dict(color='red',   linewidth=1.5),
               whiskerprops=dict(color='blue', linewidth=1.0),
               capprops=dict(color='blue',     linewidth=1.0),
               flierprops=dict(marker='o', color='blue',
                              markersize=3, linestyle='none'),
               boxprops=dict(facecolor='white', color='blue', linewidth=1.0))
    ax.set_xticklabels([label])
    ax.set_ylabel('Prediction error')
    ax.axhline(0, color='black', linewidth=0.5, linestyle='--')
    ax.grid(axis='y', alpha=0.3, linewidth=0.5)
    fig.tight_layout()
    _savefig(fig, save_path)


def plot_predictions_for_run(results_dir, target, run_idx):
    run_dir    = os.path.join(results_dir, target, f'run_{run_idx}')
    target_dir = os.path.join(results_dir, target)
    for net_name, label in [('net1', 'Net1 (Encoder)'), ('net2', 'Net2 (Decoder)')]:
        pred_file = os.path.join(run_dir, f'{net_name}_pred.csv')
        true_file = os.path.join(run_dir, f'{net_name}_true.csv')
        if not os.path.exists(pred_file):
            continue
        pred = np.loadtxt(pred_file, delimiter=',').flatten()
        true = np.loadtxt(true_file, delimiter=',').flatten()
        plot_pred_line(pred, true, label, target,
                       os.path.join(target_dir, f'{net_name}_line_run{run_idx}.png'))
        plot_error_boxplot(pred, true, label,
                           os.path.join(target_dir, f'{net_name}_boxplot_run{run_idx}.png'))


def plot_error_bars(all_metrics, save_dir, target):
    _style()
    labels = ['Net1', 'Net2']
    colors = ['#3498db', '#e74c3c']
    for m_name in ['MAE', 'MAPE', 'RMSE']:
        display = f'{m_name}(%)' if m_name == 'MAPE' else m_name
        means, stds = [], []
        for net_name in ['net1', 'net2']:
            vals = [m[net_name][m_name] for m in all_metrics]
            means.append(np.mean(vals)); stds.append(_sample_std(vals))
        fig, ax = plt.subplots(figsize=(FIGW, FIGW * 0.9))
        x = np.arange(len(labels))
        bars = ax.bar(x, means, yerr=stds, capsize=5,
                      color=colors, edgecolor='black', linewidth=0.5, alpha=0.85)
        ax.set_ylabel(display)
        ax.set_title(f'{display} — {target}')
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.grid(axis='y', alpha=0.3, linewidth=0.5)
        for bar, mean, std in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + std + 0.005 * max(means),
                    f'{mean:.4f}', ha='center', va='bottom', fontsize=FSIZE - 2)
        fig.tight_layout()
        path = os.path.join(save_dir, f'error_bar_{m_name}_{target}.png')
        _savefig(fig, path)
        df = pd.DataFrame({'Model': labels, 'Mean': means, 'Std': stds})
        _save_table(df.set_index('Model'),
                    path.replace('.png', '_table.csv'))


# ─────────────────────────────────────────────
# 5. Net1 Cross-Attention heatmap + table   (unchanged)
# ─────────────────────────────────────────────

def plot_net1_cross_attention(results_dir, target, run_idx=1, sensor_names=None):
    _style()
    run_dir = os.path.join(results_dir, target, f'run_{run_idx}')
    ca_file = os.path.join(run_dir, 'net1_cross_attn.npy')
    if not os.path.exists(ca_file):
        return
    ca = np.load(ca_file)
    n_test, n_phases, n_sensors = ca.shape
    if sensor_names is None:
        sensor_names = [f'S{i+1}' for i in range(n_sensors)]
    short_names = []
    for name in sensor_names:
        parts = name.split('.')
        s = parts[-1] if len(parts) > 1 else parts[0]
        short_names.append(s[:12] + '..' if len(s) > 12 else s)
    phase_labels = _phase_labels(n_phases)
    ca_avg = ca.mean(axis=0)

    fig, ax = plt.subplots(figsize=(FIGW, FIGW * (n_phases / n_sensors + 0.4)))
    im = ax.imshow(ca_avg, cmap='YlOrRd', aspect='auto', vmin=0)
    ax.set_xticks(np.arange(n_sensors))
    ax.set_xticklabels(short_names, rotation=45, ha='right', fontsize=FSIZE - 2)
    ax.set_yticks(np.arange(n_phases))
    ax.set_yticklabels(phase_labels)
    ax.set_title(f'Cross-Attn (avg) — {target}\nrun {run_idx}')
    ax.set_xlabel('Sensor'); ax.set_ylabel('Phase')
    for i in range(n_phases):
        for j in range(n_sensors):
            val = ca_avg[i, j]
            ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                    fontsize=FSIZE - 3,
                    color='white' if val > ca_avg.max() * 0.7 else 'black')
    plt.colorbar(im, ax=ax, label='Weight', shrink=0.8)
    fig.tight_layout()
    path = os.path.join(results_dir, target,
                        f'net1_cross_attn_avg_run{run_idx}.png')
    _savefig(fig, path)
    df = pd.DataFrame(ca_avg, index=phase_labels, columns=short_names)
    _save_table(df, path.replace('.png', '_table.csv'))

    for idx in range(n_test):
        fig, ax = plt.subplots(figsize=(FIGW, FIGW * (n_phases / n_sensors + 0.4)))
        im = ax.imshow(ca[idx], cmap='YlOrRd', aspect='auto', vmin=0)
        ax.set_xticks(np.arange(n_sensors))
        ax.set_xticklabels(short_names, rotation=45, ha='right', fontsize=FSIZE - 3)
        ax.set_yticks(np.arange(n_phases))
        ax.set_yticklabels(phase_labels, fontsize=FSIZE - 2)
        ax.set_title(f'Cross-Attn sample {idx+1} — {target}')
        ax.set_xlabel('Sensor'); ax.set_ylabel('Phase')
        for i in range(n_phases):
            for j in range(n_sensors):
                val = ca[idx, i, j]
                ax.text(j, i, f'{val:.3f}', ha='center', va='center',
                        fontsize=FSIZE - 4,
                        color='white' if val > ca[idx].max() * 0.7 else 'black')
        plt.colorbar(im, ax=ax, label='Weight', shrink=0.8)
        fig.tight_layout()
        sp = os.path.join(results_dir, target,
                          f'net1_cross_attn_s{idx+1}_run{run_idx}.png')
        _savefig(fig, sp)
        df_s = pd.DataFrame(ca[idx], index=phase_labels, columns=short_names)
        _save_table(df_s, sp.replace('.png', '_table.csv'))


# ─────────────────────────────────────────────
# 6. Net1 Temporal Attention  (unchanged)
# ─────────────────────────────────────────────

def plot_net1_temporal_attention(results_dir, target, run_idx=1):
    _style()
    run_dir = os.path.join(results_dir, target, f'run_{run_idx}')
    ta_file = os.path.join(run_dir, 'net1_temporal_attn.npy')
    if not os.path.exists(ta_file):
        return
    ta = np.load(ta_file)
    n_test, n_phases = ta.shape
    ta_avg = ta.mean(axis=0); ta_std = ta.std(axis=0)
    phase_labels = _phase_labels(n_phases, short=True)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, n_phases))

    fig, ax = plt.subplots(figsize=(FIGW, FIGW * 0.85))
    bars = ax.bar(np.arange(n_phases), ta_avg, yerr=ta_std, capsize=4,
                  color=colors, edgecolor='black', linewidth=0.5, alpha=0.85)
    ax.set_xticks(np.arange(n_phases)); ax.set_xticklabels(phase_labels)
    ax.set_ylabel('Attention weight')
    ax.set_title(f'Temporal Attn (avg) — {target}\nrun {run_idx}')
    ax.grid(axis='y', alpha=0.3, linewidth=0.5)
    for bar, val in zip(bars, ta_avg):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=FSIZE - 2)
    fig.tight_layout()
    path = os.path.join(results_dir, target,
                        f'net1_temporal_attn_avg_run{run_idx}.png')
    _savefig(fig, path)
    df = pd.DataFrame({'Weight': ta_avg, 'Std': ta_std}, index=phase_labels)
    _save_table(df, path.replace('.png', '_table.csv'))

    for idx in range(n_test):
        fig, ax = plt.subplots(figsize=(FIGW, FIGW * 0.85))
        bars = ax.bar(np.arange(n_phases), ta[idx],
                      color=colors, edgecolor='black', linewidth=0.5, alpha=0.85)
        ax.set_xticks(np.arange(n_phases)); ax.set_xticklabels(phase_labels)
        ax.set_ylabel('Attention weight')
        ax.set_title(f'Temporal Attn sample {idx+1} — {target}')
        for bar, val in zip(bars, ta[idx]):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=FSIZE - 2)
        ax.grid(axis='y', alpha=0.3, linewidth=0.5)
        fig.tight_layout()
        sp = os.path.join(results_dir, target,
                          f'net1_temporal_attn_s{idx+1}_run{run_idx}.png')
        _savefig(fig, sp)
        df_s = pd.DataFrame({'Phase': phase_labels, 'Weight': ta[idx]})
        _save_table(df_s.set_index('Phase'), sp.replace('.png', '_table.csv'))


# ─────────────────────────────────────────────
# 7. Net2 Experience Attention  (v6 — top-15 + mold labels)
# ─────────────────────────────────────────────

def _bank_row_label(row, bank_row_to_mold):
    if bank_row_to_mold is None:
        return f'#{row}'
    mold, shot = bank_row_to_mold[int(row)]
    return f'M{mold}/s{shot}'


def _plot_topk_bars(ea_vec, save_path, *,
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
    _save_table(df, save_path.replace('.png', '_table.csv'))


def plot_net2_experience_attention(results_dir, target, run_idx=1):
    run_dir = os.path.join(results_dir, target, f'run_{run_idx}')
    ea_file = os.path.join(run_dir, 'net2_exp_attn.npy')
    if not os.path.exists(ea_file):
        return

    ea = np.load(ea_file)          # [N_test, M]
    n_test, M = ea.shape
    ea_avg = ea.mean(axis=0)

    bank_row_to_mold    = _load_bank_row_to_mold(run_dir)
    test_sample_indices = _load_test_sample_indices(run_dir)

    # ── Average plot (no single "current mold") ─────────────────────────
    path_avg = os.path.join(results_dir, target,
                            f'net2_exp_attn_avg_run{run_idx}.png')
    _plot_topk_bars(
        ea_avg, path_avg,
        title=f'Exp. Attn (avg) — {target}  run {run_idx}, M={M}',
        k=15, total_M=M, bank_row_to_mold=bank_row_to_mold)

    # ── Per-sample plots ────────────────────────────────────────────────
    for idx in range(n_test):
        if test_sample_indices is not None:
            orig = int(test_sample_indices[idx])
            mold = orig // 3 + 1
            shot = orig % 3 + 1
            orig_1based = orig + 1
        else:
            mold = shot = orig_1based = None
        sp = os.path.join(results_dir, target,
                          f'net2_exp_attn_s{idx+1}_run{run_idx}.png')
        _plot_topk_bars(
            ea[idx], sp,
            title=f'Exp. Attn — {target}  test sample {idx+1}',
            k=15, total_M=M, bank_row_to_mold=bank_row_to_mold,
            current_mold=mold, current_shot=shot,
            current_sample_orig=orig_1based)

    print(f"  Net2 exp-attn: {n_test} top-15 PNGs saved (run {run_idx})")


# ─────────────────────────────────────────────
# 8. Training curves  (unchanged)
# ─────────────────────────────────────────────

def plot_training_curves(results_dir, target, num_runs=5):
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(FIGW * 2.2, FIGW * 2))
    for net_name, row, cmap_name in [('net1', 0, 'Blues'), ('net2', 1, 'Reds')]:
        for i in range(1, num_runs + 1):
            run_dir    = os.path.join(results_dir, target, f'run_{i}')
            train_file = os.path.join(run_dir, f'{net_name}_train_loss.csv')
            val_file   = os.path.join(run_dir, f'{net_name}_val_loss.csv')
            if not os.path.exists(train_file):
                continue
            tr = np.loadtxt(train_file, delimiter=',')
            vl = np.loadtxt(val_file,   delimiter=',')
            c  = plt.cm.get_cmap(cmap_name)(0.4 + 0.12 * i)
            axes[row, 0].plot(tr, alpha=0.7, label=f'Run {i}', color=c, linewidth=0.8)
            axes[row, 1].plot(vl, alpha=0.7, label=f'Run {i}', color=c, linewidth=0.8)
        prefix = 'Net1' if net_name == 'net1' else 'Net2'
        for col, kind in [(0, 'Train'), (1, 'Val')]:
            axes[row, col].set_title(f'{prefix} {kind} Loss')
            axes[row, col].set_xlabel('Epoch')
            axes[row, col].set_ylabel('Loss')
            axes[row, col].legend(fontsize=FSIZE - 3)
            axes[row, col].grid(alpha=0.3, linewidth=0.5)
    fig.suptitle(f'Training curves — {target}', fontsize=FSIZE)
    fig.tight_layout()
    _savefig(fig, os.path.join(results_dir, target, 'training_curves.png'))


# ─────────────────────────────────────────────
# Master call
# ─────────────────────────────────────────────

def generate_all_plots(results_dir, target, num_runs=5):
    print(f"\n{'='*60}")
    print(f"Generating plots for: {target}  (num_runs={num_runs})")
    print(f"{'='*60}")
    target_dir = os.path.join(results_dir, target)

    sensor_names = None
    sf = os.path.join(target_dir, 'sensor_names.json')
    if os.path.exists(sf):
        with open(sf) as f:
            sensor_names = json.load(f)

    all_metrics = load_run_metrics(results_dir, target, num_runs)
    if not all_metrics:
        print("  No metrics found — aborting.")
        return
    compute_summary(all_metrics, target)
    plot_error_bars(all_metrics, target_dir, target)
    plot_training_curves(results_dir, target, num_runs)

    for run_idx in range(1, num_runs + 1):
        run_dir = os.path.join(target_dir, f'run_{run_idx}')
        if not os.path.exists(run_dir):
            continue
        print(f"\n  ── Run {run_idx} ─────────────────────────────────")
        plot_predictions_for_run(results_dir, target, run_idx)
        plot_net1_cross_attention(results_dir, target, run_idx, sensor_names)
        plot_net1_temporal_attention(results_dir, target, run_idx)
        plot_net2_experience_attention(results_dir, target, run_idx)

    print(f"\n  All outputs saved to: {target_dir}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Calculate errors and generate plots (v6)')
    parser.add_argument('--results-dir', type=str, default='./results')
    parser.add_argument('--target',      type=str, default=None)
    parser.add_argument('--num-runs',    type=int, default=5)
    args = parser.parse_args()

    if args.target:
        targets = [args.target]
    else:
        targets = []
        for name in ['透光度', '雾度', '重量']:
            if os.path.exists(os.path.join(args.results_dir, name)):
                targets.append(name)
        if not targets:
            print("No results directories found.")

    for tgt in targets:
        generate_all_plots(args.results_dir, tgt, args.num_runs)
