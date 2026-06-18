"""
Channel-Consistency-based Dynamic Programming (CCDP) segmentation.

This script matches the segmentation method described in the manuscript:

1. Smooth each sensor channel by a rolling median window and normalize it by
   per-channel Z-score.
2. Run single-channel dynamic programming with an L2 cost to obtain candidate
   breakpoints for each sensor channel.
3. Select reliable channels by breakpoint consistency. Two channels are linked
   when the maximum paired breakpoint-time difference is no larger than tau.
   The largest mutually consistent channel set is used. If no pair is
   consistent, the channel with the highest single-channel quality score is
   used as fallback.
4. Run multivariate dynamic programming on the selected channels to obtain the
   final stage boundaries.

Default parameters follow the manuscript:
    N = 4 stages, tau = 1.5 s, rolling median window w = 50 samples.
"""

from __future__ import annotations

import argparse
import json
import os
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import ruptures as rpt


DEFAULT_N_PHASES = 4
DEFAULT_TOL_SEC = 1.5
DEFAULT_MEDIAN_WINDOW = 50
DEFAULT_JUMP = 25
DEFAULT_INPUT_DIR = "csv_data"
DEFAULT_OUTPUT_PATH = "segmentation_breakpoints.csv"
DEFAULT_N_FILES = 300


def rolling_median_zscore(x: np.ndarray, window: int) -> np.ndarray:
    """Rolling-median smoothing followed by channel-wise Z-score."""
    x = np.asarray(x, dtype=np.float64)
    window = max(1, int(window))
    x_s = (
        pd.Series(x)
        .rolling(window=window, center=True, min_periods=1)
        .median()
        .to_numpy(dtype=np.float64)
    )
    return (x_s - x_s.mean()) / (x_s.std() + 1e-9)


def dp_breakpoints_l2(signal: np.ndarray, n_bkps: int, min_size: int,
                      jump: int) -> list[int]:
    """
    Run L2 dynamic programming and return breakpoint row indices.

    ruptures returns segment end indices and includes the signal length as the
    final endpoint; the final endpoint is removed.
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim == 1:
        signal = signal.reshape(-1, 1)
    if len(signal) < (n_bkps + 1) * min_size:
        return []
    algo = rpt.Dynp(model="l2", min_size=min_size, jump=jump).fit(signal)
    return [int(b) for b in algo.predict(n_bkps=n_bkps)[:-1]]


def segment_l2_cost(signal: np.ndarray, starts: list[int],
                    ends: list[int]) -> float:
    """Total within-segment L2 cost for a fixed segmentation."""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim == 1:
        signal = signal.reshape(-1, 1)
    total = 0.0
    for start, end in zip(starts, ends):
        seg = signal[start:end]
        if len(seg) == 0:
            continue
        centered = seg - seg.mean(axis=0, keepdims=True)
        total += float(np.sum(centered * centered))
    return total


def refine_breakpoint_l2(signal: np.ndarray, approx_idx: int,
                         left_bound: int, right_bound: int,
                         radius: int) -> int:
    """Refine one breakpoint by exhaustive full-resolution local L2 search."""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim == 1:
        signal = signal.reshape(-1, 1)
    lo = max(left_bound + 1, approx_idx - radius, 1)
    hi = min(right_bound - 1, approx_idx + radius, len(signal) - 1)
    if lo > hi:
        return int(np.clip(approx_idx, 1, len(signal) - 1))

    best_idx = int(np.clip(approx_idx, lo, hi))
    best_cost = np.inf
    for idx in range(lo, hi + 1):
        cost = (
            segment_l2_cost(signal, [left_bound], [idx])
            + segment_l2_cost(signal, [idx], [right_bound])
        )
        if cost < best_cost:
            best_cost = cost
            best_idx = idx
    return best_idx


def refine_breakpoints_l2(signal: np.ndarray, bkps: list[int],
                          radius: int) -> list[int]:
    """Refine all breakpoints while preserving their order."""
    if not bkps:
        return []
    refined = list(map(int, bkps))
    for _ in range(2):
        bounds = [0] + refined + [len(signal)]
        for i, approx in enumerate(refined):
            refined[i] = refine_breakpoint_l2(
                signal, approx, bounds[i], bounds[i + 2], radius)
    return refined


def single_channel_quality(signal: np.ndarray, bkps: list[int]) -> float:
    """
    Score a single-channel segmentation by fit improvement and separation.

    The manuscript defines a quality score combining L2 fit and breakpoint
    separability. This implementation uses the same ingredients: reduction of
    residual L2 cost relative to one global segment, multiplied by the minimum
    normalized segment length.
    """
    signal = np.asarray(signal, dtype=np.float64).reshape(-1, 1)
    if not bkps:
        return 0.0
    starts = [0] + bkps
    ends = bkps + [len(signal)]
    full_cost = segment_l2_cost(signal, [0], [len(signal)])
    seg_cost = segment_l2_cost(signal, starts, ends)
    fit_gain = max(0.0, (full_cost - seg_cost) / (full_cost + 1e-9))
    min_gap = min(np.diff([0] + bkps + [len(signal)])) / max(len(signal), 1)
    return float(fit_gain * min_gap)


def largest_consistent_clique(channel_names: list[str],
                              per_channel_bps: dict[str, list[int]],
                              per_channel_quality: dict[str, float],
                              times: np.ndarray,
                              tol_sec: float) -> tuple[list[str], np.ndarray]:
    """
    Select the largest mutually consistent channel set.

    For each channel pair, corresponding breakpoint times are compared and the
    maximum absolute difference defines their discrepancy.
    """
    n = len(channel_names)
    adjacency = np.eye(n, dtype=bool)

    for i, j in combinations(range(n), 2):
        ci, cj = channel_names[i], channel_names[j]
        bi, bj = per_channel_bps[ci], per_channel_bps[cj]
        if len(bi) == len(bj) and len(bi) > 0:
            ti = np.asarray([times[b] for b in bi], dtype=float)
            tj = np.asarray([times[b] for b in bj], dtype=float)
            discrepancy = float(np.max(np.abs(ti - tj)))
            adjacency[i, j] = adjacency[j, i] = discrepancy <= tol_sec
        else:
            adjacency[i, j] = adjacency[j, i] = False

    best_subset: tuple[int, ...] | None = None
    best_quality = -np.inf
    for size in range(n, 1, -1):
        for subset in combinations(range(n), size):
            if not all(adjacency[i, j] for i, j in combinations(subset, 2)):
                continue
            q = float(np.mean([per_channel_quality[channel_names[i]]
                               for i in subset]))
            if q > best_quality:
                best_subset = subset
                best_quality = q
        if best_subset is not None:
            break

    if best_subset is None:
        fallback = max(channel_names, key=lambda c: per_channel_quality.get(c, 0.0))
        return [fallback], adjacency
    return [channel_names[i] for i in best_subset], adjacency


def detect_breakpoints(df: pd.DataFrame, *, time_col: str = "Zeit",
                       n_phases: int = DEFAULT_N_PHASES,
                       median_window: int = DEFAULT_MEDIAN_WINDOW,
                       tol_sec: float = DEFAULT_TOL_SEC,
                       min_size: int = 30,
                       jump: int = DEFAULT_JUMP) -> tuple[list[dict], dict]:
    """Detect breakpoints for one cycle and return rows plus diagnostics."""
    if time_col not in df.columns:
        raise ValueError(f"Missing time column: {time_col}")

    df = df.sort_values(time_col).reset_index(drop=True)
    times = df[time_col].to_numpy(dtype=np.float64)
    sensor_cols = [c for c in df.columns if c != time_col]
    n_bkps = n_phases - 1
    if len(sensor_cols) == 0:
        return [], {"channels_used": [], "reason": "no_sensor_columns"}

    z_by_channel = {
        c: rolling_median_zscore(df[c].to_numpy(dtype=np.float64), median_window)
        for c in sensor_cols
    }

    per_channel_bps: dict[str, list[int]] = {}
    per_channel_quality: dict[str, float] = {}
    for c in sensor_cols:
        try:
            bkps = dp_breakpoints_l2(
                z_by_channel[c], n_bkps=n_bkps, min_size=min_size, jump=jump)
        except Exception:
            bkps = []
        per_channel_bps[c] = bkps
        per_channel_quality[c] = single_channel_quality(z_by_channel[c], bkps)

    selected_channels, adjacency = largest_consistent_clique(
        sensor_cols, per_channel_bps, per_channel_quality, times, tol_sec)

    multivariate_signal = np.column_stack([z_by_channel[c] for c in selected_channels])
    final_bkps = dp_breakpoints_l2(
        multivariate_signal, n_bkps=n_bkps, min_size=min_size, jump=jump)
    final_bkps = refine_breakpoints_l2(
        multivariate_signal, final_bkps, radius=max(1, jump))

    rows = []
    for i, b in enumerate(final_bkps):
        b = int(np.clip(b, 1, len(times) - 1))
        rows.append({
            "row_idx": b,
            "time_s": round(float(times[b]), 6),
            "from_phase": i + 1,
            "to_phase": i + 2,
        })

    diagnostics = {
        "channels_used": selected_channels,
        "n_channels": len(selected_channels),
        "per_channel_bps": {
            c: [round(float(times[b]), 6) for b in bps]
            for c, bps in per_channel_bps.items()
        },
        "per_channel_quality": per_channel_quality,
        "consistency_adjacency": adjacency.astype(int).tolist(),
    }
    return rows, diagnostics


def process_directory(input_dir: str | os.PathLike,
                      output_path: str | os.PathLike,
                      *, n_files: int = DEFAULT_N_FILES,
                      time_col: str = "Zeit",
                      n_phases: int = DEFAULT_N_PHASES,
                      median_window: int = DEFAULT_MEDIAN_WINDOW,
                      tol_sec: float = DEFAULT_TOL_SEC,
                      min_size: int = 30,
                      jump: int = DEFAULT_JUMP) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run CCDP segmentation for files 1.csv ... n_files.csv."""
    input_dir = Path(input_dir)
    output_path = Path(output_path)

    result_rows = []
    channel_rows = []
    for file_id in range(1, n_files + 1):
        csv_path = input_dir / f"{file_id}.csv"
        if not csv_path.exists():
            print(f"[SKIP] {csv_path} not found")
            continue
        df = pd.read_csv(csv_path)
        try:
            breakpoints, diagnostics = detect_breakpoints(
                df,
                time_col=time_col,
                n_phases=n_phases,
                median_window=median_window,
                tol_sec=tol_sec,
                min_size=min_size,
                jump=jump,
            )
        except Exception as exc:
            print(f"[SKIP] File {file_id}: {exc}")
            continue

        for bp_i, bp in enumerate(breakpoints, start=1):
            result_rows.append({
                "File_ID": file_id,
                "Breakpoint_Index": bp_i,
                "Row_Index": bp["row_idx"],
                "Zeit_s": bp["time_s"],
                "From_Phase": bp["from_phase"],
                "To_Phase": bp["to_phase"],
            })

        channel_rows.append({
            "File_ID": file_id,
            "Channels_Used": "|".join(diagnostics["channels_used"]),
            "N_Channels": diagnostics["n_channels"],
            "Per_Channel_BPs_s": json.dumps(
                diagnostics["per_channel_bps"], ensure_ascii=False),
            "Per_Channel_Quality": json.dumps(
                diagnostics["per_channel_quality"], ensure_ascii=False),
        })

        bp_str = ", ".join(f"{bp['time_s']:.3f}s" for bp in breakpoints)
        ch_str = ", ".join(c.split(".")[-1][:16] for c in diagnostics["channels_used"])
        print(f"[{file_id:>3}] [{bp_str}] channels=[{ch_str}]")

    result_df = pd.DataFrame(result_rows)
    if not result_df.empty:
        result_df = result_df.sort_values(
            ["File_ID", "Breakpoint_Index"]).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)

    channel_df = pd.DataFrame(channel_rows)
    channel_path = output_path.with_name(output_path.stem + "_channels.csv")
    channel_df.to_csv(channel_path, index=False)

    print(f"\nDone: {len(result_df)} breakpoints across "
          f"{result_df['File_ID'].nunique() if not result_df.empty else 0} files")
    print(f"Breakpoints: {output_path}")
    print(f"Channel log: {channel_path}")
    return result_df, channel_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CCDP segmentation")
    parser.add_argument("--input-dir", default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-path", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--n-files", type=int, default=DEFAULT_N_FILES)
    parser.add_argument("--time-col", default="Zeit")
    parser.add_argument("--n-phases", type=int, default=DEFAULT_N_PHASES)
    parser.add_argument("--median-window", type=int,
                        default=DEFAULT_MEDIAN_WINDOW)
    parser.add_argument("--tol-sec", type=float, default=DEFAULT_TOL_SEC)
    parser.add_argument("--min-size", type=int, default=30)
    parser.add_argument("--jump", type=int, default=DEFAULT_JUMP,
                        help=("Dynp grid step. The method remains L2-DP; "
                              "use 1 for exact full-resolution DP."))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    process_directory(
        args.input_dir,
        args.output_path,
        n_files=args.n_files,
        time_col=args.time_col,
        n_phases=args.n_phases,
        median_window=args.median_window,
        tol_sec=args.tol_sec,
        min_size=args.min_size,
        jump=args.jump,
    )


if __name__ == "__main__":
    main()
