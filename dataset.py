"""
Dataset module for CSPM-Net.

Data split strategy:
  CSPM-Net follows the manuscript protocol:
      train 70 groups / validation 15 groups / test 15 groups.
  The held-out test groups are isolated in Z-score-normalized parameter space.
  For the PC dataset, the default test groups match Table 3 of the manuscript.
  During Net2 training, each query training sample is predicted from all
  remaining training samples (leave-one-out). Validation/test use the full
  frozen training memory bank.
"""
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset
import torch


# ─────────────────────────────────────────────
# Data Loading & Phase Segmentation
# ─────────────────────────────────────────────

def load_segmentation(seg_path):
    seg_df = pd.read_csv(seg_path)
    breakpoints = {}
    for fid, grp in seg_df.groupby('File_ID'):
        bp = grp.sort_values('Breakpoint_Index')['Row_Index'].values.tolist()
        breakpoints[int(fid)] = bp
    if 101 not in breakpoints and 100 in breakpoints:
        breakpoints[101] = breakpoints[100]
    elif 101 not in breakpoints and 102 in breakpoints:
        breakpoints[101] = breakpoints[102]
    return breakpoints


def segment_timeseries(df_ts, breakpoints):
    sensor_cols = df_ts.columns[1:]
    data = df_ts[sensor_cols].values.T.astype(np.float32)
    bp = [0] + breakpoints + [data.shape[1]]
    phases = []
    for i in range(len(bp) - 1):
        start, end = bp[i], bp[i + 1]
        if end <= start:
            end = start + 1
        phases.append(data[:, start:end])
    return phases


def load_all_data(data_dir, excel_path, seg_path, target_col_name=None):
    if target_col_name is None:
        target_col_name = '透光度'

    df_excel = pd.read_excel(excel_path)
    proc_cols = ['Mold_Temp', 'Inject_Speed', 'Inject_Press',
                 'Barrel_Temp_1', 'Barrel_Temp_2', 'Barrel_Temp_3',
                 'Barrel_Temp_4', 'Barrel_Temp_5', 'Runner_Temp']
    df_excel[proc_cols] = df_excel[proc_cols].ffill()
    proc_params = df_excel[proc_cols].values.astype(np.float32)
    targets     = df_excel[target_col_name].values.astype(np.float32)

    breakpoints = load_segmentation(seg_path)

    print("Loading and segmenting time-series data...")
    all_phases, sensor_names = [], None
    for i in range(1, 301):
        csv_path = os.path.join(data_dir, f"{i}.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Missing: {csv_path}")
        df_ts = pd.read_csv(csv_path)
        if sensor_names is None:
            sensor_names = df_ts.columns[1:].tolist()
        bp = breakpoints.get(i, breakpoints.get(i - 1, breakpoints.get(i + 1)))
        all_phases.append(segment_timeseries(df_ts, bp))

    n_phases  = len(all_phases[0])
    n_sensors = len(sensor_names)
    print(f"  Loaded 300 samples: {n_phases} phases, {n_sensors} sensors")
    group_indices = np.arange(300).reshape(100, 3)
    return all_phases, proc_params, targets, group_indices, sensor_names, n_phases


def compute_phase_max_lengths(all_phases, sample_indices=None):
    if sample_indices is None:
        sample_indices = range(len(all_phases))
    n_phases = len(all_phases[0])
    max_lens = [0] * n_phases
    for idx in sample_indices:
        for s in range(n_phases):
            max_lens[s] = max(max_lens[s], all_phases[idx][s].shape[1])
    return max_lens


def pad_phase(phase_data, max_len):
    S, T = phase_data.shape
    if T >= max_len:
        return phase_data[:, :max_len]
    padded = np.zeros((S, max_len), dtype=np.float32)
    padded[:, :T] = phase_data
    return padded


# ─────────────────────────────────────────────
# Group Splitting
# ─────────────────────────────────────────────

PC_TABLE3_TEST_GROUPS_1BASED = np.array(
    [7, 8, 12, 26, 58, 64, 65, 82, 83, 84, 87, 88, 90, 96, 98],
    dtype=np.int64,
)


def split_groups(n_groups=100, train_ratio=0.70, val_ratio=0.15, seed=None):
    # seed=None -> RandomState uses OS entropy and produces a fresh split.
    rng = np.random.RandomState(seed)
    all_groups = np.arange(n_groups)
    rng.shuffle(all_groups)
    n_train = int(n_groups * train_ratio)
    n_val   = int(n_groups * val_ratio)
    train_g = np.sort(all_groups[:n_train])
    val_g   = np.sort(all_groups[n_train : n_train + n_val])
    test_g  = np.sort(all_groups[n_train + n_val :])
    return train_g, val_g, test_g


def _group_parameter_matrix(proc_params, group_indices):
    return np.asarray([
        proc_params[group_indices[g, 0]]
        for g in range(group_indices.shape[0])
    ], dtype=np.float32)


def _greedy_max_dispersion_groups(proc_group_params, n_test):
    x = np.asarray(proc_group_params, dtype=np.float64)
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-8)
    diff = x[:, None, :] - x[None, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))

    first_pair = np.unravel_index(np.argmax(dist), dist.shape)
    selected = [int(first_pair[0]), int(first_pair[1])]
    remaining = set(range(x.shape[0])) - set(selected)
    while len(selected) < n_test:
        best_g, best_d = None, -np.inf
        for g in remaining:
            d = float(np.min(dist[g, selected]))
            if d > best_d or (np.isclose(d, best_d) and g < best_g):
                best_g, best_d = int(g), d
        selected.append(best_g)
        remaining.remove(best_g)
    return np.sort(np.asarray(selected, dtype=np.int64))


def split_groups_manuscript(proc_params, group_indices, train_groups=70,
                            val_groups=15, test_groups=15, seed=None,
                            fixed_test_groups=None):
    """
    Manuscript split: isolate 15 test groups in normalized parameter space,
    then split the remaining groups into 70 train and 15 validation groups.

    fixed_test_groups is zero-based. Passing the PC Table 3 groups reproduces
    the exact split used in the manuscript for Dataset 1.
    """
    n_groups = group_indices.shape[0]
    if train_groups + val_groups + test_groups != n_groups:
        raise ValueError("train+val+test group counts must equal n_groups")

    if fixed_test_groups is None:
        proc_group = _group_parameter_matrix(proc_params, group_indices)
        test_g = _greedy_max_dispersion_groups(proc_group, test_groups)
    else:
        test_g = np.sort(np.asarray(fixed_test_groups, dtype=np.int64))
        if len(test_g) != test_groups:
            raise ValueError("fixed_test_groups length does not match test_groups")

    remaining = np.setdiff1d(np.arange(n_groups), test_g)
    rng = np.random.RandomState(seed)
    shuffled = remaining.copy()
    rng.shuffle(shuffled)
    val_g = np.sort(shuffled[:val_groups])
    train_g = np.sort(shuffled[val_groups:val_groups + train_groups])
    return train_g, val_g, test_g


def groups_to_samples(group_indices, selected_groups):
    return group_indices[selected_groups].flatten()


def build_membank_sample_map(membank_indices):
    """Map original sample index -> row index in the frozen memory bank."""
    return {int(sample_idx): int(row)
            for row, sample_idx in enumerate(np.asarray(membank_indices))}


# ─────────────────────────────────────────────
# Normalization
# ─────────────────────────────────────────────

class DataNormalizer:
    def __init__(self):
        self.proc_scaler   = MinMaxScaler()
        self.target_mean   = None
        self.target_std    = None
        self.phase_scalers = []

    def fit(self, proc_params, targets, all_phases, train_indices):
        self.proc_scaler.fit(proc_params[train_indices])
        tr = targets[train_indices]
        self.target_mean = float(tr.mean())
        self.target_std  = float(tr.std() + 1e-8)
        n_sensors = all_phases[0][0].shape[0]
        self.phase_scalers = []
        for s in range(n_sensors):
            vals = np.concatenate([p[s] for idx in train_indices
                                   for p in all_phases[idx]])
            self.phase_scalers.append((float(vals.mean()), float(vals.std() + 1e-8)))

    def transform_proc(self, proc_params):
        return self.proc_scaler.transform(proc_params).astype(np.float32)

    def transform_target(self, targets):
        return ((targets - self.target_mean) / self.target_std).astype(np.float32)

    def inverse_target(self, targets_norm):
        if isinstance(targets_norm, torch.Tensor):
            targets_norm = targets_norm.cpu().numpy()
        return targets_norm * self.target_std + self.target_mean

    def transform_phase(self, phase_data):
        result = np.zeros_like(phase_data)
        for s in range(phase_data.shape[0]):
            m, std = self.phase_scalers[s]
            result[s] = (phase_data[s] - m) / std
        return result


# ─────────────────────────────────────────────
# Dataset Classes
# ─────────────────────────────────────────────

class Net1Dataset(Dataset):
    def __init__(self, sample_indices, all_phases, proc_params_norm,
                 targets_norm, max_phase_lens, normalizer):
        self.indices        = sample_indices
        self.all_phases     = all_phases
        self.proc_params    = proc_params_norm
        self.targets        = targets_norm
        self.max_phase_lens = max_phase_lens
        self.normalizer     = normalizer
        self.n_phases       = len(all_phases[0])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx  = self.indices[idx]
        proc      = torch.tensor(self.proc_params[real_idx], dtype=torch.float32)
        target    = torch.tensor([self.targets[real_idx]],   dtype=torch.float32)
        n_sensors = self.all_phases[real_idx][0].shape[0]

        phase_tensors, phase_lengths = [], []
        for s in range(self.n_phases):
            raw = self.all_phases[real_idx][s]
            phase_lengths.append(raw.shape[1])
            normed = self.normalizer.transform_phase(raw)
            padded = pad_phase(normed, self.max_phase_lens[s])
            phase_tensors.append(torch.tensor(padded, dtype=torch.float32))

        global_max = max(self.max_phase_lens)
        phase_data = torch.zeros(self.n_phases, n_sensors, global_max)
        for s in range(self.n_phases):
            phase_data[s, :, :self.max_phase_lens[s]] = phase_tensors[s]

        return proc, phase_data, torch.tensor(phase_lengths, dtype=torch.long), target


class Net2Dataset(Dataset):
    """Dataset for Network 2. Yields (proc, target, sample_idx) per sample."""
    def __init__(self, sample_indices, proc_params_norm, targets_norm,
                 sample_group_ids=None):
        self.sample_indices    = np.asarray(sample_indices)
        self.proc_params       = proc_params_norm[sample_indices]
        self.targets           = targets_norm[sample_indices]
        self.group_ids         = (sample_group_ids[sample_indices]
                                  if sample_group_ids is not None else None)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        proc   = torch.tensor(self.proc_params[idx], dtype=torch.float32)
        target = torch.tensor([self.targets[idx]],   dtype=torch.float32)
        sample_idx = int(self.sample_indices[idx])
        return proc, target, sample_idx


# ─────────────────────────────────────────────
# Net2 collate with per-sample mask  (v7 — masks bank + targets + proc)
# ─────────────────────────────────────────────

def net2_collate_with_mask(batch,
                           memory_bank_full,
                           sample_to_bank_row,
                           device):
    """
    Net2 TRAINING collate: for each sample in the batch, mask out exactly
    its own row from the memory bank. This implements the manuscript's
    leave-one-out training memory bank: current training query vs all
    remaining training samples.

    Parameters
    ----------
    memory_bank_full    : [M, D]  Tensor on `device`

    Returns
    -------
    proc     : [B, P]       Tensor on `device`
    target   : [B, 1]       Tensor on `device`
    mb_batch : [B, M-1, D]  Tensor on `device`  — per-sample masked bank
    """
    procs, targets, sample_indices = zip(*batch)
    proc   = torch.stack(procs).to(device)
    target = torch.stack(targets).to(device)

    B  = len(sample_indices)
    M  = memory_bank_full.shape[0]
    D  = memory_bank_full.shape[1]
    M1 = M - 1

    mb_batch = torch.zeros(B, M1, D, device=device)

    for b, sample_idx in enumerate(sample_indices):
        row_to_remove = int(sample_to_bank_row[int(sample_idx)])
        keep_mask = torch.ones(M, dtype=torch.bool, device=device)
        keep_mask[row_to_remove] = False
        mb_batch[b] = memory_bank_full[keep_mask]

    return proc, target, mb_batch


# ─────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────

if __name__ == '__main__':
    data_dir   = './csv_data'
    excel_path = './PC_merged_output.xlsx'
    seg_path   = './segmentation_breakpoints.csv'

    all_phases, proc, tgt, groups, sensors, n_phases = load_all_data(
        data_dir, excel_path, seg_path, '透光度')

    train_g, val_g, test_g = split_groups_manuscript(
        proc, groups, seed=42,
        fixed_test_groups=PC_TABLE3_TEST_GROUPS_1BASED - 1)
    print(f"train={len(train_g)} val={len(val_g)} test={len(test_g)}")

    train_idx = groups_to_samples(groups, train_g)
    print(f"train samples={len(train_idx)}")

    sample_to_bank_row = build_membank_sample_map(train_idx)
    assert len(sample_to_bank_row) == len(train_idx)
    print("Memory bank sample map OK.")

    sample_group_ids = np.repeat(np.arange(100), 3)
    assert sample_group_ids[5] == 1
    print("sample_group_ids OK.")


