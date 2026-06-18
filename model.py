"""
CSPM-Net model.

Encoder: process-parameter projection, stage-wise 1D-CNN sensor encoding,
parameter-guided cross-attention, temporal adaptive attention, and an auxiliary
quality prediction head for representation supervision.

Decoder: process-parameter query over encoded historical memory representations,
attention-weighted context retrieval, and a two-layer FC quality predictor.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────
# Building Blocks (unchanged)
# ─────────────────────────────────────────────

class CNN1DBlock(nn.Module):
    """Two-layer 1D-CNN with BN, ReLU, and mixed pooling."""
    def __init__(self, in_channels=1, cnn_channels=32, kernel_size=5, hidden_dim=64):
        super().__init__()
        pad1 = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, cnn_channels, kernel_size, padding=pad1)
        self.bn1   = nn.BatchNorm1d(cnn_channels)
        self.conv2 = nn.Conv1d(cnn_channels, cnn_channels, kernel_size, padding=pad1)
        self.bn2   = nn.BatchNorm1d(cnn_channels)
        self.proj  = nn.Linear(2 * cnn_channels, hidden_dim)

    def forward(self, x, lengths=None):
        h = F.relu(self.bn1(self.conv1(x)))
        h = F.relu(self.bn2(self.conv2(h)))
        avg_pool = h.mean(dim=2)
        max_pool = h.max(dim=2)[0]
        pooled   = torch.cat([avg_pool, max_pool], dim=1)
        return self.proj(pooled)


class AdditiveAttention(nn.Module):
    """Additive (Bahdanau) attention for temporal aggregation."""
    def __init__(self, input_dim, attn_dim=None):
        super().__init__()
        if attn_dim is None:
            attn_dim = input_dim
        self.W_attn = nn.Linear(input_dim, attn_dim)
        self.v_attn = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, x):
        u       = torch.tanh(self.W_attn(x))
        scores  = self.v_attn(u).squeeze(-1)
        weights = F.softmax(scores, dim=-1)
        out     = torch.bmm(weights.unsqueeze(1), x).squeeze(1)
        return out, weights


class DotProductCrossAttention(nn.Module):
    """Multi-head dot-product cross-attention.  Used by Net1."""
    def __init__(self, d_model, n_heads=4, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, batch_first=True
        )
        self.norm    = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key_value, return_weights=False):
        attn_out, attn_weights = self.mha(
            query, key_value, key_value, need_weights=True,
            average_attn_weights=True
        )
        out = self.norm(self.dropout(attn_out) + query)
        if return_weights:
            return out, attn_weights.squeeze(1)
        return out, None


class AdditiveCrossAttention(nn.Module):
    """Additive cross-attention alternative."""
    def __init__(self, d_model, attn_dim=32, dropout=0.1):
        super().__init__()
        self.W_q     = nn.Linear(d_model, attn_dim)
        self.W_k     = nn.Linear(d_model, attn_dim)
        self.v       = nn.Linear(attn_dim, 1, bias=False)
        self.norm    = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.V_proj  = nn.Linear(d_model, d_model)

    def forward(self, query, key_value, return_weights=False):
        q       = self.W_q(query)
        k       = self.W_k(key_value)
        scores  = self.v(torch.tanh(q + k)).squeeze(-1)
        weights = F.softmax(scores, dim=-1)
        v       = self.V_proj(key_value)
        attn_o  = torch.bmm(weights.unsqueeze(1), v)
        out     = self.norm(self.dropout(attn_o) + query)
        if return_weights:
            return out, weights
        return out, None


# ─────────────────────────────────────────────
# Network 1: Feature Encoder  (unchanged vs v6)
# ─────────────────────────────────────────────

class FeatureEncoder(nn.Module):
    """
    v7.1: LayerNorm on sensor features and query is used ONLY for the
    cross-attention path (keeps image-1 heatmap meaningful and provides
    the features that build `e`).  A parallel RAW path (no LayerNorm)
    feeds the temporal-attention weight computation, restoring the
    model1.py-style phase differentiation for image 2.  Shared cross_attn
    is called twice per phase with different inputs — no new parameters.
    """
    def __init__(self, n_proc_params=9, n_sensors=6, n_phases=5,
                 hidden_dim=64, cnn_channels=32, kernel_size=5,
                 attn_type='dot', attn_dim=32, n_heads=4,
                 dropout=0.2, n_targets=1):
        super().__init__()
        self.n_phases   = n_phases
        self.n_sensors  = n_sensors
        self.hidden_dim = hidden_dim

        self.proc_proj = nn.Sequential(
            nn.Linear(n_proc_params, hidden_dim),
            nn.ReLU(),
        )

        self.cnn = CNN1DBlock(
            in_channels=1, cnn_channels=cnn_channels,
            kernel_size=kernel_size, hidden_dim=hidden_dim
        )

        self.sensor_norm = nn.LayerNorm(hidden_dim)
        self.query_norm  = nn.LayerNorm(hidden_dim)

        if attn_type == 'dot':
            self.cross_attn = DotProductCrossAttention(
                hidden_dim, n_heads=n_heads, dropout=dropout)
        else:
            self.cross_attn = AdditiveCrossAttention(
                hidden_dim, attn_dim=attn_dim, dropout=dropout)

        self.phase_dropout = nn.Dropout(dropout)
        self.temporal_attn = AdditiveAttention(hidden_dim, attn_dim=attn_dim)

        self.aux_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, n_targets),
        )

    def encode(self, proc_params, phase_data, phase_lengths=None,
               return_attention=False):
        """
        Two-path phase feature computation:
          • NORM path: query_norm + sensor_norm before cross-attn.
            → cross-attn heatmap is meaningful (image 1 stays OK),
            → the resulting phase features are used for `e`
              (so Net2's memory bank is unchanged, image 3 stays OK).

          • RAW path: no LayerNorm before cross-attn (same as model1.py).
            → the resulting phase features drive temporal_attn's
              WEIGHT computation only.  Phase features here retain
              their natural per-phase norm differences, so temporal
              attention can actually discriminate between phases
              (image 2 now looks like model1.py: P1/P4 relatively low).

        Final aggregation: e = Σ_s  temporal_weights_s · F_norm_s
        i.e. RAW-path weights aggregate NORM-path features.  This
        keeps `e` in the same numerical regime as before (so Net2
        does not need re-training), while the reported temporal
        weights regain model1.py-style phase differentiation.

        Shared cross-attn module is called twice per phase with
        different inputs — no extra parameters are introduced.
        """
        B = proc_params.shape[0]
        N = self.n_phases
        S = self.n_sensors

        # Two query versions
        f_p      = self.proc_proj(proc_params)    # raw query feature
        f_p_norm = self.query_norm(f_p)            # LN query feature
        Q_p_norm = f_p_norm.unsqueeze(1)           # [B, 1, D] for NORM path
        Q_p_raw  = f_p.unsqueeze(1)                # [B, 1, D] for RAW path

        phase_features_norm = []   # for e and cross-attn heatmap (NORM)
        phase_features_raw  = []   # for temporal attn weights     (RAW)
        cross_weights_all   = []

        for s in range(N):
            x_phase = phase_data[:, s, :, :]
            T = x_phase.shape[2]

            x_flat  = x_phase.reshape(B * S, 1, T)
            cnn_out = self.cnn(x_flat)
            F_s_raw = cnn_out.reshape(B, S, self.hidden_dim)  # un-normalized
            F_s_norm = self.sensor_norm(F_s_raw)              # LN-normalized

            # ── NORM path: query_norm + sensor_norm  (unchanged from v6/v7) ──
            out_norm, cw = self.cross_attn(
                Q_p_norm, F_s_norm, return_weights=return_attention)
            phase_features_norm.append(out_norm.squeeze(1))
            if return_attention and cw is not None:
                cross_weights_all.append(cw)

            # ── RAW path: no LayerNorm (model1.py-style) ────────────────────
            # Only used to compute temporal-attention *weights*.
            out_raw, _ = self.cross_attn(
                Q_p_raw, F_s_raw, return_weights=False)
            phase_features_raw.append(out_raw.squeeze(1))

        # Stack both versions
        F_batch_norm = torch.stack(phase_features_norm, dim=1)  # [B, N, D]
        F_batch_raw  = torch.stack(phase_features_raw,  dim=1)  # [B, N, D]

        # Dropout: apply the SAME mask (or independent masks OK since dropout
        # is only noise); keeping phase_dropout on the NORM feature only keeps
        # e's stochastic properties identical to the previous version.
        F_batch_norm = self.phase_dropout(F_batch_norm)

        # ── Compute temporal attention weights from RAW path ──────────────
        # Inline the AdditiveAttention forward so we can reuse its weights
        # to aggregate a DIFFERENT tensor (F_batch_norm) for e.
        u       = torch.tanh(self.temporal_attn.W_attn(F_batch_raw))   # [B,N,D_h]
        scores  = self.temporal_attn.v_attn(u).squeeze(-1)             # [B, N]
        temporal_weights = F.softmax(scores, dim=-1)                   # [B, N]

        # Aggregate NORM-path features using RAW-path weights → e
        e = torch.bmm(temporal_weights.unsqueeze(1),
                      F_batch_norm).squeeze(1)                         # [B, D]

        if return_attention:
            cross_attn_map = (torch.stack(cross_weights_all, dim=1)
                              if cross_weights_all else None)
            return e, cross_attn_map, temporal_weights
        return e, None, None

    def forward(self, proc_params, phase_data, phase_lengths=None,
                return_attention=False):
        e, ca_w, ta_w = self.encode(
            proc_params, phase_data, phase_lengths, return_attention)
        pred = self.aux_head(e)
        if return_attention:
            return pred, e, ca_w, ta_w
        return pred, e


# ─────────────────────────────────────────────
# Network 2: Decoder layer with process memory attention
# ─────────────────────────────────────────────

class ManuscriptGlobalDecoder(nn.Module):
    """
    Decoder layer with process memory attention, matching the manuscript.

    A current process-parameter vector queries the encoded historical memory
    bank. The retrieved context is decoded by a two-layer FC prediction head.
    No direct parameter-only baseline, target-concatenated value projection,
    proc-concatenated key projection, or gated correction is used here.
    """

    def __init__(self, n_proc_params=9, hidden_dim=64,
                 n_heads=4, dropout=0.2, n_targets=1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.memory_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.query_proj = nn.Linear(n_proc_params, hidden_dim)
        self.pred_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_targets),
        )

    def forward(self, proc_params, memory_bank, return_attention=False):
        B = proc_params.shape[0]
        D = self.hidden_dim

        if memory_bank.dim() == 2:
            memory = memory_bank.unsqueeze(0).expand(B, -1, -1)
        else:
            memory = memory_bank

        bank = self.memory_proj(memory)
        query = self.query_proj(proc_params).unsqueeze(1)
        scores = torch.bmm(query, bank.transpose(1, 2)) / math.sqrt(D)
        attn = F.softmax(scores, dim=-1)
        context = torch.bmm(attn, bank).squeeze(1)
        pred = self.pred_head(context)

        if return_attention:
            return pred, attn.squeeze(1)
        return pred, None


def create_encoder(args, device):
    return FeatureEncoder(
        n_proc_params=args.n_proc_params,
        n_sensors=args.n_sensors,
        n_phases=args.n_phases,
        hidden_dim=args.hidden_dim,
        cnn_channels=args.cnn_channels,
        kernel_size=args.kernel_size,
        attn_type=args.attn_type,
        attn_dim=args.attn_dim,
        n_heads=args.n_heads,
        dropout=args.dropout,
        n_targets=1,
    ).to(device)


def create_decoder(args, device):
    return ManuscriptGlobalDecoder(
        n_proc_params=args.n_proc_params,
        hidden_dim=args.hidden_dim,
        n_heads=args.n_heads,
        dropout=args.dropout,
        n_targets=1,
    ).to(device)


