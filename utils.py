"""
Utility functions for training, validation, metrics, and attention extraction.
Net2 follows the manuscript decoder: process parameters query the encoded
process memory bank directly.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import time


def def_optimizer(optimizer_name, net, learning_rate, weight_decay=1e-4):
    optimizer_name = optimizer_name.lower()
    if optimizer_name == 'adamw':
        return torch.optim.AdamW(net.parameters(), lr=learning_rate,
                                 weight_decay=weight_decay)
    if optimizer_name == 'sgd':
        return torch.optim.SGD(net.parameters(), lr=learning_rate,
                               weight_decay=weight_decay, momentum=0.9)
    if optimizer_name == 'rmsprop':
        return torch.optim.RMSprop(net.parameters(), lr=learning_rate,
                                   weight_decay=weight_decay)
    if optimizer_name == 'adagrad':
        return torch.optim.Adagrad(net.parameters(), lr=learning_rate,
                                   weight_decay=weight_decay)
    return torch.optim.Adam(net.parameters(), lr=learning_rate,
                            weight_decay=weight_decay)


# ─────────────────────────────────────────────
# Network 1 Training  (unchanged)
# ─────────────────────────────────────────────

def train_net1_one_epoch(model, train_loader, optimizer, loss_fn, device):
    model.train()
    total_loss, n_batches = 0, 0
    for proc, phase_data, phase_lens, target in train_loader:
        proc       = proc.to(device)
        phase_data = phase_data.to(device)
        target     = target.to(device)
        optimizer.zero_grad()
        pred, _ = model(proc, phase_data, phase_lens)
        loss = loss_fn(pred, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches  += 1
    return total_loss / max(n_batches, 1)


def validate_net1(model, val_loader, loss_fn, device):
    model.eval()
    total_loss, n_batches = 0, 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for proc, phase_data, phase_lens, target in val_loader:
            proc       = proc.to(device)
            phase_data = phase_data.to(device)
            target     = target.to(device)
            pred, _ = model(proc, phase_data, phase_lens)
            total_loss += loss_fn(pred, target).item()
            all_preds.append(pred.cpu())
            all_targets.append(target.cpu())
            n_batches += 1
    return (total_loss / max(n_batches, 1),
            torch.cat(all_preds),
            torch.cat(all_targets))


def train_net1(model, optimizer, train_loader, val_loader, loss_fn,
               num_epochs, patience, device, save_path, verbose=True):
    best_val_loss  = float('inf')
    epochs_no_improve = 0
    best_state     = None
    train_losses, val_losses = [], []
    start_time = time.time()

    for epoch in range(num_epochs):
        train_loss = train_net1_one_epoch(
            model, train_loader, optimizer, loss_fn, device)
        val_loss, _, _ = validate_net1(model, val_loader, loss_fn, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1

        if verbose and (epoch + 1) % 50 == 0:
            print(f"  [Net1] Epoch {epoch+1}/{num_epochs}, "
                  f"train={train_loss:.6f}, val={val_loss:.6f}, "
                  f"best={best_val_loss:.6f}, time={time.time()-start_time:.1f}s")

        if epochs_no_improve >= patience and epoch > num_epochs * 0.3:
            if verbose:
                print(f"  [Net1] Early stopping at epoch {epoch+1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    if verbose:
        print(f"  [Net1] Done. Best val={best_val_loss:.6f}, "
              f"time={time.time()-start_time:.1f}s")
    return best_val_loss, train_losses, val_losses


def train_net1_with_pruning(model, optimizer, train_loader, val_loader,
                             loss_fn, num_epochs, patience, device,
                             save_path, trial=None, report_interval=10,
                             verbose=False):
    """Net1 training with per-epoch Optuna intermediate value reporting."""
    import optuna

    best_val_loss     = float('inf')
    epochs_no_improve = 0
    best_state        = None
    start_time        = time.time()

    for epoch in range(num_epochs):
        train_loss = train_net1_one_epoch(
            model, train_loader, optimizer, loss_fn, device)
        val_loss, _, _ = validate_net1(model, val_loader, loss_fn, device)

        if val_loss < best_val_loss:
            best_val_loss     = val_loss
            epochs_no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1

        if trial is not None and (epoch + 1) % report_interval == 0:
            trial.report(val_loss, epoch)
            if trial.should_prune():
                if best_state is not None:
                    model.load_state_dict(best_state)
                raise optuna.TrialPruned()

        if verbose and (epoch + 1) % 50 == 0:
            print(f"  [Net1] Epoch {epoch+1}/{num_epochs}, "
                  f"train={train_loss:.6f}, val={val_loss:.6f}, "
                  f"best={best_val_loss:.6f}, time={time.time()-start_time:.1f}s")

        if epochs_no_improve >= patience and epoch > num_epochs * 0.3:
            if verbose:
                print(f"  [Net1] Early stopping at epoch {epoch+1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    if verbose:
        print(f"  [Net1] Done. Best val={best_val_loss:.6f}, "
              f"time={time.time()-start_time:.1f}s")
    return best_val_loss


# ─────────────────────────────────────────────
# Feature / Attention Extraction (Frozen Net1)  — unchanged
# ─────────────────────────────────────────────

def extract_features_net1(model, dataloader, device):
    model.eval()
    all_features, all_preds = [], []
    with torch.no_grad():
        for proc, phase_data, phase_lens, target in dataloader:
            proc       = proc.to(device)
            phase_data = phase_data.to(device)
            pred, feat = model(proc, phase_data, phase_lens)
            all_features.append(feat.cpu())
            all_preds.append(pred.cpu())
    return torch.cat(all_features), torch.cat(all_preds)


def extract_attention_net1(model, dataloader, device):
    model.eval()
    ca_list, ta_list, pred_list, tgt_list = [], [], [], []
    with torch.no_grad():
        for proc, phase_data, phase_lens, target in dataloader:
            proc       = proc.to(device)
            phase_data = phase_data.to(device)
            pred, feat, ca_w, ta_w = model(
                proc, phase_data, phase_lens, return_attention=True)
            if ca_w is not None:
                ca_list.append(ca_w.cpu())
            ta_list.append(ta_w.cpu())
            pred_list.append(pred.cpu())
            tgt_list.append(target)
    result = {
        'temporal_weights': torch.cat(ta_list).numpy(),
        'preds':  torch.cat(pred_list).numpy(),
        'targets': torch.cat(tgt_list).numpy(),
    }
    if ca_list:
        result['cross_attn_maps'] = torch.cat(ca_list).numpy()
    return result


# ─────────────────────────────────────────────
# Network 2 Training  (manuscript memory decoder)
# ─────────────────────────────────────────────

def train_net2_one_epoch(model, train_loader, optimizer, loss_fn,
                         device,
                         memory_bank, sample_to_bank_row):
    """
    Train Net2 for one epoch with per-sample leave-one-out memory masking.
    """
    from dataset import net2_collate_with_mask

    model.train()
    total_loss, n_batches = 0, 0

    for batch in train_loader:
        proc, target, mb_batch = net2_collate_with_mask(
            batch, memory_bank, sample_to_bank_row, device)

        optimizer.zero_grad()
        pred, _ = model(proc, mb_batch)
        loss = loss_fn(pred, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


def validate_net2(model, val_loader, loss_fn, device,
                  memory_bank):
    """
    Validate / test Net2 with the FULL memory bank (no masking).
    Works with Net2Dataset's (proc, target, gid) items.
    """
    model.eval()
    total_loss, n_batches = 0, 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch_items in val_loader:
            proc   = batch_items[0].to(device)
            target = batch_items[1].to(device)
            pred, _ = model(proc, memory_bank)
            total_loss += loss_fn(pred, target).item()
            all_preds.append(pred.cpu())
            all_targets.append(target.cpu())
            n_batches += 1
    return (total_loss / max(n_batches, 1),
            torch.cat(all_preds),
            torch.cat(all_targets))


def train_net2(model, optimizer, train_loader, val_loader, loss_fn,
               num_epochs, patience, device, save_path,
               memory_bank, sample_to_bank_row, verbose=True):
    """Full training pipeline for the CSPM-Net decoder."""
    best_val_loss  = float('inf')
    epochs_no_improve = 0
    best_state     = None
    train_losses, val_losses = [], []
    start_time = time.time()

    for epoch in range(num_epochs):
        train_loss = train_net2_one_epoch(
            model, train_loader, optimizer, loss_fn,
            device, memory_bank, sample_to_bank_row)
        val_loss, _, _ = validate_net2(
            model, val_loader, loss_fn, device,
            memory_bank)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1

        if verbose and (epoch + 1) % 50 == 0:
            print(f"  [Net2] Epoch {epoch+1}/{num_epochs}, "
                  f"train={train_loss:.6f}, val={val_loss:.6f}, "
                  f"best={best_val_loss:.6f}, time={time.time()-start_time:.1f}s")

        if epochs_no_improve >= patience and epoch > num_epochs * 0.3:
            if verbose:
                print(f"  [Net2] Early stopping at epoch {epoch+1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    if verbose:
        print(f"  [Net2] Done. Best val={best_val_loss:.6f}, "
              f"time={time.time()-start_time:.1f}s")
    return best_val_loss, train_losses, val_losses


def extract_attention_net2(model, dataloader, device,
                           memory_bank):
    """Extract Net2 attention weights with full (unmasked) memory bank."""
    model.eval()
    attn_list, pred_list, tgt_list = [], [], []
    with torch.no_grad():
        for batch_items in dataloader:
            proc   = batch_items[0].to(device)
            target = batch_items[1]
            pred, attn_w = model(proc, memory_bank, return_attention=True)
            attn_list.append(attn_w.cpu())
            pred_list.append(pred.cpu())
            tgt_list.append(target)
    return {
        'exp_attn_weights': torch.cat(attn_list).numpy(),
        'preds':   torch.cat(pred_list).numpy(),
        'targets': torch.cat(tgt_list).numpy(),
    }


# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────

def compute_metrics(y_pred, y_true):
    y_pred = np.asarray(y_pred).flatten()
    y_true = np.asarray(y_true).flatten()
    error  = y_pred - y_true
    mae    = float(np.mean(np.abs(error)))
    mape   = float(np.mean(np.abs(error / (np.abs(y_true) + 1e-8)) * 100))
    rmse   = float(np.sqrt(np.mean(error ** 2)))
    return {'MAE': mae, 'MAPE': mape, 'RMSE': rmse}

