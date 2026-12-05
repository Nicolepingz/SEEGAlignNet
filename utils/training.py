# -*- coding: utf-8 -*-
"""Shared helpers for training and evaluation.

Model loading, the one-epoch step, temperature fitting and the Youden threshold
live here so trainer/tester modules do not each re-implement them.
"""
import numpy as np
import torch
import torch.nn as nn

from models import DualViewGraphAttentionClassifier, SupConNetMultiSubject
from dataset.seeg_windows import normalize_signal


def strip_module(state_dict):
    """Drop a ``module.`` prefix left by ``DataParallel`` checkpoints."""
    return {k.replace('module.', ''): v for k, v in state_dict.items()}


def load_encoder(path, device):
    """Load a frozen functional alignment encoder (the region head is dropped)."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ck.get('encoder_config', {}) if isinstance(ck, dict) else {}
    model = SupConNetMultiSubject(
        embedding_dim=cfg.get('embedding_dim', 32),
        proj_dim=cfg.get('proj_dim', 32),
        dropout=cfg.get('dropout', 0.30),
        in_channels=1,
    ).to(device)
    sd = ck.get('model_state_dict', ck) if isinstance(ck, dict) else ck
    sd = {k: v for k, v in strip_module(sd).items()
          if not k.startswith('region_head.') and hasattr(v, 'shape')}
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def load_classifier(path, device):
    """Load a frozen dual-view graph attention classifier."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = DualViewGraphAttentionClassifier().to(device)
    sd = ck.get('model_state_dict', ck) if isinstance(ck, dict) else ck
    sd = {k: v for k, v in strip_module(sd).items() if hasattr(v, 'shape')}
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def run_epoch(model, x, mask, adj, z, y, device, opt=None, bs=32,
              label_smooth=0.02, pos_weight=None):
    """One pass over ``x``; returns ``(logits, mean loss)``.

    ``opt`` set -> training step; ``opt`` None -> inference (loss is ``nan``).
    """
    train = opt is not None
    model.train(train)
    logits, losses = [], []
    _to = lambda arr: torch.tensor(arr, dtype=torch.float32, device=device)
    for i in range(0, len(x), bs):
        sl = slice(i, min(i + bs, len(x)))
        xb = np.stack([normalize_signal(x[j], mask[j])
                       for j in range(sl.start, sl.stop)])
        mb = mask[sl]
        zb = z[sl]
        ab = adj[sl]
        out = model(_to(xb), _to(mb), _to(zb), _to(ab)).ravel()
        logits.append(out.detach())
        if train:
            target = torch.tensor(y[sl], dtype=torch.float32, device=device)
            target = target * (1 - label_smooth) + 0.5 * label_smooth
            loss = nn.functional.binary_cross_entropy_with_logits(
                out, target, pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
    lg = torch.cat(logits).cpu().numpy()
    return lg, (float(np.mean(losses)) if losses else float('nan'))


def fit_temperature(logits, y, grid=np.arange(0.30, 5.01, 0.05)):
    """Temperature that minimises the NLL of ``logits``."""
    best_T, best = 1.0, np.inf
    for T in grid:
        p = np.clip(1.0 / (1.0 + np.exp(-logits / T)), 1e-7, 1 - 1e-7)
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        if nll < best:
            best, best_T = nll, float(T)
    return best_T


def youden(prob, y, grid=np.arange(0.05, 0.96, 0.01)):
    """Youden-J optimal decision threshold."""
    best_t, best_j = 0.5, -np.inf
    for t in grid:
        pred = prob >= t
        tp = np.sum((pred == 1) & (y == 1))
        fn = np.sum((pred == 0) & (y == 1))
        tn = np.sum((pred == 0) & (y == 0))
        fp = np.sum((pred == 1) & (y == 0))
        j = tp / max(tp + fn, 1) - fp / max(fp + tn, 1)
        if j > best_j:
            best_t, best_j = float(t), float(j)
    return best_t, best_j
