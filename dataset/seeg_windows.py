# -*- coding: utf-8 -*-
"""Shared data utilities: npz IO, normalisation, contact selection, adjacency."""
import numpy as np
import torch

REGIONS = ['Central', 'Frontal', 'Insula', 'Medial', 'Occipital', 'Parietal', 'Temporal']
MAX_CHANNELS = 64
REGION_TO_IDX = {r: i for i, r in enumerate(REGIONS)}


def normalize_signal(x, mask):
    """Per-contact z-score over time; padded contacts are zeroed."""
    x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)
    x[mask == 0] = 0.0
    return x


def select_top_electrodes(elec_data, max_channels=MAX_CHANNELS):
    """Keep the contacts with the largest mean across-segment std.

    The same rule is used at training time, so the contact order of a session is
    deterministic and reproducible.
    """
    scores = sorted(
        ((e, np.nanmean(np.std(np.asarray(a, dtype=np.float32), axis=1)))
         for e, a in elec_data.items()),
        key=lambda x: x[1], reverse=True,
    )
    return [e for e, _ in scores[:max_channels]]


def build_struct_adj(elec_names, elec_to_region, num_channels=MAX_CHANNELS):
    """1 for contact pairs inside the same anatomical region, else 0 (no self loops)."""
    n = len(elec_names)
    region_ids = [elec_to_region.get(e) for e in elec_names]
    adj = np.zeros((num_channels, num_channels), dtype=np.float32)
    for i in range(n):
        if region_ids[i] is None:
            continue
        for j in range(n):
            if i != j and region_ids[j] is not None and region_ids[i] == region_ids[j]:
                adj[i, j] = 1.0
    return adj


def load_windows(path):
    """Read a window npz and return a dict of numpy arrays.

    ``allow_pickle=True`` because the shipped npz stores string fields
    (``region``, ``patient``, ``session``) as object arrays.
    """
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def select_patient(d, pid):
    """Return a single-patient view of a multi-patient window npz.

    Multi-patient files carry a string ``patient`` array and store the region
    per contact as names (``region``) instead of integer codes (``regch``);
    both are normalised here so the evaluation scripts see one patient in the
    same layout as a single-patient export.
    """
    if 'patient' in d:
        pids = [str(p) for p in d['patient']]
        keep = np.array([p == pid for p in pids])
        if not keep.any():
            raise SystemExit(
                f'patient {pid} is not in this npz; available: {sorted(set(pids))}')
        d = {k: v[keep] for k, v in d.items()}
    if 'regch' not in d and 'region' in d:
        rc = np.full(d['region'].shape, -1, dtype=np.int8)
        for i in range(rc.shape[0]):
            for c in range(rc.shape[1]):
                idx = REGION_TO_IDX.get(str(d['region'][i, c]))
                if idx is not None:
                    rc[i, c] = idx
        d['regch'] = rc
    if 'chan_names' not in d:
        n, c = d['x'].shape[:2]
        names = np.array([f'C{j:02d}' for j in range(c)], dtype=object)
        d['chan_names'] = np.tile(names, (n, 1))
    return d


def precompute_encoder_features(encoder, x, mask, device, batch_size=64,
                                normalize=True):
    """Run the frozen functional alignment encoder over (window, contact) segments.

    x    : (N, C, T) float array
    mask : (N, C)
    returns z: (N, C, embedding_dim)

    ``normalize=True`` z-scores every contact before encoding and encodes the
    padded contacts too. ``normalize=False`` reproduces the reference inference
    path: the raw segment is fed to the encoder and only valid contacts are
    written, so padded contacts stay exactly zero.
    """
    encoder.eval()
    dim = encoder.encoder.fc[-1].out_features

    if normalize:
        outs = []
        with torch.no_grad():
            for i in range(0, len(x), batch_size):
                xb = np.stack([normalize_signal(x[j], mask[j])
                               for j in range(i, min(i + batch_size, len(x)))])
                xt = torch.tensor(xb, dtype=torch.float32, device=device)
                B, C, T = xt.shape
                z = encoder(xt.reshape(B * C, 1, T))
                outs.append(z.reshape(B, C, -1).cpu().numpy())
        return np.concatenate(outs, axis=0)

    N, C = x.shape[:2]
    z_all = np.zeros((N, C, dim), dtype=np.float32)
    valid = [(i, c) for i in range(N) for c in range(C) if mask[i, c] > 0]
    with torch.no_grad():
        for i in range(0, len(valid), batch_size):
            chunk = valid[i:i + batch_size]
            seg = np.stack([x[wi, ci] for wi, ci in chunk])[:, None, :]
            h = encoder(torch.tensor(seg, dtype=torch.float32, device=device))
            h = h.cpu().numpy()
            for j, (wi, ci) in enumerate(chunk):
                z_all[wi, ci] = h[j]
    return z_all


def session_label(name):
    """Map a session name to 0 (interictal) / 1 (ictal)."""
    name = str(name).upper()
    if 'INTERICTAL' in name:
        return 0
    if 'ICTAL' in name:
        return 1
    return None


def patients_in(path):
    """Patient IDs stored in an npz, or ``None`` for single-patient files."""
    d = load_windows(path)
    if 'patient' not in d:
        sessions = d.get('session')
        if sessions is None or not len(sessions):
            return None
        prefixes = {str(s).split('_', 1)[0] for s in sessions}
        return sorted(prefixes)
    return sorted({str(p) for p in d['patient']})


class MissingInput(SystemExit):
    """Raised when a required file is absent.

    Carries the configuration key so ``main.py`` can tell the user exactly
    which line of ``config.py`` to edit instead of only printing a path.
    """

    def __init__(self, label, path, config_key, fix):
        self.label = label
        self.path = str(path)
        self.config_key = config_key
        self.fix = fix
        super().__init__(f'missing {label}: {path}')


def require_input(label, path, config_key, fix):
    """Fail with an actionable message when ``path`` does not exist."""
    import os
    if os.path.exists(str(path)):
        return str(path)
    raise MissingInput(label, path, config_key, fix)
