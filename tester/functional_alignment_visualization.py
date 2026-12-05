# -*- coding: utf-8 -*-
"""Supervised brain-region LDA visualization used by cross-patient training."""
import json
import os

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import silhouette_score
import plotly.io as pio
import plotly.graph_objects as go

from dataset.seeg_windows import load_windows, select_patient, precompute_encoder_features
from utils.training import load_encoder


def _rgb(i):
    """Fixed palette used by the original figure so the look stays unchanged."""
    return f'rgb({(i*97)%255},{(i*53)%255},{(i*31)%255})'


def _scatter(coords, reg_labels):
    fig = go.Figure()
    for i, r in enumerate(np.unique(reg_labels)):
        sel = reg_labels == r
        fig.add_trace(go.Scatter3d(
            x=coords[sel, 0], y=coords[sel, 1], z=coords[sel, 2],
            mode='markers', name=str(r),
            marker=dict(size=4, color=_rgb(i), opacity=0.7)))
    return fig


def save_alignment_figure(npz_path, encoder_path, patient, out_dir, device,
                          session=None):
    """Save a 3D LDA view fitted with region labels.

    One marker per electrode contact: each contact's embedding is averaged over
    the windows of a single recording session, so the region structure is not
    smeared by window-to-window variability. ``session`` defaults to the first
    session name in sorted order, which keeps the figure reproducible.
    """
    d = load_windows(npz_path)
    if 'patient' in d:
        d = select_patient(d, patient)
    x, mask = d['x'].astype(np.float32), d['mask']
    regions = d['region'] if 'region' in d else d.get('regch')
    if regions is None:
        print(f'  [figure] {patient}: no region labels, skipping figure')
        return
    sessions = (np.array([str(s) for s in d['session']])
                if 'session' in d else None)
    if session is None and sessions is not None:
        session = sorted(set(sessions.tolist()))[0]
    keep = (np.ones(len(x), dtype=bool) if session is None
            else sessions == session)

    enc = load_encoder(encoder_path, device)
    z = precompute_encoder_features(enc, x, mask, device)
    del enc

    idx = np.where(keep)[0]
    pts, reg_labels = [], []
    for c in range(z.shape[1]):
        vals = [z[i, c] for i in idx if mask[i, c] > 0]
        if vals:
            pts.append(np.mean(vals, axis=0))
            reg_labels.append(str(regions[idx[0], c]))
    pts = np.stack(pts)
    reg_labels = np.array(reg_labels)
    print(f'  [figure] {patient}: session={session}  contacts={len(pts)}  '
          f'brain regions={len(np.unique(reg_labels))}')

    unique_regs = np.unique(reg_labels)
    n_comp = min(3, len(unique_regs) - 1)
    if n_comp >= 1:
        lda = LinearDiscriminantAnalysis(n_components=n_comp)
        coords = lda.fit_transform(pts, reg_labels)
        if coords.shape[1] < 3:
            pad = np.zeros((coords.shape[0], 3 - coords.shape[1]))
            coords = np.concatenate([coords, pad], axis=1)
    else:
        coords = np.zeros((len(pts), 3))
    os.makedirs(out_dir, exist_ok=True)
    sil = (float(silhouette_score(coords, reg_labels))
           if len(unique_regs) > 1 and len(pts) > len(unique_regs)
           else float('nan'))
    fig = _scatter(coords, reg_labels)
    fig.update_layout(
        title=f'Brain-Region Functional Alignment — {patient} '
              f'(supervised 3D LDA)',
        scene=dict(xaxis_title='LDA 1', yaxis_title='LDA 2',
                   zaxis_title='LDA 3'))
    stem = os.path.join(out_dir, f'embedding_{patient}_lda_3d')
    pio.write_html(fig, stem + '.html')
    with open(stem + '.json', 'w') as f:
        json.dump({
            'coords': coords.tolist(),
            'region': reg_labels.tolist(),
            'patient': patient, 'session': session,
            'silhouette': sil,
            'method': 'Supervised Linear Discriminant Analysis (3D, '
                      'per-contact mean)',
            'title': f'Brain-Region Functional Alignment — {patient}',
        }, f, indent=2)
    print(f'  [figure] saved 3D LDA: {stem}.html')
    return stem + '.html'
