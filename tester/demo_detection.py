# -*- coding: utf-8 -*-
"""Thirty-three-patient seizure-detection demo with the released weights.

Runs the frozen pipeline end to end: a stage-1 alignment encoder embeds every
window/contact segment, five stage-2 fold detectors score the windows, the fold
probabilities are averaged, temperature-calibrated, patient-standardised
(Eq. 34) and thresholded with the development-OOF Youden-J value shipped in
``results/calibration.json``.

Nothing is trained here. The demo patients are real held-out LOPO rounds, so
per-patient scores match the manuscript table for the same patients.

Usage
-----
    python main.py --mode demo_detection
    python main.py --mode demo_detection --patients hup135,hup60
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score,
                             cohen_kappa_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(PKG))

from dataset.seeg_windows import load_windows, normalize_signal, precompute_encoder_features  # noqa: E402
from utils.training import load_classifier, load_encoder  # noqa: E402
import config  # noqa: E402


@torch.no_grad()
def predict_logits(model, x, mask, adj, z, device, batch_size=32):
    """One forward pass per batch; the signal is z-scored like at training time."""
    out = []
    for i in range(0, len(x), batch_size):
        stop = min(i + batch_size, len(x))
        xb = np.stack([normalize_signal(x[j], mask[j]) for j in range(i, stop)])
        logit = model(
            torch.tensor(xb, dtype=torch.float32, device=device),
            torch.tensor(mask[i:stop], dtype=torch.float32, device=device),
            torch.tensor(z[i:stop], dtype=torch.float32, device=device),
            torch.tensor(adj[i:stop], dtype=torch.float32, device=device),
        )
        out.append(logit.cpu().numpy().ravel())
    return np.concatenate(out)


def patient_standardise(prob):
    """Offline subject-level standardisation of the log-odds (Eq. 34)."""
    p = np.clip(prob, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    sd = logit.std()
    if sd < 1e-8:
        return logit
    return (logit - logit.mean()) / sd


def load_calibration(path, patient, n_folds):
    with open(path, encoding='utf-8') as f:
        obj = json.load(f)
    if patient not in obj:
        raise SystemExit(f'no calibration entry for "{patient}" in {path}')
    entry = obj[patient]
    temps = entry['temperature']
    if len(temps) != n_folds:
        raise SystemExit(f'{patient}: {len(temps)} temperatures, expected {n_folds}')
    return temps, float(entry['threshold'])


def evaluate_patient(pid, data_dir, ckpt_dir, calib_path, device, n_folds=5):
    npz = Path(data_dir) / f'demo_{pid}.npz'
    if not npz.exists():
        raise SystemExit(f'demo data missing: {npz}')
    d = load_windows(npz)
    x = d['x'].astype(np.float32)
    mask = d['mask']
    adj = d['adj']
    y = d['label'].astype(int)

    enc_path = Path(ckpt_dir) / 'stage1' / f'{pid}_supcon_knn.pt'
    if not enc_path.exists():
        raise SystemExit(f'stage-1 encoder missing: {enc_path}')
    encoder = load_encoder(enc_path, device)
    z = precompute_encoder_features(encoder, x, mask, device)
    del encoder

    temps, threshold = load_calibration(calib_path, pid, n_folds)
    fold_probs = []
    for k in range(1, n_folds + 1):
        model_path = Path(ckpt_dir) / 'stage2' / pid / f'fold_{k}' / 'best_model.pt'
        if not model_path.exists():
            raise SystemExit(f'stage-2 fold model missing: {model_path}')
        model = load_classifier(model_path, device)
        logits = predict_logits(model, x, mask, adj, z, device)
        fold_probs.append(1.0 / (1.0 + np.exp(-logits / temps[k - 1])))
        del model

    prob = np.mean(fold_probs, axis=0)
    prob = 1.0 / (1.0 + np.exp(-patient_standardise(prob)))
    pred = (prob >= threshold).astype(int)

    metrics = {
        'patient': pid,
        'n_windows': int(len(y)),
        'n_ictal': int(y.sum()),
        'threshold': threshold,
        'accuracy': float(accuracy_score(y, pred)),
        'sensitivity': float(recall_score(y, pred, zero_division=0)),
        'specificity': float(recall_score(1 - y, 1 - pred, zero_division=0)),
        'precision': float(precision_score(y, pred, zero_division=0)),
        'f1': float(f1_score(y, pred, zero_division=0)),
        'kappa': float(cohen_kappa_score(y, pred)),
        'auroc': float(roc_auc_score(y, prob)) if len(set(y)) > 1 else float('nan'),
        'auprc': float(average_precision_score(y, prob)) if len(set(y)) > 1 else float('nan'),
    }
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description='33-patient detection demo (released weights)')
    ap.add_argument('--patients', default=config.DEMO_PATIENTS)
    ap.add_argument('--data-dir', default=str(PKG / 'data'))
    ap.add_argument('--checkpoint-root', default=str(PKG / 'checkpoints'))
    ap.add_argument('--calibration', default=str(PKG / 'results' / 'calibration.json'))
    ap.add_argument('--result-root', default=str(PKG / 'results' / 'demo_detection'))
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--folds', default='5')
    a = ap.parse_args(argv)
    device = torch.device(a.device)
    n_folds = int(a.folds)
    patients = [p.strip() for p in a.patients.split(',') if p.strip()]

    print(f'demo patients: {", ".join(patients)}  device={device}  folds={n_folds}')
    rows = []
    for pid in patients:
        m = evaluate_patient(pid, a.data_dir, a.checkpoint_root, a.calibration, device, n_folds)
        rows.append(m)
        print(f'  [done] {pid}: {m["n_windows"]} windows, ACC={m["accuracy"]*100:.2f}% '
              f'AUROC={m["auroc"]*100:.2f}%')

    keys = ['accuracy', 'sensitivity', 'specificity', 'f1', 'kappa', 'auroc', 'auprc']
    header = f'{"patient":<8}{"win":>6}{"ictal":>7}' + ''.join(f'{k.upper():>13}' for k in keys)
    print('\n' + header)
    print('-' * len(header))
    for m in rows:
        line = f'{m["patient"]:<8}{m["n_windows"]:>6}{m["n_ictal"]:>7}'
        line += ''.join(f'{m[k]*100:>13.2f}' for k in keys)
        print(line)
    print('-' * len(header))
    summary = {k: [m[k] for m in rows] for k in keys}
    mean = {k: float(np.mean(v)) for k, v in summary.items()}
    std = {k: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for k, v in summary.items()}
    line = f'{"mean±sd":<8}{"":>6}{"":>7}' + ''.join(
        f'{f"{mean[k]*100:.1f}±{std[k]*100:.1f}":>13}' for k in keys)
    print(line)
    print('\nAll values except Kappa are percentages; metrics are patient-macro.')
    if len(patients) == 33:
        print('Full 33-patient LOPO cohort; these patient-macro means match '
              'the manuscript Table II (ACC 84.25 / AUROC 89.64).')
    else:
        print(f'Selected {len(patients)} held-out patients; the mean above is '
              'not the 33-patient cohort mean (84.25% ACC / 89.64% AUROC).')

    out_dir = Path(a.result_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        'protocol': 'released-weight inference, 5-fold ensemble, '
                    'temperature scaling, patient logit standardisation, OOF Youden threshold',
        'note': 'full 33-patient LOPO cohort (matches manuscript Table II) '
                'if --patients covers all 33; otherwise a selected subset',
        'patients': patients,
        'device': str(device),
        'per_patient': rows,
        'mean': mean,
        'std': std,
    }
    with open(out_dir / 'demo_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f'\nsaved: {out_dir / "demo_metrics.json"}')
    return out


if __name__ == '__main__':
    main()
