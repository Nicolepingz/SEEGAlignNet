# -*- coding: utf-8 -*-
"""Three-patient cross-patient training, supervised 3D LDA, and detection.

Use ``python main.py --mode train_cross_patient``. Each patient is held out
once. Existing encoders are reused. Weights go to checkpoint-root; figures,
per-patient predictions and cross_patient_metrics.json go to result-root.

Inner split: sessions are grouped into five folds whenever at least five
sessions are available. Single-class validation folds are kept (their AUC is
logged as ``nan``); only fewer than five sessions triggers window-level
``StratifiedKFold``. Detectors are selected by validation accuracy, trained for
the full budget, and their fold logits are averaged before the sigmoid. The
decision threshold is fitted on development-patient OOF probabilities, so the
threshold and the test probabilities share one scale.
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score)

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)

from utils.training import (youden, run_epoch, load_encoder)  # noqa: E402
from tester.functional_alignment_visualization import save_alignment_figure
import config
from dataset.seeg_windows import (load_windows,                          # noqa: E402
                            precompute_encoder_features, REGIONS)
from models import DualViewGraphAttentionClassifier, SupConNetMultiSubject  # noqa: E402
from trainer.brain_region_functional_alignment import (                    # noqa: E402
    build_segments, SubjectRegionBalancedBatchSampler,
    augment_timeseries_light, cross_patient_supcon_loss,
    class_conditional_patient_alignment_loss,
    intra_class_variance_loss,
)

# ---- hyper-parameters of the functional alignment objective -----------------
EMBEDDING_DIM = 32
PROJ_DIM = 32
DROPOUT = 0.30
IN_CHANNELS = 1
REGIONS_PER_BATCH = 7
SAMPLES_PER_REGION = 64
PATIENTS_PER_BATCH = 8
W_CROSS_PATIENT_POS = 2.0
W_SAME_SAMPLE_POS = 1.0
W_SAME_PATIENT_REGION_POS = 0.25
W_HARD_NEG = 1.25
LAMBDA_REGION_CE = 0.5
REGION_CE_LABEL_SMOOTHING = 0.05
LAMBDA_ALIGN = 0.05
LAMBDA_VAR = 0.02


# ---------------------------------------------------------------------------
# Step 1 — functional alignment (one encoder per held-out patient)
# ---------------------------------------------------------------------------

def train_alignment_one_round(npz_path, held_out_patient, epochs, lr, out_path, device, seed=42):
    """Train Brain-Region Functional Alignment on all patients except one."""
    rng = np.random.default_rng(seed)
    d = load_windows(npz_path)
    x, region, subject = build_segments(d)

    mask = np.array([str(s) != held_out_patient for s in subject])
    x, region, subject = x[mask], region[mask], subject[mask]
    if len(x) < 32:
        raise RuntimeError(f'not enough segments for {held_out_patient}: {len(x)}')

    model = SupConNetMultiSubject(embedding_dim=EMBEDDING_DIM, proj_dim=PROJ_DIM,
                                  dropout=DROPOUT, in_channels=IN_CHANNELS).to(device)
    model.region_head = nn.Linear(EMBEDDING_DIM, len(REGIONS)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sampler = SubjectRegionBalancedBatchSampler(
        region, subject,
        regions_per_batch=min(REGIONS_PER_BATCH, len(np.unique(region))),
        samples_per_region=SAMPLES_PER_REGION,
        patients_per_batch=min(PATIENTS_PER_BATCH, len(np.unique(subject))),
        seed=seed)

    subj_to_id = {s: i for i, s in enumerate(np.unique(subject))}
    subj_ids = np.array([subj_to_id[s] for s in subject])

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        nb = 0
        for idx in sampler:
            idx = np.asarray(idx)
            v1 = torch.tensor(np.stack([augment_timeseries_light(x[i], rng=rng)
                                         for i in idx]),
                              dtype=torch.float32, device=device).unsqueeze(1)
            v2 = torch.tensor(np.stack([augment_timeseries_light(x[i], rng=rng)
                                         for i in idx]),
                              dtype=torch.float32, device=device).unsqueeze(1)
            yr = torch.tensor(region[idx], dtype=torch.long, device=device)
            ys = torch.tensor(subj_ids[idx], dtype=torch.long, device=device)

            z1_out = model(v1)
            z2_out = model(v2)
            h1 = z1_out[0] if isinstance(z1_out, (tuple, list)) else z1_out
            h2 = z2_out[0] if isinstance(z2_out, (tuple, list)) else z2_out
            z1 = F.normalize(model.proj(h1), p=2, dim=1)
            z2 = F.normalize(model.proj(h2), p=2, dim=1)

            loss_sup = cross_patient_supcon_loss(
                z1, z2, yr, ys,
                w_cross_patient_pos=W_CROSS_PATIENT_POS,
                w_same_sample_pos=W_SAME_SAMPLE_POS,
                w_same_patient_region_pos=W_SAME_PATIENT_REGION_POS,
                w_hard_neg=W_HARD_NEG)

            # region CE with label smoothing
            logits_r1 = model.region_head(h1)
            logits_r2 = model.region_head(h2)
            sm = REGION_CE_LABEL_SMOOTHING
            n_cls = logits_r1.shape[1]
            yr_smooth = F.one_hot(yr, n_cls).float() * (1 - sm) + sm / n_cls
            loss_reg = (-(yr_smooth * F.log_softmax(logits_r1, dim=1)).sum(1).mean()
                        - (yr_smooth * F.log_softmax(logits_r2, dim=1)).sum(1).mean()) * 0.5

            loss_align = class_conditional_patient_alignment_loss(
                torch.cat([h1, h2], dim=0), torch.cat([yr, yr], dim=0),
                torch.cat([ys, ys], dim=0))
            loss_var = intra_class_variance_loss(z1, yr)
            total = (loss_sup + LAMBDA_REGION_CE * loss_reg
                     + LAMBDA_ALIGN * loss_align + LAMBDA_VAR * loss_var)

            opt.zero_grad()
            total.backward()
            opt.step()
            total_loss += total.item()
            nb += 1

        if ep % max(1, epochs // 10) == 0 or ep == epochs:
            print(f'  [align] {held_out_patient} epoch {ep}/{epochs} '
                  f'loss={total_loss / max(nb, 1):.3f}')

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'encoder_config': {'embedding_dim': EMBEDDING_DIM, 'proj_dim': PROJ_DIM,
                           'dropout': DROPOUT, 'in_channels': IN_CHANNELS},
    }, out_path)
    print(f'  [align] saved {out_path}')
    model.eval()
    return out_path, model


# ---------------------------------------------------------------------------
# Step 3 — detection LOPO (outer = held-out patient, inner = session-grouped folds)
# ---------------------------------------------------------------------------

def train_detection_one_round(npz_path, held_out_patient, encoder,
                              epochs, lr, ckpt_dir, predict_dir, device, seed=42):
    """Train detector on development patients; hold out one outer patient.

    encoder    → frozen Brain-Region Functional Alignment model (in memory)
    ckpt_dir   → best_model.pt per fold
    predict_dir → outer_test_predictions.npz per patient
    """
    from sklearn.metrics import precision_score

    d_all = load_windows(npz_path)
    all_pids = sorted({str(p) for p in d_all['patient']})
    dev_pids = [p for p in all_pids if p != held_out_patient]

    def _subset(keep_pids):
        idx = [i for i in range(len(d_all['x']))
               if str(d_all['patient'][i]) in keep_pids]
        return {k: np.array([d_all[k][i] for i in idx]) for k in d_all.keys()}

    d_dev = _subset(dev_pids)
    d_test = _subset([held_out_patient])

    print(f'  [detection] hold-out {held_out_patient}: '
          f'dev={len(d_dev["x"])} windows ({dev_pids}), '
          f'test={len(d_test["x"])} windows')

    # Reference inference path: the frozen encoder consumes the raw segment,
    # and padded contacts keep z = 0. This must stay in sync with the protocol
    # reproduced from the research notebook.
    z_dev = precompute_encoder_features(encoder, d_dev['x'].astype(np.float32),
                                        d_dev['mask'], device, normalize=False)
    z_test = precompute_encoder_features(encoder, d_test['x'].astype(np.float32),
                                         d_test['mask'], device, normalize=False)

    x_dev = d_dev['x'].astype(np.float32)
    mask_dev = d_dev['mask']
    adj_dev = d_dev['adj'].astype(np.float32)
    y_dev = d_dev['label'].astype(int)
    sess_dev = np.array([str(s) for s in d_dev['session']])

    x_test = d_test['x'].astype(np.float32)
    mask_test = d_test['mask']
    adj_test = d_test['adj'].astype(np.float32)
    y_test = d_test['label'].astype(int)

    # Inner CV: five session-grouped folds when at least five sessions exist.
    # Single-class validation folds are kept (as in the reference protocol);
    # only too few sessions triggers a window-level StratifiedKFold.
    uniq_sess = sorted(np.unique(sess_dev).tolist())
    cv_folds = []
    if len(uniq_sess) >= 5:
        rng_cv = np.random.default_rng(seed)
        sess_arr = np.array(uniq_sess, dtype=object)
        rng_cv.shuffle(sess_arr)
        for chunk in np.array_split(sess_arr, 5):
            if not len(chunk):
                continue
            held = set(chunk.tolist())
            va = np.array([s in held for s in sess_dev])
            tr = ~va
            if va.sum() and tr.sum():
                cv_folds.append((tr, va, 'session'))

    if not cv_folds:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        pos_folds = list(skf.split(np.zeros(len(x_dev)), y_dev))
        cv_folds = [(np.isin(np.arange(len(x_dev)), tr),
                     np.isin(np.arange(len(x_dev)), va),
                     'window')
                    for tr, va in pos_folds]

    fold_preds_test = []
    oof_prob_dev, oof_y_dev = [], []
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(predict_dir, exist_ok=True)

    print(f'    inner CV: 5-fold ({cv_folds[0][2]} split, {len(cv_folds)} usable folds)')

    for fi, (tr_m, va_m, split_kind) in enumerate(cv_folds, 1):
        if len(np.unique(y_dev[tr_m])) < 2:
            print(f'    fold {fi}: skipped (single-class training set)')
            continue

        fold_dir = os.path.join(ckpt_dir, f'fold_{fi}')
        os.makedirs(fold_dir, exist_ok=True)

        model = DualViewGraphAttentionClassifier().to(device)
        neg = int((y_dev[tr_m] == 0).sum())
        pos = int((y_dev[tr_m] == 1).sum())
        pw = torch.tensor([np.sqrt(neg / max(pos, 1))], device=device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)

        best_acc, best_sd, best_val_logits = -1.0, None, None
        best_ep = 0
        print(f'    fold {fi}/{len(cv_folds)} ({split_kind}): '
              f'train={tr_m.sum()} val={va_m.sum()}  '
              f'pos_weight={pw.item():.3f}', flush=True)
        for ep in range(1, epochs + 1):
            tr_logits, tr_loss = run_epoch(
                model, x_dev[tr_m], mask_dev[tr_m],
                adj_dev[tr_m], z_dev[tr_m], y_dev[tr_m],
                device, opt=opt, pos_weight=pw)
            tr_acc = float(((tr_logits >= 0) == y_dev[tr_m]).mean())
            val_logits, _ = run_epoch(
                model, x_dev[va_m], mask_dev[va_m],
                adj_dev[va_m], z_dev[va_m], y_dev[va_m], device)
            val_acc = float(((val_logits >= 0) == y_dev[va_m]).mean())
            if len(np.unique(y_dev[va_m])) > 1:
                val_auc = float(roc_auc_score(y_dev[va_m], val_logits))
            else:
                val_auc = float('nan')

            if val_acc > best_acc:
                best_acc, best_ep = val_acc, ep
                best_sd = {k: v.clone() for k, v in model.state_dict().items()}
                best_val_logits = val_logits

            print(f'      fold {fi} ep {ep:3d}/{epochs}  loss={tr_loss:.4f}  '
                  f'train_acc={tr_acc:.3f}  val_acc={val_acc:.3f}  '
                  f'val_auc={val_auc:.3f}  best={best_acc:.3f}',
                  flush=True)

        if best_sd is None:
            print(f'    fold {fi}: no valid fold, skipping')
            continue

        torch.save({'model_state_dict': best_sd},
                   os.path.join(fold_dir, 'best_model.pt'))
        print(f'    fold {fi}: saved best_model.pt (val acc={best_acc:.3f}, epoch {best_ep})')

        model.load_state_dict(best_sd, strict=True)
        model.eval()
        test_logits, _ = run_epoch(model, x_test, mask_test, adj_test, z_test, y_test, device)
        fold_preds_test.append(test_logits)
        oof_prob_dev.append(1.0 / (1.0 + np.exp(-best_val_logits)))
        oof_y_dev.append(y_dev[va_m])

    if not fold_preds_test:
        raise RuntimeError(f'no valid folds for {held_out_patient}')

    # Fold-averaged logits, then sigmoid: the threshold below is fitted on
    # development OOF probabilities of the same form, so both share one scale.
    mean_logits = np.mean(fold_preds_test, axis=0)
    prob_mean = 1.0 / (1.0 + np.exp(-mean_logits))

    # Decision threshold: Youden-J on development-patient OOF probabilities.
    if oof_prob_dev:
        oof_prob = np.concatenate(oof_prob_dev)
        oof_y = np.concatenate(oof_y_dev)
        if len(oof_prob) >= 4 and len(np.unique(oof_y)) > 1:
            threshold, _ = youden(oof_prob, oof_y)
        else:
            threshold = 0.5
    else:
        threshold = 0.5

    pred = (prob_mean >= threshold).astype(int)
    acc = accuracy_score(y_test, pred)
    try:
        auc = roc_auc_score(y_test, prob_mean)
    except ValueError:
        auc = float('nan')
    sen = pred[y_test == 1].mean() if (y_test == 1).any() else 0.0
    spe = 1 - pred[y_test == 0].mean() if (y_test == 0).any() else 0.0
    f1 = f1_score(y_test, pred, zero_division=0)
    pre = precision_score(y_test, pred, zero_division=0)

    print(f'  [detection] {held_out_patient}: acc={acc:.4f} sen={sen:.4f} '
          f'spe={spe:.4f} pre={pre:.4f} f1={f1:.4f} auc={auc:.4f} thr={threshold:.4f}')

    np.savez(os.path.join(predict_dir, 'outer_test_predictions.npz'),
             label=y_test, prob=prob_mean, prob_mean=prob_mean,
             threshold=threshold, pred=pred,
             sessions=np.array([str(s) for s in d_test['session']]))

    return {
        'patient': held_out_patient, 'n': int(len(y_test)),
        'accuracy': round(float(acc), 4), 'sensitivity': round(float(sen), 4),
        'specificity': round(float(spe), 4), 'precision': round(float(pre), 4),
        'f1': round(float(f1), 4), 'auc': round(float(auc), 4),
        'threshold': round(float(threshold), 4),
    }


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description='Three-patient end-to-end pipeline')
    ap.add_argument('--data', default=os.path.join(
        PKG, 'data', 'hup163_hup164_hup133_small_train.npz'))
    ap.add_argument('--checkpoint-root', default=str(config.CHECKPOINT_DIR / 'cross_patient'))
    ap.add_argument('--result-root', default=str(config.RESULTS_DIR / 'cross_patient'))
    ap.add_argument('--patients', default=config.CROSS_PATIENTS)
    ap.add_argument('--epochs-alignment', type=int, default=config.CROSS_PATIENT_ALIGNMENT_EPOCHS)
    ap.add_argument('--epochs-detection', type=int, default=config.CROSS_PATIENT_DETECTION_EPOCHS)
    ap.add_argument('--visualization-patient', default='hup164')
    ap.add_argument('--visualization-session', default=None,
                    help='session used by the LDA figure (default: first in '
                         'sorted order, so the plot is per-contact and readable)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(a.device)
    patients = sorted(p.strip() for p in a.patients.split(',') if p.strip())

    # weights → checkpoint root; figures + metrics → result root
    ckpt_root = a.checkpoint_root
    align_dir = os.path.join(ckpt_root, 'functional_alignment')
    detect_ckpt_dir = os.path.join(ckpt_root, 'seizure_detection')

    result_root = a.result_root
    fig_dir = os.path.join(result_root, 'figures', 'functional_alignment')
    detect_predict_dir = os.path.join(result_root, 'seizure_detection')

    os.makedirs(align_dir, exist_ok=True)
    os.makedirs(detect_ckpt_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(detect_predict_dir, exist_ok=True)

    print('=' * 66)
    print('3-PATIENT END-TO-END PIPELINE')
    print(f'patients      : {patients}')
    print(f'data          : {a.data}')
    print(f'checkpoint root : {ckpt_root}')
    print(f'result root     : {result_root}')
    print(f'device        : {a.device}')
    print(f'epochs        : alignment={a.epochs_alignment}  detection={a.epochs_detection}')
    print('=' * 66)

    # Per outer fold: alignment → detection. Keeping this order identical to the
    # reference implementation keeps the global RNG stream comparable.
    t0 = time.time()
    encoders = {}
    enc_paths = {}
    metrics = []
    for k, pid in enumerate(patients, 1):
        enc_path = os.path.join(align_dir, f'{pid}_retrained.pt')
        enc_paths[pid] = enc_path
        print(f'\n--- Step 1: train alignment encoder for held-out {pid} ---')
        if os.path.exists(enc_path):
            print(f'[skip] encoder exists: {enc_path}')
            encoders[pid] = load_encoder(enc_path, device)
        else:
            _, encoders[pid] = train_alignment_one_round(
                a.data, pid, a.epochs_alignment, 3e-4, enc_path, device, a.seed + k)

        print(f'\n--- Step 2: train detection for held-out {pid} ---')
        metrics.append(train_detection_one_round(
            a.data, pid, encoders[pid],
            a.epochs_detection, 3e-4,
            os.path.join(detect_ckpt_dir, pid),
            os.path.join(detect_predict_dir, pid),
            device, a.seed))
    print(f'\n[training] done in {time.time() - t0:.1f}s')

    # Step 3 — supervised 2D/3D LDA, after training so it cannot perturb the RNG
    print(f'\n--- Step 3: supervised LDA figure for {a.visualization_patient} ---')
    fig_html = save_alignment_figure(
        a.data, enc_paths[a.visualization_patient],
        a.visualization_patient, fig_dir, device,
        session=a.visualization_session)

    # Step 4 — aggregate
    keys = ['accuracy', 'sensitivity', 'specificity', 'precision', 'f1', 'auc']
    mean = {k: round(float(np.mean([m[k] for m in metrics])), 4) for k in keys}
    std = {k: round(float(np.std([m[k] for m in metrics], ddof=1)), 4) for k in keys}
    summary = {'per_patient': metrics, 'mean': mean, 'std': std}
    summary_path = os.path.join(result_root, 'cross_patient_metrics.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n' + '=' * 66)
    print('THREE-PATIENT CROSS-PATIENT SEIZURE DETECTION RESULTS')
    print('=' * 66)
    header = f'{"patient":<10}{"n":>5}{"acc":>8}{"sen":>8}{"spe":>8}' \
             f'{"pre":>8}{"f1":>8}{"auc":>8}{"thr":>8}'
    print(header)
    print('-' * len(header))
    for m in metrics:
        print(f'{m["patient"]:<10}{m["n"]:>5}{m["accuracy"]:>8.4f}'
              f'{m["sensitivity"]:>8.4f}{m["specificity"]:>8.4f}'
              f'{m["precision"]:>8.4f}{m["f1"]:>8.4f}'
              f'{m["auc"]:>8.4f}{m["threshold"]:>8.4f}')
    print('-' * len(header))
    print(f'{"mean":<10}{"":>5}', end='')
    for k in keys:
        print(f'{mean[k]:>8.4f}', end='')
    print()
    print(f'{"±SD":<10}{"":>5}', end='')
    for k in keys:
        print(f'{std[k]:>8.4f}', end='')
    print()
    print('=' * 66)
    print(f'summary JSON         : {summary_path}')
    print(f'3D supervised LDA HTML   : {fig_html}')
    print(f'alignment encoders   : {align_dir}')
    print(f'detection checkpoints: {detect_ckpt_dir}')
    print('=' * 66)

