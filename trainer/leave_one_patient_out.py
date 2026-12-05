# -*- coding: utf-8 -*-
"""End-to-end leave-one-patient-out training of the reported pipeline.

This scheduler implements the full-cohort training path; it is not evidence
that the archived numbers have been regenerated. It expects the cache built by
:mod:`trainer.preprocess`:
``data/preprocessed_cache/all_preprocessed_fs500_win10s.pkl``.

Functional alignment (one round per patient)
    Each round holds one patient out and splits the remaining 32 development
    patients into 25 training / 7 validation patients with the paper protocol
    (patient-disjoint, region-stratified, seed 42), then trains the full
    brain-region alignment objective on the 25. Model selection uses the region
    k-NN balanced accuracy on the 7 validation patients. One encoder per round:
        <checkpoint-root>/functional_alignment/<patient>_supcon_knn.pt
    Summary: <result-root>/functional_alignment/functional_alignment_summary.json

Seizure detection (one round per patient x 5 inner patient-grouped folds)
    The held-out patient is the outer test set. Inside the remaining 32
    development patients, ``StratifiedGroupKFold(5, shuffle, seed 42)`` is
    grouped by **patient** and stratified by label, so no inner fold ever
    validates on a patient it trained on. Each fold records its temperature
    (NLL). The decision threshold is fitted on the development patients'
    out-of-fold probabilities only; the held-out patient's labels never enter
    threshold selection. Five checkpoints per patient:
        <checkpoint-root>/seizure_detection/<patient>/fold_<k>/best_model.pt
    Metrics/predictions: <result-root>/seizure_detection/

Usage
-----
    python main.py --mode train_leave_one_patient_out
    python main.py --mode train_leave_one_patient_out --epochs-alignment 50 --epochs-detection 100

Memory: the cache is loaded once and kept as float16; expect roughly 6 GB RSS
for the full 33-patient cohort.
"""
import os
import sys
import json
import time
import pickle
import argparse
import config
from utils.training import load_encoder, fit_temperature, youden

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import LabelEncoder

# Encoder model selection (paper protocol): patient-macro k-NN balanced accuracy
# evaluated every 5 epochs, smoothed with an EMA, with patience-10 early stop.
KNN_EVAL_EVERY = 5
EMA_ALPHA = 0.6
KNN_PATIENCE = 10
KNN_REF_PER_SUBJECT_REGION = 40

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)

from models import DualViewGraphAttentionClassifier, SupConNetMultiSubject  # noqa: E402
from dataset.seeg_windows import (select_top_electrodes, build_struct_adj,   # noqa: E402
                      normalize_signal, session_label, REGIONS,
                      MAX_CHANNELS, precompute_encoder_features)
from trainer import brain_region_functional_alignment as alignment_training         # noqa: E402

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ---------------------------------------------------------------- cache utils
def load_cache(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def list_patients(cache):
    return [p for p, sess in cache.items() if len(sess) > 0]


def collect_alignment_segments(cache, patients):
    """(M, T) segments with region / subject labels, patient-major."""
    xs, regs, subs = [], [], []
    for pid in patients:
        for sess in cache[pid].values():
            for region, elecs in sess.items():
                if region not in REGIONS:
                    continue
                for arr in elecs.values():
                    if arr.shape[0] == 0:
                        continue
                    xs.append(arr.astype(np.float32))
                    regs.append(np.full(arr.shape[0], REGIONS.index(region), np.int64))
                    subs.append(np.full(arr.shape[0], patients.index(pid), np.int64))
    if not xs:
        return (np.empty((0, 0), np.float32), np.empty(0, np.int64),
                np.empty(0, np.int64))
    return np.concatenate(xs), np.concatenate(regs), np.concatenate(subs)


def build_patient_samples(sess_dict):
    """Seizure detection tensors for one patient: x, mask, adj, label, session."""
    X, M, A, Y, G = [], [], [], [], []
    for sess_name, regions in sess_dict.items():
        label = session_label(sess_name)
        if label is None:
            continue
        all_elec, elec_region = {}, {}
        for region, elecs in regions.items():
            for elec, arr in elecs.items():
                all_elec[elec] = np.asarray(arr, np.float32)
                elec_region[elec] = region
        if not all_elec:
            continue
        n_win = max(a.shape[0] for a in all_elec.values())
        names = select_top_electrodes(all_elec)
        adj = build_struct_adj(names, elec_region)
        for t in range(n_win):
            row, mask = [], []
            for elec in names:
                a = all_elec[elec]
                if t < a.shape[0]:
                    row.append(a[t]); mask.append(1.0)
                else:
                    row.append(np.zeros(a.shape[1], np.float32)); mask.append(0.0)
            while len(row) < MAX_CHANNELS:
                row.append(np.zeros(row[0].shape[0], np.float32)); mask.append(0.0)
            X.append(np.stack(row).astype(np.float16))
            M.append(np.array(mask, np.float32))
            A.append(adj)
            Y.append(label)
            G.append(sess_name)
    return (np.stack(X), np.stack(M), np.stack(A),
            np.array(Y, np.int64), np.array(G))


# ------------------------------------------------------- functional alignment
def split_train_val_patients(cache, patients, seed=42):
    """Patient-disjoint, region-stratified encoder split (paper protocol).

    Mirrors the original ``split_lopo_encoder_trainval``: segments are indexed
    by brain region, then ``StratifiedGroupKFold`` (grouped by patient,
    stratified by region) is tried with 5 / 7 / 10 folds; the smallest fold
    count whose validation fold covers every region is kept. For the released
    cohort this yields 25 training and 7 validation patients.
    """
    seg_lists, seg_subjects = {}, {}
    for pid in patients:
        for sess in cache[pid].values():
            for region, elecs in sess.items():
                if not isinstance(elecs, dict):
                    continue
                for arr in elecs.values():
                    a = np.asarray(arr)
                    n = a.shape[0] if a.ndim > 1 else (1 if a.size else 0)
                    if n == 0:
                        continue
                    seg_lists.setdefault(region, []).append(a)
                    seg_subjects.setdefault(region, []).extend([pid] * n)

    region_names = list(seg_lists.keys())
    region_to_idx = {r: i for i, r in enumerate(region_names)}
    y, groups = [], []
    for region, subs in seg_subjects.items():
        y.extend([region_to_idx[region]] * len(subs))
        groups.extend(subs)
    y = np.asarray(y)
    groups = np.asarray(groups, dtype=object)

    best, best_cov = None, -1
    for n_splits in (5, 7, 10):
        try:
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for tr, va in sgkf.split(np.zeros(len(y)), y, groups):
                cov = len(set(y[va].tolist()))
                if cov > best_cov:
                    best_cov, best = cov, (tr, va)
        except Exception:
            continue
        if best_cov == len(region_names):
            break
    if best is None:
        raise RuntimeError('cannot build a patient-disjoint, region-stratified split')
    tr, va = best
    return sorted(set(groups[va].tolist())), sorted(set(groups[tr].tolist()))


@torch.no_grad()
def _embed_h(model, x, batch=512):
    """Per-window z-scored embedding, as used by the paper's k-NN validation."""
    if len(x) == 0:
        return np.zeros((0, 1), np.float32)
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        b = np.asarray(x[i:i + batch], dtype=np.float32)
        b = (b - b.mean(axis=1, keepdims=True)) / (b.std(axis=1, keepdims=True) + 1e-8)
        t = torch.tensor(b, device=DEVICE).unsqueeze(1)
        out.append(model.encoder.embed(t).cpu().numpy())
    return np.concatenate(out, axis=0)


def evaluate_val_patient_macro(model, x_tr, r_tr, s_tr, x_va, r_va, s_va,
                               k=5, ref_per_subject_region=KNN_REF_PER_SUBJECT_REGION):
    """Patient-macro region k-NN balanced accuracy (paper model selection).

    Reference embeddings are capped at ``ref_per_subject_region`` per patient;
    each validation patient is scored separately and the scores are averaged.
    """
    if len(x_va) == 0 or len(np.unique(r_va)) < 2:
        return 0.0
    rng = np.random.default_rng(42)
    groups = {}
    for i, (r, s) in enumerate(zip(r_tr.tolist(), s_tr.tolist())):
        groups.setdefault((r, s), []).append(i)
    sel = []
    for idxs in groups.values():
        if len(idxs) > ref_per_subject_region:
            sel.extend(rng.choice(idxs, ref_per_subject_region, replace=False).tolist())
        else:
            sel.extend(idxs)
    sel = np.asarray(sel, dtype=int)
    h_tr = _embed_h(model, x_tr[sel])
    y_tr = r_tr[sel]
    h_va = _embed_h(model, x_va)

    le = LabelEncoder()
    le.fit(np.concatenate([y_tr, r_va]))
    knn = KNeighborsClassifier(n_neighbors=min(k, max(len(h_tr) - 1, 1)),
                               metric='cosine')
    knn.fit(h_tr, le.transform(y_tr))
    macro = []
    for subj in np.unique(s_va):
        m = s_va == subj
        if m.sum() == 0 or len(np.unique(r_va[m])) < 2:
            continue
        macro.append(float(balanced_accuracy_score(
            le.transform(r_va[m]), knn.predict(h_va[m]))))
    return float(np.mean(macro)) if macro else 0.0


def train_alignment_round(cache, patients, held_out, epochs, lr, out_path, seed=42):
    train_patients = [p for p in patients if p != held_out]
    val_patients, fit_patients = split_train_val_patients(cache, train_patients, seed)

    x_tr, r_tr, s_tr = collect_alignment_segments(cache, fit_patients)
    x_va, r_va, s_va = collect_alignment_segments(cache, val_patients)

    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = SupConNetMultiSubject(embedding_dim=alignment_training.EMBEDDING_DIM,
                                  proj_dim=alignment_training.PROJ_DIM, dropout=alignment_training.DROPOUT,
                                  in_channels=1).to(DEVICE)
    model.region_head = nn.Linear(alignment_training.EMBEDDING_DIM, len(REGIONS)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='max', factor=0.5, patience=10, min_lr=1e-5)
    sampler = alignment_training.SubjectRegionBalancedBatchSampler(
        r_tr, s_tr, regions_per_batch=alignment_training.REGIONS_PER_BATCH,
        samples_per_region=alignment_training.SAMPLES_PER_REGION,
        patients_per_batch=alignment_training.PATIENTS_PER_BATCH, seed=seed)

    best_ba, best_state, history = -1.0, None, []
    ema_knn, no_improve = 0.0, 0
    for ep in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for idx in sampler:
            idx = np.asarray(idx)
            xb = x_tr[idx]
            v1 = np.stack([alignment_training.augment_timeseries_light(s, rng=rng) for s in xb])
            v2 = np.stack([alignment_training.augment_timeseries_light(s, rng=rng) for s in xb])
            v1 = torch.tensor(v1, device=DEVICE).unsqueeze(1)
            v2 = torch.tensor(v2, device=DEVICE).unsqueeze(1)
            yr = torch.tensor(r_tr[idx], device=DEVICE)
            ys = torch.tensor(s_tr[idx], device=DEVICE)

            h1, z1 = alignment_training.embed_hz(model, v1)
            h2, z2 = alignment_training.embed_hz(model, v2)
            loss_cp = alignment_training.cross_patient_supcon_loss(
                z1, z2, yr, ys, temperature=alignment_training.TEMPERATURE,
                w_cross_patient_pos=alignment_training.W_CROSS_PATIENT_POS,
                w_same_sample_pos=alignment_training.W_SAME_SAMPLE_POS,
                w_same_patient_region_pos=alignment_training.W_SAME_PATIENT_REGION_POS,
                w_hard_neg=alignment_training.W_HARD_NEG)
            ce = 0.5 * (F.cross_entropy(model.region_head(h1), yr,
                                        label_smoothing=alignment_training.REGION_CE_LABEL_SMOOTHING)
                        + F.cross_entropy(model.region_head(h2), yr,
                                          label_smoothing=alignment_training.REGION_CE_LABEL_SMOOTHING))
            al = alignment_training.class_conditional_patient_alignment_loss(
                torch.cat([h1, h2]), torch.cat([yr, yr]), torch.cat([ys, ys]))
            va = alignment_training.intra_class_variance_loss(z1, yr)
            loss = loss_cp + alignment_training.LAMBDA_REGION_CE * ce + alignment_training.LAMBDA_ALIGN * al + alignment_training.LAMBDA_VAR * va
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += float(loss.detach()); nb += 1

        due = ep % KNN_EVAL_EVERY == 0 or ep == 1 or ep == epochs
        if due:
            cur = evaluate_val_patient_macro(model, x_tr, r_tr, s_tr, x_va, r_va, s_va)
            ema_knn = cur if ema_knn == 0.0 else EMA_ALPHA * cur + (1 - EMA_ALPHA) * ema_knn
            scheduler.step(ema_knn)
            history.append({'epoch': ep, 'loss': tot / max(nb, 1),
                            'val_ba': cur, 'ema_knn': ema_knn})
            if ema_knn > best_ba:
                best_ba, no_improve = ema_knn, 0
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
            else:
                no_improve += 1
            print(f'    epoch {ep:3d}  loss={tot / max(nb, 1):.4f}  val_BA={cur:.4f}  '
                  f'ema={ema_knn:.4f}  best={best_ba:.4f}')
            if no_improve >= KNN_PATIENCE:
                print(f'    early stop at epoch {ep} (no EMA-BA gain for {KNN_PATIENCE} evals)')
                break

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save({'model_state_dict': best_state,
                'encoder_config': {'embedding_dim': alignment_training.EMBEDDING_DIM,
                                   'proj_dim': alignment_training.PROJ_DIM,
                                   'dropout': alignment_training.DROPOUT,
                                   'temperature': alignment_training.TEMPERATURE},
                'history': history,
                'held_out': held_out,
                'val_patients': val_patients,
                'val_ba': best_ba}, out_path)
    return {'held_out': held_out, 'val_patients': val_patients,
            'best_val_ba': round(float(best_ba), 4)}


@torch.no_grad()
def evaluate_region_knn(model, x, region, batch=512):
    """Leave-one-session-out is not available here; use a 5-fold CV split."""
    if len(x) == 0:
        return 0.0
    model.eval()
    feats = []
    for i in range(0, len(x), batch):
        xb = torch.tensor(x[i:i + batch], device=DEVICE).unsqueeze(1)
        z = model(xb)
        if isinstance(z, (tuple, list)):
            z = z[0]
        feats.append(z.cpu().numpy())
    f = np.concatenate(feats)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(f))
    folds = np.array_split(order, 5)
    pred = np.zeros(len(f), np.int64)
    for k in range(5):
        va = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        knn = KNeighborsClassifier(n_neighbors=5, metric='cosine').fit(f[tr], region[tr])
        pred[va] = knn.predict(f[va])
    return float(balanced_accuracy_score(region, pred))


# ---------------------------------------------------------- seizure detection
def _standardise_per_patient(logits, pids):
    """Eq. 34 within each patient's own windows (uses no labels)."""
    out = np.zeros(len(logits), dtype=np.float64)
    for p in np.unique(pids):
        m = pids == p
        lg = logits[m].astype(np.float64)
        sd = lg.std()
        out[m] = (lg - lg.mean()) / sd if sd > 1e-8 else lg
    return out


def train_detection_round(data_by_patient, held_out, epochs, lr, out_dir, result_dir,
                          n_folds=5, seed=42):
    test = data_by_patient[held_out]
    pool = [p for p in data_by_patient if p != held_out]
    enc_path = os.path.join(os.path.dirname(out_dir), 'functional_alignment',
                            f'{held_out}_supcon_knn.pt')
    enc = load_encoder(enc_path, DEVICE)

    z_test = precompute_encoder_features(enc, test[0].astype(np.float32),
                                         test[1], DEVICE)
    z_pool = {}
    for p in pool:
        z_pool[p] = precompute_encoder_features(enc, data_by_patient[p][0].astype(np.float32),
                                                data_by_patient[p][1], DEVICE)

    x_pool = np.concatenate([data_by_patient[p][0] for p in pool])
    m_pool = np.concatenate([data_by_patient[p][1] for p in pool])
    a_pool = np.concatenate([data_by_patient[p][2] for p in pool])
    y_pool = np.concatenate([data_by_patient[p][3] for p in pool])
    z_pool_all = np.concatenate([z_pool[p] for p in pool])
    # one patient id per development window: the inner split groups on this
    pid_pool = np.concatenate([np.full(len(data_by_patient[p][3]), p) for p in pool])

    n_groups = len(np.unique(pid_pool))
    if n_groups < 2:
        raise SystemExit(f'{held_out}: only {n_groups} development patient(s); a '
                         'patient-grouped inner split needs at least two. '
                         'Pass --patients with more than one development patient.')
    n_folds = max(2, min(n_folds, n_groups))
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = list(sgkf.split(x_pool, y_pool, groups=pid_pool))
    print(f'    inner split: {n_folds}-fold StratifiedGroupKFold grouped by '
          f'patient ({n_groups} development patients)')

    fold_probs, temps, results = [], [], []
    oof_prob = np.full(len(y_pool), np.nan, np.float64)
    for k, (tr, va) in enumerate(splits, 1):
        model, logits_va = _fit_fold(
            x_pool[tr], m_pool[tr], a_pool[tr], z_pool_all[tr], y_pool[tr],
            x_pool[va], m_pool[va], a_pool[va], z_pool_all[va], y_pool[va],
            epochs, lr, seed + k)
        fold_dir = os.path.join(out_dir, held_out, f'fold_{k}')
        os.makedirs(fold_dir, exist_ok=True)
        torch.save({'model_state_dict': model.state_dict()},
                   os.path.join(fold_dir, 'best_model.pt'))
        T = fit_temperature(logits_va, y_pool[va])
        temps.append(T)

        # development out-of-fold probability: the only source of the threshold
        p_va = 1.0 / (1.0 + np.exp(-logits_va / T))
        lg_va = np.log(np.clip(p_va, 1e-6, 1 - 1e-6) /
                       (1 - np.clip(p_va, 1e-6, 1 - 1e-6)))
        oof_prob[va] = 1.0 / (1.0 + np.exp(
            -_standardise_per_patient(lg_va, pid_pool[va])))

        logits_test = _predict(model, test[0].astype(np.float32), test[1],
                               test[2], z_test)
        fold_probs.append(1.0 / (1.0 + np.exp(-logits_test / T)))
        results.append({'fold': k, 'temperature': round(T, 4),
                        'n_train': int(len(tr)), 'n_val': int(len(va)),
                        'val_patients': sorted(set(pid_pool[va].tolist()))})
        print(f'    fold {k}: T={T:.3f}  train={len(tr)}  val={len(va)}  '
              f'val_patients={results[-1]["val_patients"]}')
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # --- decision threshold: development OOF only ---------------------------
    # The held-out patient's labels are deliberately not used here.
    ok = ~np.isnan(oof_prob)
    if len(set(y_pool[ok].tolist())) < 2:
        thr, j = 0.50, float('nan')
        print('    [warn] development OOF has a single class; threshold fixed '
              'at 0.50')
    else:
        thr, j = youden(oof_prob[ok], y_pool[ok])
        print(f'    threshold from development OOF: {thr:.2f}  (J={j:.3f}, '
              f'n={int(ok.sum())} windows, held-out labels unused)')

    prob_mean = np.mean(fold_probs, axis=0)
    lg = np.log(np.clip(prob_mean, 1e-6, 1 - 1e-6) /
                (1 - np.clip(prob_mean, 1e-6, 1 - 1e-6)))
    prob_cal = 1.0 / (1.0 + np.exp(
        -_standardise_per_patient(lg, np.full(len(lg), held_out))))
    pred = (prob_cal >= thr).astype(int)
    from sklearn.metrics import (accuracy_score, recall_score, f1_score,
                                 roc_auc_score)
    metrics = {
        'patient': held_out, 'n_windows': int(len(test[3])), 'threshold': round(thr, 4),
        'accuracy': round(float(accuracy_score(test[3], pred)), 4),
        'sensitivity': round(float(recall_score(test[3], pred, zero_division=0)), 4),
        'specificity': round(float(recall_score(1 - test[3], 1 - pred, zero_division=0)), 4),
        'f1': round(float(f1_score(test[3], pred, zero_division=0)), 4),
        'auc': round(float(roc_auc_score(test[3], prob_cal)), 4),
    }
    patient_result_dir = os.path.join(result_dir, held_out)
    os.makedirs(patient_result_dir, exist_ok=True)
    with open(os.path.join(patient_result_dir, 'split_info.json'), 'w') as f:
        json.dump({'temperature': [round(t, 4) for t in temps], 'folds': results,
                   'threshold': round(thr, 4),
                   'threshold_source': 'development-patient out-of-fold '
                                       'probabilities (held-out labels unused)',
                   'youden_j_dev': None if np.isnan(j) else round(float(j), 4)},
                  f, indent=2)
    np.savez(os.path.join(patient_result_dir, 'outer_test_predictions.npz'),
             prob=prob_cal, label=test[3], fold_probs=np.stack(fold_probs),
             threshold=thr)
    print(f'  {held_out}: acc={metrics["accuracy"]:.4f}  '
          f'sens={metrics["sensitivity"]:.4f}  spec={metrics["specificity"]:.4f}')
    return metrics


def _fit_fold(x_tr, m_tr, a_tr, z_tr, y_tr, x_va, m_va, a_va, z_va, y_va,
              epochs, lr, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = DualViewGraphAttentionClassifier().to(DEVICE)
    pos = float((y_tr == 1).sum()); neg = float((y_tr == 0).sum())
    pos_weight = torch.tensor([np.sqrt(neg / max(pos, 1.0))], device=DEVICE)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='max', factor=0.5, patience=5, threshold=1e-4)
    best_auc, best_state = -1.0, None
    bs, patience, bad = 64, 12, 0

    def batches(n):
        idx = np.random.permutation(n)
        for i in range(0, n, bs):
            yield idx[i:i + bs]

    for ep in range(1, epochs + 1):
        model.train(); tot, nb = 0.0, 0
        for idx in batches(len(x_tr)):
            xb = np.stack([normalize_signal(x_tr[j], m_tr[j])
                           for j in idx]).astype(np.float32)
            logit = model(torch.tensor(xb, device=DEVICE),
                          torch.tensor(m_tr[idx], device=DEVICE),
                          torch.tensor(z_tr[idx], device=DEVICE),
                          torch.tensor(a_tr[idx], device=DEVICE))
            yb = torch.tensor(y_tr[idx], dtype=torch.float32, device=DEVICE)
            yb = yb * 0.98 + 0.01                     # label smoothing 0.02
            loss = crit(logit, yb)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += float(loss.detach()); nb += 1

        logits_va = _predict(model, x_va.astype(np.float32), m_va, a_va, z_va)
        try:
            from sklearn.metrics import roc_auc_score
            auc = float(roc_auc_score(y_va, logits_va))
        except ValueError:
            auc = 0.5
        if not np.isfinite(auc):
            auc = 0.5
        scheduler.step(auc)
        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is None:
        best_state = {k: v.detach().cpu().clone()
                      for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    return model, _predict(model, x_va.astype(np.float32), m_va, a_va, z_va)


@torch.no_grad()
def _predict(model, x, mask, adj, z, batch=64):
    model.eval(); out = []
    for i in range(0, len(x), batch):
        sl = slice(i, min(i + batch, len(x)))
        xb = np.stack([normalize_signal(x[j], mask[j])
                       for j in range(sl.start, sl.stop)]).astype(np.float32)
        out.append(model(torch.tensor(xb, device=DEVICE),
                         torch.tensor(mask[sl], device=DEVICE),
                         torch.tensor(z[sl], device=DEVICE),
                         torch.tensor(adj[sl], device=DEVICE)).cpu().numpy().ravel())
    return np.concatenate(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=os.path.join(PKG, 'data', 'preprocessed_cache',
                                                    'all_preprocessed_fs500_win10s.pkl'))
    ap.add_argument('--component', default='alignment',
                    choices=['alignment', 'detection', 'both'],
                    help='training component; detection requires matching alignment checkpoints under --checkpoint-root')
    ap.add_argument('--epochs-alignment', type=int, default=config.LOPO_ALIGNMENT_EPOCHS)
    ap.add_argument('--epochs-detection', type=int, default=config.LOPO_DETECTION_EPOCHS)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--checkpoint-root', default=str(config.LOPO_CHECKPOINT_DIR))
    ap.add_argument('--result-root', default=str(config.LOPO_RESULTS_DIR))
    ap.add_argument('--patients', default='', help='comma separated subset (smoke runs)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)
    if a.device:
        global DEVICE
        DEVICE = torch.device(a.device)

    if not os.path.exists(a.cache):
        sys.exit(f'cache not found: {a.cache}\n'
                 '  the paper protocol needs the pre-processed cache of the 33 '
                 'patients.\n'
                 '  build it with: python main.py --mode preprocess '
                 '(set RAW_DATA_DIR in config.py first)')
    cache = load_cache(a.cache)
    patients = list_patients(cache)
    if a.patients:
        patients = [p for p in a.patients.split(',') if p in patients]
    print(f'patients={len(patients)}  cache={os.path.basename(a.cache)}')

    if a.component in ('alignment', 'both'):
        ep = a.epochs_alignment
        print(f'\n=== functional alignment: {len(patients)} LOPO rounds, {ep} epochs ===')
        alignment_dir = os.path.join(a.checkpoint_root, 'functional_alignment')
        os.makedirs(alignment_dir, exist_ok=True)
        summary = []
        for i, pid in enumerate(patients, 1):
            t0 = time.time()
            print(f'[{i}/{len(patients)}] hold out {pid}')
            rec = train_alignment_round(cache, patients, pid, ep, a.lr,
                                     os.path.join(alignment_dir, f'{pid}_supcon_knn.pt'),
                                     a.seed)
            rec['minutes'] = round((time.time() - t0) / 60, 1)
            summary.append(rec)
        alignment_result_dir = os.path.join(a.result_root, 'functional_alignment')
        os.makedirs(alignment_result_dir, exist_ok=True)
        with open(os.path.join(alignment_result_dir, 'functional_alignment_summary.json'), 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"functional alignment done, mean val_BA={np.mean([s['best_val_ba'] for s in summary]):.4f}")

    if a.component in ('detection', 'both'):
        ep = a.epochs_detection
        print(f'\n=== seizure detection: {len(patients)} LOPO rounds x 5 folds, {ep} epochs ===')
        detection_dir = os.path.join(a.checkpoint_root, 'seizure_detection')
        os.makedirs(detection_dir, exist_ok=True)
        detection_result_dir = os.path.join(a.result_root, 'seizure_detection')
        os.makedirs(detection_result_dir, exist_ok=True)
        data_by_patient = {p: build_patient_samples(cache[p]) for p in patients}
        metrics = []
        for i, pid in enumerate(patients, 1):
            t0 = time.time()
            print(f'[{i}/{len(patients)}] hold out {pid}')
            m = train_detection_round(data_by_patient, pid, ep, a.lr,
                                      detection_dir, detection_result_dir, seed=a.seed)
            m['minutes'] = round((time.time() - t0) / 60, 1)
            metrics.append(m)
        keys = ['accuracy', 'sensitivity', 'specificity', 'f1', 'auc']
        mean = {k: round(float(np.mean([m[k] for m in metrics])), 4) for k in keys}
        with open(os.path.join(detection_result_dir, 'seizure_detection_metrics.json'), 'w') as f:
            json.dump({'per_patient': metrics, 'mean': mean}, f, indent=2)
        print('seizure detection mean:', mean)

