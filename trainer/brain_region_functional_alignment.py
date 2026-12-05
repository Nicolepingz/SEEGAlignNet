# -*- coding: utf-8 -*-
"""Brain-region functional alignment with the paper's full multi-task objective.

    loss = 1.00 * cross_patient_supcon(z1, z2, region, subject)
         + 0.50 * region_ce(h1, h2)                      # label smoothing 0.05
         + 0.05 * class_conditional_patient_alignment(h)
         + 0.02 * intra_class_variance(z1)

Everything except the data loader is a direct port of the research code:

  * ``SubjectRegionBalancedBatchSampler``
  * ``augment_timeseries_light``
  * ``cross_patient_supcon_loss``
  * ``class_conditional_patient_alignment_loss``
  * ``intra_class_variance_loss``

Data
----
The package ships ``data/hup163_hup164_hup133_small_train.npz`` (three real
patients, 115 windows). With several subjects the cross-patient positives and
the alignment term are both active. A single-patient npz still runs, but the
cross-patient paths degenerate and the alignment term is identically zero.

In the paper protocol, one alignment encoder per outer fold is
trained on the development patients only. :mod:`trainer.leave_one_patient_out` reuses the loss
functions and the balanced batch sampler defined here for each of the 33
leave-one-patient-out rounds.

Usage
-----
    python main.py --mode train_cross_patient
    python main.py --mode train_leave_one_patient_out
"""
import os
import sys
import argparse
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)

import config
from models import SupConNetMultiSubject                              # noqa: E402
from dataset.seeg_windows import load_windows, normalize_signal, REGIONS      # noqa: E402

# ---- hyper-parameters of the functional alignment objective -----------------
EMBEDDING_DIM = 32
PROJ_DIM = 32
DROPOUT = 0.30
IN_CHANNELS = 1

TEMPERATURE = 0.10
REGIONS_PER_BATCH = 7
SAMPLES_PER_REGION = 64
PATIENTS_PER_BATCH = 16

W_CROSS_PATIENT_POS = 2.0
W_SAME_SAMPLE_POS = 1.0
W_SAME_PATIENT_REGION_POS = 0.25
W_HARD_NEG = 1.25

LAMBDA_REGION_CE = 0.5
REGION_CE_LABEL_SMOOTHING = 0.05
LAMBDA_ALIGN = 0.05
LAMBDA_VAR = 0.02


def build_segments(d, fallback_subject='hup163'):
    """(N, T) segments with region label and subject label.

    Accepts either the single-patient layout (``regch`` is an integer index
    into ``dataset.seeg_windows.REGIONS``, ``subject`` optional) or the multi-patient
    layout (``region`` is the *string* region name per contact, ``patient``
    carries the subject label).
    """
    from dataset.seeg_windows import REGIONS as _REGIONS
    REGION_TO_IDX = {r: i for i, r in enumerate(_REGIONS)}

    x, mask = d['x'].astype(np.float32), d['mask']
    segs, regs, subj = [], [], []

    # --- resolve subject label per window -----------------------------------
    if 'patient' in d:
        subs = d['patient']
    elif 'subject' in d:
        subs = d['subject']
    else:
        subs = [fallback_subject] * len(x)

    # --- resolve region label per (window, contact) -------------------------
    if 'regch' in d:                                  # int index → use as is
        regch = d['regch']
        region_per_contact = lambda i, c: int(regch[i, c])
    else:                                              # string name → map
        region_arr = d['region']
        region_per_contact = (
            lambda i, c: REGION_TO_IDX.get(str(region_arr[i, c]), -1))

    for i in range(len(x)):
        for c in range(x.shape[1]):
            if mask[i, c] > 0 and region_per_contact(i, c) >= 0:
                segs.append(normalize_signal(x[i][c][None, :], np.ones(1))[0])
                regs.append(region_per_contact(i, c))
                subj.append(str(subs[i]))
    return np.stack(segs), np.array(regs), np.array(subj)


class SubjectRegionBalancedBatchSampler:
    """Patient-balanced, region-stratified batch sampler (ported verbatim)."""

    def __init__(self, labels_region, labels_subject, regions_per_batch=7,
                 samples_per_region=64, patients_per_batch=8, seed=42):
        self.region_labels = np.asarray(labels_region)
        self.subject_labels = np.asarray(labels_subject, dtype=object)
        self.regions = np.unique(self.region_labels)
        self.subjects = np.unique(self.subject_labels)
        self.regions_per_batch = min(regions_per_batch, len(self.regions))
        self.samples_per_region = samples_per_region
        self.patients_per_batch = min(patients_per_batch, len(self.subjects))
        self.rng = np.random.default_rng(seed)

        self.subj_region_to_idx = defaultdict(list)
        for i, (s, r) in enumerate(zip(self.subject_labels, self.region_labels)):
            self.subj_region_to_idx[(s, r)].append(i)
        self.region_to_patients = defaultdict(list)
        for (s, r), idxs in self.subj_region_to_idx.items():
            if len(idxs) > 0:
                self.region_to_patients[r].append(s)

        self.batch_size = self.regions_per_batch * self.samples_per_region
        self.num_batches = max(1, len(self.region_labels) // self.batch_size)

    def __iter__(self):
        for _ in range(len(self)):
            chosen_regions = self.rng.choice(self.regions, size=self.regions_per_batch,
                                           replace=False)
            chosen_patients = self.rng.choice(self.subjects, size=self.patients_per_batch,
                                            replace=False)
            batch = []
            for r in chosen_regions:
                valid = [s for s in chosen_patients
                         if len(self.subj_region_to_idx.get((s, r), [])) > 0]
                if not valid:
                    valid = self.region_to_patients.get(r, [])
                if not valid:
                    continue
                quota = self.samples_per_region
                base, remainder = divmod(quota, len(valid))
                for pi, s in enumerate(valid):
                    patient_quota = base + (1 if pi < remainder else 0)
                    pool = self.subj_region_to_idx.get((s, r), [])
                    if len(pool) == 0:
                        continue
                    replace = len(pool) < patient_quota
                    batch.extend(self.rng.choice(pool, size=patient_quota,
                                                 replace=replace).tolist())
            if len(batch) >= 4:
                self.rng.shuffle(batch)
                yield batch

    def __len__(self):
        return self.num_batches


def augment_timeseries_light(x_np, jitter_std=0.015, scale_min=0.95,
                             scale_max=1.05, time_shift_frac=0.05,
                             mask_frac=0.02, rng=None):
    """Weak augmentation baseline (no frequency-domain shift)."""
    rng = rng or np.random
    x = x_np.copy()
    x = x * rng.uniform(scale_min, scale_max)
    T = x.shape[-1]
    max_shift = max(1, int(time_shift_frac * T))
    x = np.roll(x, rng.integers(-max_shift, max_shift + 1), axis=-1)
    if jitter_std > 0:
        x = x + rng.standard_normal(x.shape) * jitter_std * (np.std(x_np) + 1e-8)
    mlen = max(1, int(mask_frac * T))
    start = rng.integers(0, max(1, T - mlen + 1))
    x[start:start + mlen] = 0.0
    return x.astype(np.float32)


def embed_hz(model, x):
    """h = encoder(x), z = L2-normalised projection of h."""
    h = model.encoder.embed(x)
    return h, F.normalize(model.proj(h), p=2, dim=1)


def cross_patient_supcon_loss(z1, z2, region_labels, subject_labels,
                              temperature=0.1, w_cross_patient_pos=2.0,
                              w_same_sample_pos=1.0,
                              w_same_patient_region_pos=0.25,
                              w_hard_neg=1.25, eps=1e-8):
    """Weighted SupCon over two views: cross-patient positives dominate."""
    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    r = torch.cat([region_labels, region_labels], dim=0)
    s = torch.cat([subject_labels, subject_labels], dim=0)
    N = 2 * B

    sim = z @ z.t() / temperature
    self_mask = torch.eye(N, dtype=torch.bool, device=z.device)

    idx = torch.arange(B, device=z.device)
    same_sample = torch.zeros(N, N, dtype=torch.bool, device=z.device)
    same_sample[idx, idx + B] = True
    same_sample[idx + B, idx] = True

    r_eq = r.unsqueeze(0) == r.unsqueeze(1)
    s_eq = s.unsqueeze(0) == s.unsqueeze(1)

    pos_cross = r_eq & (~s_eq)
    pos_same_sample = same_sample
    pos_same_patient_region = r_eq & s_eq

    pos_w = torch.zeros(N, N, dtype=torch.float32, device=z.device)
    pos_w = torch.where(pos_same_patient_region,
                        torch.full_like(pos_w, w_same_patient_region_pos), pos_w)
    pos_w = torch.where(pos_same_sample,
                        torch.full_like(pos_w, w_same_sample_pos), pos_w)
    pos_w = torch.where(pos_cross,
                        torch.full_like(pos_w, w_cross_patient_pos), pos_w)
    pos_mask = pos_w > 0

    hard_neg = s_eq & (~r_eq)
    w_all = torch.ones(N, N, dtype=torch.float32, device=z.device)
    w_all = torch.where(hard_neg, torch.full_like(w_all, w_hard_neg), w_all)
    w_all = torch.where(pos_mask, pos_w, w_all)

    logit_mat = sim + torch.log(w_all.clamp(min=eps))
    logit_mat = logit_mat.masked_fill(self_mask, -1e9)

    pos_logits = torch.where(pos_mask, logit_mat,
                             torch.full_like(logit_mat, -1e9))
    loss = (torch.logsumexp(logit_mat, dim=1)
            - torch.logsumexp(pos_logits, dim=1))
    valid = pos_mask.sum(dim=1) > 0
    return loss[valid].mean()


def class_conditional_patient_alignment_loss(h, region_labels, subject_labels,
                                             eps=1e-8):
    """Pull per-subject region centroids towards the patient-balanced centroid."""
    total = torch.zeros((), device=h.device, dtype=h.dtype)
    n_regions = 0
    for r in torch.unique(region_labels):
        r_mask = region_labels == r
        if r_mask.sum() < 2:
            continue
        hr, sr = h[r_mask], subject_labels[r_mask]
        centroids = [hr[sr == s].mean(dim=0, keepdim=True)
                     for s in torch.unique(sr)]
        if len(centroids) < 2:
            continue
        centroids = torch.cat(centroids, dim=0)
        total = total + ((centroids - centroids.mean(dim=0, keepdim=True)) ** 2).mean()
        n_regions += 1
    return total / max(n_regions, 1)


def intra_class_variance_loss(z, y):
    """Mean within-region variance of the projected embeddings."""
    loss, groups = 0.0, 0
    for r in y.unique():
        mask = y == r
        if mask.sum() < 2:
            continue
        zr = z[mask]
        loss = loss + ((zr - zr.mean(dim=0, keepdim=True)) ** 2).sum(dim=1).mean()
        groups += 1
    return loss / max(groups, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(
        PKG, 'data', 'hup163_hup164_hup133_small_train.npz'))
    ap.add_argument('--epochs', type=int, default=config.LOPO_ALIGNMENT_EPOCHS)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default=os.path.join(PKG, 'checkpoints',
                                                  'functional_alignment',
                                                  'hup163_retrained.pt'),
                    help='defaults to a new file so the shipped checkpoint is '
                         'never overwritten')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    d = load_windows(a.data)
    x, region, subject = build_segments(d)
    n_subj = len(np.unique(subject))
    subj_names = sorted(set(map(str, subject)))
    print(f'segments={len(x)}  regions={len(np.unique(region))}  subjects={n_subj}')
    print(f'patients={subj_names}')
    if n_subj == 1:
        print('[warn] single-patient npz: cross-patient positives are empty; '
              'the objective degenerates to same-patient pairs.')

    device = torch.device(a.device)
    model = SupConNetMultiSubject(embedding_dim=EMBEDDING_DIM, proj_dim=PROJ_DIM,
                                  dropout=DROPOUT, in_channels=IN_CHANNELS).to(device)
    model.region_head = nn.Linear(EMBEDDING_DIM, len(REGIONS)).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr,
                            weight_decay=a.weight_decay)
    sampler = SubjectRegionBalancedBatchSampler(
        region, subject, regions_per_batch=REGIONS_PER_BATCH,
        samples_per_region=SAMPLES_PER_REGION,
        patients_per_batch=PATIENTS_PER_BATCH, seed=a.seed)

    subj_to_id = {s: i for i, s in enumerate(np.unique(subject))}
    subj_ids = np.array([subj_to_id[s] for s in subject])
    history = []

    for ep in range(1, a.epochs + 1):
        model.train()
        acc = defaultdict(float)
        nb = 0
        right = 0
        seen = 0
        for idx in sampler:
            idx = np.asarray(idx)
            xb = x[idx]
            v1 = np.stack([augment_timeseries_light(s, rng=rng) for s in xb])
            v2 = np.stack([augment_timeseries_light(s, rng=rng) for s in xb])
            v1 = torch.tensor(v1, dtype=torch.float32, device=device).unsqueeze(1)
            v2 = torch.tensor(v2, dtype=torch.float32, device=device).unsqueeze(1)
            yr = torch.tensor(region[idx], dtype=torch.long, device=device)
            ys = torch.tensor(subj_ids[idx], dtype=torch.long, device=device)

            h1, z1 = embed_hz(model, v1)
            h2, z2 = embed_hz(model, v2)

            loss_cp = cross_patient_supcon_loss(
                z1, z2, yr, ys, temperature=TEMPERATURE,
                w_cross_patient_pos=W_CROSS_PATIENT_POS,
                w_same_sample_pos=W_SAME_SAMPLE_POS,
                w_same_patient_region_pos=W_SAME_PATIENT_REGION_POS,
                w_hard_neg=W_HARD_NEG)
            ce1 = F.cross_entropy(model.region_head(h1), yr,
                                  label_smoothing=REGION_CE_LABEL_SMOOTHING)
            ce2 = F.cross_entropy(model.region_head(h2), yr,
                                  label_smoothing=REGION_CE_LABEL_SMOOTHING)
            loss_ce = 0.5 * (ce1 + ce2)
            loss_align = class_conditional_patient_alignment_loss(
                torch.cat([h1, h2], dim=0), torch.cat([yr, yr], dim=0),
                torch.cat([ys, ys], dim=0))
            loss_var = intra_class_variance_loss(z1, yr)

            loss = (1.0 * loss_cp + LAMBDA_REGION_CE * loss_ce
                    + LAMBDA_ALIGN * loss_align + LAMBDA_VAR * loss_var)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            acc['total'] += float(loss.detach())
            acc['supcon'] += float(loss_cp.detach())
            acc['region_ce'] += float(loss_ce.detach())
            acc['align'] += float(loss_align.detach())
            acc['variance'] += float(loss_var.detach())
            nb += 1
            with torch.no_grad():
                right += int((model.region_head(h1).argmax(dim=1) == yr).sum())
            seen += int(yr.numel())

        rec = {'epoch': ep,
               'racc': right / max(seen, 1),
               **{k: v / max(nb, 1) for k, v in acc.items()}}
        history.append(rec)
        print(f"epoch {ep:3d}  total={rec['total']:.4f}  supcon={rec['supcon']:.4f}  "
              f"ce={rec['region_ce']:.4f}  align={rec['align']:.4f}  "
              f"var={rec['variance']:.4f}  racc={rec['racc']:.4f}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save({'model_state_dict': model.state_dict(),
                'encoder_config': {'embedding_dim': EMBEDDING_DIM,
                                   'proj_dim': PROJ_DIM, 'dropout': DROPOUT,
                                   'temperature': TEMPERATURE},
                'history': history}, a.out)
    print(f'saved {a.out}  (trained on {subj_names})')

