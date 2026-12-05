# -*- coding: utf-8 -*-
"""Verify prediction CSV files against the cohort metrics in the paper's Table II.

Default mode (no flags):
    python main.py --mode evaluate
Uses the shipped ``results/predictions/*.csv``, strictly enforces the 33
required patients, and diffs cohort means against the archived reference.
A missing CSV is an error: 32 of 33 patients is a failed verification, not a
pass, and the script exits non-zero.

For an explicitly supplied CSV archive (training writes NPZ, not these CSVs):
    python main.py --mode evaluate --predictions /path/to/csv_archive --allow-partial
Points the checker at existing CSVs. Partial directories are only
scored when ``--allow-partial`` is given, and they are reported as PARTIAL,
never as a verification of the paper cohort.

Exit codes
----------
 0   Every CSV in the directory is well-formed; a full 33-patient directory
     additionally matches the reference within 1e-4.
 1   CSV malformed, wrong patient set (including 32 of 33), or mismatch.
"""
import os
import sys
import glob
import json
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, cohen_kappa_score,
                             average_precision_score)

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
DEFAULT_PRED = os.path.join(PKG, 'results', 'predictions')
REF = os.path.join(PKG, 'results', 'reported_33patients.json')

# Every patient the paper reports. Fixed set so a missing / mis-named CSV fails loud.
REQUIRED_PATIENTS = {
    'hup60', 'hup112', 'hup116', 'hup117', 'hup130', 'hup133', 'hup134',
    'hup135', 'hup139', 'hup140', 'hup141', 'hup142', 'hup144', 'hup146',
    'hup148', 'hup150', 'hup151', 'hup157', 'hup160', 'hup162', 'hup163',
    'hup164', 'hup166', 'hup171', 'hup172', 'hup177', 'hup179', 'hup180',
    'hup181', 'hup185', 'hup187', 'hup188', 'hup190',
}

CSV_COLUMNS = ['window', 'label', 'prob_mean', 'prob_calibrated',
               'threshold', 'pred']
METRIC_KEYS = ['accuracy', 'sensitivity', 'specificity', 'precision',
               'f1', 'auc', 'auprc', 'kappa']

FAIL = False


def die(msg):
    global FAIL
    FAIL = True
    print(f'[FAIL] {msg}')


def patient_metrics(df):
    # --- column / value sanity -------------------------------------------------
    missing = [c for c in CSV_COLUMNS if c not in df.columns]
    if missing:
        die(f'{df.attrs.get("patient", "?")}: missing columns {missing}')
        return None
    if df.isnull().any().any():
        die(f'{df.attrs.get("patient", "?")}: null values in CSV')
        return None

    y = df['label'].to_numpy(dtype=int)
    if set(np.unique(y).tolist()) - {0, 1}:
        die(f'{df.attrs.get("patient", "?")}: label not in {{0,1}}')
        return None

    thr_col = df['threshold'].to_numpy()
    if not np.allclose(thr_col, thr_col[0]):
        die(f'{df.attrs.get("patient", "?")}: threshold varies across rows')
        return None
    thr = float(thr_col[0])
    if not (0.0 < thr < 1.0):
        die(f'{df.attrs.get("patient", "?")}: threshold {thr} out of range')
        return None

    p = df['prob_calibrated'].to_numpy(dtype=float)
    if p.min() < -1e-6 or p.max() > 1 + 1e-6:
        die(f'{df.attrs.get("patient", "?")}: prob_calibrated out of [0,1]')
        return None

    pred_stored = df['pred'].to_numpy(dtype=int)
    pred_recomp = (p >= thr).astype(int)
    if not np.array_equal(pred_stored, pred_recomp):
        die(f'{df.attrs.get("patient", "?")}: stored pred disagrees with threshold')
        return None

    tp = int(((pred_stored == 1) & (y == 1)).sum())
    tn = int(((pred_stored == 0) & (y == 0)).sum())
    fp = int(((pred_stored == 1) & (y == 0)).sum())
    fn = int(((pred_stored == 0) & (y == 1)).sum())
    sen = tp / (tp + fn) if tp + fn else 0.0
    spe = tn / (tn + fp) if tn + fp else 0.0
    pre = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * pre * sen / (pre + sen) if pre + sen else 0.0
    auc = roc_auc_score(y, p) if len(set(y)) > 1 else float('nan')
    auprc = average_precision_score(y, p) if len(set(y)) > 1 else float('nan')
    kappa = cohen_kappa_score(y, pred_stored) if len(set(y)) > 1 else float('nan')

    return {
        'accuracy': (tp + tn) / len(y),
        'sensitivity': sen,
        'specificity': spe,
        'precision': pre,
        'f1': f1,
        'auc': auc,
        'auprc': auprc,
        'kappa': kappa,
        'n': len(y), 'n_inter': int((y == 0).sum()),
        'n_ictal': int((y == 1).sum()),
        'threshold': thr,
    }


def main(argv=None):
    global FAIL

    ap = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--predictions', default=None,
                    help='directory holding per-patient CSV files '
                         '(default: results/predictions inside the package)')
    ap.add_argument('--allow-partial', action='store_true',
                    help='score a partial cohort (e.g. 3-patient retraining) '
                         'instead of failing; never reported as paper verification')
    a = ap.parse_args(argv)

    pred_dir = os.path.abspath(a.predictions) if a.predictions else DEFAULT_PRED
    shipped_dir = os.path.abspath(DEFAULT_PRED) == pred_dir
    print(f'\n[info] predictions directory: {pred_dir}')
    print(f'[info] reference file:        {REF}')

    # --- file discovery + strict patient-set check -----------------------------
    files = sorted(glob.glob(os.path.join(pred_dir, '*.csv')))
    if not files:
        die(f'no CSV files in {pred_dir}\n'
            '  the package ships one CSV per patient in results/predictions/. '
            'Restore that folder from a clean copy of the package.')
        sys.exit(1)

    found = {os.path.splitext(os.path.basename(f))[0] for f in files}
    missing = REQUIRED_PATIENTS - found
    extra = found - REQUIRED_PATIENTS
    full_cohort = (found == REQUIRED_PATIENTS)

    # The shipped archive must cover the whole cohort: a silently truncated set
    # (32 of 33) would otherwise still end with "all checks passed".
    if shipped_dir and not full_cohort:
        print(f'[FAIL] the shipped predictions directory must contain exactly '
              f'{len(REQUIRED_PATIENTS)} CSVs, found {len(found)}')
        if missing:
            print(f'       missing: {sorted(missing)}')
        if extra:
            print(f'       unexpected: {sorted(extra)}')
        sys.exit(1)
    if not full_cohort and not a.allow_partial:
        print(f'[FAIL] partial cohort ({len(found)} of {len(REQUIRED_PATIENTS)} '
              'patients) - pass --allow-partial to score the available predictions')
        if missing:
            print(f'       missing: {sorted(missing)}')
        sys.exit(1)

    if missing and not full_cohort:
        print(f'[info] missing CSVs for patients: {sorted(missing)}')
    if extra:
        print(f'[warn] extra CSVs not in the reported cohort: {sorted(extra)}')

    if full_cohort:
        print(f'[OK] exactly {len(REQUIRED_PATIENTS)} prediction CSVs present '
              f'(matches the paper\'s cohort)')
    else:
        print(f'[PARTIAL] found {len(found)} prediction CSVs '
              f'(not the full 33-paper cohort — skipping reference diff)')

    # --- per-patient metrics ---------------------------------------------------
    rows = []
    for f in files:
        pid = os.path.splitext(os.path.basename(f))[0]
        df = pd.read_csv(f)
        df.attrs['patient'] = pid
        m = patient_metrics(df)
        if m is not None:
            rows.append({'patient': pid, **m})

    if FAIL or len(rows) != len(found):
        print('CSV-level validation failed; aborting comparison.\n')
        sys.exit(1)

    df = pd.DataFrame(rows).sort_values('patient').reset_index(drop=True)

    mean = {k: float(df[k].mean()) for k in METRIC_KEYS}
    sd = {k: float(df[k].std(ddof=1)) for k in METRIC_KEYS}

    print('\n' + df[['patient', 'n', 'n_inter', 'n_ictal', 'threshold'] + METRIC_KEYS]
          .to_string(index=False, float_format=lambda v: f'{v:.4f}'))

    print('\ncohort ({} patients):'.format(len(df)))
    header = f'  {"metric":12s} {"mean":>9s} {"SD":>9s}'
    print(header)
    print('  ' + '-' * (len(header) - 2))
    for k in METRIC_KEYS:
        print(f'  {k:<12s} {mean[k]:>9.4f} {sd[k]:>9.4f}')

    # --- compare with reported values (only for the full 33-paper cohort) ------
    if full_cohort:
        if not os.path.exists(REF):
            print(f'\n[FAIL] reference file missing: {REF}')
            sys.exit(1)
        with open(REF, encoding='utf-8') as f:
            ref = json.load(f)

        ENFORCED = ['accuracy', 'sensitivity', 'specificity', 'f1', 'auc']
        print('\ncompare with reported values (enforced diff <= 1e-4):')
        for k in ENFORCED:
            d = abs(mean[k] - float(ref['mean'][k]))
            flag = 'OK' if d <= 1e-4 else 'MISMATCH'
            if d > 1e-4:
                FAIL = True
            print(f'  {k:<12s} reported={ref["mean"][k]:.4f}  '
                  f'recomputed={mean[k]:.4f}  diff={d:.5f}  {flag}')
        print('  --- extras (no archived reference, for info only) ---')
        for k in ['precision', 'kappa', 'auprc']:
            print(f'  {k:<12s} recomputed={mean[k]:.4f}  SD={sd[k]:.4f}')

        ref_pat = {r['patient']: r for r in ref.get('per_patient', [])}
        worst = 0.0
        for _, r in df.iterrows():
            if r['patient'] in ref_pat:
                worst = max(worst, abs(r['accuracy'] - ref_pat[r['patient']]['accuracy']))
        print(f'\nper-patient accuracy: max |diff| = {worst:.5f}')
        if worst > 1e-4:
            FAIL = True
    else:
        print('\n[info] reference diff skipped — predictions do not cover '
              'the full 33-patient paper cohort.')

    # Two separate verdicts so "format OK" is never reported as "paper
    # metrics reproduced".
    print()
    if FAIL:
        print('[FAIL] Prediction format and metric computation')
    else:
        print('[PASS] Prediction format and metric computation')
    if full_cohort and not FAIL:
        print('[PASS] Comparison with 33-patient paper results')
    elif full_cohort:
        print('[FAIL] Comparison with 33-patient paper results')
    else:
        print('[SKIP] Comparison with 33-patient paper results '
              f'({len(found)} patients, not the 33-patient cohort)')

    if not FAIL and full_cohort:
        print('\n[PASS] all checks passed')
    elif not FAIL:
        print(f'\n[PARTIAL] {len(found)}-patient scoring finished; this is NOT a '
              'verification of the paper cohort')
    else:
        print('\n[FAIL] mismatch detected')
    sys.exit(0 if not FAIL else 1)

