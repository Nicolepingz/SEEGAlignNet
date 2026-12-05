# -*- coding: utf-8 -*-
"""Build the pre-processed cache from raw SEEG recordings.

    all_preprocessed_fs500_win10s.pkl
        ->  {subject: {session: {region: {electrode: (N, 5000)}}}}

Pipeline per contact, in exactly the order used in the study:

    1. notch filter at 60 / 120 / 180 Hz   (at the native sampling rate)
    2. polyphase resample to 500 Hz        (anti-aliasing, exact rational ratio)
    3. z-score normalisation               (in the 500 Hz domain)
    4. cut into 5000-sample / 10 s segments
    5. drop segments exceeding 40 robust-sigma (MAD) at any sample
    6. discard contacts with fewer than MIN_SEGMENTS segments and regions whose
       label is unknown / Other / Deep-Other-Unknown

Expected raw layout under ``--data-path``::

    <data-path>/<subject>/<session>.mat        e.g. hup163/hup163_ictal1.mat
        'data'      (n_channels, n_samples) float
        'sr' / 'fs' sampling rate in Hz      (defaults to 1000)
        'channels'  channel names (optional; else channel_0..n)

The workbook needs the columns ``Patient_id``, ``name``, ``BrainRegion8``. The
one used in the study ships as
``data/HUP_contacts33_brain_region_labels.xlsx``.

Session names encode the label: ``*_ictal*`` -> 1, ``*_interictal*`` -> 0.
``SUBJECT_SESSIONS`` lists the 33 patients and their usable sessions, so a
partially downloaded dataset still produces a usable cache.

Usage
-----
    python main.py --mode preprocess --raw-data /path/to/dataprocess_allmat_data
"""
import os
import argparse
import logging
import pickle
from math import gcd
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import iirnotch, filtfilt, resample_poly

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)

TARGET_FS = 500
WINDOW_SEC = 10
WINDOW_SAMPLES = TARGET_FS * WINDOW_SEC
MIN_SEGMENTS = 10
OUTLIER_SIGMA = 40
SKIP_REGIONS = frozenset({"Other", "Deep-Other-Unknown"})
CACHE_TAG = "fs500_win10s_nonoverlap"

SUBJECT_SESSIONS: Dict[str, List[str]] = {
    "hup60": ["hup60_ictal1", "hup60_ictal2", "hup60_ictal3", "hup60_interictal1", "hup60_interictal2"],
    "hup112": ["hup112_ictal1", "hup112_ictal2", "hup112_ictal3", "hup112_ictal4", "hup112_ictal5", "hup112_interictal1", "hup112_interictal2"],
    "hup116": ["hup116_ictal1", "hup116_ictal2", "hup116_ictal3", "hup116_interictal1", "hup116_interictal2"],
    "hup117": ["hup117_ictal1", "hup117_ictal2", "hup117_ictal3", "hup117_interictal1", "hup117_interictal2"],
    "hup130": ["hup130_ictal1", "hup130_ictal2", "hup130_ictal3", "hup130_ictal4", "hup130_ictal5", "hup130_interictal1", "hup130_interictal2"],
    "hup133": ["hup133_ictal1", "hup133_ictal2", "hup133_ictal3", "hup133_ictal4", "hup133_ictal5", "hup133_interictal1", "hup133_interictal2"],
    "hup134": ["hup134_ictal1", "hup134_interictal1", "hup134_interictal2"],
    "hup135": ["hup135_ictal1", "hup135_ictal2", "hup135_interictal1", "hup135_interictal2"],
    "hup139": ["hup139_ictal1", "hup139_ictal2", "hup139_ictal3", "hup139_interictal1", "hup139_interictal2"],
    "hup140": ["hup140_ictal1", "hup140_ictal2", "hup140_ictal3", "hup140_interictal1", "hup140_interictal2"],
    "hup141": ["hup141_ictal1", "hup141_ictal2", "hup141_ictal3", "hup141_ictal4", "hup141_ictal5", "hup141_interictal1", "hup141_interictal2"],
    "hup142": ["hup142_ictal1", "hup142_ictal2", "hup142_ictal3", "hup142_interictal1", "hup142_interictal2"],
    "hup144": ["hup144_ictal1", "hup144_ictal2", "hup144_ictal3", "hup144_ictal4", "hup144_ictal5", "hup144_interictal1", "hup144_interictal2"],
    "hup146": ["hup146_ictal1", "hup146_ictal2", "hup146_ictal3", "hup146_interictal1", "hup146_interictal2"],
    "hup148": ["hup148_ictal1", "hup148_ictal2", "hup148_ictal3", "hup148_ictal4", "hup148_ictal5", "hup148_interictal1", "hup148_interictal2"],
    "hup150": ["hup150_ictal1", "hup150_ictal2", "hup150_ictal3", "hup150_ictal4", "hup150_ictal5", "hup150_interictal1", "hup150_interictal2"],
    "hup151": ["hup151_ictal1", "hup151_ictal2", "hup151_ictal3", "hup151_ictal4", "hup151_ictal5", "hup151_interictal1", "hup151_interictal2"],
    "hup157": ["hup157_ictal1", "hup157_ictal2", "hup157_ictal3", "hup157_ictal4", "hup157_ictal5", "hup157_interictal1", "hup157_interictal2"],
    "hup160": ["hup160_ictal1", "hup160_ictal2", "hup160_ictal3", "hup160_interictal1", "hup160_interictal2"],
    "hup162": ["hup162_ictal1", "hup162_ictal2", "hup162_ictal3", "hup162_ictal4", "hup162_ictal5", "hup162_interictal1", "hup162_interictal2"],
    "hup163": ["hup163_ictal1", "hup163_ictal2", "hup163_ictal3", "hup163_interictal1", "hup163_interictal2"],
    "hup164": ["hup164_ictal1", "hup164_ictal2", "hup164_ictal3", "hup164_interictal1", "hup164_interictal2"],
    "hup166": ["hup166_ictal1", "hup166_ictal2", "hup166_interictal1", "hup166_interictal2"],
    "hup171": ["hup171_ictal1", "hup171_ictal2", "hup171_ictal3", "hup171_ictal4", "hup171_interictal1", "hup171_interictal2"],
    "hup172": ["hup172_ictal1", "hup172_ictal2", "hup172_ictal3", "hup172_ictal4", "hup172_ictal5", "hup172_interictal1", "hup172_interictal2"],
    "hup177": ["hup177_ictal1", "hup177_ictal2", "hup177_ictal3", "hup177_interictal1", "hup177_interictal2"],
    "hup179": ["hup179_ictal1", "hup179_ictal2", "hup179_interictal1", "hup179_interictal2"],
    "hup180": ["hup180_ictal1", "hup180_ictal2", "hup180_ictal3", "hup180_ictal4", "hup180_ictal5", "hup180_interictal1", "hup180_interictal2"],
    "hup181": ["hup181_ictal1", "hup181_ictal2", "hup181_ictal3", "hup181_ictal4", "hup181_ictal5", "hup181_interictal1", "hup181_interictal2"],
    "hup185": ["hup185_ictal1", "hup185_ictal2", "hup185_ictal3", "hup185_ictal4", "hup185_ictal5", "hup185_interictal1", "hup185_interictal2"],
    "hup187": ["hup187_ictal1", "hup187_ictal2", "hup187_ictal3", "hup187_ictal4", "hup187_ictal5", "hup187_interictal1", "hup187_interictal2"],
    "hup188": ["hup188_ictal1", "hup188_ictal2", "hup188_ictal3", "hup188_ictal4", "hup188_ictal5", "hup188_interictal1", "hup188_interictal2"],
    "hup190": ["hup190_ictal1", "hup190_ictal2", "hup190_ictal3", "hup190_interictal1", "hup190_interictal2"],
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("preprocess")

_ELECTRODE_REGION_MAP: Dict[str, Dict[str, str]] = {}


def standardize_name(raw) -> str:
    s = (str(raw).replace("[", "").replace("]", "").replace("'", "")
         .replace('"', "").replace("_", "").strip().upper())
    return s


def robust_std(x: np.ndarray) -> float:
    med = np.median(x)
    return float(1.4826 * np.median(np.abs(x - med)))


def notch_filter(signal: np.ndarray, fs: float, freq: float = 60.0,
                 quality: float = 30.0) -> np.ndarray:
    b, a = iirnotch(freq, quality, fs)
    return filtfilt(b, a, signal)


def resample_to_target_fs(signal: np.ndarray, fs_orig: float,
                          fs_target: float = TARGET_FS) -> np.ndarray:
    if abs(fs_orig - fs_target) < 1e-6:
        return signal.astype(np.float64, copy=False)
    src, dst = int(round(fs_orig)), int(round(fs_target))
    g = gcd(src, dst)
    return resample_poly(signal, dst // g, src // g).astype(np.float64)


def segment_data(data: np.ndarray, segment_length: int, threshold: float = OUTLIER_SIGMA,
                 min_segments_for_filtering: int = 40) -> np.ndarray:
    n = len(data) // segment_length
    if n == 0:
        return np.empty((0, segment_length), dtype=np.float32)
    segs = np.array(np.split(data[:n * segment_length], n))
    if n >= min_segments_for_filtering:
        med, sd = np.median(data), robust_std(data)
        lo, hi = med - threshold * sd, med + threshold * sd
        segs = segs[np.all((segs >= lo) & (segs <= hi), axis=1)]
    return segs.astype(np.float32)


def load_region_map(path: str) -> Dict[str, Dict[str, str]]:
    df = pd.read_excel(path)
    out: Dict[str, Dict[str, str]] = {}
    for _, row in df.iterrows():
        try:
            subj = standardize_name(row["Patient_id"])
            elec = standardize_name(row["name"])
            out.setdefault(subj, {})[elec] = str(row["BrainRegion8"])
        except Exception:
            continue
    log.info("region map: %d subjects, %d contacts", len(out),
             sum(len(v) for v in out.values()))
    return out


def get_region(subject: str, electrode: str) -> str:
    key = subject.removeprefix("sub-").upper()
    region = _ELECTRODE_REGION_MAP.get(key, {}).get(electrode)
    if region is None:
        return "unknown"
    return region[:-5] if region.endswith(" Lobe") else region


def resolve_mat_path(data_path: str, subject: str, session: str):
    for cand in (subject, subject.upper(), subject.lower()):
        p = os.path.join(data_path, cand, f"{session}.mat")
        if os.path.exists(p):
            return p
    return None


def load_mat(path: str):
    try:
        import h5py
        with h5py.File(path, "r") as f:
            data = np.array(f["data"])
            channels = [f"channel_{i}" for i in range(data.shape[0])]
            if "channels" in f:
                ch = f["channels"]
                if ch.dtype.kind in ("S", "U"):
                    channels = [c.decode("utf-8") if isinstance(c, bytes) else str(c)
                                for c in ch]
                elif ch.ndim == 2:
                    channels = [c[0].decode("utf-8") if isinstance(c[0], bytes) else str(c[0])
                                for c in ch]
            fs = float(f["sr"][()]) if "sr" in f else 1000.0
        return data, channels, fs
    except Exception:
        pass

    mat = loadmat(path)
    data = mat["data"]
    channels = [f"channel_{i}" for i in range(data.shape[0])]
    if "channels" in mat:
        try:
            flat = mat["channels"].flatten()
            channels = [standardize_name(x[0] if hasattr(x, "__len__") else x)
                        for x in flat]
        except Exception:
            pass
    fs = float(np.ravel(mat.get("sr", mat.get("fs", 1000.0)))[0])
    return data, channels, fs


def preprocess_session(subject: str, session: str, data_path: str,
                       cache_dir: str) -> Dict[str, Dict[str, np.ndarray]]:
    cache_file = os.path.join(cache_dir, f"{subject}_{session}_{CACHE_TAG}.pkl")
    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            cached = pickle.load(f)
        if cached:
            return cached

    mat_path = resolve_mat_path(data_path, subject, session)
    if mat_path is None:
        log.warning("%s: missing %s.mat", session, session)
        return {}

    data, channels, fs = load_mat(mat_path)
    if len(channels) != data.shape[0]:
        channels = [f"channel_{i}" for i in range(data.shape[0])]

    region_data: Dict[str, Dict[str, list]] = {}
    unmapped = 0
    too_short = 0

    for idx, name in enumerate(channels):
        electrode = standardize_name(name)
        region = get_region(subject, electrode)
        if region == "unknown" or region in SKIP_REGIONS:
            unmapped += 1
            continue

        sig = data[idx, :].astype(np.float64)
        for f0 in (60, 120, 180):
            sig = notch_filter(sig, fs, freq=f0)
        sig = resample_to_target_fs(sig, fs, TARGET_FS)
        sig = (sig - sig.mean()) / (sig.std() + 1e-12)
        segs = segment_data(sig, WINDOW_SAMPLES)

        if len(segs) < MIN_SEGMENTS:
            too_short += 1
            continue
        region_data.setdefault(region, {}).setdefault(electrode, []).append(segs)

    result = {region: {elec: np.concatenate(chunks, axis=0)
                       for elec, chunks in elecs.items()}
              for region, elecs in region_data.items()}

    n_seg = sum(a.shape[0] for r in result.values() for a in r.values())
    log.info("%-24s fs=%.0f  contacts=%d  mapped=%d  segments=%d  "
             "(unmapped=%d, too_short=%d)",
             session, fs, len(channels),
             len(channels) - unmapped - too_short, n_seg, unmapped, too_short)

    with open(cache_file, "wb") as f:
        pickle.dump(result, f)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-path', default='',
                    help='raw .mat root: <root>/<subject>/<session>.mat (required)')
    ap.add_argument('--excel',
                    default=os.path.join(PKG, 'data',
                                         'HUP_contacts33_brain_region_labels.xlsx'))
    ap.add_argument('--out', default=os.path.join(PKG, 'data', 'preprocessed_cache'))
    ap.add_argument('--subjects', default='', help='comma separated subset')
    ap.add_argument('--no-session-cache', action='store_true',
                    help='recompute per-session pickles instead of reusing them')
    a = ap.parse_args(argv)
    if not a.data_path or not os.path.isdir(a.data_path):
        ap.error('--data-path must point at the raw .mat root '
                 '(<root>/<subject>/<session>.mat); set RAW_DATA_DIR in '
                 'config.py or pass --raw-data to main.py')

    global _ELECTRODE_REGION_MAP
    _ELECTRODE_REGION_MAP = load_region_map(a.excel)
    os.makedirs(a.out, exist_ok=True)

    subjects = ([s.strip() for s in a.subjects.split(',') if s.strip()]
                if a.subjects else sorted(SUBJECT_SESSIONS))
    all_preprocessed = {}
    for subj in subjects:
        sessions = SUBJECT_SESSIONS.get(subj)
        if sessions is None:
            log.warning('unknown subject %s, skipped', subj)
            continue
        per_subj = {}
        for sess in sessions:
            if a.no_session_cache:
                f = os.path.join(a.out, f"{subj}_{sess}_{CACHE_TAG}.pkl")
                if os.path.exists(f):
                    os.remove(f)
            res = preprocess_session(subj, sess, a.data_path, a.out)
            if res:
                per_subj[sess] = res
        all_preprocessed[subj] = per_subj

    out_path = os.path.join(a.out, 'all_preprocessed_fs500_win10s.pkl')
    with open(out_path, 'wb') as f:
        pickle.dump(all_preprocessed, f, protocol=4)

    n_sess = sum(len(v) for v in all_preprocessed.values())
    n_seg = sum(arr.shape[0]
                for subj in all_preprocessed.values()
                for sess in subj.values()
                for reg in sess.values()
                for arr in reg.values())
    log.info('wrote %s', out_path)
    log.info('subjects=%d  sessions=%d  segments=%d', len(all_preprocessed), n_sess, n_seg)

