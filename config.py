# -*- coding: utf-8 -*-
"""Runtime defaults for the SEEGAlignNet entry point."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODE = "demo_detection"
MODES = ("demo_detection", "train_cross_patient", "train_leave_one_patient_out",
         "evaluate", "preprocess")

PREDICTIONS_DIR = ROOT / "results" / "predictions"
RESULTS_DIR = ROOT / "results"
CHECKPOINT_DIR = ROOT / "checkpoints"

# 默认演示：33 名留出患者的真实推理（随包权重 + calibration.json）。
DEMO_PATIENTS = ("hup60,hup112,hup116,hup117,hup130,hup133,hup134,hup135,hup139,hup140,"
                 "hup141,hup142,hup144,hup146,hup148,hup150,hup151,hup157,hup160,hup162,"
                 "hup163,hup164,hup166,hup171,hup172,hup177,hup179,hup180,hup181,hup185,"
                 "hup187,hup188,hup190")
DEMO_DATA_DIR = ROOT / "data"
DEMO_CHECKPOINT_DIR = CHECKPOINT_DIR
DEMO_CALIBRATION = RESULTS_DIR / "calibration.json"
DEMO_RESULTS_DIR = RESULTS_DIR / "demo_detection"

# 随包三患者、115窗；不是完整队列复现。
DATA_FILE = ROOT / "data" / "hup163_hup164_hup133_small_train.npz"
CROSS_PATIENTS = "hup163,hup164,hup133"
CROSS_PATIENT_ALIGNMENT_EPOCHS = 30
CROSS_PATIENT_DETECTION_EPOCHS = 40

# 完整33人训练需要授权原始数据或完整预处理缓存。
RAW_DATA_DIR = ROOT / "raw_data"
CACHE_DIR = ROOT / "data" / "preprocessed_cache"
LOPO_CACHE = CACHE_DIR / "all_preprocessed_fs500_win10s.pkl"
LOPO_CHECKPOINT_DIR = CHECKPOINT_DIR / "leave_one_patient_out"
LOPO_RESULTS_DIR = RESULTS_DIR / "leave_one_patient_out"
LOPO_ALIGNMENT_EPOCHS = 50
LOPO_DETECTION_EPOCHS = 100

DEVICE = "auto"


def device() -> str:
    if DEVICE != "auto":
        return DEVICE
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"
