# SEEGAlignNet

Data Link : https://pan.quark.cn/s/fd0d440d3a78

**Patient-Independent SEEG Seizure Detection via Brain-Region Functional Alignment and Dual-View Graph Learning**

PyTorch implementation of the accompanying manuscript. SEEGAlignNet learns brain-region-aligned SEEG representations across patients and combines functional and structural graph views for seizure detection.

![SEEGAlignNet pipeline](fig/SEEGAlignNet_pipeline.jpeg)

*Figure 1. Overview of SEEGAlignNet. (A) Heterogeneous SEEG input and preprocessing; (B) brain-region functional alignment encoder; (C) dual-view dynamic graph attention detector.*

> **Note:** The package ships released weights for the **full 33-patient LOPO cohort**. The default command runs inference with the released encoders and detectors and reproduces the manuscript Table II (ACC 84.25% / AUROC 89.64%). It does **not** retrain; full-cohort retraining requires the authorized raw recordings.

## Dataset

- `data/demo_<patient>.npz` for all 33 held-out patients (hup60 … hup190): every 10 s window used for that patient in its LOPO round, **5171 windows total** (500 Hz, at most 64 contacts). Fields: `x` (N × 64 × 5000), `mask`, `adj`, `label` (interictal=0, ictal=1), `session`.
- `checkpoints/stage1/<patient>_supcon_knn.pt`: 33 released alignment encoders.
- `checkpoints/stage2/<patient>/fold_<k>/best_model.pt`: 165 released detectors (33 patients × 5 inner folds).
- `results/calibration.json`: per-patient temperature (five folds) and development-OOF Youden-J threshold for all 33 patients.
- `results/predictions/*.csv`: archived per-window predictions for all 33 patients; `results/reported_33patients.json` holds the reference metrics.
- `data/HUP_contacts33_brain_region_labels.xlsx`: contact-to-brain-region labels used by preprocessing.
- The full 33-patient raw recordings and the 21 GB preprocessed cache are **not** distributed. Full-cohort training requires authorized access to the raw MAT recordings or a compatible complete cache.


## Environment

Use Python 3.11. From this directory, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

PyTorch ≥ 2.0 is required. CPU is supported; CUDA is selected automatically when available. The versions in `requirements.txt` are compatibility targets, not a verified environment for reproducing the paper's experiments.

## How to run

Run the following commands from this directory. `main.py` is the user-facing entry point; use `python main.py --help` for all options.

### 1. Reproduce the 33-patient detection results (default)

```bash
python main.py
```

Each of the 33 patients is a real leave-one-patient-out round: the frozen encoder embeds every window/contact segment, the five fold detectors score the same windows, fold probabilities are averaged, temperature-calibrated and patient-standardised, and the development-OOF Youden-J threshold is applied. **Nothing is trained.** The printed per-patient scores and the patient-macro mean match the manuscript Table II (ACC 84.25 ± 16.66 / AUROC 89.64 ± 16.54). The file `results/demo_detection/demo_metrics.json` stores the full table.

To run a subset of patients:

```bash
python main.py --patients hup135,hup60
```

### 2. Prepare the full cohort (authorized data only)

Arrange recordings as `<raw-data>/<patient>/<session>.mat` and build the cache:

```bash
python main.py --mode preprocess --raw-data /path/to/recordings
```

The cache is written under `data/preprocessed_cache/`. Skip this step if you already have a compatible complete cache.

### 3. Train leave-one-patient-out (full cohort only)

```bash
python main.py --mode train_leave_one_patient_out --cache /path/to/all_preprocessed_fs500_win10s.pkl
```

This reproduces the paper's splits: each round holds one patient out and divides the other 32 into **25 training / 7 validation** patients (patient-disjoint, region-stratified, seed 42; some rounds use 26/6 depending on region coverage), exactly matching `data_splits/<patient>/split_info.json` of the original project. Detection uses 5 patient-grouped, label-stratified inner folds and defaults to 50 alignment and 100 detection epochs. Encoder checkpoints are selected on the patient-macro region k-NN balanced accuracy (evaluated every 5 epochs, EMA-smoothed, patience 10), matching the original training script. The run requires the full cohort; the shipped test windows are not a substitute.

### 4. Check the archived paper predictions (no training)

```bash
python main.py --mode evaluate
```

This checks the 33-patient prediction CSVs against `results/reported_33patients.json`. It **only recomputes metrics**: no model is loaded and no inference or training takes place.

### Summary of commands

```bash
# Install dependencies
python -m pip install -r requirements.txt

# Reproduce the 33-patient detection results with released weights (default)
python main.py

# Full-cohort retraining requires authorized raw data or a complete cache
python main.py --mode preprocess --raw-data /path/to/recordings
python main.py --mode train_leave_one_patient_out --cache /path/to/all_preprocessed_fs500_win10s.pkl

# Check the archived 33-patient predictions without training
python main.py --mode evaluate
```

The default demo and the full-cohort LOPO pipeline use the same 33 held-out test sets, so the demo output reproduces the manuscript metrics. `--mode train_cross_patient` retrains the 115-window three-patient sample for code demonstration only.

## Reported results

Patient-macro performance of the manuscript under the 33-patient LOPO protocol (Table II of the paper), each held-out patient scored once with the development-OOF Youden-J threshold:

| Metric | Mean ± SD | Best fold |
|---|---|---|
| ACC | 84.25 ± 16.66 | 88.55 |
| PRE | 91.90 ± 13.15 | 94.72 |
| SEN | 81.67 ± 20.47 | 86.72 |
| SPE | 88.45 ± 18.72 | 91.48 |
| F1 | 85.47 ± 16.12 | 90.27 |
| Kappa | 0.681 ± 0.331 | 0.763 |
| AUROC | 89.64 ± 16.54 | 94.62 |
| AUPRC | 94.45 ± 9.67 | 96.70 |

All values are percentages except Kappa. Pooled (label-level rather than patient-macro) ACC and AUROC are 83.21% and 78.27%. Relative to a fixed 0.5 threshold, the development-OOF rule raises ACC from 83.60% to 84.25% and SPE from 85.92% to 88.45%, while SEN drops from 82.68% to 81.67%.

These are the manuscript's numbers; the default `python main.py` reproduces this table (patient-macro mean ± SD) end to end with the released weights. `python main.py --mode evaluate` re-scores the archived CSVs without running inference.

## Repository

Source code is organized under `dataset/` (data loading), `models/` (alignment encoder and detector), `trainer/` (training and preprocessing), `tester/` (demo inference, archived verification and visualization), and `utils/` (model loading and metric helpers). Defaults and output paths are defined in `config.py`.
