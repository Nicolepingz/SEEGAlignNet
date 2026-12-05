# -*- coding: utf-8 -*-
"""SEEGAlignNet's sole user entry point.

The default runs the five-patient seizure-detection demo with the released
stage-1 encoders and stage-2 fold detectors: no training, no stage-1 figure.
Other modes train the pipeline, preprocess raw recordings or verify the
archived prediction CSVs. Runtime defaults live in config.py.
"""
import argparse
import sys
import traceback
from pathlib import Path

import config
from dataset.seeg_windows import MissingInput, require_input


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='SEEGAlignNet (defaults: config.py)')
    parser.add_argument('--mode', choices=config.MODES, default=config.MODE,
                        help=f'run mode (default: {config.MODE})')
    parser.add_argument('--data', help='SEEG window NPZ for cross-patient training')
    parser.add_argument('--device', help='cpu or cuda')
    parser.add_argument('--epochs-alignment', type=int, help='alignment epochs (defaults in config.py)')
    parser.add_argument('--epochs-detection', type=int, help='detection epochs (defaults in config.py)')
    parser.add_argument('--predictions', help='prediction CSV directory for evaluate (not model inference)')
    parser.add_argument('--allow-partial', action='store_true',
                        help='score an explicit partial CSV set without cohort verification')
    parser.add_argument('--raw-data', help='raw MAT directory for preprocess')
    parser.add_argument('--cache', help='full cohort cache for train_leave_one_patient_out')
    parser.add_argument('--checkpoint-root', help='new training weights root (defaults in config.py)')
    parser.add_argument('--result-root', help='new figures, metrics and predictions root')
    parser.add_argument('--patients', help='comma-separated demo patients for demo_detection')
    return parser.parse_args(argv)


def dispatch(args, device):
    if args.mode == 'demo_detection':
        from tester import demo_detection
        out = demo_detection.main([
            '--patients', args.patients or config.DEMO_PATIENTS,
            '--data-dir', str(config.DEMO_DATA_DIR),
            '--checkpoint-root', str(args.checkpoint_root or config.DEMO_CHECKPOINT_DIR),
            '--calibration', str(config.DEMO_CALIBRATION),
            '--result-root', str(args.result_root or config.DEMO_RESULTS_DIR),
            '--device', device,
        ])
        return [('demo metrics', Path(args.result_root or config.DEMO_RESULTS_DIR) / 'demo_metrics.json')]

    if args.mode == 'evaluate':
        from tester import evaluate_predictions
        argv = ['--predictions', str(args.predictions or config.PREDICTIONS_DIR)]
        if args.allow_partial:
            argv.append('--allow-partial')
        evaluate_predictions.main(argv)
        return [('metrics report', 'terminal (no files written)')]

    if args.mode == 'train_cross_patient':
        data = require_input('SEEG window NPZ', args.data or config.DATA_FILE,
                             'DATA_FILE', 'set DATA_FILE or pass --data <windows.npz>')
        from trainer import cross_patient_training
        alignment = (args.epochs_alignment if args.epochs_alignment is not None
                     else config.CROSS_PATIENT_ALIGNMENT_EPOCHS)
        detection = (args.epochs_detection if args.epochs_detection is not None
                     else config.CROSS_PATIENT_DETECTION_EPOCHS)
        ckpt_root = Path(args.checkpoint_root or config.CHECKPOINT_DIR / 'cross_patient')
        result_root = Path(args.result_root or config.RESULTS_DIR / 'cross_patient')
        cross_patient_training.main([
            '--data', str(data), '--checkpoint-root', str(ckpt_root),
            '--result-root', str(result_root), '--patients', config.CROSS_PATIENTS,
            '--epochs-alignment', str(alignment), '--epochs-detection', str(detection),
            '--device', device,
        ])
        return [('cross-patient checkpoints', ckpt_root), ('cross-patient results', result_root)]

    if args.mode == 'train_leave_one_patient_out':
        cache = require_input('full cohort cache', args.cache or config.LOPO_CACHE,
                              'LOPO_CACHE', 'with authorized raw data, set RAW_DATA_DIR '
                              'and run python main.py --mode preprocess, or pass --cache')
        from trainer import leave_one_patient_out
        alignment = (args.epochs_alignment if args.epochs_alignment is not None
                     else config.LOPO_ALIGNMENT_EPOCHS)
        detection = (args.epochs_detection if args.epochs_detection is not None
                     else config.LOPO_DETECTION_EPOCHS)
        ckpt_root = Path(args.checkpoint_root or config.LOPO_CHECKPOINT_DIR)
        result_root = Path(args.result_root or config.LOPO_RESULTS_DIR)
        leave_one_patient_out.main([
            '--cache', str(cache), '--component', 'both',
            '--epochs-alignment', str(alignment), '--epochs-detection', str(detection),
            '--checkpoint-root', str(ckpt_root), '--result-root', str(result_root),
            '--device', device,
        ])
        return [('LOPO checkpoints', ckpt_root), ('LOPO results', result_root)]

    raw_dir = Path(args.raw_data or config.RAW_DATA_DIR)
    if not raw_dir.is_dir():
        raise MissingInput('raw MAT directory', raw_dir, 'RAW_DATA_DIR',
                           'provide authorized recordings as <RAW_DATA_DIR>/<patient>/<session>.mat')
    from trainer import preprocess
    preprocess.main(['--data-path', str(raw_dir), '--out', str(config.CACHE_DIR)])
    return [('preprocessed cohort cache', config.CACHE_DIR)]


def main(argv=None):
    args = parse_args(argv)
    device = args.device or config.device()
    print('SEEGAlignNet | Brain-Region Functional Alignment and Dual-View Graph Learning')
    print(f'Project: {config.ROOT}\nMode: {args.mode}\nDevice: {device}')
    try:
        outputs = dispatch(args, device)
    except MissingInput as exc:
        print(f'[missing input] {exc.label}\n  path: {exc.path}\n'
              f'  config key: {exc.config_key} (config.py)\n  fix: {exc.fix}', file=sys.stderr)
        return 1
    except SystemExit as exc:
        if exc.code in (None, 0):
            return 0
        print(f'[stopped] {exc.code}', file=sys.stderr)
        return 1
    except Exception:
        traceback.print_exc()
        return 1

    for label, path in outputs:
        print(f'  {label}: {path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
