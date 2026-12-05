# -*- coding: utf-8 -*-
"""Dataset utilities: npz loading, patient selection, normalisation, adjacency.

The implementation lives in :mod:`dataset.seeg_windows`; ``trainer`` and ``tester``
both import from here so the npz schema is defined in exactly one place.
"""
from dataset.seeg_windows import (  # noqa: F401
    MAX_CHANNELS,
    REGIONS,
    REGION_TO_IDX,
    build_struct_adj,
    load_windows,
    normalize_signal,
    precompute_encoder_features,
    select_patient,
    select_top_electrodes,
)

__all__ = [
    "MAX_CHANNELS", "REGIONS", "REGION_TO_IDX", "build_struct_adj", "load_windows",
    "normalize_signal", "precompute_encoder_features", "select_patient",
    "select_top_electrodes",
]
