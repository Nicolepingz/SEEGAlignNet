# -*- coding: utf-8 -*-
"""Internal training components dispatched through main.py.

preprocess builds the raw-recording cache; brain_region_functional_alignment
provides the objective and sampler; cross_patient_training runs the supplied
three-patient experiment; leave_one_patient_out schedules full-cache training.
"""
