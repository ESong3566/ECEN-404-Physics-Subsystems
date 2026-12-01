"""End-to-end PCD fold isolation, self-contained inference and voltage gradients."""
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import replace
from io import StringIO
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from validation.physics.barephysics.pcd_source import load_profile
from radiation_pinn import pipeline
from radiation_pinn.data import Shot, load_response
from radiation_pinn.physics import ModelConfig, RadiationPINN
from radiation_pinn.radiation_input import RadiationProfile
from radiation_pinn.pipeline import (RunConfig, load_checkpoint, predict_voltage_checkpoint,
                                     semantic_model_hash, train_fold)
from radiation_pinn.voltage_circuit import CircuitConfig, SMAJ400ACircuit
from radiation_pinn.voltage_training import initialize_current, make_batches, voltage_loss


SCRATCH = pipeline.PROJECT_ROOT/'results'/'_checks'/'pcd_pipeline'


class PCDPipelineTests(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='synthetic_', dir=SCRATCH)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        (self.root/'netlists').mkdir()
        shutil.copyfile(pipeline.PROJECT_ROOT/'experimental_setup'/'netlists'/'3Diodes.lib', self.root/'netlists'/'3Diodes.lib')
        self.shots = []
        self.frames = []
        for index in range(3):
            time = np.arange(-100., 300.01, 2.)*1e-9
            pcd = (1.+.1*index)*np.exp(-.5*((time-30e-9)/(14e-9+index*1e-9))**2)
            bias = -5.25 if index == 1 else 0.
            direction = 1. if bias else -1.
            voltage = direction*.02*(index+1)*np.exp(-.5*((time-36e-9)/26e-9)**2)
            frame = pd.DataFrame({'time1': time, 'Diode': voltage, 'time2': time, 'PCD3_B': pcd})
            path = self.root/f'shot{index}.csv'
            frame.to_csv(path, index=False)
            self.frames.append(frame)
            self.shots.append(Shot(f'shot{index}', 'SMAJ400A', path, 'time1', 'Diode',
                                   1e8*(index+1), 40e-9, bias, 81.3))
        self.config = RunConfig(target_mode='voltage', circuit_mode='report-node',
            calibrate_observation=False, epochs=2, samples_per_shot=8,
            collocation_per_shot=4, checkpoint_every=1, prediction_grid_points=16,
            baseline_template_points=16, data_weight=10., physics_weight=.1,
            model={'hidden': 4, 'depth': 1, 'radiation_input': 'pcd',
                   'area_initial_cm2': 1e-4, 'area_min_cm2': 1e-6, 'area_max_cm2': 1e-2}).validate()


    def train(self, name, *, resume=False):
        with redirect_stdout(StringIO()):
            return train_fold(self.shots, 'shot0', self.config,
                              self.root/'results'/name, root=self.root, resume=resume)


    @staticmethod
    def arrays(fold):
        with np.load(fold/'prediction.npz', allow_pickle=False) as saved:
            return {key: saved[key].copy() for key in saved.files}


