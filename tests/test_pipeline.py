"""Scientific boundary tests using synthetic complete shots, never real held-out data."""
from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from radiation_pinn.data import Shot
from radiation_pinn.pipeline import (RunConfig, train_fold, load_checkpoint, predict_checkpoint,
    evaluate_fold, fit_preprocessing, proxy_current, semantic_model_hash, safe_output, verify_frozen)
from radiation_pinn.metrics import waveform_metrics


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        (self.root/'netlists').mkdir()
        source=Path(__file__).resolve().parents[1]/'netlists/3Diodes.lib'
        shutil.copyfile(source,self.root/'netlists/3Diodes.lib')
        self.shots=[]
        for k in range(3):
            t=np.linspace(-1e-7,6e-7,71+k)
            bias=-5.25 if k==1 else 0.
            v=.03+.01*bias + (1. if bias else -1.)*.015*(k+1)*np.where(t>0,np.exp(-np.maximum(t,0)/1e-7),0.)
            path=self.root/f'shot{k}.csv'
            np.savetxt(path,np.column_stack([t,v]),delimiter=',',header='time,Diode',comments='')
            self.shots.append(Shot(f'shot{k}','SMAJ400A',path,'time','Diode',1e8*(k+1),4e-8,bias,81.3))
        self.config=RunConfig(epochs=2,samples_per_shot=12,collocation_per_shot=6,checkpoint_every=1,
                              model={'hidden':6,'depth':1},calibrate_observation=True).validate()

    def tearDown(self): self.tmp.cleanup()

    def test_response_mutation_cannot_change_training_prediction_or_pwl(self):
        from radiation_pinn import pipeline
        real_loader=pipeline.load_response
        accessed=[]
        def guarded(shot):
            accessed.append(shot.shot_id)
            if shot.shot_id=='shot0': raise AssertionError('Held-out response opened before freeze')
            return real_loader(shot)
        with patch.object(pipeline,'load_response',side_effect=guarded):
            a=train_fold(self.shots,'shot0',self.config,self.root/'first',root=self.root)
        self.assertNotIn('shot0',accessed)
        original=np.loadtxt(self.shots[0].csv_path,delimiter=',',skiprows=1)
        original[:,1]=np.where(np.arange(len(original))%2,np.nan,1e12)
        np.savetxt(self.shots[0].csv_path,original,delimiter=',',header='time,Diode',comments='')
        with patch.object(pipeline,'load_response',side_effect=guarded):
            b=train_fold(self.shots,'shot0',self.config,self.root/'second',root=self.root)
        cpa,cpb=load_checkpoint(a/'checkpoint.pt'),load_checkpoint(b/'checkpoint.pt')
        self.assertEqual(cpa['model_sha256'],cpb['model_sha256'])
        self.assertEqual(cpa['preprocessing'],cpb['preprocessing'])
        self.assertEqual(cpa['source_calibration'],cpb['source_calibration'])
        signs={v['bias_v']:v['sign'] for v in cpa['source_calibration']['bias_groups']}
        self.assertEqual(signs,{0.:-1.,-5.25:1.})
        for key,value in cpa['model_state'].items():
            torch.testing.assert_close(value,cpb['model_state'][key],rtol=0,atol=0)
        for key in ('time_s','current_a','baseline_a'):
            np.testing.assert_array_equal(np.load(a/'prediction.npz')[key],np.load(b/'prediction.npz')[key])
        self.assertEqual((a/'pulse.txt').read_bytes(),(b/'pulse.txt').read_bytes())

    def test_checkpoint_inference_needs_no_data_files_and_freeze_is_enforced(self):
        fold=train_fold(self.shots,'shot0',self.config,self.root/'run',root=self.root)
        cp=load_checkpoint(fold/'checkpoint.pt')
        from radiation_pinn import pipeline
        with patch.object(pipeline,'load_response',side_effect=AssertionError('Response access')),patch.object(pipeline,'load_time_grid',side_effect=AssertionError('CSV access')):
            t,p,b=predict_checkpoint(cp)
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(np.all(p[t<=0]==0))
        self.assertEqual(cp['training_shots'],['shot1','shot2'])
        evaluate_fold(fold,self.shots[0])
        with (fold/'pulse.txt').open('a') as f: f.write('\n')
        with self.assertRaisesRegex(ValueError,'Frozen'):
            evaluate_fold(fold,self.shots[0])

    def test_resume_matches_uninterrupted_at_exact_same_epoch(self):
        from radiation_pinn import pipeline
        full=train_fold(self.shots,'shot0',self.config,self.root/'full',root=self.root)
        original_save=pipeline.save_checkpoint
        def interrupt_after_one(path,value):
            original_save(path,value)
            if Path(path).name=='latest.pt' and value['completed_epochs']==1:
                raise RuntimeError('simulated interruption after durable checkpoint')
        with patch.object(pipeline,'save_checkpoint',side_effect=interrupt_after_one):
            with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
                train_fold(self.shots,'shot0',self.config,self.root/'resume',root=self.root)
        resumed=train_fold(self.shots,'shot0',self.config,self.root/'resume',root=self.root,resume=True)
        a,b=load_checkpoint(full/'checkpoint.pt'),load_checkpoint(resumed/'checkpoint.pt')
        self.assertEqual(a['model_sha256'],b['model_sha256'])
        self.assertEqual(a['history'],b['history'])

    def test_dc_reference_is_training_only_and_conditioned_on_bias(self):
        from radiation_pinn.data import load_response
        shots=self.shots[1:]
        responses=[load_response(s) for s in shots]
        pre=fit_preprocessing(shots,responses)
        np.testing.assert_allclose(pre['voltage_reference']['coefficients_V'],[.03,.01],atol=1e-12)
        self.assertNotIn('shot0',pre['fitted_on_shots'])
        for shot,(t,v) in zip(shots,responses):
            self.assertLess(float(np.max(np.abs(proxy_current(shot,v,pre)[t<0]))),1e-14)

    def test_mixed_diodes_and_single_shot_are_not_loocv(self):
        with self.assertRaisesRegex(ValueError,'at least two'):
            train_fold(self.shots[:1],'shot0',self.config,self.root/'single',root=self.root)
        bad=[self.shots[0],replace(self.shots[1],diode='OTHER')]
        with self.assertRaisesRegex(ValueError,'one diode'):
            train_fold(bad,'shot0',self.config,self.root/'mixed',root=self.root)

    def test_output_paths_reject_protected_and_external_destinations(self):
        for path in [self.root/'data'/'bad',self.root.parent/'escape']:
            with self.assertRaises(ValueError): safe_output(path,self.root)

    def test_resume_rejects_changed_training_conditions_and_zero_dose_is_clear(self):
        train_fold(self.shots,'shot0',self.config,self.root/'resume_check',root=self.root)
        changed=[self.shots[0],replace(self.shots[1],load_ohm=100.),self.shots[2]]
        with self.assertRaisesRegex(ValueError,'conditions/preprocessing'):
            train_fold(changed,'shot0',self.config,self.root/'resume_check',root=self.root,resume=True)
        zero=[self.shots[0],replace(self.shots[1],dose_rate_rad_s=0.)]
        with self.assertRaisesRegex(ValueError,'positive dose'):
            train_fold(zero,'shot0',self.config,self.root/'zero',root=self.root)

    def test_evaluation_rejects_changed_heldout_metadata(self):
        fold=train_fold(self.shots,'shot0',self.config,self.root/'metadata',root=self.root)
        with self.assertRaisesRegex(ValueError,'conditions changed'):
            evaluate_fold(fold,replace(self.shots[0],polarity=-1.))

    def test_metrics_are_defined_and_constant_signal_nrmse_is_null(self):
        t=np.array([-1.,0.,2.])*1e-6
        y=np.array([0.,1.,0.]);p=np.array([0.,.5,0.])
        m=waveform_metrics(t,y,p)
        self.assertAlmostEqual(m['rmse_A'],np.sqrt(.25/3))
        self.assertAlmostEqual(m['charge_error_C'],.75e-6)
        self.assertIsNone(m['peak_time_error_s'])
        constant=waveform_metrics(t,np.ones(3),np.zeros(3))
        self.assertIsNone(constant['nrmse_range'])
        self.assertFalse(constant['nrmse_defined'])


if __name__=='__main__': unittest.main()
