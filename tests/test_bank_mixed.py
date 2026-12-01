"""Family exclusion and response-isolation checks for the fixed-bank experiment."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from radiation_pinn import pipeline
from tests import test_pcd_pipeline as fixtures
from validation.fitting import bank_mixed as module
from validation.fitting.learnability_curve import exact_profile, learned_state_hash
from validation.physics.barephysics.pcd_source import load_profile


class BankDesignTests(unittest.TestCase):
    @staticmethod
    def rows():
        return [dict(case_id=f'family{n:04d}_{load}', family_id=f'family{n:04d}',
                     load_ohm=load,bias_v=0.,dose_rate_rad_s=1e10+n,exposure_s=40e-9)
                for n in range(100) for load in (81.3,1e6)]

    def test_declared_groups_exclude_whole_units_and_have_expected_counts(self):
        jobs=module.design_jobs([f'shot{i}' for i in range(21)],self.rows())
        self.assertEqual(len(jobs),221)
        for group,models,real,synthetic,excluded in (
                ('synthetic',100,0,198,2),('mixed_measured',21,20,200,1),
                ('mixed_synthetic',100,21,198,2)):
            selected=[j for j in jobs if j['group']==group]
            self.assertEqual(len(selected),models)
            for job in selected:
                self.assertEqual(job['training_measured_count'],real)
                self.assertEqual(job['training_synthetic_count'],synthetic)
                self.assertEqual(len(job['test_ids']),excluded)
                self.assertFalse(set(job['train_ids']) & set(job['test_ids']))
                if group!='mixed_measured':
                    self.assertFalse(any(k.startswith(job['fold_id']+'_') for k in job['train_ids']))

    def test_bad_or_split_family_metadata_is_rejected(self):
        rows=self.rows()
        rows[0]['dose_rate_rad_s']*=2
        with self.assertRaisesRegex(ValueError,'siblings'):
            module.design_jobs([f'shot{i}' for i in range(21)],rows)


class BankFreezeTests(unittest.TestCase):
    def setUp(self):
        fixtures.PCDPipelineTests.setUp(self)
        self.config=replace(self.config,epochs=1)
        self.real=self.shots[2]
        self.shots=[replace(s,provenance={'family_id':'test_family'}) if i<2 else s
                    for i,s in enumerate(self.shots)]
        copied=self.root/'gaussian.csv'
        self.frames[2].to_csv(copied,index=False)
        self.shots.append(replace(self.real,shot_id='gaussian',csv_path=copied,
                                 provenance={'family_id':'training_family'}))
        self.shots={s.shot_id:s for s in self.shots}
        self.profiles={s.shot_id:module.RadiationProfile.from_dict(load_profile(s)).to_dict()
                       for s in self.shots.values()}
        self.profiles['gaussian']=exact_profile(40e-9,family_id='training_family')
        self.job=dict(id='mixed_synthetic/test_family',group='mixed_synthetic',fold_id='test_family',
            train_ids=['shot2','gaussian'],test_ids=['shot0','shot1'],training_measured_count=1,
            training_synthetic_count=1,holdout_unit='synthetic family')

    def test_guard_rejects_response_but_allows_input_columns(self):
        shot=self.shots['shot0']
        with module.excluded_response_guard([shot]) as audit:
            pd.read_csv(shot.csv_path,usecols=['time1'])
            with self.assertRaisesRegex(ValueError,'Excluded response'):
                pd.read_csv(shot.csv_path,usecols=['time1','Diode'])
            with self.assertRaisesRegex(ValueError,'Excluded response'):
                pd.read_csv(shot.csv_path)
        self.assertEqual(audit['excluded_response_reads'],2)

    def test_sibling_cannot_enter_training_even_if_not_named_in_test_list(self):
        wrong={**self.job,'train_ids':['shot1','shot2'],'test_ids':['shot0']}
        with self.assertRaisesRegex(ValueError,'family'):
            module.validate_job(wrong,self.shots)

    def test_original_bank_checksum_rejects_changed_voltage_even_with_valid_inputs(self):
        original=self.shots['gaussian']
        shot=replace(original,provenance={**original.provenance,
                     'expected_sha256':pipeline.sha256(original.csv_path)})
        module.checked_file_identities({'gaussian':shot})
        frame=pd.read_csv(shot.csv_path)
        frame['Diode']+=1
        frame.to_csv(shot.csv_path,index=False)
        with self.assertRaisesRegex(ValueError,'changed since generation'):
            module.checked_file_identities({'gaussian':shot})

    def test_worker_library_must_match_captured_study(self):
        library=pipeline.resolve_circuit_library(root=self.root)
        document={'source_sha256':{'experimental_setup/netlists/3Diodes.lib':pipeline.sha256(library)}}
        module.verify_live_library(document,root=self.root)
        library.write_text(library.read_text()+'\n* changed fixture\n')
        with self.assertRaisesRegex(ValueError,'Circuit library differs'):
            module.verify_live_library(document,root=self.root)

    def test_heldout_mutation_leaves_mixed_profile_training_and_both_predictions_unchanged(self):
        before=self.root/'results'/'before'
        module.train_job(self.job,self.shots,self.profiles,self.config,before,root=self.root)
        for identity in self.job['test_ids']:
            shot=self.shots[identity]
            frame=pd.read_csv(shot.csv_path)
            frame['Diode']=np.where(np.arange(len(frame))%2,np.nan,1e12)
            frame.to_csv(shot.csv_path,index=False)
        after=self.root/'results'/'after'
        module.train_job(self.job,self.shots,self.profiles,self.config,after,root=self.root)
        a,b=[pipeline.load_checkpoint(x/'model/checkpoint.pt') for x in (before,after)]
        self.assertEqual(a['preprocessing'],b['preprocessing'])
        self.assertEqual(a['history'],b['history'])
        self.assertEqual(a['radiation_profiles']['gaussian'],self.profiles['gaussian'])
        self.assertEqual(a['radiation_profiles']['shot2'],self.profiles['shot2'])
        for key in a['model_state']:
            torch.testing.assert_close(a['model_state'][key],b['model_state'][key],rtol=0,atol=0)
        for identity in self.job['test_ids']:
            capsule=pipeline.load_checkpoint(before/'predictions'/identity/'checkpoint.pt')
            self.assertEqual(learned_state_hash(a),learned_state_hash(capsule))
            with np.load(before/'predictions'/identity/'prediction.npz') as x, np.load(after/'predictions'/identity/'prediction.npz') as y:
                for key in x.files:
                    np.testing.assert_array_equal(x[key],y[key])

    def test_scoring_does_not_open_response_when_any_job_is_unfrozen(self):
        study=self.root/'results'/'unfrozen'
        pipeline.write_json(study/'inputs.json',{})
        pipeline.write_json(study/'bank_mixed.json',dict(jobs=[self.job],source_sha256={},
            inputs_sha256=pipeline.sha256(study/'inputs.json')))
        with patch.object(module,'load_response',side_effect=AssertionError('Target read before barrier')):
            with self.assertRaises(FileNotFoundError):
                module.score_study(study,root=self.root)


if __name__=='__main__':
    unittest.main()
