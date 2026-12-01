"""Transparent native-inference repair of an already scored paired study.

Training is never repeated. The original study remains immutable; only the
requested prediction grid changes in copied checkpoints under a fresh name.
This is a numerical repair after inspecting a failure, not a new blind trial.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import struct

import numpy as np
import pandas as pd
import torch

from radiation_pinn import pipeline
from radiation_pinn.data import Shot, load_time_grid
from radiation_pinn.voltage_training import circuit_from_checkpoint
from . import mixed_data

ROOT = pipeline.PROJECT_ROOT
KIND = 'paired-native-inference-replay-v1'
ALLOWED_CHECKPOINT_CHANGES = frozenset({'requested_time_s', 'prediction_grid'})
SOURCE_FILES = (
    'validation/fitting/mixed_replay.py', 'validation/fitting/mixed_data.py',
    'radiation_pinn/pipeline.py', 'radiation_pinn/data.py', 'radiation_pinn/sampling.py',
    'radiation_pinn/baseline.py', 'radiation_pinn/voltage_circuit.py',
    'radiation_pinn/voltage_training.py', 'PINN/physics.py', 'PINN/radiation_input.py',
    'radiation_pinn/physics.py', 'radiation_pinn/radiation_input.py', 'project_paths.py',
    'experimental_setup/netlists/3Diodes.lib',
)
SCOPE = ('Numerical inference repair after the original targets were scored. '
         'No retraining, new model selection, response alignment, amplitude scaling or changed target values. '
         'Only requested-time metadata differs; this is not a new untouched held-out trial.')


def _json(path):
    return json.loads(Path(path).read_text())


def _path(folder, name):
    folder=Path(folder).resolve()
    relative=Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Lineage artifacts must stay within their declared directory')
    path=folder/relative
    if any(part.is_symlink() for part in (path,*path.parents) if part!=folder and part.is_relative_to(folder)):
        raise ValueError('Lineage artifacts must not use symbolic links')
    if not path.resolve().is_relative_to(folder) or not path.is_file():
        raise ValueError('Missing or escaped lineage artifact')
    return path


def inventory(folder):
    folder=Path(folder).resolve()
    result={}
    for path in sorted(folder.rglob('*')):
        if path.is_symlink():
            raise ValueError('A source study must not contain symbolic links')
        if path.is_file():
            result[path.relative_to(folder).as_posix()]=pipeline.sha256(path)
    return result


def _copy(source, destination):
    source=Path(source); destination=Path(destination)
    if source.is_symlink() or not source.is_file():
        raise ValueError('Lineage copying requires regular files')
    destination.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,destination)
    if pipeline.sha256(source)!=pipeline.sha256(destination):
        raise ValueError('Lineage copy changed bytes')


def exact_equal(left, right):
    """Recursive, dtype-sensitive equality, including optimizer/RNG tensors."""
    if type(left) is not type(right):
        return False
    if isinstance(left,torch.Tensor):
        return (left.dtype==right.dtype and left.shape==right.shape
                and left.detach().cpu().contiguous().numpy().tobytes()==right.detach().cpu().contiguous().numpy().tobytes())
    if isinstance(left,np.ndarray):
        return left.dtype==right.dtype and left.shape==right.shape and left.tobytes()==right.tobytes()
    if isinstance(left,dict):
        return left.keys()==right.keys() and all(exact_equal(value,right[key]) for key,value in left.items())
    if isinstance(left,(list,tuple)):
        return len(left)==len(right) and all(exact_equal(a,b) for a,b in zip(left,right))
    if isinstance(left,float):
        return struct.pack('!d',left)==struct.pack('!d',right)
    return left==right


def verify_training_unchanged(parent, replay):
    if parent.keys()!=replay.keys():
        raise ValueError('Replay checkpoint fields differ from its training parent')
    for key in parent:
        if key not in ALLOWED_CHECKPOINT_CHANGES and not exact_equal(parent[key],replay[key]):
            raise ValueError(f'Replay changed immutable training state: {key}')
    if parent['model_sha256']!=replay['model_sha256']:
        raise ValueError('Replay changed the trained semantic model identity')


def requested_grid(checkpoint, measured_times, synthetic_times):
    full=mixed_data.paired_requested_times(measured_times,synthetic_times)
    exposure=checkpoint['heldout_conditions']['exposure_s']
    selected=full[pipeline.select_time_indices(full,exposure,checkpoint['run_config']['prediction_grid_points'])]
    profile=pipeline.radiation_profile_from_checkpoint(checkpoint)
    requested=circuit_from_checkpoint(checkpoint).integration_grid(
        selected,exposure,**pipeline.radiation_grid_options(profile))
    metadata=dict(original_distinct_times=len(full),exported_times=len(requested),
        method='Measured time interior with paired support envelope; original bounded sampling and native circuit grid',
        requested_times_policy=mixed_data.REQUEST_GRID_POLICY)
    return full,requested,metadata


def _target_hashes(parent, document, checkpoints):
    """Recover original target identities from the other folds' training hashes."""
    result={}
    ids=document['protocol']['cohort_shot_ids']
    for kind,field in (('measured','measured_shots'),('synthetic','synthetic_shots')):
        for row in document['protocol'][field]:
            shot=Shot(**row); alias=shot.shot_id+'_'+kind
            hashes={checkpoints[sid]['training_file_sha256'][alias] for sid in ids if sid!=shot.shot_id}
            if len(hashes)!=1 or pipeline.sha256(shot.csv_path) not in hashes:
                raise ValueError('Original paired target bytes differ from training identities')
            result[alias]=dict(path=str(shot.csv_path),sha256=next(iter(hashes)))
    return result


def verify_replay_lineage(study, document, *, root=ROOT):
    """Return additional barrier identities after exact parent/grid verification."""
    study=pipeline.safe_native_output(study,root)
    declaration=document.get('inference_replay',{})
    if (declaration.get('kind')!=KIND or declaration.get('policy_id')!=mixed_data.REQUEST_GRID_POLICY
            or declaration.get('parent_targets_previously_scored') is not True
            or declaration.get('scope')!=SCOPE):
        raise ValueError('Invalid numerical replay declaration')
    parent=pipeline.safe_native_output(Path(root)/declaration['parent_study'],root)
    if parent==study or parent.is_relative_to(study) or study.is_relative_to(parent):
        raise ValueError('Replay needs a distinct sibling parent study')
    parent_document=_json(_path(parent,'mixed_data.json'))
    if parent_document.get('inference_replay') or parent_document.get('status')!='completed':
        raise ValueError('Replay parent must be an original completed training study')
    if pipeline.sha256(parent/'mixed_data.json')!=declaration['parent_document_sha256']:
        raise ValueError('Original parent declaration changed')
    mixed_data.verify_study(parent,root=root)
    if (document['protocol']!=parent_document['protocol'] or document['source_sha256']!=parent_document['source_sha256']
            or document['folds']!=parent_document['folds']):
        raise ValueError('Replay changed the original training protocol, sources or fold records')
    manifest_path=_path(study,'replay_manifest.json')
    if pipeline.sha256(manifest_path)!=declaration['replay_manifest_sha256']:
        raise ValueError('Replay manifest changed')
    manifest=_json(manifest_path)
    if manifest.get('kind')!=KIND or manifest.get('policy_id')!=mixed_data.REQUEST_GRID_POLICY:
        raise ValueError('Invalid replay artifact manifest')
    ids=document['protocol']['cohort_shot_ids']
    required={'replay_policy.json','replay_provenance.json','parent_inventory.json','parent_training/mixed_data.json'}
    for sid in ids:
        required.update({f'folds/{sid}/replay_lineage.json',f'folds/{sid}/input_times.npz',
            f'parent_training/folds/{sid}/checkpoint.pt',f'parent_training/folds/{sid}/frozen.json',
            f'parent_training/folds/{sid}/paired_freeze.json',f'parent_training/folds/{sid}/training_history.json',
            f'jobs/{sid}.json'})
    required.update('executed_source/'+name for name in document['source_sha256'])
    required.add('executed_source/experimental_setup/netlists/3Diodes.lib')
    required.update('replay_source/'+name for name in SOURCE_FILES)
    if not required.issubset(manifest.get('files',{})):
        raise ValueError('Replay manifest omitted required lineage artifacts')
    identities={'replay_manifest.json':pipeline.sha256(manifest_path)}
    for name,expected in manifest['files'].items():
        actual=pipeline.sha256(_path(study,name))
        if actual!=expected:
            raise ValueError('Replay lineage artifact changed')
        if not name.startswith('executed_source/'):
            identities[name]=actual
    parent_inventory=_json(study/'parent_inventory.json')
    if parent_inventory.get('files')!=inventory(parent):
        raise ValueError('Original complete parent study changed')
    if pipeline.sha256(study/'parent_training/mixed_data.json')!=declaration['parent_document_sha256']:
        raise ValueError('Copied original parent declaration changed')
    provenance=_json(study/'replay_provenance.json')
    if set(provenance.get('source_sha256',{}))!=set(SOURCE_FILES):
        raise ValueError('Missing inference-replay source identities')
    for name,expected in provenance['source_sha256'].items():
        if pipeline.sha256(study/'replay_source'/name)!=expected:
            raise ValueError('Captured inference-replay source changed')
    policy=_json(study/'replay_policy.json')
    if policy.get('policy_id')!=mixed_data.REQUEST_GRID_POLICY or policy.get('response_values_used') is not False:
        raise ValueError('Replay policy must use only known input times')
    parent_checkpoints={sid:pipeline.load_checkpoint(parent/'folds'/sid/'checkpoint.pt') for sid in ids}
    if provenance.get('target_input_sha256')!=_target_hashes(parent,parent_document,parent_checkpoints):
        raise ValueError('Replay target input identities changed')
    targets={kind:{s['shot_id']:Shot(**s) for s in document['protocol'][field]}
             for kind,field in (('measured','measured_shots'),('synthetic','synthetic_shots'))}
    for sid in ids:
        source=parent/'folds'/sid; fold=study/'folds'/sid
        before=parent_checkpoints[sid]; after=pipeline.load_checkpoint(fold/'checkpoint.pt')
        verify_training_unchanged(before,after)
        for filename in ('checkpoint.pt','frozen.json','paired_freeze.json','training_history.json'):
            if pipeline.sha256(study/'parent_training/folds'/sid/filename)!=pipeline.sha256(source/filename):
                raise ValueError('Copied parent training evidence changed')
        if pipeline.sha256(fold/'training_history.json')!=pipeline.sha256(source/'training_history.json'):
            raise ValueError('Replay training history changed')
        if pipeline.sha256(study/'jobs'/f'{sid}.json')!=pipeline.sha256(parent/'jobs'/f'{sid}.json'):
            raise ValueError('Original worker job changed')
        real,synthetic=targets['measured'][sid],targets['synthetic'][sid]
        with mixed_data.excluded_response_guard((real,synthetic)):
            measured_times,synthetic_times=load_time_grid(real),load_time_grid(synthetic)
        full,requested,metadata=requested_grid(before,measured_times,synthetic_times)
        with np.load(fold/'input_times.npz',allow_pickle=False) as saved:
            expected={'measured_time_s':measured_times,'synthetic_time_s':synthetic_times,
                      'full_requested_time_s':full,'requested_time_s':requested}
            if set(saved.files)!=set(expected) or any(not np.array_equal(saved[key],value) for key,value in expected.items()):
                raise ValueError('Replay grid is not the declared input-only derivation')
        if not np.array_equal(after['requested_time_s'],requested) or after['prediction_grid']!=metadata:
            raise ValueError('Replay checkpoint grid differs from declared derivation')
        lineage=_json(fold/'replay_lineage.json')
        required_lineage=dict(kind=KIND,heldout_id=sid,parent_checkpoint_sha256=pipeline.sha256(source/'checkpoint.pt'),
            parent_frozen_sha256=pipeline.sha256(source/'frozen.json'),model_sha256=before['model_sha256'],
            replay_checkpoint_sha256=pipeline.sha256(fold/'checkpoint.pt'),replay_frozen_sha256=pipeline.sha256(fold/'frozen.json'),
            input_times_sha256=pipeline.sha256(fold/'input_times.npz'),
            requested_times_sha256=pipeline.sha256(fold/'requested_times.csv'),
            policy_id=mixed_data.REQUEST_GRID_POLICY,allowed_checkpoint_changes=sorted(ALLOWED_CHECKPOINT_CHANGES),
            training_state_exact=True,parent_targets_previously_scored=True)
        if any(lineage.get(key)!=value for key,value in required_lineage.items()) or lineage.get('response_access',{}).get('excluded_response_reads')!=0:
            raise ValueError('Replay fold lineage differs from verified training/prediction identities')
        paired=_json(fold/'paired_freeze.json')
        original_paired=_json(source/'paired_freeze.json')
        for key in original_paired:
            if key not in {'frozen_sha256','requested_times_sha256','requested_times_policy'} and not exact_equal(paired.get(key),original_paired[key]):
                raise ValueError('Replay changed original paired-training evidence')
        if paired.get('replay_lineage_sha256')!=pipeline.sha256(fold/'replay_lineage.json'):
            raise ValueError('Paired receipt does not bind replay lineage')
    return identities


def run(name, *, parent_study='mixed_pinn_native1000_20261114', root=ROOT, check=False):
    root=Path(root).resolve()
    if not mixed_data.NAME.fullmatch(name):
        raise ValueError('Use a fresh simple replay study name')
    output=pipeline.safe_native_output(root/'results'/('_checks' if check else '')/name,root)
    if output.exists():
        raise FileExistsError('Replay requires a fresh study; original studies are immutable')
    parent=pipeline.safe_native_output(root/'results'/parent_study,root)
    original,_=mixed_data.verify_study(parent,root=root)
    if original.get('status')!='completed' or original.get('inference_replay'):
        raise ValueError('Replay requires an original completed paired study')
    before_inventory=inventory(parent)
    ids=original['protocol']['cohort_shot_ids']
    checkpoints={sid:pipeline.load_checkpoint(parent/'folds'/sid/'checkpoint.pt') for sid in ids}
    target_hashes=_target_hashes(parent,original,checkpoints)
    sources={name:pipeline.sha256(_path(root,name)) for name in SOURCE_FILES}
    output.mkdir(parents=True)
    try:
        pipeline.write_json(output/'parent_inventory.json',dict(parent_study=parent.relative_to(root).as_posix(),files=before_inventory))
        _copy(parent/'mixed_data.json',output/'parent_training/mixed_data.json')
        for name in inventory(parent/'executed_source'):
            _copy(parent/'executed_source'/name,output/'executed_source'/name)
        for name in SOURCE_FILES:
            _copy(root/name,output/'replay_source'/name)
        pipeline.write_json(output/'replay_policy.json',dict(policy_id=mixed_data.REQUEST_GRID_POLICY,
            response_values_used=False,measured_interior_retained=True,paired_support_endpoints=True,
            bounded_sampling='Original select_time_indices plus saved native circuit integration policy',
            selected_before_derivative_scores=True,scope=SCOPE))
        pipeline.write_json(output/'replay_provenance.json',dict(kind=KIND,source_sha256=sources,
            target_input_sha256=target_hashes,scope=SCOPE,training_repeated=False))
        document=deepcopy(original);document.pop('summary',None)
        document.update(status='replaying_inference',created_at_utc=datetime.now(timezone.utc).isoformat(),
            inference_replay=dict(kind=KIND,policy_id=mixed_data.REQUEST_GRID_POLICY,
                parent_study=parent.relative_to(root).as_posix(),parent_document_sha256=pipeline.sha256(parent/'mixed_data.json'),
                parent_targets_previously_scored=True,scope=SCOPE))
        pipeline.write_json(output/'mixed_data.json',document)
        targets={kind:{s['shot_id']:Shot(**s) for s in original['protocol'][field]}
                 for kind,field in (('measured','measured_shots'),('synthetic','synthetic_shots'))}
        for index,sid in enumerate(ids,1):
            source=parent/'folds'/sid;fold=output/'folds'/sid;fold.mkdir(parents=True)
            for filename in ('checkpoint.pt','frozen.json','paired_freeze.json','training_history.json'):
                _copy(source/filename,output/'parent_training/folds'/sid/filename)
            _copy(source/'training_history.json',fold/'training_history.json')
            _copy(parent/'jobs'/f'{sid}.json',output/'jobs'/f'{sid}.json')
            for filename in ('circuit_model.json','3Diodes.lib'):
                _copy(source/filename,fold/filename)
            real,synthetic=targets['measured'][sid],targets['synthetic'][sid]
            with mixed_data.excluded_response_guard((real,synthetic)) as access:
                measured_times,synthetic_times=load_time_grid(real),load_time_grid(synthetic)
                full,requested,metadata=requested_grid(checkpoints[sid],measured_times,synthetic_times)
                checkpoint=deepcopy(checkpoints[sid])
                checkpoint['requested_time_s']=requested.tolist();checkpoint['prediction_grid']=metadata
                verify_training_unchanged(checkpoints[sid],checkpoint)
                pipeline.save_checkpoint(fold/'checkpoint.pt',checkpoint)
                np.savez_compressed(fold/'input_times.npz',measured_time_s=measured_times,synthetic_time_s=synthetic_times,
                                    full_requested_time_s=full,requested_time_s=requested)
                pd.DataFrame({real.time_col:full+real.trigger_s}).to_csv(fold/'requested_times.csv',index=False,float_format='%.17g')
                torch.set_num_threads(checkpoint['run_config']['threads'])
                time,current,baseline=pipeline.predict_checkpoint(checkpoint)
                _,_,voltage=pipeline.predict_voltage_checkpoint(checkpoint)
                np.savez_compressed(fold/'prediction.npz',time_s=time,current_a=current,baseline_a=baseline,voltage_v=voltage)
                np.savetxt(fold/'prediction.csv',np.column_stack((time,current,baseline,voltage)),delimiter=',',
                    header='time_s,current_a,baseline_a,voltage_v',comments='',fmt='%.18e')
                pipeline.freeze_native_prediction(fold,root=root)
            lineage=dict(kind=KIND,heldout_id=sid,parent_checkpoint_sha256=pipeline.sha256(source/'checkpoint.pt'),
                parent_frozen_sha256=pipeline.sha256(source/'frozen.json'),model_sha256=checkpoint['model_sha256'],
                replay_checkpoint_sha256=pipeline.sha256(fold/'checkpoint.pt'),replay_frozen_sha256=pipeline.sha256(fold/'frozen.json'),
                input_times_sha256=pipeline.sha256(fold/'input_times.npz'),requested_times_sha256=pipeline.sha256(fold/'requested_times.csv'),
                policy_id=mixed_data.REQUEST_GRID_POLICY,allowed_checkpoint_changes=sorted(ALLOWED_CHECKPOINT_CHANGES),
                training_state_exact=True,parent_targets_previously_scored=True,response_access=access,scope=SCOPE)
            pipeline.write_json(fold/'replay_lineage.json',lineage)
            paired=_json(source/'paired_freeze.json')
            paired.update(frozen_sha256=lineage['replay_frozen_sha256'],requested_times_sha256=lineage['requested_times_sha256'],
                requested_times_policy=mixed_data.REQUEST_GRID_POLICY,replay_lineage_sha256=pipeline.sha256(fold/'replay_lineage.json'))
            pipeline.write_json(fold/'paired_freeze.json',paired)
            print(f'{index}/{len(ids)} {sid}: unchanged trained model, repaired native request frozen',flush=True)
        if sources!={name:pipeline.sha256(root/name) for name in sources} or before_inventory!=inventory(parent):
            raise ValueError('Replay source or original parent changed during inference')
        files={name:value for name,value in inventory(output).items() if name!='mixed_data.json'}
        pipeline.write_json(output/'replay_manifest.json',dict(kind=KIND,policy_id=mixed_data.REQUEST_GRID_POLICY,files=files))
        document['inference_replay']['replay_manifest_sha256']=pipeline.sha256(output/'replay_manifest.json')
        pipeline.write_json(output/'mixed_data.json',document)
        mixed_data.score_study(output,root=root)
        if before_inventory!=inventory(parent):
            raise ValueError('Original study changed while scoring the fresh derivative')
        return output
    except BaseException:
        import traceback
        pipeline.write_json(output/'REPLAY_FAILURE.json',dict(status='failed',traceback=traceback.format_exc(),scope=SCOPE))
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study')
    parser.add_argument('--parent-study',default='mixed_pinn_native1000_20261114')
    parser.add_argument('--check',action='store_true',help='Write a bounded development derivative under results/_checks/')
    args=parser.parse_args(argv)
    print(run(args.study,parent_study=args.parent_study,check=args.check))


if __name__=='__main__':
    main()
