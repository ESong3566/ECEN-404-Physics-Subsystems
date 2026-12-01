"""Controlled learnability using the PINN and native differentiable circuit."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
import multiprocessing
import json
import re
from pathlib import Path
import traceback
import numpy as np
import pandas as pd
import torch
from experimental_setup.experiments import get_experiments
from radiation_pinn.data import load_response, load_time_grid
from radiation_pinn.pipeline import (PROJECT_ROOT, known_shot, load_checkpoint,
    predict_voltage_checkpoint, safe_output, sha256, train_fold, verify_frozen, freeze_native_prediction,
    write_json, radiation_grid_options)
from radiation_pinn.pulse_scoring import score_first_pulse
from radiation_pinn.sampling import select_time_indices
from radiation_pinn.voltage_circuit import CircuitConfig, SMAJ400ACircuit
from training_setup import apply_report_pcd, build_config
from validation.physics.barephysics.pcd_source import load_profile
from validation.physics.deterministic_physics import CarrierSolver, SolverConfig
from PINN.physics import ModelConfig
from PINN.radiation_input import RadiationProfile

AREA_CM2 = float(np.sqrt(1e-7))


def percent_error(target, prediction):
    target, prediction = np.asarray(target), np.asarray(prediction)
    if target.shape != prediction.shape or not np.isfinite([target,prediction]).all():
        raise ValueError('NRMSE requires finite aligned target and prediction')
    span = float(np.ptp(target))
    return (float(100*np.sqrt(np.mean((target-prediction)**2))/span)
            if span > max(1e-12,1e-12*float(np.max(abs(target)))) else None)


def scores(time, target, prediction, exposure):
    pulse = score_first_pulse(time,target,prediction,exposure)
    return dict(nrmse_pct=percent_error(target,prediction),pulse=pulse,
        pulse_nrmse_pct=pulse.get('nrmse_pct'),samples=len(time),
        time_bounds_s=[float(time[0]),float(time[-1])])


def display_arrays(time,target,predicted):
    # Input-only plot thinning; metrics retain all target samples.
    event=np.flatnonzero((time>=-.2e-6)&(time<=1e-6))
    indices=np.unique(np.r_[np.linspace(0,len(time)-1,min(2048,len(time)),dtype=int),
        event[::max(1,len(event)//2048)]])
    return dict(time_s=time[indices].tolist(),target_v=target[indices].tolist(),
                prediction_v=predicted[indices].tolist())


def summarize(rows,total):
    valid=[r for r in rows if r.get('heldout_nrmse_pct') is not None]
    training=[r['training_nrmse_pct'] for r in rows if r.get('training_nrmse_pct') is not None]
    values=[r['heldout_nrmse_pct'] for r in valid]
    pulse=[r['pulse_nrmse_pct'] for r in rows if r.get('pulse_nrmse_pct') is not None]
    return dict(training_mean_nrmse_pct=float(np.mean(training)) if training else None,
        heldout_mean_nrmse_pct=float(np.mean(values)) if values else None,
        heldout_median_nrmse_pct=float(np.median(values)) if values else None,
        best_shot=min(valid,key=lambda r:r['heldout_nrmse_pct'])['shot_id'] if valid else None,
        worst_shot=max(valid,key=lambda r:r['heldout_nrmse_pct'])['shot_id'] if valid else None,
        valid_folds=len(valid),total_folds=total,
        training_valid_count=sum(r.get('training_valid_count',0) for r in rows),
        heldout_pulse_mean_nrmse_pct=float(np.mean(pulse)) if pulse else None,
        heldout_pulse_valid_count=len(pulse))


def synthetic_reference(arguments):
    """Read only time and independent PCD; never the real diode response."""
    shot,destination,*options=arguments
    budget=options[0] if options else 4096
    torch.set_num_threads(1)
    directory=Path(destination)/shot.shot_id
    directory.mkdir(parents=True,exist_ok=False)
    time=load_time_grid(shot)
    profile=load_profile(shot)
    circuit=SMAJ400ACircuit(CircuitConfig(measurement_mode='report-node'))
    requested=time[select_time_indices(time,shot.exposure_s,budget)]
    grid=circuit.integration_grid(requested,shot.exposure_s,
        **radiation_grid_options(RadiationProfile.from_dict(profile)))
    source=CarrierSolver(ModelConfig(),SolverConfig(cells=80,pulse='pinn')).solve(
        grid-profile['time_origin_s'],dose_rate_rad_s=shot.dose_rate_rad_s,
        exposure_s=shot.exposure_s,area_cm2=AREA_CM2,current_sign=1.,
        radiation_profile=(profile['time_s'],profile['fraction']))
    balance=source['audit']['carrier_balance_relative_error']
    if balance is None or not np.isfinite(balance) or balance>1e-4:
        raise RuntimeError(f'{shot.shot_id}: carrier conservation failed: {balance}')
    with torch.no_grad():
        voltage=circuit.simulate(grid,source['current_a'],load_ohm=shot.load_ohm,bias_v=shot.bias_v).numpy()
    np.savez_compressed(directory/'reference.npz',time_s=grid,voltage_v=voltage,current_a=source['current_a'])
    detector=pd.read_csv(shot.csv_path,usecols=['time2','PCD3_B'])
    derived=pd.DataFrame({shot.time_col:pd.Series(time+shot.trigger_s),
        shot.response_col:pd.Series(np.interp(time,grid,voltage)/shot.polarity),
        'time2':detector['time2'],'PCD3_B':detector['PCD3_B']})
    csv=directory/'synthetic.csv'
    derived.to_csv(csv,index=False,float_format='%.17g')
    target_shot=replace(shot,csv_path=csv,provenance={**shot.provenance,
        'target_kind':'synthetic','generator':'finite-volume ADE + native report-node circuit',
        'calibrated_to_real_response':False,'area_cm2':AREA_CM2})
    regenerated=load_profile(target_shot)
    for key in ('time_s','fraction'):
        if not np.allclose(profile[key],regenerated[key],rtol=1e-12,atol=1e-18):
            raise RuntimeError('Derived CSV changed the independent PCD input')
    audit=dict(shot=target_shot.to_dict(),reference_backend='native circuit',source=source['audit'],
        pcd=profile['audit'],measured_diode_response_read=False,real_response_calibration=False,
        reference_time_bounds_s=[float(time[0]),float(time[-1])],
        integration_grid_budget=budget,integration_points=len(grid),
        target_samples=len(time),target_interpolation='Frozen native calculation onto all original known timestamps',hashes={p.name:sha256(p) for p in (csv,directory/'reference.npz')})
    write_json(directory/'reference.json',audit)
    return target_shot,audit


def reference_baseline(name, shots, config):
    """Validate a declared comparison using saved conditions, never target scores."""
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',name):
        raise ValueError('Baseline must name a saved study under results/')
    folder=PROJECT_ROOT/'results'/name
    if folder.is_symlink() or not folder.resolve().is_relative_to((PROJECT_ROOT/'results').resolve()):
        raise ValueError('Baseline must be a local result directory')
    record=json.loads((folder/'learnability.json').read_text())
    protocol=record['protocol']
    if record['status']!='completed' or protocol['cohort_shot_ids']!=[s.shot_id for s in shots]:
        raise ValueError('Baseline must have the same completed synthetic cohort')
    fields=('shot_id','diode','dose_rate_rad_s','exposure_s','bias_v','load_ohm',
            'trigger_s','polarity','time_col','response_col','trigger_verified')
    original={s['shot_id']:s for s in protocol['known_shots']}
    if any(any(known_shot(s)[k]!=original[s.shot_id][k] for k in fields) for s in shots):
        raise ValueError('Known inputs differ from the declared baseline')
    expected=dict(protocol['run_config'])
    # This optional initializer was added after the original controlled run;
    # the old implementation used the same disabled behavior.
    expected.setdefault('refine_current_initialization',False)
    actual=asdict(config)
    ignored={'epochs','study_notes'}
    if {k:v for k,v in expected.items() if k not in ignored}!={k:v for k,v in actual.items() if k not in ignored}:
        raise ValueError('Only the update budget may differ from the declared baseline')
    generator=dict(protocol.get('generator_model',{}))
    # The later optional neural prompt-ratio fit is disabled here. Its bounds
    # are unused by both this generator and the historical carrier model.
    for field,value in (('learn_prompt_ratio',False),('prompt_ratio_min',.1),('prompt_ratio_max',10.)):
        generator.setdefault(field,value)
    if protocol.get('area_cm2')!=AREA_CM2 or generator!=asdict(ModelConfig()):
        raise ValueError('Baseline generator assumptions differ')
    return folder


def reuse_reference(shot,destination,baseline):
    """Copy the exact saved synthetic target; no real diode response is opened."""
    source=Path(baseline)/'synthetic'/shot.shot_id
    audit=json.loads((source/'reference.json').read_text())
    if (audit.get('reference_backend')!='native circuit'
            or audit.get('real_response_calibration') is not False
            or audit.get('measured_diode_response_read') is not False):
        raise ValueError('Require a declared native synthetic reference')
    target=Path(destination)/shot.shot_id
    target.mkdir(parents=True,exist_ok=False)
    for filename in ('synthetic.csv','reference.npz'):
        expected=audit['hashes'][filename]
        if sha256(source/filename)!=expected:
            raise ValueError(f'Saved synthetic reference changed: {shot.shot_id}/{filename}')
        (target/filename).write_bytes((source/filename).read_bytes())
        if sha256(target/filename)!=expected:
            raise ValueError('Copied synthetic target differs')
    target_shot=replace(shot,csv_path=target/'synthetic.csv',provenance=audit['shot']['provenance'])
    current={k:v for k,v in audit.items() if k not in ('xyce','native_xyce_nrmse_pct')}
    current.update(shot=target_shot.to_dict(),origin=dict(study=Path(baseline).name,
        reference_sha256=sha256(source/'reference.json'),target_bytes_identical=True,
        method='Verified existing native DPM target; no reference rerun'))
    write_json(target/'reference.json',current)
    return target_shot,current


def fit_job(arguments):
    """Unchanged PINN fit; excluded target read only after prediction freeze."""
    shots,heldout_id,config,directory,scope,*extra=arguments
    profiles=extra[0] if extra else None
    fold=Path(directory)
    shot=next(s for s in shots if s.shot_id==heldout_id)
    row=dict(shot_id=heldout_id,status='failed',scope=scope,training_nrmse_pct=None,
        heldout_nrmse_pct=None,pulse_nrmse_pct=None,training_valid_count=0,
        backend='Native differentiable circuit',conditions=known_shot(shot))
    try:
        train_fold(shots,heldout_id,config,fold,radiation_profiles=profiles,export_source=False)
        freeze_native_prediction(fold)
        frozen=verify_frozen(fold)
        checkpoint=load_checkpoint(fold/'checkpoint.pt')
        training=[]
        for admitted in (s for s in shots if s.shot_id!=heldout_id):
            target_time=load_time_grid(admitted)
            knots=target_time[select_time_indices(target_time,admitted.exposure_s,config.prediction_grid_points)]
            _,_,predicted=predict_voltage_checkpoint(checkpoint,knots,known_shot(admitted))
            np.savez_compressed(fold/f'training_{admitted.shot_id}.npz',time_s=knots,voltage_v=predicted)
            tt,yy=load_response(admitted)
            training.append(dict(shot_id=admitted.shot_id,
                **scores(tt,yy*admitted.polarity,np.interp(tt,knots,predicted),admitted.exposure_s)))
        write_json(fold/'training_metrics.json',training)
        means=[x['nrmse_pct'] for x in training if x['nrmse_pct'] is not None]
        row.update(training_nrmse_pct=float(np.mean(means)) if means else None,
            training_valid_count=len(means),training_shot_ids=frozen['training_shots'],
            checkpoint_sha256=sha256(fold/'checkpoint.pt'),frozen_sha256=sha256(fold/'frozen.json'))
        verify_frozen(fold)
        # FIRST excluded target access occurs after trained source/circuit freeze.
        time,target=load_response(shot)
        target=target*shot.polarity
        with np.load(fold/'prediction.npz') as pred:
            tolerance=32*np.finfo(float).eps*max(abs(time).max(),1e-12)
            if time[0]<pred['time_s'][0]-tolerance or time[-1]>pred['time_s'][-1]+tolerance:
                raise ValueError('Native prediction does not cover the complete synthetic target')
            native=np.interp(time,pred['time_s'],pred['voltage_v'])
        result=scores(time,target,native,shot.exposure_s)
        row.update(status='completed',heldout_nrmse_pct=result['nrmse_pct'],
            native_heldout_nrmse_pct=result['nrmse_pct'],pulse_nrmse_pct=result['pulse_nrmse_pct'],
            pulse=result['pulse'],metric_samples=result['samples'],time_bounds_s=result['time_bounds_s'],
            response_file_sha256_after_freeze=sha256(shot.csv_path),**display_arrays(time,target,native))
        if scope=='insample':
            row['training_nrmse_pct']=row['native_heldout_nrmse_pct']
            row['heldout_nrmse_pct']=None
            row['meaning']='Same waveform as sole training target; in-sample fit, not LOOCV'
            row['backend']='Native differentiable training circuit'
            original_time,original_target=load_response(shot)
            row.update(**display_arrays(original_time,original_target*shot.polarity,native))
    except Exception as error:
        fold.mkdir(parents=True,exist_ok=True)
        (fold/'failure.log').write_text(traceback.format_exc())
        row.update(status='failed',backend='Unavailable',error=f'{type(error).__name__}: {error}')
    write_json(fold/'learnability_result.json',row)
    return row


def run_jobs(jobs,workers,consume):
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as executor:
        futures=[executor.submit(fit_job,job) for job in jobs]
        for future in as_completed(futures):
            consume(future.result())


def run(name,*,epochs=100,workers=4,scope='all',shot_id='shot27276',
        pool='synthetic_smaj400a_200_20261101',baseline_study=None):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',name):
        raise ValueError('Study name must be a single safe name under results/')
    if scope not in ('all','single','loocv','curve'):
        raise ValueError('Unknown learnability scope')
    if epochs<1 or workers<1:
        raise ValueError('Epochs and workers must be positive')
    if scope=='curve':
        from .learnability_curve import run_curve
        if baseline_study is not None:
            raise ValueError('The recorded-PCD baseline applies to single/LOOCV scopes only')
        return run_curve(name,epochs=epochs,workers=workers,pool=pool)
    output=safe_output(Path('results')/name)
    if output.exists():
        raise FileExistsError('Choose a fresh study name; saved results are immutable')
    shots=get_experiments()
    if len(shots)!=21:
        raise ValueError('This declared protocol requires all 21 SMAJ400A shots enabled')
    reference=next(s for s in shots if s.shot_id==shot_id)
    config=apply_report_pcd(build_config('full',epochs=epochs))
    config.study_notes='Fixed-budget controlled learnability; unchanged PINN; full-waveform training.'
    baseline=reference_baseline(baseline_study,shots,config) if baseline_study else None
    output.mkdir(parents=True)
    from project_paths import source_files
    files=set(source_files(PROJECT_ROOT))|{Path(__file__).resolve()}
    for source_path in files:
        snapshot=output/'executed_source'/source_path.relative_to(PROJECT_ROOT)
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        snapshot.write_bytes(source_path.read_bytes())
    protocol=dict(cohort_shot_ids=[s.shot_id for s in shots],known_shots=[known_shot(s) for s in shots],
        single_shot=shot_id,seed=config.seed,epochs=epochs,architecture='8 hidden layers x 8 neurons',
        metric_window='full',normalization='reference peak-to-peak',
        metric='100 * RMSE / reference peak-to-peak range, all available target timestamps',
        additional_metric='Complete first pulse selected after freeze; incomplete recovery stays unavailable',
        training_backend='native differentiable circuit',heldout_backend='native differentiable circuit',area_cm2=AREA_CM2,
        baseline_study=baseline_study,reference_reuse=baseline is not None,
        calibrated_to_real_response=False,synthetic_target='PDM with recorded independent PCD input',
        limitations=['PDM solves the ADE numerically; PINN additionally imposes carrier construction and decay envelope.',
            'Finite updates and one seed do not establish convergence.',
            'Synthetic learnability does not establish real experimental accuracy.',
            'New shot27306/27307 conditions use 50 ohms; historical real baseline used 81.3 ohms.',
            'PDM area is a previously explored fixed assumption, not a measured property.',
            'Single fits reuse one training target through a named replay alias; this is not LOOCV.'],
        run_config=asdict(config),generator_model=asdict(ModelConfig()))
    document=dict(schema_version=1,status='running',created_at_utc=datetime.now(timezone.utc).isoformat(),
        protocol=protocol,single=dict(status='not_evaluated',results=[]),
        synthetic_loocv=dict(status='not_evaluated',configs=[]),
        learning_curve=dict(status='not_evaluated',points=[],
            reason='Secondary investigation; run learnability NEW_CURVE --scope curve separately after the main controlled LOOCV.'),
        artifacts=dict(source_sha256={str(p.relative_to(PROJECT_ROOT)):sha256(p) for p in sorted(files)}))
    def save():
        write_json(output/'learnability.json',document)
    save()
    selected=shots if scope in ('all','loocv') else [reference]
    generated={}
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as executor:
        futures=[(executor.submit(reuse_reference,s,output/'synthetic',baseline) if baseline else
                  executor.submit(synthetic_reference,(s,output/'synthetic'))) for s in selected]
        for future in as_completed(futures):
            try:
                s,audit=future.result()
            except Exception as error:
                document['status']='failed'
                document['error']=f'Reference generation failed: {type(error).__name__}: {error}'
                (output/'generation_failure.log').write_text(traceback.format_exc())
                save()
                for pending in futures:
                    pending.cancel()
                return output
            generated[s.shot_id]=s
            print(f'Prepared {s.shot_id}; native DPM target verified',flush=True)
    document['artifacts']['synthetic_reference_count']=len(generated)
    save()
    if scope in ('all','single'):
        document['single']['status']='running'
        for kind,target in [('real',reference),('synthetic',generated[shot_id])]:
            # Explicit replay alias permits unchanged N-1 trainer reuse.
            # The scope and manifest never present this as held-out validation.
            alias=replace(target,shot_id=target.shot_id+'_insample_replay')
            result=fit_job(([target,alias],alias.shot_id,replace(config,physics_weight=0.),
                output/'single'/kind,'insample'))
            result.update(target_kind=kind,shot_id=shot_id,**{'lambda':0.})
            document['single']['results'].append(result)
            save()
        document['single']['status']='completed' if all(r['status']=='completed' for r in document['single']['results']) else 'partial'
        save()
    if scope in ('all','loocv'):
        synthetic=[generated[s.shot_id] for s in shots]
        document['synthetic_loocv']['status']='running'
        for level,identity,label in [(0.,'data_only','ADE penalty off; circuit retained'),(.1,'physics_informed','Standard ADE penalty 0.1')]:
            entry=dict(id=identity,label=label,status='running',folds=[],summary=summarize([],21),**{'lambda':level})
            document['synthetic_loocv']['configs'].append(entry)
            save()
            def consume(result):
                result['lambda']=level
                entry['folds'].append(result)
                entry['folds'].sort(key=lambda r:r['shot_id'])
                entry['summary']=summarize(entry['folds'],21)
                save()
                print(f'{identity}: {len(entry["folds"])}/21 {result["shot_id"]} {result["status"]}',flush=True)
            jobs=[(synthetic,s.shot_id,replace(config,physics_weight=level),output/identity/'folds'/s.shot_id,
                   'loocv') for s in synthetic]
            run_jobs(jobs,workers,consume)
            entry['status']='completed' if all(r['status']=='completed' for r in entry['folds']) else 'partial'
            save()
        document['synthetic_loocv']['status']='completed' if all(c['status']=='completed' for c in document['synthetic_loocv']['configs']) else 'partial'
    applicable=[document[k]['status'] for k in ('single','synthetic_loocv') if document[k]['status']!='not_evaluated']
    document['status']='completed' if applicable and all(s=='completed' for s in applicable) else 'partial'
    save()
    return output


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study')
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--scope',choices=['all','single','loocv','curve'],default='all')
    parser.add_argument('--shot',default='shot27276')
    parser.add_argument('--baseline-study',help='reuse verified native DPM targets from a matching saved study')
    parser.add_argument('--pool',default='synthetic_smaj400a_200_20261101')
    args=parser.parse_args(argv)
    try:
        output=run(args.study,epochs=args.epochs,workers=args.workers,scope=args.scope,
            shot_id=args.shot,pool=args.pool,baseline_study=args.baseline_study)
    except (ValueError,OSError,RuntimeError) as error:
        print(f'Learnability stopped: {error}',flush=True)
        return 2
    print(f'Learnability results: {output}',flush=True)
    import json
    return 0 if json.loads((output/'learnability.json').read_text())['status']=='completed' else 2


if __name__=='__main__':
    raise SystemExit(main())

