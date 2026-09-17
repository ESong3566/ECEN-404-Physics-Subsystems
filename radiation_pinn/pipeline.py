"""Whole-shot LOOCV with an explicit prediction freeze before response access."""
from __future__ import annotations
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import platform
import random
import subprocess
import time
import numpy as np
import torch
from .data import Shot, load_shots, load_time_grid, load_response
from .physics import ModelConfig, RadiationPINN
from .baseline import fit_baseline, predict_baseline
from .sampling import select_time_indices
from .metrics import waveform_metrics, aggregate_metrics
from .plotting import plot_fold, plot_summary
from .xyce import export_pwl, prepare_circuit, run_xyce

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTECTED = {'data','references','oldPINN','unused','venv','BruteForceResults','.git'}
FEATURE_NAMES = ['log10_dose_rate_rad_s','log10_exposure_s','bias_v','log10_load_ohm']


def write_json(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(path)


def safe_output(path, root=PROJECT_ROOT):
    root=Path(root).resolve()
    path=Path(path)
    path=(root/path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(root) or path == root or path.relative_to(root).parts[0] in PROTECTED:
        raise ValueError(f'Output must be inside an unprotected project directory: {path}')
    return path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def known_shot(shot):
    return {'shot_id':shot.shot_id,'diode':shot.diode,'dose_rate_rad_s':float(shot.dose_rate_rad_s),
            'exposure_s':float(shot.exposure_s),'bias_v':float(shot.bias_v),'load_ohm':float(shot.load_ohm),
            'trigger_s':float(shot.trigger_s),'polarity':float(shot.polarity),
            'time_col':shot.time_col,'response_col':shot.response_col,'trigger_verified':bool(getattr(shot,'trigger_verified',False)),
            'provenance':getattr(shot,'provenance',{})}


def raw_features(conditions):
    return np.asarray([math.log10(max(conditions['dose_rate_rad_s'],1.)),math.log10(conditions['exposure_s']),
                       conditions['bias_v'], math.log10(conditions['load_ohm'])],dtype=np.float64)


def voltage_reference(conditions, preprocessing):
    coeff=preprocessing['voltage_reference']['coefficients_V']
    return float(coeff[0]+coeff[1]*conditions['bias_v'])


def proxy_current(shot, voltage_v, preprocessing):
    return shot.polarity*(voltage_v-voltage_reference(known_shot(shot),preprocessing))/shot.load_ohm


def fit_preprocessing(shots, responses):
    x=np.stack([raw_features(known_shot(s)) for s in shots])
    center=x.mean(axis=0)
    scale=x.std(axis=0)
    scale=np.where(scale>1e-8,scale,1.)
    reference_x=[];reference_y=[];reference_ids=[]
    for shot,(t,v) in zip(shots,responses):
        before=t<0
        if before.any():
            reference_x.append([1.,shot.bias_v])
            reference_y.append(float(np.median(v[before])))
            reference_ids.append(shot.shot_id)
    if reference_x:
        design=np.asarray(reference_x)
        rank=int(np.linalg.matrix_rank(design))
        if rank<2:
            coeff=[float(np.mean(reference_y)),0.]
            method='Constant training-shot mean pretrigger median; bias slope unidentified (rank deficient)'
        else:
            coeff=np.linalg.lstsq(design,np.asarray(reference_y),rcond=None)[0].tolist()
            method='OLS of training-shot pretrigger voltage medians on [1, known bias V]; equal shot weights'
    else:
        coeff=[0.,1.]
        rank=0
        method='No training pretrigger samples: fixed known-bias reference assumption'
    prep={'feature_names':FEATURE_NAMES,'feature_center':center.tolist(),'feature_scale':scale.tolist(),
          'feature_dose_floor_rad_s':1.,'fitted_on_shots':[s.shot_id for s in shots],
          'voltage_reference':{'coefficients_V':coeff,'method':method,'design_rank':rank,'fitted_on_shots':reference_ids},
          'current_scale_floor_A':1e-12,'smoothing':'none','response_alignment':'none'}
    prep['training_current_rms_A']={s.shot_id:max(float(np.sqrt(np.mean(proxy_current(s,v,prep)**2))),1e-12)
                                    for s,(_,v) in zip(shots,responses)}
    return prep


def tensor_inputs(time_s, conditions, preprocessing):
    t=torch.as_tensor(np.asarray(time_s).copy(),dtype=torch.float64).reshape(-1,1)
    f=(raw_features(conditions)-np.asarray(preprocessing['feature_center']))/np.asarray(preprocessing['feature_scale'])
    f=torch.as_tensor(f,dtype=torch.float64).reshape(1,-1).expand(len(t),-1)
    return t,f,torch.full_like(t,conditions['dose_rate_rad_s']),torch.full_like(t,conditions['exposure_s'])


@dataclass
class RunConfig:
    seed:int=1729
    epochs:int=30
    learning_rate:float=.001
    samples_per_shot:int=128
    collocation_per_shot:int=32
    physics_weight:float=.1
    grad_clip:float=10.
    checkpoint_every:int=10
    prediction_grid_points:int=4096
    baseline_template_points:int=2048
    calibrate_observation:bool=False
    threads:int=1
    model:dict=None
    study_notes:str='Fixed settings; last-epoch checkpoint.'

    def validate(self):
        for k in ('epochs','samples_per_shot','collocation_per_shot','checkpoint_every','threads','prediction_grid_points','baseline_template_points'):
            if not isinstance(getattr(self,k),int) or getattr(self,k)<1:
                raise ValueError(f'{k} must be a positive integer')
        for k in ('learning_rate','grad_clip'):
            if not np.isfinite(getattr(self,k)) or getattr(self,k)<=0:
                raise ValueError(f'{k} must be positive and finite')
        if not np.isfinite(self.physics_weight) or self.physics_weight<0:
            raise ValueError('physics_weight must be finite and nonnegative')
        if self.model is None: self.model={}
        if self.prediction_grid_points<8 or self.baseline_template_points<8: raise ValueError('Prediction and baseline grids need at least 8 points')
        ModelConfig.from_dict(self.model)
        return self


def load_run_config(path):
    value=json.loads(Path(path).read_text())
    unknown=set(value)-{f.name for f in fields(RunConfig)}
    if unknown: raise ValueError(f'Unknown run configuration keys: {sorted(unknown)}')
    return RunConfig(**value).validate()


def semantic_model_hash(checkpoint):
    h=hashlib.sha256()
    for key,tensor in sorted(checkpoint['model_state'].items()):
        a=tensor.detach().cpu().contiguous().numpy()
        h.update(key.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    keys=['model_config','preprocessing','training_shots','training_file_sha256','baseline','feature_names']
    if 'source_calibration' in checkpoint: keys.append('source_calibration')
    for key in keys:
        h.update(json.dumps(checkpoint[key],sort_keys=True,allow_nan=False).encode())
    return h.hexdigest()


def save_checkpoint(path, value):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    torch.save(value,tmp)
    tmp.replace(path)


def load_checkpoint(path):
    value=torch.load(Path(path),map_location='cpu',weights_only=True)
    if value.get('format_version')!=1:
        raise ValueError('Unsupported or incomplete fold checkpoint')
    if value.get('model_sha256') and semantic_model_hash(value)!=value['model_sha256']:
        raise ValueError('Checkpoint semantic model hash does not match its contents')
    return value


def model_from_checkpoint(checkpoint):
    model=RadiationPINN(ModelConfig.from_dict(checkpoint['model_config']),feature_dim=len(FEATURE_NAMES)).double()
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    return model


def observation_sign(conditions, calibration):
    for group in calibration.get('bias_groups',[]):
        if conditions['bias_v']==group['bias_v']:
            return float(group['sign'])
    return float(calibration.get('fallback_sign',1.))


def predict_checkpoint(checkpoint, time_s=None, conditions=None):
    if isinstance(checkpoint,(str,Path)): checkpoint=load_checkpoint(checkpoint)
    t=np.asarray(checkpoint['requested_time_s'] if time_s is None else time_s,dtype=float)
    c=checkpoint['heldout_conditions'] if conditions is None else conditions
    if c['diode']!=checkpoint['heldout_conditions']['diode']:
        raise ValueError('Checkpoint is for a single diode; cross-diode inference is a separate experiment')
    model=model_from_checkpoint(checkpoint)
    values=[]
    with torch.enable_grad():
        for block in np.array_split(t,max(1,math.ceil(len(t)/1024))):
            args=tensor_inputs(block,c,checkpoint['preprocessing'])
            values.append(model(*args).detach().cpu().numpy().reshape(-1))
    prediction=np.concatenate(values)*observation_sign(c,checkpoint.get('source_calibration',{}))
    if not np.isfinite(prediction).all(): raise FloatingPointError('Checkpoint inference returned nonfinite current')
    return t,prediction,predict_baseline(checkpoint['baseline'],t,dose_rate_rad_s=c['dose_rate_rad_s'],exposure_s=c['exposure_s'],load_ohm=c['load_ohm'],bias_v=c['bias_v'])


def _training_indices(t, exposure, n):
    # Sampling uses known time/exposure only. Include trigger vicinity alongside the full window.
    uniform=np.linspace(0,len(t)-1,min(n,len(t)),dtype=int)
    event=np.flatnonzero((t>=0)&(t<=5*exposure))
    if len(event)>n: event=event[np.linspace(0,len(event)-1,n,dtype=int)]
    return np.unique(np.concatenate([uniform,event]))


def _source_metadata():
    try:
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PROJECT_ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError): commit=None
    files=[*PROJECT_ROOT.joinpath('radiation_pinn').glob('*.py'),*PROJECT_ROOT.joinpath('configs').glob('*.json')]
    return {'git_commit':commit,'source_sha256':{str(p.relative_to(PROJECT_ROOT)):sha256(p) for p in sorted(files)},
            'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,'device':'cpu','dtype':'float64'}


def train_fold(shots, heldout_id, config, fold_dir, *, root=PROJECT_ROOT, resume=False):
    """Pre-evaluation path. The held-out response is never loaded or hashed here."""
    config.validate()
    fold=safe_output(fold_dir,root)
    fold.mkdir(parents=True,exist_ok=True)
    matches=[s for s in shots if s.shot_id==heldout_id]
    if len(matches)!=1: raise ValueError(f'Held-out shot {heldout_id} must occur exactly once')
    heldout=matches[0]
    train=[s for s in shots if s.shot_id!=heldout_id]
    if not train: raise ValueError('Within-diode LOOCV requires at least two eligible shots')
    if any(s.dose_rate_rad_s<=0 for s in shots): raise ValueError('LOOCV shot eligibility requires positive dose; zero-dose physics remains tested separately')
    if len({s.shot_id for s in shots})!=len(shots): raise ValueError('Duplicate shot IDs in study')
    if any(s.diode!=heldout.diode for s in train): raise ValueError('Main LOOCV must stay within one diode type')
    # Known grid only: independent of held-out response values, even response NaNs.
    full_requested=load_time_grid(heldout)
    requested=full_requested[select_time_indices(full_requested,heldout.exposure_s,config.prediction_grid_points)]
    if len(requested)<2: raise ValueError(f'{heldout_id}: prediction requires at least two distinct finite timestamps')
    responses=[load_response(s) for s in train]
    preprocessing=fit_preprocessing(train,responses)
    training_hashes={s.shot_id:sha256(s.csv_path) for s in train}
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    random.seed(config.seed);np.random.seed(config.seed);torch.manual_seed(config.seed)
    model_config=ModelConfig.from_dict(config.model)
    model=RadiationPINN(model_config,feature_dim=len(FEATURE_NAMES)).double()
    optimizer=torch.optim.Adam(model.parameters(),lr=config.learning_rate)
    history=[];start_epoch=0
    calibration={'method':'fixed positive orientation; physical-area prior','fallback_sign':1.,'bias_groups':[]}
    latest=fold/'latest.pt'
    if latest.exists() and not resume:
        raise FileExistsError(f'{latest} exists; use --resume or choose a new study name')
    if resume and latest.exists():
        previous=load_checkpoint(latest)
        critical=['radiation_pinn/'+name+'.py' for name in ('physics','pipeline','data','sampling','baseline')]
        previous_sources=previous['reproducibility']['source_sha256']
        if any(previous_sources.get(name)!=sha256(PROJECT_ROOT/name) for name in critical):
            raise ValueError('Cannot resume: training implementation source changed')
        if previous['run_config']!=asdict(config) or previous['training_file_sha256']!=training_hashes or previous['training_conditions']!=[known_shot(s) for s in train] or previous['preprocessing']!=preprocessing or previous['heldout_conditions']!=known_shot(heldout) or not np.array_equal(previous['requested_time_s'],requested):
            raise ValueError('Cannot resume: run settings, training data/conditions/preprocessing, or known held-out inputs changed')
        model_config=ModelConfig.from_dict(previous['model_config'])
        model=RadiationPINN(model_config,feature_dim=len(FEATURE_NAMES)).double()
        optimizer=torch.optim.Adam(model.parameters(),lr=config.learning_rate)
        model.load_state_dict(previous['model_state']);optimizer.load_state_dict(previous['optimizer_state'])
        calibration=previous.get('source_calibration',calibration)
        torch.set_rng_state(previous['torch_rng_state']);start_epoch=previous['completed_epochs'];history=previous['history']
    centered_responses=[(t,v-voltage_reference(known_shot(s),preprocessing)) for s,(t,v) in zip(train,responses)]
    baseline=fit_baseline(train,centered_responses,max_points=config.baseline_template_points)
    source=_source_metadata()
    tensors=[]
    for shot,(t,v) in zip(train,responses):
        idx=_training_indices(t,shot.exposure_s,config.samples_per_shot)
        args=tensor_inputs(t[idx],known_shot(shot),preprocessing)
        target=torch.tensor(proxy_current(shot,v[idx],preprocessing),dtype=torch.float64).reshape(-1,1)
        tensors.append((shot,args,target,max(float(t[-1]),5*shot.exposure_s)))
    if start_epoch == 0:
        # Fixed algorithm, fitted independently from each fold's TRAINING responses.
        projections=[]
        for shot,args,target,_ in tensors:
            predicted=model(*args).detach()
            scale=preprocessing['training_current_rms_A'][shot.shot_id]
            projections.append((shot,float(torch.mean(predicted*target))/scale**2,
                                float(torch.mean(predicted*predicted))/scale**2))
        if config.calibrate_observation:
            groups=[]
            for bias in sorted({s.bias_v for s in train}):
                selected=[(shot,dot,norm) for shot,dot,norm in projections if shot.bias_v==bias]
                dot=sum(row[1] for row in selected)
                groups.append({'bias_v':bias,'sign':1. if dot>=0 else -1.,
                               'training_shots':[row[0].shot_id for row in selected],
                               'weighted_kernel_projection':dot})
            global_dot=sum(row[1] for row in projections)
            calibration={'method':'Training-only initial-kernel least-squares polarity by known bias, with shared empirical effective-area calibration',
                         'fallback_sign':1. if global_dot>=0 else -1.,'bias_groups':groups,
                         'interpretation':'Empirical observation/source-candidate direction, not calibrated instrumentation or established device geometry.'}
        numerator=sum(dot*observation_sign(known_shot(shot),calibration) for shot,dot,norm in projections)
        denominator=sum(norm for shot,dot,norm in projections)
        area=float(model.area_cm2.detach())*max(numerator/max(denominator,1e-300),0.)
        if config.calibrate_observation:
            lower=max(1e-16,min(model_config.area_min_cm2,area/100.))
            model_config=replace(model_config,area_min_cm2=lower)
            model.config=model_config
            calibration['initial_least_squares_area_cm2']=area
            calibration['area_lower_bound_rule']='max(1e-16 cm2, min(configured prior minimum, training least-squares area/100))'
            calibration['effective_area_min_cm2']=lower
        c=model_config
        low,high=c.area_min_cm2,c.area_max_cm2
        fraction=np.clip(math.log(max(area,low)/low)/math.log(high/low),.01,.99)
        with torch.no_grad(): model.area_raw.fill_(math.log(fraction/(1-fraction)))
    begin=time.monotonic()
    def package(epoch):
        cp={'format_version':1,'model_state':model.state_dict(),'optimizer_state':optimizer.state_dict(),
            'torch_rng_state':torch.get_rng_state(),'completed_epochs':epoch,'history':history,
            'model_config':model_config.to_dict(),'run_config':asdict(config),'feature_names':FEATURE_NAMES,
            'preprocessing':preprocessing,'source_calibration':calibration,'training_shots':[s.shot_id for s in train],
            'training_conditions':[known_shot(s) for s in train],'training_file_sha256':training_hashes,
            'heldout_conditions':known_shot(heldout),'requested_time_s':requested.tolist(),'baseline':baseline,
            'prediction_grid':{'original_distinct_times':len(full_requested),'exported_times':len(requested),'method':'time-only bounded sampling: uniform record + linear pulse + logarithmic tail; full endpoints retained'},
            'units':{'time':'s','current':'A','voltage':'V','dose_rate':'rad(Si)/s','carrier_density':'cm^-3'},
            'target_assumption':'Instrument-polarity (voltage minus training-fitted DC reference)/load is a load-current proxy, not a measured parallel source current.',
            'time_transform':{'physical_time_s':'csv_time_s - trigger_s','internal_time_scale_s':model_config.to_dict().get('time_scale_s'), 'trigger_s':heldout.trigger_s},
            'reproducibility':source,'selection':'fixed final epoch; no held-out response selection'}
        cp['model_sha256']=semantic_model_hash(cp)
        return cp
    model.train()
    for epoch in range(start_epoch,config.epochs):
        optimizer.zero_grad(set_to_none=True)
        losses=[];pdes=[]
        for shot,args,target,tmax in tensors:
            pred=model(*args)*observation_sign(known_shot(shot),calibration)
            scale=preprocessing['training_current_rms_A'][shot.shot_id]
            losses.append(torch.mean(((pred-target)/scale)**2))
            n=config.collocation_per_shot
            # Half early-pulse points, half full relaxation window, independent of response.
            tc=torch.rand((n,1),dtype=torch.float64)*tmax
            tc[:n//2]=torch.rand((n//2,1),dtype=torch.float64)*(2*shot.exposure_s)
            xi=torch.rand((n,1),dtype=torch.float64)
            _,f,d,e=tensor_inputs(tc.detach().numpy(),known_shot(shot),preprocessing)
            residual=model.residual(xi,tc,f,d,e)
            residual=residual/max(shot.dose_rate_rad_s/model_config.dose_reference_rad_s,1e-12)
            pdes.append(torch.mean(residual**2))
        loss_data=torch.stack(losses).mean();loss_pde=torch.stack(pdes).mean()
        loss=loss_data+config.physics_weight*loss_pde
        if not torch.isfinite(loss): raise FloatingPointError(f'{heldout_id} epoch {epoch+1}: nonfinite loss')
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),config.grad_clip,error_if_nonfinite=True)
        optimizer.step()
        row={'epoch':epoch+1,'loss':float(loss.detach()),'data_loss':float(loss_data.detach()),'pde_loss':float(loss_pde.detach()),'gradient_norm_before_clip':float(grad)}
        history.append(row)
        if (epoch+1)%config.checkpoint_every==0 or epoch+1==config.epochs:
            save_checkpoint(latest,package(epoch+1))
            write_json(fold/'training_history.json',history)
            print(f'{heldout_id} epoch {epoch+1}/{config.epochs}: data={row["data_loss"]:.5g} PDE={row["pde_loss"]:.5g}',flush=True)
    checkpoint=package(config.epochs)
    save_checkpoint(fold/'checkpoint.pt',checkpoint)
    t,pred,base=predict_checkpoint(checkpoint)
    np.savez(fold/'prediction.npz',time_s=t,current_a=pred,baseline_a=base)
    np.savetxt(fold/'prediction.csv',np.column_stack([t,pred,base]),delimiter=',',header='physical_time_s,pinn_current_A,baseline_current_A',comments='')
    pwl=export_pwl(t,pred,fold/'pulse.txt',metadata={'shot_id':heldout_id,'model_sha256':checkpoint['model_sha256'],'source_current_assumption':checkpoint['target_assumption'],'observation_sign':observation_sign(known_shot(heldout),calibration),'source_direction_calibration':calibration['method']},repository_root=Path(root))
    prepare_circuit(fold,load_ohm=heldout.load_ohm,bias_v=heldout.bias_v,diode=heldout.diode,repository_root=Path(root))
    freeze={'status':'prediction_frozen_before_heldout_response_access','heldout_id':heldout_id,
            'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'model_sha256':checkpoint['model_sha256'],
            'files':{name:sha256(fold/name) for name in ('checkpoint.pt','prediction.npz','prediction.csv','pulse.txt','pulse.metadata.json','circuit.cir','3Diodes.lib')},
            'training_shots':checkpoint['training_shots'],'prediction_inputs':known_shot(heldout),
            'completed_epochs':config.epochs,'training_runtime_s':time.monotonic()-begin,'pwl_metadata':pwl}
    write_json(fold/'frozen.json',freeze)
    return fold


def verify_frozen(fold):
    fold=Path(fold)
    frozen=json.loads((fold/'frozen.json').read_text())
    for name,digest in frozen['files'].items():
        if sha256(fold/name)!=digest: raise ValueError(f'Frozen prediction artifact changed: {fold/name}')
    return frozen


def evaluate_fold(fold, shot, *, images_dir=None):
    fold=Path(fold)
    frozen=verify_frozen(fold)
    if frozen['heldout_id']!=shot.shot_id: raise ValueError('Evaluation shot does not match frozen fold')
    if frozen['prediction_inputs']!=known_shot(shot): raise ValueError('Evaluation conditions changed since prediction freeze')
    checkpoint=load_checkpoint(fold/'checkpoint.pt')
    # First permissible held-out response access is below this verified freeze barrier.
    t,v=load_response(shot)
    pred=np.load(fold/'prediction.npz')
    mask=(t>=pred['time_s'][0])&(t<=pred['time_s'][-1])
    t,v=t[mask],v[mask]
    p=np.interp(t,pred['time_s'],pred['current_a']);b=np.interp(t,pred['time_s'],pred['baseline_a'])
    reference=voltage_reference(known_shot(shot),checkpoint['preprocessing'])
    y=proxy_current(shot,v,checkpoint['preprocessing'])
    provenance=getattr(shot,'provenance',{})
    timing=bool(getattr(shot,'trigger_verified',False))
    metrics={'shot_id':shot.shot_id,'training_shots':frozen['training_shots'],'diode':shot.diode,'load_ohm':shot.load_ohm,'bias_v':shot.bias_v,
             'target':'load-current proxy: instrument-polarity (V - training-fitted DC reference)/R, A',
             'training_fitted_voltage_reference_V':reference,'evaluated_after_prediction_freeze':True,
             'response_file_sha256_after_freeze':sha256(shot.csv_path),
             'pinn':waveform_metrics(t,y,p,peak_timing_valid=timing),
             'baseline':waveform_metrics(t,y,b,peak_timing_valid=timing)}
    write_json(fold/'metrics.json',metrics)
    if images_dir is not None:
        plot_fold(Path(images_dir)/f'{shot.shot_id}.png',shot.shot_id,t,v-reference,p,b,shot.load_ohm,shot.polarity,metrics)
    return metrics


def summarize_study(study_dir, shots, *, images_dir=None):
    study=Path(study_dir)
    folds=[]
    for shot in shots:
        fold=study/shot.shot_id
        if (fold/'frozen.json').exists(): folds.append(evaluate_fold(fold,shot,images_dir=images_dir))
    if not folds: raise ValueError(f'No completed frozen folds under {study}')
    strata=[]
    for bias,load in sorted({(f['bias_v'],f['load_ohm']) for f in folds}):
        subset=[f for f in folds if f['bias_v']==bias and f['load_ohm']==load]
        strata.append({'bias_v':bias,'load_ohm':load,'fold_count':len(subset),'aggregate':aggregate_metrics(subset)})
    summary={'diode':shots[0].diode,'protocol':'whole-shot within-diode LOOCV','folds':folds,
             'aggregate':aggregate_metrics(folds),'condition_strata':strata,'completed_folds':len(folds),'eligible_folds':len(shots),
             'complete':len(folds)==len(shots),'metric_definitions':{
                 'mae_rmse':'Unweighted arithmetic mean over all finite paired evaluation samples.',
                 'nrmse_range':'RMSE / (max(measured)-min(measured)); null when denominator <= max(1e-12 A, 1e-12*peak_A).',
                 'peak_magnitude_error_A':'Absolute difference of max absolute current on the evaluation grid.',
                 'charge_error_C':'Absolute difference of signed trapezoidal integrals over physical time.',
                 'peak_time_error_s':'Absolute time difference between max absolute currents; omitted without verified independent trigger.',
                 'window':'Full finite held-out measurement grid inside the frozen prediction support; no response-selected window.'},
             'caveat':'Sparse-trial validation has high variance. Load-current proxy is not direct radiation-source measurement. No broad generalization claim.'}
    write_json(study/'summary.json',summary)
    import csv
    with (study/'fold_metrics.csv').open('w',newline='') as f:
        keys=['shot_id','model','mae_A','rmse_A','nrmse_range','peak_magnitude_error_A','charge_error_C','peak_time_error_s']
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        for fold in folds:
            for name in ('pinn','baseline'):
                writer.writerow({'shot_id':fold['shot_id'],'model':name,**{k:fold[name][k] for k in keys[2:]}})
    if images_dir is not None: plot_summary(Path(images_dir)/'overview.png',folds)
    return summary
