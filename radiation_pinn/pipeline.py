"""Whole-shot LOOCV with an explicit prediction freeze before response access."""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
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
from .data import load_time_grid, load_response
from .physics import ModelConfig, RadiationPINN
from .baseline import fit_baseline, predict_baseline
from .sampling import select_time_indices
from .metrics import waveform_metrics

# Read this file in three stages: train_fold() learns from N-1 whole shots;
# freeze_current_source() saves the prediction and circuit; evaluate_fold()
# finally reads the remaining shot to measure how well the prediction worked.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTECTED = {'data','references','oldPINN','unused','venv','BruteForceResults','OLDdata','.git'}
FEATURE_NAMES = ['log10_dose_rate_rad_s','log10_exposure_s','bias_v','log10_load_ohm']


def write_json(path, value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    # Write completely to a temporary file before replacing the old result.
    # This reduces the chance of leaving half-written JSON after an interruption.
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    tmp.replace(path)


def safe_output(path, root=PROJECT_ROOT):
    root=Path(root).resolve()
    path=Path(path)
    path=(root/path).resolve() if not path.is_absolute() else path.resolve()
    # Resolve the path first so ../ cannot send generated files into raw data
    # or outside the repository. These directories are evidence, not outputs.
    if not path.is_relative_to(root) or path == root or path.relative_to(root).parts[0] in PROTECTED:
        raise ValueError(f'Output must be inside an unprotected project directory: {path}')
    return path


def safe_native_output(path, root=PROJECT_ROOT):
    """Native study outputs must not redirect through symbolic links."""
    root=Path(root).resolve()
    path=Path(path)
    if not path.is_absolute():
        path=root/path
    for candidate in (path,*path.parents):
        if candidate==root:
            break
        if candidate.is_symlink():
            raise ValueError(f'Native output path must not contain a symlink: {candidate}')
    return safe_output(path,root)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def known_shot(shot):
    # These are conditions known before the experiment, not measured response
    # samples. They are allowed inputs even for the shot being held out.
    return {'shot_id':shot.shot_id,'diode':shot.diode,'dose_rate_rad_s':float(shot.dose_rate_rad_s),
            'exposure_s':float(shot.exposure_s),'bias_v':float(shot.bias_v),'load_ohm':float(shot.load_ohm),
            'trigger_s':float(shot.trigger_s),'polarity':float(shot.polarity),
            'time_col':shot.time_col,'response_col':shot.response_col,'trigger_verified':bool(getattr(shot,'trigger_verified',False)),
            'provenance':getattr(shot,'provenance',{})}


def raw_features(conditions):
    # Dose, duration, and resistance span orders of magnitude: log10 makes
    # a tenfold change one input unit. Bias stays in volts so its sign survives.
    # The dose floor prevents log10(0); ordinary training requires positive dose.
    return np.asarray([math.log10(max(conditions['dose_rate_rad_s'],1.)),math.log10(conditions['exposure_s']),
                       conditions['bias_v'], math.log10(conditions['load_ohm'])],dtype=np.float64)


def voltage_reference(conditions, preprocessing):
    # Predict the DC voltage level using a line fitted to TRAINING shots:
    # V_reference = intercept + slope * known bias. No held-out V is needed.
    coeff=preprocessing['voltage_reference']['coefficients_V']
    return float(coeff[0]+coeff[1]*conditions['bias_v'])


def proxy_current(shot, voltage_v, preprocessing):
    # Ohm's law supplies our supervised target in amperes after removing DC.
    # This is a load-current estimate, NOT a direct measurement of the added
    # radiation source. Xyce must still test the complete circuit voltage.
    return shot.polarity*(voltage_v-voltage_reference(known_shot(shot),preprocessing))/shot.load_ohm


def fit_preprocessing(shots, responses):
    # The caller passes training shots only. Saving these statistics lets the
    # held-out inputs use exactly the same scaling without learning from them.
    x=np.stack([raw_features(known_shot(s)) for s in shots])
    center=x.mean(axis=0)
    scale=x.std(axis=0)
    # Standardization gives (feature - mean) / standard deviation. If all
    # training shots share a feature, divide by 1 rather than nearly zero.
    scale=np.where(scale>1e-8,scale,1.)
    reference_x=[];reference_y=[];reference_ids=[]
    for shot,(t,v) in zip(shots,responses):
        # Negative times are valid pre-trigger measurements. Their median
        # estimates the steady voltage before radiation for this training shot.
        before=t<0
        if before.any():
            reference_x.append([1.,shot.bias_v])
            reference_y.append(float(np.median(v[before])))
            reference_ids.append(shot.shot_id)
    if reference_x:
        design=np.asarray(reference_x)
        rank=int(np.linalg.matrix_rank(design))
        # Fitting both intercept and slope needs more than one bias value.
        # If the data cannot identify a slope, use one shared voltage offset.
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
    # One RMS scale per training shot makes the loss relative to its size.
    # This does NOT guarantee balanced influence on shared model parameters:
    # long quiet records can have a tiny RMS even when their pulse is large.
    # The 1e-12 A floor avoids division by zero for a nearly flat training trace.
    prep['training_current_rms_A']={s.shot_id:max(float(np.sqrt(np.mean(proxy_current(s,v,prep)**2))),1e-12)
                                    for s,(_,v) in zip(shots,responses)}
    return prep


def tensor_inputs(time_s, conditions, preprocessing):
    # For M times: t, dose, exposure each have shape [M, 1]; features are [M, 4].
    # expand repeats one shot's four conditions alongside every requested time.
    # float64 matches the model's double precision for physics derivatives.
    t=torch.as_tensor(np.asarray(time_s).copy(),dtype=torch.float64).reshape(-1,1)
    f=(raw_features(conditions)-np.asarray(preprocessing['feature_center']))/np.asarray(preprocessing['feature_scale'])
    f=torch.as_tensor(f,dtype=torch.float64).reshape(1,-1).expand(len(t),-1)
    return t,f,torch.full_like(t,conditions['dose_rate_rad_s']),torch.full_like(t,conditions['exposure_s'])


# These are fixed training choices (hyperparameters), not values optimized
# by Adam. Choosing them using held-out errors would contaminate the LOOCV test.
@dataclass
class RunConfig:
    seed:int=1729
    epochs:int=30
    learning_rate:float=.001
    samples_per_shot:int=128
    collocation_per_shot:int=32
    data_weight:float=1.
    physics_weight:float=.1
    grad_clip:float=10.
    checkpoint_every:int=10
    prediction_grid_points:int=4096
    baseline_template_points:int=2048
    calibrate_observation:bool=False
    refine_current_initialization:bool=False
    threads:int=1
    model:dict=None
    study_notes:str='Fixed settings; last-epoch checkpoint.'
    # Legacy checkpoints without these fields keep their original proxy mode.
    target_mode:str='proxy'
    circuit_mode:str='diode-node'
    circuit_settings:dict=None
    circuit_library:str=None
    calibration:dict=None
    training_target:str="raw"
    evaluation_window:str="standard"

    def validate(self):
        if not isinstance(self.refine_current_initialization, bool):
            raise ValueError("refine_current_initialization must be a boolean")
        if self.evaluation_window not in ("standard", "first-pulse"):
            raise ValueError("evaluation_window must be standard or first-pulse")
        if self.training_target not in ("raw", "first-pulse"):
            raise ValueError("training_target must be raw or first-pulse")
        if self.training_target != "raw" and self.target_mode != "voltage":
            raise ValueError("First-pulse targets require circuit-aware voltage training")
        for k in ('epochs','samples_per_shot','collocation_per_shot','checkpoint_every','threads','prediction_grid_points','baseline_template_points'):
            if not isinstance(getattr(self,k),int) or getattr(self,k)<1:
                raise ValueError(f'{k} must be a positive integer')
        for k in ('learning_rate','grad_clip','data_weight'):
            if not np.isfinite(getattr(self,k)) or getattr(self,k)<=0:
                raise ValueError(f'{k} must be positive and finite')
        if not np.isfinite(self.physics_weight) or self.physics_weight<0:
            raise ValueError('physics_weight must be finite and nonnegative')
        if self.model is None: self.model={}
        if self.prediction_grid_points<8 or self.baseline_template_points<8: raise ValueError('Prediction and baseline grids need at least 8 points')
        ModelConfig.from_dict(self.model)
        if (self.refine_current_initialization or self.model.get("learn_prompt_ratio", False)) and self.target_mode != "voltage":
            raise ValueError("Current readout calibration requires measured-voltage training")
        if self.target_mode not in ('proxy', 'voltage'):
            raise ValueError('target_mode must be proxy or voltage')
        if self.circuit_mode not in ('diode-node', 'load-node', 'report-node'):
            raise ValueError('circuit_mode must be diode-node, load-node or report-node')
        if self.circuit_mode == 'report-node' and self.calibrate_observation:
            raise ValueError('report-node uses the documented positive K-to-A source; disable sign calibration')
        if self.model.get('radiation_input') == 'pcd' and self.target_mode != 'voltage':
            raise ValueError('PCD workflow requires measured-voltage supervision')
        if self.circuit_settings is None: self.circuit_settings={}
        if not isinstance(self.circuit_settings,dict):
            raise ValueError('circuit_settings must be a dictionary')
        if self.circuit_library is not None:
            if not isinstance(self.circuit_library,str) or not self.circuit_library.strip():
                raise ValueError('circuit_library must be a repository-local library path')
            if self.target_mode != 'voltage':
                raise ValueError('An explicit circuit_library requires voltage training')
        if self.calibration is not None:
            if not isinstance(self.calibration,dict):
                raise ValueError('calibration must be a JSON-safe provenance dictionary')
            try:
                json.dumps(self.calibration,sort_keys=True,allow_nan=False)
            except (TypeError,ValueError) as exc:
                raise ValueError('calibration must be a JSON-safe provenance dictionary') from exc
        if self.target_mode == 'voltage':
            from .voltage_circuit import CircuitConfig
            CircuitConfig.from_dict({**self.circuit_settings, 'measurement_mode': self.circuit_mode})
        return self


def resolve_circuit_library(library=None, *, root=PROJECT_ROOT):
    """Admit only explicit local SPICE evidence, never private/raw-data paths."""
    root=Path(root).resolve()
    from project_paths import circuit_library
    relative=circuit_library(root).relative_to(root) if library is None else Path(library)
    if '..' in relative.parts:
        raise ValueError('Circuit library path must not contain parent traversal')
    candidate=relative if relative.is_absolute() else root/relative
    if root == PROJECT_ROOT and candidate == root/'netlists/3Diodes.lib':
        candidate = circuit_library(root)
    try:
        parts=candidate.relative_to(root).parts
    except ValueError as exc:
        raise ValueError('Circuit library must stay under repository netlists/ or results/') from exc
    if len(parts)<2 or not (parts[0] in {'netlists','results'} or parts[:2] == ('experimental_setup','netlists')) or candidate.suffix.lower()!='.lib':
        raise ValueError('Circuit library must be a .lib file under repository netlists/ or results/')
    cursor=root
    for part in parts:
        cursor=cursor/part
        if cursor.is_symlink():
            raise ValueError('Circuit library paths must not traverse symlinks')
    if not candidate.is_file():
        raise FileNotFoundError(f'Circuit library not found: {candidate}')
    return candidate


def semantic_model_hash(checkpoint):
    # A SHA-256 fingerprint identifies weights and the state needed to predict.
    # It avoids depending on timestamps or the binary checkpoint file layout.
    h=hashlib.sha256()
    for key,tensor in sorted(checkpoint['model_state'].items()):
        a=tensor.detach().cpu().contiguous().numpy()
        h.update(key.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    keys=['model_config','preprocessing','training_shots','training_file_sha256','baseline','feature_names']
    if 'source_calibration' in checkpoint: keys.append('source_calibration')
    if 'radiation_profiles' in checkpoint: keys.append('radiation_profiles')
    if 'circuit_model' in checkpoint: keys += ['circuit_model','run_config']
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
    # eval() selects prediction behavior in PyTorch. It does not disable
    # derivatives; spatial derivatives are still required to compute current.
    model.eval()
    return model


def observation_sign(conditions, calibration):
    # If enabled, this empirical sign was learned from training shots grouped
    # by known bias. An unseen bias uses the shared training-derived fallback.
    for group in calibration.get('bias_groups',[]):
        if conditions['bias_v']==group['bias_v']:
            return float(group['sign'])
    return float(calibration.get('fallback_sign',1.))


def radiation_profile_from_checkpoint(checkpoint, conditions=None):
    """Recover an independent PCD input without opening any measurement file."""
    if checkpoint.get('model_config', {}).get('radiation_input', 'rounded') != 'pcd':
        return None
    from .radiation_input import RadiationProfile
    conditions = checkpoint['heldout_conditions'] if conditions is None else conditions
    identity = conditions.get('shot_id')
    values = checkpoint.get('radiation_profiles', {}).get(identity)
    if values is None:
        raise ValueError(f'No saved independent PCD input for {identity}; supply a checkpoint containing that shot')
    return RadiationProfile.from_dict(values)


def radiation_grid_options(profile):
    if profile is None:
        return {}
    return {'radiation_start_s': profile.origin_s, 'radiation_end_s': profile.end_s}


def predict_checkpoint(checkpoint, time_s=None, conditions=None):
    # A saved checkpoint already contains the model, scaling, conditions, time
    # grid, and baseline. Inference here needs no measured response CSV.
    if isinstance(checkpoint,(str,Path)): checkpoint=load_checkpoint(checkpoint)
    t=np.asarray(checkpoint['requested_time_s'] if time_s is None else time_s,dtype=float)
    c=checkpoint['heldout_conditions'] if conditions is None else conditions
    if c['diode']!=checkpoint['heldout_conditions']['diode']:
        raise ValueError('Checkpoint is for a single diode; cross-diode inference is a separate experiment')
    model=model_from_checkpoint(checkpoint)
    profile=radiation_profile_from_checkpoint(checkpoint,c)
    values=[]
    # Current includes carrier-density gradients at the device boundaries.
    # Keep autograd available to calculate those slopes, but do not backpropagate
    # a loss or update weights. Blocks limit memory; detach releases each graph.
    with torch.enable_grad():
        for block in np.array_split(t,max(1,math.ceil(len(t)/1024))):
            args=tensor_inputs(block,c,checkpoint['preprocessing'])
            values.append(model(*args,radiation_profile=profile).detach().cpu().numpy().reshape(-1))
    prediction=np.concatenate(values)*observation_sign(c,checkpoint.get('source_calibration',{}))
    if not np.isfinite(prediction).all(): raise FloatingPointError('Checkpoint inference returned nonfinite current')
    return t,prediction,predict_baseline(checkpoint['baseline'],t,dose_rate_rad_s=c['dose_rate_rad_s'],exposure_s=c['exposure_s'],load_ohm=c['load_ohm'],bias_v=c['bias_v'])



def predict_voltage_checkpoint(checkpoint, time_s=None, conditions=None):
    """Predict current and circuit voltage without opening any response files."""
    from .voltage_training import circuit_from_checkpoint
    if isinstance(checkpoint,(str,Path)): checkpoint=load_checkpoint(checkpoint)
    requested=np.asarray(checkpoint['requested_time_s'] if time_s is None else time_s,dtype=float)
    conditions=checkpoint['heldout_conditions'] if conditions is None else conditions
    circuit=circuit_from_checkpoint(checkpoint)
    profile=radiation_profile_from_checkpoint(checkpoint,conditions)
    grid=circuit.integration_grid(requested,conditions['exposure_s'],**radiation_grid_options(profile))
    _,current,_=predict_checkpoint(checkpoint,grid,conditions)
    with torch.no_grad():
        voltage=circuit.simulate(torch.as_tensor(grid,dtype=torch.float64),
                                 torch.as_tensor(current,dtype=torch.float64),
                                 load_ohm=conditions['load_ohm'],bias_v=conditions['bias_v'])
    indices=np.searchsorted(grid,requested)
    return requested,current[indices],voltage.detach().cpu().numpy()[indices]


def _training_indices(t, exposure, n, *, radiation_profile=None):
    # Sampling uses known time/exposure only. Include trigger vicinity alongside the full window.
    uniform=np.linspace(0,len(t)-1,min(n,len(t)),dtype=int)
    start=0. if radiation_profile is None else radiation_profile.origin_s
    end=5*exposure if radiation_profile is None else max(5*exposure,radiation_profile.end_s+2*exposure)
    event=np.flatnonzero((t>=start)&(t<=end))
    if len(event)>n: event=event[np.linspace(0,len(event)-1,n,dtype=int)]
    return np.unique(np.concatenate([uniform,event]))


def sample_collocation_times(n, end_s, exposure_s, profile=None):
    """Fixed input-only ADE sampling, shared with the operations profiler."""
    start=0. if profile is None else profile.origin_s
    early_end=2*exposure_s if profile is None else profile.end_s+(profile.end_s-start)
    times=start+torch.rand((n,1),dtype=torch.float64)*(end_s-start)
    times[:n//2]=start+torch.rand((n//2,1),dtype=torch.float64)*(early_end-start)
    return times


def _source_metadata():
    # Record code fingerprints and library versions so a result can be traced
    # to the exact implementation. Raw source hashes include comments too.
    try:
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=PROJECT_ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError): commit=None
    from project_paths import source_files
    files=source_files(PROJECT_ROOT)
    return {'git_commit':commit,'source_sha256':{str(p.relative_to(PROJECT_ROOT)):sha256(p) for p in sorted(files)},
            'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,'device':'cpu','dtype':'float64'}


def train_fold(shots, heldout_id, config, fold_dir, *, root=PROJECT_ROOT, resume=False, export_source=True, radiation_profiles=None):
    """Pre-evaluation path. The held-out response is never loaded or hashed here."""
    config.validate()
    if radiation_profiles is not None and config.model.get('radiation_input') != 'pcd':
        raise ValueError('Explicit independent profiles require the PWL radiation input mode')
    if config.calibration is not None:
        reserved=config.calibration.get('reserved_reference_ids',[])
        reference=config.calibration.get('reference_id')
        if not isinstance(reserved,list) or any(not isinstance(identity,str) for identity in reserved):
            raise ValueError('Calibration reserved_reference_ids must be a list of shot IDs')
        if reference is not None and not isinstance(reference,str):
            raise ValueError('Calibration reference_id must identify one shot')
        if heldout_id in reserved or heldout_id==reference:
            raise ValueError('A reserved calibration reference cannot be a held-out evaluation fold')
    fold=safe_output(fold_dir,root)
    circuit=None
    circuit_metadata=None
    selected_library=resolve_circuit_library(config.circuit_library,root=root) if config.target_mode=='voltage' else None
    if config.target_mode == 'voltage':
        from .voltage_circuit import CircuitConfig, SMAJ400ACircuit
        circuit_config=CircuitConfig.from_dict({
            **config.circuit_settings, 'measurement_mode': config.circuit_mode})
        library=selected_library
        if config.circuit_library is not None:
            # Copy before fitting so native training and later Xyce use the
            # same bytes even if the calibration output is changed afterward.
            fold.mkdir(parents=True,exist_ok=True)
            library=fold/'3Diodes.lib'
            if library.is_symlink():
                raise ValueError('Fold circuit library must not be a symlink')
            if library.exists():
                if not resume or sha256(library)!=sha256(selected_library):
                    raise ValueError('Existing fold circuit library differs; use a new study')
            else:
                library.write_bytes(selected_library.read_bytes())
        circuit=SMAJ400ACircuit(circuit_config,
            library_path=library,
            allow_calibrated_parameters=config.circuit_library is not None)
        circuit_metadata={**circuit.provenance(), 'config': circuit_config.to_dict(),
            'library_parameters': circuit.library_parameters,
            'library_sha256': sha256(library),
            'mapping_status': ('Reported electrode/readout mapping; ideal bias supply, no cable'
                if config.circuit_mode=='report-node' else
                'Provisional: experimental measurement terminals/reference unverified'),
            'voltage_mapping': 'Fixed metadata polarity * raw measured voltage; no DC subtraction'}
        if config.circuit_library is not None:
            circuit_metadata.update(library_variant='bounded_dfor_calibration',
                library_source=str(selected_library.relative_to(Path(root).resolve())),
                library_artifact='3Diodes.lib')
    fold.mkdir(parents=True,exist_ok=True)
    matches=[s for s in shots if s.shot_id==heldout_id]
    if len(matches)!=1: raise ValueError(f'Held-out shot {heldout_id} must occur exactly once')
    # One fold means excluding an entire experiment, not a few time samples.
    # A fresh model is trained on the other N-1 shots of the same diode type.
    heldout=matches[0]
    train=[s for s in shots if s.shot_id!=heldout_id]
    if not train: raise ValueError('Within-diode LOOCV requires at least two eligible shots')
    if any(s.dose_rate_rad_s<=0 for s in shots): raise ValueError('LOOCV shot eligibility requires positive dose; zero-dose physics remains tested separately')
    if len({s.shot_id for s in shots})!=len(shots): raise ValueError('Duplicate shot IDs in study')
    if any(s.diode!=heldout.diode for s in train): raise ValueError('Main LOOCV must stay within one diode type')
    # Independent radiation measurements are admitted inputs, not diode targets.
    # Save every profile in the checkpoint so future inference needs no CSV.
    profiles={}
    if config.model.get('radiation_input') == 'pcd':
        from validation.physics.barephysics.pcd_source import load_profile
        from .radiation_input import RadiationProfile
        if radiation_profiles is None:
            profiles={s.shot_id:RadiationProfile.from_dict(load_profile(s)) for s in shots}
        else:
            # Optional input adapter for declared synthetic forcing. It supplies
            # radiation only, never a diode target or response-derived alignment.
            if not isinstance(radiation_profiles, dict) or set(radiation_profiles) != {s.shot_id for s in shots}:
                raise ValueError('Independent profile IDs must exactly match the selected known shots')
            profiles={identity:RadiationProfile.from_dict(value) for identity,value in radiation_profiles.items()}
            for profile in profiles.values():
                audit=profile.audit
                if audit.get('diode_response_read') is not False or audit.get('response_selected_shift_s') != 0.:
                    raise ValueError('Explicit profiles require independent-input provenance and no response alignment')
    profile_snapshots={identity:value.to_dict() for identity,value in profiles.items()}
    # Known grid only: independent of held-out response values, even response NaNs.
    full_requested=load_time_grid(heldout)
    # Keep a bounded number of times across the record, pulse, and tail.
    # Neither the selected times nor the grid density depends on pulse voltage.
    requested=full_requested[select_time_indices(full_requested,heldout.exposure_s,config.prediction_grid_points)]
    if circuit is not None:
        # The source grid resolves the known exposure even if recorded times are coarse.
        # These added times are predictions, never invented measured targets.
        requested=circuit.integration_grid(requested,heldout.exposure_s,
            **radiation_grid_options(profiles.get(heldout_id)))
    if len(requested)<2: raise ValueError(f'{heldout_id}: prediction requires at least two distinct finite timestamps')
    # This is the only response data admitted to fitting; the held-out CSV
    # response must stay unopened until prediction and export have been frozen.
    responses=[load_response(s) for s in train]
    target_audit={}
    if config.training_target == 'first-pulse':
        from .first_pulse import extract_first_pulse
        transformed=[]
        for shot,(target_time,voltage) in zip(train,responses):
            target,audit=extract_first_pulse(target_time,voltage,shot.exposure_s)
            transformed.append((target_time,target))
            target_audit[shot.shot_id]=audit
        responses=transformed
    preprocessing=fit_preprocessing(train,responses)
    if target_audit:
        preprocessing['training_target_transform']={
            'kind':'first-pulse', 'fitted_on_shots':[s.shot_id for s in train],
            'shots':target_audit,
            'meaning':'Later training excursions replaced with pre-pulse baseline; original files preserved'}
    if circuit is not None:
        preprocessing['voltage_scale_floor_V']=1e-3
        preprocessing['training_voltage_scale_V']={
            shot.shot_id:max(float(np.ptp(voltage)),1e-3)
            for shot,(_,voltage) in zip(train,responses)}
        preprocessing['voltage_loss_scaling']='Per-training-shot voltage range, floor 1 mV; no DC subtraction'
    training_hashes={s.shot_id:sha256(s.csv_path) for s in train}
    # Seed all random generators before creating the network or sampling PDE
    # points. Fixed seeds and deterministic operations help reproduce the run
    # in the recorded environment; they do not guarantee a good fit.
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    random.seed(config.seed);np.random.seed(config.seed);torch.manual_seed(config.seed)
    model_config=ModelConfig.from_dict(config.model)
    model=RadiationPINN(model_config,feature_dim=len(FEATURE_NAMES)).double()
    # Adam changes the network weights/biases and the trainable effective area.
    # Material constants in ModelConfig are fixed assumptions, not learned
    # device parameters. The learning rate sets the size of optimizer updates.
    optimizer=torch.optim.Adam(model.parameters(),lr=config.learning_rate)
    history=[];start_epoch=0
    calibration={'method':'fixed positive orientation; physical-area prior','fallback_sign':1.,'bias_groups':[]}
    latest=fold/'latest.pt'
    if (fold/'frozen.json').exists() and not latest.exists():
        raise FileExistsError('Frozen fold has no resume checkpoint; choose a new study to retrain')
    if latest.exists() and not resume:
        raise FileExistsError(f'{latest} exists; use --resume or choose a new study name')
    # Resume is strict: weights alone are insufficient. Settings, training
    # data, known held-out inputs, and training-source fingerprints must still match.
    # Even comment-only edits to these training files require a new study.
    if resume and latest.exists():
        previous=load_checkpoint(latest)
        critical=['radiation_pinn/'+name+'.py' for name in ('pipeline','data','sampling','baseline')]
        critical += ['PINN/physics.py','experimental_setup/experiments.py',
                     'experimental_setup/experiments.csv','experimental_setup/provenance.json',
                     'experimental_setup/diodes.py','training_setup.py','train.py']
        if circuit is not None:
            critical += ['radiation_pinn/voltage_circuit.py','radiation_pinn/voltage_training.py']
            if previous.get('circuit_model') != circuit_metadata:
                raise ValueError('Cannot resume: training circuit changed')
        if config.training_target == 'first-pulse':
            critical += ['radiation_pinn/first_pulse.py']
        if profiles:
            critical += ['PINN/radiation_input.py','validation/physics/barephysics/pcd_source.py']
            if previous.get('radiation_profiles') != profile_snapshots:
                raise ValueError('Cannot resume: independent radiation inputs changed')
        previous_sources=previous['reproducibility']['source_sha256']
        if any(previous_sources.get(name)!=sha256(PROJECT_ROOT/name) for name in critical):
            raise ValueError('Cannot resume: training implementation source changed')
        if asdict(RunConfig(**previous['run_config']).validate())!=asdict(config) or previous['training_file_sha256']!=training_hashes or previous['training_conditions']!=[known_shot(s) for s in train] or previous['preprocessing']!=preprocessing or previous['heldout_conditions']!=known_shot(heldout) or not np.array_equal(previous['requested_time_s'],requested):
            raise ValueError('Cannot resume: run settings, training data/conditions/preprocessing, or known held-out inputs changed')
        if (fold/'frozen.json').exists():
            verify_frozen(fold)
            return fold
        model_config=ModelConfig.from_dict(previous['model_config'])
        model=RadiationPINN(model_config,feature_dim=len(FEATURE_NAMES)).double()
        optimizer=torch.optim.Adam(model.parameters(),lr=config.learning_rate)
        # Adam remembers moving averages of gradients; restore that state and
        # the random generator as well as weights to continue the same run.
        model.load_state_dict(previous['model_state']);optimizer.load_state_dict(previous['optimizer_state'])
        calibration=previous.get('source_calibration',calibration)
        torch.set_rng_state(previous['torch_rng_state']);start_epoch=previous['completed_epochs'];history=previous['history']
    centered_responses=[(t,v-voltage_reference(known_shot(s),preprocessing)) for s,(t,v) in zip(train,responses)]
    # A simple training-waveform baseline answers whether the PINN adds value.
    # It gets the same training-only DC subtraction and no held-out response.
    baseline=fit_baseline(train,centered_responses,max_points=config.baseline_template_points)
    source=_source_metadata()
    tensors=[]
    # Cache measured training samples once. _training_indices covers the whole
    # record plus the early event, selecting from time/exposure rather than peaks.
    for shot,(t,v) in zip(train,responses):
        idx=_training_indices(t,shot.exposure_s,config.samples_per_shot,
                              radiation_profile=profiles.get(shot.shot_id))
        args=tensor_inputs(t[idx],known_shot(shot),preprocessing)
        target=torch.tensor(proxy_current(shot,v[idx],preprocessing),dtype=torch.float64).reshape(-1,1)
        tensors.append((shot,args,target,max(float(t[-1]),5*shot.exposure_s)))
    voltage_batches=[]
    if circuit is not None:
        from .voltage_training import make_batches, initialize_current, voltage_loss
        voltage_batches=make_batches(train,responses,preprocessing,config,circuit,
                                     tensor_inputs,_training_indices,profiles=profiles)
        if start_epoch == 0:
            calibration=initialize_current(model,voltage_batches,circuit,
                                            calibrate_sign=config.calibrate_observation,
                                            refine_area=config.refine_current_initialization)
    if start_epoch == 0 and circuit is None:
        # Fixed algorithm, fitted independently from each fold's TRAINING responses.
        # Before gradient descent, compare the initial predicted shape with
        # each training target. dot measures signed agreement; norm measures
        # predicted energy. RMS normalization does not guarantee equal influence:
        # a large predicted/target-scale ratio can dominate the area denominator.
        # See docs/MAGNITUDE_AND_VALIDATION.md for the measured imbalance.
        projections=[]
        for shot,args,target,_ in tensors:
            predicted=model(*args).detach()
            scale=preprocessing['training_current_rms_A'][shot.shot_id]
            projections.append((shot,float(torch.mean(predicted*target))/scale**2,
                                float(torch.mean(predicted*predicted))/scale**2))
        # Optional sign calibration chooses + or - per training bias group.
        # This is empirical curve matching, not proof of instrument polarity.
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
        # With the initial waveform shape fixed, numerator/denominator is the
        # least-squares amplitude multiplier. Current is proportional to area,
        # so use it to initialize area within bounds, even with sign calibration off.
        numerator=sum(dot*observation_sign(known_shot(shot),calibration) for shot,dot,norm in projections)
        denominator=sum(norm for shot,dot,norm in projections)
        area=float(model.area_cm2.detach())*max(numerator/max(denominator,1e-300),0.)
        # In calibrated mode, the allowed lower area bound can also shrink
        # using training data. Treat this as an effective fit parameter; it is
        # not an independent measurement of the diode's physical area.
        if config.calibrate_observation:
            lower=max(1e-16,min(model_config.area_min_cm2,area/100.))
            model_config=replace(model_config,area_min_cm2=lower)
            model.config=model_config
            calibration['initial_least_squares_area_cm2']=area
            calibration['area_lower_bound_rule']='max(1e-16 cm2, min(configured prior minimum, training least-squares area/100))'
            calibration['effective_area_min_cm2']=lower
        c=model_config
        low,high=c.area_min_cm2,c.area_max_cm2
        # area_raw is unconstrained, but physics.py maps it through a sigmoid
        # onto the allowed logarithmic area interval. Invert that map here
        # to set its starting value without tracking this initialization in autograd.
        fraction=np.clip(math.log(max(area,low)/low)/math.log(high/low),.01,.99)
        with torch.no_grad(): model.area_raw.fill_(math.log(fraction/(1-fraction)))
    begin=time.monotonic()
    # A checkpoint is more than weights: keep optimizer state, losses, physics
    # settings, feature scaling, fitted reference/sign, and data/code identities.
    # This is sufficient for inference without reopening a held-out response.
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
        if profiles:
            cp['radiation_profiles']=profile_snapshots
            cp['time_transform']['radiation_profile_time']='internal_time = physical_time - saved profile.time_origin_s; plotted trigger unchanged'
            cp['prediction_inputs_scope']=('Known scalar conditions plus independent supplied radiation PWL; no diode-response input'
                if radiation_profiles is not None else
                'Known scalar conditions plus independent recorded PCD radiation trace; no diode-response input')
        if circuit_metadata is not None:
            cp['circuit_model']=circuit_metadata
            cp['target_assumption']=('ADE positive K-to-A source trained through reported electrode/readout circuit against full measured voltage; ideal bias and no cable'
                if config.circuit_mode=='report-node' else
                'ADE source trained through fixed circuit equations against measured voltage; provisional measurement mapping.')
            cp['prediction_grid']['method']='Time-only native samples plus dense exposure grid and logarithmic relaxation tail'
        cp['model_sha256']=semantic_model_hash(cp)
        return cp
    model.train()
    # One epoch here visits every training shot and takes ONE optimizer step.
    # It is not a random train/test split or a separate model per waveform sample.
    for epoch in range(start_epoch,config.epochs):
        # PyTorch accumulates gradients; clear the previous epoch before backward().
        optimizer.zero_grad(set_to_none=True)
        losses=[];pdes=[]
        for batch_index,(shot,args,target,tmax) in enumerate(tensors):
            sign=observation_sign(known_shot(shot),calibration)
            if circuit is not None:
                batch=voltage_batches[batch_index]
                current=model(*batch.inputs,radiation_profile=batch.radiation_profile)*sign
                losses.append(voltage_loss(current,batch,circuit))
            else:
                pred=model(*args)*sign
                scale=preprocessing['training_current_rms_A'][shot.shot_id]
                losses.append(torch.mean(((pred-target)/scale)**2))
            n=config.collocation_per_shot
            # Half early-pulse points, half full relaxation window, independent of response.
            profile=profiles.get(shot.shot_id)
            tc=sample_collocation_times(n,tmax,shot.exposure_s,profile)
            # Collocation points are synthetic checks of the differential
            # equation, not extra measured data. xi = x / device length is in [0,1].
            xi=torch.rand((n,1),dtype=torch.float64)
            _,f,d,e=tensor_inputs(tc.detach().numpy(),known_shot(shot),preprocessing)
            residual=model.residual(xi,tc,f,d,e,radiation_profile=profile)
            # physics.py already scales the ADE (ambipolar diffusion equation)
            # residual to dimensionless form. Divide by relative dose as well
            # so high-dose shots do not dominate the physics penalty by scale alone.
            residual=residual/max(shot.dose_rate_rad_s/model_config.dose_reference_rad_s,1e-12)
            pdes.append(torch.mean(residual**2))
        # First average samples within each shot, then average shots equally.
        # Raise data_weight to prioritize fitting the measured waveform without
        # changing voltage units, current export, or training-only normalization.
        # Total loss = data_weight * data loss + physics_weight * PDE loss.
        # The PDE term penalizes carrier-conservation violations at sampled points.
        # There is no separate pre-trigger loss here: physics.py enforces zero
        # pre-trigger radiation response through the model's formula.
        loss_data=torch.stack(losses).mean();loss_pde=torch.stack(pdes).mean()
        loss=config.data_weight*loss_data+config.physics_weight*loss_pde
        if not torch.isfinite(loss): raise FloatingPointError(f'{heldout_id} epoch {epoch+1}: nonfinite loss')
        # backward() computes d(loss)/d(parameter) through both measured-current
        # predictions and physics derivatives. Clip an oversized gradient norm
        # before Adam updates parameters; clipping does not promise convergence.
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),config.grad_clip,error_if_nonfinite=True)
        optimizer.step()
        # These are TRAINING objectives, not held-out validation errors. A low
        # loss alone does not establish accurate Xyce voltage or LOOCV predictions.
        row={'epoch':epoch+1,'loss':float(loss.detach()),'data_loss':float(loss_data.detach()),'pde_loss':float(loss_pde.detach()),'gradient_norm_before_clip':float(grad)}
        row['data_target']='measured_voltage' if circuit is not None else 'load_current_proxy'
        history.append(row)
        if (epoch+1)%config.checkpoint_every==0 or epoch+1==config.epochs:
            save_checkpoint(latest,package(epoch+1))
            write_json(fold/'training_history.json',history)
            print(f'{heldout_id} epoch {epoch+1}/{config.epochs}: data={row["data_loss"]:.5g} PDE={row["pde_loss"]:.5g}',flush=True)
    # Use the fixed final epoch, never the epoch that looks best on held-out data.
    # The resulting prediction is saved before the evaluator sees its answer.
    checkpoint=package(config.epochs)
    checkpoint['training_runtime_s']=time.monotonic()-begin
    save_checkpoint(fold/'checkpoint.pt',checkpoint)
    t,pred,base=predict_checkpoint(checkpoint)
    arrays={'time_s':t,'current_a':pred,'baseline_a':base}
    columns=[t,pred,base]
    header='physical_time_s,pinn_current_A,baseline_current_A'
    if circuit is not None:
        _,_,voltage=predict_voltage_checkpoint(checkpoint)
        arrays['voltage_v']=voltage
        columns.append(voltage)
        header+=',surrogate_voltage_V'
        write_json(fold/'circuit_model.json',circuit_metadata)
    np.savez(fold/'prediction.npz',**arrays)
    np.savetxt(fold/'prediction.csv',np.column_stack(columns),delimiter=',',header=header,comments='')
    if export_source:
        return freeze_current_source(fold,root=root)
    return fold


NATIVE_FROZEN_FILES=('checkpoint.pt','prediction.npz','prediction.csv','circuit_model.json','3Diodes.lib')


def verify_native_frozen(fold, *, root=PROJECT_ROOT):
    """Require the complete native receipt before checking its artifact hashes."""
    fold=safe_native_output(fold,root)
    receipt=fold/'frozen.json'
    if receipt.is_symlink() or not receipt.is_file():
        raise ValueError('Native freeze requires a regular frozen.json file')
    declared=json.loads(receipt.read_text())
    if not isinstance(declared,dict):
        raise ValueError('Native freeze receipt must be a JSON object')
    if (declared.get('kind')!='native_circuit_prediction_freeze'
            or declared.get('prediction_backend')!='native'
            or declared.get('status')!='prediction_frozen_before_heldout_response_access'):
        raise ValueError('Expected a completed native prediction freeze')
    files=declared.get('files')
    if not isinstance(files,dict) or not set(NATIVE_FROZEN_FILES).issubset(files):
        raise ValueError('Native freeze is missing required prediction artifacts')
    for name in files:
        if (not isinstance(name,str) or Path(name).name!=name
                or (fold/name).is_symlink() or not (fold/name).is_file()):
            raise ValueError('Frozen artifacts must be direct regular fold files')
    verified=verify_frozen(fold)
    if verified!=declared:
        raise ValueError('Native freeze receipt changed during verification')
    return verified


def freeze_native_prediction(fold, *, root=PROJECT_ROOT, training_runtime_s=None):
    """Freeze native voltage/current and circuit identity without external exports.

    Re-inference reads only the saved checkpoint and circuit library. It never
    opens a shot CSV, generates a netlist, or calls an external simulator.
    """
    fold=safe_native_output(fold,root)
    for name in (*NATIVE_FROZEN_FILES,'frozen.json'):
        if (fold/name).is_symlink():
            raise ValueError('Native artifacts must not be symlinks')
    if (fold/'frozen.json').exists():
        verify_native_frozen(fold,root=root)
        return fold
    checkpoint=load_checkpoint(fold/'checkpoint.pt')
    if 'circuit_model' not in checkpoint:
        raise ValueError('Native voltage freeze requires a saved differentiable circuit')
    torch.set_num_threads(checkpoint['run_config']['threads'])
    metadata=checkpoint['circuit_model']
    if json.loads((fold/'circuit_model.json').read_text())!=metadata:
        raise ValueError('Saved circuit model does not match checkpoint')
    library=(fold/'3Diodes.lib' if metadata.get('library_variant') else resolve_circuit_library(root=root))
    if sha256(library)!=metadata['library_sha256']:
        raise ValueError('Circuit library changed since voltage training')
    local_library=fold/'3Diodes.lib'
    if local_library.is_symlink():
        raise ValueError('Fold circuit library must not be a symlink')
    if local_library.exists() and sha256(local_library)!=metadata['library_sha256']:
        raise ValueError('Saved circuit library does not match checkpoint')
    if not local_library.exists():
        local_library.write_bytes(library.read_bytes())
    t,current,baseline=predict_checkpoint(checkpoint)
    _,_,voltage=predict_voltage_checkpoint(checkpoint)
    expected=dict(time_s=t,current_a=current,baseline_a=baseline,voltage_v=voltage)
    with np.load(fold/'prediction.npz',allow_pickle=False) as saved:
        for key,value in expected.items():
            if key not in saved or not np.array_equal(saved[key],value):
                raise ValueError(f'Saved prediction {key} does not match checkpoint inference')
    csv=np.loadtxt(fold/'prediction.csv',delimiter=',',skiprows=1,ndmin=2)
    if not np.array_equal(csv,np.column_stack((t,current,baseline,voltage))):
        raise ValueError('Saved prediction.csv does not match checkpoint inference')
    write_json(fold/'frozen.json',dict(kind='native_circuit_prediction_freeze',prediction_backend='native',
        status='prediction_frozen_before_heldout_response_access',
        heldout_id=checkpoint['heldout_conditions']['shot_id'],
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),model_sha256=checkpoint['model_sha256'],
        files={name:sha256(fold/name) for name in NATIVE_FROZEN_FILES},training_shots=checkpoint['training_shots'],
        prediction_inputs=checkpoint['heldout_conditions'],completed_epochs=checkpoint['completed_epochs'],
        training_runtime_s=checkpoint.get('training_runtime_s') if training_runtime_s is None else training_runtime_s,
        circuit_model=metadata))
    return fold


def freeze_current_source(fold, *, root=PROJECT_ROOT, training_runtime_s=None):
    """Compatibility entry point for the internal-circuit prediction freeze."""
    return freeze_native_prediction(fold, root=root, training_runtime_s=training_runtime_s)


def verify_frozen(fold):
    fold=Path(fold)
    frozen=json.loads((fold/'frozen.json').read_text())
    for name,digest in frozen['files'].items():
        if sha256(fold/name)!=digest: raise ValueError(f'Frozen prediction artifact changed: {fold/name}')
    if frozen.get('circuit_model',{}).get('library_variant'):
        checkpoint=load_checkpoint(fold/'checkpoint.pt')
        metadata=checkpoint.get('circuit_model',{})
        if metadata!=frozen['circuit_model'] or metadata.get('library_sha256')!=sha256(fold/'3Diodes.lib'):
            raise ValueError('Frozen calibrated circuit does not match checkpoint/library')
        from .voltage_circuit import CircuitConfig, SMAJ400ACircuit
        circuit=SMAJ400ACircuit(CircuitConfig.from_dict(metadata['config']),
            library_path=fold/'3Diodes.lib',allow_calibrated_parameters=True)
        if circuit.library_parameters!=metadata['library_parameters']:
            raise ValueError('Frozen circuit parameters do not match the trained snapshot')
    return frozen


def evaluate_fold(fold, shot):
    fold=Path(fold)
    frozen=verify_frozen(fold)
    if frozen['heldout_id']!=shot.shot_id: raise ValueError('Evaluation shot does not match frozen fold')
    if frozen['prediction_inputs']!=known_shot(shot): raise ValueError('Evaluation conditions changed since prediction freeze')
    checkpoint=load_checkpoint(fold/'checkpoint.pt')
    # First permissible held-out response access is below this verified freeze barrier.
    t,v=load_response(shot)
    pred=np.load(fold/'prediction.npz')
    # Score only where a saved prediction exists. Interpolation puts that fixed
    # prediction onto measured timestamps; it does not shift peaks or refit values.
    mask=(t>=pred['time_s'][0])&(t<=pred['time_s'][-1])
    t,v=t[mask],v[mask]
    p=np.interp(t,pred['time_s'],pred['current_a']);b=np.interp(t,pred['time_s'],pred['baseline_a'])
    reference=voltage_reference(known_shot(shot),checkpoint['preprocessing'])
    # Apply the already-fitted DC reference when constructing the scoring target.
    # These current-proxy metrics are separate from the downstream Xyce VOLTAGE
    # validation metrics; a current fit is not yet a circuit validation.
    y=proxy_current(shot,v,checkpoint['preprocessing'])
    timing=bool(getattr(shot,'trigger_verified',False))
    metrics={'shot_id':shot.shot_id,'training_shots':frozen['training_shots'],'diode':shot.diode,'load_ohm':shot.load_ohm,'bias_v':shot.bias_v,
             'target':'load-current proxy: instrument-polarity (V - training-fitted DC reference)/R, A',
             'training_fitted_voltage_reference_V':reference,'evaluated_after_prediction_freeze':True,
             'response_file_sha256_after_freeze':sha256(shot.csv_path),
             'pinn':waveform_metrics(t,y,p,peak_timing_valid=timing),
             'baseline':waveform_metrics(t,y,b,peak_timing_valid=timing)}
    if 'voltage_v' in pred.files:
        from .circuit_evaluation import voltage_metrics
        simulated=np.interp(t,pred['time_s'],pred['voltage_v'])
        metrics['training_circuit']=voltage_metrics(t,shot.polarity*v,simulated,peak_timing_valid=timing)
        metrics['training_circuit_note']=('Native differentiable circuit prediction'
            if frozen.get('prediction_backend')=='native' else
            'Differentiable training circuit; independent Xyce validation reported separately')
        metrics['target']='Source-versus-load-current proxy diagnostic; supervised target was measured voltage'
    write_json(fold/'metrics.json',metrics)
    return metrics
