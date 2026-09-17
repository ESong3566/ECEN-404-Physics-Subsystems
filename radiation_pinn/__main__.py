"""Command-line entry point: python -m radiation_pinn --help."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time
from .pipeline import (PROJECT_ROOT,load_run_config,load_shots,train_fold,safe_output,
                       summarize_study,predict_checkpoint,load_checkpoint,write_json,verify_frozen)
from .xyce import export_pwl,run_xyce,resolve_executable,XyceUnavailable


def _manifest(path):
    return Path(path).resolve() if path else PROJECT_ROOT/'configs/shots.json'


def main(argv=None):
    parser=argparse.ArgumentParser(description='SMAJ400A whole-shot LOOCV with a prediction freeze before held-out response access.')
    sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run',help='Train all eligible folds or one held-out fold')
    run.add_argument('--config',default=str(PROJECT_ROOT/'configs/smoke.json'))
    run.add_argument('--shots',help='Experiment manifest (default configs/shots.json)')
    run.add_argument('--study',required=True,help='Study name under runs/ (or repository-local path)')
    run.add_argument('--fold',help='One held-out shot ID')
    run.add_argument('--resume',action='store_true')
    run.add_argument('--skip-xyce',action='store_true',help='Export only (default unless --run-xyce)')
    run.add_argument('--run-xyce',action='store_true')
    run.add_argument('--xyce-exe')
    exp=sub.add_parser('export',help='Checkpoint + saved known inputs/grid to PWL; no CSV access')
    exp.add_argument('--checkpoint',required=True)
    exp.add_argument('--output',required=True)
    eva=sub.add_parser('evaluate',help='Regenerate metrics and images from verified frozen artifacts')
    eva.add_argument('--study',required=True)
    eva.add_argument('--shots')
    xy=sub.add_parser('xyce',help='Run one frozen fold circuit synchronously')
    xy.add_argument('--fold',required=True)
    xy.add_argument('--xyce-exe')
    xy.add_argument('--timeout',type=float,default=120)
    sub.add_parser('check',help='Check dependencies, known shot manifest, time grids and optional Xyce')
    args=parser.parse_args(argv)
    if args.command=='export':
        checkpoint=load_checkpoint(args.checkpoint)
        t,p,_=predict_checkpoint(checkpoint)
        output=safe_output(args.output)
        barrier=output.parent/'frozen.json'
        if barrier.exists():
            frozen=json.loads(barrier.read_text())
            if output.name in frozen['files'] or output.with_suffix('.metadata.json').name in frozen['files']:
                raise ValueError('Export would overwrite a frozen artifact; choose a new artifacts/exports directory')
        meta=export_pwl(t,p,output,metadata={'shot_id':checkpoint['heldout_conditions']['shot_id'],'model_sha256':checkpoint['model_sha256']})
        print(json.dumps({'output':str(output),'metadata':meta},indent=2))
        return 0
    if args.command=='xyce':
        fold=safe_output(args.fold)
        verify_frozen(fold)
        result=run_xyce(fold,xyce_exe=args.xyce_exe,timeout_s=args.timeout)
        if result['status']=='completed' and result.get('simulation_csv'):
            from .circuit_evaluation import evaluate_circuit
            checkpoint=load_checkpoint(fold/'checkpoint.pt')
            shot=next(s for s in load_shots(_manifest(None)) if s.shot_id==checkpoint['heldout_conditions']['shot_id'])
            metrics=evaluate_circuit(fold,shot,images_dir=PROJECT_ROOT/'images'/fold.parent.name)
            result['voltage_metrics']=metrics
        print(json.dumps(result,indent=2))
        return 0 if result['status']=='completed' else 2
    if args.command=='check':
        import torch,numpy,pandas,matplotlib
        from .data import load_time_grid
        shots=load_shots(_manifest(None),diode='SMAJ400A')
        summary={'python':sys.version,'torch':str(torch.__version__),'numpy':numpy.__version__,'pandas':pandas.__version__,
                 'matplotlib':matplotlib.__version__,'cuda_available':torch.cuda.is_available(),
                 'eligible_SMAJ400A_shots':[s.shot_id for s in shots],
                 'grid_samples':{s.shot_id:len(load_time_grid(s)) for s in shots}}
        try: summary['xyce_executable']=resolve_executable()
        except XyceUnavailable as e: summary['xyce_executable']=None;summary['xyce_note']=str(e)
        print(json.dumps(summary,indent=2))
        return 0
    path=Path(args.study)
    study=safe_output(path if path.is_absolute() or len(path.parts)>1 else Path('runs')/path)
    shots_path=_manifest(args.shots)
    shots=load_shots(shots_path,diode='SMAJ400A')
    images=safe_output(PROJECT_ROOT/'images'/study.name)
    if args.command=='evaluate':
        summary=summarize_study(study,shots,images_dir=images)
        print(json.dumps({'summary':str(study/'summary.json'),'completed_folds':summary['completed_folds'],'images':str(images)},indent=2))
        return 0
    if args.run_xyce and args.skip_xyce: parser.error('Choose --run-xyce or --skip-xyce')
    config=load_run_config(args.config)
    if len(shots)<2: parser.error('Within-diode LOOCV requires at least two eligible shots')
    ids=[args.fold] if args.fold else [s.shot_id for s in shots]
    if set(ids)-{s.shot_id for s in shots}: parser.error('Requested fold is not an eligible shot')
    study.mkdir(parents=True,exist_ok=True)
    write_json(study/'study.json',{'manifest':str(shots_path),'run_config':str(Path(args.config).resolve()),'folds_requested':ids,'eligible_shots':[s.shot_id for s in shots]})
    start=time.monotonic()
    for shot_id in ids:
        fold=train_fold(shots,shot_id,config,study/shot_id,resume=args.resume)
        if args.run_xyce: print(json.dumps(run_xyce(fold,xyce_exe=args.xyce_exe)),flush=True)
        else: run_xyce(fold,skip=True)
        # Each response is opened only after its own frozen prediction, even in a partial study.
        from .pipeline import evaluate_fold
        shot=next(s for s in shots if s.shot_id==shot_id)
        evaluate_fold(fold,shot,images_dir=images)
    summary=summarize_study(study,shots,images_dir=images)
    write_json(study/'runtime.json',{'wall_time_s':time.monotonic()-start})
    print(json.dumps({'summary':str(study/'summary.json'),'completed_folds':summary['completed_folds'],'eligible_folds':len(shots),'images':str(images)},indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
