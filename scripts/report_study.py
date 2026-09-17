"""Regenerate a readable results report from already-frozen study artifacts."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radiation_pinn.pipeline import PROJECT_ROOT,safe_output,write_json,load_checkpoint
from radiation_pinn.diagnostics import diagnose_checkpoint


def f(value):
    return 'not reported' if value is None else f'{value:.6g}'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',required=True)
    args=parser.parse_args()
    p=Path(args.study)
    study=safe_output(p if p.is_absolute() or len(p.parts)>1 else Path('runs')/p)
    summary=json.loads((study/'summary.json').read_text())
    rows=summary['folds']
    output=safe_output(Path('results')/(study.name+'_report.md'))
    output.parent.mkdir(parents=True,exist_ok=True)
    lines=[f'# {study.name}: SMAJ400A whole-shot LOOCV', '',
           f"Completed folds: {summary['completed_folds']} / {summary['eligible_folds']}.",'',
           'All measurements were opened only after each fold prediction was frozen. The comparison target is a training-reference-adjusted load-current proxy, not an independently measured radiation source.', '',
           '| Held-out shot | PINN RMSE (A) | Baseline RMSE (A) | PINN NRMSE | Baseline NRMSE | PINN peak error (A) | PINN charge error (C) |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        a,b=row['pinn'],row['baseline']
        lines.append(f"| {row['shot_id']} | {f(a['rmse_A'])} | {f(b['rmse_A'])} | {f(a['nrmse_range'])} | {f(b['nrmse_range'])} | {f(a['peak_magnitude_error_A'])} | {f(a['charge_error_C'])} |")
    wins=sum(row['baseline']['rmse_A']<row['pinn']['rmse_A'] for row in rows)
    lines+=['',f'Baseline has lower RMSE in {wins} of {len(rows)} folds. No checkpoint or hyperparameter was selected by these scores.','',
            '## Aggregate NRMSE', '', '| Model | Mean | Median | Minimum | Maximum |','|---|---:|---:|---:|---:|']
    for model in ('pinn','baseline'):
        a=summary['aggregate'][model]['nrmse_range']
        lines.append('| '+model+' | '+' | '.join(f(a[k]) for k in ('mean','median','min','max'))+' |')
    if summary.get('condition_strata'):
        lines+=['','## Condition strata','','| Bias (V) | Load (ohm) | Folds | PINN median NRMSE | Baseline median NRMSE |','|---:|---:|---:|---:|---:|']
        for group in summary['condition_strata']:
            a=group['aggregate']
            lines.append(f"| {f(group['bias_v'])} | {f(group['load_ohm'])} | {group['fold_count']} | {f(a['pinn']['nrmse_range']['median'])} | {f(a['baseline']['nrmse_range']['median'])} |")
    lines+=['','## Fixed-grid physics diagnostics','','These are audits of the saved models on training conditions; they do not retrain or select models.','',
            '| Fold | Relative PDE RMS | Effective area (cm²) | Clipped optimizer steps | Final training loss |','|---|---:|---:|---:|---:|']
    diagnostics=[]
    for row in rows:
        fold=study/row['shot_id']
        d=diagnose_checkpoint(load_checkpoint(fold/'checkpoint.pt'))
        write_json(fold/'diagnostics.json',d)
        diagnostics.append({'shot_id':row['shot_id'],**d})
        lines.append(f"| {row['shot_id']} | {f(d['aggregate_residual']['all']['rms'])} | {f(d['area']['value_cm2'])} | {f(d['training_history']['clipping_fraction'])} | {f(d['training_history']['final']['data_loss'])} |")
    write_json(study/'diagnostics_summary.json',diagnostics)
    lines+=['','## Optional Xyce voltage comparison','']
    circuit=[]
    for row in rows:
        path=study/row['shot_id']/'xyce_metrics.json'
        status=study/row['shot_id']/'xyce_status.json'
        if path.exists() and status.exists() and json.loads(status.read_text()).get('status')=='completed':
            m=json.loads(path.read_text())
            circuit.append(m)
            lines.append(f"- {row['shot_id']}: RMSE {f(m['xyce']['rmse_V'])} V; NRMSE {f(m['xyce']['nrmse_range'])}. Circuit/reference uncertainties remain.")
    if not circuit: lines.append('No completed circuit voltage comparison recorded for this study.')
    lines+=['','## Interpretation and artifacts','',summary['caveat'],'',
            'NRMSE is RMSE divided by the measured peak-to-peak range; near-zero denominators produce null, not an arbitrary finite score. Peak-time error is omitted until detector-to-diode timing is calibrated. Full-record means can hide brief pulse errors: inspect peak/charge errors and waveforms too.','',
            f'- Images: `images/{study.name}/`',f'- Fold tables and complete metrics: `runs/{study.name}/fold_metrics.csv`, `summary.json`',
            f'- Checkpoints, frozen predictions, PWL and metadata: `runs/{study.name}/<shot>/`',
            '- Physics, effective-parameter and observation-model assumptions: `docs/PHYSICS.md` and `OVERNIGHT_REPORT.md`.','']
    output.write_text('\n'.join(lines))
    print(str(output))


if __name__=='__main__': main()
