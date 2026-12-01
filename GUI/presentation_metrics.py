"""Presentation-only scoring additions; preserve historical metric records."""
import numpy as np
from GUI.viewer_metrics import _onset, waveform_metrics


def onset_delay(time, measured, prediction_time, predicted):
    """Use each trace's native grid; do not create timing resolution by interpolation."""
    baseline_end=-.1e-6
    bounds=(baseline_end,1e-6)
    # The legacy detector uses t<0 for its baseline. Translate its coordinate
    # origin only to supply a fixed quiet baseline; never move either waveform.
    a,sa=_onset(time-baseline_end,measured,(time>=bounds[0])&(time<=bounds[1]))
    b,sb=_onset(prediction_time-baseline_end,predicted,
                (prediction_time>=bounds[0])&(prediction_time<=bounds[1]))
    return dict(phase_lag_ns=float((b-a)*1e9) if a is not None and b is not None else None,
                phase_status=f"measured:{sa};predicted:{sb}",
                measured_onset_s=None if a is None else a+baseline_end,
                predicted_onset_s=None if b is None else b+baseline_end,
                onset_baseline_end_s=baseline_end,onset_search_window_s=list(bounds))


def physics_fallback(time, measured, prediction_time, predicted, window):
    """User-requested incomplete-pulse exception: detected start through 1 µs."""
    start=window.get("onset_s")
    if start is None:
        start=window.get("detected_onset_s")
    end=1e-6
    if start is None or not start<end:
        raise ValueError("Fallback requires a detected measured onset")
    if prediction_time[0]>start or prediction_time[-1]<end-1e-15:
        raise ValueError("Prediction does not cover the requested fallback interval")
    score=waveform_metrics(time,measured,np.interp(time,prediction_time,predicted),window_s=(start,end))
    score["scoring_policy"]="detected onset to 1 µs (incomplete-pulse exception)"
    return score


def profile_predictions(sources, output, model):
    """Count inference only on a disposable loaded model, never optimize a checkpoint."""
    import json
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from radiation_pinn import pipeline
    records={}
    previous_threads=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for row in model["held"]:
            path=sources.record(f"results/{model['study']}/folds/{row['shot_id']}/checkpoint.pt")
            cp=pipeline.load_checkpoint(path)
            with FlopCounterMode(display=False) as counter:
                pipeline.predict_voltage_checkpoint(cp)
            count=int(counter.get_total_flops())
            row["prediction_flops"]=count
            row["prediction_samples"]=len(cp["requested_time_s"])
            records[row["shot_id"]]=dict(flops=count,requested_samples=len(cp["requested_time_s"]),
                checkpoint_sha256=sources.hashes[path.relative_to(sources.root).as_posix()])
    finally:
        torch.set_num_threads(previous_threads)
    receipt=dict(counter="torch.utils.flop_counter.FlopCounterMode",torch_version=str(torch.__version__),
        scope="One complete held-out waveform prediction on each checkpoint's saved time grid; inference only.",
        exclusions="NumPy circuit solver, external Xyce, unsupported arithmetic, training and file I/O.",
        convention="Multiply-add counts as two FLOPs; not FLOPs per second or per scalar sample.",
        folds=records)
    (output/"prediction_operations.json").write_text(json.dumps(receipt,indent=2))
    return receipt
