"""Saved figures and a small viewer for the DPM photocurrent comparison."""
from html import escape
import json
from pathlib import Path

import numpy as np

LABELS = {
    "fixed_ratio_1": "Original DPM (fixed assumptions)",
    "fixed_ratio_0.1": "Fixed prompt ratio 0.1",
    "fixed_ratio_10": "Fixed prompt ratio 10",
    "area_only": "Calibrated area",
    "area_and_ratio": "Calibrated area + balance",
}
GROUPS = {
    "calibrated": ("fixed_ratio_1", "area_only", "area_and_ratio"),
    "fixed": ("fixed_ratio_0.1", "fixed_ratio_1", "fixed_ratio_10"),
}


def _number(value):
    return "N/A" if value is None else f"{value:.2f}%"


def _plots(directory, summary, shots):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    images = directory / "images"
    images.mkdir(exist_ok=True)
    groups = dict(GROUPS)
    if not any(row["method"] == "area_only" for row in summary["rows"]):
        groups.pop("calibrated")
    for shot in shots:
        folder = directory / "folds" / shot
        with np.load(folder / "candidate_bank.npz") as bank:
            time, candidates = bank["time_s"], bank["voltage_v"]
        with np.load(folder / "measurement.npz") as data:
            measured_time, measured = data["time_s"], data["measured_v"]
        selected = {r["method"]: r for r in summary["rows"] if r["shot_id"] == shot}
        for group, methods in groups.items():
            fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
            keep = (measured_time >= -.1e-6) & (measured_time <= 1e-6)
            ax.plot(measured_time[keep]*1e6, measured[keep], color="black", lw=1.25,
                    label="Measured")
            display = (time >= -.1e-6) & (time <= 1e-6)
            for method, color, style in zip(methods, ("#49749c", "#d37a20", "#23794c"),
                                             ("--", "-.", "-")):
                row = selected[method]
                value = candidates[row["candidate_index"]]
                score = _number(row["metrics"].get("nrmse_pct"))
                ax.plot(time[display]*1e6, value[display], color=color, linestyle=style,
                        lw=1.7, label=f"{LABELS[method]} · {score}")
            ax.set(title=f"{shot} — first-pulse NRMSE", xlabel="Time (µs)",
                   ylabel="Voltage (V)", xlim=(-.1, 1.))
            ax.grid(alpha=.18)
            ax.legend(fontsize=9)
            fig.savefig(images / f"{shot}_{group}.png", dpi=160)
            plt.close(fig)
    return groups


def _write_report(directory, summary):
    lines = ["# Deterministic photocurrent comparison", "",
             "The original unfitted DPM is compared with fixed prompt-current assumptions and, when requested, two coefficients calibrated using whole-shot LOOCV. No neural network is trained and Xyce is not used. The numerical carrier equations and report-node circuit are unchanged.", "",
             "| Method | Mean first-pulse NRMSE | Median | Available shots |",
             "|---|---:|---:|---:|"]
    for row in summary["comparison"]:
        lines.append(f"| {LABELS[row['method']]} | {_number(row['mean_nrmse_pct'])} | {_number(row['median_nrmse_pct'])} | {row['valid_shots']}/{row['total_shots']} |")
    lines += ["", "For fixed cases these are forward-simulation errors, not LOOCV. Calibrated cases select shared coefficients from the other 20 shots, freeze the excluded current/voltage, then score it. All cases use the same first-pulse intervals; shot27306 retains the explicit detected-onset-to-1 µs exception.", "",
              "Calibration minimizes the equal-shot mean squared normalized error. The displayed mean NRMSE averages the individual percentages; these are different aggregations. The finite area/ratio grid, source identities and known inputs are in photocurrent.json. Each fold preserves its training membership, objective values, selected coefficients and frozen prediction.", "",
              "The prompt multiplier changes the effective prompt-collection width. It does not add voltage feedback into carrier transport or implement the paper's full latent-state model. Calibrated coefficients are effective parameters, not measurements of device geometry. No response-based timing shift, polarity adjustment or voltage offset is fitted.", "",
              "[Open viewer](viewer.html) · [Numerical results](summary.json) · [Protocol](photocurrent.json)"]
    (directory / "REPORT.md").write_text("\n".join(lines) + "\n")


def build_viewer(directory):
    from .photocurrent_readout import verify_study
    directory = Path(directory)
    verify_study(directory)
    summary = json.loads((directory / "summary.json").read_text())
    shots = list(dict.fromkeys(row["shot_id"] for row in summary["rows"]))
    groups = _plots(directory, summary, shots)
    _write_report(directory, summary)
    order = {name: i for i, name in enumerate(LABELS)}
    summary["comparison"].sort(key=lambda row: order[row["method"]])
    methods = [row["method"] for row in summary["comparison"]]
    by_shot = {shot: {r["method"]: r for r in summary["rows"] if r["shot_id"] == shot}
               for shot in shots}
    cards = "".join(
        f'<article><h2>{escape(LABELS[r["method"]])}</h2><strong>{_number(r["mean_nrmse_pct"])}</strong><p>Mean first-pulse NRMSE · {r["valid_shots"]}/{r["total_shots"]} shots</p></article>'
        for r in summary["comparison"])
    headings = "".join(f"<th>{escape(LABELS[m])}</th>" for m in methods)
    rows = "".join("<tr><td>" + escape(shot) + "</td>" + "".join(
        f'<td>{_number(by_shot[shot][m]["metrics"].get("nrmse_pct"))}</td>' for m in methods) + "</tr>" for shot in shots)
    choices = "".join(f'<option value="{escape(shot)}">{escape(shot)}</option>' for shot in shots)
    buttons = "".join(f'<button type="button" onclick="showGroup(\'{key}\')">{label}</button>' for key, label in
                      (("calibrated", "Calibrated comparison"), ("fixed", "Fixed assumptions")) if key in groups)
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Deterministic photocurrent comparison</title><style>
body{font:17px/1.5 system-ui,sans-serif;background:#f4f6f9;color:#17344e;max-width:1400px;margin:auto;padding:25px}
h1{margin-bottom:6px}h2{font-size:19px}p{margin-top:7px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px}
article,.panel{background:white;padding:18px;border-radius:7px}article{border-top:4px solid #1769aa}strong{font-size:34px}
.note{background:#e3edf5;padding:14px;border-left:5px solid #1769aa}.controls{display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin:20px 0}
button,select{font:inherit;padding:8px 12px;background:white;border:1px solid #a9bdcd;border-radius:4px;cursor:pointer}
button.active{background:#17344e;color:white}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;background:white;font-size:14px}
th,td{padding:8px;text-align:right;border-bottom:1px solid #dfe6ec}th:first-child,td:first-child{text-align:left}th{background:#dce7f0}.scroll{overflow:auto}a{color:#1769aa}
</style><h1>Can photocurrent calibration improve the DPM?</h1>
<p>The original physics calculation stays visible beside fixed-assumption controls and calibrated predictions. Lower error is better.</p>
<div class="cards">__CARDS__</div>
<p class="note"><b>Scoring: first pulse only.</b> Shot27306 uses the previously requested onset-to-1 µs exception. Fixed curves use no measured-voltage fitting. Calibrated curves select one or two shared coefficients using the other __TRAIN_COUNT__ experiments; they are grey-box results. All voltages use the existing Python diode circuit, with no Xyce.</p>
<div class="controls"><label>Experiment <select id="shot">__CHOICES__</select></label>__BUTTONS__</div>
<div class="panel"><h2 id="heading"></h2><p id="details"></p><img id="waveform" alt="Measured and calculated voltage waveforms"></div>
<h2>All __SHOT_COUNT__ experiments — first-pulse NRMSE</h2><div class="scroll"><table><thead><tr><th>Shot</th>__HEADINGS__</tr></thead><tbody>__ROWS__</tbody></table></div>
<p class="note">Calibration changes current magnitude and the prompt/delayed balance. Carrier dynamics, current direction, timing reference and circuit remain fixed. A better calibrated fit does not establish the true internal diode parameters or complete device physics.</p>
<p><a href="REPORT.md">Report</a> · <a href="summary.json">Numerical results</a> · <a href="photocurrent.json">Fixed protocol</a></p>
<script>
const records=__DATA__;const groups=__GROUPS__;let group=Object.keys(groups)[0];
const chooser=document.getElementById('shot');chooser.addEventListener('change',render);
function showGroup(value){group=value;render()}
function render(){const shot=chooser.value;document.getElementById('heading').textContent=shot+' · '+(group==='calibrated'?'Excluded from calibration':'Fixed assumptions');
document.getElementById('waveform').src='images/'+shot+'_'+group+'.png';
const selected=records[shot];let text='Fixed area: 3.1623×10⁻⁴ cm². Displayed time remains unchanged.';
if(group==='calibrated'){text=['area_only','area_and_ratio'].map(key=>{const r=selected[key];return (key==='area_only'?'Area only':'Area + balance')+': area '+r.area_cm2.toExponential(3)+' cm²; prompt ratio '+r.prompt_ratio.toPrecision(3)+(r.training_mean_nrmse_pct===undefined?'':'; mean training error '+r.training_mean_nrmse_pct.toFixed(2)+'%')}).join(' | ')}
document.getElementById('details').textContent=text;document.querySelectorAll('button').forEach(b=>b.classList.toggle('active',b.textContent===(group==='calibrated'?'Calibrated comparison':'Fixed assumptions')))}render();
</script></html>"""
    for key, value in {"CARDS":cards,"CHOICES":choices,"BUTTONS":buttons,"HEADINGS":headings,
                       "ROWS":rows,"DATA":json.dumps(by_shot,allow_nan=False).replace("</","<\\/"),
                       "GROUPS":json.dumps(groups), "SHOT_COUNT":str(len(shots)),
                       "TRAIN_COUNT":str(len(shots)-1)}.items():
        page=page.replace("__"+key+"__",value)
    (directory / "viewer.html").write_text(page)
    return directory / "viewer.html"
