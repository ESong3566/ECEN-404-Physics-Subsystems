"""Post-freeze voltage images."""
import numpy as np
from radiation_pinn.display_sampling import display_indices

def _metric_label(scores):
    def value(name, suffix=''):
        x = scores.get(name)
        return 'Unavailable' if x is None else f'{x:.3f}{suffix}'
    name = 'First-pulse NRMSE' if scores.get('scoring_policy') == 'first-pulse' else 'NRMSE'
    return f"{name}: {value('nrmse_pct', '%')}   |   R²: {value('r2')}"



def save_voltage_image(path, shot_id, measured, predicted, scores, *,
                       window_us=None, scale_reference=None, prediction_label='Xyce'):
    """Save only requested voltage traces; display scaling never enters scores."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.8, 4.6))
    tm, vm = np.asarray(measured['time_s']), np.asarray(measured['voltage_v'])
    tp, vp = np.asarray(predicted['time_s']), np.asarray(predicted['voltage_v'])
    im, ip = display_indices(tm), display_indices(tp)
    tm, vm, tp, vp = tm[im], vm[im], tp[ip], vp[ip]
    ax.plot(tm * 1e9, vm, color='#1674bd', label='Measured', lw=1.3,
            marker='.', markersize=2)
    ax.plot(tp * 1e9, vp, color='#d36b19', label=prediction_label, lw=1.5)
    plotted = [(tm, vm), (tp, vp)]
    if scale_reference is not None:
        scaled = scale_reference + 10 * (vp - scale_reference)
        ax.plot(tp * 1e9, scaled, color='#8060bb', ls='--', lw=1.2,
                label=prediction_label+' ×10 (display only)')
        plotted.append((tp, scaled))
    pulse_window = scores.get('window', {})
    if scores.get('scoring_policy') == 'first-pulse' and pulse_window.get('valid'):
        ax.axvspan(pulse_window['onset_s']*1e9, pulse_window['end_s']*1e9,
                   color='#e1b83f', alpha=.13, label='Scored first pulse')
    if window_us is not None:
        lo, hi = np.asarray(window_us) * 1e-6
        ax.set_xlim(lo * 1e9, hi * 1e9)
        visible = []
        for t, v in plotted:
            visible.extend(v[(t >= lo) & (t <= hi)])
            for edge in (lo, hi):
                if len(t) > 1 and t[0] <= edge <= t[-1]:
                    visible.append(np.interp(edge, t, v))
        if visible:
            low, high = min(visible), max(visible)
            pad = max((high-low)*.08, abs(low)*.01, 1e-6)
            ax.set_ylim(low-pad, high+pad)
    ax.set_xlabel('Time (ns)')
    ax.set_ylabel('Voltage (V)')
    ax.grid(alpha=.2)
    ax.legend(fontsize=9, loc='best')
    fig.suptitle(shot_id, fontsize=15, y=.98)
    ax.set_title(_metric_label(scores), fontsize=10, pad=12)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(path, dpi=120)
    plt.close(fig)

