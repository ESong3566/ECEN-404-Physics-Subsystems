"""Publication-style standalone PNGs of frozen predictions and measured load-current proxies."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_fold(path, shot_id, time_s, voltage_v, current_a, baseline_a, load_ohm, polarity, metrics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.asarray(time_s)*1e6
    measured = polarity*np.asarray(voltage_v)/load_ohm
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={'height_ratios':[2,1]})
    ax = axes[0]
    ax.plot(t, measured*1e3, color='#202c3c', lw=1.35, alpha=.8, label='Measured voltage, training DC removed / load')
    ax.plot(t, np.asarray(current_a)*1e3, color='#007a87', lw=1.8, label='Held-out PINN source-current prediction')
    ax.plot(t, np.asarray(baseline_a)*1e3, color='#d87524', lw=1.4, linestyle='--', label='Training-only waveform baseline')
    ax.axvline(0, color='#75808d', linestyle=':', lw=1)
    ax.set_ylabel('Current (mA)')
    ax.set_title(f'{shot_id} | SMAJ400A whole-shot LOOCV', loc='left', fontsize=14)
    ax.legend(loc='best', fontsize=9)
    axes[1].plot(t, (np.asarray(current_a)-measured)*1e3, color='#007a87', lw=1, label='PINN residual')
    axes[1].plot(t, (np.asarray(baseline_a)-measured)*1e3, color='#d87524', lw=1, alpha=.8, label='Baseline residual')
    axes[1].axhline(0,color='#75808d',lw=.8)
    axes[1].set_ylabel('Error (mA)')
    axes[1].set_xlabel('Physical time relative to declared origin (microseconds)')
    for a in axes:
        a.grid(alpha=.18)
        a.spines[['top','right']].set_visible(False)
    nrmse = metrics['pinn']['nrmse_range']
    base = metrics['baseline']['nrmse_range']
    ntext = f'PINN NRMSE={nrmse:.3f}; baseline={base:.3f}' if nrmse is not None and base is not None else 'NRMSE undefined for near-constant measurement'
    fig.text(.08,.015,ntext+' | Source current is fitted to a load-current proxy; circuit validation is separate.',fontsize=8,color='#56616d')
    fig.tight_layout(rect=(0,.035,1,1))
    fig.savefig(path,dpi=170)
    plt.close(fig)


def plot_summary(path, folds):
    if not folds:
        return
    x=np.arange(len(folds))
    fig,ax=plt.subplots(figsize=(max(8,len(folds)*1.3),4.6))
    for name,delta,color in [('pinn',-.19,'#007a87'),('baseline',.19,'#d87524')]:
        values=[f[name]['nrmse_range'] if f[name]['nrmse_range'] is not None else np.nan for f in folds]
        ax.bar(x+delta,values,.36,label=name.upper() if name=='pinn' else 'Training-only baseline',color=color)
    ax.set_xticks(x,[f['shot_id'] for f in folds],rotation=20)
    ax.set_ylabel('RMSE / measured peak-to-peak range')
    ax.set_title('SMAJ400A whole-shot LOOCV: every fold',loc='left')
    ax.legend()
    ax.grid(axis='y',alpha=.2)
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=170)
    plt.close(fig)
