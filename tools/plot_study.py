"""Plot training dispersion and holdout calibration from the saved replication summary."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=ROOT/'benchmarks/procurement/long/summary.json')
    parser.add_argument('--out', type=Path, default=ROOT/'benchmarks/procurement/generalization.svg')
    args = parser.parse_args()
    evidence = json.loads(args.summary.read_text())
    groups = evidence['groups']
    plt.rcParams.update({'font.size': 10, 'svg.hashsalt': 'procurement-study'})
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.5))
    for model, color in [('burst', '#11675b'), ('smooth', '#a34324')]:
        for ax, (policy, metric, label, factor) in zip(axes, [
            ('mean_saa', 'order_sd', 'Advance-order SD (units)', 1),
            ('mean_saa', 'demand_quantile_error', 'Demand 95th percentile error (units)', 1),
            ('service_saa', 'test_service_failure', 'Held-out service failures (%)', 100),
        ]):
            rows = sorted((g for g in groups if g['training_model']==model and
                           g['evaluation_model']=='burst' and g['policy']==policy), key=lambda g: g['train_size'])
            x = [r['train_size'] for r in rows]
            y = np.array([r[metric] for r in rows])*factor
            interval = None
            if metric != 'order_sd':
                low, high = np.array([r[metric+'_interval95'] for r in rows]).T*factor
                interval = [y-low, high-y]
            ax.errorbar(x, y, yerr=interval, marker='o', color=color, capsize=3, lw=1.6, label=f'{model.title()} training')
            ax.set(xscale='log', xlabel='Training scenarios', ylabel=label)
            ax.set_xticks(x, labels=[str(n) for n in x])
            ax.tick_params(which='minor', bottom=False)
            ax.grid(axis='y', alpha=.25)
            ax.spines[['top','right']].set_visible(False)
    axes[1].axhline(0, color='#555555', ls='--', lw=1)
    axes[2].axhline(100*evidence['config']['service_epsilon'], color='#555555', ls='--', lw=1)
    axes[0].legend(frameon=False)
    fig.tight_layout(pad=1.2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, metadata={'Date': None} if args.out.suffix == '.svg' else {})
    plt.close(fig)


if __name__=='__main__':
    main()
