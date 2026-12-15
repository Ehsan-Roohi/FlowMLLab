"""Plot-only redraw of results/week07_3_pretraining/label_efficiency.png.

Reads the retained results/week07_3_pretraining/metrics.json (written by the Week 7.3
notebook built by qa/build_week07_3_materials.py) and redraws the label-efficiency
curve without training. Curves are checked against the stored per-seed records.
Zero-shot values (not drawn as text): see the 'zero_shot' block of metrics.json.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'results/week07_3_pretraining'


def main():
    m = json.loads((FOLDER / 'metrics.json').read_text())
    ks = [int(k) for k in m['protocol']['ks']]
    curves = m['curves']
    for method, curve in curves.items():          # stored summary must equal the per-seed records
        for k, c in curve.items():
            vals = [r['masked'] for r in m['records'] if r['method'] == method and r['k'] == int(k)]
            assert len(vals) == c['n'] and np.isclose(np.mean(vals), c['mean'], rtol=1e-12, atol=0)
            assert np.isclose(min(vals), c['min'], rtol=1e-12, atol=0) and np.isclose(max(vals), c['max'], rtol=1e-12, atol=0)
    zero = m['zero_shot']
    for method, value in zero.items():
        assert np.isclose(np.mean([r['masked'] for r in m['records'] if r['method'] == method]), value, rtol=1e-12, atol=0)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.labelsize': 13,
                         'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 11.5,
                         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.facecolor': 'white'})
    blue, navy, orange, red, wine = '#5B8DB8', '#1F4E79', '#E08E2B', '#D0605E', '#8B1E3F'
    styles = [('pod_target', 'Gappy POD, target-only basis', blue, 's', '--'),
              ('pod_pooled', 'Gappy POD, pooled basis', navy, 'o', '-'),
              ('mae_probe', 'MAE frozen encoder + ridge probe', orange, '^', ':'),
              ('mae_scratch', 'MAE from scratch, 300 steps', red, 'X', '--'),
              ('mae_finetune', 'MAE pretrained + fine-tuned, 300 steps', wine, 'o', '-')]
    fig, ax = plt.subplots(figsize=(11.5, 5.4), layout='constrained')
    handles = []
    for method, label, color, marker, ls in styles:
        c = curves[method]
        mean = np.array([c[str(k)]['mean'] for k in ks])
        err = np.array([mean - [c[str(k)]['min'] for k in ks], [c[str(k)]['max'] for k in ks] - mean])
        handles += [ax.errorbar(ks, mean, yerr=err, color=color, marker=marker, ms=7, ls=ls, lw=2, capsize=3, label=label)]
    handles += [ax.axhline(zero['pod_transfer'], color=navy, lw=1.4, ls='-.', label='Gappy POD, transferred basis, zero-shot')]
    handles += [ax.axhline(zero['mae_zero_shot'], color=wine, lw=1.4, ls='-.', label='MAE zero-shot')]
    ax.set(xscale='log', yscale='log', xlabel='Labelled Re = 110 frames, k',
           ylabel='Masked-pixel relative L2 error (%)')
    ax.xaxis.set_major_locator(FixedLocator(ks)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.grid(True, which='major', alpha=.22)
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.01, .5), frameon=False)
    fig.savefig(FOLDER / 'label_efficiency.png', dpi=200)
    plt.close(fig)
    print('PASS: label_efficiency.png redrawn from metrics.json')


if __name__ == '__main__':
    main()
