"""Plot-only redraw of results/week12_research/cavity_qy_hero.png/.pdf (front-page card).

Reads results/week12_research/first_seed_fields.npz (illustrated seed) and draws the
reference, the raw 3-block observation and the promoted full-hierarchy reconstruction.
No training or re-evaluation. Colour limits are symmetric and set to the 99.5th
percentile of |qy| over the three panels (rounded up to 0.05); the few corner cells beyond
it saturate (colour bar extends). Only the hero entries of research_manifest.json are re-hashed.
Removed text (for captions): 'DSMC heat-flux reconstruction | qy | Kn = 0.085 | seed 26082101';
Reference NRMSE 17.70% (raw, 3 blocks) and 4.38% (neural prior + observation), from metrics.csv.
"""
from pathlib import Path
import csv
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'results/week12_research'
PANELS = [('reference', '(a) DSMC reference'), ('raw_b3', '(b) Raw DSMC, 3 blocks'),
          ('promoted_full_hierarchy', '(c) Neural prior + observation')]


def main():
    manifest = json.loads((FOLDER / 'research_manifest.json').read_text())
    assert hashlib.sha256((FOLDER / 'first_seed_fields.npz').read_bytes()).hexdigest() == manifest['files']['first_seed_fields.npz']
    with np.load(FOLDER / 'first_seed_fields.npz', allow_pickle=False) as z:
        fields = [z['qy_' + key].astype(float) for key, _ in PANELS]
    with (FOLDER / 'metrics.csv').open() as f:
        rows = {(r['method']): float(r['reference_nrmse']) for r in csv.DictReader(f)
                if int(r['seed']) == manifest['illustrated_seed'] and r['field'] == 'qy'}
    for (key, _), a in zip(PANELS[1:], fields[1:]):
        assert np.isclose(np.linalg.norm(a - fields[0]) / np.linalg.norm(fields[0]), rows[key], rtol=0, atol=1e-8)
    limit = float(np.ceil(np.percentile(np.abs(np.concatenate([a.ravel() for a in fields])), 99.5) / .05) * .05)
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.titlesize': 13,
                         'axes.labelsize': 12.5, 'xtick.labelsize': 11, 'ytick.labelsize': 11}):
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.35), layout='constrained', sharey=True)
        for ax, a, (_, title) in zip(axes, fields, PANELS):
            image = ax.imshow(a, origin='lower', extent=(0, 1, 0, 1), cmap='RdBu_r', vmin=-limit, vmax=limit,
                              interpolation='nearest')
            ax.set_title(title, loc='left')
            ax.set_xlabel('x (normalized)')
            ax.set_xticks([0, .5, 1], ['0', '0.5', '1']); ax.set_yticks([0, .5, 1], ['0', '0.5', '1'])
        axes[0].set_ylabel('y (normalized)')
        cb = fig.colorbar(image, ax=axes, shrink=.9, pad=.015, extend='both')
        cb.set_label('$q_y$ (stored archive units)')
        cb.set_ticks(np.round(np.linspace(-limit, limit, 5), 6))
        for suffix in ('png', 'pdf'):
            fig.savefig(FOLDER / f'cavity_qy_hero.{suffix}', dpi=200)
        plt.close(fig)
    for suffix in ('png', 'pdf'):
        name = f'cavity_qy_hero.{suffix}'
        manifest['files'][name] = hashlib.sha256((FOLDER / name).read_bytes()).hexdigest()
    manifest['hero_display'] = ('cavity_qy_hero: redrawn by qa/plot_week12_cavity_qy_hero.py from first_seed_fields.npz; '
                                f'symmetric limits +/-{limit:g} (99.5th percentile of |qy|), corner cells saturate; '
                                'no title or NRMSE text (see metrics.csv).')
    (FOLDER / 'research_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'PASS: cavity_qy_hero redrawn, limit {limit:g}')


if __name__ == '__main__':
    main()
