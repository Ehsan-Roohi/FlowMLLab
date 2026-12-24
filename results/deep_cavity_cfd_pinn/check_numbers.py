"""Compute the numbers of this folder once more from its fields and compare them with the tables.
  python check_numbers.py            compare (used by tests/test_deep_cavity_cfd_pinn.py)
  python check_numbers.py --write    write errors_2d.csv again
The error is the size of the difference divided by the size of the CFD field, both as root mean square over the points of a region:
  interior  everything except a strip of 0.02 widths along the walls
  corner    the upper left corner, 0.25 widths wide and deep (without that strip)
  floor     the lowest 0.4 widths (without that strip)"""
import csv, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
def rows(name): return list(csv.DictReader(open(HERE / name, encoding='utf-8')))
def rms(a, m): return np.sqrt(np.mean(a[m]))
def errors(new, ref, x, h, depth):
    X, H = np.meshgrid(x, h); turn = lambda u, v: np.gradient(v, x, axis=1, edge_order=2) - np.gradient(u, h, axis=0, edge_order=2)
    inside = (X > .02) & (X < .98) & (H > .02) & (H < depth - .02); region = dict(interior=inside, corner=inside & (X < .25) & (H > depth - .25), floor=inside & (H < .4)); (u, v), (a, b) = new, ref
    return {k: (100 * rms((u - a)**2 + (v - b)**2, m) / rms(a**2 + b**2, m), 100 * rms((turn(u, v) - turn(a, b))**2, m) / rms(turn(a, b)**2, m)) for k, m in region.items()}
def two_dimensions():
    """Box 5 times deeper than wide: the networks of before and of now against the same stored CFD fields. Box 10 times deeper: now."""
    old, new, half, ten = np.load(ROOT / 'data/week13_d5/reynolds_common_fields.npz'), np.load(HERE / 'fields_2d_depth5.npz'), np.load(HERE / 'fields_2d_depth5_old_factor.npz'), np.load(HERE / 'fields_2d_depth10.npz'); f = lambda d, k: (d[k + '_u'].astype(float), d[k + '_v'].astype(float)); out = []
    def add(depth, re, name, reference, e, keep): out.extend([depth, re, name, reference, k, '%.4g' % e[k][0], '%.4g' % e[k][1]] for k in keep)
    for re in (100, 250, 500, 1000):
        ref = f(old, f're{re}_cfd'); add(5, re, 'network before', 'spectral element', errors(f(old, f're{re}_pinn'), ref, old['x'], old['h'], 5), ('interior', 'corner', 'floor'))
        add(5, re, 'old wall factor with new training', 'spectral element', errors(f(half, f're{re}_pinn'), ref, old['x'], old['h'], 5), ('interior', 'corner', 'floor')); add(5, re, 'network now', 'spectral element', errors(f(new, f're{re}_pinn'), ref, old['x'], old['h'], 5), ('interior', 'corner', 'floor'))
    add(5, 1000, 'network now', 'finite volume', errors(f(new, 're1000_pinn'), f(new, 're1000_fv'), new['x'], new['h'], 5), ('interior', 'corner', 'floor')); add(10, 1000, 'network now', 'finite volume', errors(f(ten, 're1000_pinn'), f(ten, 're1000_fv'), ten['x'], ten['h'], 10), ('interior', 'corner'))
    return out
HEAD = ['depth', 'Re', 'solution', 'reference', 'region', 'velocity_error_percent', 'vorticity_error_percent']
def crossings(y, u): i = np.nonzero(np.sign(u[1:]) != np.sign(u[:-1]))[0][::-1]; return [float(y[j] - u[j] * (y[j + 1] - y[j]) / (u[j + 1] - u[j])) for j in i]
def compare():
    """Returns a list of problems; an empty list means that everything fits."""
    bad = []; near = lambda what, a, b, tol: bad.append(f'{what}: {a} and {b}') if not abs(a - b) <= tol else None
    for new, stored in zip(two_dimensions(), rows('errors_2d.csv'), strict=True):
        if [str(v) for v in new[:5]] != [stored[k] for k in HEAD[:5]]: bad.append(f'errors_2d.csv: {new[:5]}')
        for v, k in zip(new[5:], HEAD[5:]): near(f'{new[:5]} {k}', float(v), float(stored[k]), 2e-3 * max(float(stored[k]), .05))
    d = np.load(HERE / 'midplanes_3d.npz'); heights = {(r['Re'], r['vortex']): r for r in rows('vortex_centers_3d.csv')}
    for re, tol in ((250, .011), (500, 1e-3)):                        # vortex centers: where the sideways velocity changes its sign on the center line. The plane at Re = 250 is from the mesh that is not refined in depth
        m = abs(d[f're{re}_x'] - .5).argmin()
        for n, c in (('cfd', 'cfd_height'), ('pinn', 'network_height')):
            for i, v in enumerate(crossings(d[f're{re}_y'], d[f're{re}_{n}_u'][:, m].astype(float))): near(f'Re {re} {n} vortex {i + 1}', v, float(heights[str(re), str(i + 1)][c]), tol)
        e = 100 * np.sqrt(sum(np.sum((d[f're{re}_pinn_{q}'].astype(float) - d[f're{re}_cfd_{q}'])**2) for q in 'uvw') / sum(np.sum(d[f're{re}_cfd_{q}'].astype(float)**2) for q in 'uvw')); near(f'Re {re}: error on the middle plane and in the volume', e, {250: .18, 500: .276}[re], .03)
    w = np.load(HERE / 'wedge.npz'); table = rows('wedge_vortices.csv')
    for n, c in (('cfd', 'center_cfd'), ('network', 'center_network')):
        for v, r in zip(crossings(w['axis_y_' + n], w['axis_u_' + n]), table): near(f'wedge {n} vortex {r["vortex"]}', v, float(r[c]), 2e-3 * float(r[c]))
    return bad
if __name__ == '__main__':
    if '--write' in sys.argv:
        with open(HERE / 'errors_2d.csv', 'w', newline='\n', encoding='utf-8') as f: q = csv.writer(f, lineterminator='\n'); q.writerow(HEAD); q.writerows(two_dimensions())
    p = compare(); print('\n'.join(p) or 'All numbers fit.'); sys.exit(bool(p))
