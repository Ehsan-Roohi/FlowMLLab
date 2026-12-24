"""Paths of particles in the three-dimensional cavity, the same starting points in both solutions: CFD (OpenFOAM) and the network (PINN).
  python trace_paths.py vol_mfix_re250.npz paths.npz
The stored velocities stand at the cell centers of the CFD mesh (96 x 339 x 96). On the walls the fluid is at rest, on the lid it moves with the lid.
The particles go along the computed velocity, but all at one speed (drawing speed), because the true speed falls by nine powers of ten."""
import sys, numpy as np
from numba import njit, prange
d = np.load(sys.argv[1]); D = float(d['D']); xs, ys, zs = (np.concatenate([[lo], d[k], [hi]]) for k, lo, hi in (('xs', 0., 1.), ('ys', 1 - D, 1.), ('zs', 0., 1.)))
g = lambda s: (1 - np.exp(-s**2 / 1e-3)) * (1 - np.exp(-(s - 1)**2 / 1e-3))             # speed of the lid: smooth at its edges
F = {}
for name, k in (('cfd', 'of'), ('pinn', 'pinn')):
    U = np.zeros((len(zs), len(ys), len(xs), 3)); U[1:-1, 1:-1, 1:-1] = d[k]; U[:, -1, :, 0] = g(zs)[:, None] * g(xs)[None]; F[name] = U
@njit(fastmath=True, inline='always')
def look(a, n, v):
    lo, hi = 0, n - 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        if a[m] > v: hi = m
        else: lo = m
    return lo, (v - a[lo]) / (a[lo + 1] - a[lo])
@njit(fastmath=True)
def vel(U, xs, ys, zs, x, y, z):
    i, a = look(xs, len(xs), x); j, b = look(ys, len(ys), y); k, c = look(zs, len(zs), z); r = np.zeros(3)
    for m in range(3): r[m] = (1 - c) * ((1 - b) * ((1 - a) * U[k, j, i, m] + a * U[k, j, i + 1, m]) + b * ((1 - a) * U[k, j + 1, i, m] + a * U[k, j + 1, i + 1, m])) + c * ((1 - b) * ((1 - a) * U[k + 1, j, i, m] + a * U[k + 1, j, i + 1, m]) + b * ((1 - a) * U[k + 1, j + 1, i, m] + a * U[k + 1, j + 1, i + 1, m]))
    return r
@njit(fastmath=True, parallel=True)
def run(U, xs, ys, zs, S, n, sub, ds, y0):
    P = np.empty((len(S), n, 3), np.float32); V = np.empty((len(S), n), np.float32); e = 1e-4
    for q in prange(len(S)):
        p = S[q].copy()
        for i in range(n):
            P[q, i] = p; w = vel(U, xs, ys, zs, p[0], p[1], p[2]); V[q, i] = np.log10(max(np.sqrt((w * w).sum()), 1e-14))
            for _ in range(sub):
                a = vel(U, xs, ys, zs, p[0], p[1], p[2]); a /= max(np.sqrt((a * a).sum()), 1e-30)
                t = p + .5 * ds * a; b = vel(U, xs, ys, zs, t[0], t[1], t[2]); b /= max(np.sqrt((b * b).sum()), 1e-30)
                t = p + .5 * ds * b; c = vel(U, xs, ys, zs, t[0], t[1], t[2]); c /= max(np.sqrt((c * c).sum()), 1e-30)
                t = p + ds * c; f = vel(U, xs, ys, zs, t[0], t[1], t[2]); f /= max(np.sqrt((f * f).sum()), 1e-30)
                p = p + ds / 6 * (a + 2 * b + 2 * c + f); p[0] = min(max(p[0], e), 1 - e); p[2] = min(max(p[2], e), 1 - e); p[1] = min(max(p[1], y0 + e), 1 - e)
    return P, V
C = (.655, -.314, -1.940, -3.547); B = (.27, -1.10, -2.72, -4.); M = (78, 104, 70, 66); rng = np.random.default_rng(5); seeds, eddy, top = [], [], 1.   # heights of the four eddies, the borders between them, number of starting points
for k, (c, b, m) in enumerate(zip(C, B, M)):
    z = .05 + .90 * (np.arange(m) + rng.random(m)) / m; r = np.sqrt(.02 + .90 * (np.arange(m) + rng.random(m)) / m)[rng.permutation(m)]; a = 2 * np.pi * rng.random(m); seeds.append(np.column_stack([.5 + .46 * r * np.cos(a), np.where(np.sin(a) > 0, c + .92 * (top - c) * r * np.sin(a), c + .92 * (c - b) * r * np.sin(a)), z])); eddy += [k] * m; top = b
S = np.concatenate(seeds); N, SUB, DS = 936, 5, .0025; out = dict(seeds=S, eddy=np.array(eddy), D=D, step=SUB * DS)
for n, U in F.items(): out[n + '_p'], out[n + '_v'] = run(U, xs, ys, zs, S, N, SUB, DS, 1 - D)
w = np.gradient(d['zs'])[:, None] * np.gradient(d['xs'])[None]; w /= w.sum()
for n, k in (('cfd', 'of'), ('pinn', 'pinn')): out[n + '_rms'] = np.sqrt(((d[k].astype(float)**2).sum(-1) * w[:, None, :]).sum((0, 2)))
out['ys'] = d['ys']; sep = np.linalg.norm(out['cfd_p'] - out['pinn_p'], axis=2)
for k in range(4): q = out['eddy'] == k; print('eddy', k + 1, 'speed at its height', '%.2e' % np.interp(C[k], d['ys'], out['cfd_rms']), 'distance of the pairs after 3.9 W / 11.7 W: median %.4f %.4f, largest %.3f %.3f' % (np.median(sep[q, 312]), np.median(sep[q, -1]), sep[q, 312].max(), sep[q, -1].max()), 'heights %.2f to %.2f' % (out['cfd_p'][q][..., 1].min(), out['cfd_p'][q][..., 1].max()))
np.savez(sys.argv[2], **out); print('stored', out['cfd_p'].shape)
