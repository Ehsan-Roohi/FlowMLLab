"""Figures for the Week 1 lecture note. Usage: python build_figures.py
Drawn at page width (6.5 in), so font sizes are true sizes on the page."""
from figstyle import *
import sys, os
from pathlib import Path
from matplotlib.patches import Rectangle, Circle
from matplotlib import font_manager
HERE = Path(__file__).resolve().parent; OUT = HERE.parent / 'week01_assets'; TF = HERE.parent / 'week01_tensorflow' / 'figures'
for f in ('times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf'): font_manager.fontManager.addfont('C:/Windows/Fonts/' + f)
plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix', 'font.size': 10, 'axes.titlesize': 10.5, 'axes.labelsize': 10.5,
                     'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9, 'axes.linewidth': .8})
def out(fig, name, where=OUT):
    fig.savefig(where / (name + '.png'), dpi=300, bbox_inches='tight', pad_inches=.04); plt.close(fig)
def center(F):
    i = np.unravel_index(F['psi'].argmin(), F['psi'].shape); return F['x'][i[1]], F['y'][i[0]]

# ---------- 1 problem
fig, ax = plt.subplots(figsize=(3.75, 3.35)); ax.axis('off'); ax.set_aspect('equal')
ax.add_patch(Rectangle((0, 0), 1, 1, fc='#e3f3fb', ec='none'))
for x0, y0, w, h in ((-.06, -.06, .06, 1.06), (1, -.06, .06, 1.06), (-.06, -.06, 1.12, .06)): ax.add_patch(Rectangle((x0, y0), w, h, fc='#c9ced6', ec='#6b7280', hatch='/////', lw=0))
ax.plot([0, 0, 1, 1], [1, 0, 0, 1], color=INK, lw=1.6); ax.add_patch(Rectangle((-.06, 1.0), 1.12, .045, fc=MAROON, ec='none'))
for x0 in (.08, .40, .72): arrow(ax, (x0, 1.10), (x0 + .2, 1.10), c=MAROON, lw=1.8, ms=13)
ax.text(.5, 1.145, r'lid slides at speed $U$:   $u=U,\ v=0$', ha='center', fontsize=11, color=MAROON)
ax.plot([.5, .5], [.1, 1], color=RED, ls='--', lw=1.1); ax.plot([0, 1], [.5, .5], color=BLUE, ls='--', lw=1.1)
ax.text(.515, .15, '$x/L=0.5$', color=RED, fontsize=9.5); ax.text(.715, .525, '$y/L=0.5$', color=BLUE, fontsize=9.5)
ax.text(.26, .80, 'incompressible\nviscous fluid, $\\nu$', ha='center', fontsize=9.5)
th = np.linspace(np.radians(140), np.radians(-165), 80); ax.plot(.5 + .2 * np.cos(th), .5 + .2 * np.sin(th), color=GREEN, lw=1.9)
arrow(ax, (.5 + .2 * np.cos(th[-3]), .5 + .2 * np.sin(th[-3])), (.5 + .2 * np.cos(th[-1]), .5 + .2 * np.sin(th[-1]) + .012), c=GREEN, lw=1.9, ms=13)
ax.text(.035, .28, r'$u=v=0$', rotation=90, va='center', ha='center', fontsize=10.5); ax.text(.965, .28, r'$u=v=0$', rotation=90, va='center', ha='center', fontsize=10.5); ax.text(.5, .025, r'$u=v=0$', ha='center', fontsize=10.5)
arrow(ax, (0, -.12), (1, -.12), c=GREY, lw=1, ms=9, style='<|-|>'); ax.text(.5, -.215, '$L$', ha='center', fontsize=12); arrow(ax, (1.12, 0), (1.12, 1), c=GREY, lw=1, ms=9, style='<|-|>'); ax.text(1.145, .5, '$L$', va='center', fontsize=12)
arrow(ax, (-.28, -.06), (-.12, -.06), c=INK, lw=1.2, ms=9); arrow(ax, (-.28, -.06), (-.28, .10), c=INK, lw=1.2, ms=9); ax.text(-.15, -.15, '$x$', fontsize=11); ax.text(-.34, .07, '$y$', fontsize=11)
ax.set_xlim(-.36, 1.22); ax.set_ylim(-.23, 1.22); out(fig, 'problem')

# ---------- 2 Reynolds strip
fig, axs = plt.subplots(1, 4, figsize=(6.6, 2.15), gridspec_kw=dict(wspace=.07, left=0, right=1, top=.88, bottom=.2))
for ax, re in zip(axs, [100, 400, 1000, 7500]):
    F = load(re); psi_panel(ax, F, n=36, lw=.3); cx, cy = center(F); e = 100 * np.mean(F['psi'] > 1e-9)
    ax.plot([0, 1], [1, 1], color=MAROON, lw=3, zorder=6); ax.axhline(.5, color='w', lw=.8, ls='--'); ax.axvline(.5, color='w', lw=.8, ls='--'); ax.plot(cx, cy, 'o', ms=5.5, mfc='white', mec='k', mew=1.2, zorder=8)
    ax.set_title(f'$Re={re}$'); ax.text(.5, -.05, f'center ({cx:.2f}, {cy:.2f})\ncorner eddies {e:.1f}% of area', ha='center', va='top', fontsize=9, transform=ax.transAxes)
out(fig, 're_strip')

# ---------- 3 why
RES = [100, 250, 400, 500, 750, 1000, 2500, 3200, 4000, 5000, 6000, 6500, 7500, 9000, 10000]
fig = plt.figure(figsize=(6.6, 2.35))
for k, re in enumerate((100, 7500)):
    F = load(re); ax = fig.add_axes([.0 + k * .31, .03, .30, .84]); w = -F['omega']
    cs = ax.contourf(F['x'], F['y'], np.clip(w, -4, 6), levels=np.linspace(-4, 6, 51), cmap=RGB); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    ax.contour(F['x'], F['y'], F['psi'], levels=np.linspace(F['psi'].min(), 0, 8)[1:-1], colors='k', linewidths=.4, linestyles='solid')
    ax.set_title(('$Re=100$: rotation varies everywhere', '$Re=7500$: uniform core, thin layers')[k], fontsize=9.5); cx, cy = center(F); ax.plot(cx, cy, 'o', ms=5.5, mfc='white', mec='k', mew=1.2)
    for s in ax.spines.values(): s.set_visible(True)
cb = fig.colorbar(cs, cax=fig.add_axes([.612, .08, .012, .74]), ticks=[-4, -2, 0, 2, 4, 6]); cb.set_label(r'clockwise rotation  $-\omega$', fontsize=9.5)
ax = fig.add_axes([.765, .16, .235, .71]); P = np.array([center(load(r)) for r in RES]); ax.plot(P[:, 0], P[:, 1], '-', color=GREY, lw=1, zorder=1); ax.scatter(P[:, 0], P[:, 1], c=np.log10(RES), cmap=RGB, s=30, edgecolors='k', linewidths=.7, zorder=3)
for r, dx, dy in ((100, -.010, -.012), (400, .008, -.012), (1000, .008, -.012)):
    i = RES.index(r); ax.text(P[i, 0] + dx, P[i, 1] + dy, f'$Re={r}$', fontsize=9, ha='right' if dx < 0 else 'left')
ax.text(.523, .51, '$Re=10\\,000$', fontsize=9); ax.axhline(.5, color=INK, lw=.8, ls='--'); ax.axvline(.5, color=INK, lw=.8, ls='--'); ax.set(xlim=(.49, .65), ylim=(.48, .76), xlabel='$x/L$', ylabel='$y/L$'); ax.set_title('path of the vortex center', fontsize=9.5); ax.set_xticks([.5, .55, .6]); ax.grid(alpha=.25)
out(fig, 'why_re')

# ---------- 4 fields
F = load(100, 256); x, y = F['x'], F['y']; s_ = slice(16, 256, 25)
fig, axs = plt.subplots(2, 2, figsize=(5.9, 5.6), layout='constrained')
for ax, k in zip(axs[0], 'uv'):
    cs, lv = signed(ax, x, y, F[k], lines=True); cbar(fig, cs, ax, lv, 7, size=9, fraction=.05); X, Y = np.meshgrid(x[s_], y[s_]); q = F[k][s_, s_]; Z = np.zeros_like(q)
    ax.quiver(X, Y, q if k == 'u' else Z, q if k == 'v' else Z, scale=4.2, width=.007, color='k', pivot='mid')
cs, lv = psi_panel(axs[1, 0], F, n=40, lw=.4); cb = cbar(fig, cs, axs[1, 0], lv, 6, size=9, fraction=.05); cb.set_ticklabels([f'{-float(v):.3f}'.replace('-0.000', '0') for v in cb.get_ticks()])
cs, lv = signed(axs[1, 1], x, y, np.clip(F['omega'], *np.quantile(F['omega'], [.01, .99])), lines=True); cbar(fig, cs, axs[1, 1], lv, 9, fmt='{:.1f}', size=9, fraction=.05)
for a, t in zip(axs.flat, ('$u$: left–right velocity', '$v$: up–down velocity', r'$\psi$: streamfunction', r'$\omega$: vorticity')): a.set_xticks([0, .5, 1]); a.set_yticks([0, .5, 1]); a.set_xlabel('$x/L$'); a.set_title(t)
for a in axs[:, 0]: a.set_ylabel('$y/L$')
out(fig, 'fields_re100')

# ---------- 5 lid formula sketch
fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.1), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=.12)); a = ax[0]; a.axis('off'); a.set_xlim(-.35, 4.2); a.set_ylim(-.35, 2.75)
for i in range(4):
    for j in range(3): a.plot(i, j, 'o', ms=9, color=MAROON if j == 2 else ('#ff8000' if (i, j) == (1, 1) else '#9aa3ad'))
for j in range(3): a.plot([-.25, 3.25], [j, j], color='#c3c8cf', lw=.8, zorder=0)
for i in range(4): a.plot([i, i], [-.2, 2], color='#c3c8cf', lw=.8, zorder=0)
a.plot([-.25, 3.25], [2, 2], color=MAROON, lw=2.5); arrow(a, (1.5, 2.45), (2.6, 2.45), c=MAROON, lw=1.8, ms=13); a.text(1.4, 2.42, 'lid, speed $U_{lid}$', ha='right', va='center', color=MAROON); a.text(.72, 2.10, '$w$', color=MAROON, fontsize=12); a.text(1.14, 1.13, '$P$', color='#d06000', fontsize=12)
arrow(a, (3.45, 1), (3.45, 2), c=INK, lw=1, ms=9, style='<|-|>'); a.text(3.55, 1.5, r'$h=\Delta y$', va='center')
a = ax[1]; yy = np.linspace(0, 1, 50); a.plot(yy ** 6, yy, color=BLUE, lw=2); a.plot([0, 1], [1, 1], color=MAROON, lw=2.5); a.axhline(.8, color='#ff8000', lw=1, ls='--')
for q in (.5, .7, .8, .9, 1.): a.annotate('', (q ** 6, q), (0, q), arrowprops=dict(arrowstyle='->', color=BLUE, lw=1))
a.text(.45, .60, 'fluid speed changes fast\nclose to the lid:\nlarge, clockwise $\\omega$', fontsize=10, va='center'); a.set(xlabel='$u$ (sketch)', xlim=(0, 1.12), ylim=(.3, 1.06)); a.set_yticks([.8, 1]); a.set_yticklabels(['$P$', 'lid']); a.set_xticks([0, 1]); a.set_xticklabels(['0', '$U_{lid}$']); out(fig, 'lid_sketch')

# ---------- 6 validation: the stored Notebook 03 run
import ast, json
nb = json.load(open(HERE.parents[2] / 'notebooks' / 'week01' / '03_cavity_ghia.ipynb', encoding='utf8')); g = {'np': np}
for c in nb['cells']:
    if c['cell_type'] == 'code':
        for n in ast.parse(''.join(c['source'])).body:
            if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '').startswith('GHIA_'): exec(compile(ast.Module([n], []), 'g', 'exec'), g)
r = np.load(HERE / 'data' / 'notebook03_re100.npz'); x, y, u, v = r['x'], r['y'], r['u'], r['v']; m = len(x) // 2
E = [np.linalg.norm(np.interp(g['GHIA_Y'], y, u[:, m]) - g['GHIA_U']) / np.linalg.norm(g['GHIA_U']), np.linalg.norm(np.interp(g['GHIA_X'], x, v[m]) - g['GHIA_V']) / np.linalg.norm(g['GHIA_V'])]; print('E_u, E_v =', E)
fig = plt.figure(figsize=(6.6, 3.55)); ax = fig.add_axes([.06, .13, .47, .80]); sp = np.hypot(u, v); cs, lv = area(ax, x, y, sp, n=36); streamlines(ax, dict(x=x, y=y, u=u, v=v), lw=.5, density=1.5, corner=False)
ax.plot([.5, .5], [0, 1], '--', color='w', lw=1.2); ax.plot([0, 1], [.5, .5], '--', color='w', lw=1.2); ax.set(xlabel='$x/L$', ylabel='$y/L$', title='speed and streamlines', xlim=(0, 1), ylim=(0, 1)); ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1]); cbar(fig, cs, ax, lv, 7, size=9)
a = fig.add_axes([.69, .615, .31, .315]); a.plot(y, u[:, m], color=BLUE, lw=1.6, label='Notebook 03'); a.plot(g['GHIA_Y'], g['GHIA_U'], 'o', ms=4, mfc='none', mec=RED, mew=1.1, label='Ghia et al.'); a.set(xlabel='$y/L$   (at $x/L=0.5$)', ylabel='$u/U$'); a.legend(loc='upper left', handlelength=1.3); a.grid(alpha=.25); a.text(.97, .06, f'$E_u={100*E[0]:.2f}\\%$', transform=a.transAxes, ha='right')
a = fig.add_axes([.69, .13, .31, .315]); a.plot(x, v[m], color=BLUE, lw=1.6); a.plot(g['GHIA_X'], g['GHIA_V'], 'o', ms=4, mfc='none', mec=RED, mew=1.1); a.set(xlabel='$x/L$   (at $y/L=0.5$)', ylabel='$v/U$'); a.grid(alpha=.25); a.text(.05, .06, f'$E_v={100*E[1]:.2f}\\%$', transform=a.transAxes); out(fig, 'cavity_validation')

# ---------- 7 derivative refinement, sine test of Notebook 01
H = []; A = []; B = []
for N in (11, 21, 41, 81, 161):
    x = np.linspace(0, 1, N); h = x[1]; f = np.sin(np.pi * x); t = np.pi * np.cos(np.pi * x)[1:-1]; H.append(h); A.append(np.sqrt(np.mean(((f[2:] - f[1:-1]) / h - t) ** 2))); B.append(np.sqrt(np.mean(((f[2:] - f[:-2]) / 2 / h - t) ** 2)))
print('orders', np.log2(A[-2] / A[-1]), np.log2(B[-2] / B[-1]))
fig, ax = plt.subplots(figsize=(4.9, 2.9), layout='constrained'); ax.loglog(H, A, 'o-', color=RED, lw=1.8); ax.loglog(H, B, 'D-', color=GREEN, lw=1.8); ax.text(.0062, .16, 'forward: halve $h$, half the error', color=RED); ax.text(.034, .0011, 'central: halve $h$,\na quarter of the error', color=GREEN)
ax.set(xlabel='grid spacing $h$', ylabel='RMS error of the derivative'); ax.set_xticks([1 / 160, 1 / 80, 1 / 40, 1 / 20, 1 / 10]); ax.set_xticklabels(['1/160', '1/80', '1/40', '1/20', '1/10']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.grid(alpha=.25); out(fig, 'derivative_refinement')
