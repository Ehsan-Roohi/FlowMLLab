"""Draw the figures of this folder from the data files next to this script (and, for the networks of before, from data/week13_d5).
  python make_figures.py [midplane corner depth10 wedge]"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
HERE = Path(__file__).resolve().parent
for folder in ('C:/Windows/Fonts', '/mnt/c/Windows/Fonts'):
    for name in ('segoeui.ttf', 'seguisb.ttf', 'segoeuib.ttf'):
        if (Path(folder) / name).exists(): font_manager.fontManager.addfont(str(Path(folder) / name))
FONT = 'Segoe UI' if any(f.name == 'Segoe UI' for f in font_manager.fontManager.ttflist) else 'DejaVu Sans'
plt.rcParams.update({'font.family': FONT, 'font.size': 13, 'text.color': '#1d282b', 'axes.edgecolor': '#52636a', 'axes.labelcolor': '#52636a', 'xtick.color': '#52636a', 'ytick.color': '#52636a', 'axes.linewidth': .8, 'mathtext.fontset': 'dejavuserif'})
BLUE, ORANGE, GREY, INK = '#2b6cb0', '#c0502a', '#8a979c', '#1d282b'
SPEED = LinearSegmentedColormap.from_list('speed', ['#3b1f6b', '#3c54a4', '#2a88a8', '#3aa27a', '#c7a02c', '#e06a2b', '#b3202c'], 512)
TURN = LinearSegmentedColormap.from_list('turn', ['#0b3c7d', '#2f6fb5', '#9cc1e0', '#ffffff', '#efb09a', '#cc4a33', '#7d0f1c'], 512)
def signed_log(q, low, decades): return np.sign(q) * np.clip(np.log10(np.maximum(np.abs(q), 1e-300) / low) / decades, 0, 1)
def lines(ax, x, y, u, v, n=(121, 600), density=(1.1, 5.), w=.75, c='white', box=None):
    """Direction of the flow only: the speed is taken out, because it falls by many powers of ten."""
    x0, x1, y0, y1 = box or (x[0], x[-1], y[0], y[-1]); X, Y = np.linspace(x0, x1, n[0]), np.linspace(y0, y1, n[1])
    from scipy.interpolate import RegularGridInterpolator as I
    P = np.stack(np.meshgrid(Y, X, indexing='ij'), -1); s = np.hypot(u, v) + 1e-300; U, V = I((y, x), u / s)(P), I((y, x), v / s)(P); m = np.hypot(U, V) + 1e-12
    ax.streamplot(X, Y, U / m, V / m, density=density, color=c, linewidth=w, arrowsize=.55)
def name(ax, cfd, size=15, y=1.012, text=None): ax.text(.5, y, text or ('CFD' if cfd else 'Neural network'), transform=ax.transAxes, ha='center', va='bottom', color=BLUE if cfd else ORANGE, fontweight='bold', fontsize=size)
def bare(ax): ax.set_xticks([]); ax.set_yticks([])
def scale(fig, box, cmap, ticks, labels, title):
    a = fig.add_axes(box); a.imshow(np.linspace(0, 1, 512)[None], aspect='auto', cmap=cmap, extent=(0, 1, 0, 1)); a.set_yticks([]); a.set_xticks(ticks); a.set_xticklabels(labels, fontsize=11); a.tick_params(length=3, pad=2); a.set_title(title, fontsize=12.5, color='#52636a', pad=5)

def midplane():
    d = np.load(HERE / 'midplanes_3d.npz'); x, y = d['re250_x'], d['re250_y']; f = lambda n, q: d[f're250_{n}_{q}'].astype(float); fig = plt.figure(figsize=(15.2, 9.2), dpi=133)
    H, y0, w = .735, .135, .735 * 9.2 / 15.2 / 5; left = .012; gap, group = .006, .026; X = left
    for title, q in (('Speed and direction', 'speed'), ('Pressure', 'p'), ('Rotation', 'wz')):
        for n in ('cfd', 'pinn'):
            a = fig.add_axes([X, y0, w, H]); X += w + (gap if n == 'cfd' else group); a.set_xlim(0, 1); a.set_ylim(-4, 1); bare(a)
            if q == 'speed': a.pcolormesh(x, y, np.log10(np.sqrt(sum(f(n, k)**2 for k in 'uvw')) + 1e-300), cmap=SPEED, vmin=-9, vmax=0, shading='gouraud', rasterized=True); lines(a, x, y, f(n, 'u'), f(n, 'v'))
            else: a.pcolormesh(x, y, signed_log(f(n, q), 1e-9, 9 if q == 'p' else 10), cmap=TURN, vmin=-1, vmax=1, shading='gouraud', rasterized=True)
            a.text(.5, 1.012, 'CFD' if n == 'cfd' else 'Network', transform=a.transAxes, ha='center', va='bottom', color=BLUE if n == 'cfd' else ORANGE, fontweight='bold', fontsize=15)
        c = X - group - w - gap / 2; fig.text(c, y0 + H + .072, title, ha='center', fontsize=17, fontweight='semibold' if FONT != 'DejaVu Sans' else 'bold')
        b = [c - w + .004, .062, 2 * w - .008, .02]
        if q == 'speed': scale(fig, b, SPEED, [0, 1 / 3, 2 / 3, 1], ['$10^{-9}$', '$10^{-6}$', '$10^{-3}$', '1'], '')
        else: e = 9 if q == 'p' else 10; scale(fig, b, TURN, [0, .5, 1], ['$-1$' if q == 'p' else '$-10$', '0', '$1$' if q == 'p' else '$10$'], '')
    a = fig.add_axes([X, y0, w, H]); e = np.sqrt(sum((f('cfd', k) - f('pinn', k))**2 for k in 'uvw')); a.pcolormesh(x, y, np.log10(e + 1e-300), cmap=SPEED, vmin=-9, vmax=0, shading='gouraud', rasterized=True); bare(a); a.set_xlim(0, 1); a.set_ylim(-4, 1)
    fig.text(X + w / 2, y0 + H + .072, 'Difference', ha='center', fontsize=17, fontweight='semibold' if FONT != 'DejaVu Sans' else 'bold'); fig.text(X + w / 2, y0 + H + .012, 'same colors', ha='center', fontsize=12.5, color='#52636a'); fig.text(X + w / 2, .064, 'as for the speed', ha='center', fontsize=12, color='#52636a')
    X += w + .072; a = fig.add_axes([X, y0, .985 - X, H]); t = np.genfromtxt(HERE / 'speed_by_height_3d.csv', delimiter=',', names=True); a.plot(t['re250_cfd'], t['height'], color=BLUE, lw=3.2, label='CFD'); k = np.unique(np.searchsorted(t['height'], np.linspace(-3.97, .985, 34))); a.plot(t['re250_network'][k], t['height'][k], 'o', color=ORANGE, ms=7.5, mfc='white', mew=2.1, label='Network')
    a.set_xscale('log'); a.set_xlim(1e-11, 2); a.set_ylim(-4, 1); a.set_xticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1]); a.grid(color='#e3e8e6', lw=.8); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in ('top', 'right')]; a.set_xlabel('typical speed, in units of the lid speed', fontsize=13); a.set_ylabel('height, in units of the width (lid at 1)', fontsize=13); a.legend(frameon=False, fontsize=15, loc='upper left', labelcolor=[BLUE, ORANGE], handlelength=1.4, borderaxespad=.2); fig.text((X + .985) / 2, y0 + H + .072, 'Speed at every height', ha='center', fontsize=17, fontweight='semibold' if FONT != 'DejaVu Sans' else 'bold')
    fig.savefig(HERE / 'midplane_3d_re250.png', bbox_inches='tight', pad_inches=.14); plt.close(fig)

def corner():
    old, new = np.load(HERE.parents[1] / 'data/week13_d5/reynolds_common_fields.npz'), np.load(HERE / 'fields_2d_depth5.npz'); x, h = old['x'], old['h']; om = lambda u, v: np.gradient(v, x, axis=1, edge_order=2) - np.gradient(u, h, axis=0, edge_order=2)
    F = [('CFD', om(old['re1000_cfd_u'], old['re1000_cfd_v']), BLUE), ('Network, before', om(old['re1000_pinn_u'], old['re1000_pinn_v']), GREY), ('Network, now', om(new['re1000_pinn_u'].astype(float), new['re1000_pinn_v'].astype(float)), ORANGE)]
    fig = plt.figure(figsize=(15.2, 4.75), dpi=133); X, w = .058, .2; hh = w * 15.2 / 4.75; ticks = ['0', '0.25', '0.5']
    for i, (s, q, c) in enumerate(F):
        a = fig.add_axes([X, .17, w, hh]); X += w + .02; a.pcolormesh(x, 5 - h, q, cmap=TURN, vmin=-20, vmax=20, shading='gouraud', rasterized=True); a.set_xlim(0, .5); a.set_ylim(.5, 0); a.set_title(s, color=c, fontweight='bold', fontsize=17, pad=8); a.plot([0, .5], [.05, .05], color=INK, lw=1, ls=(0, (5, 4))); a.set_xticks([0, .25, .5]); a.set_xticklabels(ticks); a.set_yticks([0, .25, .5]); a.set_yticklabels(ticks if i == 0 else [])
        if i == 0: a.set_ylabel('depth below the lid', fontsize=13)
        a.set_xlabel('distance from the left wall', fontsize=13)
    X += .05; a = fig.add_axes([X, .17, .985 - X, hh]); r = abs(h - 4.95).argmin(); a.plot(x, F[1][1][r], color=GREY, lw=2, label='Network, before'); a.plot(x, F[0][1][r], color=BLUE, lw=5, label='CFD'); a.plot(x, F[2][1][r], color=ORANGE, lw=2, ls=(0, (4, 2.4)), label='Network, now'); a.set_xlim(0, .5); a.set_ylim(-21, 26); a.grid(color='#e3e8e6', lw=.8); [a.spines[s].set_visible(False) for s in ('top', 'right')]; a.set_xlabel('distance from the left wall', fontsize=13); a.set_ylabel('rotation (vorticity)', fontsize=13); a.legend(frameon=False, fontsize=14, labelcolor='linecolor', loc='upper right'); a.set_title('Along the dashed line', fontsize=17, pad=8, fontweight='semibold' if FONT != 'DejaVu Sans' else 'bold')
    fig.savefig(HERE / 'corner_2d_re1000.png', bbox_inches='tight', pad_inches=.14); plt.close(fig); print('corner, line %.4f below the lid: CFD %.1f to %.1f, before %.1f to %.1f' % (5 - h[r], *[v for q in F[:2] for v in (q[1][r][x < .5].min(), q[1][r][x < .5].max())]))

def depth10():
    d = np.load(HERE / 'fields_2d_depth10.npz'); x, h = d['x'], d['h']; g = lambda k: d[k].astype(float); s = d['floor_h']; k = h > 3.; fig = plt.figure(figsize=(15.2, 4.75), dpi=133)
    C = np.r_[s[s <= 3.], h[k]], *(np.vstack([g('floor_fv_' + q)[s <= 3.], g('re1000_fv_' + q)[k]]) for q in 'uv'); N = h, g('re1000_pinn_u'), g('re1000_pinn_v')
    for i, (hh, u, v) in enumerate((C, N)):
        a = fig.add_axes([.012, .575 - .385 * i, .976, .312]); dep = 10 - hh[::-1]; sp = np.log10(np.hypot(u, v) + 1e-300)[::-1]; a.pcolormesh(dep, x, sp.T, cmap=SPEED, vmin=-16, vmax=0, shading='gouraud', rasterized=True)
        lines(a, dep, x, -v[::-1].T, u[::-1].T, n=(1000, 101), density=(6.5, .9), w=.7); a.set_xlim(0, 10); a.set_ylim(1, 0); bare(a); a.text(0, 1.03, 'CFD' if i == 0 else 'Neural network', transform=a.transAxes, color=BLUE if i == 0 else ORANGE, fontweight='bold', fontsize=17, va='bottom')
        if i == 0: a.text(1, 1.04, 'The box lies on its side: the moving lid is at the left end, the floor at the right end', transform=a.transAxes, ha='right', va='bottom', fontsize=13, color='#52636a')
    b = fig.add_axes([.32, .085, .36, .032]); b.imshow(np.linspace(0, 1, 512)[None], aspect='auto', cmap=SPEED, extent=(-16, 0, 0, 1)); b.set_yticks([]); b.set_xticks([-16, -12, -8, -4, 0]); b.set_xticklabels(['$10^{-16}$', '$10^{-12}$', '$10^{-8}$', '$10^{-4}$', '1'], fontsize=12); b.text(-16.4, .5, 'Speed', ha='right', va='center', fontsize=13, color='#52636a'); b.text(.4, .5, 'speed of the lid', ha='left', va='center', fontsize=13, color='#52636a')
    fig.savefig(HERE / 'depth10_2d_re1000.png', bbox_inches='tight', pad_inches=.14); plt.close(fig)

def wedge():
    d = np.load(HERE / 'wedge.npz'); fig = plt.figure(figsize=(15.2, 6.6), dpi=133); X, tan = .012, np.tan(np.radians(15)); lam = 9.063; hgt = .72; w = hgt * 6.6 / 15.2 * 2 * tan
    XF, YF, PF = d['fv_xv'].astype(float), np.repeat(d['fv_yv'][:, None], d['fv_xv'].shape[1], 1), d['fv_psi'].astype(float); XN, YN, PN = (d['pinn_' + q].astype(float) for q in ('x', 'y', 'psi'))
    for j, top in enumerate((1., 1 / 2.1117**2)):
        for n, (x, y, p) in (('cfd', (XF, YF, PF)), ('pinn', (XN, YN, PN))):
            a = fig.add_axes([X, .115, w, hgt]); X += w + (.004 if n == 'cfd' else .030); r = np.hypot(x, y); q = p / (r**lam / (1 + (r / .74)**(lam - 1.)) + 1e-300)
            m = np.percentile(np.abs(q[(y < top) & (y > .3 * top)]), 99); a.pcolormesh(x, y, np.sign(q) * np.sqrt(np.clip(np.abs(q) / m, 0, 1)), cmap=TURN, vmin=-1, vmax=1, shading='gouraud', rasterized=True)
            a.contour(x, y, q / m, levels=(-.8, -.5, -.25, -.08, 0, .08, .25, .5, .8), colors=INK, linewidths=.7, linestyles='solid'); a.plot([-top * tan, 0, top * tan], [top, 0, top], color=INK, lw=1.6); a.set_xlim(-top * tan, top * tan); a.set_ylim(0, top); a.axis('off'); a.text(.5, 1.012, 'CFD' if n == 'cfd' else 'Network', transform=a.transAxes, ha='center', va='bottom', color=BLUE if n == 'cfd' else ORANGE, fontweight='bold', fontsize=15)
        fig.text(X - .030 - w - .002, .955, ('The whole wedge', 'The tip, 4.5 times larger')[j], ha='center', fontsize=15, fontweight='semibold' if FONT != 'DejaVu Sans' else 'bold')
    X += .045; a = fig.add_axes([X, .115, .985 - X, hgt]); k = lambda n: (d['axis_y_' + n].astype(float), np.abs(d['axis_u_' + n].astype(float)))
    for n, c, s, z, t in (('control_2', '#b9c2c5', '-', 1.6, 'Network, two trials without'), ('control_1', '#b9c2c5', '-', 1.6, 'the right scale'), ('cfd', BLUE, '-', 4.5, 'CFD'), ('network', ORANGE, (0, (4, 2.2)), 2., 'Network')): a.plot(*k(n), color=c, ls=s, lw=z, label=t if n != 'control_1' else None)
    a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(1, .02); a.set_ylim(1e-15, 3); a.set_xticks([1, .5, .2, .1, .05, .02]); a.set_xticklabels(['1', '0.5', '0.2', '0.1', '0.05', '0.02']); a.minorticks_off(); a.grid(color='#e3e8e6', lw=.8); [a.spines[s].set_visible(False) for s in ('top', 'right')]; a.set_xlabel('distance from the tip (lid at 1)', fontsize=13); a.set_ylabel('speed on the center line', fontsize=13)
    a.text(.118, 1.5e-4, 'two trials without\nthe right scale', color='#7b888d', fontsize=12.5, ha='left', va='bottom'); a.text(.62, 3e-10, 'CFD', color=BLUE, fontsize=16, fontweight='bold'); a.text(.62, 1.2e-11, 'Network', color=ORANGE, fontsize=16, fontweight='bold')
    fig.savefig(HERE / 'wedge_re100.png', bbox_inches='tight', pad_inches=.14); plt.close(fig)
if __name__ == '__main__':
    for k in sys.argv[1:] or ('midplane', 'corner', 'depth10', 'wedge'): globals()[k](); print(k, 'drawn')
