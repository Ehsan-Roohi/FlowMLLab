import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, PowerNorm, Normalize, SymLogNorm, TwoSlopeNorm, BoundaryNorm

from pathlib import Path
REPO = Path(__file__).resolve().parents[3].as_posix()  # repository root
# classic CFD rainbow: blue, cyan, green, yellow, orange, red
RGB = LinearSegmentedColormap.from_list('cfd_rainbow', [(0, '#1030ff'), (.14, '#00a2ff'), (.27, '#00e5e5'), (.45, '#10d040'),
                                                        (.62, '#c8f000'), (.74, '#ffe000'), (.86, '#ff8000'), (1, '#f01010')], N=512)
MAROON, BLUE, RED, GREEN, INK, GREY = '#881c1c', '#2683c6', '#c0392b', '#1e9e5a', '#222222', '#6b7280'
plt.rcParams.update({
    'font.family': 'Calibri', 'font.size': 15, 'axes.titlesize': 16, 'axes.labelsize': 16,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 1.0,
    'legend.frameon': False, 'legend.fontsize': 13, 'mathtext.fontset': 'cm',
    'savefig.facecolor': 'white', 'figure.facecolor': 'white', 'xtick.labelsize': 13, 'ytick.labelsize': 13,
})


def load(re, n=512):
    d = np.load(f"{REPO}/results/cavity_highre_ghia/n{n}/re{re}.npz")
    return {k: d[k] for k in d.files}


def ghia(re):
    import csv
    rows = list(csv.DictReader(open(f"{REPO}/references/ghia/published_samples.csv")))
    out = {}
    for comp in ('u', 'v'):
        r = [(float(a['coordinate']), float(a['value'])) for a in rows if int(a['Re']) == re and a['component'] == comp and a['flagged'] != 'True']
        out[comp] = np.array(sorted(r))
    return out


def save(fig, name, dpi=220):
    fig.savefig(f"fig/{name}.png", dpi=dpi, bbox_inches='tight', pad_inches=0.06)
    plt.close(fig)


def streamlines(ax, F, color='k', lw=0.7, density=2.0, corner=True):
    x, y, u, v = F['x'], F['y'], F['u'], F['v']
    ax.streamplot(x, y, u, v, density=density, color=color, linewidth=lw, arrowsize=0.8, minlength=0.04, zorder=4)
    if corner:
        xx, yy = np.meshgrid([.02, .05, .09, .14, .86, .91, .95, .98], [.02, .05, .09, .14, .22, .86, .91, .95, .98])
        seeds = np.column_stack([xx.ravel(), yy.ravel()])
        ax.streamplot(x, y, u, v, start_points=seeds, density=3, color=color, linewidth=lw * 0.8,
                      arrowsize=0.6, minlength=0.01, zorder=4)


# ---------- contour helpers: levels of equal AREA, so that no single color floods the picture
def psi_panel(ax, F, n=40, lw=0.5, lines=True, frame=True, step=3):
    """Main vortex cyan -> red; counter-rotating corner eddies blue."""
    x, y, p = F['x'], F['y'], -F['psi']
    lv = np.unique(np.r_[p.min(), np.quantile(p[p < 0], [.35, .7]), 0, np.quantile(p[p > 0], np.linspace(0, 1, n + 1))[1:]])
    k = int((lv < 0).sum()); m = len(lv) - 1 - k
    cols = [RGB(.10 * i / max(k - 1, 1)) for i in range(k)] + [RGB(t) for t in np.linspace(.2, 1, m)]
    cs = ax.contourf(x, y, p, levels=lv, cmap=ListedColormap(cols), norm=BoundaryNorm(lv, len(cols)))
    if lines:
        ax.contour(x, y, p, levels=lv[k::step], colors='k', linewidths=lw)
        if np.mean(p < -1e-9) > .01: ax.contour(x, y, p, levels=lv[:k], colors='k', linewidths=lw, linestyles='solid')
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(frame); s.set_linewidth(1.4)
    return cs, lv


def signed(ax, x, y, f, n=44, zero=.45, lines=False):
    """Signed field: green = zero, red side positive, blue side negative; equal-area levels on each side."""
    nn = n // 2
    neg = np.quantile(f[f < 0], np.linspace(0, 1, nn + 1))[:-1]; pos = np.quantile(f[f > 0], np.linspace(0, 1, nn + 1))[1:]
    lv = np.unique(np.r_[neg, 0, pos]); k = int((lv < 0).sum()); m = len(lv) - 1 - k
    cols = [RGB(zero * t ** .6) for t in np.linspace(0, 1, k)] + [RGB(t) for t in np.linspace(zero, 1, m)]
    cs = ax.contourf(x, y, f, levels=lv, cmap=ListedColormap(cols), norm=BoundaryNorm(lv, len(cols)))
    if lines: ax.contour(x, y, f, levels=[0], colors='k', linewidths=1.2)
    ax.set_aspect('equal'); return cs, lv


def area(ax, x, y, f, n=36, **kw):
    """One-signed field with equal-area levels."""
    lv = np.unique(np.quantile(f, np.linspace(0, 1, n + 1)))
    cs = ax.contourf(x, y, f, levels=lv, cmap=RGB, norm=BoundaryNorm(lv, RGB.N)); ax.set_aspect('equal'); return cs, lv


def cbar(fig, cs, ax, lv, k=6, fmt='{:.2f}', size=14, **kw):
    t = lv[np.unique(np.linspace(0, len(lv) - 1, k).round().astype(int))]
    cb = fig.colorbar(cs, ax=ax, **({'fraction': .046, 'pad': .03} | kw)); cb.set_ticks(t); cb.set_ticklabels([fmt.format(v + 0.0) for v in t]); cb.ax.tick_params(labelsize=size); cb.ax.minorticks_off()
    return cb


def arrow(ax, a, b, c=GREY, lw=2.5, ms=22, style='-|>', **kw):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, lw=lw, color=c, shrinkA=0, shrinkB=0, **kw))
