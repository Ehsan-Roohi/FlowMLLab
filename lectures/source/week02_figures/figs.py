"""Figures of the Week 2 slides. Reads nb.npz/nb.json (notebook run) and kinetic.npz (kinetic.py)."""
import json, os, sys, numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle, FancyBboxPatch, Polygon
try:
    import glob, font_source_sans_pro as fsp
    for f in glob.glob(os.path.dirname(fsp.__file__) + '/files/*.ttf'): font_manager.fontManager.addfont(f)
    FONT = ['Source Sans Pro', 'DejaVu Sans']
except Exception as e: print(e); FONT = 'DejaVu Sans'
os.makedirs('fig', exist_ok=True)
RGB = LinearSegmentedColormap.from_list('cfd_rainbow', [(0, '#1030ff'), (.14, '#00a2ff'), (.27, '#00e5e5'), (.45, '#10d040'), (.62, '#c8f000'), (.74, '#ffe000'), (.86, '#ff8000'), (1, '#f01010')], N=512)
MAROON, BLUE, RED, GREEN, INK, GREY, ORANGE, PURPLE = '#881c1c', '#1f5fd8', '#e02020', '#10a040', '#222222', '#6b7280', '#ff8000', '#8030c0'
REG = [('continuum', BLUE), ('slip', GREEN), ('transition', ORANGE), ('free molecular', RED)]
MOD = [('Pol', 'polynomial', BLUE), ('Nea', 'nearest neighbors', GREEN), ('DNN', 'neural network', RED)]
plt.rcParams.update({'font.family': FONT, 'font.size': 19, 'axes.titlesize': 21, 'axes.labelsize': 21, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.fontsize': 18, 'mathtext.fontset': 'cm', 'xtick.labelsize': 17, 'ytick.labelsize': 17, 'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
D = dict(np.load('nb.npz')); J = json.load(open('nb.json')); Kd = dict(np.load('kinetic.npz'))
FIGS = {}
def fig(f): FIGS[f.__name__] = f; return f
def save(name): plt.savefig(f'fig/{name}.png', dpi=190, bbox_inches='tight', pad_inches=.06); plt.close('all')
def arrow(ax, a, b, c=GREY, lw=3, ms=24, st='-|>', **k): ax.add_patch(FancyArrowPatch(a, b, arrowstyle=st, mutation_scale=ms, lw=lw, color=c, shrinkA=0, shrinkB=0, **k))
def blank(ax): ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
def plate(ax, x0, x1, y, h, c='#9aa3ad'): ax.add_patch(Rectangle((x0, y), x1 - x0, h, fc=c, ec='#4b5563', lw=1.5, hatch='////', zorder=3))

@fig
def hero():
    f, ax = plt.subplots(figsize=(8, 8)); lv = np.linspace(0, 1, 41)
    cs = ax.contourf(Kd['lk'], Kd['yy'], Kd['mp'], levels=lv, cmap=RGB); ax.contour(Kd['lk'], Kd['yy'], Kd['mp'], levels=np.linspace(.05, .95, 19), colors='k', linewidths=.9)
    for x in (-1, 1): ax.axvline(x, color='w', lw=2.5, ls='--')
    ax.set_xticks([-2, -1, 0, 1], ['0.01', '0.1', '1', '10']); ax.set(xlabel='Knudsen number', ylabel='height between the plates, y / H')
    c = f.colorbar(cs, ax=ax, fraction=.046, pad=.03, ticks=[0, .25, .5, .75, 1]); c.set_label('gas speed u / U'); save('hero')

@fig
def question():
    f, ax = plt.subplots(figsize=(13, 5.6)); K = 10 ** D['plog']
    ax.axvspan(1e-4, .1, color=GREEN, alpha=.12); ax.set_xscale('log'); ax.plot(K, D['pref'], 'k', lw=5, label='right answer')
    for k, _, c in MOD: ax.plot(K, D['low_' + k], color=c, lw=3)
    ax.text(1.3e-4, .13, 'the models have seen this range', color='#0a7030', fontsize=22); ax.text(.13, .13, 'they have never seen this', color=RED, fontsize=22)
    ax.set(xlabel='Knudsen number', ylabel='mass-flow proxy  Q*', ylim=(0, 2.05), xlim=(1e-4, 10 ** 1.5)); ax.legend(loc='upper left', fontsize=21); save('question')

def lam(T, p, d=3.7e-10): return 1.380649e-23 * T / (np.sqrt(2) * np.pi * d * d * p)
CASES = [('wing', 101325, .2, 300), ('1 µm channel', 101325, 1e-6, 300), ('50 nm channel', 101325, 5e-8, 300), ('satellite part\nat 100 km', .032, .5, 195), ('vacuum gap', .1, 5e-3, 300)]
@fig
def knmap():
    f, ax = plt.subplots(figsize=(12, 7.2)); p, L = np.meshgrid(np.logspace(-3, 5.5, 300), np.logspace(-8, 1, 300)); kn = lam(300, p) / L
    cs = ax.contourf(p, L, np.log10(kn), levels=np.linspace(-9, 9, 37), cmap=RGB); ax.set_xscale('log'); ax.set_yscale('log')
    ct = ax.contour(p, L, np.log10(kn), levels=[-3, -1, 1], colors='k', linewidths=3, linestyles='solid')
    for t, x, y in (('continuum', 6e2, 1.2), ('free molecular', 3e-3, 2.5e-7)): ax.text(x, y, t, fontsize=26, weight='bold', color='w')
    ax.text(1e2, 6.7e-3, 'slip', rotation=-34, va='center', fontsize=21, weight='bold', ha='center'); ax.text(1e2, 6.7e-5, 'transition', rotation=-34, va='center', fontsize=21, weight='bold', ha='center')
    for (n, q, l, T), off in zip(CASES, [(-30, -34), (-150, 4), (-160, -8), (16, 4), (16, -26)]):
        ax.plot(q, l, 'o', ms=15, mfc='w', mec='k', mew=2.5); ax.annotate(n, (q, l), xytext=off, textcoords='offset points', fontsize=19, color='k', bbox=dict(fc='w', ec='none', alpha=.85, pad=2), ha='left' if off[0] > 0 or n == 'wing' else 'left')
    ax.set(xlabel='pressure p  [Pa]', ylabel='size of the flow L  [m]', xlim=(1e-3, 3e5), ylim=(1e-8, 10)); c = f.colorbar(cs, ax=ax, ticks=[-9, -6, -3, -1, 1, 3, 6, 9], pad=.02); c.set_label('log10 (Kn)'); save('knmap')

@fig
def mfp():
    r = np.random.default_rng(4); f, axs = plt.subplots(1, 2, figsize=(13, 5.8))
    for ax, n, t in zip(axs, (260, 45), ('high pressure: many molecules, short flights', 'low pressure: few molecules, long flights')):
        P = r.uniform(.02, .98, (n, 2)); ax.scatter(*P.T, s=60, color='#b9c4d0'); step = .085 if n > 100 else .36
        q = np.array([.2, .25]) if n > 100 else np.array([.12, .3]); path = [q]; a = .7; rr = np.random.default_rng(11 if n > 100 else 5)
        while len(path) < (15 if n > 100 else 5):
            s = rr.exponential(step) * .6 + step * .4; a2 = rr.uniform(0, 2 * np.pi); z = path[-1] + s * np.array([np.cos(a2), np.sin(a2)])
            if (z > .05).all() and (z < .95).all(): path.append(z)
        path = np.array(path); ax.plot(*path.T, color=RED, lw=3.5); ax.scatter(*path[1:-1].T, s=130, color=ORANGE, zorder=5, ec='k'); ax.scatter(*path[0], s=170, color=RED, zorder=6, ec='k'); ax.set(xlim=(0, 1), ylim=(0, 1), title=t); ax.set_aspect('equal'); blank(ax)
        [s.set_visible(True) for s in ax.spines.values()]
    f.tight_layout(); save('mfp')

@fig
def couette_setup():
    f, ax = plt.subplots(figsize=(8.6, 6.4)); plate(ax, 0, 10, -.7, .7); plate(ax, 0, 10, 6, .7); arrow(ax, (3.4, 7.25), (6.8, 7.25), RED, 5, 34); ax.text(5.1, 7.5, 'speed U', color=RED, ha='center', fontsize=25)
    ax.text(5, -1.35, 'plate at rest', ha='center', fontsize=22, color=GREY); arrow(ax, (9.2, 0.05), (9.2, 5.95), INK, 2.5, 22, '<|-|>'); ax.text(9.4, 2.8, 'H', fontsize=28, style='italic')
    for y in np.linspace(.35, 5.65, 8): arrow(ax, (1.2, y), (1.2 + .35 + 4.6 * y / 6, y), BLUE, 3, 20)
    ax.plot([1.55, 6.15], [0, 6], color=BLUE, lw=1.5, ls='--'); ax.text(5.1, 2.7, 'gas speed u(y)', color=BLUE, fontsize=23); arrow(ax, (.4, .1), (.4, 1.9), INK, 2.5, 20); ax.text(.1, 2.05, 'y', fontsize=25, style='italic')
    ax.set(xlim=(-.1, 10.3), ylim=(-1.6, 8.3)); blank(ax); save('couette_setup')

@fig
def why_slip():
    f, axs = plt.subplots(1, 2, figsize=(13.4, 6)); r = np.random.default_rng(2)
    for ax, l, t in zip(axs, (.55, 2.6), ('many collisions: λ is tiny', 'few collisions: λ is not tiny')):
        plate(ax, 0, 10, -.6, .6); ax.axhspan(0, l, color=ORANGE, alpha=.22); s = 1.05 if l < 1 else .85; b = .0 if l < 1 else 2.0
        for y in np.arange(.4, 6, .7): arrow(ax, (.4, y), (.42 + b + s * y * .82, y), BLUE, 3, 18)
        ax.plot([.42 + b, .42 + b + s * 6 * .82], [0, 6], color=BLUE, ls='--', lw=1.8); xs = (7.0, 7.9, 8.8) if l < 1 else (5.9, 7.2, 8.5)
        for x in xs: arrow(ax, (x + .35 * l, l), (x, .06), RED, 3.5, 22); ax.plot(x + .35 * l, l, 'o', ms=13, color=RED, mec='k')
        ax.text(9.95, l + .32, 'last collision', color=RED, fontsize=20, ha='right'); arrow(ax, (5.45, 0.02), (5.45, l), INK, 2, 14 if l > 1 else 8, '<|-|>'); ax.text(5.0, l / 2 - .15, 'λ', fontsize=25)
        if b: arrow(ax, (.4, -1.05), (.42 + b, -1.05), MAROON, 3.5, 20, '<|-|>'); ax.text(2.75, -1.25, 'slip speed at the wall', color=MAROON, fontsize=21)
        else: ax.text(.4, -1.25, 'gas at the wall moves with the wall', color=MAROON, fontsize=21)
        ax.set(xlim=(0, 10), ylim=(-1.5, 6.1), title=t); blank(ax)
    f.tight_layout(); save('why_slip')

@fig
def accommodation():
    f, axs = plt.subplots(1, 3, figsize=(14, 5)); r = np.random.default_rng(1)
    for ax, t in zip(axs, ('α = 1: every molecule is caught', 'α = 0.6: some bounce', 'α → 0: all bounce like balls')):
        plate(ax, 0, 10, -.7, .7); k = axs.tolist().index(ax)
        for j, x in enumerate((2.2, 5, 7.8)):
            bounce = k == 2 or (k == 1 and j == 1); arrow(ax, (x - 1.7, 3.6), (x, .08), RED, 4, 24)
            if bounce: arrow(ax, (x, .08), (x + 1.7, 3.6), PURPLE, 4, 24)
            else:
                for a in np.deg2rad([25, 58, 90, 122, 155]): arrow(ax, (x, .08), (x + 2.1 * np.sin(a) * np.cos(a), .08 + 2.1 * np.sin(a) ** 2), GREEN, 2.6, 15)
        ax.set(xlim=(0, 10), ylim=(-.9, 4.1), title=t); blank(ax)
    f.tight_layout(); save('accommodation')

def cou(y, A): return (y + A) / (1 + 2 * A)
@fig
def slip_profiles():
    y = np.linspace(0, 1, 101); f, axs = plt.subplots(1, 2, figsize=(13.4, 6.2))
    for K, c in ((0, 'k'), (.03, GREEN), (.1, RED)):
        axs[0].plot(cou(y, K), y, color=c, lw=4, label='no slip' if K == 0 else f'Kn = {K}'); axs[1].plot(6 * (y * (1 - y) + K), y, color=c, lw=4)
    axs[0].set(xlabel='u / U', ylabel='y / H', title='Couette: the upper plate moves'); axs[0].legend(fontsize=21); axs[1].set(xlabel='u / (mean speed without slip)', title='Microchannel: pressure pushes', yticks=[])
    for a in axs: a.grid(alpha=.3)
    f.tight_layout(); save('slip_profiles')

@fig
def couette_only():
    y = np.linspace(0, 1, 101); f, ax = plt.subplots(figsize=(7.4, 6.4))
    for A, c, l in ((0, 'k', 'no slip'), (.1, RED, 'A = 0.1')): ax.plot(cou(y, A), y, color=c, lw=4.5, label=l)
    ax.annotate('slip at the\nlower plate', (cou(0, .1), 0), xytext=(.3, .1), fontsize=20, color=MAROON, arrowprops=dict(arrowstyle='-|>', color=MAROON, lw=2.5)); ax.annotate('slip at the\nupper plate', (cou(1, .1), 1), xytext=(.42, .82), fontsize=20, color=MAROON, arrowprops=dict(arrowstyle='-|>', color=MAROON, lw=2.5))
    ax.set(xlabel='gas speed  u / U', ylabel='height  y / H', xlim=(0, 1), ylim=(0, 1)); ax.legend(loc='center right', fontsize=21); ax.grid(alpha=.3); save('couette_only')

@fig
def channel_field():
    y = np.linspace(0, 1, 201); x = np.linspace(0, 4, 5); f, axs = plt.subplots(2, 2, figsize=(14, 6.8), width_ratios=[2.5, 1]); lv = np.linspace(0, 2.1, 43)
    for (a, b), K in zip(axs, (0, .1)):
        u = 6 * (y * (1 - y) + K); cs = a.contourf(x, y, np.repeat(u[:, None], 5, 1), levels=lv, cmap=RGB); a.set(yticks=[0, 1], xticks=[], ylabel='y / H', title='no slip' if K == 0 else 'Kn = 0.1: the gas slips at both walls'); [s.set_visible(True) for s in a.spines.values()]
        for q in np.linspace(.06, .94, 9): arrow(a, (.25, q), (.25 + .75 * 6 * (q * (1 - q) + K), q), 'k', 2, 15)
        b.plot(6 * y * (1 - y), y, 'k', lw=3); b.fill_betweenx(y, 0, u, color=ORANGE, alpha=.25); b.plot(u, y, color='k' if K == 0 else RED, lw=4); b.set(xlim=(0, 2.2), ylim=(0, 1), yticks=[], title=f'flow rate = {1 + 6 * K:.1f}')
        if K: b.set_xlabel('u / (mean, no slip)')
        else: b.set_xticklabels([])
    f.tight_layout(); c = f.colorbar(cs, ax=axs, ticks=[0, .5, 1, 1.5, 2], fraction=.025, pad=.015); c.set_label('gas speed'); save('channel_field')

@fig
def temperature_jump():
    y = np.linspace(0, 1, 50); f, ax = plt.subplots(figsize=(7.6, 6.2)); B = .15; plate(ax, -.02, 1.02, -.06, .06, '#8fb8ff'); plate(ax, -.02, 1.02, 1, .06, '#ff9c8f')
    ax.plot(y, y, 'k--', lw=3, label='no jump'); ax.plot((y + B) / (1 + 2 * B), y, color=RED, lw=5, label='rarefied gas'); e = B / (1 + 2 * B)
    arrow(ax, (0, .035), (e, .035), MAROON, 3, 18, '<|-|>'); ax.text(.27, .03, 'temperature jump', color=MAROON, fontsize=21); arrow(ax, (1 - e, .965), (1, .965), MAROON, 3, 18, '<|-|>')
    ax.text(.5, -.13, 'cold wall', ha='center', color=BLUE, fontsize=22); ax.text(.5, 1.08, 'hot wall', ha='center', color=RED, fontsize=22); ax.set(ylim=(-.16, 1.16), xlim=(-.02, 1.02), xlabel='(T − T cold) / (T hot − T cold)', ylabel='y / H', yticks=[0, .5, 1]); ax.legend(loc='upper left', bbox_to_anchor=(.01, .84), fontsize=21); save('temperature_jump')

@fig
def knudsen_layer():
    f, axs = plt.subplots(1, 2, figsize=(14, 6.2), width_ratios=[1, 1.15]); K = .1; Y, u = Kd[f'Y{K}'], Kd[f'u{K}']; m = abs(Y - .5) < .08; p = np.polyfit(Y[m], u[m], 1)
    for a in axs: a.plot(u, Y, color=RED, lw=5, label='kinetic solution (BGK)'); a.plot(np.polyval(p, Y), Y, color=BLUE, lw=3, ls='--', label='straight line, extended'); a.grid(alpha=.3); a.set_xlabel('u / U')
    axs[0].set(xlim=(0, 1), ylim=(0, 1), ylabel='y / H', title='whole gap, Kn = 0.1'); axs[0].add_patch(Rectangle((.05, 0), .28, .25, fc='none', ec='k', lw=2.5)); axs[0].plot(Y, Y, 'k:', lw=2.5, label='no slip'); axs[0].legend(fontsize=18, loc='lower right')
    axs[1].axhspan(0, K, color=ORANGE, alpha=.22); axs[1].text(.2, .035, 'one mean free path', fontsize=20, color='#a04800'); axs[1].set(xlim=(.05, .33), ylim=(0, .25), title='near the lower plate'); f.tight_layout(); save('knudsen_layer')

@fig
def couette_all():
    f, axs = plt.subplots(1, 2, figsize=(14, 6.2)); y = np.linspace(0, 1, 50); a = axs[0]
    for K, c in ((.01, BLUE), (.1, GREEN), (1, ORANGE), (10, RED)): a.plot(Kd[f'u{K}'], Kd[f'Y{K}'], color=c, lw=4.5, label=f'Kn = {K:g}')
    a.plot(y, y, 'k:', lw=3, label='no slip'); a.set(xlabel='u / U', ylabel='y / H', title='speed between the plates', xlim=(0, 1), ylim=(0, 1)); a.legend(fontsize=18); a.grid(alpha=.3)
    b = axs[1]; ks = np.array([.01, .02, .03, .05, .1, .2, .3, .5, 1, 2, 3, 5, 10, 30]); g = np.logspace(-2, 1.5, 100); b.axhline(1, color='k', ls=':', lw=3, label='Navier–Stokes, no slip'); b.plot(g, 1 / (1 + 2 * g), color=BLUE, lw=3, ls='--', label='Navier–Stokes with slip')
    b.plot(ks, [float(Kd[f'd{k:g}' if f'd{k:g}' in Kd else f'd{k}']) for k in ks], 'o', ms=12, color=RED, mec='k', label='kinetic solution (BGK)'); b.set(xscale='log', ylim=(0, 1.12), xlabel='Knudsen number', ylabel='drag / (drag without slip)', title='drag on the plates'); b.legend(fontsize=18, loc='lower left'); b.grid(alpha=.3); f.tight_layout(); save('couette_all')

@fig
def factors():
    f, axs = plt.subplots(1, 4, figsize=(16, 4.9)); Pi = np.linspace(1.1, 5, 100); k = np.logspace(-4, 1.5, 200); th = np.linspace(.7, 1.5, 100)
    axs[0].plot(Pi, 1 - 1 / Pi, color=BLUE, lw=5); axs[0].set(title='push', xlabel='pressure ratio Π', ylim=(0, 1))
    for a, c in ((1, ORANGE), (.6, RED)): axs[1].semilogx(k, 1 + 1.25 * (2 - a) / a * k / (1 + k), color=c, lw=5, label=f'α = {a:g}')
    axs[1].legend(fontsize=18); axs[1].set(title='slip', xlabel='Kn', ylim=(0, 4)); axs[2].plot(th, th ** -.5, color=GREEN, lw=5); axs[2].set(title='wall temperature', xlabel='Θ', ylim=(0, 1.3)); axs[3].semilogx(k, 1 + .1 * np.tanh(np.log10(k) + 1), color=PURPLE, lw=5); axs[3].set(title='change of regime', xlabel='Kn', ylim=(0, 1.3))
    for a in axs: a.grid(alpha=.3)
    f.tight_layout(); save('factors')

@fig
def cloud():
    f, ax = plt.subplots(figsize=(13, 6.2)); e = [-9, -3, -1, 1, 9]
    for (n, c), a, b in zip(REG, e, e[1:]): m = (D['logKn'] >= a) & (D['logKn'] < b); ax.scatter(D['logKn'][m], D['Q'][m], s=16, alpha=.5, color=c); ax.text((max(a, -4) + min(b, 1.5)) / 2, 4.05 if False else ax.get_ylim()[1] * 0, '')
    top = D['Q'].max() * 1.06
    for (n, c), a, b in zip(REG, e, e[1:]): ax.text((max(a, -4) + min(b, 1.5)) / 2, top, f"{n}" if n != 'free molecular' else 'free\nmolecular', color=c, ha='center', fontsize=21, weight='bold')
    for x in (-3, -1, 1): ax.axvline(x, color='k', ls='--', lw=1.8)
    ax.set(xlabel='log10 (Kn)', ylabel='mass-flow proxy  Q*', xlim=(-4, 1.5), ylim=(0, top * 1.12)); ax.grid(alpha=.3); save('cloud')

@fig
def whylog():
    r = np.random.default_rng(0); v = D['logKn'][:260]; j = r.uniform(-.3, .3, 260); f, axs = plt.subplots(2, 1, figsize=(13, 5.6)); e = [-9, -3, -1, 1, 9]
    for (n, c), a, b in zip(REG, e, e[1:]): m = (v >= a) & (v < b); axs[0].scatter(10 ** v[m], j[m], s=70, color=c, alpha=.7, label=n); axs[1].scatter(v[m], j[m], s=70, color=c, alpha=.7)
    axs[0].set(xlabel='Kn', ylim=(-.5, .5), xlim=(-.4, 32)); axs[1].set(xlabel='log10 (Kn)', ylim=(-.5, .5), xlim=(-4.05, 1.55)); axs[0].legend(ncol=4, loc='upper center', bbox_to_anchor=(.5, 1.38), fontsize=20)
    for a in axs: a.set_yticks([]); a.spines['left'].set_visible(False)
    f.tight_layout(); save('whylog')

@fig
def scaling():
    f, axs = plt.subplots(1, 2, figsize=(13, 5.8)); a, b = D['X_train'][:500], D['X_train_s'][:500]
    axs[0].scatter(a[:, 0], a[:, 1], s=26, color=BLUE, alpha=.6); axs[0].set(xlim=(-4.5, 4.5), ylim=(-4.5, 4.5), xlabel='log10 (Kn)', ylabel='accommodation α', title='before: α is a thin line'); axs[1].scatter(b[:, 0], b[:, 1], s=26, color=RED, alpha=.6); axs[1].set(xlim=(-4.5, 4.5), ylim=(-4.5, 4.5), xlabel='scaled log10 (Kn)', ylabel='scaled α', title='after: both spread the same way')
    for q in axs: q.set_aspect('equal'); q.grid(alpha=.3)
    f.tight_layout(); save('scaling')

@fig
def leakage():
    f, axs = plt.subplots(1, 2, figsize=(14, 6)); y = np.linspace(.03, .97, 15); r = np.random.default_rng(6); As = np.array([.0, .05, .1, .16, .23, .31]); e = D['ptheta']
    held = r.random((6, 15)) < .2; flow = np.zeros((6, 15), bool); flow[3] = True
    for ax, h, t, k in zip(axs, (held, flow), ('hold out points', 'hold out a whole flow'), (0, 1)):
        for i, A in enumerate(As):
            u = 6 * (y * (1 - y) + A); ax.plot(u, y, color='#c4ccd6', lw=2, zorder=1); ax.scatter(u[~h[i]], y[~h[i]], s=70, color=BLUE, zorder=3); ax.scatter(u[h[i]], y[h[i]], s=120, color=RED, zorder=4, ec='k')
        ax.set(title=t, xlabel='gas speed', ylabel='y / H', ylim=(0, 1)); ax.text(.98, .5, f'test error\n{e[k]:.1f} %', transform=ax.transAxes, ha='right', va='center', fontsize=30, weight='bold', color=MAROON)
        ax.set_xlim(0, 5.6)
    f.tight_layout(); save('leakage')

@fig
def degree():
    f, axs = plt.subplots(1, 2, figsize=(14, 6), sharey=True); d = np.arange(1, 8)
    for ax, k, n in zip(axs, ('deg80', 'degall'), (80, 3500)):
        ax.semilogy(d, D[k][:, 0], 'o-', color=BLUE, lw=4, ms=12, label='training cases'); ax.semilogy(d, D[k][:, 1], 's-', color=RED, lw=4, ms=12, label='new cases (validation)'); ax.axhline(.01, color='k', ls='--', lw=2, label='noise in the data'); ax.set(xlabel='degree of the polynomial', title=f'{n} training cases', xticks=d); ax.grid(alpha=.3)
    axs[0].set_ylabel('RMSE'); axs[0].legend(fontsize=18); f.tight_layout(); save('degree')

@fig
def network():
    f, ax = plt.subplots(figsize=(13, 6.6)); xs = [0, 6.5, 13, 19.5]; ys = [np.linspace(4.5, -4.5, 4), np.linspace(5, -5, 9), np.linspace(5, -5, 9), np.array([0.])]
    for a in range(3):
        for p in ys[a]:
            for q in ys[a + 1]: ax.plot([xs[a], xs[a + 1]], [p, q], color='#c9d2dc', lw=1, zorder=1)
    for k, (x, y) in enumerate(zip(xs, ys)):
        for i, q in enumerate(y):
            if k in (1, 2) and i == 4: ax.text(x, q, '⋮', ha='center', va='center', fontsize=34, bbox=dict(fc='w', ec='none', pad=1), zorder=6, family='DejaVu Sans'); continue
            ax.add_patch(Circle((x, q), .47 if k in (1, 2) else .62, fc=[BLUE, GREEN, GREEN, RED][k], ec='k', lw=1.5, zorder=4))
    for q, t in zip(ys[0], ('log10 Kn', 'α', 'Π', 'Θ')): ax.text(-.95, q, t, ha='right', va='center', fontsize=26)
    ax.text(20.5, 0, 'Q*', va='center', fontsize=32); [ax.text(x, 6.1, t, ha='center', fontsize=21, color=INK) for x, t in zip(xs, ('4 inputs', '32 neurons, tanh', '32 neurons, tanh', '1 output'))]
    [ax.text(x, -6.2, t, ha='center', fontsize=21, color=MAROON) for x, t in zip((3.25, 9.75, 16.25), ('5 × 32 = 160', '33 × 32 = 1056', '33 × 1 = 33'))]; ax.set(xlim=(-4.5, 22.5), ylim=(-6.9, 7)); ax.set_aspect('equal'); blank(ax); save('network')

def paths():
    gx = lambda p: np.array([p[0], 40 * p[1]]); s = np.array([-3.6, 1.05]); out = {}
    p = s.copy(); a = [p.copy()]
    for _ in range(40): p = p - .0465 * gx(p); a.append(p.copy())
    out['plain gradient descent'] = np.array(a); p = s.copy(); v = 0 * p; a = [p.copy()]
    for _ in range(40): v = .8 * v + gx(p); p = p - .02 * v; a.append(p.copy())
    out['with momentum'] = np.array(a); p = s.copy(); m = 0 * p; v = 0 * p; a = [p.copy()]
    for k in range(1, 41): g = gx(p); m = .9 * m + .1 * g; v = .999 * v + .001 * g * g; p = p - .14 * (m / (1 - .9 ** k)) / (np.sqrt(v / (1 - .999 ** k)) + 1e-7); a.append(p.copy())
    out['Adam'] = np.array(a); return out
@fig
def optimizers():
    f, axs = plt.subplots(1, 3, figsize=(16, 5)); X, Y = np.meshgrid(np.linspace(-4.2, 2, 200), np.linspace(-1.6, 1.6, 200)); C = .5 * (X ** 2 + 40 * Y ** 2); lv = np.quantile(C, np.linspace(0, 1, 26))
    for ax, (n, p) in zip(axs, paths().items()):
        ax.contourf(X, Y, C, levels=lv, cmap=RGB, norm=BoundaryNorm(lv, 512), alpha=.85); ax.plot(*p.T, 'o-', color='k', lw=2.2, ms=6, mfc='w'); ax.plot(0, 0, '*', ms=28, color='w', mec='k'); ax.set(title=n, xticks=[], yticks=[], xlim=(-4.2, 2), ylim=(-1.6, 1.6), xlabel='weight 1'); c = .5 * (p[-1, 0] ** 2 + 40 * p[-1, 1] ** 2); print(n, 'loss after 40 steps', c)
    axs[0].set_ylabel('weight 2'); f.tight_layout(); save('optimizers')

@fig
def history():
    f, ax = plt.subplots(figsize=(12, 6)); e = np.arange(1, len(D['h_loss']) + 1); ax.semilogy(e, D['h_loss'], color=BLUE, lw=2.5, label='training cases'); ax.semilogy(e, D['h_val'], color=RED, lw=2.5, label='validation cases'); b = J['best'][0]; ax.axvline(b, color='k', ls='--', lw=2.5); ax.text(b - 6, ax.get_ylim()[1] * .35, f'keep the weights\nof epoch {b}', ha='right', fontsize=22); ax.set(xlabel='epoch (one pass through the 3500 training cases)', ylabel='loss (MSE of the scaled target)'); ax.legend(loc='center right', fontsize=22, bbox_to_anchor=(.8, .75)); ax.grid(alpha=.3); save('history')

@fig
def parity():
    f, axs = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True); t = D['y_test'].ravel(); m = t.max() * 1.03
    for ax, (k, n, c) in zip(axs, MOD): ax.scatter(t, D['test_' + k], s=26, alpha=.5, color=c); ax.plot([0, m], [0, m], 'k--', lw=2.5); ax.set(title=n, xlabel='true Q*', xlim=(0, m), ylim=(0, m)); ax.grid(alpha=.3); ax.set_aspect('equal')
    axs[0].set_ylabel('predicted Q*'); f.tight_layout(); save('parity')

@fig
def profile():
    f, axs = plt.subplots(1, 2, figsize=(14.5, 5.9)); K = 10 ** D['plog']; axs[0].plot(K, D['pref'], 'k', lw=6, label='formula')
    for k, n, c in MOD: axs[0].plot(K, D['in_' + k], color=c, lw=2.8, label=n); axs[1].plot(K, D['in_' + k] - D['pref'], color=c, lw=3)
    axs[1].axhline(0, color='k', lw=1.5); axs[0].set(ylabel='Q*', title='prediction'); axs[1].set(title='prediction minus formula'); axs[0].legend(fontsize=19)
    for a in axs: a.set_xscale('log'); a.set_xlabel('Kn'); a.grid(alpha=.3)
    f.tight_layout(); save('profile')

@fig
def mono():
    f, ax = plt.subplots(figsize=(8, 6)); ax.plot(D['Pi_grid'], D['mono_ref'], 'k', lw=6, label='formula'); ax.plot(D['Pi_grid'], D['mono'], color=RED, lw=3, label='neural network'); ax.set(xlabel='pressure ratio Π', ylabel='Q*  (Kn = 0.01)', ylim=(0, None)); ax.legend(fontsize=21); ax.grid(alpha=.3); save('mono')

@fig
def extrap():
    f, ax = plt.subplots(figsize=(13.4, 6.3)); K = 10 ** D['plog']; ax.axvspan(1e-4, .1, color=GREEN, alpha=.12); ax.plot(K, D['pref'], 'k', lw=6, label='formula')
    for k, n, c in MOD: ax.plot(K, D['low_' + k], color=c, lw=4, label=n)
    ax.set_xscale('log'); ax.set(xlabel='Knudsen number', ylabel='mass-flow proxy  Q*', ylim=(0, 2.05), xlim=(1e-4, 10 ** 1.5)); ax.text(1.3e-4, .08, 'training range', color='#0a7030', fontsize=23); ax.text(.13, .08, 'extrapolation', color=RED, fontsize=23); ax.legend(loc='upper left', fontsize=21); ax.grid(alpha=.3); save('extrap')

@fig
def errormaps():
    P = np.array([.1, .2, .5, 1, 2, 5, 10, 20, 50, 100, 200]); f, axs = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True, layout='constrained')
    for ax, (k, n, c) in zip(axs, MOD): e = 100 * abs(D['map_' + k] - D['mref']) / D['mref']; cs = ax.contourf(D['map_logKn'], D['map_Pi'], np.clip(e, .1001, 199.9).reshape(D['map_Pi'].shape), levels=P, norm=BoundaryNorm(P, 512), cmap=RGB); ax.axvline(-1, color='k', ls='--', lw=4); ax.set(title=n, xlabel='log10 (Kn)'); print(n, 'max map error', e.max())
    axs[0].set_ylabel('pressure ratio Π'); c = f.colorbar(cs, ax=axs, ticks=P, pad=.01); c.ax.set_yticklabels([f'{v:g} %' for v in P]); save('errormaps')

want = sys.argv[1:] or list(FIGS)
for n in want:
    try: FIGS[n]()
    except Exception as e: import traceback; print('FAILED', n); traceback.print_exc()
print('font', FONT, len(want))
