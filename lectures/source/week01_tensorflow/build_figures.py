"""Figures for the TensorFlow guide. Drawn at page width (7 in). Curves named 'measured' come from Notebook 02
(see dump_notebook_data.py)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent; SRC = ROOT.parent / 'week01_figures'; sys.path.insert(0, str(SRC))
from figstyle import *
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib import font_manager
FIG = ROOT / 'figures'; FIG.mkdir(exist_ok=True)
for f in ('times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf'): font_manager.fontManager.addfont('C:/Windows/Fonts/' + f)
plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix', 'font.size': 10.5, 'axes.titlesize': 11, 'axes.labelsize': 11, 'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5, 'legend.fontsize': 9.5, 'axes.linewidth': .8})
C1, C2, C3, C4 = '#1f5fd8', '#e02020', '#10a040', '#ff8000'
D = np.load(SRC / 'data' / 'notebook02_curves.npz')
def save(fig, name): fig.savefig(FIG / name, dpi=260, bbox_inches='tight', pad_inches=.05, facecolor='white'); plt.close(fig)
def box(ax, x, y, w, h, s, fc, ec): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=.02,rounding_size=.08', fc=fc, ec=ec, lw=1.3)); ax.text(x + w / 2, y + h / 2, s, ha='center', va='center', fontsize=10.5)
def canvas(w, h, W, H): f, a = plt.subplots(figsize=(w, h)); a.axis('off'); a.set_xlim(0, W); a.set_ylim(0, H); a.set_position([0, 0, 1, 1]); return f, a
def go(ax, p, q, c=INK): arrow(ax, p, q, c=c, lw=1.5, ms=13)
t = np.linspace(0, 1, 121); X, Y = np.meshgrid(t, t); pi = np.pi
FIELDS = [np.sin(pi * X) * np.cos(pi * Y), -np.cos(pi * X) * np.sin(pi * Y), 2 * pi * np.sin(pi * X) * np.sin(pi * Y)]

# ---------- shapes
fig, ax = canvas(7, 2.15, 7, 2.15)
def card(x, y, q, s=1.05):
    a = fig.add_axes([x / 7, y / 2.15, s / 7, s / 2.15]); area(a, t, t, q, n=24); a.set_xticks([]); a.set_yticks([]); [p.set_visible(True) for p in a.spines.values()]
card(.15, .72, np.sin(pi * X) * np.sin(pi * Y))
for k in (2, 1, 0): card(2.35 + .2 * k, .62 + .16 * k, FIELDS[k])
for b in range(3, -1, -1): card(5.05 + .16 * b, .52 + .14 * b, FIELDS[b % 3] + .25 * b * FIELDS[(b + 1) % 3])
go(ax, (1.35, 1.25), (2.2, 1.25)); ax.text(1.78, 1.36, 'stack', ha='center'); go(ax, (3.98, 1.25), (4.9, 1.25)); ax.text(4.43, 1.36, 'batch', ha='center')
for x, s1, s2 in ((.67, 'one scalar field', '(65, 65)'), (3.08, 'three channels $u$, $v$, $\\omega$', '(65, 65, 3)'), (5.85, '$B$ snapshots', '($B$, 65, 65, 3)')): ax.text(x, .3, s1, ha='center'); ax.text(x, .08, s2, ha='center', fontweight='bold')
save(fig, 'tensor_pipeline.png')

# ---------- manufactured channels
fig, axs = plt.subplots(1, 3, figsize=(7, 2.25), layout='constrained')
for a, q, s in zip(axs, FIELDS, ('$u$', '$v$', '$\\omega$')):
    cs, lv = (signed if s != '$\\omega$' else area)(a, t, t, q); cbar(fig, cs, a, lv, 5, size=8.5, fraction=.05); a.set_title(s); a.set_xticks([0, .5, 1]); a.set_yticks([0, .5, 1]); a.set_xlabel('$x$')
axs[0].set_ylabel('$y$'); save(fig, 'manufactured_channels.png')

# ---------- one neuron
fig, ax = canvas(7, 2.45, 7, 2.45); ax.text(1.45, 2.25, 'one neuron', ha='center', fontweight='bold', fontsize=11.5)
for x, s, fc, r in ((.3, '$x$', '#bcd0f5', .2), (1.3, '$wx+b$', '#ffe2b8', .36), (2.35, '$\\tanh$', '#ffb050', .3)): ax.add_patch(Circle((x, 1.35), r, fc=fc, ec=INK, lw=1.2)); ax.text(x, 1.35, s, ha='center', va='center', fontsize=11)
go(ax, (.52, 1.35), (.92, 1.35)); go(ax, (1.68, 1.35), (2.03, 1.35)); go(ax, (2.67, 1.35), (2.98, 1.35)); ax.text(3.02, 1.35, '$h$', va='center', fontsize=13)
ax.text(1.3, .82, 'a line', ha='center', color=GREY); ax.text(2.35, .82, 'bend it', ha='center', color=GREY)
ax.text(1.6, .38, 'with $w=3$, $b=-1$, $x=0.5$:', ha='center', fontsize=10.5); ax.text(1.6, .12, '$z=3\\times0.5-1=0.5$,   $h=\\tanh(0.5)=0.462$', ha='center', fontsize=10.5)
a = fig.add_axes([.57, .17, .42, .76]); xx = np.linspace(0, 1, 200)
for (w, b), c in zip(((3, -1), (6, -2), (18, -6), (3, -2)), (C1, C2, C3, C4)): a.plot(xx, np.tanh(w * xx + b), color=c, lw=1.8, label=f'$w={w}$, $b={b}$')
a.plot(.5, np.tanh(.5), 'o', color=C1, ms=6); a.set(xlabel='$x$', ylabel='$h=\\tanh(wx+b)$', xlim=(0, 1)); a.legend(loc='lower right', fontsize=9, handlelength=1.4); a.grid(alpha=.25); save(fig, 'one_neuron.png')

# ---------- eight neurons, measured
fig = plt.figure(figsize=(7, 2.5)); ax = fig.add_axes([0, .02, .29, .95]); ax.axis('off'); ax.set_xlim(-.5, 5.7); ax.set_ylim(-.8, 4.9)
for k, y in enumerate(np.linspace(0, 4, 8)):
    ax.plot([0, 2.6], [2, y], color='#9db8ea', lw=1); ax.plot([2.6, 5.2], [y, 2], color='#f0a0a0', lw=1); ax.scatter(2.6, y, s=105, color=C4, edgecolors=INK, lw=.8, zorder=3)
ax.scatter([0, 5.2], [2, 2], s=230, color=['#bcd0f5', '#f7b5b5'], edgecolors=INK, lw=.9, zorder=3); ax.text(0, 2, '$x$', ha='center', va='center', zorder=4); ax.text(5.2, 2, '$\\hat{y}$', ha='center', va='center', zorder=4)
ax.text(.7, 3.6, '$w_k,b_k$', ha='center', color=C1); ax.text(4.6, 3.6, '$c_k$', ha='center', color=C2); ax.text(2.6, 4.5, '8 neurons', ha='center'); ax.text(2.6, -.75, '25 adjustable numbers', ha='center')
a = fig.add_axes([.365, .17, .27, .72]); a.plot(D['x_fine'], D['before'], '--', color=C1, lw=1.6, label='before'); a.plot(D['x_fine'], D['after'], color=C2, lw=2, label='after'); a.plot(D['x_small'][::2], D['y_small'][::2], 'o', ms=3.5, mfc='none', color=INK, label='data'); a.set_title('training moves the curve', fontsize=10.5); a.set_xlabel('$x$'); a.legend(fontsize=8.5, handlelength=1.3, loc='upper right'); a.grid(alpha=.25)
a = fig.add_axes([.715, .17, .28, .72]); a.plot(D['x_fine'], D['hidden'] * D['c_out'].ravel(), lw=1.1); a.plot(D['x_fine'], D['after'], color='k', lw=2.2); a.set_title('eight pieces and their sum', fontsize=10.5); a.set_xlabel('$x$'); a.grid(alpha=.25); save(fig, 'tiny_network.png')

# ---------- dense network
fig, ax = canvas(7, 2.5, 10, 3.6); xs = [1, 3.7, 6.4, 9]; ns = [1, 6, 6, 1]; col = ['#bcd0f5', C4, C4, '#f7b5b5']; Yl = [np.linspace(.95, 3.1, n) if n > 1 else [2.02] for n in ns]
for i in range(3):
    for p in Yl[i]:
        for q in Yl[i + 1]: ax.plot([xs[i], xs[i + 1]], [p, q], color='#c3c8cf', lw=.6, zorder=0)
for x, ys, c in zip(xs, Yl, col): ax.scatter([x] * len(ys), ys, s=150, color=c, edgecolors=INK, lw=.9, zorder=2)
for x, s in zip(xs, ('input $x$', '32 neurons, tanh', '32 neurons, tanh', 'output $\\hat{y}$')): ax.text(x, .5, s, ha='center')
for x, s in zip((2.35, 5.05, 7.7), ('32 + 32 = 64', '32 × 32 + 32 = 1056', '32 + 1 = 33')): ax.text(x, 3.3, s, ha='center', color=C1)
ax.text(5, .08, '64 + 1056 + 33 = 1153 adjustable numbers.  Six of the 32 neurons are drawn.', ha='center'); save(fig, 'dense_network.png')

# ---------- split, measured coordinates
fig, axs = plt.subplots(3, 1, figsize=(7, 3), sharex=True, gridspec_kw=dict(hspace=.22, right=.72)); xx = np.linspace(0, 1, 400)
for a, r, c, s1, s2 in zip(axs, ('train', 'val', 'test'), (C1, C3, C2), ('training', 'validation', 'test'), ('changes the weights', 'chooses settings and\nthe stopping epoch', 'checks the final choice,\nonce')):
    x = D['x_' + r]; a.plot(xx, np.sin(2 * pi * xx), color='#c3c8cf', lw=1); a.scatter(x, D['y_' + r], s=9, color=c, zorder=3); a.text(1.03, .5, f'{s1} ({len(x)} points)', color=c, transform=a.transAxes, va='bottom', fontweight='bold'); a.text(1.03, .44, s2, transform=a.transAxes, va='top'); a.set_yticks([-1, 0, 1]); a.grid(alpha=.2)
axs[-1].set_xlabel('$x$'); save(fig, 'split_roles.png')

# ---------- loop
fig, ax = canvas(7, 2.5, 10, 3.6); B = [((.1, 2.35), '1. training batch\n$(x,\\ y)$', '#dfe9fb', C1), ((3.1, 2.35), '2. prediction\nwith current weights', '#fff0dc', C4), ((6.6, 2.35), '3. loss (MSE)\none number', '#fde0e0', C2), ((6.6, .75), '4. gradients\nGradientTape', '#fde0e0', C2), ((3.1, .75), '5. update\nnew weights', '#fff0dc', C4), ((.1, .75), 'end of epoch:\nvalidation, no update', '#e0f4e6', C3)]
W = [2.3, 2.7, 2.6, 2.6, 2.7, 2.3]
for ((x, y), s, fc, ec), w in zip(B, W): box(ax, x, y, w, .95, s, fc, ec)
go(ax, (2.45, 2.82), (3.05, 2.82)); go(ax, (5.85, 2.82), (6.55, 2.82)); go(ax, (7.9, 2.3), (7.9, 1.75)); go(ax, (6.55, 1.22), (5.85, 1.22)); go(ax, (4.45, 1.75), (4.45, 2.3)); go(ax, (3.05, 1.22), (2.45, 1.22)); ax.text(4.6, 2.02, 'repeat', va='center', color=GREY)
ax.text(5, .18, 'Steps 1–5 are one update. One epoch repeats them until every training point was used once.', ha='center'); save(fig, 'training_loop.png')

# ---------- activations
fig, axs = plt.subplots(1, 4, figsize=(7, 1.85), layout='constrained'); z = np.linspace(-4, 4, 400)
for a, (s, y, c) in zip(axs, (('tanh', np.tanh(z), C1), ('ReLU', np.maximum(z, 0), C2), ('sigmoid', 1 / (1 + np.exp(-z)), C3), ('linear', z, C4))): a.axhline(0, color='#c3c8cf', lw=.8); a.axvline(0, color='#c3c8cf', lw=.8); a.plot(z, y, color=c, lw=2.2); a.set_title(s); a.set(xlabel='$z$', ylim=(-1.5, 3) if s in ('ReLU', 'linear') else (-1.3, 1.3), xticks=[-4, 0, 4])
save(fig, 'activations.png')

# ---------- measured loss
fig, ax = plt.subplots(figsize=(7, 2.7), layout='constrained'); n = np.arange(1, len(D['online']) + 1)
ax.semilogy(n, D['online'], ':', color=C4, lw=1.2, label='training, averaged while the weights change (Keras)'); ax.semilogy(n, D['train'], color=C1, lw=1.3, label='training, at the end of the epoch'); ax.semilogy(n, D['val'], color=C3, lw=1.3, label='validation, at the end of the epoch')
b = int(np.argmin(D['val'])); ax.plot(b + 1, D['val'][b], 'o', ms=7, mfc='none', mec=C2, mew=1.6, label=f'lowest validation loss (epoch {b + 1})'); ax.set(xlabel='epoch', ylabel='MSE', xlim=(0, len(n) + 3)); ax.grid(alpha=.25); ax.legend(loc='upper right'); save(fig, 'loss_measured.png')

# ---------- channel
fig, ax = plt.subplots(figsize=(4.6, 2.6), layout='constrained'); y = np.linspace(-1, 1, 200); ax.axhspan(1, 1.12, color='#c9ced6'); ax.axhspan(-1.12, -1, color='#c9ced6')
ax.plot(1 - y ** 2, y, color=C1, lw=2, label='$u=1-y^2$'); ax.plot(1 - y ** 2 + .3 * y, y, '--', color=C2, lw=2, label='$u=1-y^2+0.3y$'); ax.plot([0, 0], [-1, 1], 'o', color=C1, ms=6); ax.plot([-.3, .3], [-1, 1], 'o', color=C2, ms=6)
ax.set(xlabel='velocity $u$', ylabel='$y$', ylim=(-1.12, 1.12)); ax.grid(alpha=.25); ax.legend(loc='center left'); ax.text(.62, -1.06, 'wall', ha='center', va='center', fontsize=9); ax.text(.62, 1.06, 'wall', ha='center', va='center', fontsize=9); save(fig, 'channel_boundary.png')

# ---------- cnn
fig, ax = canvas(7, 1.9, 10, 2.7)
for x, s1, s2, fc, ec in ((.05, 'input', '(4, 32, 32, 1)', '#dfe9fb', C1), (2.75, 'Conv2D(16)', '(4, 32, 32, 16)', '#fff0dc', C4), (5.45, 'Conv2D(16)', '(4, 32, 32, 16)', '#fff0dc', C4), (8.0, 'Conv2D(1)', '(4, 32, 32, 1)', '#fde0e0', C2)): box(ax, x, 1.05, 1.95, 1.05, s1 + '\n' + s2, fc, ec)
for p, q, s in ((2.05, 2.7, '160'), (4.75, 5.4, '2320'), (7.45, 7.95, '145')): go(ax, (p, 1.57), (q, 1.57)); ax.text((p + q) / 2, 1.75, s, ha='center', color=C1)
ax.text(5, .55, 'The grid stays 32 × 32. Blue: adjustable numbers of each layer, 160 + 2320 + 145 = 2625.', ha='center'); ax.text(5, .12, 'The inputs are random and the network is untrained: this checks shapes only.', ha='center'); save(fig, 'cnn_shapes.png')
print('figures ok')
