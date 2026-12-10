"""Render the Week-2 notebook's synthetic response, not a DSMC result."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    log_kn = np.linspace(-4, 1.5, 600)
    kn = 10**log_kn
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'xtick.labelsize': 11, 'ytick.labelsize': 11})
    fig, ax = plt.subplots(figsize=(9.6, 4.6), layout='constrained')
    bounds = [(-4, -3, 'Continuum'), (-3, -1, 'Slip'), (-1, 1, 'Transition'), (1, 1.5, 'Free\nmolecular')]
    for i, (a, b, label) in enumerate(bounds):
        ax.axvspan(a, b, color=('#edf2f7', '#dceaf5')[i % 2], zorder=0)
        ax.text((a+b)/2, 1.02, label, ha='center', transform=ax.get_xaxis_transform(), fontsize=12, va='bottom')
    for alpha in (.6, .8, 1.):
        # Same noise-free synthetic_Q equation as the Week-2 laboratory.
        q = (1-1/3) * (1+1.25*((2-alpha)/alpha)*(kn/(1+kn))) * (1+.10*np.tanh(log_kn+1))
        ax.plot(log_kn, q, lw=2.5, color=plt.cm.viridis(0.8*(alpha-.6)/.4), label=fr'$\alpha={alpha}$')
    ax.set_xlim(-4, 1.5)
    ax.set_xlabel(r'$\log_{10}(Kn)$', fontsize=13)
    ax.set_ylabel(r'Synthetic $Q^*$', fontsize=13)
    ax.legend(title='Accommodation', frameon=False, fontsize=12, title_fontsize=12)
    ax.spines[['top', 'right']].set_visible(False)
    # Caption (README): notebook teaching equation at pressure ratio 3 and temperature ratio 1; synthetic data, not CFD/DSMC.
    output = root/'assets/week02_synthetic_response.png'
    fig.savefig(output, dpi=240)
    plt.close(fig)
    print(output)


if __name__ == '__main__':
    main()
