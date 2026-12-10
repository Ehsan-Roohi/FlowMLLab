#!/usr/bin/env python3
"""Plot-only redraw of the Week 1.1 acceptance summary figure.

Reads the retained acceptance record (verification sweep and gate results) and the
fixed Re=100 cavity field; recomputes nothing except the plotted vorticity, which is
the same second-order diagnostic the builder plots. It does not rewrite the record,
the notebook or the lecture PDF (see qa/build_week01_1_materials.py for those).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results" / "week01_1_scientific_software"


def main() -> None:
    from flowmllab.scientific_software import differential_diagnostics, load_cavity_case

    record = json.loads((RESULTS / "acceptance_record.json").read_text(encoding="utf-8"))
    verification = record["verification"]
    case, _ = load_cavity_case(ROOT, float(record["cavity"]["reynolds"]))
    diagnostic = differential_diagnostics(case["x"], case["y"], case["u"], case["v"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 13,
                         "axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11,
                         "legend.fontsize": 12})
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.6, 5.0), layout="constrained",
                                   gridspec_kw={"width_ratios": (1.05, 1.0)})

    x, y = np.asarray(case["x"]), np.asarray(case["y"])
    w = diagnostic.vorticity
    limit = float(np.percentile(np.abs(w), 98.5))
    levels = np.linspace(-limit, limit, 65)
    contour = ax0.contourf(x, y, w, levels=levels, cmap="RdBu_r",
                           norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit), extend="both")
    ax0.streamplot(x, y, case["u"], case["v"], color="#17233b", density=0.65, linewidth=0.5)
    ax0.set(aspect="equal", xlim=(0, 1), ylim=(0, 1), xlabel="$x/L$", ylabel="$y/L$",
            xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6))
    ax0.set_title(f"(a) Cavity vorticity, Re = {record['cavity']['reynolds']:g}")
    bar = fig.colorbar(contour, ax=ax0, shrink=0.92, pad=0.02)
    bar.set_ticks([t for t in MaxNLocator(6, symmetric=True, steps=[1, 2, 5, 10]).tick_values(-limit, limit)
                   if abs(t) <= limit])
    bar.set_label(r"$\omega_z L/U$")

    rows = verification["rows"]
    h = np.asarray([row["h"] for row in rows])
    error = np.asarray([row["vorticity_relative_l2"] for row in rows])
    reference = error[-1] * (h / h[-1]) ** 2
    ax1.loglog(h, error, "o-", color="#1261a0", lw=2.2, ms=7, label="Measured")
    ax1.loglog(h, reference, "--", color="#c3282d", lw=1.8, label=r"$O(h^2)$ reference")
    ax1.invert_xaxis()
    ax1.xaxis.set_major_locator(NullLocator())
    ax1.xaxis.set_minor_locator(NullLocator())
    ax1.set_xticks(h, [f"1/{round(1 / value):d}" for value in h])
    top = ax1.secondary_xaxis("top")
    top.set_xticks(h, [f"{row['points']}" for row in rows])
    top.xaxis.set_minor_locator(NullLocator())
    top.set_xlabel("Grid points per side")
    ax1.grid(True, which="major", alpha=0.25)
    ax1.set_xlabel("Grid spacing $h/L$")
    ax1.set_ylabel("Relative $L_2$ vorticity error")
    ax1.set_title("(b) Manufactured-solution convergence")
    ax1.legend(frameon=False, loc="lower left")

    path = RESULTS / "week01_1_acceptance_summary.png"
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)
    print(path.relative_to(ROOT))
    print(f"caption: observed order p = {verification['observed_order']:.3f}; decision = "
          f"{record['decision']}; gates = {record['gates']}")


if __name__ == "__main__":
    main()
