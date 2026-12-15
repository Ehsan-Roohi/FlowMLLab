#!/usr/bin/env python3
"""Draw the Week-7 FNO/PINO evidence figures from already-reduced results.

Inputs (all in ``results/cylinder_pino/``): ``pino_metrics.json``,
``rollout_frame_errors.csv`` and ``figure_fields.npz``.  White background, line
and contour plots only, PNG plus vector PDF.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = 12.0
DT = 25 * 0.05 / D
STYLE = {
    "FNO": dict(color="#4477AA", label="FNO (data only)"),
    "PINO": dict(color="#CC3311", label="PINO (data + NS residual)"),
    "CNN:recursive": dict(color="#228833", ls="--", label="one-step CNN, fed back"),
    "decoder:phase_stable": dict(color="#AA3377", ls="-.", label="phase-stable decoder"),
    "persistence": dict(color="0.55", ls=":", label="persistence"),
}
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


SELECTED = "pino_l0.003"    # default; main() reads the validation-only choice from selection.json


def kind(model: str) -> str:
    return model.split(":")[0] if model.split(":")[0] in ("FNO", "PINO") else model


def keep(model: str) -> bool:
    """FNO seeds, the selected-lambda PINO seeds and the baselines."""
    return not model.startswith("PINO:") or model.split(":")[1].rsplit("_s", 1)[0] == SELECTED


def error_panels(df: pd.DataFrame, protocol: str, cases, out: Path, name: str, metric="vorticity_relative_l2"):
    fig, axes = plt.subplots(1, len(cases), figsize=(3.6 * len(cases), 3.9), layout="constrained", sharey=True)
    for ax, re in zip(np.atleast_1d(axes), cases):
        sub = df[(df.reynolds == re) & (df.protocol == protocol) & df.model.map(keep)].copy()
        sub["kind"] = sub.model.map(kind)
        t = None
        for k, style in STYLE.items():
            part = sub[sub.kind == k]
            if part.empty:
                continue
            table = part.pivot_table(index="frame", columns="model", values=metric)
            t = table.index.values * DT
            y = 100 * table.values
            ax.plot(t, y.mean(1), lw=1.6, **style)
            if y.shape[1] > 1:
                ax.fill_between(t, y.min(1), y.max(1), color=style["color"], alpha=0.18, lw=0)
        ax.axhline(15, color="k", lw=0.8, ls=(0, (4, 3)), label="15 % Week-7 gate")
        ax.set_yscale("log")
        ax.set(xlabel=r"forecast time $tU/D$", xlim=(0, t[-1] if t is not None else 1), ylim=(0.1, 300))
        ax.text(0.97, 0.04, f"Re = {re}", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")
    np.atleast_1d(axes)[0].set_ylabel("vorticity relative L2 error (%)")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    labels = [l + " (leaves the axis: diverges)" if l.startswith("one-step CNN") else l for l in labels]
    labels = [l + ", mean and seed range" if l.startswith(("FNO", "PINO")) else l for l in labels]
    fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="outside lower center", ncol=3)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=180)
    plt.close(fig)


def onset_probe(fields, out: Path):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), layout="constrained", sharex=True)
    for ax, re in zip(axes, (95, 160)):
        keys = [k for k in fields.files if k.startswith(f"re{re}_onset__probe__")]
        truth = fields[f"re{re}_onset__probe__truth"]
        t = (np.arange(len(truth)) + 1) * DT
        ax.plot(t, truth, color="k", lw=2.2, label="LBM")
        for k in keys:
            model = k.split("__probe__")[1].replace("__", ":")
            kd = kind(model)
            if kd in ("FNO", "PINO") and model.endswith("s0") and keep(model):
                ax.plot(t, fields[k], lw=1.2, **{**STYLE[kd], "label": STYLE[kd]["label"] + " (seed 0)"})
            elif kd == "CNN:recursive":
                y = fields[k].astype(float).copy()
                gone = np.flatnonzero(np.abs(y) > 1.0)
                if gone.size:
                    y[gone[0]:] = np.nan                     # diverged: stop drawing
                ax.plot(t, y, lw=1.0, **{**STYLE[kd], "label": STYLE[kd]["label"] + " (until it leaves the axis)"})
        ax.set(ylabel=r"probe $v/U$ at $x=4D$", ylim=(-1.0, 1.0))
        ax.text(0.01, 0.95, f"Re = {re}", transform=ax.transAxes, va="top", fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8.5, loc="outside lower center", ncol=4)
    axes[1].set_xlabel(r"forecast time $tU/D$ from the nearly steady seed")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"pino_onset_probe.{ext}", dpi=180)
    plt.close(fig)


def contours(fields, out: Path, re=95, proto="limit_cycle"):
    solid = fields["solid"].astype(bool)
    ny, nx = solid.shape
    keys = {"LBM": f"re{re}_{proto}__truth"}
    for k in fields.files:
        if k.startswith(f"re{re}_{proto}__") and "__probe__" not in k:
            model = k.split(f"re{re}_{proto}__")[1].replace("__", ":")
            if model == "FNO:fno_s0" or model == f"PINO:{SELECTED}_s0":
                keys[kind(model)] = k
    def om(s):
        return D * (np.gradient(s[:, 1], axis=-1) - np.gradient(s[:, 0], axis=-2))
    truth = om(fields[keys["LBM"]])
    lim = np.percentile(np.abs(truth[:, ~solid]), 99.5)
    names = [n for n in ("LBM", "FNO", "PINO") if n in keys]
    fig, axes = plt.subplots(2, len(names) + 2, figsize=(3.3 * (len(names) + 2), 3.2), constrained_layout=True)
    extent = [0, nx / D, 0, ny / D]
    for row, frame_label in enumerate(("60", "277")):
        for col, n in enumerate(names):
            w = om(fields[keys[n]])[row]
            w[solid] = np.nan
            im = axes[row, col].imshow(w, origin="lower", extent=extent, cmap="RdBu_r", vmin=-lim, vmax=lim)
        for col, n in enumerate(("FNO", "PINO")):
            if n not in keys:
                continue
            e = np.abs(om(fields[keys[n]])[row] - truth[row])
            e[solid] = np.nan
            ime = axes[row, len(names) + col].imshow(e, origin="lower", extent=extent, cmap="magma_r",
                                                     vmin=0, vmax=0.5 * lim)
        for col, title in enumerate(names + ["|FNO - LBM|", "|PINO - LBM|"]):
            ax = axes[row, col]
            ax.add_patch(Circle((60 / D, 47.5 / D), 0.5, fc="white", ec="black", lw=0.6))
            ax.set(xlim=(3.5, 20), ylim=(0.7, 7.3))
            ax.set_aspect("equal")
            if row == 0:
                ax.set_title(title, fontsize=10)
            if col == 0:
                ax.set_ylabel(f"frame {frame_label}\ny/D")
            if row == 1:
                ax.set_xlabel("x/D")
    fig.colorbar(im, ax=axes[:, :len(names)], shrink=0.8, label=r"$\omega D/U$")
    fig.colorbar(ime, ax=axes[:, len(names):], shrink=0.8, label=r"$|\Delta\omega| D/U$")
    for ext in ("png", "pdf"):
        fig.savefig(out / f"pino_re{re:03d}_vorticity.{ext}", dpi=180)
    plt.close(fig)


def strouhal(metrics, out: Path):
    fig, ax = plt.subplots(figsize=(5.2, 3.8), constrained_layout=True)
    res = sorted(int(r) for r in metrics["cases"])
    ax.plot(res, [metrics["cases"][str(r)]["limit_cycle"]["persistence"]["probe_strouhal_lbm"] for r in res],
            "k-o", lw=1.6, label="LBM")
    # the fed-back CNN diverges, so its probe spectrum has no shedding peak and is not shown
    for k, marker in (("FNO", "s"), ("PINO", "^"), ("decoder:phase_stable", "v")):
        xs, ys = [], []
        for r in res:
            for model, row in metrics["cases"][str(r)]["limit_cycle"].items():
                if kind(model) == k and keep(model) and row.get("finite") and np.isfinite(row.get("probe_strouhal_model", np.nan)):
                    xs.append(r + {"FNO": -0.8, "PINO": 0.8}.get(k, 0)); ys.append(row["probe_strouhal_model"])
        if xs:
            ax.plot(xs, ys, marker, ls="none", mfc="none", color=STYLE[k]["color"], label=STYLE[k]["label"])
    ax.axvspan(145, 165, color="0.92", lw=0)          # beyond the largest training Re (140)
    ax.text(155, ax.get_ylim()[0], "extrapolation", ha="center", va="bottom", fontsize=8)
    ax.set(xlabel="Reynolds number", ylabel="Strouhal number (probe spectrum)")
    ax.legend(frameon=False, fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"pino_strouhal.{ext}", dpi=180)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results/cylinder_pino")
    ap.add_argument("--pino", default=None, help="run prefix of the selected PINO (default: selection.json)")
    args = ap.parse_args()
    sel = args.results / "selection.json"
    globals()["SELECTED"] = args.pino or (json.loads(sel.read_text())["selected"] if sel.exists() else SELECTED)
    out = args.results
    metrics = json.loads((out / "pino_metrics.json").read_text())
    df = pd.read_csv(out / "rollout_frame_errors.csv")
    fields = np.load(out / "figure_fields.npz")
    error_panels(df, "limit_cycle", (95, 105, 150, 160), out, "pino_limit_cycle_errors")
    error_panels(df, "onset", (95, 105, 150, 160), out, "pino_onset_errors")
    onset_probe(fields, out)
    contours(fields, out)
    strouhal(metrics, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
