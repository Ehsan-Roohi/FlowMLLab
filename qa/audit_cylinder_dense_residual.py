#!/usr/bin/env python3
"""Audit the dense LBM trajectories before any PINO training.

1. Identity: every 5th dense frame from LBM step 15000 must equal the published
   ``cylinder-cfd-v1`` snapshots (same solver, seed and settings).
2. Meaning of the Navier--Stokes residual on LBM labels: the RMS of the discrete
   incompressible residual of the *reference* fields, per equation, for model
   strides of 5, 10, 25 and 50 LBM steps and BDF orders 1--4, normalized by
   the RMS of the convective acceleration (momentum) or of ``|du/dx|+|dv/dy|``
   (continuity).
3. Shedding onset: the cross-stream velocity at a wake probe, its envelope and
   the step at which it reaches 10% of its saturated amplitude.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flowmllab.cylinder_pino import BDF, _ddx, _ddy, bdf_dt, ns_residual, residual_mask  # noqa: E402

H = 1.0 / 12.0
PROBE = (48, 108)          # (y, x) index, 4D downstream of the cylinder centre
SATURATED_STEP = 15000


def load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def residual_table(case: dict, strides=(5, 10, 25, 50), frames: int = 24) -> dict:
    steps = case["snapshot_step"]
    start = int(np.searchsorted(steps, SATURATED_STEP))
    mask = torch.as_tensor(residual_mask(case["solid"]))
    re = torch.tensor([float(case["reynolds"])])
    out = {}
    for stride in strides:
        jump = stride // 5
        dt = bdf_dt(stride)
        for order in BDF:
            sums = np.zeros(3)
            scale = np.zeros(3)
            for i in range(frames):
                n = start + 4 * jump + i * 7          # spread over several phases
                idx = [n - jump * j for j in range(order, -1, -1)]
                s = torch.as_tensor(np.stack([np.stack((case["u"][k], case["v"][k], case["p"][k]))
                                              for k in idx]))[None].double()
                r = ns_residual(s, re.double(), dt=dt, h=H, order=order)[0]
                u, v = s[0, -1, 0], s[0, -1, 1]
                conv_x = u * _ddx(u, H) + v * _ddy(u, H)
                conv_y = u * _ddx(v, H) + v * _ddy(v, H)
                div_scale = _ddx(u, H).abs() + _ddy(v, H).abs()
                for e, ref in enumerate((div_scale, conv_x, conv_y)):
                    sums[e] += float((r[e][mask] ** 2).mean())
                    scale[e] += float((ref[mask] ** 2).mean())
            rel = np.sqrt(sums / scale)
            out[f"stride{stride}_bdf{order}"] = {
                "continuity": rel[0], "momentum_x": rel[1], "momentum_y": rel[2],
                "dt_star": dt,
            }
    return out


def onset(case: dict) -> dict:
    steps = case["snapshot_step"].astype(float)
    sig = case["v"][:, PROBE[0], PROBE[1]].astype(float)
    sat = np.abs(sig[steps >= SATURATED_STEP]).max()
    window = 300                                     # 1500 LBM steps ~ 1.2 shedding periods
    env = np.array([np.abs(sig[max(0, i - window):i + 1]).max() for i in range(len(sig))])
    hit = np.flatnonzero(env >= 0.1 * sat)
    hit90 = np.flatnonzero(env >= 0.9 * sat)
    return {"saturated_probe_amplitude": float(sat),
            "onset10_step": int(steps[hit[0]]) if hit.size else None,
            "saturation90_step": int(steps[hit90[0]]) if hit90.size else None}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", type=Path, required=True)
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"identity_vs_v1": {}, "residual": {}, "onset": {}}
    series = {}
    for path in sorted(args.dense.glob("cylinder_dense_re*.npz")):
        case = load(path)
        re = int(round(float(case["reynolds"])))
        v1_path = args.v1 / f"cylinder_cfd_re{re:03d}.npz"
        if v1_path.exists():
            v1 = load(v1_path)
            pick = (case["snapshot_step"] >= SATURATED_STEP) & ((case["snapshot_step"] - SATURATED_STEP) % 25 == 0)
            diff = max(float(np.abs(case[k][pick] - v1[k]).max()) for k in ("u", "v", "p"))
            report["identity_vs_v1"][re] = {"frames": int(pick.sum()), "v1_frames": int(v1["u"].shape[0]),
                                           "max_abs_difference": diff}
        report["residual"][re] = residual_table(case)
        report["onset"][re] = onset(case)
        series[re] = (case["snapshot_step"] * 0.05 / 12.0, case["v"][:, PROBE[0], PROBE[1]])
        print(re, json.dumps(report["onset"][re]), flush=True)
    (args.output / "dense_residual_audit.json").write_text(json.dumps(report, indent=2) + "\n")

    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    ref = report["residual"].get(100) or next(iter(report["residual"].values()))
    strides = (5, 10, 25, 50)
    colors = ["#4477AA", "#228833", "#CCBB44", "#AA3377"]
    for ax, eq, label in ((axes[0], "momentum_x", "x-momentum"), (axes[1], "momentum_y", "y-momentum")):
        for order, color in zip(BDF, colors):
            ax.plot([bdf_dt(s) for s in strides], [100 * ref[f"stride{s}_bdf{order}"][eq] for s in strides],
                    "o-", color=color, label=f"BDF{order}")
        ax.axvline(bdf_dt(25), color="0.5", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_xticks([bdf_dt(s) for s in strides])
        ax.set_xticklabels([f"{bdf_dt(s):.3f}" for s in strides])
        ax.minorticks_off()
        ax.set(xlabel=r"model time step $\Delta t\,U/D$ (5, 10, 25, 50 LBM steps)",
               ylabel=f"LBM-label {label} residual (% of convective term)")
        ax.legend(frameon=False)
    for re, (t, s) in sorted(series.items()):
        if re in (95, 105, 150, 160):
            axes[2].plot(t, s, lw=0.8, label=f"Re = {re}")
    axes[2].axvline(SATURATED_STEP * 0.05 / 12.0, color="k", ls="--", lw=0.8)
    axes[2].set(xlabel=r"$tU/D$", ylabel=r"probe $v/U$ at $x=4D$ behind cylinder")
    axes[2].legend(frameon=False, fontsize=8)
    fig.savefig(args.output / "dense_residual_audit.png", dpi=170)
    fig.savefig(args.output / "dense_residual_audit.pdf")
    print(json.dumps(report["identity_vs_v1"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
