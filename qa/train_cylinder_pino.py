#!/usr/bin/env python3
"""Train one autoregressive FNO (``--lam 0``) or PINO (``--lam > 0``) on the dense
Week-7 LBM trajectories.

Protocol:

* development cases ``Re = 60, 80, 90, 110, 120, 140`` (the Week-7 CNN set);
* checkpoint selection only on ``Re = 100``: the mean of the 277-step vorticity
  error from a limit-cycle seed and of the start-up (onset) rollout error;
* ``Re = 95, 105`` (interpolation) and ``150, 160`` (extrapolation) are never
  loaded here.

The model step is ``--stride`` LBM steps (25 by default, ``dt U/D = 0.104``, the
v1 snapshot spacing).  Because the dense data keep every 5th LBM step, every
dense frame can start a training window: five times more distinct windows than
v1, including the start-up and growth of the instability.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flowmllab.cylinder_pino import (  # noqa: E402
    FNO2d, FNOConfig, Normalizer, bdf_dt, ns_residual, parameter_count,
    residual_mask, rollout, static_channels,
)

DEVELOPMENT = (60, 80, 90, 110, 120, 140)
VALIDATION = 100
HISTORY = 4
H_GRID = 1.0 / 12.0
D = 12.0
SATURATED_STEP = 15000
SATURATED_FRAMES = 277


def load_case(root: Path, re: int) -> dict:
    with np.load(root / f"cylinder_dense_re{re:03d}.npz", allow_pickle=False) as d:
        return {k: d[k] for k in ("u", "v", "p", "solid", "x", "y", "snapshot_step", "reynolds")}


def omega(states: np.ndarray) -> np.ndarray:
    """Vorticity omega D/U of (T, 3, ny, nx) states, identical to the phase-decoder metric."""
    return D * (np.gradient(states[:, 1], axis=2) - np.gradient(states[:, 0], axis=1))


def vort_error(truth: np.ndarray, pred: np.ndarray, fluid: np.ndarray) -> float:
    a, b = omega(truth)[:, fluid], omega(pred)[:, fluid]
    return float(np.linalg.norm(b - a) / np.linalg.norm(a))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stride", type=int, default=25)
    ap.add_argument("--iterations", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--unroll-max", type=int, default=6)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--modes-y", type=int, default=16)
    ap.add_argument("--modes-x", type=int, default=24)
    ap.add_argument("--train-start-step", type=int, default=1000)
    ap.add_argument("--onset-seed-step", type=int, required=True)
    ap.add_argument("--onset-frames", type=int, required=True)
    ap.add_argument("--eval-every", type=int, default=2000)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    jump = args.stride // 5
    dt = bdf_dt(args.stride)

    cases = {re: load_case(args.dense, re) for re in DEVELOPMENT}
    val = load_case(args.dense, VALIDATION)
    solid = cases[DEVELOPMENT[0]]["solid"].astype(bool)
    fluid = ~solid
    stacked = np.concatenate([np.stack((c["u"], c["v"], c["p"]), 1)[c["snapshot_step"] >= args.train_start_step]
                              for c in cases.values()])
    mean = stacked.mean(axis=(0, 2, 3), where=np.broadcast_to(fluid, stacked.shape[2:])[None, None])
    std = stacked.std(axis=(0, 2, 3), where=np.broadcast_to(fluid, stacked.shape[2:])[None, None])
    del stacked
    re_arr = np.asarray(DEVELOPMENT, float)
    norm = Normalizer(tuple(map(float, mean)), tuple(map(float, std)), float(re_arr.mean()), float(re_arr.std()))

    # Encoded trajectories on the device and window index table.
    traj, statics, res = [], [], []
    for ci, (re, c) in enumerate(cases.items()):
        keep = c["snapshot_step"] >= args.train_start_step
        s = torch.as_tensor(np.stack((c["u"], c["v"], c["p"]), 1)[keep], device=dev)
        traj.append(norm.encode(s))
        statics.append(torch.as_tensor(static_channels(solid, c["x"], c["y"], re, norm), device=dev))
        res.append(float(re))
    margin_back = jump * (HISTORY - 1)
    margin_fwd = jump * (args.unroll_max + 1)
    windows = [(ci, n) for ci, t in enumerate(traj) for n in range(margin_back, t.shape[0] - margin_fwd)]
    windows = np.asarray(windows)
    rmask = torch.as_tensor(residual_mask(solid), device=dev)
    fluid_t = torch.as_tensor(fluid, device=dev)
    mean_t = torch.tensor(norm.mean, device=dev).view(1, 1, 3, 1, 1)
    std_t = torch.tensor(norm.std, device=dev).view(1, 1, 3, 1, 1)

    def history_at(ci: np.ndarray, n: np.ndarray) -> torch.Tensor:
        return torch.stack([torch.stack([traj[c][k - jump * (HISTORY - 1 - j)] for j in range(HISTORY)])
                            for c, k in zip(ci, n)])

    # Fixed physics-loss scale: mean square reference residual per equation.
    with torch.no_grad():
        pick = windows[rng.choice(len(windows), size=256, replace=False)]
        hist = history_at(pick[:, 0], pick[:, 1])
        tgt = torch.stack([traj[c][k + jump] for c, k in pick])
        seq = torch.cat((hist, tgt[:, None]), 1) * std_t + mean_t
        re_t = torch.tensor([res[c] for c in pick[:, 0]], device=dev)
        rr = ns_residual(seq.double(), re_t.double(), dt=dt, h=H_GRID, order=args.order)
        pde_scale = (rr ** 2)[:, :, rmask].mean(dim=(0, 2)).float()

    model = FNO2d(FNOConfig(HISTORY, args.width, 4, args.modes_y, args.modes_x)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.iterations,
                                                pct_start=0.05, anneal_strategy="cos")

    # Validation data (Re = 100 only).
    vsteps = val["snapshot_step"]
    vstates = np.stack((val["u"], val["v"], val["p"]), 1)
    vstatic = static_channels(solid, val["x"], val["y"], VALIDATION, norm)

    def seq_from(step0: int, frames: int) -> np.ndarray:
        i0 = int(np.searchsorted(vsteps, step0))
        return vstates[i0: i0 + jump * frames: jump][:frames]

    sat_ref = seq_from(SATURATED_STEP, HISTORY + SATURATED_FRAMES)
    on_ref = seq_from(args.onset_seed_step, HISTORY + args.onset_frames)

    def validate() -> dict:
        out = {}
        for name, ref, steps in (("saturated", sat_ref, SATURATED_FRAMES), ("onset", on_ref, args.onset_frames)):
            pred = rollout(model, ref[:HISTORY], vstatic, norm, steps, device=dev)
            if not np.isfinite(pred).all():
                out[name] = math.inf
                continue
            out[name] = vort_error(ref[HISTORY:], pred, fluid)
        out["score"] = 0.5 * (out["saturated"] + out["onset"])
        model.train()
        return out

    log, best = [], (math.inf, None)
    started = time.time()
    model.train()
    for it in range(1, args.iterations + 1):
        frac = it / args.iterations
        k_now = 0 if frac < 0.15 else min(args.unroll_max, int(math.ceil((frac - 0.15) / 0.45 * args.unroll_max)))
        k = int(rng.integers(0, k_now + 1))
        pick = windows[rng.integers(0, len(windows), size=args.batch)]
        hist = history_at(pick[:, 0], pick[:, 1])
        st = torch.stack([statics[c] for c in pick[:, 0]])
        with torch.no_grad():
            for _ in range(k):                     # pushforward: own predictions, no gradient
                hist = torch.cat((hist[:, 1:], model(hist, st)[:, None]), 1)
        target = torch.stack([traj[c][n + jump * (k + 1)] for c, n in pick])
        pred = model(hist, st)
        err = (pred - target) ** 2
        loss_data = err[..., fluid_t].mean()
        loss = loss_data
        loss_pde = torch.zeros((), device=dev)
        if args.lam > 0:
            phys_hist = hist[:, -args.order:] * std_t + mean_t
            re_t = torch.tensor([res[c] for c in pick[:, 0]], device=dev)
            r_hat = ns_residual(torch.cat((phys_hist, (pred * std_t[:, 0] + mean_t[:, 0])[:, None]), 1),
                                re_t, dt=dt, h=H_GRID, order=args.order)
            with torch.no_grad():
                r_ref = ns_residual(torch.cat((phys_hist, (target * std_t[:, 0] + mean_t[:, 0])[:, None]), 1),
                                    re_t, dt=dt, h=H_GRID, order=args.order)
            loss_pde = (((r_hat - r_ref) ** 2)[:, :, rmask].mean(dim=(0, 2)) / pde_scale).mean()
            loss = loss + args.lam * loss_pde
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 200 == 0:
            row = {"iteration": it, "unroll_max": k_now, "loss_data": float(loss_data),
                   "loss_pde": float(loss_pde), "seconds": time.time() - started}
            if it % args.eval_every == 0 or it == args.iterations:
                row.update({f"val_{a}": b for a, b in validate().items()})
                if row["val_score"] < best[0]:
                    best = (row["val_score"], it)
                    torch.save(model.state_dict(), args.output / "model.pt")
            log.append(row)
            print(json.dumps(row), flush=True)

    meta = {
        "protocol": {"development_reynolds": list(DEVELOPMENT), "validation_reynolds": VALIDATION,
                     "history": HISTORY, "stride_lbm_steps": args.stride, "dt_star": dt,
                     "selection": "mean Re=100 vorticity error of the 277-step limit-cycle rollout "
                                  "and of the start-up rollout",
                     "onset_seed_step": args.onset_seed_step, "onset_frames": args.onset_frames,
                     "train_start_step": args.train_start_step, "training_windows": int(len(windows))},
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "normalizer": norm.as_dict(), "pde_scale": pde_scale.cpu().tolist(),
        "parameters": parameter_count(model), "best_iteration": best[1], "best_score": best[0],
        "seconds": time.time() - started, "device": torch.cuda.get_device_name() if dev == "cuda" else "cpu",
        "config": vars(model.config), "log": log,
    }
    (args.output / "training.json").write_text(json.dumps(meta, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
