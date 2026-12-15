#!/usr/bin/env python3
"""Evaluate frozen FNO/PINO checkpoints against the Week-7 baselines.

Run after the checkpoints and the physics weight were selected on Re = 100.  Two protocols:

* ``limit_cycle``: seed = four LBM frames at steps 15000, 15025, 15050, 15075
  (identical to v1 frames 0--3), 277 autonomous future frames (identical to v1
  frames 4--280).  This is the protocol of the phase-stable decoder (4.281% at
  Re = 95); the metric code is the same.
* ``onset``: seed = four frames of the nearly steady wake before visible
  shedding, then an autonomous rollout through the growth and saturation of the
  instability.  This follows the Artemyev preprint's idea of seeding before
  onset; its seed (the first snapshots after start-up) and length (60 steps)
  differ.

Baselines: the frozen one-step multi-scale CNN fed back recursively (both
protocols, same seed), the phase-stable decoder (limit cycle, Re inside its
development range only) and persistence.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "qa"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from flowmllab.cylinder_pino import FNO2d, FNOConfig, Normalizer, probe_strouhal, rollout, static_channels  # noqa: E402

D = 12.0
HISTORY = 4
SAT_STEP = 15000
SAT_FRAMES = 277
DT = 25 * 0.05 / D
PROBE = (48, 108)
TESTS = {95: "interpolation", 100: "validation", 105: "interpolation", 150: "extrapolation", 160: "extrapolation"}


def omega(s: np.ndarray) -> np.ndarray:
    return D * (np.gradient(s[:, 1], axis=2) - np.gradient(s[:, 0], axis=1))


def frame_errors(truth: np.ndarray, pred: np.ndarray, fluid: np.ndarray) -> dict:
    a, b = omega(truth)[:, fluid], omega(pred)[:, fluid]
    out = {"vorticity": np.linalg.norm(b - a, axis=1) / np.linalg.norm(a, axis=1)}
    for i, name in enumerate("uvp"):
        x, y = truth[:, i][:, fluid], pred[:, i][:, fluid]
        out[name] = np.linalg.norm(y - x, axis=1) / np.linalg.norm(x, axis=1)
    return out


def summary(truth: np.ndarray, pred: np.ndarray, fluid: np.ndarray, with_st: bool) -> dict:
    if not np.isfinite(pred).all():
        return {"finite": False}
    fe = frame_errors(truth, pred, fluid)
    a, b = omega(truth)[:, fluid], omega(pred)[:, fluid]
    out = {"finite": True, "frames": int(len(truth)),
           "vorticity_global_relative_l2": float(np.linalg.norm(b - a) / np.linalg.norm(a)),
           "vorticity_max_frame_relative_l2": float(fe["vorticity"].max()),
           "vorticity_last_frame_relative_l2": float(fe["vorticity"][-1])}
    n60 = min(60, len(truth))
    out["vorticity_global_relative_l2_60"] = float(np.linalg.norm(b[:n60] - a[:n60]) / np.linalg.norm(a[:n60]))
    for c in "uvp":                                 # paper eq. (11), mean over the rollout
        out[f"{c}_mean_relative_l2_60"] = float(fe[c][:n60].mean())
        out[f"{c}_mean_relative_l2"] = float(fe[c].mean())
    if with_st:
        st_t = probe_strouhal(truth[:, 1, PROBE[0], PROBE[1]], DT)
        st_p = probe_strouhal(pred[:, 1, PROBE[0], PROBE[1]], DT)
        out.update({"probe_strouhal_lbm": st_t, "probe_strouhal_model": st_p,
                    "strouhal_relative_error": float(abs(st_p - st_t) / st_t)})
        out["passes_week7_gates"] = bool(out["vorticity_global_relative_l2"] < .15 and
                                         out["vorticity_max_frame_relative_l2"] < .15 and
                                         out["strouhal_relative_error"] < .02)
    return out


def load_dense(root: Path, re: int) -> dict:
    with np.load(root / f"cylinder_dense_re{re:03d}.npz", allow_pickle=False) as d:
        return {k: d[k] for k in ("u", "v", "p", "solid", "x", "y", "snapshot_step")}


def sequence(case: dict, step0: int, frames: int) -> np.ndarray:
    i0 = int(np.searchsorted(case["snapshot_step"], step0))
    s = np.stack((case["u"], case["v"], case["p"]), 1)[i0: i0 + 5 * frames: 5]
    assert len(s) == frames, "trajectory too short for the requested rollout"
    return s.astype(np.float32)


def load_operator(run: Path, dev: str):
    meta = json.loads((run / "training.json").read_text())
    model = FNO2d(FNOConfig(**meta["config"])).to(dev)
    model.load_state_dict(torch.load(run / "model.pt", map_location=dev))
    return model, Normalizer(**meta["normalizer"]), meta


def cnn_rollout(model, seed: np.ndarray, re: float, solid: np.ndarray, steps: int) -> np.ndarray:
    """Recursive rollout of the frozen Week-7 CNN (channels-last, (Re-100)/40 channel)."""
    hist = np.transpose(seed, (0, 2, 3, 1))[None]          # (1, H, ny, nx, 3)
    ny, nx = solid.shape
    extra = np.stack((np.full((ny, nx), (re - 100.0) / 40.0), (~solid).astype(float)), -1)[None].astype(np.float32)
    out = np.empty((steps,) + seed.shape[1:], np.float32)
    for k in range(steps):
        flow = np.concatenate([hist[:, j] for j in range(HISTORY)], -1)
        nxt = np.asarray(model.predict_on_batch(np.concatenate((flow, extra), -1)), np.float32)
        out[k] = np.transpose(nxt[0], (2, 0, 1))
        hist = np.concatenate((hist[:, 1:], nxt[:, None]), 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", type=Path, required=True)
    ap.add_argument("--v1", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="run directories (model.pt + training.json)")
    ap.add_argument("--cnn-weights", type=Path, default=ROOT / "results/cylinder_cnn/multiscale_cnn.weights.h5")
    ap.add_argument("--onset-seed-step", type=int, required=True)
    ap.add_argument("--onset-frames", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--figure-runs", nargs="*", default=None,
                    help="run names whose fields go into figure_fields.npz (default: all)")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    operators = []
    for run in args.runs:
        model, norm, meta = load_operator(run, dev)
        kind = "PINO" if meta["args"]["lam"] > 0 else "FNO"
        operators.append((run.name, kind, model, norm, meta))

    import tensorflow as tf  # noqa: F401  (baseline only)
    from flowmllab import cylinder_cnn
    cnn = cylinder_cnn.build_multiscale_predictor(filters=24)
    cnn.load_weights(args.cnn_weights)

    import run_cylinder_phase_stable as phase
    from flowmllab.cylinder_phase import fit_case
    v1 = {re: phase.load_case(args.v1, re) for re in (90, 110, 120, 140)}
    harmonics = json.loads((ROOT / "results/cylinder_phase/phase_stable_metrics.json").read_text())["selected_harmonics"]
    decoders = [fit_case(v1[re], reynolds=re, harmonics=harmonics) for re in (90, 110, 120, 140)]

    report = {"protocols": {"limit_cycle": {"seed_lbm_steps": [SAT_STEP + 25 * j for j in range(HISTORY)],
                                            "future_frames": SAT_FRAMES},
                            "onset": {"seed_first_lbm_step": args.onset_seed_step,
                                      "future_frames": args.onset_frames}},
              "dt_star": DT, "cases": {}}
    curves = []
    store = {}
    for re, role in TESTS.items():
        case = load_dense(args.dense, re)
        solid = case["solid"].astype(bool)
        fluid = ~solid
        report["cases"][re] = {"role": role, "limit_cycle": {}, "onset": {}}
        for proto, step0, frames in (("limit_cycle", SAT_STEP, SAT_FRAMES), ("onset", args.onset_seed_step, args.onset_frames)):
            ref = sequence(case, step0, HISTORY + frames)
            seed, truth = ref[:HISTORY], ref[HISTORY:]
            preds = {}
            for name, kind, model, norm, meta in operators:
                static = static_channels(solid, case["x"], case["y"], re, norm)
                preds[f"{kind}:{name}"] = rollout(model, seed, static, norm, frames, device=dev)
            preds["CNN:recursive"] = cnn_rollout(cnn, seed, float(re), solid, frames)
            preds["persistence"] = np.repeat(seed[-1:], frames, 0)
            if proto == "limit_cycle" and 90 <= re <= 140:
                v1case = phase.load_case(args.v1, re)
                _, pred_d, _ = phase.predict(decoders, v1case, re)
                pred_d = np.transpose(pred_d[HISTORY:], (0, 3, 1, 2))
                assert np.allclose(np.transpose(np.stack([v1case[k] for k in "uvp"], -1)[HISTORY:], (0, 3, 1, 2)), truth), \
                    "dense limit-cycle frames differ from v1"
                preds["decoder:phase_stable"] = pred_d
            for key, pred in preds.items():
                report["cases"][re][proto][key] = summary(truth, pred, fluid, with_st=(proto == "limit_cycle"))
                if np.isfinite(pred).all():
                    fe = frame_errors(truth, pred, fluid)
                    for i in range(frames):
                        curves.append({"reynolds": re, "protocol": proto, "model": key, "frame": i + 1,
                                       **{f"{m}_relative_l2": float(fe[m][i]) for m in fe}})
            if re in (95, 160):
                store[(re, proto)] = {"truth": truth, **{k: v for k, v in preds.items()
                                                         if args.figure_runs is None or ":" not in k
                                                         or k.startswith("CNN:")
                                                         or k.split(":", 1)[1] in args.figure_runs}}
            print(re, proto, json.dumps({k: round(v.get("vorticity_global_relative_l2", np.nan), 4)
                                         for k, v in report["cases"][re][proto].items()}), flush=True)

    # Aggregate the seeds of each run group (run name without its "_s<seed>" suffix).
    agg = {}
    groups = sorted({k.split(":", 1)[1].rsplit("_s", 1)[0] for k in report["cases"][95]["limit_cycle"]
                     if k.startswith(("FNO:", "PINO:"))})
    for re, rc in report["cases"].items():
        for proto in ("limit_cycle", "onset"):
            for group in groups:
                rows = [v for k, v in rc[proto].items() if k.startswith(("FNO:", "PINO:"))
                        and k.split(":", 1)[1].rsplit("_s", 1)[0] == group and v.get("finite")]
                if not rows:
                    continue
                agg.setdefault(str(re), {}).setdefault(proto, {})[group] = {
                    m: {"mean": float(np.mean([r[m] for r in rows])), "min": float(np.min([r[m] for r in rows])),
                        "max": float(np.max([r[m] for r in rows])), "seeds": len(rows)}
                    for m in rows[0] if isinstance(rows[0][m], float)}
    report["seed_aggregate"] = agg
    (args.output / "pino_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.output / "rollout_frame_errors.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curves[0]))
        w.writeheader()
        w.writerows(curves)
    np.savez_compressed(args.output / "figure_fields.npz",
                        **{f"re{re}_{proto}__{k.replace(':', '__')}": v[[59, len(v) - 1]] for (re, proto), d in store.items()
                           for k, v in d.items()},
                        **{f"re{re}_{proto}__probe__{k.replace(':', '__')}": v[:, 1, PROBE[0], PROBE[1]]
                           for (re, proto), d in store.items() for k, v in d.items()},
                        solid=solid.astype(np.uint8))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
