#!/usr/bin/env python3
"""Choose the PINO physics weight from the validation case only.

Reads ``<training>/<run>/training.json`` (run names ``fno_s<seed>`` and
``pino_l<lambda>_s<seed>``) and averages each group's ``best_score`` over its
seeds.  The score is the mean Re=100 vorticity relative L2 error of the
277-frame limit-cycle rollout and the 360-frame onset rollout, the quantity the
training script uses to keep its checkpoint.  No test case enters.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--training", type=Path, default=ROOT / "results/cylinder_pino/training")
    ap.add_argument("--output", type=Path, default=ROOT / "results/cylinder_pino/selection.json")
    args = ap.parse_args()
    groups: dict[str, dict] = defaultdict(lambda: {"runs": {}})
    for path in sorted(args.training.glob("*/training.json")):
        meta = json.loads(path.read_text())
        name = path.parent.name
        group = name.rsplit("_s", 1)[0]
        groups[group]["lam"] = float(meta["args"]["lam"])
        groups[group]["runs"][name] = {"best_score": float(meta["best_score"]),
                                       "best_iteration": int(meta["best_iteration"])}
    table = {}
    for group, g in groups.items():
        scores = [r["best_score"] for r in g["runs"].values()]
        table[group] = {"lam": g["lam"], "seeds": len(scores), "mean": float(np.mean(scores)),
                        "min": float(np.min(scores)), "max": float(np.max(scores)), "runs": g["runs"]}
    pino = {k: v for k, v in table.items() if v["lam"] > 0}
    chosen = min(pino, key=lambda k: pino[k]["mean"])
    report = {"criterion": "mean over seeds of the Re=100 validation score (limit cycle + onset vorticity L2)",
              "selected": chosen, "selected_lambda": pino[chosen]["lam"],
              "groups": dict(sorted(table.items(), key=lambda kv: kv[1]["lam"]))}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for k, v in report["groups"].items():
        print(f"{k:14s} lambda={v['lam']:<6g} mean={v['mean']:.4f} [{v['min']:.4f}, {v['max']:.4f}]")
    print("selected:", chosen)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
