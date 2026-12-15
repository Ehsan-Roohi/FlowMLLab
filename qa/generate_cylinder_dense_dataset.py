#!/usr/bin/env python3
"""Generate time-dense Week-7 cylinder LBM trajectories for the PINO study.

The ``cylinder-cfd-v1`` release stores one snapshot every 25 LBM steps from
step 15000, when the wake already sits on its limit cycle.  This generator runs
the *same* solver, grid, seed and perturbation, but keeps every 5th LBM step
from step 0.  It therefore records

* the nearly steady wake, the growth of the shedding instability and its
  saturation (as in the start-up rollouts of the Artemyev PINO preprint), and
* a time step five times finer than v1, so that the BDF time derivative in the
  Navier--Stokes residual can be audited against sampling.

Because the LBM update does not depend on which steps are stored, every 5th
dense frame from step 15000 must reproduce v1 exactly; ``qa/audit_cylinder_dense_residual.py``
checks that identity.  Fields are stored as float32 ``u/U``, ``v/U`` and
``p/(rho0 U^2)`` exactly as in v1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flowmllab.cylinder_lbm import simulate_cylinder  # noqa: E402

SPLIT = {
    60: "development", 80: "development", 90: "development",
    110: "development", 120: "development", 140: "development",
    100: "validation", 95: "interpolation_test", 105: "interpolation_test",
    150: "extrapolation_test", 160: "extrapolation_test",
}
SETTINGS = {
    "nx": 240, "ny": 96, "diameter": 12.0, "center": (60.0, 47.5),
    "inflow_velocity": 0.05, "steps": 22000, "history_stride": 4,
    "snapshot_start": 0, "snapshot_stride": 5,
    "perturbation": 1.0e-2, "seed": 690,
    "collision_model": "trt", "cylinder_boundary": "bouzidi",
}


def filename(reynolds: int) -> str:
    return f"cylinder_dense_re{reynolds:03d}.npz"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_case(reynolds: int, output: Path) -> dict:
    destination = output / filename(reynolds)
    started = time.perf_counter()
    result = simulate_cylinder(reynolds, **SETTINGS)
    speed = SETTINGS["inflow_velocity"]
    np.savez(
        destination,
        reynolds=np.asarray(float(reynolds)), split=np.asarray(SPLIT[reynolds]),
        u=np.asarray(result["snapshots"]["u"] / speed, dtype=np.float32),
        v=np.asarray(result["snapshots"]["v"] / speed, dtype=np.float32),
        p=np.asarray(result["snapshots"]["p"] / speed**2, dtype=np.float32),
        solid=np.asarray(result["solid"], dtype=np.uint8),
        x=np.asarray(result["x"], dtype=np.float32),
        y=np.asarray(result["y"], dtype=np.float32),
        snapshot_step=np.asarray(result["snapshot_time"], dtype=np.int32),
        time=np.asarray(result["time"], dtype=np.float32),
        drag_coefficient=np.asarray(result["drag_coefficient"], dtype=np.float32),
        lift_coefficient=np.asarray(result["lift_coefficient"], dtype=np.float32),
        mean_density_ratio=np.asarray(result["mean_density_ratio"], dtype=np.float32),
        strouhal=np.asarray(float(result["strouhal"])),
        metadata_json=np.asarray(json.dumps(result["metadata"], sort_keys=True, default=str)),
    )
    return {
        "reynolds": reynolds, "split": SPLIT[reynolds], "file": destination.name,
        "bytes": destination.stat().st_size, "sha256": sha256(destination),
        "snapshots": int(result["snapshots"]["u"].shape[0]),
        "strouhal": float(result["strouhal"]),
        "elapsed_seconds": time.perf_counter() - started,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reynolds", type=int, nargs="+", default=sorted(SPLIT))
    parser.add_argument("--manifest-only", action="store_true",
                        help="collect per-case rows written earlier into manifest.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.manifest_only:
        for reynolds in args.reynolds:
            row = run_case(reynolds, args.output)
            (args.output / f"row_re{reynolds:03d}.json").write_text(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        return 0
    rows = [json.loads(p.read_text()) for p in sorted(args.output.glob("row_re*.json"))]
    for row in rows:                       # strict JSON: no Strouhal estimate is null, not NaN
        if row["strouhal"] != row["strouhal"]:
            row["strouhal"] = None
    manifest = {
        "schema_version": 1,
        "description": "FlowMLLab D2Q9 TRT cylinder, every 5th LBM step from start-up",
        "split_contract": {s: sorted(r for r, v in SPLIT.items() if v == s)
                           for s in dict.fromkeys(SPLIT.values())},
        "settings": SETTINGS, "cases": rows,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
