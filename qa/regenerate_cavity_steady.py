"""Regenerate the Week-4 cavity family with the v7 steady-state stopping rule.

Usage
  python qa/regenerate_cavity_steady.py run --task K --out DIR   # one case (Slurm array index K)
  python qa/regenerate_cavity_steady.py collect --out DIR         # dataset + comparison report

Tasks 0..10 are the eleven production cases (N=65); tasks 11..12 are N=129 grid
checks at Re=100 and Re=400 (not part of the dataset). The retained
data/cavity_data.npz is only read, never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "common"))
import w4utils  # noqa: E402

GRID_TASKS = [(100, 129), (400, 129)]


def task_spec(k):
    if k < len(w4utils.CASES):
        c = w4utils.CASES[k]
        return dict(Re=c["Re"], N=65, split=c["split"], production=True)
    Re, N = GRID_TASKS[k - len(w4utils.CASES)]
    return dict(Re=Re, N=N, split="grid_check", production=False)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(task, out):
    spec = task_spec(task)
    t0 = time.perf_counter()
    r = w4utils.run_cavity(Re=spec["Re"], N=spec["N"], dt=1e-3, verbose=True)
    r["runtime_seconds"] = time.perf_counter() - t0
    sub = out / ("cases" if spec["production"] else "grid_check")
    if spec["production"]:
        npz, qc, meta = w4utils.save_case(r, spec["split"], outdir=sub)
    else:
        sub.mkdir(parents=True, exist_ok=True)
        npz = sub / f"case_Re{spec['Re']:04d}_N{spec['N']}.npz"
        np.savez_compressed(npz, x=r["x"], y=r["y"], u=r["u"], v=r["v"], p=r["p"], psi=r["psi"],
                            omega=r["omega"], Re=r["Re"], N=r["N"])
        meta = w4utils.quality_gate(r)
    info = dict(task=task, **spec, steps=r["steps"], t_final=r["t_final"], converged=r["converged"],
                final_steady_residual=r["final_steady_residual"], runtime_seconds=r["runtime_seconds"],
                metrics=meta["metrics"], npz=npz.name, sha256=sha256(npz))
    (sub / f"task{task:02d}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("Re", "N", "t_final", "converged", "final_steady_residual")}))


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def collect(out):
    cases = sorted((out / "cases").glob("case_Re*.npz"))
    new = w4utils.build_dataset(cases, output=out / "cavity_data_steady.npz", require_accepted=False)
    old = dict(np.load(ROOT / "data" / "cavity_data.npz", allow_pickle=False))
    assert np.allclose(old["Re"], new["Re"])
    rows = []
    for i, Re in enumerate(new["Re"]):
        info = json.loads((out / "cases" / f"task{i:02d}.json").read_text())
        speed_old = np.hypot(old["u"][i], old["v"][i])
        rows.append(dict(
            Re=float(Re), split=str(new["split"][i]), t_final=info["t_final"], converged=info["converged"],
            final_steady_residual=info["final_steady_residual"],
            change_u=rel(new["u"][i], old["u"][i]), change_v=rel(new["v"][i], old["v"][i]),
            change_speed=rel(np.hypot(new["u"][i], new["v"][i]), speed_old),
            change_p=rel(new["p"][i] - new["p"][i].mean(), old["p"][i] - old["p"][i].mean()),
            old_final_residual=float(old["final_residual"][i]),
            old_pressure_grad_rel_residual=float(old["pressure_grad_rel_residual"][i]),
            new_pressure_grad_rel_residual=float(new["pressure_grad_rel_residual"][i]),
            ghia_Eu=info["metrics"]["ghia_Eu"], ghia_Ev=info["metrics"]["ghia_Ev"]))
    old_ghia = {}
    for i, Re in enumerate(old["Re"]):
        if int(Re) in w4utils.GHIA:
            res = dict(x=old["x"], y=old["y"], u=old["u"][i], v=old["v"][i], U=1.0, Re=float(Re))
            old_ghia[int(Re)] = w4utils.ghia_errors(res)
    grid = [json.loads(p.read_text()) for p in sorted((out / "grid_check").glob("task*.json"))]
    report = dict(
        purpose="Week-4 cavity family regenerated with the v7 steady stopping rule; compared with data/cavity_data.npz",
        rule="||omega^{n+1}-omega^n||/(dt ||omega||) < 1e-7 for 3 consecutive checks; N=65, dt=1e-3",
        old_dataset_sha256=sha256(ROOT / "data" / "cavity_data.npz"),
        new_dataset_sha256=sha256(out / "cavity_data_steady.npz"),
        old_ghia_errors={str(k): v for k, v in old_ghia.items()},
        cases=rows,
        grid_check=[dict(Re=g["Re"], N=g["N"], t_final=g["t_final"], converged=g["converged"],
                         ghia_Eu=g["metrics"]["ghia_Eu"], ghia_Ev=g["metrics"]["ghia_Ev"],
                         pressure_grad_rel_residual=g["metrics"]["pressure_grad_rel_residual"]) for g in grid])
    (out / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["run", "collect"])
    p.add_argument("--task", type=int)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    run(a.task, a.out) if a.mode == "run" else collect(a.out)


if __name__ == "__main__":
    main()
