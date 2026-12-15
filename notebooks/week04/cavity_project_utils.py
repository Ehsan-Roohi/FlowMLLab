"""Shared utilities for the M&I-ENG 690A unified cavity project.

The CFD solver is adapted from the Week-1 educational streamfunction-vorticity
notebook. It remains an educational finite-difference solver; quality gates and
benchmark checks are mandatory before a field is admitted to the shared dataset.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np


# Resolve the shared reference also when opened from this notebook directory.
import sys
_REPOSITORY = Path(__file__).resolve().parents[2]
if str(_REPOSITORY) not in sys.path:
    sys.path.insert(0,str(_REPOSITORY))
from flowmllab.ghia import GHIA, valid_mask


CASE_MAP = {
    1:  {"Re": 100, "split": "train"},
    2:  {"Re": 150, "split": "train"},
    3:  {"Re": 175, "split": "test"},
    4:  {"Re": 200, "split": "train"},
    5:  {"Re": 225, "split": "train"},
    6:  {"Re": 250, "split": "train"},
    7:  {"Re": 275, "split": "test"},
    8:  {"Re": 300, "split": "train"},
    9:  {"Re": 350, "split": "train"},
    10: {"Re": 375, "split": "test"},
    11: {"Re": 400, "split": "train"},
}


# The CFD kernel is the single maintained Week-4 solver in common/w4utils.py
# (exact DST Poisson solve, steady-state stopping rule). Until v6 this file kept
# an older copy with 60 Jacobi sweeps per step whose fields stopped 4-8 % short
# of steady state; it now delegates so that Lab 1 and the shipped dataset agree.
if str(_REPOSITORY / "common") not in sys.path:
    sys.path.insert(0, str(_REPOSITORY / "common"))
import w4utils as _w4  # noqa: E402

build_grid = _w4.build_grid
apply_vorticity_bc = _w4.apply_vorticity_bc
compute_velocity = _w4.compute_velocity
advance_vorticity = _w4.advance_vorticity


def solve_poisson(psi, omega, dx, dy, iterations=None):
    """Exact streamfunction Poisson solve (DST); ``iterations`` is ignored."""
    return _w4.solve_poisson_dst(omega, dx, dy)


def run_cavity(Re=100, N=65, dt=1e-3, max_steps=1_000_000, poisson_iters=None,
               U=1.0, check_every=250, min_steps=5000, steady_tol=1e-7,
               consecutive_required=3, verbose=True, tol=None):
    """Run the shared Week-4 solver until the vorticity field is steady.

    ``poisson_iters`` is accepted for old notebooks and ignored (the Poisson
    equation is solved exactly). ``tol`` is the legacy per-step criterion; leave
    it unset to use the steady residual ``||d omega/dt||/||omega|| < steady_tol``.
    """
    return _w4.run_cavity(Re=Re, N=N, dt=dt, max_steps=max_steps, U=U,
                          check_every=check_every, min_steps=min_steps,
                          steady_tol=steady_tol, consecutive_required=consecutive_required,
                          verbose=verbose, tol=tol)


def centerline_profiles(result):
    mid = len(result["x"]) // 2
    return result["u"][:, mid] / result["U"], result["v"][mid, :] / result["U"]


def ghia_errors(result, screened=True):
    Re_key = int(round(float(result["Re"])))
    if Re_key not in GHIA:
        return np.nan, np.nan
    ref = GHIA[Re_key]
    uc, vc = centerline_profiles(result)
    ui = np.interp(ref["y"], result["y"], uc)
    vi = np.interp(ref["x"], result["x"], vc)
    mu=valid_mask(Re_key,'u') if screened else np.ones(len(ui),bool)
    mv=valid_mask(Re_key,'v') if screened else np.ones(len(vi),bool)
    return (float(np.linalg.norm((ui-ref["u"])[mu]) / np.linalg.norm(ref["u"][mu])),
            float(np.linalg.norm((vi-ref["v"])[mv]) / np.linalg.norm(ref["v"][mv])))


def physical_metrics(result):
    x, y, u, v, psi = result["x"], result["y"], result["u"], result["v"], result["psi"]
    dx, dy = x[1]-x[0], y[1]-y[0]
    div = np.gradient(u, dx, axis=1) + np.gradient(v, dy, axis=0)
    interior = div[1:-1, 1:-1]
    j, i = np.unravel_index(np.argmin(psi), psi.shape)
    eu, ev = ghia_errors(result)
    eu_raw, ev_raw = ghia_errors(result,screened=False)
    return {
        "div_l2": float(np.sqrt(np.mean(interior**2))),
        "div_linf": float(np.max(np.abs(interior))),
        "vortex_x": float(x[i]), "vortex_y": float(y[j]),
        "psi_min": float(psi[j, i]), "speed_max": float(np.max(np.hypot(u, v))),
        "ghia_Eu": eu, "ghia_Ev": ev,
        "ghia_Eu_published": eu_raw, "ghia_Ev_published": ev_raw,
    }


def quality_gate(result, steady_limit=1e-7, ghia_limit=0.08, residual_limit=None):
    """Steady residual ||d(omega)/dt||/||omega|| <= steady_limit and Ghia errors < 8 % (see common/w4utils.py)."""
    if residual_limit is not None:
        steady_limit = float(residual_limit) / float(result["dt"])
    m = physical_metrics(result)
    steady = result.get("final_steady_residual", float(result["final_residual"]) / float(result["dt"]))
    checks = {
        "finite_fields": bool(all(np.isfinite(result[k]).all() for k in ("u", "v", "psi", "omega"))),
        "steady_residual_below_limit": bool(steady <= steady_limit),
        "reasonable_speed": bool(m["speed_max"] <= 1.25 * result["U"]),
    }
    if int(round(result["Re"])) in GHIA:
        checks["Ghia_Eu"] = bool(m["ghia_Eu"] < ghia_limit)
        checks["Ghia_Ev"] = bool(m["ghia_Ev"] < ghia_limit)
    return {"accepted": bool(all(checks.values())), "checks": checks, "metrics": m}


def save_case(result, student_id, split, outdir="case_outputs"):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    Re, N = int(round(result["Re"])), int(result["N"])
    stem = f"cavity_Re{Re:04d}_N{N:03d}_student{int(student_id):02d}"
    q = quality_gate(result)
    np.savez_compressed(out / f"{stem}.npz",
        x=result["x"], y=result["y"], u=result["u"], v=result["v"],
        psi=result["psi"], omega=result["omega"], Re=result["Re"], N=result["N"],
        dt=result["dt"], U=result["U"], steps=result["steps"],
        final_residual=result["final_residual"], split=str(split), student_id=int(student_id))
    meta = {"student_id": int(student_id), "split": str(split), "Re": Re, "N": N,
            "dt": result["dt"], "steps": result["steps"],
            "final_residual": result["final_residual"], **q}
    (out / f"{stem}_quality.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out / f"{stem}.npz", meta


def load_case(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def merge_cases(paths, output="combined_cavity_dataset.npz", require_accepted=True):
    records = []
    for p in sorted(map(Path, paths)):
        qpath = p.with_name(p.stem + "_quality.json")
        if require_accepted:
            if not qpath.exists() or not json.loads(qpath.read_text())["accepted"]:
                print("SKIP unaccepted:", p.name); continue
        records.append(load_case(p))
    if not records:
        raise ValueError("No accepted case files were found.")
    x0, y0 = records[0]["x"], records[0]["y"]
    for r in records:
        if r["u"].shape != records[0]["u"].shape or not np.allclose(r["x"], x0) or not np.allclose(r["y"], y0):
            raise ValueError("Production cases must use the same grid. Keep grid-study files separate.")
    order = np.argsort([float(r["Re"]) for r in records])
    records = [records[i] for i in order]
    data = {"x": x0, "y": y0,
            "Re": np.array([float(r["Re"]) for r in records]),
            "u": np.stack([r["u"] for r in records]),
            "v": np.stack([r["v"] for r in records]),
            "psi": np.stack([r["psi"] for r in records]),
            "omega": np.stack([r["omega"] for r in records]),
            "split": np.array([str(r["split"]) for r in records]),
            "student_id": np.array([int(r["student_id"]) for r in records])}
    np.savez_compressed(output, **data)
    return data


def load_dataset(path="combined_cavity_dataset.npz"):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def field_errors(true_u, true_v, pred_u, pred_v):
    du, dv = pred_u-true_u, pred_v-true_v
    denom = np.sqrt(np.sum(true_u**2 + true_v**2)) + 1e-30
    return {"relative_L2_uv": float(np.sqrt(np.sum(du**2+dv**2))/denom),
            "MAE_u": float(np.mean(np.abs(du))), "MAE_v": float(np.mean(np.abs(dv))),
            "max_vector_error": float(np.max(np.hypot(du, dv)))}


def save_predictions(path, Re, x, y, u_true, v_true, u_pred, v_pred, model_name):
    np.savez_compressed(path, Re=float(Re), x=x, y=y, u_true=u_true, v_true=v_true,
                        u_pred=u_pred, v_pred=v_pred, model_name=str(model_name))
