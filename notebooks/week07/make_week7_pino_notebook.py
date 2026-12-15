"""Build the Week-7 Lab 3 notebook: autoregressive FNO versus physics-informed FNO (PINO)."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE / "W7_Lab3_PINO_Cylinder.ipynb"


def md(text: str) -> dict:
    text = text.replace(r"\[", "$$").replace(r"\]", "$$").replace(r"\(", "$").replace(r"\)", "$")
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip() + "\n"}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip() + "\n"}


cells = [
    md(r"""
# Week 7 — Lab 3: an autoregressive physics-informed neural operator for the cylinder wake

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week07/W7_Lab3_PINO_Cylinder.ipynb)

The Week-7 one-step CNN is accurate for one step but drifts after about ten recursive steps. The phase-stable
decoder stays accurate for 277 frames, but only because it assumes a limit cycle. This lab adds a third family:
a **Fourier neural operator (FNO)** that is rolled out autonomously, trained once on data alone and once with a
**discrete Navier–Stokes residual** in the loss (a **PINO**).

The method follows

> D. Artemyev (2026), *Autoregressive Physics-informed Neural Operator for Prediction of Laminar Waves Behind a
> Cylinder*, Zenodo preprint v1, CC-BY-4.0. [doi:10.5281/zenodo.24987469](https://doi.org/10.5281/zenodo.24987469)

That preprint trains on ANSYS Fluent wakes at $Re=89.5$–$137.6$ and tests above that range. It reports 41–64 %
lower relative $L_2$ errors than a same-architecture FNO only at the two nearest unseen cases ($Re=144.5, 151.4$);
averaged over its six unseen cases the reduction is 18 %, 11 % and 27 % for $u$, $v$, $p$, and the physics term
does not fix the shedding frequency (Strouhal error 12.0 % versus 13.5 %).

**Learning goals**

1. Write the discrete incompressible Navier–Stokes residual with BDF time derivatives on the LBM grid.
2. Measure how far the LBM labels themselves are from satisfying it, and explain why the PINO *matches* residuals
   instead of driving them to zero.
3. Build a Fourier layer and train a tiny FNO/PINO pair with pushforward unrolling.
4. Read the frozen, multi-seed evidence and compare it with the CNN and the phase-stable decoder at the same
   Reynolds numbers, seed frames, horizon and metric.
"""),
    code(r"""
# FLOWMLLAB_COLAB_BOOTSTRAP_V1
from pathlib import Path as _FlowMLLabPath
import os as _flowmllab_os
import subprocess as _flowmllab_subprocess
import sys as _flowmllab_sys

if "google.colab" in _flowmllab_sys.modules or _flowmllab_os.environ.get("COLAB_RELEASE_TAG"):
    _flowmllab_root = _FlowMLLabPath("/content/FlowMLLab")
    if not (_flowmllab_root / ".git").is_dir():
        _flowmllab_subprocess.run(
            ["git", "clone", "--depth", "1",
             "https://github.com/Ehsan-Roohi/FlowMLLab.git", str(_flowmllab_root)],
            check=True,
        )
    _flowmllab_subprocess.run(
        [_flowmllab_sys.executable, "-m", "pip", "install", "-q", "-e", str(_flowmllab_root)],
        check=True,
    )
    _flowmllab_os.chdir(_flowmllab_root / "notebooks/week07")

from pathlib import Path
import json, time, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from IPython.display import display

REPO_ROOT = next(c for c in (Path.cwd(), *Path.cwd().parents) if (c / "flowmllab").is_dir())
import sys
sys.path.insert(0, str(REPO_ROOT))
from flowmllab.cylinder_pino import (
    BDF, FNO2d, FNOConfig, Normalizer, SpectralConv2d, bdf_dt, ns_residual,
    parameter_count, residual_mask, rollout, static_channels,
)
%matplotlib inline
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.size": 11})
pd.set_option("display.float_format", lambda x: f"{x:.4g}")   # the diverging CNN reaches 1e16 %
EVIDENCE = REPO_ROOT / "results/cylinder_pino"
DATA = REPO_ROOT / "data/cylinder_cfd"
DATA.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
print("torch", torch.__version__, "| device:", "cuda" if torch.cuda.is_available() else "cpu")
"""),
    md(r"""
## 1. Data: published LBM labels

The checksummed `cylinder-cfd-v1` release stores $u/U$, $v/U$ and $p/(\rho_0U^2)$ on a $240\times96$ lattice with
$D=12$ cells, one snapshot every 25 LBM steps ($\Delta t\,U/D=0.104$) from LBM step 15000, when the wake is already
on its limit cycle. We download three cases (about 70 MB each). The transverse boundary is periodic, so $y$
derivatives wrap around; $x$ derivatives are not used in the outermost columns.

The evidence below also used a **time-dense regeneration** of the same runs (every 5th LBM step from start-up,
1.2 GB per case). It is not needed in this notebook.
"""),
    code(r"""
BASE = "https://github.com/Ehsan-Roohi/FlowMLLab/releases/download/cylinder-cfd-v1"

def get_case(re):
    path = DATA / f"cylinder_cfd_re{re:03d}.npz"
    if not path.exists():
        urllib.request.urlretrieve(f"{BASE}/{path.name}", path)
    with np.load(path) as d:
        return {k: d[k] for k in ("u", "v", "p", "solid", "x", "y", "strouhal")}

cases = {re: get_case(re) for re in (90, 100, 110)}
c = cases[100]
states = np.stack((c["u"], c["v"], c["p"]), 1).astype(np.float32)   # (T, 3, ny, nx)
solid = c["solid"].astype(bool)
print("frames, fields, ny, nx =", states.shape, "| LBM Strouhal at Re=100:", float(c["strouhal"]))
"""),
    md(r"""
## 2. The discrete Navier–Stokes residual

In units of $D$ and $U$ the incompressible equations are

\[
\nabla\!\cdot\!\mathbf u=0,\qquad
\partial_t\mathbf u+(\mathbf u\!\cdot\!\nabla)\mathbf u+\nabla p-\frac{1}{Re}\nabla^2\mathbf u=0 .
\]

Spatial derivatives use second-order central differences with $h=1/12$. The time derivative at the newest state
uses a backward differentiation formula of order $k$:

\[
\partial_t\mathbf u^{n+1}\approx\frac{1}{\Delta t}\sum_{j=0}^{k}\beta_j\,\mathbf u^{n+1-j},\qquad
\beta^{(2)}=\left(\tfrac32,-2,\tfrac12\right).
\]

**Exercise 2.1.** Print `BDF` and check that each row sums to zero. Why must it?
"""),
    code(r"""
for k, beta in BDF.items():
    print(f"BDF{k}:", np.round(beta, 4), " sum =", round(sum(beta), 12))

mask = residual_mask(solid)          # fluid, 2 cells from the wall, away from the x edges
re = torch.tensor([100.0], dtype=torch.float64)
rows = []
for k in BDF:
    seq = torch.as_tensor(states[100 - k:101])[None].double()        # k+1 states, oldest first
    r = ns_residual(seq, re, dt=bdf_dt(25), h=1/12, order=k)[0].numpy()
    u, v = seq[0, -1, 0].numpy(), seq[0, -1, 1].numpy()
    dudy = (np.roll(u, -1, 0) - np.roll(u, 1, 0)) * 6.0          # periodic in y, as in the residual
    conv = np.gradient(u, 1/12, axis=1) * u + dudy * v
    rows.append({"BDF order": k,
                 "x-momentum residual / convective RMS (%)": 100 * np.sqrt((r[1][mask]**2).mean() / (conv[mask]**2).mean()),
                 "continuity RMS": np.sqrt((r[0][mask]**2).mean())})
pd.DataFrame(rows).round(4)
"""),
    md(r"""
The LBM labels do **not** satisfy the discrete equations: the momentum residual is several per cent of the
convective term even with BDF4. Three reasons: the LBM is weakly compressible ($Ma=U/c_s\approx0.087$), its own
discretization differs from these finite differences, and $D=12$ cells is coarse.
The time-dense audit (`results/cylinder_pino/dense_residual_audit.png`) shows that shrinking the time step five
times hardly changes the floor: **the floor is spatial and LBM-related, not a sampling error.**

Driving $R(\hat s)\to0$ would therefore pull the prediction away from the labels. The PINO instead matches the
residual of the prediction to that of the reference state built on the same history (preprint eq. 9):

\[
\mathcal L=\mathcal L_\text{data}+\lambda\,
\frac{\langle |R(\hat s^{n+1})-R(s^{n+1})|^2\rangle}{\langle|R(s^{n+1})|^2\rangle}.
\]

**Exercise 2.2.** With the history fixed, which part of $R(\hat s)-R(s)$ is just a rescaled data error, and which
part carries new information (gradients, Laplacian, the nonlinear term)?
"""),
    md(r"""
## 3. A Fourier layer

A Fourier layer multiplies the lowest Fourier modes of the hidden field by learned complex weights and adds a
pointwise linear map. Because the wake is periodic in $y$ we keep both positive and negative $y$ modes; in $x$ the
field is zero-padded by 8 cells because the inflow/outflow direction is not periodic.
"""),
    code(r"""
tiny = FNO2d(FNOConfig(history=4, width=16, layers=4, modes_y=8, modes_x=8))
full = FNO2d(FNOConfig())
print("tiny FNO parameters:", parameter_count(tiny), "| evidence FNO parameters:", parameter_count(full))
x = torch.randn(1, 4, 3, *solid.shape)
s = torch.zeros(1, 4, *solid.shape)
print("output shape:", tuple(tiny(x, s).shape), "(the last layer starts at zero: the untrained model is persistence)")
"""),
    md(r"""
## 4. A tiny FNO/PINO pair with pushforward unrolling

Only to see the mechanics: two training cases ($Re=90, 110$), a few hundred steps and a small network. At random,
the input history is first advanced by the model itself (without gradient) for $k\le2$ steps, so that training
already sees the model's own errors (pushforward). **These numbers are not the evidence.**
"""),
    code(r"""
dev = "cuda" if torch.cuda.is_available() else "cpu"
fluid = ~solid
train = {re: torch.as_tensor(np.stack((cases[re]["u"], cases[re]["v"], cases[re]["p"]), 1), device=dev)
         for re in (90, 110)}
allv = torch.cat(list(train.values()))
m = allv.permute(1, 0, 2, 3)[:, :, torch.as_tensor(fluid, device=dev)].reshape(3, -1)
norm = Normalizer(tuple(m.mean(1).tolist()), tuple(m.std(1).tolist()), 100.0, 10.0)
enc = {re: norm.encode(t) for re, t in train.items()}
stat = {re: torch.as_tensor(static_channels(solid, c["x"], c["y"], re, norm), device=dev) for re in train}
rmask = torch.as_tensor(residual_mask(solid), device=dev)
fl = torch.as_tensor(fluid, device=dev)
mean_t = torch.tensor(norm.mean, device=dev).view(1, 1, 3, 1, 1)
std_t = torch.tensor(norm.std, device=dev).view(1, 1, 3, 1, 1)
DT = bdf_dt(25)

def train_tiny(lam, steps=300, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = FNO2d(FNOConfig(4, 16, 4, 8, 8)).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for it in range(steps):
        re = int(rng.choice([90, 110])); traj = enc[re]
        k = int(rng.integers(0, 3)) if it > steps // 4 else 0
        n = rng.integers(3, traj.shape[0] - k - 1, size=8)
        hist = torch.stack([traj[i - 3:i + 1] for i in n])
        st = stat[re].expand(len(n), -1, -1, -1)
        with torch.no_grad():
            for _ in range(k):
                hist = torch.cat((hist[:, 1:], net(hist, st)[:, None]), 1)
        target = torch.stack([traj[i + k + 1] for i in n])
        pred = net(hist, st)
        loss = ((pred - target) ** 2)[..., fl].mean()
        if lam > 0:
            h = hist[:, -2:] * std_t + mean_t
            ret = torch.full((len(n),), float(re), device=dev)
            r1 = ns_residual(torch.cat((h, (pred * std_t[:, 0] + mean_t[:, 0])[:, None]), 1), ret, dt=DT, h=1/12, order=2)
            r0 = ns_residual(torch.cat((h, (target * std_t[:, 0] + mean_t[:, 0])[:, None]), 1), ret, dt=DT, h=1/12, order=2)
            loss = loss + lam * (((r1 - r0) ** 2)[:, :, rmask].mean() / (r0 ** 2)[:, :, rmask].mean().detach())
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return net

t0 = time.time()
tiny_fno, tiny_pino = train_tiny(0.0), train_tiny(0.2)
print(f"trained both in {time.time() - t0:.0f} s")
"""),
    code(r"""
def vort(s):
    return 12 * (np.gradient(s[:, 1], axis=2) - np.gradient(s[:, 0], axis=1))

st100 = static_channels(solid, c["x"], c["y"], 100, norm)
truth = states[4:4 + 30]
fig, ax = plt.subplots(figsize=(6, 3.6))
for net, name, col in ((tiny_fno, "tiny FNO", "#4477AA"), (tiny_pino, "tiny PINO", "#CC3311")):
    pred = rollout(net, states[:4], st100, norm, 30, device=dev)
    a, b = vort(truth)[:, fluid], vort(pred)[:, fluid]
    ax.plot(np.arange(1, 31) * DT, 100 * np.linalg.norm(b - a, axis=1) / np.linalg.norm(a, axis=1), color=col, label=name)
ax.set(xlabel=r"forecast time $tU/D$", ylabel="vorticity relative L2 (%)", yscale="log")
ax.legend(frameon=False); plt.show()
"""),
    md(r"""
## 5. Frozen evidence: three seeds per model, same seed frames and metric as the Week-7 baselines

The evidence models (`qa/train_cylinder_pino.py`) were trained on the time-dense trajectories of
$Re=60, 80, 90, 110, 120, 140$ (the CNN development set), with $H=4$, a model step of 25 LBM steps, BDF2,
pushforward depth up to 6 and three seeds each. The physics weight was searched over
$\lambda\in\{0.001, 0.003, 0.01, 0.05, 0.2, 1\}$, and both $\lambda$ and the checkpoint were chosen only on
$Re=100$ (`selection.json`), which is therefore a validation case, not a test. $Re=95$ and $105$ are
interpolation tests, $Re=150$ and $160$ extrapolation tests. The tiny demo above used $\lambda=0.2$ only to make
the physics term visible in 300 steps.

Two protocols:

* **limit cycle** — the four v1 frames at LBM steps 15000–15075 seed 277 autonomous frames: the protocol behind the
  phase-stable decoder's 4.281 % at $Re=95$;
* **onset** — four frames of the nearly steady wake at LBM step 2400 ($tU/D=10$) seed 360 frames through the
  growth and saturation of the shedding. This follows the preprint's idea of seeding before onset, with a
  later seed and a longer rollout (the preprint seeds just after start-up and runs 60 steps). The FNO and PINO were trained on the dense
  transients (from LBM step 1000); the CNN and the decoder only ever saw saturated v1 frames, so their onset
  results are partly out of distribution, and the decoder (a limit-cycle model for $90\le Re\le140$) is not run.

The probe Strouhal number comes from a zero-padded spectrum whose bin is about $0.0022$ (1.2 % of $St$), so the
"St error" column can only be zero or one bin: it does not separate the models.
"""),
    code(r"""
selection = json.loads((EVIDENCE / "selection.json").read_text())
print("selected:", selection["selected"], "| lambda =", selection["selected_lambda"])
display(pd.DataFrame({g: {k: v[k] for k in ("lam", "seeds", "mean", "min", "max")}
                      for g, v in selection["groups"].items()}).T.round(4))

def shown(model):   # FNO seeds, the selected PINO seeds and the baselines
    return not model.startswith("PINO:") or model.split(":")[1].rsplit("_s", 1)[0] == selection["selected"]

metrics = json.loads((EVIDENCE / "pino_metrics.json").read_text())
rows = []
for re, rc in metrics["cases"].items():
    for proto in ("limit_cycle", "onset"):
        for model, r in rc[proto].items():
            if r.get("finite") and shown(model):
                rows.append({"Re": int(re), "role": rc["role"], "protocol": proto, "model": model,
                             "vorticity global (%)": 100 * r["vorticity_global_relative_l2"],
                             "vorticity, first 60 (%)": 100 * r["vorticity_global_relative_l2_60"],
                             "mean u L2 (%)": 100 * r["u_mean_relative_l2"],
                             "mean v L2 (%)": 100 * r["v_mean_relative_l2"],
                             "mean p L2 (%)": 100 * r["p_mean_relative_l2"],
                             "St error (%)": 100 * r.get("strouhal_relative_error", np.nan)})
table = pd.DataFrame(rows)
table[table.protocol == "limit_cycle"].round(2)
"""),
    code(r"""
table[table.protocol == "onset"].round(2)
"""),
    code(r"""
from IPython.display import Image, display
for name in ("dense_residual_audit", "pino_limit_cycle_errors", "pino_onset_errors", "pino_onset_probe",
             "pino_re095_vorticity", "pino_strouhal"):
    display(Image(filename=str(EVIDENCE / f"{name}.png")))
"""),
    md(r"""
## 6. Questions

1. At which Reynolds numbers and in which protocol does the physics term change the error by more than the
   seed-to-seed spread? Use the min–max bands, not single runs.
2. Why can the phase-stable decoder beat every autoregressive model on the limit cycle, and why can it not be used
   for the onset protocol or for $Re=150, 160$?
3. The residual floor of the labels is a few per cent. What does that imply for a PINO trained on these labels
   compared with one trained on a converged incompressible solution?
4. The preprint seeds every rollout before onset and finds that the physics term mainly helps the *growth* of the
   instability, not its frequency. Do the onset results here agree?

## References

- D. Artemyev (2026), *Autoregressive Physics-informed Neural Operator for Prediction of Laminar Waves Behind a
  Cylinder*, Zenodo preprint v1. [doi:10.5281/zenodo.24987469](https://doi.org/10.5281/zenodo.24987469)
- Z. Li et al. (2021), “Fourier neural operator for parametric partial differential equations,” ICLR.
  [arXiv:2010.08895](https://arxiv.org/abs/2010.08895)
- Z. Li et al. (2024), “Physics-informed neural operator for learning partial differential equations,”
  *ACM/IMS Journal of Data Science* 1(3). [doi:10.1145/3648506](https://doi.org/10.1145/3648506)
- J. Brandstetter, D. E. Worrall, M. Welling (2022), “Message passing neural PDE solvers,” ICLR.
  [arXiv:2202.03376](https://arxiv.org/abs/2202.03376)
"""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
        "course": {"title": "MIE 690A AI in Fluid Mechanics", "lab": "Week 7 Lab 3 FNO/PINO",
                   "protocol_version": "2026.12"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}
for index, cell in enumerate(notebook["cells"]):
    cell["id"] = f"w7l3-{index:03d}"
TARGET.write_text(json.dumps(notebook, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
print(TARGET)
