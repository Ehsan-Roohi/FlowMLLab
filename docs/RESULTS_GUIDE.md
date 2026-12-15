# FlowMLLab results and technical guide

[Back to the course home](../README.md)

This guide retains the detailed evidence, figures, protocols, and limitations behind the homepage examples.

[![FlowMLLab CI](https://github.com/Ehsan-Roohi/FlowMLLab/actions/workflows/ci.yml/badge.svg)](https://github.com/Ehsan-Roohi/FlowMLLab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22074169.svg)](https://doi.org/10.5281/zenodo.22074169)

## Weeks 11 and 12: real research evidence and CPU controls

[Week 11 real airfoil/cylinder inference](../results/week11_research/README.md)
retains six fresh frozen-checkpoint runs on existing research fields.
[Week 12 real DSMC reconstruction](../results/week12_research/README.md)
retains heat-flux contours, profiles and 80 recomputed eight-seed scores.
Both have executed notebook extensions, PDF lectures and source attribution.
No new solver run or neural training is claimed. The original
[synthetic CPU controls](../results/week11_12_teaching/README.md) remain as warm-ups.
These additions postdate v1.4.1 and remain included in the current v1.8 series.

## Week 10.1 companion: ab initio collision DeepONet

[Four colored cylinder fields and provenance](../results/abinitio_deeponet_cylinder/README.md)
· [Surface pressure and heat flux](../results/abinitio_deeponet_cylinder/README.md#surface-pressure-and-heat-flux)
· [Lecture note](../lectures/week10_1_abinitio_collision_deeponet.md).
Author-supplied later DeepONet research package related to
[Roohi et al., PoF 38, 057123 (2026)](https://doi.org/10.1063/5.0328463).
The original paper's MLP is not reproduced. Exact NOUT98 and DeepONet NOUT95
have different times and sampling windows; the shared-color plots are
qualitative comparisons, not synchronized error or speedup measurements.

## Qualified numerical-flow evidence to scientific ML—with explicit validity limits

Start with a physics-checked circular-cylinder teaching wake, compare LBM with an
autonomous phase-stable surrogate on a fresh unseen Reynolds case, and verify the evidence chain. Continue through the 20-minute cavity
exercise to physics-checked POD–DeepONet benchmarks when ready.

<p align="center">
  <a href="https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week05_06/P0_Project_Setup.ipynb"><img src="https://img.shields.io/badge/Run-20--minute_Colab-F9AB00?logo=googlecolab&logoColor=white" alt="Run the 20-minute FlowMLLab Colab"></a>
  <a href="../demo/README.md"><img src="https://img.shields.io/badge/Explore-blind--case_demo-146C94" alt="Explore the validated blind-case demo"></a>
  <a href="../notebooks/README.md"><img src="https://img.shields.io/badge/Open-all_43_notebooks-315A7D" alt="Open all 43 FlowMLLab notebooks"></a>
  <a href="../lectures/README.md"><img src="https://img.shields.io/badge/Open-all_26_lectures-6B4C9A" alt="Open all 26 FlowMLLab lectures"></a>
</p>

## Featured: circular-cylinder vortex shedding

The optional Week 7 extension advances from the steady cavity to an unsteady circular-cylinder
wake. A D2Q9 lattice-Boltzmann solver generates the educational CFD labels. A phase-stable
learned decoder is initialized from four true fields and then predicts all 277 future
fields of the fresh unseen `Re=95` case with no future CFD input.

The learned cylinder models are evaluated against the retained educational
`D/dx=12` LBM labels. A separate `Re=100` three-grid study audits the CFD itself;
it passes statistical and practical fine-pair gates but does **not** establish a
positive-order asymptotic/GCI sequence.

<p align="center">
  <img src="../results/cylinder_phase/re095_phase_stable_lbm_vs_decoder.webp" alt="Animated fresh Re=95 comparison of circular-cylinder LBM vorticity and an autonomous phase-stable learned decoder" width="100%">
</p>

<p align="center"><em>The comparison plays automatically and loops. Relative to the educational LBM labels, the 277 autonomous future frames have 4.281% global vorticity relative L2 error, 5.194% worst-frame error, and 0.264% Strouhal error.</em><br><a href="../results/cylinder_phase/re095_phase_stable_lbm_vs_decoder.mp4">Open the full-resolution MP4</a> · <a href="../results/cylinder_phase/phase_stable_validation.png">Inspect validation and spectra</a></p>

### Cavity benchmark

<p align="center">
  <a href="../demo/README.md">
    <img src="../assets/flowmllab_blind_demo.gif" alt="Animated comparison of retained FlowMLLab blind POD-DeepONet predictions and validated CFD fields" width="100%">
  </a>
</p>

<p align="center"><em>Three retained test cases from the versioned evidence. Velocity and zero-mean pressure are direct outputs of separate POD–DeepONet heads.</em></p>

### New: DSMC cavity and mono/diatomic shock reproduction

Week 10 turns the article data into a complete teaching experiment: students
audit the particle-solver contract, parse 85 checksummed numerical files,
test log-Knudsen synthesis between supplied rarefied-cavity fields, preserve translational–rotational
nonequilibrium through a shock, and regenerate every retained metric.

<p align="center">
  <a href="../results/aescte_dsmc/week10_dsmc_reproduction_summary.png">
    <img src="../results/aescte_dsmc/week10_dsmc_reproduction_summary.png" alt="Reproduced DSMC rarefied-cavity, diatomic-shock, monatomic-shock, and Maxwell-distribution evidence" width="86%">
  </a>
</p>

<p align="center"><em>From the committed numerical tables: 1.281% maximum primary cavity NRMSE and 1.018% maximum shock-profile relative L2 error.</em><br><a href="../lectures/week10_dsmc_data_driven_surrogates.pdf">Open the Week 10 lecture</a> · <a href="https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week10/W10_DSMC_Data_Driven_Surrogates_Student.ipynb">Run the complete notebook</a> · <a href="../data/aescte_dsmc/README.md">Inspect the data contract</a></p>

### Rarefied DSMC–DeepONet case gallery

The micro-step panels are rebuilt from the pinned article repository; their
stored article-model outputs use a local patch derived from the same DSMC
target and are reconstruction evidence, not independent inference. The
micro-nozzle panels below are newly generated by FlowMLLab from the public
101-by-31 DSMC fields: 12 complete pressure cases are used for development and
the three cases at 16, 25, and 30 kPa are evaluated afterward.

#### Micro-step: Knudsen-number variation

<p align="center">
  <a href="../results/mahdavi_deeponet/step_article_contours/article_figure_06_Kn0p004.png">
    <img src="../results/mahdavi_deeponet/step_article_contours/article_figure_06_Kn0p004.png" alt="Micro-step DSMC and DeepONet velocity contours at Knudsen number 0.004" width="100%">
  </a>
</p>

#### Micro-step: height variation

<p align="center">
  <a href="../results/mahdavi_deeponet/step_article_contours/article_figure_15_H44.png">
    <img src="../results/mahdavi_deeponet/step_article_contours/article_figure_15_H44.png" alt="Micro-step DSMC and DeepONet velocity contours for the H44 height case" width="100%">
  </a>
</p>

#### Micro-nozzle: held-out back pressure

<p align="center">
  <a href="../results/nozzle_transport/nozzle_P25_fields.png">
    <img src="../results/nozzle_transport/nozzle_P25_fields.png" alt="All six nozzle fields at 25 kPa: DSMC, development-selected registered POD polynomial model, and absolute error" width="100%">
  </a>
</p>

<p align="center">
  <a href="../results/nozzle_transport/nozzle_P25_profiles.png">
    <img src="../results/nozzle_transport/nozzle_P25_profiles.png" alt="Nozzle profiles at 25 kPa: DSMC, previous interpolation baseline, trained registered POD neural ensemble, and selected polynomial branch" width="100%">
  </a>
</p>

<p align="center"><em>These profiles are generated by <code>qa/run_nozzle_transport_validation.py</code>. The transverse-velocity panel shows the prescribed symmetry condition V = 0; it is not a learned accuracy result. The other panels compare the development-selected registered POD model, a trained neural branch, and the original interpolation baseline. These are historical-holdout regression results, not a reproduction of the article checkpoint.</em></p>

All pressure cases are retained: [16 kPa profiles](../results/nozzle_transport/nozzle_P16_profiles.png),
[25 kPa profiles](../results/nozzle_transport/nozzle_P25_profiles.png), and
[30 kPa profiles](../results/nozzle_transport/nozzle_P30_profiles.png).
At 30 kPa the shock-location error remains 3.43 micrometres and the Mach error
13.67%; the improvement is not uniform. See the [model/data report](../results/nozzle_transport/README.md).

**Boundary-data defect:** the exported row at the stated symmetry plane
($y=92\,\mu$m) has nonzero transverse velocity, including about $-4.31$ m/s at
16 kPa. Agreement with these labels is not physical validation. A separate
boundary-constrained inference function enforces $V=0$ without changing the
interior or the reported raw-label scores. The main profile panels now show
the prescribed zero velocity. The nonzero raw curves appear in the separate
[symmetry audit](../results/nozzle_transport/symmetry_boundary_audit.png);
the exact DSMC export still needs repair.

| Audited result | Retained evidence / decision |
| --- | ---: |
| ML-independent `Re=100` LBM grid study | `D/dx=12,18,27`; all statistical gates **PASS**; formal asymptotic/GCI gate **FAIL** |
| Fine-pair CFD sensitivity, `D/dx=18→27` | $\overline C_D$: **2.142%**; $St$: **0.512%**; $L_r/D$: **1.361%** — all declared practical limits pass |
| Finest CFD versus independent 2-D reference bands | $\overline C_D$ **10.335% above** the upper bound; $St$ **6.908% above** the upper bound; $L_r/D$ **inside** its band |
| Fresh unseen `Re=95`, 277-frame autonomous vorticity error versus educational LBM labels | **4.281%** global; **5.194%** worst frame |
| Fresh unseen `Re=95` Strouhal error versus educational LBM labels | **0.264%** |
| Week-7.1 rarefied-cylinder blind field interpolation | Local Mach **0.398%**; temperature **0.609%**; pressure **0.779%** relative $L_2$ |
| Week-7.1 trained 3x96 tanh MLP on the same cases | Local Mach **1.53%**; temperature **2.70%**; pressure **2.50%**; training errors **1.26% / 2.21% / 1.82%**. Strong interpolation still wins; [revised metrics](../results/hypersonic_cylinder_week7_1/mlp_metrics.json). |
| Retained `Re=105` one-step cylinder vorticity error versus educational LBM labels | **0.815%** relative $L_2$; cubic baseline **1.053%** |
| Mean cylinder-wake profile error versus educational LBM labels at `2D,4D,6D,8D` | **0.804%** relative $L_2$ |
| Three-seed velocity error on retained cavity cases | **0.0597%–0.2173%** relative $L_2$ |
| Direct zero-mean pressure prediction | **0.0416%–0.2156%** relative $L_2$ |
| Repeated three-field evaluation versus a fresh recorded CPU CFD solve | **approximately $4.3\times10^3\times$ faster** |
| Week-8 branch-aware gas-dynamics inverse benchmarks | Five blind relative-$L_2$ errors below **0.35%**, with **100%** physical coverage |
| Matched-budget five-input shock-tube audit | Regular grid: **4.885%**; same-4096-state scattered RBF: **0.949%**; bounded MLP: **0.177%** relative $L_2$ |
| Prescribed 100,000-state shock-tube workload | **16.53x faster** than one bracketed Brent root per state; **0.0915%** relative $L_2$ |
| Public 15-case micro-nozzle DSMC density POD | Physical coordinates: **8 modes** for 99%; shock-centered coordinates: **2 modes** |
| FlowMLLab nozzle regression at 16/25/30 kPa | mean full-field relative $L_2$: previous interpolation **6.43%**, registered POD polynomial **4.20%**, trained neural ensemble **4.60%**; selected-model maximum **13.67%** |
| Micro-step zonal-loss article evidence | Recirculation error: **14.6135% → 11.9413%**; full-domain error: **2.1739% → 2.2254%** |
| Week-10 DSMC article reproduction | primary cavity maximum/mean NRMSE: **1.281% / 0.672%**; shock maximum/mean relative $L_2$: **1.018% / 0.424%** |
| Week-13 square-cavity PINN field gates | `Re=100`: **2.354% / 4.828% / 3.343%** centerline-$u$ / centerline-$v$ / interior-vector relative $L_2$; `Re=400`: **8.283% / 10.132% / 10.570%**; all frozen square-case gates pass |
| Week-13 deep-cavity PINN audit | `D=2` full/corner momentum RMS: **0.370 / 1.923** at `Re=100`, **0.131 / 0.671** at `Re=400`; no matched raw field, so no field-accuracy claim |
| Reproducible learning and research entry points | **43 notebooks** and **26 lecture PDFs** through Week 15; optional-data and local-only requirements are stated in each setup page |

### Choose a starting point

| Your goal | Start here |
| --- | --- |
| See the featured result immediately | [Play the fresh `Re=95` autonomous cylinder video](../results/cylinder_phase/re095_phase_stable_lbm_vs_decoder.mp4) |
| Complete the first evidence chain | [Run the 20-minute Colab](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week05_06/P0_Project_Setup.ipynb) |
| Reproduce the software release | Follow [START_HERE.md](../START_HERE.md), then run `flowmllab qa --root .` |
| Adopt material in a course or workshop | Use [COURSE_MAP.md](../COURSE_MAP.md) and the [notebook launcher](../notebooks/README.md) |
| Contribute a bounded improvement | Review [ROADMAP.md](../ROADMAP.md) and [CONTRIBUTING.md](../CONTRIBUTING.md) |

**FlowMLLab** is an open-source framework for reproducible CFD-to-scientific-machine-learning experiments. It integrates transparent continuum and particle solvers, case-wise data partitions, non-neural baselines, coordinate networks, POD-DeepONet models, physical diagnostics, machine-readable evidence, and release checks.

The repository contains a cumulative lecture/laboratory path: the complete tutorial layer developed for the six-week core of the graduate course **MIE 690A: AI in Fluid Mechanics**, University of Massachusetts Amherst, Summer 2026, plus independently authored working-course increments. Week 1.1 adds accountable AI-assisted scientific software; later increments cover probabilistic UQ, cylinder flows, exact gas dynamics, rarefied DeepONet, DSMC reproduction, feature identification, and noisy-moment reconstruction. The reusable modules, datasets, validators, and figure builders are the software core; the notebooks are documented examples of that framework.

The course treats scientific machine learning as a controlled computational-physics experiment:

1. generate or audit numerical data;
2. define a physically meaningful learning problem;
3. separate development, validation, and blind physical cases;
4. compare with a transparent non-neural baseline;
5. evaluate both statistical and physical fidelity; and
6. retain failure modes, configuration, and machine-readable evidence.

Start with [START_HERE.md](../START_HERE.md). It gives the installation check, recommended order, expected runtimes, and a first 20-minute validation exercise.

## What is included

| Resource | Contents |
| --- | --- |
| `flowmllab/` | Installable Python package, including cavity, cylinder LBM, learned-wake, rarefied hypersonic-cylinder, exact gas-dynamics, and probabilistic-UQ modules plus scientific asset checks and CLI |
| `demo/` | Read-only Streamlit explorer for the retained POD–DeepONet blind cases |
| `pyproject.toml` | Versioned package metadata, bounded compatible dependencies, optional ML/test environments, and `flowmllab` entry point |
| `lectures/` | Rendered lecture PDFs and editable sources, including the incremental Week-1.1 scientific-software contract and advanced working-course extensions |
| `notebooks/week01`–`week04` | Fourteen guided laboratories for Weeks 1–4, including the incremental Week-2.1 probabilistic-UQ and Week-4.1 classical-ROM labs |
| `notebooks/week01_1` | Executed vendor-neutral audit of an AI-proposed cavity diagnostic: analytic convergence, adversarial axis failure, real-field physical gates, provenance, and disclosure |
| `notebooks/week05_06` | The original combined Weeks 5–6 project pack: seven expanded notebooks (`P0`–`P6`) with PINNs/physics-guided learning, POD, uncertainty, rarefied flow, FP closure, frozen decision gates, and final-project evidence |
| `notebooks/week07` | The Week-7 cylinder-wake LBM and neural-surrogate extension |
| `notebooks/week07_1` | Incremental rarefied hypersonic-cylinder lab with author-released DSMC fields, whole-case splits, a strong field baseline, Fusion-DeepONet anatomy, and ensemble diagnostics |
| `notebooks/week08` | Two CPU/Colab labs: exact branch-aware gas dynamics, then matched interpolation/MLP evidence and dimensional scaling |
| `notebooks/week09` | Three CPU/Colab labs: micro-step zonal-loss validation, full-field/shock-aligned micro-nozzle POD–DeepONet using real public DSMC fields, and the moving-throat data-alignment audit |
| `notebooks/week10` | Complete CPU/Colab article-reproduction lab for rarefied cavity, monatomic shock, diatomic shock, and Maxwell equilibrium checks |
| `notebooks/week02_1` | Incremental probabilistic-UQ lab: exact Bayesian regression, POD–Gaussian-process CFD uncertainty, proper scores, and blind calibration evidence |
| `common/` | Shared CFD, surrogate, POD, kinetic, and QA utilities |
| `data/` | Fixed cavity and cylinder contracts, a compact 20-case hypersonic-cylinder DSMC derivative, and 85 source DSMC files for cavity, mono/diatomic shocks, SPARTA inputs, and relaxation |
| `results/aescte_dsmc/` | Compact DSMC archives, SHA-256 manifest, field/profile metrics, and regenerated Week-10 figures |
| `results/article_validation/` | Re=1000 pressure-recovery solutions and independent Botella–Peyret reference data |
| `results/dsmc_validation/` | Four HS–NTC wall-pressure solutions and Mohammadzadeh Fig. 3 DSMC markers |
| `results/article_figures/` | Paper-ready PNG/PDF validation figures and machine-readable error summaries |
| `results/pod_deeponet/` | Model-selection, blind-case, Ghia-centerline, timing, and full-field POD-DeepONet evidence |
| `results/cavity_rom/` | FOM reproduction and refinement, leakage-free POD/DEIM selection, blind trajectories, portable model, timing, break-even count, and summary figure |
| `results/cylinder_ml/` | archived Re=100 phase/POD failure baseline and its diagnostics |
| `results/cylinder_cnn/` | four-frame CNN validation/retained-interpolation video, strong polynomial baselines, one-step and rollout audits, frozen weights, and regeneration script |
| `results/cylinder_phase/` | autonomous phase-stable validation, fresh-test metrics, Strouhal spectra, and LBM comparison video |
| `results/cylinder_grid_convergence/` | three-grid Re=100 CFD fields, histories, statistical gates, retained formal grid-independence failure, protocol, and convergence figure |
| `results/hypersonic_cylinder_week7_1/` | Frozen 20-case DSMC data contract, strong Mach-field interpolation evidence, deliberately limited CPU operator benchmark, coverage audit, and error localization |
| `results/gas_dynamics_week8/` | Checksummed evidence snapshot, exact-physics maps, matched baselines, edge holdouts, high-dimensional scaling, timing, and source provenance |
| `results/mahdavi_deeponet/` | Compact CC BY 4.0 full-field/centerline derivatives of 15 public nozzle DSMC snapshots, fresh FlowMLLab predictions, step evidence, source hashes, POD audit, licenses, and manifests |
| `results/probabilistic_uq/` | Frozen complete-case POD–GP protocol, interpolation baseline, proper scores, blind coverage, and retained calibration-transfer failure |
| `results/week01_1_scientific_software/` | Frozen diagnostic thresholds, exact cavity-data digest, seven gate outcomes, accept/reject JSON, and the course figure |
| `advanced/fp_closure/` | Bounded educational workflow for exact and learned Fokker–Planck closure testing |
| `references/` | Annotated reading guide and BibTeX database |
| `qa/` | Release validator for notebook syntax, required assets, and reproducibility anchors |

## Tutorial and example sequence

The recommended path is cumulative:

- **Week 1 — Numerical foundations:** Python/NumPy/TensorFlow fundamentals, finite differences, residuals, and validation of lid-driven-cavity centerlines against Ghia et al.
- **Week 1.1 — AI-assisted scientific software:** freeze axes, signs, stencil support, references, and thresholds before implementation; recover second-order convergence on an analytic streamfunction; reject an executable axis-swap bug; then audit the accepted `Re=100` cavity field with physical gates, provenance, manual review, disclosure, and a bounded claim.
- **Week 2 — Supervised learning and model validity:** features, targets, scaling, losses, optimization, case-wise splits, interpolation versus extrapolation, and rarefied-flow nondimensionalization.
- **Week 2.1 — Probabilistic UQ for CFD surrogates:** connect observation models to losses, compute an exact Bayesian posterior for noisy velocity measurements, propagate POD–GP coefficient uncertainty to cavity fields, compare proper scores and interpolation, and retain the failure of single-field interval scaling to reach nominal blind coverage.
- **Week 3 — Particle and kinetic descriptions:** Maxwellian sampling, macroscopic moments, sampling-error scaling, DSMC algorithmic structure, noisy labels, and averaging.
- **Week 4 — Surrogates and operator learning:** audited CFD fields, scalar baselines, coordinate DNNs, and a restricted POD-DeepONet with complete-case selection, three-seed blind tests, Ghia validation, physical diagnostics, and measured inference cost.
- **Week 4.1 — Classical and hyper-reduced ROM:** an additive notebook for the same cavity, with dynamic centered POD-Galerkin, nonlinear-cost diagnosis, POD-DEIM, convergence checks, frozen blind tests, and offline/online break-even accounting.
- **Weeks 5–6 — Combined guided-project pack:** Week 5 covers POD, physics-guided objectives/PINNs, neural-operator extensions, project selection, and the frozen checkpoint. Week 6 continues the same selected track through Fokker–Planck/hybrid methods where assigned, a-posteriori testing, uncertainty, reproducibility, and the final report.
- **Week 7 — Cylinder wakes with LBM and learned prediction:** derive the D2Q9 collide–stream–boundary loop, distinguish wake regimes, run a controlled `Re=100` three-grid study and retain its formal asymptotic failure, validate forces and gated Strouhal estimates, retain POD/CNN failure evidence, and audit a phase-stable decoder over 277 autonomous future fields on a fresh Reynolds test.
- **Week 7.1 — Rarefied hypersonic-cylinder operators:** audit 20 author-supplied DSMC cases, distinguish freestream and local Mach, freeze whole-case interpolation/extrapolation splits, compare a 3x96 tanh teaching MLP with the stronger structured Mach-field interpolation baseline, and retain the neural analog's failure plus its uncalibrated ensemble spread.
- **Week 8 — Gas dynamics before scientific ML:** derive and solve Rayleigh, Fanno, oblique-shock, nozzle-shock, and shock-tube relations; expose branch-hidden regression failure; compare exact roots, interpolation, and bounded MLPs; separate ordinary blind accuracy from edge generalization; and use the SU2 diamond-airfoil work only as a clearly qualified bridge to multidimensional CFD.
- **Week 9 — Roohi–Mahdavi rarefied DeepONet case studies:** verify DSMC evidence independently, expose the target-derived patch boundary of the retained micro-step outputs, learn complete-geometry splitting and zonal-loss selection, reproduce shock-centered density POD from 15 public nozzle cases, and compare physical-coordinate with shock-aligned interpolation at 16, 25, and 30 kPa.
- **Week 10 — DSMC data-driven article reproduction:** qualify particle-solver fields, test log-Knudsen field interpolation, build POD-polynomial shock-profile surrogates, preserve diatomic relaxation physics, compare interpolation and extrapolation, and regenerate every result from checksummed raw tables.

The full module-to-evidence mapping is in [COURSE_MAP.md](../COURSE_MAP.md).
The exact manuscript-figure ownership and reproduction commands are in [ARTICLE_FIGURE_MAP.md](../ARTICLE_FIGURE_MAP.md).

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test]"       # core framework and QA
flowmllab smoke --root .
flowmllab qa --root .
flowmllab figures all --root .
flowmllab rom --root .               # optional Week-4.1 full regeneration
flowmllab cylinder --root .          # verify Week-7 regimes, grid study, and learned evidence
flowmllab gasdynamics --root .       # verify Week-8 exact/ML evidence and provenance
flowmllab mahdavi --root .           # verify Week-9 article/DSMC evidence and POD audit
flowmllab uq --root .                # verify probabilistic-UQ split, evidence, and claim boundary
flowmllab aescte --root .            # verify Week-10 article-backed DSMC evidence
python qa/build_week10_aescte_dsmc_data.py
python qa/run_week10_aescte_validation.py
```

Install the neural-network stack with `python -m pip install -e ".[ml,test]"`.
The exact core and ML dependency versions are recorded in `pyproject.toml` and
`requirements.txt`. The `flowmllab` commands are the supported programmatic
entry points; notebooks are tutorials that call the same shared modules.

Every public notebook now has an **Open in Colab** badge and a first-code-cell
bootstrap that clones this repository and installs the tested package automatically.
Use the [one-click notebook launcher](../notebooks/README.md); no manual upload of
`common/`, `data/`, or package files is required.

TensorFlow is needed for the neural-network training cells. The numerical audit, interpolation, POD, data checks, and notebook syntax validation can be run without a GPU. Track 6 requires a CUDA-capable runtime for its final closed-loop run; its fast-mode configuration is only a smoke test, not research-resolution evidence.

## Common benchmark and data contract

The shared dataset contains full `u`, `v`, `p`, `psi`, and `omega` fields on a fixed grid for

`Re = 100, 150, 175, 200, 225, 250, 275, 300, 350, 375, 400`.

The streamfunction–vorticity solver is an educational reference. Re = 100 and 400 include Ghia centerline checks; all cases retain numerical residuals and a zero-mean pressure gauge. A smoother surrogate is not automatically more physically accurate than the CFD labels.

The reference dataset SHA-256 is recorded in `common/reproducibility.txt` and checked by the release validator.

The Week-1 cavity notebook opens with both velocity and pressure validation. The Week-3 DSMC notebook opens with a direct comparison of the package solver against Mohammadzadeh *et al.* at the same $Re=1.5$, $Kn=0.1$, $Ma=0.09$ condition. Both notebooks generate the paper-facing figures through `common/article_validation.py`; optional switches expose full numerical generation.

## Classical cavity-ROM validation result

Open `notebooks/week04/W4_1_Classical_ROM_Cavity.ipynb` for the additive
post-Week-4 lab, or run `flowmllab rom --root .` to regenerate
its frozen evidence.  The snapshot-enabled FOM reproduces the accepted
`Re=100` and `400` archive fields to below `8e-16` relative error and retains
the existing Ghia checks.  Independent grid and time-step refinements decrease
monotonically.

A development-only rule at `Re=300` selects POD rank 16 and DEIM dimension 16.
Across untouched `Re=175,275,375` trajectories, maximum-in-time velocity error
is **0.4941%** for POD–Galerkin and **0.6338%** for POD–DEIM; final vorticity
error remains below **0.56%**, wall error is exactly zero, and discrete
divergence is near round-off.  In the recorded CPU run, standard POD–Galerkin
does not materially accelerate this efficient small-grid FOM because it still
evaluates the full nonlinear field, whereas POD–DEIM is about **9.2x** faster.
Including offline snapshot and basis cost gives a recorded break-even near
**8 queries**.
Exact values and environment metadata are in `results/cavity_rom/`.

## Cylinder LBM teaching module

Week 7 adds an installable D2Q9 cylinder solver with transparent BGK theory and
a more robust TRT default, Zou–He inflow, a convective outlet, periodic
transverse boundaries, Bouzidi interpolated bounce-back on an analytical
circular wall, momentum-exchange forces, gauge
pressure, vorticity, recirculation length, and Strouhal diagnostics.  The
retained quick sweep covers `Re = 5, 20, 40, 100, 180`, so students see attached
flow, a steady symmetric wake, and periodic vortex shedding before using ML.

Open `notebooks/week07/W7_Lattice_Boltzmann_Cylinder_Student.ipynb` for the full
lesson. It keeps complete Reynolds cases together. The original phase/POD
surrogate is retained as a failure baseline because its downstream vortices
diffuse. The corrected path uses four consecutive LBM fields, a three-scale
fully convolutional residual predictor, and field/gradient/vorticity/divergence
losses. The design follows the predictive structure of Lee & You (JFM 2019)
without claiming a reproduction of their research-scale study.

The archived POD comparison used `Re=60,80,90,110,120,140` and withheld
`Re=100` from fitting. Once its diffuse wake was inspected to redesign the
method, `Re=100` correctly became validation rather than blind. Its 16.70%
vorticity error is retained rather than hidden.

[![Archived Re=100 POD failure comparison](../results/cylinder_ml/blind_re100_lbm_vs_neural_poster.png)](../results/cylinder_ml/blind_re100_lbm_vs_neural.mp4)

The corrected CNN was selected with complete-case `Re=100` validation and then
tested on the historically frozen `Re=105` interpolation case. That case is now
open and is retained evidence, not a fresh blind case for future tuning. With
dimensionless frame spacing `dt*=0.1042`, its one-step vorticity error is
**0.815%**, versus **1.053%** for the strongest matched non-neural baseline
(cubic extrapolation) and **11.01%** for persistence. Mean downstream
vorticity-profile error at `2D,4D,6D,8D` is **0.804%** versus **1.581%** for
cubic extrapolation; complex space-time spectral incoherence is **0.00313%**
versus **0.01273%**. Station enstrophy ratios remain within `0.9993–1.0037`.

[Play the full retained `Re=105` LBM-versus-CNN video](../results/cylinder_cnn/re105_lbm_vs_multiscale_cnn.mp4).

This is a teacher-forced one-step prediction from four previous true LBM
frames, not an autonomous rollout. A separate recursive audit is retained: the
CNN mean vorticity error is **8.814%** at 10 steps, crosses the declared 15%
gate at 20 steps (**20.222%**), and reaches **90.724%** at 50 steps. The
one-step result is therefore claimed as low-error; long autonomous rollout is
explicitly a failed gate for that architecture.

[Inspect the retained rollout audit](../results/cylinder_cnn/re105_retained_rollout.png).

The long-horizon correction is a separate phase-stable learned decoder, not a
renaming of the one-step CNN. Harmonic order is selected only on complete-case
`Re=100` validation. After freezing that choice, `Re=95` is opened once as the
fresh test and `Re=105` remains a retained historical test. Starting from four
true fields, the decoder produces 277 future fields with zero future CFD inputs.
All declared gates pass: global/worst-frame vorticity errors are **6.037%/7.959%**
on validation, **4.281%/5.194%** on the fresh test, and **4.625%/6.240%** on the
retained test; Strouhal errors are **0.343%**, **0.264%**, and **0.253%**.

[Inspect the phase-stable validation figure](../results/cylinder_phase/phase_stable_validation.png),
[play the fresh-test comparison](../results/cylinder_phase/re095_phase_stable_lbm_vs_decoder.mp4),
or download the checksummed CFD inputs from the
[versioned `cylinder-cfd-v1` release](https://github.com/Ehsan-Roohi/FlowMLLab/releases/tag/cylinder-cfd-v1).

The committed `quick` evidence is a classroom regime check, not a
grid-converged external-cylinder DNS result.  Week 7 now places a separately
executed grid-verification study before the ML interpretation.
It fixes `Re=100`, lattice Mach number, nondimensional domain, boundaries,
startup, and sampling while refining the analytical cylinder through
`D/dx = 12, 18, 27`. The fine-pair sensitivity limits pass, but the sequence
does not establish a positive asymptotic order; the formal GCI/grid-independence
gate therefore remains FAIL. The report includes statistical gates,
medium-to-fine changes, and the failed order/GCI decision for mean drag,
Strouhal number, and recirculation length. The declared next resolution is
`D/dx=40`. A future pass would establish
only grid insensitivity for those outputs at the fixed domain; blockage/domain
and external-reference validation remain separate gates.

Run `python qa/run_cylinder_grid_independence.py --regenerate --workers 3` to
regenerate the full study. Run `flowmllab cylinder --root .` to verify both the
retained CFD evidence and learned-model evidence without repeating expensive
solves. The existing neural models still target the low-cost 12-node CFD
dataset and are therefore labelled educational rather than high-fidelity DNS.

## Week 8 gas-dynamics teaching module

Week 8 connects the author's
[`Introduction-to-Compressible-Flows`](https://github.com/Ehsan-Roohi/Introduction-to-Compressible-Flows)
and [`GasDynamicsSciML`](https://github.com/Ehsan-Roohi/GasDynamicsSciML)
repositories to the FlowMLLab evidence workflow. Lab 1 starts from exact
Rayleigh, Fanno, oblique-shock, nozzle-shock, and shock-tube relations, preserves
every physical branch, and links to all nine detailed classical chapter
notebooks. Lab 2 demonstrates the failure of a branch-hidden inverse, then uses
checksummed retained CSV evidence to compare interpolation and physics-guided
MLPs, omitted-edge tests, dimensional scaling, physical diagnostics, and a
100,000-state workload.

[Open the Week-8 lecture PDF](../lectures/week08_gas_dynamics_sciml.pdf),
[run Lab 1 in Colab](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week08/W8_Lab1_Exact_Gas_Dynamics_Student.ipynb), or
[run Lab 2 in Colab](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week08/W8_Lab2_Gas_Dynamics_SciML_Evidence_Student.ipynb).

<p align="center">
  <a href="../results/gas_dynamics_week8/week8_model_evidence.png">
    <img src="../results/gas_dynamics_week8/week8_model_evidence.png" alt="Week-8 retained gas-dynamics evidence: blind errors, interpolation baselines, edge holdouts, and matched-budget dimensional scaling" width="100%">
  </a>
</p>

The separate
[`SU2-Diamond-Airfoil-Verification`](https://github.com/Ehsan-Roohi/SU2-Diamond-Airfoil-Verification)
repository is not silently promoted into training data. At the frozen Week-8
source commit, only its sharp-wall `euler_alpha0` case is a qualified teaching
reference; the other eight distributed cases remain unverified. Run
`flowmllab gasdynamics --root .` to verify the retained evidence and source
commits without retraining the research models.

## Week 9 Roohi–Mahdavi DeepONet case studies

Week 9 contains a dedicated [lecture](../lectures/week09_rarefied_deeponet_case_studies.pdf)
and two executable research-to-classroom labs built from the 2026 micro-step
and micro-nozzle studies.
[Lab 1](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week09/W9_Lab1_Microstep_Zonal_DeepONet_Student.ipynb)
uses all nine real DSMC step-height fields through two author-permitted,
checksummed teaching archives. Five geometries develop the model, H33/H58
select the zonal weight, and the physically separate H44/H67 file is opened
only after the architecture and selection rule are frozen. The independent
classroom MLP uses geometry and coordinates as its inputs.

Using the final published paper's numbering, the exact stored contour artifacts
available for article Figure 6 (`Kn=0.004`, `Kn=0.02`) and Figure 15 (H44,
H67) are rebuilt with a shared DSMC/NN color scale and an undistorted `L/H=5`
geometry. Figure 6 also contains `Kn=1`: its exact DSMC field is rebuilt, but
the neural panel is marked unavailable because the pinned article repository
does not contain that prediction. No field is inferred from the paper image.
The pinned article code constructs its local input patch from the target DSMC
$U,V$ field. Accordingly, these stored panels are target-assisted
reconstruction evidence. A nearest-sample target-patch baseline gives 4.40%
and 6.79% at H44/H67, versus 4.92% and 8.23% for the stored model. The separate
classroom model uses geometry and coordinates only.
A second contour set independently evaluates the frozen classroom model on
H44/H67; its vector relative errors are
**9.594%** and **11.267%**, while reverse-flow IoU is **93.27%** and
**80.49%**, respectively. See
[`results/mahdavi_deeponet/step_article_contours/`](../results/mahdavi_deeponet/step_article_contours/)
and
[`step_independent_contours/`](../results/mahdavi_deeponet/step_independent_contours/).

<p align="center">
  <a href="../results/mahdavi_deeponet/step_independent_contours/held_out_H44_independent.png">
    <img src="../results/mahdavi_deeponet/step_independent_contours/held_out_H44_independent.png" alt="Held-out H44 DSMC versus the independently trained FlowMLLab velocity model" width="100%">
  </a>
</p>


[Lab 2](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week09/W9_Lab2_Shock_Aligned_Nozzle_DeepONet_Student.ipynb)
uses compact, checksummed full-field and centerline derivatives of all 15
public micro-nozzle DSMC snapshots. It reproduces the density-POD compression
from 8 physical-coordinate modes to 2 shock-centered modes at 99% energy. The
FlowMLLab code then compares physical-coordinate and row-wise shock-aligned
field interpolation on 12 development pressures. A LOO rule selects alignment
only when shock-window error improves without increasing mean global error by
more than two percentage points, then scores density, $U$, $V$, temperature,
Mach, and pressure at 16, 25, and 30 kPa. Global, shock-window, and
density-gradient-weighted errors are stored in the machine-readable CSV. These
are retained as baselines, not the article model.

The [registered POD extension](../results/nozzle_transport/README.md) fixes two
additional errors: a wall/outlet gradient could be mistaken for the shock,
and global translation could move the throat. It compares a pressure-only
quadratic coefficient branch with trained tanh neural branches across three
seeds, using training-only registration, scaling, and POD in every development
fold. The selected polynomial model reduces mean regression error to 4.20%;
the neural ensemble gives 4.60%. Checkpoints, six-field contours, local/global
metrics, mass-flow diagnostics, and the still-difficult 30 kPa case are public.
Reproduce it with `python qa/run_nozzle_transport_validation.py --stage all`.
The three historical holdouts have already been inspected; a fresh independent
sweep is required before calling this a new blind-generalization result.

The article's throat-location result is used as a teaching target in the
lecture, but it is not presented as a regenerated FlowMLLab field: the public
repository currently contains the back-pressure DSMC sweep, not the throat
geometry sweep required to rerun that experiment.

Run `flowmllab mahdavi --root .` to validate both step archive hashes, the
file-level 5/2/2 split, the independent selection/test results, the full-field
nozzle archive, code-generated held-out metrics and figures, POD spectrum, and
article tables without retraining.

## POD-DeepONet validation result

Run `python common/run_pod_deeponet_validation.py` to reproduce the CPU study. The multi-output model uses separately scaled POD trunks so pressure cannot distort the divergence-free velocity basis. The development-only rule selects a rank-3 velocity trunk with a `(32,32)` tanh branch and a rank-3 pressure trunk with an 8-neuron branch acting on `log(Re)`. At `Re = 175, 275, 375`, three-seed ensemble velocity errors are **0.2173%**, **0.0687%**, and **0.0597%**, while direct zero-mean pressure errors are **0.2156%**, **0.1132%**, and **0.0416%**. Wall error is exactly zero and discrete divergence remains at round-off.

This result does **not** claim that the network improves the Ghia benchmark or independently validates the pressure-recovery method used to create the labels. At `Re = 100` and `400`, POD-DeepONet preserves the centerline fidelity of the educational CFD solver. Its demonstrated advantage is amortized three-field evaluation after training: approximately 2.4 ms for the three-seed ensemble versus approximately 10.3 s for a fresh CPU CFD solve in the recorded run. Exact machine-readable values, protocol, seeds, fields, and the comparison figure are in `results/pod_deeponet/`.

<p align="center">
  <a href="../results/pod_deeponet/pod_deeponet_ghia_validation.png">
    <img src="../results/pod_deeponet/pod_deeponet_ghia_validation.png" alt="FlowMLLab POD-DeepONet validation against CFD and Ghia data" width="100%">
  </a>
</p>

<p align="center"><em>Complete scientific validation figure: Ghia centerlines, blind fields, physical diagnostics, and measured cost.</em></p>

## Rules that apply to every project

- Split complete physical cases when the claim concerns a new Reynolds number, Knudsen number, wall speed, seed, or operating condition.
- Fit scalers and select models using development data only.
- Freeze architecture, rank, loss weights, stopping rules, and rejection thresholds before blind testing.
- Compare neural models with a transparent baseline using the same allowed information.
- Report local physics diagnostics alongside aggregate error norms.
- Treat a negative result as valid when the comparison is controlled and reproducible.
- Do not describe reduced teaching budgets as production convergence evidence.

## Student work and permissions

This repository contains instructor-developed teaching materials, common numerical assets, and starter notebooks. Student submissions are not included. Any student result reproduced in the associated manuscript remains subject to explicit student permission and attribution.

## Associated manuscript

**FlowMLLab: An open-source framework for reproducible computational-fluid-dynamics and scientific-machine-learning experiments**

The manuscript prepared for *AI Thermal Fluids* documents the software architecture,
numerical and ML workflow, validation contract, representative continuum and kinetic
applications, classical reduced-order-model baselines, limitations, and reuse pathway.

[Read the public FlowMLLab v1.1.0 original-software manuscript (PDF)](../manuscript/FlowMLLab_v1.1.0_Original_Software_Article.pdf).
This is an author manuscript and is not a journal version of record. Cite the software
using the version-specific Zenodo DOI below.

## Workshops, support, and consulting

FlowMLLab remains free and open source. Optional professional services are available for universities, research laboratories, instructors, and engineering teams:

- **Live workshops:** a two-hour introduction, a one-day intensive, or a multi-session program covering validated CFD, scientific machine learning, POD–DeepONet, and DSMC.
- **Technical onboarding and support:** environment setup, benchmark reproduction, dataset qualification, notebook adaptation, and troubleshooting.
- **Research consulting:** design and review of CFD-to-SciML workflows, physical validation strategies, neural-operator studies, and rarefied-flow applications.
- **Custom extensions:** integration of new physical cases, institutional datasets, validation targets, or research-lab workflows.

For workshop, support, or consulting inquiries, contact [Ehsan Roohi](mailto:roohie@umass.edu?subject=FlowMLLab%20workshop%2C%20support%2C%20or%20consulting). These services are optional and do not affect access to the MIT-licensed software or educational materials.

If FlowMLLab supports your teaching or research, you can also support its continued open-source maintenance through the **Sponsor** button at the top of this repository.

## Citation and contact

Use [CITATION.cff](../CITATION.cff) when citing the release.

Version 1.11.0 adds the [Week 1.3 optimizer laboratory](../weeks/week01_3/README.md).
Use the [GitHub release](https://github.com/Ehsan-Roohi/FlowMLLab/releases/tag/v1.11.0) for the versioned source and Python distributions.
The [v1.11.0 source archive](https://doi.org/10.5281/zenodo.24220731) is on Zenodo.
The [v1.10.0 release](https://github.com/Ehsan-Roohi/FlowMLLab/releases/tag/v1.10.0)
contains the portable Weeks 17–22 package.
The v1.10.0 source snapshot is archived at
[10.5281/zenodo.23210097](https://doi.org/10.5281/zenodo.23210097).
The preceding v1.9.1 archive remains at
[10.5281/zenodo.22941037](https://doi.org/10.5281/zenodo.22941037).
The large frozen Week 15 evidence archives remain at the v1.8.0 record,
[10.5281/zenodo.22840293](https://doi.org/10.5281/zenodo.22840293).
Version 1.5.1 remains archived at
[10.5281/zenodo.22651906](https://doi.org/10.5281/zenodo.22651906).
Version 1.4.1 remains archived at [10.5281/zenodo.22348207](https://doi.org/10.5281/zenodo.22348207).
The previous version 1.4.0 remains archived at:
[10.5281/zenodo.22315623](https://doi.org/10.5281/zenodo.22315623).
The [all-versions DOI](https://doi.org/10.5281/zenodo.22074169) points to the latest published archive.
See [CITATION.cff](../CITATION.cff) for current citation metadata. The GitHub release and archival record
contain only FlowMLLab. They do not include materials from any separate research
repository.

Ehsan Roohi  
Department of Mechanical and Industrial Engineering  
University of Massachusetts Amherst  
roohie@umass.edu

Copyright © 2026 Ehsan Roohi. Released under the MIT License; see [LICENSE](../LICENSE).
