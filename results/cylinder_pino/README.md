# Week 7 evidence: autoregressive FNO versus physics-informed FNO (PINO)

This folder compares a Fourier neural operator rolled out autonomously, trained on data only (**FNO**) or with a
matched discrete Navier–Stokes residual (**PINO**), against the existing Week-7 one-step CNN and phase-stable
decoder. The labels are the same D2Q9–TRT lattice-Boltzmann (LBM) cylinder wakes. The method follows

> D. Artemyev (2026), *Autoregressive Physics-informed Neural Operator for Prediction of Laminar Waves Behind a
> Cylinder*, Zenodo preprint, version 1, CC-BY-4.0. [doi:10.5281/zenodo.24987469](https://doi.org/10.5281/zenodo.24987469)

The preprint trains on ANSYS Fluent wakes at Re = 89.5–137.6 and tests at Re = 144.5–178.9. Its 41–64 % error
reductions hold at the two nearest unseen cases (Re = 144.5 and 151.4). Averaged over all six unseen cases, the
errors are 18 %, 11 % and 27 % lower for u, v and p. The Strouhal error is 12.0 % for the PINO and 13.5 % for the
FNO. Our setting is different: LBM labels, a 240 × 96 lattice with D = 12 cells, and Reynolds numbers 60–160.

Student notebook: [`W7_Lab3_PINO_Cylinder.ipynb`](../../notebooks/week07/W7_Lab3_PINO_Cylinder.ipynb).

## Data

Every training and test trajectory was regenerated with the `cylinder-cfd-v1` solver and settings: seed 690,
perturbation 10⁻², 22 000 steps, TRT collision and Bouzidi walls. The difference is that a snapshot is stored
**every 5th LBM step from step 0** (Δt U/D = 0.0208, 4400 frames per case) instead of every 25th step from
step 15 000. This makes the shedding onset and finer time steps available.

- **Identity with v1.** Every case that also exists in v1 (Re 60–140) matches it at the v1 steps, with a maximum
  absolute difference of exactly 0.0 ([`dense_residual_audit.json`](dense_residual_audit.json)).
- **Size and location.** The dense files are 1.2 GB per case. They stay on AICR
  (the project workspace on AICR scratch) and are not published. [`manifest.json`](manifest.json)
  lists their sizes and SHA256.
- **Splits.** The split is that of the CNN:

| Role | Re |
| --- | --- |
| development (training) | 60, 80, 90, 110, 120, 140 |
| validation (λ and checkpoint selection) | 100 |
| interpolation test | 95, 105 |
| extrapolation test | 150, 160 |

## What the Navier–Stokes residual means on LBM labels

The residual is the nondimensional incompressible system: continuity, and x/y momentum with ν = 1/Re. Space uses
second-order central differences (h = 1/12, periodic in y as in the LBM). The newest state uses a BDF time
derivative. The residual is evaluated on the fluid at least two cells from the cylinder and three columns from the
x boundaries.

The LBM labels do not satisfy it. At Re = 100 the RMS residual of the labels, relative to the convective
acceleration, is:

| model step (LBM steps) | BDF order | x-momentum | y-momentum |
| --- | --- | --- | --- |
| 5 | 2 | 5.83 % | 2.45 % |
| 25 | 1 | 8.03 % | 9.49 % |
| 25 | 2 | 5.98 % | 3.42 % |
| 25 | 4 | 5.85 % | 2.75 % |
| 50 | 1 | 12.6 % | 18.2 % |
| 50 | 2 | 7.44 % | 8.56 % |

The continuity residual is 3.05 % of |∂u/∂x| + |∂v/∂y| at every step size.

Making the step five times smaller barely lowers the x-momentum floor (5.98 % to 5.83 %) and lowers the
y-momentum floor by about a quarter (3.42 % to 2.45 %). So most of the floor is **spatial and LBM-related**, not
a time-sampling error: the LBM is weakly compressible (Ma ≈ 0.087), uses a different discretization, and resolves the
cylinder with only 12 cells. At the model step of 25 LBM steps, BDF2 adds only 0.15 / 0.97 points over the floor;
BDF1 would add 2.2 / 7.0.

A residual driven to zero would therefore pull the model away from its labels. As in the preprint (its eq. 9), the
PINO instead **matches** residuals. The loss compares the residual of the prediction, built on the same history,
with the residual of the reference state, normalized per equation:

λ · ⟨|R(ŝ) − R(s)|²⟩ / ⟨|R(s)|²⟩

The physics term therefore adds gradient, Laplacian and nonlinear structure to the data error, rather than an
incompressibility target that the labels themselves miss. Figure:
[`dense_residual_audit.png`](dense_residual_audit.png), which also shows the probe signal through onset.

## Models and training

- **Network.** Both models are the same FNO:
  - history of H = 4 states (u, v, p) plus x/D, y/D, standardized Re and the solid mask;
  - width 48, 4 Fourier layers, 16 y-modes (both signs) and 24 x-modes, x zero-padded by 8;
  - 14 170 995 parameters.

  The output is an increment on the fluid only, so solid cells keep the physical value zero.
- **Model step.** 25 LBM steps (Δt U/D = 0.104), the v1 frame spacing. Training windows start at every dense frame
  from LBM step 1000.
- **Optimization.** AdamW with a one-cycle learning rate (peak 10⁻³), batch 16, 30 000 iterations, gradient
  clipping at 1.
- **Pushforward.** Depth k is drawn uniformly from 0..k_max. k_max = 0 for the first 15 % of iterations, then
  rises to 6; unrolled steps carry no gradient.
- **Residual.** BDF2.
- **Seeds and λ grid.** Three seeds each for FNO (λ = 0) and PINO λ ∈ {0.001, 0.003, 0.01, 0.05, 0.2, 1}, i.e.
  21 runs.
- **Compute.** 41–54 min per run, packed 3–4 per RTX PRO 6000 GPU on AICR.
- **Checkpoint selection.** Every 2000 iterations, on Re = 100 only, using the mean of the vorticity error of the
  277-frame limit-cycle rollout and the 360-frame onset rollout.
- **λ selection.** λ is chosen with the same score, averaged over seeds ([`selection.json`](selection.json),
  `qa/select_cylinder_pino_lambda.py`):

| run group | Re = 100 score, mean [min–max] over 3 seeds |
| --- | --- |
| FNO | 0.148 [0.116–0.191] |
| PINO λ = 0.001 | 0.097 [0.092–0.104] |
| **PINO λ = 0.003 (selected)** | **0.073 [0.065–0.082]** |
| PINO λ = 0.01 | 0.090 [0.068–0.111] |
| PINO λ = 0.05 | 0.105 [0.096–0.117] |
| PINO λ = 0.2 | 0.115 [0.106–0.124] |
| PINO λ = 1 | 0.247 [0.197–0.341] |

The optimum lies inside the grid, but the λ = 0.003 and λ = 0.01 seed ranges overlap. λ = 1 makes the physics term
dominate and is clearly worse. Re = 100 was used for both choices, so it is a validation case, not a test.

**How the grid grew.** The grid first held λ ∈ {0.01, 0.05, 0.2, 1}. After the corrected (second-round, see
below) FNO and PINO runs on that grid were evaluated, λ = 0.01 had the best Re = 100 score at the lower edge of the grid, so
λ = 0.001 and 0.003 were added. The reason for the extension was this validation edge. However, the test-case
numbers of the existing runs had already been computed and seen at that point, so the selection is not blind in
the strict sense. The selection rule itself (lowest mean Re = 100 score) never changed.

**Provenance.** A first round of the same 15 runs (FNO and λ = 0.01, 0.05, 0.2, 1) applied the solid mask in
normalized units. As a result, the cylinder interior decoded to the field mean, and the finite-difference vorticity
next to the wall showed an artificial error of about 35 % from the first frame. The u, v and p errors were below
0.1 %. All those runs were discarded. The mask is now applied in physical units and every run above was retrained.

## Protocols and metrics

Both protocols seed four true frames, then run the model autonomously; no LBM data enters after the seed.

- **Limit cycle.** The v1 frames at LBM steps 15 000–15 075 seed 277 future frames, the decoder's protocol.
- **Onset.** Frames from LBM step 2400 (tU/D = 10, nearly steady wake) seed 360 future frames. These run through
  onset, which reaches 10 % of the saturated probe amplitude at step ≈ 4600 for Re = 95–105 and ≈ 3240 for
  Re = 150–160, then through growth and saturation. This follows the preprint's idea of seeding before onset, but the
  preprint seeds just after start-up and runs 60 steps, while this rollout runs 360.

Metrics:

- the Week-7 vorticity relative L2 error over the fluid: global, worst frame, and first 60 frames;
- the preprint's per-field mean relative L2 of u, v and p;
- a probe Strouhal number from v at (x, y) = (4D, 0) downstream of the centre.

The Strouhal spectrum is zero-padded, and its bin is ≈ 0.0022 (≈ 1.2 % of St). Every FNO, PINO and decoder Strouhal
number is within one bin of the LBM value (the diverging CNN has no shedding peak), so the Strouhal number does not separate the models. The Week-7 gates are
global and worst-frame vorticity < 15 % and Strouhal error < 2 %. Note that the decoder's own evidence
compares its fitted frequency with the long-record LBM Strouhal number, whereas here both come from the same
277-frame probe spectrum. With one bin ≈ 1.2 %, the Strouhal criterion passes for every FNO and PINO run, so the
gate counts below are decided by the two vorticity criteria.

The CNN and the decoder only ever saw saturated v1 frames, while FNO and PINO also trained on transients. Their onset
results are therefore partly out of distribution, and the decoder, a limit-cycle model for 90 ≤ Re ≤ 140, is not
run for onset or for Re = 150 and 160. Its limit-cycle numbers reproduce
[`phase_stable_metrics.json`](../cylinder_phase/phase_stable_metrics.json) exactly.

## Results

Global vorticity relative L2 error, given as the mean over 3 seeds [min–max]
([`pino_metrics.json`](pino_metrics.json), [`rollout_frame_errors.csv`](rollout_frame_errors.csv)):

| Re (role) | protocol | FNO | PINO λ = 0.003 | phase-stable decoder | fed-back CNN | persistence |
| --- | --- | --- | --- | --- | --- | --- |
| 95 (interp.) | limit cycle | 6.9 % [6.1–7.5] | **4.9 % [4.0–5.9]** | **4.28 %** | diverges | 85.6 % |
| 105 (interp.) | limit cycle | 7.5 % [6.5–8.5] | **5.1 % [4.1–6.2]** | **4.63 %** | diverges | 89.5 % |
| 150 (extrap.) | limit cycle | 11.6 % [10.0–12.8] | **8.5 % [7.9–9.6]** | — | diverges | 99.2 % |
| 160 (extrap.) | limit cycle | 14.3 % [13.4–15.7] | 13.7 % [13.4–14.1] | — | diverges | 101 % |
| 95 (interp.) | onset | 21.3 % [17.0–29.2] | **9.7 % [7.4–11.8]** | — | diverges | 52.1 % |
| 105 (interp.) | onset | 21.6 % [15.0–30.0] | **9.1 % [7.6–11.7]** | — | diverges | 56.4 % |
| 150 (extrap.) | onset | 44.7 % [33.8–55.4] | 33.9 % [26.1–44.3] | — | diverges | 68.4 % |
| 160 (extrap.) | onset | 55.8 % [42.0–67.1] | 40.8 % [32.4–51.2] | — | diverges | 70.3 % |
| 100 (valid.) | limit cycle | 7.2 % [6.1–7.7] | 5.0 % [4.1–5.9] | 6.04 % | diverges | 87.8 % |
| 100 (valid.) | onset | 22.3 % [17.0–30.4] | 9.6 % [7.1–12.4] | — | diverges | 54.4 % |

**Week-7 gates passed** (seeds out of 3). The fed-back CNN exceeds 60 % within the first 60 frames in every case:

| Re | PINO | FNO |
| --- | --- | --- |
| 95 | 3/3 | 2/3 |
| 105 | 3/3 | 2/3 |
| 150 | 3/3 | 0/3 |
| 160 | 0/3 | 0/3 |

**Paper-style per-field errors** at Re = 95, limit cycle, shown as mean u / v / p relative L2 over the full
horizon:

| model | u | v | p |
| --- | --- | --- | --- |
| PINO | 0.45 % | 2.47 % | 3.19 % |
| FNO | 0.75 % | 4.14 % | 6.66 % |

## Reading the results

1. **The physics term helps mainly at long horizons and through onset.**
   - At interpolation Reynolds numbers, the PINO's limit-cycle error is about 30 % lower than the FNO's, and the
     seed ranges barely touch.
   - The onset error is roughly halved, and the seed ranges do not overlap.
   - Over the first 60 limit-cycle frames the FNO is slightly better: 2.4 % [2.2–2.7] against 2.6–2.8 %
     [2.0–3.4].
2. **In extrapolation the gain shrinks and becomes uncertain.**
   - At Re = 150 the limit-cycle error is 8.5 % against 11.6 %, with no overlap. The onset ranges overlap.
   - At Re = 160 the limit-cycle ranges overlap (13.7 % against 14.3 %), and the onset means differ but the
     ranges overlap.
   - This matches the preprint, where the benefit is largest next to the training range.
3. **On the limit cycle, the phase-stable decoder is still slightly better on the mean.** It scores 4.28 % and
   4.63 % against 4.9 % [4.0–5.9] and 5.1 % [4.1–6.2] at Re = 95 and 105, inside the PINO seed range, but it
   assumes a limit cycle. Of the models here, only the FNO and the PINO also forecast the onset and extrapolate,
   and the PINO does both more accurately.
4. **λ is weakly determined.** The test-set ablation, below, is reported only for transparency and was not used
   to choose λ. λ = 0.05 would have done better on the extrapolation onset, and λ = 0.003 does better on
   interpolation.

| group | 95 LC | 95 onset | 105 LC | 105 onset | 150 LC | 150 onset | 160 LC | 160 onset |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FNO | 6.9 | 21.3 | 7.5 | 21.6 | 11.6 | 44.7 | 14.3 | 55.8 |
| λ = 0.001 | 5.8 | 12.9 | 6.3 | 12.7 | 9.2 | 29.4 | 13.8 | 36.6 |
| λ = 0.003 | 4.9 | 9.7 | 5.1 | 9.1 | 8.5 | 33.9 | 13.7 | 40.8 |
| λ = 0.01 | 6.2 | 11.9 | 6.2 | 10.9 | 8.8 | 25.8 | 12.9 | 31.3 |
| λ = 0.05 | 8.8 | 12.4 | 8.8 | 11.6 | 10.5 | 15.5 | 13.8 | 21.1 |
| λ = 0.2 | 11.7 | 11.4 | 11.4 | 11.8 | 12.9 | 23.5 | 14.8 | 26.1 |
| λ = 1 | 15.9 | 32.6 | 16.5 | 32.8 | 17.9 | 34.7 | 18.9 | 37.0 |

(Mean global vorticity error in %, three seeds; LC = limit cycle.)

## Figures

All figures have white backgrounds, PNG and vector PDF versions, and use lines, contours and markers only.

- [`pino_limit_cycle_errors`](pino_limit_cycle_errors.png): vorticity error against forecast time; the bands are
  the seed min–max and the dashed horizontal line is the 15 % gate.
- [`pino_onset_errors`](pino_onset_errors.png): the same for the onset protocol.
- [`pino_onset_probe`](pino_onset_probe.png): the probe v/U through onset at Re = 95 and 160, for seed 0. Seed 0
  was fixed in advance, but at Re = 95 it happens to be the best PINO seed (7.4 %) and the worst FNO seed (29.2 %),
  so this figure flatters the PINO; the error figures show all seeds.
- [`pino_re095_vorticity`](pino_re095_vorticity.png): LBM, FNO and PINO (seed 0 each) vorticity, and their
  errors, at frames 60 and 277 at Re = 95.
- [`pino_strouhal`](pino_strouhal.png): the probe Strouhal number against Re, within one spectral bin.
- [`dense_residual_audit`](dense_residual_audit.png): the residual floor of the labels and the probe signal through
  onset.

## Reproduce

All heavy steps ran on AICR; the figures were redrawn locally from the reduced files.

```
python qa/generate_cylinder_dense_dataset.py --output DENSE --reynolds RE   # one LBM case per call
python qa/generate_cylinder_dense_dataset.py --output DENSE --manifest-only
python qa/audit_cylinder_dense_residual.py --dense DENSE --v1 V1 --output AUDIT
python qa/train_cylinder_pino.py --dense DENSE --output RUN --lam 0.003 --seed 0 --onset-seed-step 2400 --onset-frames 360
python qa/select_cylinder_pino_lambda.py --training results/cylinder_pino/training
python qa/evaluate_cylinder_pino.py --dense DENSE --v1 V1 --runs RUN ... --onset-seed-step 2400 --onset-frames 360 \
    --output results/cylinder_pino --figure-runs fno_s0 pino_l0.003_s0
python qa/plot_cylinder_pino.py
```

`training/*/training.json` holds each run's arguments, normalizer, validation curve and selected iteration. The
21 checkpoints (`model.pt`, 57 MB each) are not committed; [`checkpoints.sha256`](checkpoints.sha256) lists them as
they are stored on AICR under `runs/v2/`. AICR scratch is not permanent storage.

## Limits

- **Labels.** They are an educational LBM, not DNS: weakly compressible, D = 12 cells. The grid study in
  [`cylinder_grid_convergence`](../cylinder_grid_convergence/README.md) fails the formal GCI gate. The residual floor
  above is a property of these labels.
- **Sample size.** One geometry, five test or validation Reynolds numbers and three seeds per model. The seed
  spread is shown everywhere; no significance test is implied.
- **Selection.** λ and the checkpoints were selected on Re = 100 only. λ = 0.003 and λ = 0.01 are not separable
  within the seed spread.
- **Unpublished data.** The time-dense data are not published, so the training cannot be rerun from public files.
  The v1 frames used in the limit-cycle protocol are public and identical.
