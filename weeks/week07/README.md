# Week 7 — Unsteady cylinder wakes

[Course home](../../README.md) · [All weeks](../README.md) · [← Week 6](../week06/README.md) · [Week 7.1 →](../week07_1/README.md)

LBM, vortex shedding and autonomous surrogates.

![Re 105 cylinder wake with LBM reference, one-step CNN prediction and signed vorticity error](../../docs/assets/showcase/week07-cylinder-vorticity.png)

All three panels show the same retained Re = 105 frame at tU∞/D = 77.29. The CNN predicts the next frame from four preceding LBM frames. Signed error is the CNN minus the reference as a percentage of the reference vorticity RMS over the displayed fluid region. [One-step CNN protocol](../../results/cylinder_cnn/README.md). The long-horizon forecast below uses a separate Re = 95 trajectory.

## Lecture and notebooks

**Lecture:** [Lecture 7](../../lectures/week07_cylinder_lbm_neural_surrogate.pdf)

| Notebook | Read | Run / setup |
| --- | --- | --- |
| Lattice-Boltzmann cylinder wakes | [Open notebook](../../notebooks/week07/W7_Lattice_Boltzmann_Cylinder_Student.ipynb) | [Open in Colab](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week07/W7_Lattice_Boltzmann_Cylinder_Student.ipynb) |
| Modal forecasting | [Open notebook](../../notebooks/week07/W7_Lab2_Modal_Forecasting.ipynb) | [Open in Colab](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week07/W7_Lab2_Modal_Forecasting.ipynb) |
| FNO and physics-informed FNO (PINO) | [Open notebook](../../notebooks/week07/W7_Lab3_PINO_Cylinder.ipynb) | [Open in Colab](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week07/W7_Lab3_PINO_Cylinder.ipynb) |

## What you will work on

- Lattice-Boltzmann mechanics
- Cylinder-wake regimes and CFD verification
- Educational unsteady field learning

## Suggested route

Read the lecture, then work through the notebooks in the listed order. Read each notebook’s setup instructions before running its cells; use the figures and evidence below to interpret the results.

## Experiment and results

**Problem:** Predict future cylinder-wake vorticity.<br>
**CFD / data:** FlowMLLab D2Q9–TRT lattice Boltzmann solver (LBM).<br>
**Learning methods:** A one-step CNN and a separate phase-stable Fourier decoder for long-horizon forecasts.



[Watch the LBM/decoder wake animation](../../results/cylinder_phase/re095_phase_stable_lbm_vs_decoder.webp)

Four initial fields seed **277 autonomous future frames** at unseen **Re = 95**,
with **4.281% global vorticity error** against educational LBM labels.
The grid study passes practical fine-pair limits but fails the formal
asymptotic/GCI gate; these labels are not high-fidelity DNS.
[Video](../../results/cylinder_phase/re095_phase_stable_lbm_vs_decoder.mp4)
· [Model evidence](../../results/cylinder_phase/README.md)
· [Grid study](../../results/cylinder_grid_convergence/README.md)

Continue with the [modal forecasting lab](../../notebooks/week07/W7_Lab2_Modal_Forecasting.ipynb)
and its [reproducible evidence](../../results/modal_labs/README.md).
The [Re100 D40 dataset](../../results/cylinder_d40/README.md) provides force histories,
final fields and a three-grid comparison. A separate
[frozen-model Re115 evaluation](../../results/cylinder_re115_evaluation/README.md)
reports 3.17% global vorticity error, with sampling and pressure limitations.

### Physics-informed neural operator

Following Artemyev's autoregressive PINO preprint
([Zenodo, 2026, doi:10.5281/zenodo.24987469](https://doi.org/10.5281/zenodo.24987469)), a Fourier neural operator
is rolled out autonomously and trained on the same LBM cases. It is trained either on data alone (FNO) or with a
discrete Navier–Stokes residual that is *matched* to the residual of the reference state (PINO). The labels have a
residual floor of their own, about 6 % in x-momentum, so the residual is matched rather than driven to zero.

All results are means over three seeds:

- **Interpolation, limit cycle.** At the unseen Re = 95 and 105, over the same 277 frames, the PINO's vorticity
  error is 4.9 % and 5.1 %, against 6.9 % and 7.5 % for the FNO and 4.28 % and 4.63 % for the decoder.
- **Interpolation, onset.** From a nearly steady wake through the onset of shedding, it is about 9–10 %, against
  about 21 % for the FNO. The decoder cannot be run for onset.
- **Extrapolation (Re = 150, 160).** The gain shrinks, and at Re = 160 it lies within the seed spread.

[Model evidence and limits](../../results/cylinder_pino/README.md)
· [Error versus forecast time](../../results/cylinder_pino/pino_limit_cycle_errors.png)
· [Onset probe](../../results/cylinder_pino/pino_onset_probe.png)

---

[Course home](../../README.md) · [All weeks](../README.md) · [← Week 6](../week06/README.md) · [Week 7.1 →](../week07_1/README.md)
