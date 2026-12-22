# Week 1 — Numerical foundations

<!-- cavity-seven-re -->
Separate follow-on notebooks cover [all seven Ghia Reynolds numbers](../../notebooks/week04/W4_Lab5_All_Re_Ghia_Validation.ipynb) and [CPU profile-surrogate optimization and depth](../../notebooks/week04/W4_Lab6_Ghia_Profile_Optimizer_Depth.ipynb). Earlier notebook cells and outputs are preserved. [Benchmark data](../../references/ghia/README.md) · [Measured results](../../results/cavity_ghia_allre/README.md) · [Research ideas and sources](../../docs/CAVITY_RESEARCH_ROADMAP.md).
<!-- /cavity-seven-re -->

[Course home](../../README.md) · [All weeks](../README.md) · [Week 1.1 →](../week01_1/README.md)

Python, numerical methods and CFD validation.

![Re = 400 cavity streamlines and two Ghia velocity centerline comparisons](../../docs/assets/showcase/week01-cavity-streamlines.png)

[View the original CFD and Ghia centerline comparison](../../results/article_figures/fig02_cavity_benchmark.png).

## Lecture and notebooks

**Slides:** [Lecture 1 slides, PDF](../../lectures/slides/week01_slides.pdf) · [PowerPoint with speaker notes](../../lectures/slides/week01_slides.pptx)

**Lecture note:** [Week 1 lecture note](../../lectures/week01_numerical_foundations.pdf)

**Discovery Challenge 01 — Where will the vortex move?** Before slide 3 or page 2 of the note, pause at slides 2A–2B and open [Notebook 03](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week01/03_cavity_ghia.ipynb) at the start of Section 1. Predict two vortex heights on your own, then ask ChatGPT or Claude for two models. Choose one before revealing the stored CFD. This optional 10–15 minute activity needs no extra simulation or separate submission. (Updated 22 December 2026)

**Start here:** the slides first, then Notebook 01, Notebook 02 and Notebook 03. Each notebook ends with a short "What to submit" list. Work marked optional is extra practice.

**Revised 20 December 2026.** The slides are new. The lecture note, the TensorFlow guide and the three notebooks were revised together.

| Notebook | Read | Run / setup |
| --- | --- | --- |
| Python for CFD and AI | [Open notebook](../../notebooks/week01/01_python_for_cfd_ai_fluids.ipynb) | [Open in Colab](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week01/01_python_for_cfd_ai_fluids.ipynb) |
| TensorFlow for AI in fluids | [Open notebook](../../notebooks/week01/02_tensorflow_for_ai_fluids.ipynb) | [Open in Colab](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week01/02_tensorflow_for_ai_fluids.ipynb) |
| Cavity CFD and Ghia validation | [Open notebook](../../notebooks/week01/03_cavity_ghia.ipynb) | [Open in Colab](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week01/03_cavity_ghia.ipynb) |

### Notebook 02: TensorFlow self-study route

**Companion PDF:** [TensorFlow and Keras for AI in Fluids](../../lectures/week01_02_tensorflow_keras.pdf). Read the guide alongside the notebook. It starts from one neuron and a hand calculation, then builds a small network and explains training, validation and test data. Optional experiments change the data counts, the network size, the activation, the batch size and the learning rate.

The lab explains tensor axes and precision, catches silent broadcasting errors, derives and verifies loss gradients, and separates training, validation and test data in a small Keras experiment. Analytic velocity/vorticity fields and a parallel-plate momentum balance connect the programming steps to fluid mechanics. Guided checkpoints, self-check hints and troubleshooting accompany the runnable examples.

The notebook generates its own demonstration data and runs on a CPU. Open it through the Colab link above and check its **2026-12-20** revision label; an older Google Drive copy will not update automatically. Keep your existing work separately.

**Continue the Keras experiment:** [Week 1.3 — Optimizers for Scientific Machine Learning with TensorFlow and Keras](../week01_3/README.md) resumes the sine example after Notebook 02 and Week 2 data-protocol practice, and compares optimizers on more demanding analytic functions. [Open the Week 1.3 notebook in Colab](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week01_3/W1_3_Keras_Optimizers.ipynb).

**Moving to Week 2:** finish Sections 1–8, 9.1 and 9.5 and the readiness checklist at the end of Notebook 02. If you can identify input/target shapes, perform a gradient update and explain the three data roles, continue to [AI in Fluids — Week 2](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week02/AI_in_Fluids_Week2_Colab_Expanded.ipynb). Its first sections revisit a neuron and one update. The channel-residual and convolution examples can be revisited alongside later topics.

**Module guides:** [Week 1 labs](../../notebooks/week01/)

## What you will work on

- Eulerian fields, nondimensionalization, boundary conditions
- Python/NumPy/TensorFlow for scientific work
- Numerical convergence versus validation

## Suggested route

Start with Python, then Notebook 02 for TensorFlow/Keras and Notebook 03 for cavity validation. Continue to [Week 2](../week02/README.md) for regression, scaling and data splits before the more demanding [Week 1.3 optimizer comparison](../week01_3/README.md). Weeks 1.1 and 1.2 are optional software-verification and numerical-method branches.

## Experiment and results

**Problem:** Lid-driven cavity benchmark.<br>
**CFD / data:** FlowMLLab finite-difference streamfunction–vorticity Navier–Stokes solver.<br>
**Learning method:** Notebook 02 trains introductory TensorFlow/Keras examples on analytic teaching data. The cavity benchmark in notebook 03 uses no neural network; CFD is checked against Ghia centreline data.



Start with a numerical solution and an independent benchmark: cavity fields,
centerlines and Ghia comparisons establish what a useful training label means.
[Figure contract](../../ARTICLE_FIGURE_MAP.md)

---

[Course home](../../README.md) · [All weeks](../README.md) · [Week 1.1 →](../week01_1/README.md)
