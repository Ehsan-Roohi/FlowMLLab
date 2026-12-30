# Week 2 — Supervised learning and rarefaction

[Course home](../../README.md) · [All weeks](../README.md) · [← Week 1.3](../week01_3/README.md) · [Week 2.1 →](../week02_1/README.md)

Gases that slip, learning from data, and when not to trust a model.

![Week 2 synthetic response across Knudsen regimes and accommodation coefficients](../../assets/week02_synthetic_response.png)

## Lecture and notebooks

**Slides:** [Lecture 2 slides, PDF](../../lectures/slides/week02_slides.pdf) · [PowerPoint with speaker notes](../../lectures/slides/week02_slides.pptx)

**Lecture note:** [Week 2 lecture note](../../lectures/week02_supervised_learning_rarefaction.pdf)

**Start here:** the slides first, then the notebook. The notebook is Coding Lab 1; Section 13 lists what to submit.

**Revised 29 December 2026.** The slides are new. The lecture note and the notebook were revised together.

| Notebook | Read | Run / setup |
| --- | --- | --- |
| Supervised learning and rarefaction | [Open notebook](../../notebooks/week02/AI_in_Fluids_Week2_Colab_Expanded.ipynb) | [Open in Colab](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week02/AI_in_Fluids_Week2_Colab_Expanded.ipynb) |

## What you will work on

- Part 2A: mean free path, Knudsen number, slip in Couette and microchannel flow, a synthetic dataset
- Part 2B: continuum, slip, transition and free-molecular regimes
- Part 2C: splitting and scaling data, data leakage, overfitting; one neuron by hand; choosing a learning rate; polynomial, nearest neighbors and a neural network inside and outside the training range

## Suggested route

Complete Week 1 Python and the Keras readiness checklist. Work through Parts 2A, 2B and 2C in order. The neuron by hand (Sections 9.1-9.2) and the learning-rate experiment (Section 9.6) belong to Coding Lab 1; the appendix on the Adam optimizer is optional. Then take [Week 1.3 optimizers](../week01_3/README.md) or continue to Week 3/4 according to the [learning path](../../START_HERE.md#learning-order-and-optional-branches).

## Experiment and results

**Problem:** Predict response across Knudsen number and accommodation.<br>
**CFD / data:** Synthetic teaching equation; no CFD/DSMC run.<br>
**Learning method:** cubic polynomial (ridge regression), nearest neighbors and a 4-32-32-1 neural network, compared inside and outside the training range.



The Week-2 notebook's synthetic response illustrates how Knudsen number and
accommodation affect the learning problem. This is a teaching equation, not a
CFD/DSMC result. [Run the lab](../../notebooks/week02/AI_in_Fluids_Week2_Colab_Expanded.ipynb)

---

[Course home](../../README.md) · [All weeks](../README.md) · [← Week 1.3](../week01_3/README.md) · [Week 2.1 →](../week02_1/README.md)
