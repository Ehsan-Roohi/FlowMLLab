# Week 2: a rarefied gas, three models, and the training range

[Open the student notebook in Colab](https://colab.research.google.com/github/Ehsan-Roohi/FlowMLLab/blob/main/notebooks/week02/AI_in_Fluids_Week2_Colab_Expanded.ipynb) | [Slides](../../lectures/slides/week02_slides.pdf) | [Lecture note](../../lectures/week02_supervised_learning_rarefaction.pdf)

The notebook runs alone: it does not download the repository. Run it from top to
bottom with the default settings first. Three cells train networks and take a few
minutes each on a CPU; they print their progress.

| Part | Sections | Content |
| --- | --- | --- |
| 2A | 1-3 | mean free path, Knudsen number, slip in Couette and microchannel flow, 5000 synthetic cases |
| 2B | 4 | flow regimes |
| 2C | 5-12 | split, scaling, data leakage, errors, overfitting; one neuron by hand; choice of the learning rate; polynomial, nearest neighbors and network inside and outside the training range |
| Submit | 13 | Coding Lab 1 |
| Optional | Appendix | the Adam optimizer in detail, more experiments |

The target is a synthetic teaching formula, not a measured or validated flow.
The saved outputs come from a CPU run of the whole notebook on 29 December 2026.
The figures of the slides and of the lecture note are made by the scripts in
[`lectures/source/week02_figures`](../../lectures/source/week02_figures/README.md).

`qa/improve_week02_student_path.py` and `qa/validate_week02_student_path.py` belong to the
earlier version of this notebook. Do not run them on the current one.
