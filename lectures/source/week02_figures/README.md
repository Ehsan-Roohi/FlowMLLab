# Figures of Week 2

Made on 29 December 2026 for the Lecture 2 slides and the Week 2 lecture note.

1. `kinetic.py` solves plane Couette flow with the linearized BGK equation for fully accommodating walls and writes `kinetic.npz`. Check: the slip length extrapolated from the middle of the gap at Kn = 0.01 is 1.1465 mean free paths; the known BGK value is 1.1466.
2. `run_nb.py` executes the Week 2 notebook in an empty folder, saves it with its outputs, and writes the arrays of that run to `nb.npz` and `nb.json` (through `dump_cell.py`).
3. `figs.py` draws all figures from these files.

```bash
python kinetic.py
python run_nb.py ../../../notebooks/week02/AI_in_Fluids_Week2_Colab_Expanded.ipynb out.ipynb nb.npz
python figs.py
```

Needs numpy, matplotlib, pandas, scikit-learn, tensorflow, nbclient and, for the same font, `font-source-sans-pro`. The training results change a little with the TensorFlow version and the computer.
The PNG files here are the ones used by the lecture note.
