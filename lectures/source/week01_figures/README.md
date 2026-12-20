# Figures of the Week 1 lecture note

From this directory, with NumPy and Matplotlib installed:

    python build_figures.py

The figures are written to `../week01_assets/` and the LaTeX source reads them from there.

- The cavity fields at several Reynolds numbers are read from `results/cavity_highre_ghia/` in this repository, and the benchmark points from `references/ghia/`.
- `data/notebook03_re100.npz` holds the fields of the executed Notebook 03 (Re = 100, 65 x 65 grid). The validation figure uses them.
- `data/notebook02_curves.npz` holds the measured curves of the executed Notebook 02. The [TensorFlow guide](../week01_tensorflow/README.md) uses them.
- `figstyle.py` holds the colors and the contour helper. Contour levels are chosen so that each color covers about the same area.

The figures use Times New Roman from `C:/Windows/Fonts`.
