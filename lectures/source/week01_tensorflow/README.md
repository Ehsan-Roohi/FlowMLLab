# TensorFlow and Keras companion

This guide follows Week 1 Notebook 02.

From this directory, install NumPy, SciPy, Matplotlib, Pillow, ReportLab and PyMuPDF, then run:

    python build_figures.py
    python build_guide.py
    python validate_pdf.py

The PDF is written to `lectures/week01_02_tensorflow_keras.pdf`.

The text is in `week01_02_tensorflow_guide.md`. Display equations are drawn with Matplotlib while the PDF is built. The figures named "measured" use the curves of the executed Notebook 02, stored in `../week01_figures/data/notebook02_curves.npz`. To record them again after the notebook changes, run this in an environment with TensorFlow:

    python dump_notebook_data.py ../../../notebooks/week01/02_tensorflow_for_ai_fluids.ipynb ../week01_figures/data/notebook02_curves.npz

The fonts are Times New Roman for text and Consolas for code. Windows defaults to `C:/Windows/Fonts`. On another system, set `FLOWMLLAB_FONT_DIR` to the directory that contains your licensed `times.ttf`, `timesbd.ttf`, `timesi.ttf`, `timesbi.ttf` and `consola.ttf`; `build_figures.py` reads the Windows folder directly. Fonts are embedded in the PDF and are not stored in this repository. A missing font stops the build.

`validate_pdf.py` checks the fonts, the twenty section headings, the internal links and the HTTPS links, and writes `format_validation.json`. Look at the rendered pages in `pdf_qa/` for the layout.
