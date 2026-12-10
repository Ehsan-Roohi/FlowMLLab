"""Build the compact README animation from retained blind-case evidence."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import SymLogNorm
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flowmllab.demo import available_blind_reynolds, load_blind_demo_case


def main() -> None:
    cases = [load_blind_demo_case(value, ROOT) for value in available_blind_reynolds(ROOT)]
    output = ROOT / "assets" / "flowmllab_blind_demo.gif"
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "figure.facecolor": "white",
        }
    )
    # Fixed colour limits across all blind cases keep the frames comparable and the layout still.
    field_limit = max(max(float(np.max(c.reference_speed)), float(np.max(c.prediction_speed)))
                      for c in cases)
    pressure_limit = max(max(float(np.max(np.abs(c.reference_p))), float(np.max(np.abs(c.prediction_p))))
                         for c in cases)
    pressure_norm = SymLogNorm(linthresh=0.02, vmin=-pressure_limit, vmax=pressure_limit, base=10)
    first = cases[0]
    extent = [float(first.x[0]), float(first.x[-1]), float(first.y[0]), float(first.y[-1])]
    figure, axes = plt.subplots(2, 2, figsize=(9.0, 7.6), layout="constrained")
    images = {}
    panels = (
        (axes[0, 0], "reference_speed", "(a) CFD speed", "viridis", None),
        (axes[0, 1], "prediction_speed", "(b) POD–DeepONet speed", "viridis", None),
        (axes[1, 0], "reference_p", "(c) CFD pressure", "RdBu_r", pressure_norm),
        (axes[1, 1], "prediction_p", "(d) POD–DeepONet pressure", "RdBu_r", pressure_norm),
    )
    for axis, key, title, cmap, norm in panels:
        # Bilinear shading is display only; the retained arrays are not resampled or changed.
        options = {"norm": norm} if norm is not None else {"vmin": 0.0, "vmax": field_limit}
        images[key] = axis.imshow(getattr(first, key), origin="lower", extent=extent, cmap=cmap,
                                  interpolation="bilinear", **options)
        axis.set_title(title)
        axis.set_aspect("equal")
        axis.set_xticks(np.linspace(0, 1, 6))
        axis.set_yticks(np.linspace(0, 1, 6))
    for axis in axes[1]:
        axis.set_xlabel("$x/L$")
    for axis in axes[:, 0]:
        axis.set_ylabel("$y/L$")
    for axis in axes[0]:
        axis.tick_params(labelbottom=False)
    for axis in axes[:, 1]:
        axis.tick_params(labelleft=False)
    speed_bar = figure.colorbar(images["prediction_speed"], ax=axes[0, :].tolist(), shrink=0.95,
                                pad=0.02, label=r"$|\mathbf{u}|/U_{lid}$")
    speed_bar.set_ticks([t for t in np.arange(0, 1.01, 0.2) if t <= field_limit])
    pressure_bar = figure.colorbar(images["prediction_p"], ax=axes[1, :].tolist(), shrink=0.95,
                                   pad=0.02, label="Pressure (symmetric log)")
    ticks = [t for t in (-1, -0.1, -0.02, 0, 0.02, 0.1, 1) if abs(t) <= pressure_limit]
    pressure_bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
    pressure_bar.ax.minorticks_off()
    label = figure.suptitle("", fontsize=13)

    def render(frame: int):
        case = cases[frame]
        for key, image in images.items():
            image.set_data(getattr(case, key))
        # Small frame label identifies the blind case; error norms belong in the README caption.
        label.set_text(f"Blind case Re = {case.reynolds:g}")
        return tuple(images.values())

    animation = FuncAnimation(
        figure,
        render,
        frames=len(cases),
        interval=1800,
        repeat=True,
        blit=False,
    )
    temporary_output = output.with_name(f"{output.stem}.tmp{output.suffix}")
    animation.save(temporary_output, writer=PillowWriter(fps=1), dpi=155)
    temporary_output.replace(output)
    plt.close(figure)
    for case in cases:  # caption numbers removed from the image
        print(f"Re={case.reynolds:g}: velocity L2={100 * case.relative_l2_uv:.4f}%, "
              f"pressure L2={100 * case.relative_l2_p:.4f}%")
    print(output)


if __name__ == "__main__":
    main()
