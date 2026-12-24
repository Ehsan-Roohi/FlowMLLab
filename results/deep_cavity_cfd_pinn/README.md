# A deep box: CFD and a physics-informed neural network side by side

Data and figures of the page <https://ehsan-roohi.github.io/FlowMLLab/results/deep-cavity/>.

**Work of Ehsan Roohi (University of Massachusetts Amherst) and Christopher J. McDevitt (University of Florida), December 2026.**
The paper with these results is under review. Earlier version, two-dimensional box: [arXiv:2610.38814](https://arxiv.org/abs/2610.38814).
Code of the networks and set-up of the CFD: [Cavity/deep_cavity_pinn](https://github.com/Ehsan-Roohi/Cavity/tree/main/deep_cavity_pinn).
Please ask the authors before you use the fields in another publication.

## The problem

Steady flow of an incompressible fluid. Only the lid moves, all other walls are at rest. Lengths are in units of the width, speeds in units
of the lid speed. The speed of the lid falls smoothly to zero at its edges. The boxes are 5 (or 10) times deeper than wide.

* **CFD**: finite volumes (OpenFOAM, `simpleFoam`); three dimensions: 64 x 225 x 64, 96 x 339 x 96 (3.1 million cells) and 96 x 528 x 96
  cells (4.9 million cells). The two-dimensional reference at depth 5 is a spectral element solution (Nektar++), stored in
  [data/week13_d5](../../data/week13_d5/README.md).
* **Network (PINN)**: one network gives the velocity and the pressure. It is trained on the equations of motion only. It never sees a computed
  flow. The conditions at the walls and the conservation of mass hold exactly for any weights. In three dimensions it has 22,084 weights.

| Re, three dimensions | training on one NVIDIA B200 | starts from |
| ---: | --- | --- |
| 100 | 5.5 hours | random weights |
| 250 | 7.8 hours | the network for Re = 100 |
| 500 | 6.4 + 3.6 hours | the network for Re = 250 |

At Re = 1000 the three-dimensional training did **not** give an accurate flow. The failed attempts are in `errors_3d.csv` too.

## Files

| file | content |
| --- | --- |
| `errors_3d.csv` | difference between network and CFD in three dimensions, and between two CFD meshes |
| `vortex_centers_3d.csv` | heights of the four vortices (sign changes of the sideways velocity on the vertical center line; lid at 1, floor at -4) and the typical speed there |
| `speed_by_height_3d.csv` | root mean square of the speed over every horizontal plane |
| `errors_2d.csv` | two dimensions, depth 5 and 10: the networks of before, the old wall factor with the new training, the networks of now |
| `wedge_vortices.csv`, `wedge_errors.csv` | the wedge: vortices, their ratios, theory of Moffatt (1964), two control runs, differences in eight bands |
| `fields_2d_depth5.npz`, `fields_2d_depth5_old_factor.npz`, `fields_2d_depth10.npz` | velocity and pressure on 121 x 605 (121 x 1201) points |
| `midplanes_3d.npz` | velocity, pressure and vorticity on the middle plane of the three-dimensional box, Re = 250 and 500 |
| `wedge.npz` | stream function in the wedge and the speed on its center line |
| `check_numbers.py` | computes the numbers once more from the fields and compares them with the tables |
| `make_figures.py` | draws the four figures |
| `trace_paths.py`, `draw_video.py` | the video of the home page. They need the full three-dimensional fields (70 MB), which are not in this repository |
| `sources.json` | SHA-256 of the original files |

## How to read the errors

The error is the size of the difference divided by the size of the CFD field (root mean square over all points of a region).

* *interior*: everything except a strip of 0.02 widths along the walls
* *corner*: the corner under the left end of the lid, 0.25 widths wide and deep
* *floor*: the lowest 0.4 widths, where the fluid moves some hundred million times slower than the lid

The table for three dimensions was made on the full fields. `check_numbers.py` checks from the middle planes that it is plausible; the tables for two
dimensions and the centers of the vortices are recomputed completely.

In two dimensions, the lowest part of the box needs care: the stored reference comes from a computation in time that had not fully settled near the
floor. The finite-volume rows are the better measure there.
