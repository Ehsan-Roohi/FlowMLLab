# Lectures and guides

**Browse by week:** [Open the weekly pages](../weeks/README.md) for each topic’s image, lecture, notebooks and guide.

One row per lecture, in course order. The PDF is the authoritative rendered
lecture for each release; editable sources live in `source/` where available.
Page counts are read from the current PDFs by
`python qa/update_course_inventory.py --write`; run the same command without
`--write` to detect drift. [Inventory and counting rules](../docs/COURSE_INVENTORY.md)
exclude archived editions, source-figure PDFs and optional supplements from the
numbered-course total.

Week 1.2 uses LaTeX mathematical typesetting.
Its editable PDF builder is [qa/build_week01_2.py](../qa/build_week01_2.py),
with the equation renderer in [qa/week01_2_math.py](../qa/week01_2_math.py).

| Week | Lecture (pages) | Main topics | Companion notebooks | Editable source |
| --- | --- | --- | --- | --- |
| 1 | [Numerical foundations](week01_numerical_foundations.pdf) (39 pages) | Continuity and momentum, nondimensionalization, streamfunction/vorticity derivations, finite differences, wall conditions, coupled iteration, convergence, Ghia validation | `notebooks/week01/` | [LaTeX](source/week01_numerical_foundations.tex), [code walkthrough](source/week01_code_walkthrough.tex), [pressure appendix](source/week01_pressure_derivation.tex), [figure sources](source/week01_figures/README.md). Slides: [PDF](slides/week01_slides.pdf), [PowerPoint](slides/week01_slides.pptx) |
| 1 (notebook 02) | [TensorFlow and Keras for AI in Fluids](week01_02_tensorflow_keras.pdf) (23 pages) | Tensors, gradients, training/validation/test roles, one neuron by hand, a first network, learning-rate diagnostics, optional depth/width/activation experiments, analytic fluid residuals and CNN shapes | notebooks/week01/02_tensorflow_for_ai_fluids.ipynb | [Editable guide and figure builders](source/week01_tensorflow/README.md) |
| 1.1 | [AI-assisted scientific software](week01_1_ai_assisted_scientific_software.pdf) (9 pages) | Specification, manufactured-solution verification, physical gates, provenance, adversarial axis tests, human-agent authority and disclosure | `notebooks/week01_1/W1_1_AI_Assisted_Scientific_Software.ipynb` | [Markdown](source/week01_1_ai_assisted_scientific_software.md) |
| 1.2 | [Pressure-velocity coupling](week01_2_pressure_velocity.pdf) (85 pages) | Cell mass balance, scalar FV momentum, pressure-correction derivation, velocity-location diagrams, SIMPLE/PISO/PIMPLE algebra examples and loop diagrams, Re=100/400/1000 comparisons | `notebooks/week01_2/W1_2_Cavity_Pressure_Velocity.ipynb` | [LaTeX](source/week01_2_pressure_velocity.tex), [core equations](source/week01_2_pressure_velocity_core.tex), [notebook guide](../notebooks/week01_2/README.md) |
| 1.3 | [Optimizers for Scientific Machine Learning](week01_3_keras_optimizers.pdf) (18 pages) | Momentum, Adam, L-BFGS, SOAP and self-scaled Broyden. Convergence and signed-error comparisons plus six exercises. | `notebooks/week01_3/W1_3_Keras_Optimizers.ipynb` | [PDF builder](source/build_week01_3_keras_optimizers.py) |
| 1.4 | [Spectral and discontinuous Galerkin methods](week01_4_spectral_dg.pdf) | Chebyshev Navier-Stokes cavity and Ghia comparison, Poisson verification, modal DG, SSPRK3, refinement and nine investigations | [Standalone CPU notebook](../notebooks/week01_4/W1_4_Spectral_DG_CPU.ipynb) | [Lecture source and builder](../qa/build_week01_4_lecture.py) |
| 2 | [Supervised learning and rarefaction](week02_supervised_learning_rarefaction.pdf) (29 pages) | Mean free path, Knudsen regimes, slip in Couette and microchannel flow, Knudsen layer; neurons, MLPs, losses, Adam, scaling, data leakage, overfitting, extrapolation | `notebooks/week02/` | [LaTeX](source/week02_lecture.tex), [figure sources](source/week02_figures/README.md). Slides: [PDF](slides/week02_slides.pdf), [PowerPoint](slides/week02_slides.pptx) |
| 2.1 | [Probabilistic UQ](week02_1_probabilistic_uq.pdf) (9 pages) | Observation models, exact Bayesian regression, POD–Gaussian-process fields, proper scores, leakage-free calibration, retained blind calibration-transfer failure | `notebooks/week02_1/Probabilistic_UQ_CFD.ipynb` | [Current self-study LaTeX](source/week02_1_probabilistic_uq_notes.tex), [build guide](../qa/WEEK01_06_REVIEW_BUILD.md); [legacy slide companion](source/week02_1_probabilistic_uq.pptx) |
| 3 | [Kinetic theory and DSMC](week03_kinetic_dsmc.pdf) (47 pages) | Distribution functions, Maxwellian moments, sampling error, DSMC | `notebooks/week03/` | [Core slides](source/week03_lecture.pptx) · [Worked lab extension](../qa/course_refresh_early_lectures.py) |
| 4 | [Cavity surrogates and DeepONet](week04_cavity_surrogates_deeponet.pdf) (103 pages) | Data qualification, scalar/field surrogates, DeepONet, physical metrics | `notebooks/week04/` | [Lab guide](source/week04_lab_guide.py) · [Builder](../qa/build_week04_lab_guide.py) · [Original core](source/week04_lecture.tex) |
| 4.2 | [Stokes-to-Navier-Stokes correction](week04_2_stokes_to_navier_stokes.pdf) (11 pages) and [51 x 51 addendum](week04_2_grid51_validation.pdf) (4 pages) | Actual Stokes input, Reynolds-speed consistency, constant/diverse lids, POD correction network, validation-only selection, grid refinement | `notebooks/week04/W4_Lab4_Stokes_to_Navier_Stokes.ipynb`, `W4_Lab4_Grid51_Validation.ipynb` | built by [`qa/build_week04_2_stokes_correction.py`](../qa/build_week04_2_stokes_correction.py) and [`qa/build_week04_2_grid51.py`](../qa/build_week04_2_grid51.py) |
| 5 to 6 | [Project guide](week05_06_project_guide.pdf) (59 pages) | Six project tracks, frozen protocols, POD, uncertainty, rarefied cavity, FP closure | `notebooks/week05_06/P0` to `P6` | [LaTeX](source/weeks05_06_project_guide.tex) |
| 5 (companion) | [Modal sensing](week05_modal_sensing.pdf) (10 pages) | Gappy POD, sensor placement, SINDy bridge | `notebooks/week05_06/W5_Lab2_Sparse_Sensing_Dynamics.ipynb` | [Current guide](../qa/course_refresh_early_lectures.py) · [Core notes](source/week05_modal_sensing.md) |
| 7 | [Cylinder LBM and neural surrogates](week07_cylinder_lbm_neural_surrogate.pdf) (19 pages) | Circular-cylinder physics; D2Q9 BGK/TRT algorithm; curved-wall boundaries; force and gated Strouhal diagnostics; three-grid study with retained formal GCI failure; POD/CNN failure analysis; 277-frame phase-stable validation | `notebooks/week07/W7_Lattice_Boltzmann_Cylinder_Student.ipynb` | [LaTeX](source/week07_cylinder_lbm_neural_surrogate.tex) |
| 7 (companion) | [Modal forecasting](week07_modal_forecasting.pdf) (7 pages) | POD coefficient forecasting and DMD baselines | `notebooks/week07/W7_Lab2_Modal_Forecasting.ipynb` | [Markdown](source/week07_modal_forecasting.md) · [Worked guide](source/course_middle_guides.py) |
| 7.1 | [Rarefied hypersonic cylinder](week07_1_hypersonic_rarefied_cylinder.pdf) (17 pages) | Rarefaction and DSMC cylinder fields; parameter-to-field operators; whole-case splitting; Fusion-DeepONet topology; strong Mach-field interpolation; ensemble diagnostics; retained baseline win | `notebooks/week07_1/W7_1_Hypersonic_Rarefied_Cylinder_DeepONet.ipynb` | [builder](source/build_week07_1_hypersonic_rarefied_cylinder.py) |
| 7.2 | [Cylinder-wake state estimation](week07_2_cylinder_state_estimation.pdf) (7 pages) | POD-space linear-Gaussian modeling; causal predict-update filtering; sparse sensors; matched information baselines; validation-only covariance inflation; retained interval under-coverage | `notebooks/week07_2/W7_2_Cylinder_Wake_State_Estimation.ipynb` | [Markdown](source/week07_2_cylinder_state_estimation.md) · [Worked guide](source/course_middle_guides.py) |
| 7.3 | [Self-supervised pretraining and label efficiency](week07_3_masked_pretraining.pdf) (9 pages) | Masked autoencoders; self-supervised pretraining on unlabelled wakes; zero-shot, linear probe, fine-tuning and from-scratch under one budget; gappy POD as the matched baseline; label-efficiency curves and label saving; retained classical win | `notebooks/week07_3/W7_3_Masked_Pretraining_Label_Efficiency.ipynb` | [Markdown](source/week07_3_masked_pretraining.md) · [Worked guide](source/course_middle_guides.py) |
| 7.4 | [Diverse-wake pretraining and lift decoding](week07_4_diverse_wake_pretraining.pdf) (7 pages) | Trajectory-held representation transfer; target-label budgets; POD and random-encoder baselines; source-label accounting and limitations | `notebooks/week07_4/W7_4_Diverse_Wake_Pretraining.ipynb` | [Markdown](source/week07_4_diverse_wake_pretraining.md) · [Worked guide](source/course_middle_guides.py) |
| 8 | [Gas dynamics and SciML](week08_gas_dynamics_sciml.pdf) (13 pages) | Exact Rayleigh, Fanno, oblique-shock, nozzle-shock and shock-tube physics; branch-aware inversion; exact/interpolation/MLP decision rules; edge generalization; dimensional scaling; qualified SU2 CFD bridge | `notebooks/week08/` | [LaTeX](source/week08_gas_dynamics_sciml.tex) |
| 9 | [Rarefied DeepONet case studies](week09_rarefied_deeponet_case_studies.pdf) (19 pages) | Independent DSMC verification; DSMC algorithm; DeepONet/POD-trunk formulation; micro-step Knudsen and height cases; full-field nozzle back-pressure predictions; bounded throat-location reference | `notebooks/week09/W9_Lab1_...`, `W9_Lab2_...` | [LaTeX](source/week09_rarefied_deeponet_case_studies.tex) |
| 9 Lab 3 | [Nozzle data alignment](week09_3_nozzle_data_alignment.pdf) (5 pages) | Branch/trunk data contract, silent coordinate-pairing bugs, isentropic reference checks | `notebooks/week09/W9_Lab3_Nozzle_Data_Alignment_Audit.ipynb` | [LaTeX](source/week09_3_nozzle_data_alignment.tex) · [Worked guide](source/course_middle_guides.py) |
| 10 | [DSMC data-driven surrogates](week10_dsmc_data_driven_surrogates.pdf) (14 pages) | Independent DSMC qualification; move–collide–sample algorithm; rarefied-cavity log-Knudsen synthesis; monatomic and diatomic shock operators; translational–rotational relaxation; article-result reproduction | `notebooks/week10/W10_DSMC_Data_Driven_Surrogates_Student.ipynb` | [LaTeX](source/week10_dsmc_data_driven_surrogates.tex) |
| 10.1 | [Collision-map audit](week10_1_collision_map_audit.pdf) (6 pages) | Classical scattering, turning points, transport integrals, surrogate error localization; [research reading](week10_1_abinitio_collision_deeponet.md) | `notebooks/week10_1/W10_1_Collision_Map_Surrogate_Audit.ipynb` | [Current guide](source/course_middle_guides.py) |
| 10.2 | [BGK/Shakhov kinetic shocks](week10_2_bgk_shakhov_shock_pinn_dvm.pdf) (27 pages) | Collision targets and moments; fresh CPU characteristic PINN training, optimizer/depth/weight controls, independent DVM and twelve investigations | `notebooks/week10_2/W10_2_BGK_Shakhov_Shock_PINN_DVM.ipynb` | [Source](source/week10_2_bgk_shakhov_shock_pinn_dvm.json) · [Builder](../qa/build_week10_2_materials.py) |
| 11 | [Shock, vortex and vapor-cloud identification](week11_shock_vortex_identification.pdf) (17 pages) | Velocity-gradient diagnostics, pixel classifiers and thresholds, U-Net reconstruction before identification, hydrofoil vapor-cloud detection | `notebooks/week11/` (three notebooks) | [Markdown](source/week11_shock_vortex_identification.md) |
| 12 | [DSMC moment reconstruction](week12_dsmc_moment_reconstruction.pdf) (13 pages) | Additive moments, prior-plus-observation reconstruction, Noise2Noise training on real DSMC, support monitoring | `notebooks/week12/W12_DSMC_Moment_Reconstruction.ipynb` | [Markdown](source/week12_dsmc_moment_reconstruction.md) |
| 13 | [Rectangular-cavity PINNs](week13_rectangular_cavity_pinn.pdf) (36 pages) | Streamfunction PINNs, hard wall constraints, Adam then SSBroyden2, deep-cavity fields, residual audits | `notebooks/week13/W13_Rectangular_Cavity_PINN_Research.ipynb` | [Markdown](source/week13_rectangular_cavity_pinn.md) |
| 13 (preparatory) | [PINN foundations reading](week04_2_pinn_cavity.pdf) (12 pages) | Nondimensional residuals, soft/hard constraints, streamfunction lifting, analytic checks; originally numbered 4.2 | Five assignments in the lecture; no trained-PINN claim | [Markdown](source/week04_2_pinn_cavity.md) |
| 14 | [RANS, PINN and neural closures](week14_rans_pinn_nn.pdf) (11 pages) | Inverse PINN, three closure coefficients, original NN training, coupled RANS, source-package audit limits | `notebooks/week14/W14_pyCALC_RANS_PINN_NN.ipynb` ([setup](../notebooks/week14/README.md)) | [Markdown](source/week14_rans_pinn_nn.md) · [Worked guide](source/course_middle_guides.py) |
| 15 | [Geometry-aware neural operators](week15_geometry_generalization.pdf) (40 pages) | CPU POD operator training with an exact reference; DeepONet and geometry-aware operators; learning-rate sensitivity; reverse-flow topology; retrospective double-step transfer | `notebooks/week15/W15_Complete_Geometry_Generalization.ipynb` ([data guide](../notebooks/week15/README.md)) | [Markdown](source/week15_geometry_generalization.md) |
| 16 | [Supersonic shape optimization](week16_supersonic_shape_optimization.pdf) (24 pages) | CPU POD/MLP fitting and validation pressure profiles; retained Gmsh/SU2 Euler data and constrained-design verification | `notebooks/week16/W16_Supersonic_Shape_Optimization.ipynb` | [TeX](source/week16_supersonic_shape_optimization.tex) + [CPU laboratory](source/week16_parts/part6_cpu_lab.tex) + [builder](../qa/week16/build_week16_lecture.py) |

Recommended teaching pattern for each meeting:

1. physical framing and a prediction question;
2. a short derivation or algorithm walkthrough;
3. guided notebook work;
4. benchmark/baseline/physical comparison; and
5. an exit prompt asking what evidence would falsify the conclusion.

## Rebuilding lectures

The Week 4.2 companion and executed Lab 4 are rebuilt together by
[`qa/build_week04_2_stokes_correction.py`](../qa/build_week04_2_stokes_correction.py):
it reads the retained numerical evidence, regenerates the plots, executes the
notebook code cells in order and writes the PDF. The historical PINN reading
is built by [`qa/build_week04_2_lecture.py`](../qa/build_week04_2_lecture.py).

The Week 1 foundations lecture is compiled from
[`source/week01_numerical_foundations.tex`](source/week01_numerical_foundations.tex),
which includes the code walkthrough and the pressure-derivation appendix. From the repository root, use Tectonic with Times New Roman installed: The Week 1.2 startup extension also uses the repository test extras and PyMuPDF for page-preservation checks (`python -m pip install -e ".[test]" "PyMuPDF>=1.24,<2"`).

```bash
tectonic --outdir lectures lectures/source/week01_numerical_foundations.tex
python qa/build_week01_2_lecture.py
```

The four-node Poisson examples are in
[`source/week01_four_node_example.tex`](source/week01_four_node_example.tex).
The Week 1.2 control-volume derivation is in
[`source/week01_2_control_volume_derivation.tex`](source/week01_2_control_volume_derivation.tex).

Its figures are regenerated with `python lectures/source/week01_figures/build_figures.py`
(see the [figure guide](source/week01_figures/README.md)). The single-grid diagnostics in
`source/week01_assets/validation.json` come from `python qa/build_week01_foundations_figure.py`
and are not a claim of grid independence. The [coverage audit](source/week01_coverage.md) records what the
rewrite restored or clarified. Earlier editions of this lecture are kept under
[`versions/`](versions/) for reference only; the main PDF supersedes them.


<!-- transformer-course-v3 -->
## Weeks 17-22: active Transformer laboratories

[Course guide and setup](../docs/TRANSFORMER_COURSE.md). Six distinct laboratories extend Weeks 7.3, 7.4 and 15 with required language modeling, coding exercises, separate instructor solutions, matched baselines and explicit transfer audits.

| Week | Lecture PDF (current pages) | Editable source |
| --- | --- | --- |
| 17 | [Attention as a learned kernel on a wake](week17_cfd_transformer.pdf) (6 pages) | [Markdown](source/week17_transformer_course.md) |
| 18 | [From next-character likelihood to causal wake decoding](week18_cfd_transformer.pdf) (6 pages) | [Markdown](source/week18_transformer_course.md) |
| 19 | [Tokenization and noise-aware sensor design](week19_cfd_transformer.pdf) (6 pages) | [Markdown](source/week19_transformer_course.md) |
| 20 | [Sensor-to-field learning with missing observations](week20_cfd_transformer.pdf) (7 pages) | [Markdown](source/week20_transformer_course.md) |
| 21 | [Autonomous prediction: representation, phase and dynamics](week21_cfd_transformer.pdf) (6 pages) | [Markdown](source/week21_transformer_course.md) |
| 22 | [Audit transfer before calling it a foundation model](week22_cfd_transformer.pdf) (7 pages) | [Markdown](source/week22_transformer_course.md) |

## Optional self-study

See the [separate supplement inventory](../docs/COURSE_INVENTORY.md#optional-self-study)
for available notes and PDFs. These do not increase the numbered course length
or replace its required assessments.

- [Geometry/time operator evaluation PDF](optional_geometry_time_bridge.pdf)
  · [Editable lecture](source/optional_geometry_time_bridge.md).
