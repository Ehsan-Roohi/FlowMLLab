# Research data, teaching code and reuse

The article-linked cases below were produced in earlier research by **Ehsan
Roohi and collaborators**, before their integration into FlowMLLab. Importing
those fields into a course repository is not a new DSMC simulation campaign.
Credit the relevant paper and the original dataset as well as this software.

FlowMLLab adds teaching notebooks, data loaders, compact deterministic
derivatives, plots, validation checks and newly fitted classroom baselines.
Those additions are distinct from the original solvers, trained article
checkpoints and published accuracy claims. AI assistance has been used in
software and teaching-material development; it is not the source of the
article-linked physical data. Authors remain responsible for checking code,
scientific interpretation, provenance and publication claims.

| Course case | Research source and retained lineage | What FlowMLLab adds / reuse boundary |
| --- | --- | --- |
| Week 7.1: rarefied hypersonic cylinder | Roohi et al., *Physics of Fluids* 38, 057108 (2026), [10.1063/5.0334590](https://doi.org/10.1063/5.0334590). Author-supplied `AllMachNNCylinder.zip`; [dataset manifest](data/hypersonic_cylinder/manifest.json) pins archive and derivative hashes. | Deterministic 44,500-point subset, case splits, two-case interpolation and a classroom MLP. Not full Fusion-DeepONet reproduction. [CC BY 4.0](data/hypersonic_cylinder/DATA_LICENSE.md), authorized by Ehsan Roohi on 2026-09-05 after confirming data ownership. Licensing is resolved; scientific/integration checks remain separate. |
| Week 9 Lab 1: micro-step | Roohi/Mahdavi research case, [10.1007/s10404-026-02899-8](https://doi.org/10.1007/s10404-026-02899-8); [source repository](https://github.com/Ehsan-Roohi/roohi-step-dnn-mahdavi). Pinned revision and derivations: [provenance](results/mahdavi_deeponet/provenance.json). | Compact height fields and independent coordinate-surrogate experiments. Article target-derived input results are labeled separately. [Specific teaching permission](results/mahdavi_deeponet/DATA_LICENSE.md), not general relicensing. |
| Week 9 Lab 2: micro-nozzle | Roohi/Mahdavi research case, [10.1063/5.0343101](https://doi.org/10.1063/5.0343101); [source repository](https://github.com/Ehsan-Roohi/roohi-nozzle-pod-reproducibility). Fifteen original DSMC snapshots, pinned source hashes in [provenance](results/mahdavi_deeponet/provenance.json); [full Unity fields](data/nozzle_bird_pr/README.md) have a separate transfer manifest. | Representation changes, interpolation, shock registration and POD studies. Source data/reference outputs are CC BY 4.0; [attribution and modifications](results/mahdavi_deeponet/DATA_LICENSE.md). Known source defects remain; see [data note](docs/NOZZLE_DATA_NOTE.md). |
| Week 10: DSMC cavity, monatomic and diatomic shocks | Roohi and Shoja-Sani, *Aerospace Science and Technology* 168 (2026), 110785, [10.1016/j.ast.2025.110785](https://doi.org/10.1016/j.ast.2025.110785). [Author-supplied tables and run material](data/aescte_dsmc/README.md). | Teaching derivatives and surrogate experiments with [dataset-specific permission](data/aescte_dsmc/DATA_LICENSE.md). These shock tables must not be relabeled as the polyatomic case in PoF 057108. |
| Week 13: rectangular-cavity PINN audit | McDevitt, Fowler and Roy, arXiv:2211.06375, [10.48550/arXiv.2211.06375](https://doi.org/10.48550/arXiv.2211.06375); upstream DeepPlasma LDC module pinned at `fcb1566eaa3253d4a4108fbac9d49a38fd10ad6b`. Christopher J. McDevitt gave Ehsan Roohi permission to use the cavity case for the course. | FlowMLLab independently adds rectangular coordinates, the fixed-Re/fixed-depth runner, Adam-to-SSBroyden2 continuation, checkpoint/requeue logic, independent residual and corner audits, and a four-case A100 feasibility matrix. Deep cases have no retained matched raw CFD field and therefore are not called field-validated. Private correspondence and unpublished cavity files are not redistributed. |
| Week 13: D/W=5 regional-accuracy extension | Roohi and McDevitt, [arXiv:2610.38814v2](https://arxiv.org/abs/2610.38814v2); author-supplied retained assessment arrays at Re=100,250,500,1000. [Data identity](data/week13_d5/manifest.json) and [reuse boundary](data/week13_d5/README.md). | A separate CPU notebook, exact retained field subset, regional diagnostics and signed physical profiles; 128 common-grid values reproduced. Distinct from the original Week 13 matrix above. The source data and training trajectories predate this software revision. Historical workflow metrics have unequal histories and do not establish isolated optimizer gains. No raw optimizer/RNG checkpoint or blanket third-party code licence is included. |
| Week 13: deep box in three dimensions, CFD beside PINN | Roohi and McDevitt, December 2026, paper under review; earlier version [arXiv:2610.38814](https://arxiv.org/abs/2610.38814). Author-supplied fields and comparisons; SHA-256 of the originals in [sources.json](results/deep_cavity_cfd_pinn/sources.json). Code: [Cavity/deep_cavity_pinn](https://github.com/Ehsan-Roohi/Cavity/tree/main/deep_cavity_pinn). | Tables, figures and a check that recomputes them from the stored fields ([README](results/deep_cavity_cfd_pinn/README.md)). The three-dimensional errors were made on the full fields, which are not in this repository. The failed runs at Re=1000 are included. Ask the authors before using the fields in another publication. |
| Earlier-week numerical, synthetic and continuum/LBM examples | Generated by the course implementations, with literature benchmark references in the relevant labs and [bibliography](references/course_references.bib). | These are **not** imported Roohi article datasets. Numerical convergence and benchmark agreement are separate from article-data provenance. |

### Week 10.1: Jäger Ar–Ar collision DeepONet

Research source: Roohi, Shoja-sani and Stefanov, *Physics of Fluids* 38,
057123 (2026), [10.1063/5.0328463](https://doi.org/10.1063/5.0328463).
The author supplied the later July DeepONet package and the verified
`DEEPO_NET_CYLINDER_CONTOURS_308d9892.zip` export. The [retained figure manifest](results/abinitio_deeponet_cylinder/contour_manifest.json)
pins input hashes and output times. [Figures and scope](results/abinitio_deeponet_cylinder/README.md)
are linked from the [Week 10.1 lecture companion](lectures/week10_1_abinitio_collision_deeponet.md).

These are pre-existing research simulations, not AI-generated flow data.
FlowMLLab adds AI-assisted auditing and visualization. The later DeepONet is
not the original paper's MLP or the Week 7.1 Fusion-DeepONet. Derived-figure
publication was requested by Ehsan Roohi; no blanket license is inferred for
the original dataset, checkpoint or third-party solver. Only derived figures,
provenance and the new plotting code are published, not the source archive.

## Weeks 11 and 12: research-informed classroom analogs

Week 11 is based on Ehsan Roohi's author-supplied 2026 manuscript,
*Physics-audited joint neural segmentation of shocks and vortex cores:
cross-solver transfer and controlled airfoil–cylinder studies*, and its
[ShockVortexML research repository](https://github.com/Ehsan-Roohi/ShockVortexML).
Week 12 cites Ehsan Roohi, *Geometry-native machine learning reconstruction of
DSMC moment fields with support monitoring*,
[arXiv:2609.01637](https://doi.org/10.48550/arXiv.2609.01637) (2026), confirmed by
the author as the JCP-submitted manuscript intended for this course extension.
Neither is described here as an already-published JCP article.

The author requested these weeks explicitly after the v1.4.1 release. Their
lecture wording, diagnostic code, analytic fields and Gaussian noisy-block
experiments are original AI-assisted teaching additions. The synthetic warm-ups
remain labelled and [preserved](results/week11_12_teaching/README.md).
At the author's request, the final sections now add existing research evidence:
[Week 11](results/week11_research/README.md) contains six fresh frozen-checkpoint
inference visualizations of previously inspected airfoil/cylinder trajectories;
[Week 12](results/week12_research/README.md) contains a compact first-seed DSMC
field subset and an eight-seed archive audit. Research fields and trained models
predate FlowMLLab; they were not generated by an LLM. File hashes, source names,
citations and limitations are retained. No new research training, CFD/DSMC
solver run, independent human-label accuracy or exact final-paper estimator
reproduction is claimed. Bulk archives/checkpoints and private manuscript ZIPs
are not duplicated. Inclusion for the author's course does not assign a new
blanket license to upstream research assets.

## Scope that has not been established

The Week 12 development extension additionally extracts raw-three-block qx/qy
observations for all eight JCP2 seeds, with Raw(10) and the reference in a
separate evaluation file. [Subset provenance](data/week12_noise2noise/README.md)
and [fresh Noise2Noise-style training results](results/week12_noise2noise/README.md)
distinguish this newly fitted teaching MLP from archived research predictions.
The split is for same-condition denoising of previously inspected data, not new
blind research evidence. The implementation is original; Lehtinen et al. are
cited for the method and no NVlabs implementation or weights are copied.

The BGK and polyatomic-shock parts of PoF 057108 are not automatically reproduced
by integrating its cylinder archive. Likewise, the supplied `LJ_*` archives
must not be confused with the separately verified Jäger package above or automatically attributed to
[PoF 38, 057123 (2026), 10.1063/5.0328463](https://doi.org/10.1063/5.0328463).
Do not use that paper's attribution for a classical Lennard-Jones archive
without a verified mapping of potential, species, source code and producing runs.

## Stable teaching series

v1.4.0 and its [version DOI](https://doi.org/10.5281/zenodo.22315623) are immutable.
The v1.4.1 maintenance release fixed defects and clarified existing material;
the Week 10.1 companion added there is supplemental reading, not a training
notebook. Later releases added Weeks 11 to 15; v1.7 added the Week 7.3/7.4
transfer modules and v1.8 rebuilt the Week 15 comparison. All are listed in
the [release history](https://github.com/Ehsan-Roohi/FlowMLLab/releases).
Unexecuted comparison designs are not scientific results.
Do not pursue external benchmark adoption until source-data integrity,
fair-comparison and licensing gates are resolved.

## Week 10.2: BGK/Shakhov kinetic PINN/DVM profiles

This additive lesson uses Ehsan Roohi's [arXiv:2605.29211v2](https://arxiv.org/abs/2605.29211v2)
and a compact extraction from the [PINNs-DVM repository at add5388](https://github.com/Ehsan-Roohi/PINNs-DVM/tree/add5388f7da5f7eace95fff97d34d6ed58b90169).
The [manifest](data/week10_2_kinetic_shock/manifest.json) records exact source
paths, Git blob identifiers, SHA256 values, derived arrays and comparison grids.
No upstream software or checkpoints are copied. The original repository has no
general software license; the author's authorization for this teaching data
extract does not relicense the complete upstream project under FlowMLLab's MIT
license. See the [extract notice](data/week10_2_kinetic_shock/README.md).

Fresh CPU calculations cover equilibrium jumps, collision integrals and moment
identifiability. The added from-scratch section independently implements a CPU
characteristic BGK PINN and a NumPy finite-volume DVM. Its seven configurations
are declared in the [training protocol](results/week10_2_kinetic_shock/pinn_training_protocol.json)
before DVM evaluation; source hashes, initialization, fixed physics points,
initial/final parameters and measured work are retained. DVM targets do not
enter fitting, scaling or model selection. The primary teaching reference uses
analytic transverse integration; the paper's finite transverse quadrature is
labelled separately. The saved parameter arrays support prediction reproduction,
not complete optimizer restart.

Saved transient, stationary Mach-2 and supervised neural
profiles are rescored, not retrained. The five-field S0 trained on 400-cell DVM
observations; the final eight-moment state used 6400-cell targets, scales and
some acceptance guards. Equation-trained predictions use the 6400-cell reference
only for this post-solve comparison. The 399-node common-overlap trapezoidal
scores differ from the paper's full-6400 S0 assessment and its 401-node
unweighted final/equation comparison. Failed physical criteria and tail-sign
errors remain explicit. No new spatial shock simulation is claimed.

## Week 16: new supersonic-shape CFD campaign

All meshes and flow solutions were generated for this module using Gmsh 4.15.2 and the official SU2 8.5.0 Linux OpenMP binary. The 44-case dataset contains 24 training, six validation, eight test and six extrapolation geometries. Additional runs establish a Taylor-Maccoll cone benchmark, mesh and domain sensitivity, recomputed optimal shapes, and Mach 1.7/1.9 stress tests. This is an axisymmetric nonlifting teaching geometry, not the Beihang aircraft or TMS-10. The motivating paper is cited in the lecture; its PDF, figures, code and data are not redistributed. All module code and educational prose are independently authored with AI assistance and checked through retained computations and visual review. No restricted teaching material was incorporated. See `results/week16_lowboom/README.md`, the dataset SHA-256, and `numerical_evidence.zip`.
