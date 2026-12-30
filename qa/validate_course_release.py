#!/usr/bin/env python3
"""Release gate for the public FlowMLLab software and tutorial tree."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
# Direct script/CLI execution must find repository-local QA helpers without PYTHONPATH.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXPECTED_DATA_SHA256 = "53b29a394602db6c4c974f9141f58c1dcdc2d0962a55d5460b72d563a0210213"


REQUIRED = [
    "flowmllab/kinetic_shock.py",
    "flowmllab/kinetic_pinn.py",
    "flowmllab/kinetic_dvm.py",
    "qa/week10_2_pinn_lesson.py",
    "qa/run_week10_2_pinn.py",
    "results/week10_2_kinetic_shock/pinn_cpu_report.json",
    "results/week10_2_kinetic_shock/pinn_training_protocol.json",
    "results/week10_2_kinetic_shock/pinn_cpu_metrics.csv",
    "results/week10_2_kinetic_shock/pinn_cpu_profiles.npz",
    "results/week10_2_kinetic_shock/pinn_cpu_states.npz",
    "data/week10_2_kinetic_shock/manifest.json",
    "data/week10_2_kinetic_shock/README.md",
    "notebooks/week10_2/W10_2_BGK_Shakhov_Shock_PINN_DVM.ipynb",
    "lectures/week10_2_bgk_shakhov_shock_pinn_dvm.pdf",
    "lectures/source/week10_2_bgk_shakhov_shock_pinn_dvm.json",
    "results/week10_2_kinetic_shock/execution.json",
    "notebooks/week15/W15_Geometry_Operators_Step_Audit.ipynb",
    "lectures/week15_geometry_generalization.pdf",
    "results/step_operator_audit/source/dataset.npz",
    "data/week13_deep_cavity/field.npz",
    "data/week13_deep_cavity/loss_continuation.dat",
    "notebooks/week14/W14_pyCALC_RANS_PINN_NN.ipynb",
    "notebooks/week14/requirements.txt",
    "lectures/week14_rans_pinn_nn.pdf",
    "results/week14_validation/manifest.json",
    "lectures/week13_rectangular_cavity_pinn.pdf",
    "lectures/source/week13_rectangular_cavity_pinn.md",
    "notebooks/week13/README.md",
    "notebooks/week13/W13_Rectangular_Cavity_PINN_Research.ipynb",
    "qa/run_week13_rectangular_pinn.py",
    "qa/unity_week13_pinn_matrix.sbatch",
    "qa/harvest_week13_results.py",
    "qa/build_week13_materials.py",
    "qa/WEEK13_PINN_MATRIX_PROTOCOL.md",
    "results/week13_rectangular_pinn/README.md",
    "results/week13_rectangular_pinn/manifest.json",
    "results/week13_rectangular_pinn/week13_matrix.png",
    "results/week13_rectangular_pinn/week13_optimizer_history.png",
    "results/week13_rectangular_pinn/re100-d1/audit.json",
    "results/week13_rectangular_pinn/re400-d1/audit.json",
    "results/week13_rectangular_pinn/re100-d2/audit.json",
    "results/week13_rectangular_pinn/re400-d2/audit.json",
    "lectures/week04_2_pinn_cavity.pdf",
    "lectures/source/week04_2_pinn_cavity.md",
    "qa/build_week04_2_lecture.py",
    "lectures/week04_2_stokes_to_navier_stokes.pdf",
    "notebooks/week04/W4_Lab4_Stokes_to_Navier_Stokes.ipynb",
    "qa/build_week04_2_stokes_correction.py",
    "flowmllab/stokes_refined.py",
    "results/stokes_refined/comparison.csv",
    "flowmllab/scientific_software.py",
    "tests/test_scientific_software.py",
    "qa/build_week01_1_materials.py",
    "qa/week01_1_lecture.py",
    "lectures/source/week01_1_lecture_notes.md",
    "notebooks/week01_1/README.md",
    "notebooks/week01_1/SCIENTIFIC_SPEC.md",
    "notebooks/week01_1/W1_1_AI_Assisted_Scientific_Software.ipynb",
    "lectures/source/week01_1_ai_assisted_scientific_software.md",
    "lectures/week01_1_ai_assisted_scientific_software.pdf",
    "results/week01_1_scientific_software/README.md",
    "results/week01_1_scientific_software/acceptance_record.json",
    "results/week01_1_scientific_software/week01_1_acceptance_summary.png",
    "notebooks/week05_06/W5_Lab2_Sparse_Sensing_Dynamics.ipynb",
    "notebooks/week07/W7_Lab2_Modal_Forecasting.ipynb",
    "notebooks/week07_2/W7_2_Cylinder_Wake_State_Estimation.ipynb",
    "notebooks/week07_2/README.md",
    "flowmllab/state_estimation.py",
    "qa/run_week72_state_estimation.py",
    "qa/build_week72_materials.py",
    "lectures/week07_2_cylinder_state_estimation.pdf",
    "lectures/source/week07_2_cylinder_state_estimation.md",
    "results/week07_2_state_estimation/metrics.json",
    "results/week07_2_state_estimation/state_estimation_fields.png",
    "results/week07_2_state_estimation/state_estimation_scores.png",
    "results/cylinder_re115_evaluation/metrics.json",
    "results/modal_labs/metrics.json",
    "flowmllab/scattering_lab.py",
    "notebooks/week10_1/W10_1_Collision_Map_Surrogate_Audit.ipynb",
    ".gitattributes",
    "README.md",
    "START_HERE.md",
    "COURSE_MAP.md",
    "THEORY_SOURCE_POLICY.md",
    "THEORY_GAP_MATRIX.md",
    "requirements.txt",
    "CITATION.cff",
    "LICENSE",
    "pyproject.toml",
    "flowmllab/__init__.py",
    "flowmllab/cli.py",
    "flowmllab/core.py",
    "flowmllab/cavity_rom.py",
    "flowmllab/cylinder_lbm.py",
    "flowmllab/cylinder_ml.py",
    "flowmllab/cylinder_cnn.py",
    "flowmllab/cylinder_phase.py",
    "flowmllab/gas_dynamics.py",
    "flowmllab/hypersonic_cylinder.py",
    "flowmllab/mahdavi_deeponet.py",
    "flowmllab/aescte_dsmc.py",
    "flowmllab/probabilistic_uq.py",
    "flowmllab/feature_reconstruction.py",
    "tests/test_feature_reconstruction.py",
    "tests/test_state_estimation.py",
    "qa/build_week11_12_materials.py",
    "qa/verify_week11_12_materials.py",
    "notebooks/week11/W11_Shock_Vortex_Identification.ipynb",
    "notebooks/week12/W12_DSMC_Moment_Reconstruction.ipynb",
    "lectures/week11_shock_vortex_identification.pdf",
    "lectures/week12_dsmc_moment_reconstruction.pdf",
    "results/week11_12_teaching/week11_teaching.png",
    "results/week11_12_teaching/week12_teaching.png",
    "tests/test_core.py",
    "tests/test_cavity_rom.py",
    "tests/test_cylinder_lbm.py",
    "tests/test_cylinder_ml.py",
    "tests/test_cylinder_cnn.py",
    "tests/test_cylinder_phase.py",
    "tests/test_gas_dynamics.py",
    "tests/test_hypersonic_cylinder.py",
    "tests/test_mahdavi_deeponet.py",
    "tests/test_aescte_dsmc.py",
    "tests/test_probabilistic_uq.py",
    "qa/build_week04_1_rom_notebook.py",
    "qa/add_colab_entrypoints.py",
    "qa/run_cavity_rom_validation.py",
    "qa/run_cylinder_lbm_validation.py",
    "qa/run_cylinder_grid_independence.py",
    "qa/run_cylinder_blind_video.py",
    "qa/run_cylinder_multiscale_cnn.py",
    "qa/run_cylinder_phase_stable.py",
    "qa/build_week8_gas_dynamics_figures.py",
    "qa/run_week8_scattered_baseline.py",
    "qa/build_hypersonic_cylinder_subset.py",
    "qa/run_hypersonic_cylinder_evidence.py",
    "qa/build_week9_mahdavi_deeponet_data.py",
    "qa/build_step_independent_contours.py",
    "qa/run_nozzle_field_validation.py",
    "qa/build_week10_aescte_dsmc_data.py",
    "qa/run_week10_aescte_validation.py",
    "qa/build_probabilistic_uq_notebook.py",
    "qa/run_probabilistic_uq_validation.py",
    ".github/workflows/week8-materials.yml",
    ".github/workflows/week9-materials.yml",
    ".github/workflows/week10-materials.yml",
    "data/cavity_data.npz",
    "data/case_quality.csv",
    "common/w4utils.py",
    "common/w5_common.py",
    "common/mini_dsmc.py",
    "common/run_pod_deeponet_validation.py",
    "common/student_experiment_protocols.py",
    "qa/notebook_review_updates.py",
    "qa/notebook_review_patches.json",
    "qa/lecture_typography.py",
    "qa/LECTURE_TYPOGRAPHY.md",
    "lectures/source/lecture_typography.tex",
    "lectures/source/week02_1_probabilistic_uq_notes.tex",
    "common/article_validation.py",
    "common/run_cavity_pressure_validation.py",
    "ARTICLE_FIGURE_MAP.md",
    "notebooks/week04/W4_Lab3_DeepONet_Cavity_Student.ipynb",
    "notebooks/week04/W4_1_Classical_ROM_Cavity.ipynb",
    "notebooks/week07/W7_Lattice_Boltzmann_Cylinder_Student.ipynb",
    "notebooks/week07/make_week7_notebook.py",
    "notebooks/week07_1/W7_1_Hypersonic_Rarefied_Cylinder_DeepONet.ipynb",
    "notebooks/week07_1/make_week7_1_notebook.py",
    "notebooks/week07_1/README.md",
    "notebooks/week08/W8_Lab1_Exact_Gas_Dynamics_Student.ipynb",
    "notebooks/week08/W8_Lab2_Gas_Dynamics_SciML_Evidence_Student.ipynb",
    "notebooks/week08/make_week8_notebooks.py",
    "notebooks/week08/README.md",
    "notebooks/week09/W9_Lab1_Microstep_Zonal_DeepONet_Student.ipynb",
    "notebooks/week09/W9_Lab2_Shock_Aligned_Nozzle_DeepONet_Student.ipynb",
    "notebooks/week09/make_week9_notebooks.py",
    "notebooks/week09/README.md",
    "notebooks/week10/W10_DSMC_Data_Driven_Surrogates_Student.ipynb",
    "notebooks/week10/make_week10_notebook.py",
    "notebooks/week10/README.md",
    "qa/build_step_height_archive.py",
    "qa/run_step_height_teaching_validation.py",
    "notebooks/week05_06/P0_Project_Setup.ipynb",
    "notebooks/week05_06/P1_Re_Generalization.ipynb",
    "notebooks/week05_06/P2_Physics_Guided_DNN.ipynb",
    "notebooks/week05_06/P3_POD_Study.ipynb",
    "notebooks/week05_06/P4_Uncertainty_Study.ipynb",
    "notebooks/week05_06/P5_Rarefied_Cavity.ipynb",
    "notebooks/week05_06/P6_FP_Cavity_Closure.ipynb",
    "notebooks/week05_06/README.md",
    "notebooks/week02_1/README.md",
    "notebooks/week02_1/Probabilistic_UQ_CFD.ipynb",
    "lectures/week01_numerical_foundations.pdf",
    "lectures/week02_supervised_learning_rarefaction.pdf",
    "lectures/week02_1_probabilistic_uq.pdf",
    "lectures/source/week02_1_probabilistic_uq.pptx",
    "lectures/source/build_week02_1_probabilistic_uq.mjs",
    "lectures/week03_kinetic_dsmc.pdf",
    "lectures/week04_cavity_surrogates_deeponet.pdf",
    "lectures/week05_06_project_guide.pdf",
    "lectures/week07_cylinder_lbm_neural_surrogate.pdf",
    "lectures/source/week07_cylinder_lbm_neural_surrogate.tex",
    "lectures/week07_1_hypersonic_rarefied_cylinder.pdf",
    "lectures/source/build_week07_1_hypersonic_rarefied_cylinder.py",
    "lectures/week08_gas_dynamics_sciml.pdf",
    "lectures/source/week08_gas_dynamics_sciml.tex",
    "lectures/week09_rarefied_deeponet_case_studies.pdf",
    "lectures/source/week09_rarefied_deeponet_case_studies.tex",
    "lectures/week10_dsmc_data_driven_surrogates.pdf",
    "lectures/source/week10_dsmc_data_driven_surrogates.tex",
    "references/README.md",
    "references/course_references.bib",
    "results/pod_deeponet/deeponet_selection.csv",
    "results/pod_deeponet/README.md",
    "results/pod_deeponet/deeponet_metrics.csv",
    "results/pod_deeponet/deeponet_ghia_metrics.csv",
    "results/pod_deeponet/deeponet_protocol_and_timing.json",
    "results/pod_deeponet/deeponet_predictions.csv",
    "results/pod_deeponet/pod_deeponet_ghia_validation.svg",
    "results/cavity_rom/fom_validation.csv",
    "results/cavity_rom/convergence.csv",
    "results/cavity_rom/selection.csv",
    "results/cavity_rom/blind_metrics.csv",
    "results/cavity_rom/timing.json",
    "results/cavity_rom/validation_protocol.json",
    "results/cavity_rom/validation_summary.json",
    "results/cavity_rom/cavity_rom_model.npz",
    "results/cavity_rom/cavity_rom_validation.png",
    "results/cylinder_lbm/regime_metrics.csv",
    "results/cylinder_lbm/README.md",
    "results/cylinder_lbm/reference_ranges.csv",
    "results/cylinder_lbm/validation_protocol.json",
    "results/cylinder_lbm/validation_summary.json",
    "results/cylinder_grid_convergence/README.md",
    "results/cylinder_grid_convergence/grid_metrics.csv",
    "results/cylinder_grid_convergence/grid_convergence.csv",
    "results/cylinder_grid_convergence/grid_protocol.json",
    "results/cylinder_grid_convergence/grid_summary.json",
    "results/cylinder_grid_convergence/cylinder_grid_independence.png",
    "results/cylinder_grid_convergence/cylinder_grid_independence.pdf",
    "results/cylinder_grid_convergence/re100_D012.npz",
    "results/cylinder_grid_convergence/re100_D018.npz",
    "results/cylinder_grid_convergence/re100_D027.npz",
    "results/cylinder_ml/README.md",
    "results/cylinder_ml/blind_re100_lbm_vs_neural.mp4",
    "results/cylinder_ml/blind_re100_lbm_vs_neural_poster.png",
    "results/cylinder_ml/blind_re100_metrics.json",
    "results/cylinder_ml/blind_re100_model_comparison.csv",
    "results/cylinder_cnn/README.md",
    "results/cylinder_cnn/multiscale_cnn.weights.h5",
    "results/cylinder_cnn/multiscale_cnn_metrics.json",
    "results/cylinder_cnn/training_history.csv",
    "results/cylinder_cnn/re100_validation_downstream.png",
    "results/cylinder_cnn/re100_validation_rollout.png",
    "results/cylinder_cnn/re105_blind_downstream.png",
    "results/cylinder_cnn/re105_retained_rollout.png",
    "results/cylinder_cnn/re105_lbm_vs_multiscale_cnn.mp4",
    "results/cylinder_cnn/re105_lbm_vs_multiscale_cnn_poster.png",
    "results/cylinder_phase/README.md",
    "results/cylinder_phase/phase_stable_metrics.json",
    "results/cylinder_phase/phase_stable_validation.png",
    "results/cylinder_phase/re095_phase_stable_lbm_vs_decoder.mp4",
    "results/cylinder_phase/re095_phase_stable_lbm_vs_decoder.webp",
    "results/cylinder_phase/re095_phase_stable_poster.png",
    "results/cylinder_lbm/cylinder_lbm_regimes.png",
    "results/cylinder_lbm/cylinder_lbm_regimes.pdf",
    "results/cylinder_lbm/re5_teaching_case.npz",
    "results/cylinder_lbm/re20_teaching_case.npz",
    "results/cylinder_lbm/re40_teaching_case.npz",
    "results/cylinder_lbm/re100_teaching_case.npz",
    "results/cylinder_lbm/re180_teaching_case.npz",
    "data/hypersonic_cylinder/README.md",
    "data/hypersonic_cylinder/manifest.json",
    "data/hypersonic_cylinder/cylinder_teaching_subset.npz",
    "results/hypersonic_cylinder_week7_1/metrics.json",
    "results/hypersonic_cylinder_week7_1/mach85_baseline_audit.png",
    "results/gas_dynamics_week8/README.md",
    "results/gas_dynamics_week8/provenance.json",
    "results/gas_dynamics_week8/primary_metrics.csv",
    "results/gas_dynamics_week8/baseline_comparison.csv",
    "results/gas_dynamics_week8/range_generalization.csv",
    "results/gas_dynamics_week8/high_dimensional_scaling.csv",
    "results/gas_dynamics_week8/scattered_baseline.csv",
    "results/gas_dynamics_week8/physical_diagnostics.csv",
    "results/gas_dynamics_week8/application_audit_summary.json",
    "results/gas_dynamics_week8/week8_exact_physics.png",
    "results/gas_dynamics_week8/week8_exact_physics.pdf",
    "results/gas_dynamics_week8/week8_model_evidence.png",
    "results/gas_dynamics_week8/week8_model_evidence.pdf",
    "results/mahdavi_deeponet/README.md",
    "results/mahdavi_deeponet/DATA_LICENSE.md",
    "results/mahdavi_deeponet/provenance.json",
    "results/mahdavi_deeponet/nozzle_centerline_15cases.npz",
    "results/mahdavi_deeponet/nozzle_fields_15cases.npz",
    "results/mahdavi_deeponet/nozzle_flowmllab_selection.csv",
    "results/mahdavi_deeponet/nozzle_flowmllab_heldout_metrics.csv",
    "results/mahdavi_deeponet/nozzle_flowmllab_manifest.json",
    "results/mahdavi_deeponet/nozzle_flowmllab/nozzle_back_pressure_P16_contours.png",
    "results/mahdavi_deeponet/nozzle_flowmllab/nozzle_back_pressure_profiles.png",
    "results/mahdavi_deeponet/nozzle_flowmllab/nozzle_back_pressure_error_summary.png",
    "results/mahdavi_deeponet/nozzle_article_figures/README.md",
    "results/mahdavi_deeponet/nozzle_article_figures/nozzle_throat_X030_profiles.png",
    "results/mahdavi_deeponet/nozzle_article_figures/nozzle_throat_X030_profiles.svg",
    "results/mahdavi_deeponet/step_paper_evidence.csv",
    "results/mahdavi_deeponet/step_source_manifest.json",
    "results/mahdavi_deeponet/step_privileged_input_audit.csv",
    "results/mahdavi_deeponet/step_height_learning_7cases.npz",
    "results/mahdavi_deeponet/step_height_test_2cases.npz",
    "results/mahdavi_deeponet/step_teaching_selection.csv",
    "results/mahdavi_deeponet/step_teaching_test_metrics.csv",
    "results/mahdavi_deeponet/step_teaching_protocol.json",
    "results/mahdavi_deeponet/step_article_contour_manifest.json",
    "results/mahdavi_deeponet/step_article_contour_metrics.csv",
    "results/mahdavi_deeponet/step_article_case_coverage.csv",
    "results/mahdavi_deeponet/step_article_contours/article_figure_06_Kn0p004.png",
    "results/mahdavi_deeponet/step_article_contours/article_figure_06_Kn0p02.png",
    "results/mahdavi_deeponet/step_article_contours/article_figure_06_Kn1_DSMC_only.png",
    "results/mahdavi_deeponet/step_article_contours/article_figure_15_H44.png",
    "results/mahdavi_deeponet/step_article_contours/article_figure_15_H67.png",
    "results/mahdavi_deeponet/step_independent_contour_manifest.json",
    "results/mahdavi_deeponet/step_independent_contour_metrics.csv",
    "results/mahdavi_deeponet/step_independent_contours/held_out_H44_independent.png",
    "results/mahdavi_deeponet/step_independent_contours/held_out_H67_independent.png",
    "results/mahdavi_deeponet/nozzle_paper_field_errors.csv",
    "results/mahdavi_deeponet/nozzle_hard_case_baselines.csv",
    "results/mahdavi_deeponet/nozzle_pod_reference.csv",
    "data/aescte_dsmc/README.md",
    "data/aescte_dsmc/DATA_LICENSE.md",
    "results/aescte_dsmc/README.md",
    "results/aescte_dsmc/data_manifest.json",
    "results/aescte_dsmc/validation_summary.json",
    "results/aescte_dsmc/week10_validation_metrics.csv",
    "results/aescte_dsmc/cavity_fields_14cases.npz",
    "results/aescte_dsmc/diatomic_shock_6cases.npz",
    "results/aescte_dsmc/monatomic_shock_7cases.npz",
    "results/aescte_dsmc/week10_dsmc_reproduction_summary.png",
    "results/probabilistic_uq/README.md",
    "results/probabilistic_uq/protocol.json",
    "results/probabilistic_uq/summary.json",
    "results/probabilistic_uq/blind_metrics.csv",
    "results/probabilistic_uq/calibration.csv",
    "results/probabilistic_uq/probabilistic_uq_validation.png",
    "results/article_validation/re1000_n65.npz",
    "results/article_validation/re1000_n129.npz",
    "results/article_validation/botella_pressure_reference.csv",
    "results/article_validation/pressure_validation_protocol.json",
    "results/dsmc_validation/mohammadzadeh_fig3_dsmc_points.csv",
    "results/dsmc_validation/runs/ref_n40_seed07/wall_pressure.csv",
    "results/dsmc_validation/runs/ref_n40_seed19/wall_pressure.csv",
    "results/dsmc_validation/runs/ref_n40_seed31/wall_pressure.csv",
    "results/dsmc_validation/runs/ref_n60_seed07/wall_pressure.csv",
    "results/article_figures/fig02_cavity_benchmark.png",
    "results/article_figures/fig08_pressure_recovery.png",
    "results/article_figures/fig10a_mohammadzadeh_validation.png",
    "results/article_figures/fig02_cavity_benchmark_metrics.json",
    "results/article_figures/fig08_pressure_recovery_metrics.json",
    "results/article_figures/fig10a_mohammadzadeh_validation_metrics.json",
]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_package_metadata() -> None:
    """Keep the editable Colab install compatible with the active runtime."""
    metadata = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires-python = ">=3.10,<3.14"' in metadata
    assert '"Programming Language :: Python :: 3.13"' in metadata


def parse_notebook_code(source: str, label: str) -> None:
    kept = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("%", "!")):
            continue
        kept.append(line)
    cleaned = "\n".join(kept)
    if cleaned.strip():
        ast.parse(cleaned, filename=label)


def validate_week16_bootstrap(cells: list[dict], label: str) -> None:
    """Week 16 ships its own sparse Colab bootstrap instead of the V1 marker."""
    setup = next(("".join(c.get("source", [])) for c in cells
                  if c.get("cell_type") == "code"), "")
    from qa.late_course_support import bootstrap_source
    expected = '# Late-course checkout setup\n' + bootstrap_source(
        'results/week16_lowboom',
        ['flowmllab', 'qa/week16', 'notebooks/week16', 'results/week16_lowboom'], 'ROOT')
    assert setup.startswith(expected), f"noncanonical guarded Week 16 setup: {label}"
    for fragment in ("verify_identity(", "campaign['dataset_sha256']",
                     "model_audit['checkpoint_sha256']"):
        assert fragment in setup, f"missing Week 16 identity check {fragment!r}: {label}"



def validate_transformer_notebook(notebook: dict, week: int, label: str) -> None:
    """Check the six exact portable/full-checkout student notebook editions."""
    metadata = notebook.get("metadata", {}).get("course", {})
    assert metadata.get("week") == week and metadata.get("edition") == "student", label
    cells = notebook["cells"]
    code = ["".join(c.get("source", [])) for c in cells if c.get("cell_type") == "code"]
    markdown = ["".join(c.get("source", [])) for c in cells if c.get("cell_type") == "markdown"]
    assert code and "RUN_EXERCISES=False" in code, f"student exercise default missing: {label}"
    from qa.late_course_support import bootstrap_source, TRANSFORMER_PATHS
    expected_setup = bootstrap_source('flowmllab/transformer_course.py', TRANSFORMER_PATHS)
    assert code[0].startswith(expected_setup), f"noncanonical guarded course setup: {label}"
    for fragment in (
        "lab.load_data(ROOT)", 'ROOT/"student_runs/transformer_labs"',
        "tempfile.TemporaryDirectory(", "dir=_student_parent", "RUN_OUTPUT=Path(workspace.name)",
        "task_status={i:None for i in range(1,5)}",
    ):
        assert fragment in code[0], f"missing portable setup contract {fragment!r}: {label}"
    spec = json.loads((ROOT / f"course/lessons/week{week}.json").read_text(encoding="utf-8"))
    assert len(spec["tasks"]) == 4, label
    for index, task in enumerate(spec["tasks"], 1):
        prompt = f'## Task {index}: {task["title"]}\n\n{task["prompt"]}'
        assert markdown.count(prompt) == 1, f"canonical task prompt mismatch: {label}, task {index}"
        assert code.count(task["starter"]) == 1, f"canonical starter mismatch: {label}, task {index}"
        checks = "\n".join("        " + line for line in task["checks"].splitlines())
        expected = (f"if RUN_EXERCISES:\n    try:\n{checks}\n"
                    f"        task_status[{index}]=True\n"
                    f"    except NotImplementedError:\n        task_status[{index}]=None\n"
                    f"    except Exception as exc:\n        task_status[{index}]=False\n"
                    f'        print("Task {index} check failed:",type(exc).__name__,str(exc))\n'
                    f"else:\n    task_status[{index}]=None\n"
                    f'print("Task {index}:","PASS" if task_status[{index}] is True else "NOT SUBMITTED" if task_status[{index}] is None else "FAILED")')
        assert code.count(expected) == 1, f"canonical task/status check mismatch: {label}, task {index}"
    assert code[-1] == ('print("Coding tasks passed:",sum(v is True for v in task_status.values()),"/",len(task_status))\n'
                        'workspace.cleanup()'), f"student completion report mismatch: {label}"
    assert all(c.get("id") for c in cells), f"missing transformer cell id: {label}"
    assert not any(o.get("output_type") == "error" for c in cells if c.get("cell_type") == "code"
                   for o in c.get("outputs", [])), f"saved transformer error: {label}"
    guide = ROOT / "docs/TRANSFORMER_COURSE.md"
    assert guide.is_file() and (ROOT / "qa/colab_transformer_bootstrap.py").is_file(), label
    assert "qa/colab_transformer_bootstrap.py" in guide.read_text(encoding="utf-8"), label


def validate_week01_4_ghia_source(source_bytes: bytes, execution_sha256: str,
                                embedded_reference: dict | None = None) -> dict[str, object]:
    """Verify the retained execution fingerprint across LF/CRLF checkouts only.

    The notebook records the original execution bytes, not a newline-neutral
    digest. Accept either complete newline representation of the same content;
    do not strip whitespace, reformat numbers, or normalize anything else.
    """
    import csv
    import io

    canonical_lf = source_bytes.replace(b'\r\n', b'\n')
    assert b'\r' not in canonical_lf, 'Ghia CSV must use LF or CRLF line endings'
    representations = {'LF': canonical_lf, 'CRLF': canonical_lf.replace(b'\n', b'\r\n')}
    assert source_bytes in representations.values(), 'Mixed Ghia CSV line endings are not accepted'
    fingerprints = {ending: hashlib.sha256(payload).hexdigest()
                    for ending, payload in representations.items()}
    assert execution_sha256 in fingerprints.values(), 'Ghia CSV content differs from the execution fingerprint'
    if embedded_reference is not None:
        rows = list(csv.DictReader(io.StringIO(canonical_lf.decode('utf-8'))))
        expected = {}
        for reynolds in (100, 400):
            samples = expected[reynolds] = {}
            for component, coordinate in (('u', 'y'), ('v', 'x')):
                selected = [row for row in rows if int(row['Re']) == reynolds
                            and row['component'] == component]
                assert len(selected) == 17, (reynolds, component)
                samples[coordinate] = [float(row['coordinate']) for row in selected]
                samples[component] = [float(row['value']) for row in selected]
                samples[component + '_flagged'] = [row['flagged'].lower() == 'true' for row in selected]
        assert embedded_reference == expected, 'Embedded Ghia samples differ from the source CSV'
    return {
        'execution_byte_sha256': execution_sha256,
        'source_content_lf_sha256': fingerprints['LF'],
        'checkout_byte_sha256': hashlib.sha256(source_bytes).hexdigest(),
        'execution_line_ending': next(ending for ending, digest_value in fingerprints.items()
                                      if digest_value == execution_sha256),
        'checkout_line_ending': next(ending for ending, payload in representations.items()
                                     if payload == source_bytes),
        'accepted_source_representations': ['LF', 'CRLF'],
        'embedded_samples_verified': embedded_reference is not None,
    }


def validate_week01_4_standalone(notebook: dict, label: str) -> dict[str, object]:
    """Narrow no-bootstrap contract for the embedded CPU spectral/DG lesson."""
    assert label == 'notebooks/week01_4/W1_4_Spectral_DG_CPU.ipynb', label
    metadata = notebook.get('metadata', {}).get('flowmllab', {})
    modules = ['flowmllab/high_order.py', 'flowmllab/high_order_cavity.py']
    assert metadata.get('unit') == '1.4' and metadata.get('standalone') is True, label
    assert metadata.get('algorithm_source') == modules, label
    cells = notebook['cells']
    code = [c for c in cells if c.get('cell_type') == 'code']
    code_source = '\n'.join(''.join(c.get('source', [])) for c in code)
    markdown = '\n'.join(''.join(c.get('source', [])) for c in cells if c.get('cell_type') == 'markdown')
    assert 'needs no repository clone or downloaded fields' in markdown, label
    expected = {}
    for module in modules:
        tree = ast.parse((ROOT / module).read_text(encoding='utf-8'))
        expected.update({node.name: ast.dump(node, include_attributes=False)
                         for node in tree.body if isinstance(node, ast.FunctionDef)})
    tree = ast.parse(code_source)
    actual = {node.name: ast.dump(node, include_attributes=False)
              for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert len(expected) == 18 and all(actual.get(name) == value for name, value in expected.items()), (
        f'Embedded Week 1.4 algorithms differ from tested source: {label}'
    )
    # No clone, network client, external field reader or runtime shell is needed.
    allowed_imports = {'IPython', 'json', 'matplotlib', 'numpy', 'os', 'pandas',
                       'pathlib', 'platform', 'scipy', 'sys', 'time'}
    forbidden_calls = {'read_csv', 'read_table', 'read_json', 'load', 'loadtxt', 'genfromtxt',
                       'read_text', 'read_bytes', 'urlopen', 'urlretrieve', 'system', 'popen',
                       'run', 'Popen', 'check_call', 'check_output', 'open', '__import__',
                       'eval', 'exec', 'get_ipython'}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split('.')[0] in allowed_imports for alias in node.names), label
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module and node.module.split('.')[0] in allowed_imports, label
        elif isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id if isinstance(node.func, ast.Name) else None
            if name == '__import__':
                # Existing display cells import IPython literally to render Markdown.
                assert len(node.args) == 1 and not node.keywords and isinstance(node.args[0], ast.Constant) and node.args[0].value == 'IPython', label
            else:
                assert name not in forbidden_calls, f'External-input/runtime-shell call {name!r}: {label}'
    assignments = {target.id: node.value for node in tree.body if isinstance(node, ast.Assign)
                   for target in node.targets if isinstance(target, ast.Name)}
    reference = ast.literal_eval(assignments['GHIA_REFERENCE'])
    assert set(reference) == {100, 400}, label
    assert all(len(reference[re][component]) == 17 for re in reference for component in ('x', 'y', 'u', 'v')), label
    ghia_source = validate_week01_4_ghia_source(
        (ROOT / 'references/ghia/published_samples.csv').read_bytes(),
        ast.literal_eval(assignments['GHIA_SOURCE_SHA256']), reference)
    assert [c.get('execution_count') for c in code] == list(range(1, len(code) + 1)), label
    assert sum('image/png' in output.get('data', {}) for c in code for output in c.get('outputs', [])) == 11, label
    assert not any(output.get('output_type') == 'error' for c in code for output in c.get('outputs', [])), label
    assert all(c.get('id') for c in cells), label
    return {'embedded_tested_functions': len(expected), 'external_field_reads': False,
            'repository_bootstrap_required': False, 'article_marker_required': False,
            'ghia_source': ghia_source}


def validate_cavity_startup_notebook(notebook, relative):
    """Admit the separate CPU physical-time lesson using its own evidence contract."""
    from qa.build_cavity_startup import load_cases
    source='\n'.join(''.join(c.get('source',[])) for c in notebook['cells'])
    code=[c for c in notebook['cells'] if c.get('cell_type')=='code']
    metadata=notebook.get('metadata',{}).get('flowmllab',{})
    assert metadata.get('lesson')=='week01_2_startup_companion',relative
    assert metadata.get('requires_gpu') is False,relative
    for fragment in ('FLOWMLLAB_CAVITY_STARTUP_BOOTSTRAP_V1','https://github.com/Ehsan-Roohi/FlowMLLab.git',
                     'flowmllab.cavity_startup','simulate_startup(config','load_cases(',
                     'case_summary(', 'presentation.json','sensitivity.json','RUN_FRESH = True',
                     'finite-time','zero area mean','instantaneous'):
        assert fragment in source,(relative,fragment)
    assert code and all(c.get('execution_count') is not None for c in code),relative
    assert not any(o.get('output_type')=='error' for c in code for o in c.get('outputs',[])),relative
    assert sum('image/png' in o.get('data',{}) for c in code for o in c.get('outputs',[]))>=3,relative
    folder=ROOT/'results/cavity_startup'
    execution=json.loads((folder/'notebook_execution.json').read_text())
    assert execution['notebook']==relative
    assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==execution['notebook_sha256']
    cell_source=[{'cell_type':c['cell_type'],'source':''.join(c.get('source',[]))} for c in notebook['cells']]
    assert hashlib.sha256(json.dumps(cell_source,sort_keys=True).encode()).hexdigest()==execution['cell_source_sha256']
    assert execution['code_cells']==execution['executed_code_cells']==len(code)
    assert execution['error_outputs']==0 and execution['figure_outputs']>=5 and execution['video_players']==3
    assert hashlib.sha256((folder/'media/movies.json').read_bytes()).hexdigest()==execution['movie_manifest_sha256']
    for filename, expected in execution['source_sha256'].items():
        assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==expected,filename
    choice=json.loads((folder/'presentation.json').read_text())
    assert execution['presentation']==choice
    path=(folder/choice['trajectory_directory']).resolve()
    assert path.is_relative_to(folder.resolve()),relative
    cases=load_cases(path,[100,400,1000,3200,5000,7500,10000])
    assert all(len(c['times'])==101 and c['times'][-1]==10 for c in cases)
    manifest=json.loads((folder/'simulation_source_manifest.json').read_text())
    assert hashlib.sha256((folder/'simulation_source.tar.gz').read_bytes()).hexdigest()==manifest['archive_sha256']
    for reynolds in (100,400,1000,3200,5000,7500,10000):
        receipt=json.loads((path/f're{reynolds}.json').read_text())
        assert all(manifest[name]==value for name,value in receipt['source_sha256'].items())
    movies=json.loads((folder/'media/movies.json').read_text())
    assert set(movies['fields'])=={'speed','omega','p'}
    for entry in movies['fields'].values():
        assert Path(entry['movie']).name==entry['movie']
        assert hashlib.sha256((folder/'media'/entry['movie']).read_bytes()).hexdigest()==entry['movie_sha256']
        assert np.array_equal(entry['displayed_physical_times'],cases[0]['times'])
    # Recompute the reported sensitivity from hash-admitted native trajectories.
    # Stored JSON alone cannot establish that the teaching numbers remain valid.
    from flowmllab.cavity_startup import compare_trajectories
    comparisons=json.loads((folder/'sensitivity.json').read_text())['comparisons']
    pairs={}
    for reynolds in (1000,7500):
        base=load_cases(folder/'base',[reynolds])[0]
        for variant in ('mesh32','dt_half','correctors'):
            other=load_cases(folder/variant,[reynolds])[0]
            pairs[f'Re{reynolds}_{variant}']=(other,base) if variant=='mesh32' else (base,other)
    for fine in cases:
        reynolds=int(fine['config']['reynolds'])
        coarse=load_cases(folder/('dt_half' if reynolds in (1000,7500) else 'matched64'),[reynolds])[0]
        for setting in ('dt','convection','method','outer_correctors','pressure_correctors'):
            assert coarse['config'][setting]==fine['config'][setting]
        pairs[f'Re{reynolds}_grid64_128']=(coarse,fine)
    assert set(pairs)==set(comparisons) and len(pairs)==13
    for label,(candidate,reference) in pairs.items():
        actual=compare_trajectories(candidate,reference); stored=comparisons[label]
        assert actual['candidate']==stored['candidate'] and actual['reference']==stored['reference'],label
        assert len(actual['frames'])==len(stored['frames'])==101,label
        for a,b in zip(actual['frames'],stored['frames']):
            assert set(a)==set(b),label
            for key,value in a.items():
                if value is None:assert b[key] is None,(label,key)
                else:np.testing.assert_allclose(value,b[key],rtol=1e-10,atol=1e-12,err_msg=label+' '+key)
    report=json.loads((ROOT/'qa/cavity_startup_lecture.json').read_text())
    assert report['base_pages_preserved']==report['original_pages_rendered_identically']==74
    assert len(report['preserved_render_sha256'])==74
    assert hashlib.sha256((ROOT/'lectures/week01_2_pressure_velocity.pdf').read_bytes()).hexdigest()==report['sha256']


def validate_cavity_settling_notebook(notebook, relative):
    """Check the saved-data companion's sparse setup and actual execution."""
    code = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
    setup = ''.join(code[0]['source'])
    for fragment in ('https://github.com/Ehsan-Roohi/FlowMLLab.git',
                     'sparse-checkout', 'results/cavity_settling',
                     'Path.cwd().parents', 'subprocess.run', 'check=True',
                     'sys.path.insert'):
        assert fragment in setup, (relative, fragment)
    assert all(cell.get('execution_count') is not None for cell in code), relative
    outputs = [output for cell in code for output in cell.get('outputs', [])]
    assert not any(output.get('output_type') == 'error' for output in outputs), relative
    receipt = json.loads((ROOT/'results/cavity_settling/notebook_execution.json').read_text())
    assert len(code) == receipt['code_cells'] == 11, relative
    assert sum('image/png' in output.get('data', {}) for output in outputs) == receipt['figure_outputs'] == 8, relative
    assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() == receipt['notebook_sha256'], relative
    cell_source = [{'cell_type':cell['cell_type'], 'source':''.join(cell['source'])} for cell in notebook['cells']]
    assert hashlib.sha256(json.dumps(cell_source, sort_keys=True).encode()).hexdigest() == receipt['cell_source_sha256'], relative


def validate_notebooks() -> tuple[int, int]:
    count = 0
    code_cells = 0
    for path in sorted((ROOT / "notebooks").rglob("*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        assert notebook.get("nbformat") == 4, f"unexpected nbformat: {path}"
        cells = notebook.get("cells", [])
        assert cells, f"empty notebook: {path}"
        full_source = "\n".join("".join(cell.get("source", [])) for cell in cells)
        relative = path.relative_to(ROOT).as_posix()
        colab_url = (
            "https://colab.research.google.com/github/"
            f"Ehsan-Roohi/FlowMLLab/blob/main/{relative}"
        )
        transformer_week = {f'notebooks/week{w}/W{w}_CFD_Transformer.ipynb': w for w in range(17, 23)}.get(relative)
        if transformer_week is not None:
            validate_transformer_notebook(notebook, transformer_week, relative)
        week16_lab = relative == 'notebooks/week16/W16_Supersonic_Shape_Optimization.ipynb'
        week01_2_lab = relative == 'notebooks/week01_2/W1_2_Cavity_Pressure_Velocity.ipynb'
        startup_lab = relative == 'notebooks/week01_2/W1_2_Cavity_Startup_Movies.ipynb'
        if startup_lab:
            validate_cavity_startup_notebook(notebook,relative)
        settling_lab = relative == 'notebooks/week01_2/W1_2_Cavity_Stationarity_and_Resolution.ipynb'
        if settling_lab:
            validate_cavity_settling_notebook(notebook, relative)
        if week01_2_lab:
            assert 'flowmllab/pressure_velocity.py' in full_source and 'https://github.com/Ehsan-Roohi/FlowMLLab.git' in full_source, path
            assert 'subprocess.run' in full_source and 'pip' in full_source, path
        week14_lab = relative == 'notebooks/week14/W14_pyCALC_RANS_PINN_NN.ipynb'
        week15_local = relative.startswith('notebooks/week15/')
        week15_audit = relative == 'notebooks/week15/W15_Geometry_Operators_Step_Audit.ipynb'
        week15_complete = relative == 'notebooks/week15/W15_Complete_Geometry_Generalization.ipynb'
        optional_bridge = relative == 'notebooks/optional_geometry_time_bridge/Geometry_Time_Operator_Bridge.ipynb'
        if optional_bridge:
            assert (ROOT / 'notebooks/optional_geometry_time_bridge/README.md').is_file(), path
            assert 'geometry_time_bridge' in full_source and 'RUN_EXERCISES' in full_source, path
        cavity_followon = relative in {
            'notebooks/week04/W4_Lab5_All_Re_Ghia_Validation.ipynb',
            'notebooks/week04/W4_Lab6_Ghia_Profile_Optimizer_Depth.ipynb',
            'notebooks/week04/W4_Lab7_High_Re_CFD_Ghia.ipynb',
            'notebooks/week04/W4_Lab8_High_Re_Field_DeepONet.ipynb',
            'notebooks/week13/W13_Deep_Cavity_D5_Regional_Accuracy.ipynb',
        }
        if cavity_followon:
            code = [cell for cell in cells if cell.get('cell_type') == 'code']
            setup = ''.join(code[0].get('source', []))
            for fragment in ('flowmllab/ghia.py', 'Path.cwd()', 'Path.cwd().parents',
                             'https://github.com/Ehsan-Roohi/FlowMLLab.git',
                             'subprocess.run', 'check=True', 'sys.path.insert'):
                assert fragment in setup, (relative, fragment)
            assert all(c.get('execution_count') is not None for c in code), relative
            assert all(o.get('output_type') != 'error' for c in code for o in c.get('outputs', [])), relative
            if 'Lab5_' in relative: assert 'RUN_NEW_CFD = False' in full_source
            if 'Lab6_' in relative: assert 'TRAIN_NEW_PROFILE_MODEL = False' in full_source and 'verify_frozen_models' in full_source
            if 'Lab7_' in relative: assert 'high.load_cases' in full_source and 'No Ghia values enter' in full_source
            if 'Lab8_' in relative: assert 'RUN_NEW_CPU_EXPERIMENT = False' in full_source and 'frozen_selection.json' in full_source
            if 'D5_' in relative: assert 'load_bundle' in full_source and 'does not retrain' in full_source
        kinetic_shock_lab = relative == 'notebooks/week10_2/W10_2_BGK_Shakhov_Shock_PINN_DVM.ipynb'
        if kinetic_shock_lab:
            code = [cell for cell in cells if cell.get('cell_type') == 'code']
            assert all(cell.get('execution_count') is not None for cell in code), relative
            outputs = [item for cell in code for item in cell.get('outputs', [])]
            assert sum('image/png' in item.get('data', {}) for item in outputs) >= 9, relative
            assert all(item.get('output_type') != 'error' for item in outputs), relative
            assert not any('FigureCanvasAgg is non-interactive' in ''.join(item.get('text', []))
                           for item in outputs), relative
            for fragment in ('2605.29211v2', 'ks.collision_experiment', 'ks.transverse_counterexample',
                             'five_field_S0', 'common-overlap nodes', '400-cell', '6400-cell',
                             'kp.train(config)', 'LOSS_WEIGHTS', 'DEPTH = 2',
                             'kd.solve(kd.DVMConfig', 'Table H', 'Table I',
                             'RUN_CONTROLLED_STUDY = False'):
                assert fragment in full_source, (relative, fragment)
            receipt = json.loads((ROOT/'results/week10_2_kinetic_shock/execution.json').read_text())
            assert receipt['new_shock_solve'] and receipt['new_neural_training'], relative
            assert receipt['DVM_used_in_training'] is False, relative
            report = json.loads((ROOT/'results/week10_2_kinetic_shock/pinn_cpu_report.json').read_text())
            assert report['DVM_data_used_for_training_or_model_selection'] is False, relative
            assert len(report['runs']) == 7, relative
            for filename, expected in report['artifact_sha256'].items():
                artifact = ROOT/'results/week10_2_kinetic_shock'/filename
                assert hashlib.sha256(artifact.read_bytes()).hexdigest() == expected, filename
        week01_4_lab = relative == 'notebooks/week01_4/W1_4_Spectral_DG_CPU.ipynb'
        if week01_4_lab:
            validate_week01_4_standalone(notebook, relative)
        week01_3_lab = relative == 'notebooks/week01_3/W1_3_Keras_Optimizers.ipynb'
        if week01_3_lab:
            code = [cell for cell in cells if cell.get("cell_type") == "code"]
            assert all(cell.get("execution_count") is not None for cell in code), relative
            assert sum("image/png" in item.get("data", {}) for cell in code
                       for item in cell.get("outputs", [])) == 8, relative
            assert all(item.get("output_type") != "error" for cell in code
                       for item in cell.get("outputs", [])), relative
        # Week 1.3 generates its data; Week 1.4 embeds tested CPU solvers.
        # The exact standalone contract above replaces a clone/article marker.
        # Week14 remains a full-checkout research companion. Week15 has a
        # CPU teaching path with a self-contained sparse Colab setup; external
        # research archives are optional. Weeks17-22 use the canonical guarded
        # setup checked above; the portable ZIP remains an alternative.
        assert week14_lab or week15_local or optional_bridge or week01_2_lab or transformer_week is not None or colab_url in full_source, (
            f"missing direct Colab launcher: {path}"
        )
        assert week14_lab or week15_local or week16_lab or optional_bridge or week01_2_lab or startup_lab or settling_lab or week01_3_lab or week01_4_lab or cavity_followon or transformer_week is not None or "FLOWMLLAB_COLAB_BOOTSTRAP_V1" in full_source, (
            f"missing Colab repository bootstrap: {path}"
        )
        reconstruction_lab = relative == 'notebooks/week11/W11_Lab2_Reconstruction_and_Identification.ipynb'
        if reconstruction_lab:
            assert 'FlowMLLab retained-LBM reconstruction audit v1' in full_source
            assert 'velocity-derived weak references' in full_source
        if week16_lab:
            validate_week16_bootstrap(cells, relative)
            code = [c for c in cells if c.get('cell_type') == 'code']
            # The current student lesson retains a fresh bounded CPU execution.
            # Independent CFD and dataset/checkpoint identity gates are unchanged.
            assert len(code) == 19, f"unexpected Week 16 student cell count: {path}"
            assert any('cone=cone_exact(' in ''.join(c.get('source', [])) for c in code), path
            assert all(c.get('execution_count') is not None for c in code), path
            physical=next(c for c in code if c.get('id')=='late-w16-all-models-code')
            assert any('image/png' in o.get('data', {}) for o in physical.get('outputs', [])), path
            assert not any(o.get('output_type')=='error' for c in code for o in c.get('outputs', [])), path
            for fragment in (
                'np.load(R / "clean_dataset_v801.npz", allow_pickle=False)',
                '"clean_campaign_audit.json"', '"weakwall_design_audit.json"',
                '"clean_model_audit_v801.json"',
                'assert campaign["passed"] and campaign["cases"] == 44',
                'assert design["passed"]', 'assert model_audit["passed"]',
                'model_audit["checkpoint_sha256"]',
                'assert split_counts.to_dict() ==',
                '"train":24, "test":8, "validation":6, "extrapolation":6',
                'train = data["splits"] == "train"',
                'Selected using validation only:',
                'We do **not** propagate the waveform through the atmosphere and do **not** compute PLdB.',
                '["Ground PLdB", "not computed",',
            ):
                assert fragment in full_source, f"missing Week 16 student contract {fragment!r}: {path}"
            # The student analysis reads retained data/audits; it must not save
            # arrays or overwrite evidence while fitting classroom baselines.
            forbidden_writes = {"write_text", "write_bytes", "save", "savez", "savez_compressed", "to_csv", "to_json"}
            for cell in code:
                tree = ast.parse("".join(cell.get("source", [])))
                assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                               and node.func.attr in forbidden_writes for node in ast.walk(tree)), path
        if week14_lab:
            assert 'FlowMLLab teaching adaptation' in full_source
            assert 'not a verified' in full_source
            assert len([c for c in cells if c.get('cell_type')=='code']) == 8
            # Source revisions clear stale outputs; the fresh-kernel CI gate
            # checks execution separately from canonical source validation.
            assert not any(o.get('output_type') == 'error' for c in cells for o in c.get('outputs', [])), path
        if week15_audit:
            assert len([c for c in cells if c.get('cell_type')=='code']) == 13
            assert 'dataset.npz' in full_source and 'def diagnostics(' in full_source
        if week15_complete:
            code = [c for c in cells if c.get('cell_type') == 'code']
            assert len(code) == 20
            for ident in ('late-operator-controls','late-operator-fit','late-operator-test'):
                actual=next(c for c in code if c.get('id')==ident)
                assert actual.get('execution_count') is not None, (path,ident)
                assert any('image/png' in o.get('data', {}) for o in actual.get('outputs', [])), (path,ident)
            assert 'manufactured kinematic flow' in full_source
            assert 'operator_lab.fit(OPERATOR_CONFIG)' in full_source
            assert 'operator_lab.evaluate(operator_model)' in full_source
            assert not any(
                output.get('output_type') == 'error'
                for cell in code for output in cell.get('outputs', [])
            )
            assert 'no double-step motif is used in training or validation' in full_source
            assert 'Selection reads no double-step arrays.' in full_source
        # Week 1 notebooks are short student lessons with their own contract: fully
        # executed, error-free, and one explicit submission list. The instructions
        # for article authors were removed from them on 2026-12-20.
        # The Week 2 notebook has followed the same contract since 2026-12-29.
        week01_lesson = relative.startswith(('notebooks/week01/', 'notebooks/week02/'))
        if week01_lesson:
            code = [cell for cell in cells if cell.get('cell_type') == 'code']
            assert all(cell.get('execution_count') is not None for cell in code), relative
            assert all(item.get('output_type') != 'error' for cell in code for item in cell.get('outputs', [])), relative
            revision = {
                'notebooks/week01/03_cavity_ghia.ipynb': 'Revision 2026-12-22',
                'notebooks/week02/AI_in_Fluids_Week2_Colab_Expanded.ipynb': 'Revision 2026-12-29',
            }.get(relative, 'Revision 2026-12-20')
            assert revision in full_source and 'hat to submit' in full_source, relative
        # The new continuation companion has its own data/execution contract;
        # it is not one of the historical article-aligned notebooks.
        assert week01_lesson or week14_lab or week15_local or reconstruction_lab or week16_lab or optional_bridge or week01_2_lab or startup_lab or settling_lab or week01_3_lab or week01_4_lab or cavity_followon or kinetic_shock_lab or transformer_week is not None or any(
            marker in full_source
            for marker in (
                "MIE690A article-aligned validation v3",
                "MIE690A article-aligned validation v4",
                "MIE690A real-step-data validation v5",
            )
        ), (
            f"missing article-alignment marker: {path}"
        )
        ids = [cell.get("id") for cell in cells if cell.get("id")]
        assert len(ids) == len(set(ids)), f"duplicate cell id: {path}"
        if relative.startswith((
            "notebooks/week02_1/", "notebooks/week07_2/", "notebooks/week08/",
            "notebooks/week09/", "notebooks/week10/",
            "notebooks/week11/", "notebooks/week12/",
        )):
            assert len(ids) == len(cells), f"missing cell id in current teaching notebook: {path}"
        for index, cell in enumerate(cells):
            if cell.get("cell_type") == "code":
                code_cells += 1
                parse_notebook_code("".join(cell.get("source", [])), f"{path}:{index}")
        if path.parent == ROOT / "notebooks" / "week05_06" and path.name.startswith("P"):
            words = sum(
                len("".join(cell.get("source", [])).split())
                for cell in cells
                if cell.get("cell_type") == "markdown"
            )
            minimum = 2000 if path.name.startswith("P6_") else 1000
            assert words >= minimum, f"project notebook lacks learner guidance ({words} words): {path}"
            assert any(
                "MIE690A enriched learner edition v2" in "".join(cell.get("source", []))
                for cell in cells
            ), f"missing learner-edition marker: {path}"
        count += 1
    validate_notebook_index()
    return count, code_cells


def _linked_paths(index: Path, suffix: str, base: Path) -> set[Path]:
    """Return repository-relative paths with `suffix` that `index` links to."""
    text = index.read_text(encoding="utf-8")
    linked: set[Path] = set()
    for target in re.findall(r"\(([^)\s]+" + re.escape(suffix) + r")\)", text):
        if target.startswith(("http://", "https://")):
            marker = "/blob/main/"
            if marker not in target:
                continue
            linked.add(Path(target.split(marker, 1)[1]))
        else:
            linked.add((base / target).resolve().relative_to(ROOT))
    return linked


def validate_notebook_index() -> None:
    """Every notebook must be reachable from the launcher page, and vice versa.

    This replaces a hard-coded notebook count: adding a notebook without listing
    it in notebooks/README.md (or listing one that no longer exists) fails the gate.
    """
    actual = {p.relative_to(ROOT) for p in (ROOT / "notebooks").rglob("*.ipynb")}
    linked = _linked_paths(ROOT / "notebooks" / "README.md", ".ipynb", ROOT / "notebooks")
    missing = sorted(str(p) for p in actual - linked)
    stale = sorted(str(p) for p in linked - actual)
    assert not missing, f"notebooks not linked from notebooks/README.md: {missing}"
    assert not stale, f"notebooks/README.md links to missing notebooks: {stale}"


def validate_article_alignment() -> dict[str, float]:
    result_dir = ROOT / "results" / "article_figures"
    ghia = json.loads(
        (result_dir / "fig02_cavity_benchmark_metrics.json").read_text(encoding="utf-8")
    )
    pressure = json.loads(
        (result_dir / "fig08_pressure_recovery_metrics.json").read_text(encoding="utf-8")
    )
    dsmc = json.loads(
        (result_dir / "fig10a_mohammadzadeh_validation_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    assert float(ghia["u_centerline_relative_l2"]) < 0.20
    assert float(ghia["v_centerline_relative_l2"]) < 0.20
    assert float(pressure["vertical_relative_l2_n129"]) < float(pressure["vertical_relative_l2_n65"])
    assert float(pressure["horizontal_relative_l2_n129"]) < float(pressure["horizontal_relative_l2_n65"])
    assert float(pressure["vertical_relative_l2_n129"]) < 0.07
    assert float(pressure["horizontal_relative_l2_n129"]) < 0.07
    assert float(dsmc["relative_l2"]) < 0.01
    assert float(dsmc["grid_change_40_to_60"]) < 0.015

    ghia_notebook = json.loads(
        (ROOT / "notebooks" / "week01" / "03_cavity_ghia.ipynb").read_text(
            encoding="utf-8"
        )
    )
    dsmc_notebook = json.loads(
        (ROOT / "notebooks" / "week03" / "AI_in_Fluids_Week3_Lab2_Mini_DSMC_Cavity_Revised_Student.ipynb").read_text(
            encoding="utf-8"
        )
    )
    ghia_source = "\n".join("".join(cell.get("source", [])) for cell in ghia_notebook["cells"])
    ghia_opening = "\n".join("".join(cell.get("source", [])) for cell in ghia_notebook["cells"][:6])
    dsmc_opening = "\n".join("".join(cell.get("source", [])) for cell in dsmc_notebook["cells"][:6])
    # Students solve Re=100 first; the Re=400/1000 evidence is Appendix A of the same notebook.
    assert "What to submit" in ghia_source and "Re = 100" in ghia_opening
    assert "build_ghia_velocity_validation" in ghia_source
    assert "build_pressure_validation" in ghia_source
    assert "build_dsmc_wall_pressure_validation" in dsmc_opening
    assert "FIG4_CSV" not in "\n".join("".join(cell.get("source", [])) for cell in dsmc_notebook["cells"])
    return {
        "Ghia_Eu": float(ghia["u_centerline_relative_l2"]),
        "Ghia_Ev": float(ghia["v_centerline_relative_l2"]),
        "pressure_vertical_E": float(pressure["vertical_relative_l2_n129"]),
        "pressure_horizontal_E": float(pressure["horizontal_relative_l2_n129"]),
        "DSMC_wall_pressure_E": float(dsmc["relative_l2"]),
    }


def smoke_common_baseline() -> dict[str, float]:
    sys.path.insert(0, str(ROOT / "common"))
    import w5_common  # noqa: PLC0415

    data = w5_common.require_week4_files(str(ROOT / "data" / "cavity_data.npz"))
    train_re = data["Re"][data["split"].astype(str) == "train"]
    pred = w5_common.interpolate_case(data, 275, train_re)
    report = w5_common.evaluate_prediction(data, 275, pred)
    assert report
    assert all(np.isfinite(value) for value in report.values())
    assert report["relative_L2_uv"] < 0.10, report
    return {key: float(value) for key, value in report.items()}


def validate_pod_deeponet_results() -> dict[str, float]:
    result_dir = ROOT / "results" / "pod_deeponet"
    metrics = pd.read_csv(result_dir / "deeponet_metrics.csv")
    ensemble = metrics[metrics["method"] == "three-seed POD-DeepONet ensemble"].copy()
    assert sorted(ensemble["Re"].astype(int).tolist()) == [175, 275, 375]
    assert float(ensemble["relative_L2_uv"].max()) < 0.005
    assert float(ensemble["relative_L2_p"].max()) < 0.005
    assert float(ensemble["div_l2_pred"].max()) < 1.0e-12
    assert float(ensemble["wall_rms_error"].max()) == 0.0

    ghia = pd.read_csv(result_dir / "deeponet_ghia_metrics.csv")
    assert sorted(ghia["Re"].astype(int).tolist()) == [100, 400]
    ghia_delta = np.max(
        np.abs(
            ghia[["POD_DeepONet_Ghia_Eu", "POD_DeepONet_Ghia_Ev"]].to_numpy()
            - ghia[["CFD_Ghia_Eu", "CFD_Ghia_Ev"]].to_numpy()
        )
    )
    assert float(ghia_delta) < 5.0e-4

    timing = json.loads(
        (result_dir / "deeponet_protocol_and_timing.json").read_text(encoding="utf-8")
    )
    assert timing["selected_heads"]["velocity"]["rank"] == 3
    assert timing["selected_heads"]["velocity"]["hidden"] == [32, 32]
    assert timing["selected_heads"]["velocity"]["input_transform"] == "linear"
    assert timing["selected_heads"]["pressure"]["rank"] == 3
    assert timing["selected_heads"]["pressure"]["hidden"] == [8]
    assert timing["selected_heads"]["pressure"]["input_transform"] == "log"
    assert float(timing["speedup"]) > 100.0
    assert float(timing["CFD_final_residual"]) < 1.0e-6

    predictions = pd.read_csv(result_dir / "deeponet_predictions.csv")
    field_columns = [
        "u_Re175", "v_Re175", "p_Re175",
        "u_Re275", "v_Re275", "p_Re275",
        "u_Re375", "v_Re375", "p_Re375",
    ]
    assert len(predictions) == 65 * 65
    assert predictions[["iy", "ix"]].drop_duplicates().shape[0] == 65 * 65
    assert predictions[["x", "y", *field_columns]].notna().all().all()

    binary_predictions = result_dir / "deeponet_predictions.npz"
    if binary_predictions.is_file():
        with np.load(binary_predictions, allow_pickle=False) as archive:
            assert archive["u"].shape == (3, 65, 65)
            assert archive["v"].shape == (3, 65, 65)
            assert archive["p"].shape == (3, 65, 65)
            assert np.max(np.abs(np.mean(archive["p"], axis=(1, 2)))) < 1.0e-14
            assert archive["seeds"].tolist() == [690, 691, 692]

    return {
        "max_blind_relative_L2_uv": float(ensemble["relative_L2_uv"].max()),
        "max_blind_relative_L2_p": float(ensemble["relative_L2_p"].max()),
        "max_divergence_L2": float(ensemble["div_l2_pred"].max()),
        "max_Ghia_error_change": float(ghia_delta),
        "measured_speedup": float(timing["speedup"]),
    }


def validate_cavity_rom_results() -> dict[str, float]:
    result_dir = ROOT / "results" / "cavity_rom"
    summary = json.loads(
        (result_dir / "validation_summary.json").read_text(encoding="utf-8")
    )
    assert summary["status"] == "pass"
    assert summary["selected_rank"] == 16
    assert summary["selected_deim_dimension"] == 16
    assert summary["blind_Re"] == [175, 275, 375]
    assert float(summary["maximum_blind_velocity_error"]) < 0.01
    assert float(summary["maximum_blind_final_vorticity_error"]) < 0.01
    assert float(summary["maximum_blind_divergence_l2"]) < 1.0e-12
    assert float(summary["maximum_blind_wall_rms_error"]) == 0.0

    fom = pd.read_csv(result_dir / "fom_validation.csv")
    assert fom["Re"].astype(int).tolist() == [100, 400]
    assert float(fom["archive_relative_L2_u_v_omega"].max()) < 5.0e-13
    assert float(fom[["Ghia_relative_L2_u", "Ghia_relative_L2_v"]].max().max()) < 0.20

    convergence = pd.read_csv(result_dir / "convergence.csv")
    for study in ("grid", "time_step"):
        errors = convergence.loc[
            convergence["study"] == study, "relative_L2_uv"
        ].to_numpy()
        assert len(errors) == 3 and np.all(np.diff(errors) < 0.0), (study, errors)

    selection = pd.read_csv(result_dir / "selection.csv")
    assert selection["rank"].astype(int).tolist() == [4, 8, 12, 16]
    accepted = selection[selection["passes_one_percent_gate"]]
    assert accepted["rank"].astype(int).tolist() == [16]

    blind = pd.read_csv(result_dir / "blind_metrics.csv")
    assert sorted(blind["Re"].astype(int).unique().tolist()) == [175, 275, 375]
    assert sorted(blind["method"].unique().tolist()) == ["POD-DEIM", "POD-Galerkin"]
    assert float(blind["max_time_relative_L2_uv"].max()) < 0.01
    assert float(blind["final_relative_L2_omega"].max()) < 0.01
    assert float(blind["wall_rms_error"].max()) == 0.0
    assert float(blind["divergence_l2"].max()) < 1.0e-12

    timing = json.loads((result_dir / "timing.json").read_text(encoding="utf-8"))
    assert float(timing["POD_Galerkin_speedup"]) < 1.0
    assert float(timing["POD_DEIM_speedup"]) > 2.0
    assert float(timing["break_even_query_count"]) > 1.0

    with np.load(result_dir / "cavity_rom_model.npz", allow_pickle=False) as archive:
        assert int(archive["n"]) == 33
        assert archive["pod_modes"].shape == (31 * 31, 16)
        assert archive["nonlinear_basis"].shape == (31 * 31, 16)
        assert archive["deim_indices"].shape == (16,)

    notebook = json.loads(
        (ROOT / "notebooks" / "week04" / "W4_1_Classical_ROM_Cavity.ipynb").read_text(
            encoding="utf-8"
        )
    )
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert "load_deim_model" in source and "simulate_pod_deim" in source
    assert "Stop: blind-test gate" in source
    return {
        "max_blind_relative_L2_uv": float(blind["max_time_relative_L2_uv"].max()),
        "max_blind_final_relative_L2_omega": float(
            blind["final_relative_L2_omega"].max()
        ),
        "POD_Galerkin_speedup": float(timing["POD_Galerkin_speedup"]),
        "POD_DEIM_speedup": float(timing["POD_DEIM_speedup"]),
        "break_even_query_count": float(timing["break_even_query_count"]),
    }


def validate_cylinder_lbm_results() -> dict[str, float]:
    """Recompute the retained Week-7 stability and regime evidence gates."""
    result_dir = ROOT / "results" / "cylinder_lbm"
    metrics = pd.read_csv(result_dir / "regime_metrics.csv")
    assert metrics["Re"].astype(int).tolist() == [5, 20, 40, 100, 180]
    assert metrics["fidelity"].eq("quick").all()
    assert metrics["stability_pass"].astype(bool).all()
    assert metrics["regime_pass"].astype(bool).all()
    assert float(metrics["Mach"].max()) < 0.1
    assert float(metrics["blockage"].max()) <= 0.15
    assert float(metrics["density_drift"].max()) < 0.01

    steady = metrics[metrics["Re"].isin([5, 20, 40])]
    shedding = metrics[metrics["Re"].isin([100, 180])]
    assert steady["observed_regime"].tolist() == [
        "attached", "steady recirculating", "steady recirculating"
    ]
    assert shedding["observed_regime"].eq("periodic shedding").all()
    assert shedding["St"].between(0.14, 0.22).all()
    assert shedding["St_valid"].astype(bool).all()
    assert (shedding["St_cycles"] >= 8.0).all()
    assert (shedding["lift_relative_rms_change"] <= 0.25).all()

    for reynolds in metrics["Re"].astype(int):
        with np.load(result_dir / f"re{reynolds}_teaching_case.npz", allow_pickle=False) as case:
            for field in ("rho", "u", "v", "p", "vorticity", "time_mean_u", "time_mean_v"):
                assert np.isfinite(case[field]).all(), (reynolds, field)
            solid = case["solid"].astype(bool)
            assert np.all(case["u"][solid] == 0.0)
            assert np.all(case["v"][solid] == 0.0)
            metadata = json.loads(str(case["metadata"]))
            assert "analytical circle" in metadata["cylinder_boundary"]
            diagnostic = json.loads(str(case["strouhal_diagnostics"]))
            assert bool(diagnostic["valid"]) == (reynolds >= 100)
            if reynolds == 100:
                assert case["restart_populations"].shape == (*solid.shape, 9)
                assert case["restart_outlet_previous"].shape == (solid.shape[0], 9)
                expected_steps = (
                    int(metadata["completed_steps_before_restart"])
                    + int(metadata["config"]["steps"])
                )
                assert int(case["restart_completed_steps"]) == expected_steps

    protocol = json.loads(
        (result_dir / "validation_protocol.json").read_text(encoding="utf-8")
    )
    assert protocol["profile"] == "quick"
    assert protocol["boundaries"]["cylinder"] == "Bouzidi interpolated circular wall"
    assert "not grid-converged" in " ".join(protocol["limitations"])
    notebook = json.loads(
        (ROOT / "notebooks" / "week07" / "W7_Lattice_Boltzmann_Cylinder_Student.ipynb").read_text(
            encoding="utf-8"
        )
    )
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert "Diagnostic gate: explain the POD failure" in source
    assert "historically withheld" in source
    assert "harmonic-ridge POD" in source
    assert "blind_re100_lbm_vs_neural.mp4" in source
    assert "Four-frame multi-scale CNN" in source
    assert "re105_lbm_vs_multiscale_cnn.mp4" in source
    assert "cubic temporal extrapolation" in source
    assert "50-step recursive audit" in source
    assert "Phase-stable correction: 277 autonomous future fields" in source
    assert "fresh_test_reynolds" in source
    assert "selected_harmonics" in source
    assert "re095_phase_stable_lbm_vs_decoder.mp4" in source

    blind_metrics = json.loads(
        (ROOT / "results" / "cylinder_ml" / "blind_re100_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    assert blind_metrics["split"]["blind_reynolds"] == 100
    assert blind_metrics["split"]["training_reynolds"] == [60, 80, 90, 110, 120, 140]
    assert "not autonomous rollout" in blind_metrics["claim_scope"]
    neural = blind_metrics["neural_blind_metrics"]
    baseline = blind_metrics["harmonic_pod_baseline_metrics"]
    assert neural["combined_relative_l2"] < 0.10
    assert neural["vorticity_relative_l2"] < baseline["vorticity_relative_l2"]
    assert neural["solid_speed_rms_normalized"] == 0.0
    assert (ROOT / "results" / "cylinder_ml" / "blind_re100_lbm_vs_neural.mp4").stat().st_size > 1_000_000

    cnn_metrics = json.loads(
        (ROOT / "results" / "cylinder_cnn" / "multiscale_cnn_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    protocol = cnn_metrics["protocol"]
    assert protocol["development_reynolds"] == [60, 80, 90, 110, 120, 140]
    assert protocol["validation_reynolds"] == 100
    assert protocol["blind_reynolds"] == 105
    assert "not a fresh test" in protocol["blind_status"]
    assert "not autonomous rollout" in protocol["claim_scope"]
    assert protocol["history_frames"] == 4
    assert abs(protocol["dimensionless_snapshot_spacing"] - 0.1041666667) < 1.0e-8
    assert protocol["teacher_forced_one_step"]
    assert cnn_metrics["validation_pass"]
    assert all(cnn_metrics["validation_gates"].values())
    for split_name in ("validation", "blind"):
        split = cnn_metrics[split_name]
        assert split["best_non_neural_baseline"] == "cubic"
        split_metrics = split["models"]
        cnn = split_metrics["prediction"]
        persistence = split_metrics["persistence"]
        cubic = split_metrics["cubic"]
        assert cnn["vorticity_relative_l2"] < cubic["vorticity_relative_l2"] < persistence["vorticity_relative_l2"]
        assert cnn["mean_station_profile_relative_l2"] < cubic["mean_station_profile_relative_l2"] < persistence["mean_station_profile_relative_l2"]
        assert cnn["mean_station_complex_spectral_incoherence"] < cubic["mean_station_complex_spectral_incoherence"]
        assert cnn["solid_speed_max"] == 0.0
        assert len(cnn["stationwise"]) == 4
        assert [row["x_over_d"] for row in cnn["stationwise"]] == [2.0, 4.0, 6.0, 8.0]
        assert all(0.75 <= row["enstrophy_ratio"] <= 1.25 for row in cnn["stationwise"])
    for rollout_name in ("validation_rollout", "blind_rollout"):
        rollout = cnn_metrics[rollout_name]
        assert rollout["status"] == "fails_declared_rollout_gate"
        cnn_rows = {
            int(row["horizon_frames"]): row
            for row in rollout["rows"]
            if row["model"] == "cnn_autoregressive"
        }
        assert sorted(cnn_rows) == [1, 5, 10, 20, 30, 40, 50]
        assert cnn_rows[10]["mean_vorticity_relative_l2"] < 0.15
        assert cnn_rows[20]["mean_vorticity_relative_l2"] > 0.15
    assert cnn_metrics["blind"]["reynolds"] == 105
    assert cnn_metrics["blind"]["models"]["prediction"]["vorticity_relative_l2"] < 0.02
    assert (ROOT / "results" / "cylinder_cnn" / "re105_lbm_vs_multiscale_cnn.mp4").stat().st_size > 1_000_000
    phase_metrics = json.loads(
        (ROOT / "results" / "cylinder_phase" / "phase_stable_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    phase_protocol = phase_metrics["protocol"]
    assert phase_protocol["development_reynolds"] == [90, 110, 120, 140]
    assert phase_protocol["validation_reynolds"] == 100
    assert phase_protocol["fresh_test_reynolds"] == 95
    assert phase_protocol["retained_test_reynolds"] == 105
    assert phase_protocol["initial_true_frames"] == 4
    assert phase_protocol["future_cfd_inputs"] == 0
    assert phase_metrics["selected_harmonics"] == 6
    assert phase_metrics["all_gates_pass"]
    for split_name in ("validation", "fresh_test", "retained_test"):
        split = phase_metrics[split_name]
        assert split["future_frames"] == 277
        assert split["vorticity_global_relative_l2"] < 0.15
        assert split["vorticity_max_frame_relative_l2"] < 0.15
        assert split["strouhal_relative_error"] < 0.02
        assert split["passes"]
    assert (ROOT / "results" / "cylinder_phase" / "re095_phase_stable_lbm_vs_decoder.mp4").stat().st_size > 1_000_000
    return {
        "max_density_drift": float(metrics["density_drift"].max()),
        "Re100_St": float(metrics.loc[metrics["Re"] == 100, "St"].iloc[0]),
        "Re180_St": float(metrics.loc[metrics["Re"] == 180, "St"].iloc[0]),
        "blind_Re100_neural_uvp_error": float(neural["combined_relative_l2"]),
        "blind_Re100_neural_vorticity_error": float(neural["vorticity_relative_l2"]),
        "retained_Re105_CNN_vorticity_error": float(
            cnn_metrics["blind"]["models"]["prediction"]["vorticity_relative_l2"]
        ),
        "fresh_Re95_phase_vorticity_error": float(
            phase_metrics["fresh_test"]["vorticity_global_relative_l2"]
        ),
        "fresh_Re95_phase_strouhal_error": float(
            phase_metrics["fresh_test"]["strouhal_relative_error"]
        ),
    }


def validate_cylinder_grid_results() -> dict[str, float | bool]:
    """Verify the retained, deliberately failed three-grid formal gate."""
    result_dir = ROOT / "results" / "cylinder_grid_convergence"
    metrics = pd.read_csv(result_dir / "grid_metrics.csv")
    convergence = pd.read_csv(result_dir / "grid_convergence.csv")
    summary = json.loads((result_dir / "grid_summary.json").read_text(encoding="utf-8"))
    protocol = json.loads(
        (result_dir / "grid_protocol.json").read_text(encoding="utf-8")
    )

    assert metrics["nodes_per_diameter"].astype(int).tolist() == [12, 18, 27]
    assert metrics["Re"].astype(int).eq(100).all()
    assert np.allclose(metrics["Mach"], metrics["Mach"].iloc[0])
    assert np.allclose(metrics["blockage"], 0.125)
    assert metrics["observation_time_D_over_U"].eq(100).all()
    assert metrics["statistics_start_D_over_U"].eq(45).all()
    assert metrics["statistical_convergence_pass"].astype(bool).all()
    assert convergence["quantity"].tolist() == ["Cd_mean", "St", "Lr_over_D"]
    assert not convergence["valid_asymptotic_sequence"].astype(bool).any()
    assert not convergence["pass"].astype(bool).any()
    assert not summary["grid_independent"] and summary["status"] == "fail"
    for _, row in convergence.iterrows():
        assert row["fine_pair_relative_change_percent"] <= row["fine_pair_gate_percent"]
    assert protocol["changed_parameter"] == "nodes per cylinder diameter"
    assert protocol["nodes_per_diameter"] == [12, 18, 27]
    assert protocol["refinement_ratio"] == 1.5
    assert protocol["next_required_resolution"] == 40
    assert "Gates were not relaxed" in protocol["continuation_rule"]

    for resolution in (12, 18, 27):
        path = result_dir / f"re100_D{resolution:03d}.npz"
        with np.load(path, allow_pickle=False) as case:
            solid = case["solid"].astype(bool)
            for field in ("rho", "u", "v", "p", "vorticity", "time_mean_u"):
                assert np.isfinite(case[field]).all(), (resolution, field)
            assert np.all(case["u"][solid] == 0.0)
            assert np.all(case["v"][solid] == 0.0)
            metadata = json.loads(str(case["metadata"]))
            assert int(metadata["config"]["diameter"]) == resolution
            assert metadata["config"]["nx"] == 20 * resolution
            assert metadata["config"]["ny"] == 8 * resolution

    notebook = json.loads(
        (ROOT / "notebooks/week07/W7_Lattice_Boltzmann_Cylinder_Student.ipynb").read_text(
            encoding="utf-8"
        )
    )
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert "LBM algorithm: one time step in seven operations" in source
    assert "Executed grid study: retain failure, then refine" in source
    assert "richardson" in source.lower() and "GCI" in source
    assert "ML-versus-LBM error cannot repair" in source

    return {
        "finest_nodes_per_diameter": float(metrics["nodes_per_diameter"].iloc[-1]),
        "finest_Cd": float(metrics["Cd_mean"].iloc[-1]),
        "finest_St": float(metrics["St"].iloc[-1]),
        "max_fine_pair_change_percent": float(
            convergence["fine_pair_relative_change_percent"].max()
        ),
        "formal_grid_independent": False,
    }


def validate_week8_gas_dynamics_results() -> dict[str, object]:
    """Verify the pinned evidence, notebook pedagogy, and source boundaries."""
    sys.path.insert(0, str(ROOT))
    from flowmllab.gas_dynamics import validate_week8_evidence  # noqa: PLC0415

    report = validate_week8_evidence(ROOT)
    result_dir = ROOT / "results" / "gas_dynamics_week8"
    provenance = json.loads(
        (result_dir / "provenance.json").read_text(encoding="utf-8")
    )
    assert "not_permitted" in provenance["claim_boundary"]
    assert "other eight distributed cases remain unverified" in provenance[
        "claim_boundary"
    ]["su2_status"]

    lab1 = json.loads(
        (ROOT / "notebooks/week08/W8_Lab1_Exact_Gas_Dynamics_Student.ipynb").read_text(
            encoding="utf-8"
        )
    )
    lab2 = json.loads(
        (ROOT / "notebooks/week08/W8_Lab2_Gas_Dynamics_SciML_Evidence_Student.ipynb").read_text(
            encoding="utf-8"
        )
    )
    lab1_source = "\n".join("".join(cell.get("source", [])) for cell in lab1["cells"])
    lab2_source = "\n".join("".join(cell.get("source", [])) for cell in lab2["cells"])
    assert "Exact gas dynamics before machine learning" in lab1_source
    assert "nine classical chapter notebooks" in lab1_source
    assert "other eight distributed cases remain" in lab1_source
    assert "deliberately ill-posed inverse" in lab2_source
    assert "The baseline can win" in lab2_source
    assert "Ordinary blind accuracy is not edge generalization" in lab2_source
    assert "Dimensional scaling under a matched offline budget" in lab2_source
    return report


def validate_week9_mahdavi_deeponet_results() -> dict[str, object]:
    """Verify the public DSMC derivative, paper tables, and claim boundaries."""
    sys.path.insert(0, str(ROOT))
    from flowmllab.mahdavi_deeponet import validate_week9_evidence  # noqa: PLC0415

    report = validate_week9_evidence(ROOT)
    result_dir = ROOT / "results" / "mahdavi_deeponet"

    step = pd.read_csv(result_dir / "step_paper_evidence.csv")
    step_values = step.pivot(
        index="objective", columns="scope", values="reported_error_percent"
    )
    assert abs(float(step_values.loc["MSE", "full_domain"]) - 2.1739) < 1e-10
    assert abs(float(step_values.loc["MSE", "recirculation_zone"]) - 14.6135) < 1e-10
    assert abs(float(step_values.loc["Zonal", "full_domain"]) - 2.2254) < 1e-10
    assert abs(float(step_values.loc["Zonal", "recirculation_zone"]) - 11.9413) < 1e-10

    field_errors = pd.read_csv(result_dir / "nozzle_paper_field_errors.csv")
    assert sorted(field_errors["held_out_pressure_kpa"].unique().tolist()) == [16, 25, 30]
    assert sorted(field_errors["field"].unique().tolist()) == [
        "Mach", "U", "V", "density", "pressure", "temperature"
    ]
    assert len(field_errors) == 18

    baselines = pd.read_csv(result_dir / "nozzle_hard_case_baselines.csv")
    aligned = baselines[baselines["model"] == "Shock-aligned reduced d"].iloc[0]
    cartesian = baselines[
        baselines["model"] == "Cartesian Hadamard branch/trunk"
    ].iloc[0]
    assert float(aligned["shock_window_mean_percent"]) == 9.12
    assert float(aligned["shock_window_std_percent"]) == 1.01
    assert float(cartesian["shock_window_mean_percent"]) == 34.95
    assert baselines["evidence_status"].eq(
        "retained final-article Table XIII evidence"
    ).all()

    provenance = json.loads(
        (result_dir / "provenance.json").read_text(encoding="utf-8")
    )
    assert provenance["source_commit"] == "e1b234ba499408d3b6224633972f939f3b2301d6"
    assert len(provenance["source_files_sha256"]) == 15
    assert "real DSMC" in provenance["claim_boundary"]["microstep_data"]
    assert "does not receive" in provenance["claim_boundary"]["microstep_teaching_model"]
    assert "privileged-input" in provenance["claim_boundary"]["microstep_published_model"]
    assert "not the paper's trained six-output DeepONet" in provenance["claim_boundary"]["micro_nozzle_teaching_model"]

    step_manifest = json.loads(
        (result_dir / "step_source_manifest.json").read_text(encoding="utf-8")
    )
    assert step_manifest["source_commit"] == "c3f211376b42b8dc30daad380eaef5e0ab800b5c"
    assert step_manifest["height_percent"] == [16, 21, 25, 33, 44, 50, 58, 67, 75]
    assert step_manifest["split"]["held_out_test_percent"] == [44, 67]
    assert len(step_manifest["smoothed_files"]) == 9
    assert step_manifest["study_scope"]["joint_generalization"] == "not demonstrated"
    assert step_manifest["derived_archives_sha256"] == report["step_dataset"]["archive_sha256"]
    assert report["step_dataset"]["file_level_test_isolation"] is True
    assert report["step_teaching_validation"]["test_used_for_selection"] is False
    assert report["step_teaching_validation"]["selected_alpha"] == 0.6

    patch_audit = pd.read_csv(result_dir / "step_privileged_input_audit.csv")
    assert patch_audit["height_percent"].tolist() == [44, 67]
    assert (
        patch_audit["target_patch_nearest_sample_relative_l2_percent"]
        < patch_audit["upstream_stored_prediction_relative_l2_percent"]
    ).all()

    lab1 = json.loads(
        (
            ROOT / "notebooks/week09/W9_Lab1_Microstep_Zonal_DeepONet_Student.ipynb"
        ).read_text(encoding="utf-8")
    )
    lab2 = json.loads(
        (
            ROOT / "notebooks/week09/W9_Lab2_Shock_Aligned_Nozzle_DeepONet_Student.ipynb"
        ).read_text(encoding="utf-8")
    )
    lab1_source = "\n".join("".join(cell.get("source", [])) for cell in lab1["cells"])
    lab2_source = "\n".join("".join(cell.get("source", [])) for cell in lab2["cells"])
    assert "nine real DSMC height fields" in lab1_source
    assert "model uses only $h/H$" in lab1_source
    assert "Freeze the case-wise split and selection rule" in lab1_source
    assert "Stop: held-out geometry gate" in lab1_source
    assert "step_height_test_2cases.npz" in lab1_source
    assert "independent coordinate surrogate" in lab1_source
    assert "Joint" in lab1_source and "has not been demonstrated" in lab1_source
    assert "all 15 real" in lab2_source and "public DSMC snapshots" in lab2_source
    assert "leave-one-case-out" in lab2_source
    assert "Stop: held-out pressure gate" in lab2_source
    assert "run_nozzle_field_validation.py" in lab2_source
    assert "physical-coordinate and shock-aligned interpolation baselines" in lab2_source
    nozzle_rows = report["nozzle_flowmllab_validation"]["held_out_metrics"]
    assert len(nozzle_rows) == 18
    assert max(float(row["selected_global_relative_l2_percent"]) for row in nozzle_rows) < 15.0
    return report


def validate_probabilistic_uq_results() -> dict[str, object]:
    """Verify the Week-2.1 UQ evidence, blind split, and originality boundary."""
    sys.path.insert(0, str(ROOT))
    from flowmllab.probabilistic_uq import (  # noqa: PLC0415
        validate_probabilistic_uq_evidence,
    )

    report = validate_probabilistic_uq_evidence(ROOT)
    notebook = json.loads(
        (
            ROOT / "notebooks/week02_1/Probabilistic_UQ_CFD.ipynb"
        ).read_text(encoding="utf-8")
    )
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert "Observation model before loss function" in source
    assert "Blind gate" in source
    assert "coverage over correlated CFD nodes is descriptive" in source
    assert "No restricted course handout" in source
    policy = (ROOT / "THEORY_SOURCE_POLICY.md").read_text(encoding="utf-8")
    assert "Homework, solution sets" in policy
    assert "Independent-authoring workflow" in policy
    return report


def validate_week10_aescte_results() -> dict[str, object]:
    """Verify the article-backed DSMC data and retained numerical gates."""
    result_dir = ROOT / "results" / "aescte_dsmc"
    manifest = json.loads((result_dir / "data_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((result_dir / "validation_summary.json").read_text(encoding="utf-8"))
    assert manifest["article"]["doi"] == "10.1016/j.ast.2025.110785"
    assert len(manifest["source_file_sha256"]) == 85
    for relative, expected in manifest["source_file_sha256"].items():
        assert digest(ROOT / relative) == expected, f"Week-10 source hash mismatch: {relative}"
    for relative, expected in manifest["derived_file_sha256"].items():
        assert digest(ROOT / relative) == expected, f"Week-10 archive hash mismatch: {relative}"
    metrics = pd.read_csv(result_dir / "week10_validation_metrics.csv")
    assert len(metrics) == 34
    assert summary["status"] == "pass"
    assert summary["cavity_primary_max_nrmse_percent"] < 2.0
    assert summary["shock_max_relative_l2_percent"] < 1.5
    assert summary["cavity_100_ms_target_available"] is False
    assert summary["diatomic_mach_2_target_available"] is False
    for filename, expected in summary["figures_sha256"].items():
        assert digest(result_dir / filename) == expected
    return summary


def validate_hypersonic_cylinder_results() -> dict[str, object]:
    """Verify the Week-7.1 provenance, split, baseline, and claim boundary."""
    from flowmllab.hypersonic_cylinder import (  # noqa: PLC0415
        validate_hypersonic_cylinder_evidence,
    )

    report = validate_hypersonic_cylinder_evidence(ROOT)
    assert report["cases"] == 20
    assert report["points"] == 44_500
    assert report["paper_doi"] == "10.1063/5.0334590"
    retained = json.loads(
        (ROOT / "results/hypersonic_cylinder_week7_1/mlp_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    interpolation = retained["splits"]["interpolation"]
    baseline = interpolation["linear_case_baseline_relative_l2"]
    teaching = interpolation["teaching_operator_relative_l2"]
    assert retained["teaching_model"]["name"] == "trained 3x96 tanh MLP"
    assert all(value < 0.05 for value in retained["splits"]["train"]["teaching_operator_relative_l2"].values())
    assert all(value < 0.01 for value in baseline.values())
    assert all(teaching[name] > baseline[name] for name in baseline)
    notebook = json.loads(
        (
            ROOT
            / "notebooks/week07_1/W7_1_Hypersonic_Rarefied_Cylinder_DeepONet.ipynb"
        ).read_text(encoding="utf-8")
    )
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert "Mandatory strong baseline" in source
    assert "does **not** report the published full-resolution accuracy" in source
    assert "RUN_FULL_NEURAL = False" in source
    assert "fit_cylinder_mlp" in source
    assert all(cell.get("id") for cell in notebook["cells"])
    assert len({cell["id"] for cell in notebook["cells"]}) == len(notebook["cells"])
    return report


def validate_week01_1_results() -> dict[str, object]:
    """Recompute the Week-1.1 scientific-software acceptance contract."""

    from flowmllab.scientific_software import validate_week01_1_evidence  # noqa: PLC0415

    report = validate_week01_1_evidence(ROOT)
    assert report["decision"] == "accept"
    assert all(report["gates"].values())
    assert float(report["verification"]["observed_order"]) >= 1.90
    assert float(report["cavity"]["archive_vorticity_relative_l2"]) <= 4.0e-2
    notebook = json.loads(
        (ROOT / "notebooks/week01_1/W1_1_AI_Assisted_Scientific_Software.ipynb").read_text(
            encoding="utf-8"
        )
    )
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert "Axis-swapped relative L2" in source
    assert "Required AI-use disclosure" in source
    assert "This notebook is intentionally vendor-neutral" in source
    assert all(cell.get("id") for cell in notebook["cells"])
    return report


def validate_week16_results() -> dict:
    import io, zipfile
    evidence = ROOT / "results/week16_lowboom"
    summary = json.loads((evidence / "summary.json").read_text())
    report = json.loads((evidence / "release_check.json").read_text())
    assert report["release_ready"] and all(report["scientific_checks"].values())
    assert digest(evidence / "dataset.npz") == summary["dataset_sha256"]
    with np.load(evidence / "dataset.npz") as data:
        assert len(data["parameters"]) == len(np.unique(data["parameters"], axis=0)) == 44
        assert {s: int(sum(data["splits"] == s)) for s in set(data["splits"])} == {"train":24,"validation":6,"test":8,"extrapolation":6}
        assert np.isfinite(data["waveforms"]).all() and (data["cd"] > 0).all()
        with zipfile.ZipFile(evidence / "numerical_evidence.zip") as archive:
            assert archive.testzip() is None
            for i, name in enumerate(data["names"]):
                row = json.loads(archive.read(f"runs/{name}/metrics.json"))
                assert row["converged"] and row["residual_drop"] >= 5
                with np.load(io.BytesIO(archive.read(f"runs/{name}/extracted.npz"))) as pressure:
                    assert np.array_equal(data["waveforms"][i], pressure["cp"][1])
                assert data["cd"][i] == row["cd_pressure"]
            pairs = [("baseline_fine_stable", "optimized_fine", "fine"), ("baseline_finer", "optimized_finer", "finer")]
            for baseline, optimized, key in pairs:
                base = json.loads(archive.read(f"runs/{baseline}/metrics.json"))
                opt = json.loads(archive.read(f"runs/{optimized}/metrics.json"))
                actual = 1 - opt["peak_cp"] / base["peak_cp"]
                assert abs(actual - summary["validation"][f"peak_reduction_{key}"]) < 1e-12
                assert actual > 0.05 and opt["cd_pressure"] <= 1.02 * base["cd_pressure"]
    # Historical archive identity above remains checked; acceptance uses the new evidence.
    ref = evidence / "reference"
    campaign = json.loads((ref / "clean_campaign_audit.json").read_text())
    model = json.loads((ref / "clean_model_audit_v801.json").read_text())
    design = json.loads((ref / "weakwall_design_audit.json").read_text())
    cone = json.loads((ref / "cone_refinement_v801.json").read_text())
    assert report["release_scope"] == "validated_core"
    nasa = report["deferred_extensions"]["NASA"]
    assert nasa["status"] == "failed_deferred"
    assert nasa["passed"] is False and nasa["included_in_release"] is False
    assert "NASA_three_mesh_experimental_comparison" not in report["scientific_checks"]
    required = {"clean_44_case_physical_and_numerical_checks", "new_clean_neural_model",
                "retained_design_recomputation", "Taylor_Maccoll_refined_family"}
    assert required <= report["scientific_checks"].keys()
    assert all(r["passed"] for r in [campaign, model, design, cone])
    assert campaign["cases"] == 44 and all(r["checks"]["passed"] for r in campaign["runs"])
    assert digest(ref / "clean_dataset_v801.npz") == campaign["dataset_sha256"] == model["dataset_sha256"]
    assert digest(ref / "clean_model_v801.npz") == model["checkpoint_sha256"]
    assert digest(ref / "weakwall_design_test.npz") == design["compact_arrays_sha256"]
    assert report["reference_extension"]["passed"]
    assert report["reference_extension"]["release_scope"] == "validated_core"
    assert report["notebook_execution_method"] == "nbclient with a real Jupyter kernel"
    return {"status":"pass", "release_scope":"validated_core", "NASA":nasa, "dataset_cases":44, "peak_reduction_finer":design["design_pairs"][1]["peak_reduction"], "clean_model_finer_wave_error":model["finer_mesh"]["wave_relative_l2"]}


def validate_pdfs() -> int:
    pdfs = sorted((ROOT / "lectures").glob("*.pdf"))
    actual = {p.relative_to(ROOT) for p in pdfs}
    linked = _linked_paths(ROOT / "lectures" / "README.md", ".pdf", ROOT / "lectures")
    linked = {p for p in linked if p.parent == Path("lectures")}
    missing = sorted(str(p) for p in actual - linked)
    stale = sorted(str(p) for p in linked - actual)
    assert not missing, f"lecture PDFs not linked from lectures/README.md: {missing}"
    assert not stale, f"lectures/README.md links to missing PDFs: {stale}"
    for path in pdfs:
        result = subprocess.run(
            ["pdfinfo", str(path)], check=True, capture_output=True, text=True
        )
        assert "Pages:" in result.stdout and "Page size:" in result.stdout
    return len(pdfs)



def source_crosscheck_detail(record: dict[str, object]) -> str:
    """Render the already-validated result; supplied-source success has no reason key."""
    if "reason" in record:
        return str(record["reason"])
    fields = {key: record[key] for key in ("source_commit", "height_percent", "compact_archive_match")
              if key in record}
    return json.dumps(fields, sort_keys=True)


def main() -> None:
    missing = [name for name in REQUIRED if not (ROOT / name).is_file()]
    assert not missing, "missing release files: " + ", ".join(missing)
    validate_package_metadata()
    actual = digest(ROOT / "data" / "cavity_data.npz")
    assert actual == EXPECTED_DATA_SHA256, (actual, EXPECTED_DATA_SHA256)
    notebooks, code_cells = validate_notebooks()
    subprocess.run([sys.executable, str(ROOT / 'qa/verify_week14.py'), '--source-only'], check=True)
    metrics = smoke_common_baseline()
    deeponet_metrics = validate_pod_deeponet_results()
    cavity_rom_metrics = validate_cavity_rom_results()
    cylinder_metrics = validate_cylinder_lbm_results()
    cylinder_grid_metrics = validate_cylinder_grid_results()
    week8_metrics = validate_week8_gas_dynamics_results()
    week9_metrics = validate_week9_mahdavi_deeponet_results()
    week10_metrics = validate_week10_aescte_results()
    uq_metrics = validate_probabilistic_uq_results()
    hypersonic_cylinder_metrics = validate_hypersonic_cylinder_results()
    scientific_software_metrics = validate_week01_1_results()
    article_metrics = validate_article_alignment()
    week16_metrics = validate_week16_results()
    pdfs = validate_pdfs()
    excluded_roots = {".external", ".tools", ".git", ".venv", "tmp", "venv"}
    python_files = sorted(
        path
        for path in ROOT.rglob("*.py")
        if excluded_roots.isdisjoint(path.relative_to(ROOT).parts)
    )
    for path in python_files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    report = {
        "status": "pass",
        "notebooks": notebooks,
        "code_cells": code_cells,
        "lecture_pdfs": pdfs,
        "python_files": len(python_files),
        "dataset_sha256": actual,
        "metrics": {
            "cavity_interpolation": metrics,
            "pod_deeponet": deeponet_metrics,
            "cavity_rom": cavity_rom_metrics,
            "cylinder_lbm": cylinder_metrics,
            "cylinder_grid": cylinder_grid_metrics,
            "hypersonic_cylinder": hypersonic_cylinder_metrics,
            "week8_gas_dynamics": week8_metrics,
            "week9_mahdavi": week9_metrics,
            "week10_dsmc": week10_metrics,
            "probabilistic_uq": uq_metrics,
            "scientific_software": scientific_software_metrics,
            "article_alignment": article_metrics,
            "week16_supersonic_design": week16_metrics,
        },
    }
    report_path = ROOT / "output/qa/release_qa_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    source_check = week9_metrics["step_source_crosscheck"]
    summaries = [
        ("notebooks", "pass", f"{notebooks} notebooks; {code_cells} code cells parsed"),
        ("lectures", "pass", f"{pdfs} PDFs"),
        ("python", "pass", f"{len(python_files)} files parsed"),
        ("core_dataset", "pass", actual),
        ("week7_grid", "pass", "formal asymptotic failure retained"),
        ("week9_upstream_source", source_check["status"], source_crosscheck_detail(source_check)),
        ("full_report", "written", str(report_path.relative_to(ROOT))),
    ]
    print("FLOWMLLAB_RELEASE_QA_PASS")
    for name, status, detail in summaries:
        print(f"{name}: {status} - {detail}")


if __name__ == "__main__":
    main()

