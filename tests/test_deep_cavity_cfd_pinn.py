"""The tables of the deep box (CFD beside a physics-informed network) must fit the stored fields."""
import importlib.util
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / 'results/deep_cavity_cfd_pinn'


def test_tables_fit_the_fields():
    spec = importlib.util.spec_from_file_location('deep_box_numbers', FOLDER / 'check_numbers.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.compare() == []


def test_failed_runs_are_shown():
    text = (FOLDER / 'errors_3d.csv').read_text(encoding='utf-8')
    assert 'attempt A stage 4' in text and 'attempt B stage 3' in text
