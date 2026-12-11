from pathlib import Path

import pytest

from mscalib.cli import main
from mscalib.config import load_params
from mscalib.errors import InputError


def test_unknown_parameter_is_not_silently_ignored(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("solver:\n  wrong_iteration_key: 5\n", encoding="utf-8")
    with pytest.raises(InputError, match="Unknown"):
        load_params(path)


def test_invalid_noise_is_rejected(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("noise:\n  pixel_sigma: 0\n", encoding="utf-8")
    with pytest.raises(InputError, match="positive"):
        load_params(path)


def test_cli_never_overwrites_existing_results(tmp_path):
    calibration = tmp_path / "calibration.json"
    calibration.write_text('{"keep":true}', encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["nonexistent.bag", "--output", str(tmp_path)])
    assert exc.value.code == 2
    assert calibration.read_text(encoding="utf-8") == '{"keep":true}'
    assert not (tmp_path / "run.log").exists()


def test_demo_configuration_loads():
    root = Path(__file__).resolve().parents[1]
    params = load_params(root / "config" / "solver_demo.yaml")
    assert params["spline"]["knot_interval"] == 0.075
