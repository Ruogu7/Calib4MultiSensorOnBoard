import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
from docx import Document
from docx.oxml.ns import qn

from mscalib import cli
from mscalib.config import DEFAULT_PARAMS, load_params
from mscalib.errors import InputError
from mscalib.output.omml import omath
from mscalib.output.report_content import evaluate
from mscalib.output.report_docx import FAIL, NODATA, PARTIAL, PASS, aggregate, judge
from mscalib.output.word_report import REPORT_FILENAME, RunData, read_junit, write_word_report


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


@pytest.fixture
def results(tmp_path):
    def stats(error, count=2):
        return dict(count=count, median=error, rmse=error, p95=error)

    sensors = {
        name: dict(kind=kind, status='candidate', translation_m=[1.0, 0.0, 1.5],
                   display_yaw_pitch_roll_deg=[0.0, 0.0, 0.0], time_offset_s=0.0,
                   std=[1e-4] * 7, observations=40, weak_parameter_indices=[])
        for name, kind in (('cam_front', 'camera'), ('lidar_front', 'lidar'))
    }
    calibration = dict(
        schema_version=1, sensors=sensors,
        run=dict(duration_s=1.0, messages={'imu': 201}, program_version='0.1.0'),
        gnss=dict(lever_arm_m=[-0.3, 0.0, 1.5], time_offset_s=0.0,
                  covariance_4x4=(np.eye(4) * 1e-4).tolist(), status='candidate'),
    )
    validation = dict(
        gnss_imu=dict(position_m=stats(0.02),
                      axis_rmse_m=[np.sqrt(0.0002), np.sqrt(0.0002), 0.0],
                      holdout_time_s=[0.0, 1.0], residual_m=[[0.02, 0.0, 0.0], [0.0, 0.02, 0.0]]),
        camera_reprojection_px={'cam_front': dict(stats(0.5), triangulated_tracks=2, candidate_tracks=2)},
        camera_lidar={'cam_front': dict(landmark_to_plane_m=stats(0.01),
                                       matched_fraction=0.5, candidates=4)},
        lidar_imu_map_m={'lidar_front': dict(stats(0.005), heldout_scans=1, matched_fraction=0.8)},
    )
    _write_json(tmp_path / 'calibration.json', calibration)
    _write_json(tmp_path / 'validation.json', validation)
    return tmp_path


def test_omml_constructs_are_native_word_math():
    math = omath(r'\hat{\mathbf{R}}_{IS}^{T}\mathbf{p}_{k}'
                 r'+\sqrt{\frac{1}{N}\sum_{i=1}^{N}{e_{i}^{2}}}'
                 r'=\left\lVert\boldsymbol{\delta}\right\rVert+\sigma^2')
    assert math.tag == qn('m:oMath')
    for tag in ('m:acc', 'm:sSubSup', 'm:sSub', 'm:sSup', 'm:rad', 'm:f', 'm:nary', 'm:d'):
        assert math.find('.//' + qn(tag)) is not None
    operand = math.find('.//' + qn('m:nary') + '/' + qn('m:e'))
    assert ''.join(operand.itertext()) == 'ei2'
    assert math.find('.//' + qn('m:sty')).get(qn('m:val')) == 'b'
    text = ''.join(math.itertext())
    assert '\\' not in text and '=' in text


@pytest.mark.parametrize('latex', [r'\unsupported{x}', r'\left(x', 'x_'])
def test_omml_rejects_unsupported_input(latex):
    with pytest.raises(ValueError):
        omath(latex)


def test_word_report_from_minimal_results(results):
    path = write_word_report(results, update_fields_on_open=False)
    doc = Document(path)
    assert path.name == REPORT_FILENAME
    assert len(doc.element.xpath('.//m:oMathPara')) == 18
    assert len(doc.element.xpath('.//m:oMath')) > 80
    assert len(doc.inline_shapes) == 5
    text = '\n'.join(p.text for p in doc.paragraphs)
    table_text = '\n'.join(cell.text for table in doc.tables for row in table.rows for cell in row.cells)
    assert 'truth_evaluation.json' in text
    assert 'cam_front' in table_text and 'lidar_front' in table_text
    assert '2.00' in table_text
    assert doc.settings.element.find(qn('w:updateFields')) is None
    assert len(list((results / 'report_figures').glob('*.png'))) == 5
    assert not list(results.glob('*.partial.docx'))


def test_word_report_includes_truth_only_when_present(results):
    truth = dict(
        thresholds=dict(rotation_deg=10.0, translation_m=10.0, time_ms=100.0),
        sensors={
            'cam_front': dict(rotation_error_deg=0.01, translation_error_m=0.005,
                              time_error_ms=-0.1, local_conditional_nees=2.0, meets_example_thresholds=False),
            'lidar_front': dict(rotation_error_deg=0.03, translation_error_m=0.005,
                                time_error_ms=0.1, local_conditional_nees=20.0, meets_example_thresholds=True),
            'gnss': dict(lever_error_m=0.01, time_error_ms=-0.2),
        },
    )
    _write_json(results / 'truth_evaluation.json', truth)
    _write_json(results / 'run_configuration.json',
                dict(validation=dict(targets=dict(rot_deg=0.02, pos_m=0.01, dt_s=0.0005))))
    (results / 'tests.xml').write_text(
        '<testsuites><testsuite timestamp="2026-01-01T00:00:00">'
        '<testcase classname="sample" name="test_sample"/></testsuite></testsuites>', encoding='utf-8')
    run = RunData(results)
    assert evaluate(run)['truth']['meets'] == {'cam_front': True, 'lidar_front': False}
    path = write_word_report(results)
    doc = Document(path)
    table_text = '\n'.join(cell.text for table in doc.tables for row in table.rows for cell in row.cells)
    assert 'test_sample' in table_text and '0.01' in table_text
    assert len(doc.inline_shapes) == 6
    assert doc.settings.element.find(qn('w:updateFields')).get(qn('w:val')) == 'true'
    truth_table = next(t for t in doc.tables if t.cell(0, 0).text == '\u8bbe\u5907')
    assert truth_table.rows[1].cells[-1].text == PASS
    assert truth_table.rows[2].cells[-1].text == FAIL


def test_word_report_never_overwrites_existing_file(results):
    path = results / REPORT_FILENAME
    path.write_bytes(b'keep this document')
    with pytest.raises(FileExistsError, match='overwrite'):
        write_word_report(results)
    assert path.read_bytes() == b'keep this document'
    assert not (results / 'report_figures').exists()


def test_word_report_requires_calibration_results(tmp_path):
    with pytest.raises(FileNotFoundError, match='calibration.json'):
        write_word_report(tmp_path)
    _write_json(tmp_path / 'calibration.json', {})
    with pytest.raises(FileNotFoundError, match='validation.json'):
        write_word_report(tmp_path)


def test_read_junit_counts_nested_cases_once(tmp_path):
    path = tmp_path / 'tests.xml'
    path.write_text(
        '<testsuites><testsuite timestamp="2026-01-01"><testcase name="pass"/>'
        '<testsuite><testcase name="fail"><failure/></testcase>'
        '<testcase name="skip"><skipped/></testcase>'
        '<testcase name="error"><error/></testcase></testsuite></testsuite></testsuites>',
        encoding='utf-8',
    )
    data = read_junit(path)
    assert data['timestamp'] == '2026-01-01'
    assert [c['outcome'] for c in data['cases']] == ['passed', 'failed', 'skipped', 'error']


def test_report_judgements_preserve_missing_coverage():
    assert judge(None, 1.0) == NODATA
    assert aggregate([NODATA, NODATA]) == NODATA
    assert aggregate([PASS, NODATA]) == PARTIAL
    assert aggregate([PASS, PASS]) == PASS
    assert aggregate([PASS, FAIL]) == PARTIAL
    assert aggregate([FAIL, NODATA]) == FAIL


@pytest.mark.parametrize('mode', ['enabled', 'disabled', 'failure'])
def test_cli_word_report_output_stage(results, monkeypatch, mode):
    from mscalib.output import word_report

    folder = results / 'cli_output'
    manifest = results / 'sensors.yaml'
    manifest.write_text('test fixture', encoding='utf-8')
    params = copy.deepcopy(DEFAULT_PARAMS)
    params['output']['write_word_report'] = mode != 'disabled'
    sensor = SimpleNamespace(prior_R=np.eye(3), prior_p=np.zeros(3), prior_dt=0.0)
    setup = SimpleNamespace(sensors=[sensor, sensor],
                            gnss=SimpleNamespace(antenna='single', lever_prior=np.zeros(3), dt_prior=0.0))
    data = SimpleNamespace(duration=1.0, epoch_ns=1, enu_origin=[0.0, 0.0, 0.0],
                           diagnostics={'message_counts': {}})
    state = SimpleNamespace(lever=np.zeros(3), gnss_dt=0.0)
    monkeypatch.setattr(cli, 'load_setup', lambda *a: setup)
    monkeypatch.setattr(cli, 'load_params', lambda *a: params)
    monkeypatch.setattr(cli, 'read_bag', lambda *a: data)
    monkeypatch.setattr(cli, 'inspect_quality', lambda *a: {})
    monkeypatch.setattr(cli, 'run_vision', lambda *a: None)
    monkeypatch.setattr(cli, 'run_lidar', lambda *a: None)
    monkeypatch.setattr(cli, 'initial_trajectory', lambda *a: (None, np.zeros(3), np.zeros(3)))
    monkeypatch.setattr(cli, 'FactorProblem',
                        lambda *a: SimpleNamespace(layout=SimpleNamespace(active=lambda *a: [])))
    monkeypatch.setattr(cli, 'solve_lm', lambda problem, state, *a: state)
    monkeypatch.setattr(cli, 'initialise_extrinsics', lambda *a: (state, {}))
    monkeypatch.setattr(cli, 'initialise_landmarks', lambda *a: [])
    monkeypatch.setattr(cli, 'run_adjustment', lambda *a: (state, None, None, {}))
    monkeypatch.setattr(cli, 'validate', lambda *a: {})
    monkeypatch.setattr(cli, 'associate_lidar', lambda *a: [])

    def export(folder, *args):
        for name in ('calibration.json', 'validation.json'):
            (folder / name).write_bytes((results / name).read_bytes())

    monkeypatch.setattr(cli, 'export_all', export)
    if mode == 'failure':
        def fail(*args):
            raise RuntimeError('report generation failed')
        monkeypatch.setattr(word_report, 'write_word_report', fail)
    args = SimpleNamespace(output=str(folder), sensors=str(manifest), params=None, bag='mock.bag')
    if mode == 'failure':
        with pytest.raises(RuntimeError, match='report generation failed'):
            cli.run(args)
    else:
        cli.run(args)
    progress = json.loads((folder / 'progress.json').read_text(encoding='utf-8'))
    assert progress['phase'].startswith('COMPLETED') == (mode != 'failure')
    assert (folder / REPORT_FILENAME).exists() == (mode == 'enabled')


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf'), True])
def test_invalid_report_limits_are_rejected(tmp_path, value):
    import yaml

    path = tmp_path / 'params.yaml'
    path.write_text(yaml.safe_dump(dict(validation=dict(report_thresholds=dict(gnss_holdout_rmse_m=value)))),
                    encoding='utf-8')
    with pytest.raises(InputError, match='positive'):
        load_params(path)
    path.write_text('validation:\n  report_thresholds:\n    residual_outlier_fraction_flag: 1.1\n', encoding='utf-8')
    with pytest.raises(InputError, match='exceed 1'):
        load_params(path)


def test_word_report_output_requires_boolean(tmp_path):
    path = tmp_path / 'params.yaml'
    path.write_text('output:\n  write_word_report: "false"\n', encoding='utf-8')
    with pytest.raises(InputError, match='true or false'):
        load_params(path)
