"""Chinese Word validation report generated from a calibration result folder.

    python -m mscalib.output.word_report --results output/run_003 [--output X.docx] [--overwrite]

Only files written by the calibrator are required. A separately produced synthetic truth
evaluation (truth_evaluation.json) and a pytest JUnit file (tests.xml) are included when
present; the calibrator itself never reads truth.
"""
import argparse
import json
import logging
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..config import DEFAULT_PARAMS
from .report_content import build_document
from .report_figures import FigureMaker

LOG = logging.getLogger(__name__)
REPORT_FILENAME = '多传感器联合标定_验证报告.docx'


def _json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def read_junit(path):
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == 'testsuite' else list(root.iter('testsuite'))
    cases = []
    for case in root.iter('testcase'):
        outcome = next((label for tag, label in (('failure', 'failed'), ('error', 'error'), ('skipped', 'skipped'))
                        if case.find(tag) is not None), 'passed')
        cases.append(dict(module=case.get('classname', ''), name=case.get('name', ''),
                          time=float(case.get('time') or 0.0), outcome=outcome))
    return dict(timestamp=suites[0].get('timestamp') if suites else None, cases=cases)


class RunData:
    """All report inputs read from one calibration result folder."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        for name in ('calibration.json', 'validation.json'):
            if not (self.folder / name).is_file():
                raise FileNotFoundError(f'{self.folder / name} is required for the validation report')
        self.calibration = _json(self.folder / 'calibration.json')
        self.validation = _json(self.folder / 'validation.json')

        def optional(name):
            path = self.folder / name
            return _json(path) if path.is_file() else None
        self.quality = optional('data_quality.json')
        self.initialization = optional('initialization.json')
        self.solver = optional('solver_diagnostics.json')
        self.config = optional('run_configuration.json')
        self.truth = optional('truth_evaluation.json')
        tests = self.folder / 'tests.xml'
        self.tests = read_junit(tests) if tests.is_file() else None
        self.trajectory = None
        if (self.folder / 'trajectory.npz').is_file():
            with np.load(self.folder / 'trajectory.npz') as archive:
                self.trajectory = {key: archive[key] for key in archive.files}
        config = self.config or {}
        validation = config.get('validation', {})
        self.thresholds = dict(DEFAULT_PARAMS['validation']['report_thresholds'])
        self.thresholds.update(validation.get('report_thresholds') or {})
        self.targets = dict(DEFAULT_PARAMS['validation']['targets'])
        self.targets.update(validation.get('targets') or {})
        self.quality_params = dict(DEFAULT_PARAMS['quality'])
        self.quality_params.update(config.get('quality') or {})
        self.holdout_every = validation.get('gnss_holdout_every', DEFAULT_PARAMS['validation']['gnss_holdout_every'])


def write_word_report(folder, output=None, overwrite=False, update_fields_on_open=True):
    """Build the report; returns its path. Existing reports are kept unless overwrite=True."""
    run = RunData(folder)
    output = Path(output) if output else run.folder / REPORT_FILENAME
    if output.exists() and not overwrite:
        raise FileExistsError(f'{output} already exists; pass overwrite=True (--overwrite) to regenerate it')
    output.parent.mkdir(parents=True, exist_ok=True)
    report = build_document(run, FigureMaker(output.parent / 'report_figures'))
    if update_fields_on_open:
        report.request_field_update()
    partial = output.with_name(output.stem + '.partial.docx')
    report.save(partial)
    partial.replace(output)
    LOG.info('S7 Word validation report: %s', output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description='Create the Chinese Word validation report for a result folder.')
    parser.add_argument('--results', required=True, help='Folder containing calibration.json and validation.json')
    parser.add_argument('--output', help=f'Report path; default <results>/{REPORT_FILENAME}')
    parser.add_argument('--overwrite', action='store_true', help='Replace an existing report')
    parser.add_argument('--no-field-update-prompt', action='store_true',
                        help='Do not ask Word to refresh the table of contents when the file is opened')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    print(write_word_report(args.results, args.output, args.overwrite, not args.no_field_update_prompt))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
