"""Command line: python -m mscalib BAG --sensors MANIFEST --params PARAMETERS --output DIRECTORY."""
import argparse
import hashlib
import logging
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from .errors import CalibrationError, InputError
from .config import load_params, load_setup
from .io.bag import read_bag
from .preprocess.quality import inspect_quality
from .frontend.vision import run_vision
from .frontend.lidar import run_lidar
from .init.trajectory import initial_trajectory
from .init.extrinsics import initialise_extrinsics
from .backend.associations import associate_lidar, initialise_landmarks, PlaneMap
from .backend.solver import run_adjustment, solve_lm
from .backend.factors import FactorProblem
from .backend.state import CalibrationState, Extrinsic
from .validation.checks import validate
from .output.results import export_all, write_json

LOG = logging.getLogger(__name__)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run(args):
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "calibration.json").exists():
        raise InputError("Output already contains calibration.json; choose a new output directory")
    manifest = args.sensors or str(Path(args.bag).parent / "sensors.yaml")
    if not Path(manifest).exists():
        raise InputError("A sensor manifest with calibrated intrinsics, topics and mounting priors is required: "
                         "use --sensors PATH or place sensors.yaml next to the bag")
    setup = load_setup(manifest)
    params = load_params(args.params)
    if setup.gnss.antenna != "single":
        raise InputError("This reference version supports single-antenna RTK only; dual-antenna mode is not implemented")
    if params["nhc"]["enabled"]:
        raise InputError("NHC is not implemented in this version; set nhc.enabled=false")
    start = time.perf_counter()

    def phase(name):
        LOG.info("%s", name)
        write_json(folder / "progress.json", dict(phase=name, elapsed_s=time.perf_counter() - start))
    phase("S0: reading acquisition-timestamped bag")
    data = read_bag(args.bag, setup, params)
    quality = inspect_quality(data, setup, params)
    write_json(folder / "data_quality.json", {k: v for k, v in quality.items()
                                              if k not in ("gnss_train", "gnss_test", "vel_train", "gnss_covariance")})
    phase("S1: KLT camera tracks and LiDAR sampling")
    vision = run_vision(data, setup, params)
    lidar = run_lidar(data, setup, params)
    phase("S2: GNSS/IMU trajectory and motion/CAD initialization")
    trajectory, bg, ba = initial_trajectory(data, setup, params, quality)
    # First make the shared motion internally consistent without visual/map association errors.
    prior_state = CalibrationState(trajectory,
                                   [Extrinsic(s.prior_R.copy(), s.prior_p.copy(), s.prior_dt)
                                    for s in setup.sensors],
                                   setup.gnss.lever_prior.copy(), setup.gnss.dt_prior,
                                   bg, ba, np.empty((0, 3)))
    empty_map = PlaneMap(np.empty((0, 3)), np.empty((0, 3)), np.empty(0), 1.0, None, set())
    prefit = FactorProblem(data, setup, params, quality, [], [], empty_map, prior_state)
    prefit_active = prefit.layout.active(dict(free=["gnss", "bias", "trajectory"]), prior_state, data)
    prefit_history = []
    prior_state = solve_lm(prefit, prior_state, prefit_active, params["init"]["kinematic_prefit_iterations"],
                          params, {}, prefit_history)
    trajectory, bg, ba = prior_state.trajectory, prior_state.gyro_bias, prior_state.accel_bias
    state, initial_diagnostics = initialise_extrinsics(trajectory, bg, ba, setup, vision, lidar, params)
    state.lever, state.gnss_dt = prior_state.lever, prior_state.gnss_dt
    initial_diagnostics["kinematic_prefit"] = dict(time_offset_s=prior_state.gnss_dt,
                                                  lever_m=prior_state.lever.tolist(),
                                                  history=prefit_history)
    write_json(folder / "initialization.json", initial_diagnostics)
    phase("S3-S5: triangulation, associations, whitening and sparse joint adjustment")
    cameras = initialise_landmarks(state, vision, setup, params)
    if any(len(c.times) < 30 for c in cameras):
        raise InputError("A camera has fewer than 30 usable observations; inspect texture, intrinsics and motion")
    state, posterior, plane_map, solver = run_adjustment(state, data, setup, params, quality, cameras, lidar)
    phase("S6: held-out observation and pairwise validation")
    validation = validate(state, data, setup, params, quality, vision, lidar, plane_map, posterior)
    phase("S7: exporting candidates, uncertainty, validation and run metadata")
    metadata = dict(bag=str(Path(args.bag).resolve()), manifest=str(Path(manifest).resolve()),
                    manifest_sha256=digest(manifest), duration_s=data.duration,
                    messages=data.diagnostics["message_counts"], elapsed_s=time.perf_counter() - start,
                    program_version="0.1.0", no_truth_used_by_calibration=True,
                    time_epoch_ns=str(data.epoch_ns), enu_origin_lla=list(data.enu_origin))
    write_json(folder / "run_configuration.json", params)
    if Path(args.bag).is_file():
        metadata["bag_sha256"] = digest(args.bag)
    lidars = associate_lidar(state, lidar, setup, params, plane_map)
    export_all(folder, state, setup, posterior, cameras, lidars, params, validation, solver, metadata)
    if params["output"]["write_word_report"]:
        phase("S7: writing the Chinese Word validation report")
        from .output.word_report import write_word_report
        write_word_report(folder)
    phase("COMPLETED: candidate parameters exported; production approval requires independent real-data validation")
    LOG.info("Results: %s", folder.resolve())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", help="ROS1 .bag or an untested ROS2 directory supported by rosbags")
    parser.add_argument("--sensors", help="YAML manifest; defaults to sensors.yaml next to the bag")
    parser.add_argument("--params", help="YAML overrides of the algorithm parameters")
    parser.add_argument("--output", default="calibration_output", help="A new results directory")
    args = parser.parse_args(argv)
    folder = Path(args.output)
    if (folder / "calibration.json").exists():
        parser.error("Output already contains calibration.json; choose a new results directory")
    folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(folder / "run.log", encoding="utf-8")], force=True)
    try:
        run(args)
    except CalibrationError as exc:
        LOG.error("Calibration stopped: %s", exc)
        write_json(folder / "failure.json", dict(status="failed", error=str(exc)))
        return 2
    return 0
