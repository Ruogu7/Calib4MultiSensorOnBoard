"""Separate post-hoc synthetic truth evaluator; never called by the calibrator."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from mscalib.geometry import so3
from mscalib.output.results import write_json


def evaluate(calibration_path, truth_path):
    with open(calibration_path, encoding="utf-8") as f:
        result = json.load(f)
    with open(truth_path, encoding="utf-8") as f:
        truth = yaml.safe_load(f)
    sensors = {}
    for name, r in result["sensors"].items():
        t = truth["sensors"][name]
        rotation = so3.quat_to_rot(np.array(r["quaternion_wxyz"]))
        expected = so3.quat_to_rot(np.array(t["quat_wxyz"]))
        delta = np.concatenate([so3.log(rotation.T @ expected),
                                np.array(t["xyz"]) - r["translation_m"],
                                [t["dt"] - r["time_offset_s"]]])
        covariance = np.array(r["covariance_7x7"])
        sensors[name] = dict(rotation_error_deg=float(so3.angle_deg(expected, rotation)),
                             translation_error_m=float(np.linalg.norm(np.array(r["translation_m"]) - t["xyz"])),
                             time_error_ms=float(1000 * (r["time_offset_s"] - t["dt"])),
                             candidate_status=r["status"],
                             local_conditional_nees=float(delta @ np.linalg.solve(covariance, delta)))
        item = sensors[name]
        item["meets_example_thresholds"] = (item["rotation_error_deg"] <= 0.1 and
                                            item["translation_error_m"] <= 0.02 and
                                            abs(item["time_error_ms"]) <= 1.0)
    g = result["gnss"]
    sensors["gnss"] = dict(lever_error_m=float(np.linalg.norm(np.array(g["lever_arm_m"]) -
                                                            truth["gnss"]["lever_arm_xyz"])),
                           time_error_ms=float(1000 * (g["time_offset_s"] - truth["gnss"]["dt"])))
    return dict(scope="synthetic ground truth only; not a real-data accuracy result",
                thresholds=dict(rotation_deg=0.1, translation_m=0.02, time_ms=1.0),
                all_external_sensors_meet_example_thresholds=all(v["meets_example_thresholds"]
                                                                for k, v in sensors.items() if k != "gnss"),
                sensors=sensors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--truth", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = evaluate(args.calibration, args.truth)
    write_json(args.output, result)
    for name, r in result["sensors"].items():
        print(name, r)


if __name__ == "__main__":
    main()
