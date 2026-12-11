import json
from pathlib import Path

import numpy as np
import yaml

from ..geometry import so3


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("Refusing to serialize a non-finite output value")
    return value


def write_json(path, value):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plain(value), f, ensure_ascii=False, indent=2, allow_nan=False)


def calibration_result(state, setup, posterior, cameras, lidars, params):
    covariance = posterior["covariance"]
    targets = params["validation"]["targets"]
    count_c = {obs.sensor_index: len(obs.times) for obs in cameras}
    count_l = {obs.sensor_index: len(obs.times) for obs in lidars}
    sensors = {}
    for sensor, ext in zip(setup.sensors, state.extrinsics):
        sl = slice(7 * sensor.index, 7 * sensor.index + 7)
        cov = covariance[sl, sl]
        sigma = np.sqrt(np.diag(cov))
        thresholds = np.array([np.radians(targets["rot_deg"])] * 3 + [targets["pos_m"]] * 3 +
                              [targets["dt_s"]])
        weak = np.flatnonzero(sigma > thresholds).tolist()
        observations = count_c.get(sensor.index, count_l.get(sensor.index, 0))
        status = "weak" if weak else "candidate"
        if observations < 30:
            status = "insufficient_observations"
        sensors[sensor.name] = dict(
            kind=sensor.kind, topic=sensor.topic, transform_direction="sensor_to_imu",
            quaternion_order="wxyz", quaternion_wxyz=so3.rot_to_quat(ext.R).tolist(),
            translation_m=ext.p.tolist(), display_yaw_pitch_roll_deg=np.degrees(so3.to_ypr(ext.R)).tolist(),
            time_offset_s=float(ext.dt), scale=1.0, scale_estimated=False,
            covariance_order=["rx_rad", "ry_rad", "rz_rad", "tx_m", "ty_m", "tz_m", "dt_s"],
            perturbation="right_rotation_additive_translation", covariance_7x7=cov.tolist(),
            std=sigma.tolist(), observations=observations, weak_parameter_indices=weak,
            status=status, production_approved=False,
            uncertainty_note="Local IRLS approximation conditional on the fixed plane map, not absolute accuracy")
    gnss = 7 * len(setup.sensors)
    return dict(schema_version=1, reference_frame="imu", time_convention="t_imu=t_sensor+time_offset_s",
                implementation="Python reference batch adjustment", sensors=sensors,
                gnss=dict(antenna="single", lever_arm_m=state.lever.tolist(),
                          time_offset_s=float(state.gnss_dt), rotation=None, rotation_defined=False,
                          scale=1.0, covariance_4x4=covariance[gnss:gnss + 4, gnss:gnss + 4].tolist(),
                          status="candidate", production_approved=False),
                imu_bias=dict(gyro_rad_s=state.gyro_bias.tolist(), accel_m_s2=state.accel_bias.tolist()),
                observability=dict(scaled_information_eigenvalues=posterior["scaled_eigenvalues"].tolist(),
                                   weak_eigenvectors=posterior["weak_eigenvectors"].tolist(),
                                   external_prior_information_removed=True,
                                   conditional_on_bias_prior_and_fixed_plane_map=True),
                status="computed_candidates_not_production_certified")


def export_all(folder, state, setup, posterior, cameras, lidars, params, validation, diagnostics, metadata):
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    calibration = calibration_result(state, setup, posterior, cameras, lidars, params)
    calibration["run"] = metadata
    write_json(out / "calibration.json", calibration)
    with open(out / "calibration.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(plain(calibration), f, sort_keys=False, allow_unicode=True)
    write_json(out / "validation.json", validation)
    write_json(out / "solver_diagnostics.json", diagnostics)
    np.savez_compressed(out / "trajectory.npz", t0=state.trajectory.t0, dt=state.trajectory.dt,
                        rotations=state.trajectory.R, positions=state.trajectory.p)
    np.savez_compressed(out / "external_covariance.npz", covariance=posterior["covariance"])
    write_validation_report(out, calibration, validation)
    if params["output"]["write_figures"]:
        render_figures(out, state, validation, diagnostics)
    return calibration


def write_validation_report(out, calibration, validation):
    report = [
        "# Joint calibration reference-run report",
        "",
        "Status: computed candidates; not production certified.",
        "Only synthetic data has been exercised unless this report accompanies a separate real-data test.",
        "",
        "## Sensors",
        "",
        "| Sensor | Status | Observations | dt (ms) |",
        "|---|---|---:|---:|"]
    for name, result in calibration["sensors"].items():
        report.append(f"| {name} | {result['status']} | {result['observations']} | "
                      f"{1000 * result['time_offset_s']:.3f} |")
    report += ["", "## Held-out GNSS", "",
               f"Position RMS: {validation['gnss_imu']['position_m']['rmse']} m", "",
               "## Held-out camera prediction", "",
               "| Camera | RMS (px) | Median (px) | Samples |",
               "|---|---:|---:|---:|"]
    for name, value in validation["camera_reprojection_px"].items():
        report.append(f"| {name} | {value.get('rmse', 'n/a')} | {value.get('median', 'n/a')} | "
                      f"{value.get('count', 0)} |")
    report += ["", "New final-block tracks: depth from the first half, prediction on the remaining pixels.",
               "Invalid depth/parallax counts are recorded in validation.json.", "",
               "## Held-out LiDAR to IMU map", "",
               "| LiDAR | Point-plane RMS (m) | Match fraction | Held-out scans |",
               "|---|---:|---:|---:|"]
    for name, value in validation["lidar_imu_map_m"].items():
        report.append(f"| {name} | {value.get('rmse', 'n/a')} | {value.get('matched_fraction', 'n/a')} | "
                      f"{value.get('heldout_scans', 0)} |")
    report += ["", "## LiDAR-LiDAR overlap", "",
               "| Pair | Status | Point-plane RMS (m) | Samples |",
               "|---|---|---:|---:|"]
    for name, value in validation["lidar_lidar"].items():
        report.append(f"| {name} | {value['status']} | {value.get('rmse', 'n/a')} | {value['count']} |")
    report += ["", "## Camera-LiDAR", "",
               "| Camera | Landmark-plane RMS (m) | Match fraction |",
               "|---|---:|---:|"]
    for name, value in validation["camera_lidar"].items():
        score = value.get("landmark_to_plane_m", {})
        report.append(f"| {name} | {score.get('rmse', 'n/a')} | {value.get('matched_fraction', 'n/a')} |")
    report += ["", "These are association-conditioned diagnostics, not true extrinsic pose errors.",
               "", "## Camera-camera", "",
               "Full pair statuses and bearing Sampson proxy values are in validation.json.",
               "Missing overlap or insufficient image features are unavailable checks, not passes.", "",
               "## IMU simulated outage", "",
               str(validation["imu_outage"]), "",
               "## Limitations", "",
               "- One recording does not establish repeatability or cross-scene robustness.",
               "- The covariance is a local robust/conditional approximation; correlated map errors are not fully modelled.",
               "- Bad initial values, weak excitation, dynamic scenes and unknown intrinsics can prevent calibration.",
               "- Online EKF/sliding-window, dual-antenna factors and C++/Ceres are not implemented in this version.",
               "- Read validation.json for unavailable pairs; no-data is not a successful validation."]
    with open(out / "report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")


def render_figures(folder, state, validation, diagnostics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gt = np.array(validation["gnss_imu"]["holdout_time_s"])
    residual = np.array(validation["gnss_imu"]["residual_m"])
    fig, ax = plt.subplots(figsize=(9, 4))
    for k, label in enumerate(("East", "North", "Up")):
        ax.plot(gt, residual[:, k], label=label)
    ax.set_xlabel("IMU time (s)")
    ax.set_ylabel("Held-out GNSS residual (m)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "gnss_holdout.png", dpi=120)
    plt.close(fig)
    t = np.linspace(state.trajectory.t0 + 0.3, state.trajectory.t_end - 0.3, 500)
    p = state.trajectory.evaluate(t)["p"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(p[:, 0], p[:, 1])
    ax.set_aspect("equal")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(folder / "trajectory.png", dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    accepted = [v["trial_cost"] for v in diagnostics["history"] if v["accepted"]]
    ax.plot(np.arange(len(accepted)), accepted, "o-")
    ax.set_xlabel("Accepted LM step")
    ax.set_ylabel("Robust objective")
    ax.set_title("Associations/weights change between outer loops")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(folder / "solver_cost.png", dpi=120)
    plt.close(fig)
