import logging

import numpy as np

from ..errors import InsufficientData

LOG = logging.getLogger(__name__)


def timing_stats(t, gap_factor=3.0):
    intervals = np.diff(t)
    median = float(np.median(intervals))
    return dict(count=len(t), median_period_s=median, rate_hz=1.0 / median,
                max_gap_s=float(intervals.max()), gap_threshold_factor=gap_factor,
                large_gaps=int(np.sum(intervals > gap_factor * median)))


def inspect_quality(data, setup, params):
    quality = params["quality"]
    fixed = np.isin(data.gnss_status, quality["rtk_fixed_status"])
    float_fix = np.isin(data.gnss_status, quality["rtk_float_status"])
    if not np.any(fixed):
        raise InsufficientData("No configured RTK-fixed epochs; NavSatStatus mapping must match the driver")
    if data.duration < 5:
        raise InsufficientData("Less than five seconds of data: run only format tests on shorter bags")
    if fixed.mean() < quality["min_rtk_fixed_ratio"]:
        raise InsufficientData("RTK fixed ratio below configured quality threshold")
    if data.gnss_t[fixed][-1] - data.gnss_t[fixed][0] < 0.75 * data.duration:
        raise InsufficientData("RTK-fixed epochs do not cover most of the IMU time span")
    w = data.gyro - np.median(data.gyro[:min(100, len(data.gyro))], axis=0)
    eig = np.linalg.eigvalsh(w.T @ w / len(w))
    warnings = []
    if eig[0] < quality["min_rotation_excitation"]:
        warnings.append("Limited multi-axis rotation: translations/angles/time may be weakly observable")
    stats = {"imu": timing_stats(data.imu_t, quality["max_gap_factor"]),
             "gnss": timing_stats(data.gnss_t, quality["max_gap_factor"])}
    for name, frames in data.images.items():
        stats[name] = timing_stats(np.array([f.time for f in frames]), quality["max_gap_factor"])
    for name, scans in data.scans.items():
        stats[name] = timing_stats(np.array([s.time for s in scans]), quality["max_gap_factor"])
    for name, value in stats.items():
        if value["large_gaps"]:
            warnings.append(f"{name}: {value['large_gaps']} large acquisition gaps")
    for warning in warnings:
        LOG.warning("S0 %s", warning)
    training = np.arange(len(data.gnss_t)) % params["validation"]["gnss_holdout_every"] != 0
    # The same epoch split is used for position and velocity to prevent leakage.
    held_times = data.gnss_t[~training]
    vel_train = np.ones(len(data.vel_t), dtype=bool)
    if len(held_times) and len(data.vel_t):
        nearest = np.min(np.abs(data.vel_t[:, None] - held_times[None, :]), axis=1)
        vel_train = nearest > 0.01
    usable = fixed | float_fix
    covariance = data.gnss_cov.copy()
    covariance[float_fix] *= quality["float_inflation"]
    LOG.info("S0 %.2f s, RTK fixed %.1f%%; %d held-out GNSS epochs", data.duration,
             100 * fixed.mean(), int(np.sum(~training & usable)))
    window_eigenvalues = []
    width = quality["excitation_window"]
    for start in np.arange(data.imu_t[0], data.imu_t[-1], width):
        in_window = (data.imu_t >= start) & (data.imu_t < start + width)
        if in_window.sum() >= 10:
            samples = w[in_window]
            window_eigenvalues.append(dict(start_s=float(start),
                                            eigenvalues=np.linalg.eigvalsh(samples.T @ samples / len(samples)).tolist()))
    return dict(timing=stats, fixed_ratio=float(fixed.mean()), rotation_excitation_eigenvalues=eig.tolist(),
                excitation_windows=window_eigenvalues,
                warnings=warnings, gnss_train=training & usable, gnss_test=~training & fixed,
                vel_train=vel_train, gnss_covariance=covariance)


def voxel_indices(xyz, size):
    if size <= 0:
        raise ValueError("voxel size must be positive")
    _, first = np.unique(np.floor(xyz / size).astype(np.int64), axis=0, return_index=True)
    return np.sort(first)
