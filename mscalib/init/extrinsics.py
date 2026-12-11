import logging

import numpy as np
from scipy.optimize import least_squares

from ..backend.state import CalibrationState, Extrinsic
from ..frontend.lidar import deskew, icp_relative
from ..geometry import so3

LOG = logging.getLogger(__name__)


def motion_pose(trajectory, t, rotation, translation):
    ev = trajectory.evaluate(t)
    return ev["R"] @ rotation, ev["p"] + ev["R"] @ translation


def align_motion_pairs(trajectory, pairs, sensor, with_translation, params):
    if len(pairs) < 8:
        return None
    t0 = np.array([v[0] for v in pairs])
    t1 = np.array([v[1] for v in pairs])
    measured_r = np.array([v[2] for v in pairs])
    measured_p = np.array([v[3] for v in pairs]) if with_translation else None

    def residual(d):
        rotation = sensor.prior_R @ so3.exp(d[:3])
        translation = sensor.prior_p + d[3:6]
        offset = sensor.prior_dt + d[6]
        r0, p0 = motion_pose(trajectory, t0 + offset, rotation, translation)
        r1, p1 = motion_pose(trajectory, t1 + offset, rotation, translation)
        relative = np.swapaxes(r0, -1, -2) @ r1
        rr = so3.log(np.swapaxes(measured_r, -1, -2) @ relative) / np.radians(0.3)
        rows = [rr.ravel(), d[:3] / sensor.sigma_rot, d[3:6] / sensor.sigma_pos,
                np.array([d[6] / sensor.sigma_dt])]
        if with_translation:
            rp = np.einsum("nji,nj->ni", r0, p1 - p0) - measured_p
            rows.append(rp.ravel() / 0.08)
        return np.concatenate(rows)
    bound = np.ones(7) * np.inf
    bound[6] = params['init']['time_offset_search']
    result = least_squares(residual, np.zeros(7), bounds=(-bound, bound), max_nfev=50, loss="huber")
    if not result.success or not np.isfinite(result.x).all():
        LOG.warning("S2 %s motion fit failed: %s; retaining explicit CAD prior", sensor.name, result.message)
        return None
    d = result.x
    error = np.median(np.linalg.norm(residual(d)[:3 * len(pairs)].reshape(-1, 3), axis=1)) * 0.3
    if error > params['init']['accept_handeye_median_deg']:
        LOG.warning("S2 %s: motion residual %.3f deg too large; explicit CAD initialization used",
                    sensor.name, error)
        return None
    factor = params['init']['accept_prior_sigma_factor']
    if np.linalg.norm(d[:3]) > factor * sensor.sigma_rot or np.linalg.norm(d[3:6]) > factor * sensor.sigma_pos:
        LOG.warning("S2 %s motion solution inconsistent with installation prior; preserving prior", sensor.name)
        return None
    LOG.info("S2 %s: %d motion pairs, median %.3f deg, dt %.2f ms",
             sensor.name, len(pairs), error, 1000 * (sensor.prior_dt + d[6]))
    return Extrinsic(sensor.prior_R @ so3.exp(d[:3]), sensor.prior_p + d[3:6], sensor.prior_dt + d[6])


def initialise_extrinsics(trajectory, bg, ba, setup, vision, lidar, params):
    extrinsics = [Extrinsic(s.prior_R.copy(), s.prior_p.copy(), s.prior_dt) for s in setup.sensors]
    diagnostics = {}
    for sensor in setup.cameras:
        pairs = [(a, b, r) for a, b, r in vision.relative_rotations[sensor.name]]
        result = align_motion_pairs(trajectory, pairs, sensor, False, params)
        if result is not None:
            extrinsics[sensor.index] = result
        diagnostics[sensor.name] = dict(method="motion_rotation_fit" if result else "CAD_prior",
                                       relative_pairs=len(pairs))
    for sensor in setup.lidars:
        scans = lidar.training[sensor.name]
        indices = np.unique(np.linspace(1, len(scans) - 1, min(50, len(scans) - 1), dtype=int))
        pairs = []
        for index in indices:
            first, a = deskew(scans[index - 1], trajectory, sensor.prior_R, sensor.prior_p, sensor.prior_dt)
            second, b = deskew(scans[index], trajectory, sensor.prior_R, sensor.prior_p, sensor.prior_dt)
            r, p = motion_pose(trajectory, np.array([a, b]), sensor.prior_R, sensor.prior_p)
            result = icp_relative(second, first, r[0].T @ r[1], r[0].T @ (p[1] - p[0]),
                                  params["init"]["lidar_icp_max_iter"])
            if result is not None and result[2] < 0.15:
                pairs.append((a, b, result[0], result[1]))
        result = align_motion_pairs(trajectory, pairs, sensor, True, params)
        if result is not None:
            extrinsics[sensor.index] = result
        diagnostics[sensor.name] = dict(method="ICP_handeye" if result else "CAD_prior", relative_pairs=len(pairs))
    state = CalibrationState(trajectory, extrinsics, setup.gnss.lever_prior.copy(),
                             setup.gnss.dt_prior, bg, ba, np.empty((0, 3)))
    return state, diagnostics
