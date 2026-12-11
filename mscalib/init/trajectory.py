"""GNSS/IMU initialization, using training GNSS only and no simulator truth."""
import logging

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from ..errors import InsufficientData
from ..geometry import so3
from ..geometry.bspline import SplineTrajectory

LOG = logging.getLogger(__name__)
GRAVITY = np.array([0.0, 0.0, -9.80665])


def initial_trajectory(data, setup, params, quality):
    t = data.imu_t
    period = np.median(np.diff(t))
    # A stationary starting interval is required by this reference initializer.
    start = t <= t[0] + 1.0
    if np.std(data.accel[start], axis=0).max() > params["quality"]["static_acc_std_max"]:
        raise InsufficientData("Initializer requires a stationary first second; choose a suitable window")
    bg = np.mean(data.gyro[start], axis=0)
    if np.max(np.linalg.norm(data.gyro[start] - bg, axis=1)) > params["quality"]["static_gyro_max"]:
        raise InsufficientData("First-second gyro samples do not support a static bias estimate")
    up = np.mean(data.accel[start], axis=0)
    if not 7.8 < np.linalg.norm(up) < 11.8:
        raise InsufficientData("Starting IMU specific force is not near gravity; check m/s^2 units and static data")
    if len(data.vel_t):
        first_velocity = data.gnss_vel[data.vel_t <= t[0] + 1.0]
        if len(first_velocity) and np.median(np.linalg.norm(first_velocity, axis=1)) > 0.2:
            raise InsufficientData("GNSS velocity contradicts the required stationary first second")
    up /= np.linalg.norm(up)
    # Minimal rotation maps measured gravity-up in I into W-up.
    target = np.array([0.0, 0.0, 1.0])
    axis = np.cross(up, target)
    angle = np.arctan2(np.linalg.norm(axis), up @ target)
    r0 = so3.exp(axis * angle / max(np.linalg.norm(axis), 1e-12))
    rotations = np.empty((len(t), 3, 3))
    rotations[0] = r0
    for k in range(1, len(t)):
        omega = 0.5 * (data.gyro[k] + data.gyro[k - 1]) - bg
        rotations[k] = rotations[k - 1] @ so3.exp(omega * (t[k] - t[k - 1]))
    # Use vehicle forward velocity only to set the otherwise unknown initial heading.
    if len(data.vel_t):
        vt = data.vel_t[quality["vel_train"]]
        velocity = data.gnss_vel[quality["vel_train"]]
    else:
        vt = data.gnss_t[quality["gnss_train"]]
        pp = data.gnss_p[quality["gnss_train"]]
        velocity = np.gradient(pp, vt, axis=0)
        LOG.warning("S2 no GNSS Doppler velocity: course initialization uses differentiated positions only")
    speed = np.linalg.norm(velocity[:, :2], axis=1)
    good = speed > 3.0
    if good.sum() < 5:
        raise InsufficientData("No sustained moving GNSS epochs for initial yaw alignment")
    at = np.clip(np.searchsorted(t, vt[good] + setup.gnss.dt_prior), 0, len(t) - 1)
    direction_i = setup.imu.r_vi.T @ np.array([1.0, 0.0, 0.0])
    forward = rotations[at] @ direction_i
    heading = np.arctan2(velocity[good, 1], velocity[good, 0])
    predicted = np.arctan2(forward[:, 1], forward[:, 0])
    difference = np.angle(np.exp(1j * (heading - predicted)))
    yaw = np.arctan2(np.median(np.sin(difference)), np.median(np.cos(difference)))
    rotations = so3.rot_z(yaw) @ rotations
    train = quality["gnss_train"]
    gt = data.gnss_t[train] + setup.gnss.dt_prior
    idx = np.clip(np.searchsorted(t, gt), 0, len(t) - 1)
    positions = data.gnss_p[train] - rotations[idx] @ setup.gnss.lever_prior
    interp_p = np.stack([np.interp(t, gt, positions[:, c]) for c in range(3)], axis=1)
    spline = SplineTrajectory.covering(t[0], t[-1], params["spline"]["knot_interval"],
                                      params["spline"]["margin"])
    spline.fit_to_samples(t[::max(1, int(0.02 / period))], rotations[::max(1, int(0.02 / period))],
                          interp_p[::max(1, int(0.02 / period))], iters=4)
    # Linear inertial/GNSS position fitting avoids differentiating noisy RTK positions.
    ba = fit_positions_and_accel_bias(spline, data, quality, setup, params)
    LOG.info("S2 trajectory: %d knots, stationary gyro bias %s; accel bias %s",
             spline.num_knots, np.array2string(bg, precision=5), np.array2string(ba, precision=4))
    return spline, bg, ba


def fit_positions_and_accel_bias(spline, data, quality, setup, params):
    gnss = quality["gnss_train"]
    gt = data.gnss_t[gnss] + setup.gnss.dt_prior
    evg = spline.evaluate(gt)
    nk = spline.num_knots
    ids = evg["i"][:, None] + np.arange(4)
    ap = sp.csr_matrix((evg["Wp"].ravel(),
                       (np.repeat(np.arange(len(gt)), 4), ids.ravel())), shape=(len(gt), nk))
    target_p = data.gnss_p[gnss] - evg["R"] @ setup.gnss.lever_prior
    imu_ids = np.arange(0, len(data.imu_t), max(1, params["data"]["imu_decimation"]))
    ti = data.imu_t[imu_ids]
    evi = spline.evaluate(ti)
    aa = sp.csr_matrix((evi["Wa"].ravel(),
                       (np.repeat(np.arange(len(ti)), 4),
                        (evi["i"][:, None] + np.arange(4)).ravel())), shape=(len(ti), nk))
    # Solve position and accelerometer bias jointly in all three world axes.
    pos_matrix = sp.kron(ap, sp.eye(3), format="csr")
    acc_matrix = sp.kron(aa, sp.eye(3), format="csr")
    bias_matrix = sp.csr_matrix(evi["R"].reshape(-1, 3))
    gp = target_p.ravel()
    ia = (np.einsum("nij,nj->ni", evi["R"], data.accel[imu_ids]) + GRAVITY).ravel()
    position_sigma = np.sqrt(np.diagonal(quality["gnss_covariance"][gnss], axis1=1, axis2=2)).ravel()
    # This initial fit intentionally tolerates attitude/interpolation error.
    acceleration_sigma = 0.15
    top = sp.hstack([sp.diags(1 / position_sigma) @ pos_matrix, sp.csr_matrix((len(gp), 3))])
    middle = sp.hstack([acc_matrix, bias_matrix]) / acceleration_sigma
    prior = sp.hstack([sp.csr_matrix((3, nk * 3)), sp.eye(3) / 0.3])
    matrix = sp.vstack([top, middle, prior], format="csr")
    rhs = np.concatenate([gp / position_sigma, ia / acceleration_sigma, np.zeros(3)])
    normal = (matrix.T @ matrix + sp.eye(nk * 3 + 3) * 1e-9).tocsc()
    solution = spsolve(normal, matrix.T @ rhs)
    if not np.isfinite(solution).all():
        raise ValueError("GNSS/IMU initial position fitting is singular")
    spline.p = solution[:nk * 3].reshape(nk, 3)
    return solution[-3:]
