"""Whitened observation factors and sparse local-coordinate Jacobians."""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ..geometry import so3
from ..models.camera import sphere_residual, tangent_basis
from .state import Layout

G = np.array([0.0, 0.0, -9.80665])


class InfeasibleTrial(ValueError):
    """An LM trial violates physical projection or trajectory support."""


def robust_loss(residual, kind, scale):
    squared = np.sum(residual * residual, axis=1)
    if kind == "none":
        return squared, np.ones(len(squared))
    if kind == "huber":
        root = np.sqrt(squared)
        cost = np.where(root <= scale, squared, 2 * scale * root - scale * scale)
        return cost, np.minimum(1.0, scale / np.maximum(root, 1e-12))
    if kind == "cauchy":
        return scale ** 2 * np.log1p(squared / scale ** 2), 1.0 / (1.0 + squared / scale ** 2)
    raise ValueError("Unknown robust loss: " + kind)


@dataclass
class Linearization:
    residual: np.ndarray
    jacobian: object
    cost: float
    groups: list


class Assembler:
    def __init__(self, size, params, variances, jacobian):
        self.size, self.params, self.variances, self.need_jacobian = size, params, variances, jacobian
        self.values, self.rows, self.columns, self.residuals, self.groups = [], [], [], [], []
        self.count = 0
        self.cost = 0.0

    def add(self, name, category, residual, blocks):
        if not len(residual):
            return
        residual = np.atleast_2d(residual)
        variance = self.variances.get(name, 1.0)
        scaled = residual / np.sqrt(variance)
        kind, scale = self.params["robust"].get(category, ["none", 0.0])
        costs, weights = robust_loss(scaled, kind, scale)
        if not np.isfinite(costs).all():
            raise InfeasibleTrial("Non-finite residual cost in " + name)
        root_w = np.sqrt(weights / variance)
        nr, dimension = residual.shape
        self.groups.append(dict(name=name, start=self.count, end=self.count + nr * dimension,
                                whitened=residual.copy(), scaled=scaled.copy(), robust_weights=weights,
                                prior=category == "prior"))
        self.residuals.append((residual * root_w[:, None]).ravel())
        self.cost += float(np.sum(costs)) / 2
        if self.need_jacobian:
            for columns, values in blocks:
                values = np.asarray(values)
                if values.shape[:2] != residual.shape:
                    raise ValueError("Jacobian block shape mismatch for " + name)
                width = values.shape[2]
                columns = np.broadcast_to(np.asarray(columns), (nr, width))
                rows = np.broadcast_to(np.arange(self.count, self.count + nr * dimension).reshape(nr, dimension, 1),
                                       (nr, dimension, width))
                cols = np.broadcast_to(columns[:, None, :], (nr, dimension, width))
                self.rows.append(rows.ravel())
                self.columns.append(cols.ravel())
                self.values.append((values * root_w[:, None, None]).ravel())
        self.count += nr * dimension

    def finish(self):
        residual = np.concatenate(self.residuals)
        jacobian = None
        if self.need_jacobian:
            jacobian = sp.coo_matrix((np.concatenate(self.values),
                                     (np.concatenate(self.rows), np.concatenate(self.columns))),
                                    shape=(self.count, self.size)).tocsr()
            jacobian.eliminate_zeros()
        return Linearization(residual, jacobian, self.cost, self.groups)


def point_residual(camera, bearings, basis, pixels, xyz):
    if (np.linalg.norm(xyz, axis=1) < 0.05).any():
        raise InfeasibleTrial("A landmark coincides with the camera centre")
    if camera.is_fisheye:
        normalized = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
        if (np.einsum("ni,ni->n", normalized, bearings) < -0.99).any():
            raise InfeasibleTrial("Antipodal fisheye trial ray")
        return sphere_residual(bearings, basis, xyz)
    if (xyz[:, 2] <= 0.05).any():
        raise InfeasibleTrial("Pinhole landmark has non-positive trial depth")
    return camera.project(xyz)[0] - pixels


def projection_jacobian(camera, bearings, basis, pixels, xyz):
    # Central differences are vectorized over observations; pose/trajectory Jacobians are analytic.
    out = np.empty((len(xyz), 2, 3))
    for k in range(3):
        h = 1e-5 * np.maximum(1.0, np.abs(xyz[:, k]))
        plus, minus = xyz.copy(), xyz.copy()
        plus[:, k] += h
        minus[:, k] -= h
        out[:, :, k] = (point_residual(camera, bearings, basis, pixels, plus) -
                       point_residual(camera, bearings, basis, pixels, minus)) / (2 * h[:, None])
    return out


class FactorProblem:
    def __init__(self, data, setup, params, quality, cameras, lidars, plane_map, initial_state):
        self.data, self.setup, self.params, self.quality = data, setup, params, quality
        self.cameras, self.lidars, self.plane_map = cameras, lidars, plane_map
        self.layout = Layout(initial_state)
        n = params["data"]["imu_decimation"]
        count = len(data.imu_t) // n
        self.imu_t = data.imu_t[:count * n].reshape(count, n).mean(axis=1)
        self.gyro = data.gyro[:count * n].reshape(count, n, 3).mean(axis=1)
        self.accel = data.accel[:count * n].reshape(count, n, 3).mean(axis=1)
        self.bias_prior_sigma = np.array([0.02] * 3 + [0.3] * 3)
        self.bases = [tangent_basis(c.bearings) for c in cameras]
        self.camera_whites = []
        pixel_sigma = params["noise"]["pixel_sigma"]
        for obs, basis in zip(cameras, self.bases):
            camera = setup.sensors[obs.sensor_index].camera
            if camera.is_fisheye and len(obs.times):
                derivative = np.empty((len(obs.pixels), 3, 2))
                for k in range(2):
                    plus, minus = obs.pixels.copy(), obs.pixels.copy()
                    plus[:, k] += 0.05
                    minus[:, k] -= 0.05
                    derivative[:, :, k] = (camera.unproject(plus)[0] - camera.unproject(minus)[0]) / 0.1
                tangent = np.swapaxes(basis, -1, -2) @ derivative
                covariance = pixel_sigma ** 2 * tangent @ np.swapaxes(tangent, -1, -2)
                self.camera_whites.append(np.linalg.inv(np.linalg.cholesky(covariance)))
            else:
                self.camera_whites.append(np.broadcast_to(np.eye(2) / pixel_sigma, (len(obs.times), 2, 2)))
        self.landmark_planes = plane_map.match(initial_state.landmarks,
                                               params["association"]["camera_lidar_gate"])

    def evaluate(self, state, jacobian=True, trajectory_jacobian=True, variances=None):
        layout = self.layout
        asm = Assembler(layout.size, self.params, variances or {}, jacobian)
        if any(abs(e.dt - s.prior_dt) > self.params["init"]["time_offset_search"]
               for e, s in zip(state.extrinsics, self.setup.sensors)) or \
                abs(state.gnss_dt - self.setup.gnss.dt_prior) > self.params["init"]["time_offset_search"]:
            raise InfeasibleTrial("Time offset exceeds the configured supported search interval")
        self._imu(asm, state, jacobian and trajectory_jacobian)
        self._gnss(asm, state, jacobian and trajectory_jacobian)
        self._cameras(asm, state, jacobian, jacobian and trajectory_jacobian)
        self._lidars(asm, state, jacobian, jacobian and trajectory_jacobian)
        self._priors(asm, state)
        if self.params["nhc"]["enabled"]:
            raise ValueError("NHC is not enabled in this reference implementation; disable it in parameters")
        return asm.finish()

    @staticmethod
    def _valid(ev):
        if not ev["valid"].all():
            raise InfeasibleTrial("An observation falls outside spline support")

    def _imu(self, asm, state, tj):
        layout, trajectory = self.layout, state.trajectory
        ev = trajectory.evaluate(self.imu_t, jac=tj)
        self._valid(ev)
        dt = np.median(np.diff(self.imu_t))
        inflation = self.params["noise"]["imu_model_inflation"]
        sigma_g = self.setup.imu.gyro_noise / np.sqrt(dt) * inflation
        sigma_a = self.setup.imu.acc_noise / np.sqrt(dt) * inflation
        residual_g = (ev["w"] + state.gyro_bias - self.gyro) / sigma_g
        force = np.einsum("nji,nj->ni", ev["R"], ev["a"] - G)
        residual_a = (force + state.accel_bias - self.accel) / sigma_a
        g_blocks = [(np.arange(layout.bias, layout.bias + 3), np.broadcast_to(np.eye(3) / sigma_g,
                                                                           (len(self.imu_t), 3, 3)))]
        a_blocks = [(np.arange(layout.bias + 3, layout.bias + 6), np.broadcast_to(np.eye(3) / sigma_a,
                                                                               (len(self.imu_t), 3, 3)))]
        if tj:
            jw = trajectory.rate_jacobian_fd(self.imu_t)
            for k in range(4):
                ids = (ev["i"] + k)[:, None] * 3 + np.arange(3)
                g_blocks.append((layout.rot + ids, jw[:, k] / sigma_g))
                a_blocks.append((layout.rot + ids, so3.hat(force) @ ev["M"][:, k] / sigma_a))
                a_blocks.append((layout.pos + ids, np.swapaxes(ev["R"], -1, -2) *
                                 ev["Wa"][:, k, None, None] / sigma_a))
        asm.add("imu_gyro", "imu", residual_g, g_blocks)
        asm.add("imu_accel", "imu", residual_a, a_blocks)

    def _gnss(self, asm, state, tj):
        data, quality, layout = self.data, self.quality, self.layout
        keep = quality["gnss_train"]
        times = data.gnss_t[keep] + state.gnss_dt
        ev = state.trajectory.evaluate(times, jac=tj)
        self._valid(ev)
        lever = state.lever
        predicted = ev["p"] + ev["R"] @ lever
        covariance = quality["gnss_covariance"][keep].copy()
        floors = np.array([self.params["noise"]["gnss_sigma_floor_h"]] * 2 +
                          [self.params["noise"]["gnss_sigma_floor_v"]])
        covariance += np.eye(3)[None] * np.maximum(floors ** 2 - np.diagonal(covariance, axis1=1, axis2=2), 0)[:, None, :]
        white = np.linalg.inv(np.linalg.cholesky(covariance))
        velocity = ev["v"] + np.einsum("nij,nj->ni", ev["R"], np.cross(ev["w"], lever))
        blocks = [(np.arange(layout.gnss, layout.gnss + 3), white @ ev["R"]),
                  (np.array([layout.gnss + 3]), (white @ velocity[:, :, None]))]
        if tj:
            for k in range(4):
                ids = (ev["i"] + k)[:, None] * 3 + np.arange(3)
                blocks.extend([(layout.rot + ids, -white @ ev["R"] @ so3.hat(lever) @ ev["M"][:, k]),
                               (layout.pos + ids, white * ev["Wp"][:, k, None, None])])
        asm.add("gnss_position", "gnss", np.einsum("nij,nj->ni", white, predicted - data.gnss_p[keep]), blocks)
        keep_v = quality["vel_train"]
        if not len(data.vel_t) or not keep_v.any():
            return
        t = data.vel_t[keep_v] + state.gnss_dt
        ev = state.trajectory.evaluate(t, jac=tj)
        self._valid(ev)
        rotation, omega = ev["R"], ev["w"]
        z = np.cross(omega, lever)
        velocity = ev["v"] + np.einsum("nij,nj->ni", rotation, z)
        white = np.linalg.inv(np.linalg.cholesky(data.vel_cov[keep_v]))
        epsilon = 1e-4
        alpha = (state.trajectory.evaluate(t + epsilon)["w"] -
                 state.trajectory.evaluate(t - epsilon)["w"]) / (2 * epsilon)
        acceleration = ev["a"] + np.einsum("nij,nj->ni", rotation,
                                          np.cross(omega, z) + np.cross(alpha, lever))
        blocks = [(np.arange(layout.gnss, layout.gnss + 3), white @ rotation @ so3.hat(omega)),
                  (np.array([layout.gnss + 3]), white @ acceleration[:, :, None])]
        if tj:
            jw = state.trajectory.rate_jacobian_fd(t)
            for k in range(4):
                ids = (ev["i"] + k)[:, None] * 3 + np.arange(3)
                derivative = -rotation @ so3.hat(z) @ ev["M"][:, k] - rotation @ so3.hat(lever) @ jw[:, k]
                blocks.extend([(layout.rot + ids, white @ derivative),
                               (layout.pos + ids, white * ev["Wv"][:, k, None, None])])
        asm.add("gnss_velocity", "gnss", np.einsum("nij,nj->ni", white, velocity - data.gnss_vel[keep_v]), blocks)

    def _cameras(self, asm, state, jac, tj):
        layout = self.layout
        for obs, basis, white in zip(self.cameras, self.bases, self.camera_whites):
            if not len(obs.times):
                continue
            sensor = self.setup.sensors[obs.sensor_index]
            ext = state.extrinsics[obs.sensor_index]
            ev = state.trajectory.evaluate(obs.times + ext.dt, jac=tj)
            self._valid(ev)
            xyz = state.landmarks[obs.landmark_ids]
            body = np.einsum("nji,nj->ni", ev["R"], xyz - ev["p"])
            camera_point = (body - ext.p) @ ext.R
            camera = sensor.camera
            residual = np.einsum("nij,nj->ni", white,
                                 point_residual(camera, obs.bearings, basis, obs.pixels, camera_point))
            blocks = []
            if jac:
                projection = white @ projection_jacobian(camera, obs.bearings, basis, obs.pixels, camera_point)
                rotation_t = np.broadcast_to(ext.R.T, (len(obs.times), 3, 3))
                world_t = np.swapaxes(ev["R"], -1, -2)
                columns = np.arange(7 * obs.sensor_index, 7 * obs.sensor_index + 7)
                body_velocity = np.einsum("nji,nj->ni", ev["R"], ev["v"])
                time_derivative = (np.cross(body, ev["w"]) - body_velocity) @ ext.R
                external = np.concatenate([projection @ so3.hat(camera_point),
                                           -projection @ rotation_t,
                                           projection @ time_derivative[:, :, None]], axis=2)
                blocks.append((columns, external))
                blocks.append((layout.global_size + obs.landmark_ids[:, None] * 3 + np.arange(3),
                               projection @ rotation_t @ world_t))
                if tj:
                    for k in range(4):
                        ids = (ev["i"] + k)[:, None] * 3 + np.arange(3)
                        blocks.extend([(layout.rot + ids, projection @ rotation_t @ so3.hat(body) @ ev["M"][:, k]),
                                       (layout.pos + ids, -projection @ rotation_t @ world_t *
                                        ev["Wp"][:, k, None, None])])
            asm.add(sensor.name, "camera", residual, blocks)
        ids = np.flatnonzero(self.landmark_planes >= 0)
        if len(ids):
            planes = self.landmark_planes[ids]
            normal = self.plane_map.normals[planes]
            centre = self.plane_map.centres[planes]
            sigma = self.params["noise"]["camera_lidar_sigma"]
            residual = np.einsum("ni,ni->n", normal, state.landmarks[ids] - centre)[:, None] / sigma
            asm.add("camera_lidar_planes", "camera_lidar", residual,
                    [(layout.global_size + ids[:, None] * 3 + np.arange(3), normal[:, None, :] / sigma)])

    def _lidars(self, asm, state, jac, tj):
        layout = self.layout
        sigma = self.params["noise"]["lidar_sigma"]
        for obs in self.lidars:
            if not len(obs.times):
                continue
            ext = state.extrinsics[obs.sensor_index]
            ev = state.trajectory.evaluate(obs.times + ext.dt, jac=tj)
            self._valid(ev)
            body = obs.points @ ext.R.T + ext.p
            world = np.einsum("nij,nj->ni", ev["R"], body) + ev["p"]
            residual = np.einsum("ni,ni->n", obs.normals, world - obs.centres)[:, None] / sigma
            blocks = []
            if jac:
                row = obs.normals[:, None, :] / sigma
                time = ev["v"] + np.einsum("nij,nj->ni", ev["R"], np.cross(ev["w"], body))
                external = np.concatenate([-row @ ev["R"] @ ext.R @ so3.hat(obs.points),
                                           row @ ev["R"], row @ time[:, :, None]], axis=2)
                blocks.append((np.arange(7 * obs.sensor_index, 7 * obs.sensor_index + 7), external))
                if tj:
                    for k in range(4):
                        ids = (ev["i"] + k)[:, None] * 3 + np.arange(3)
                        blocks.extend([(layout.rot + ids, -row @ ev["R"] @ so3.hat(body) @ ev["M"][:, k]),
                                       (layout.pos + ids, row * ev["Wp"][:, k, None, None])])
            asm.add(self.setup.sensors[obs.sensor_index].name, "lidar", residual, blocks)

    def _priors(self, asm, state):
        layout = self.layout
        for sensor, ext in zip(self.setup.sensors, state.extrinsics):
            rr = so3.log(sensor.prior_R.T @ ext.R)
            residual = np.concatenate([rr / sensor.sigma_rot, (ext.p - sensor.prior_p) / sensor.sigma_pos,
                                       [(ext.dt - sensor.prior_dt) / sensor.sigma_dt]])[None]
            jacobian = np.zeros((1, 7, 7))
            jacobian[0, :3, :3] = so3.jr_inv(rr) / sensor.sigma_rot
            jacobian[0, 3:6, 3:6] = np.eye(3) / sensor.sigma_pos
            jacobian[0, 6, 6] = 1 / sensor.sigma_dt
            asm.add(sensor.name + "_prior", "prior", residual,
                    [(np.arange(7 * sensor.index, 7 * sensor.index + 7), jacobian)])
        residual = np.concatenate([(state.lever - self.setup.gnss.lever_prior) / self.setup.gnss.lever_sigma,
                                   [(state.gnss_dt - self.setup.gnss.dt_prior) / self.setup.gnss.dt_sigma]])[None]
        diagonal = np.array([1 / self.setup.gnss.lever_sigma] * 3 + [1 / self.setup.gnss.dt_sigma])
        asm.add("gnss_prior", "prior", residual,
                [(np.arange(layout.gnss, layout.gnss + 4), np.diag(diagonal)[None])])
        residual = np.concatenate([state.gyro_bias, state.accel_bias]) / self.bias_prior_sigma
        asm.add("bias_prior", "prior", residual[None],
                [(np.arange(layout.bias, layout.bias + 6), np.diag(1 / self.bias_prior_sigma)[None])])
