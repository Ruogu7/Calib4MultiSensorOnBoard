from dataclasses import dataclass

import numpy as np

from ..geometry import so3


@dataclass
class Extrinsic:
    R: np.ndarray
    p: np.ndarray
    dt: float


@dataclass
class CalibrationState:
    trajectory: object
    extrinsics: list
    lever: np.ndarray
    gnss_dt: float
    gyro_bias: np.ndarray
    accel_bias: np.ndarray
    landmarks: np.ndarray

    def copy(self):
        return CalibrationState(self.trajectory.copy(),
                                [Extrinsic(e.R.copy(), e.p.copy(), e.dt) for e in self.extrinsics],
                                self.lever.copy(), self.gnss_dt, self.gyro_bias.copy(),
                                self.accel_bias.copy(), self.landmarks.copy())


class Layout:
    def __init__(self, state):
        self.num_sensors = len(state.extrinsics)
        self.ext_size = 7 * self.num_sensors + 4
        self.gnss = 7 * self.num_sensors
        self.bias = self.ext_size
        self.rot = self.bias + 6
        self.nk = state.trajectory.num_knots
        self.pos = self.rot + self.nk * 3
        self.global_size = self.pos + self.nk * 3
        self.local_size = len(state.landmarks) * 3
        self.size = self.global_size + self.local_size

    def active(self, stage, state, data):
        free = stage["free"]
        all_free = "all" in free
        mask = np.zeros(self.size, dtype=bool)
        for k in range(self.num_sensors):
            base = 7 * k
            if all_free or "ext_rot" in free:
                mask[base:base + 3] = True
            if all_free or "ext_pos" in free:
                mask[base + 3:base + 6] = True
            if all_free or "ext_dt" in free:
                mask[base + 6] = True
        if all_free or "gnss" in free:
            mask[self.gnss:self.gnss + 4] = True
        if all_free or "bias" in free:
            mask[self.bias:self.bias + 6] = True
        if all_free or "trajectory" in free:
            # Fixed boundary controls only extrapolate just beyond the measured interval.
            minimum = state.trajectory.segment([data.imu_t[0]])[0][0]
            maximum = state.trajectory.segment([data.imu_t[-1]])[0][0] + 3
            for k in range(minimum, maximum + 1):
                mask[self.rot + 3 * k:self.rot + 3 * k + 3] = True
                mask[self.pos + 3 * k:self.pos + 3 * k + 3] = True
        if all_free or "landmarks" in free:
            mask[self.global_size:] = True
        return mask

    def update(self, state, delta):
        for k, ext in enumerate(state.extrinsics):
            d = delta[7 * k:7 * k + 7]
            ext.R = ext.R @ so3.exp(d[:3])
            ext.p += d[3:6]
            ext.dt += d[6]
        state.lever += delta[self.gnss:self.gnss + 3]
        state.gnss_dt += delta[self.gnss + 3]
        state.gyro_bias += delta[self.bias:self.bias + 3]
        state.accel_bias += delta[self.bias + 3:self.bias + 6]
        state.trajectory.apply_update(delta[self.rot:self.pos].reshape(-1, 3),
                                      delta[self.pos:self.global_size].reshape(-1, 3))
        if self.local_size:
            state.landmarks += delta[self.global_size:].reshape(-1, 3)
