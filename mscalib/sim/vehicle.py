"""Analytic vehicle motion for the synthetic data set (60 s urban drive).

Vehicle frame V: x forward, y left, z up, origin at the rear-axle centre on the ground.
Attitude R_WV = Rz(yaw) Ry(pitch) Rx(roll); positive pitch = nose down.
The horizontal velocity follows the yaw (no side slip); pitch/roll are suspension motions,
so the non-holonomic constraint holds only approximately, as on a real car.
"""
import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicHermiteSpline

from ..geometry import so3

GRAVITY = 9.80665


def sstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x ** 4 * (35.0 - 84.0 * x + 70.0 * x ** 2 - 20.0 * x ** 3)


def spulse(x):
    """Derivative of sstep; integrates to 1 over [0, 1]; C2 at both ends."""
    x = np.clip(x, 0.0, 1.0)
    return 140.0 * x ** 3 * (1.0 - x) ** 3


def _d1(f, t, h=1e-4):
    return (-f(t + 2 * h) + 8 * f(t + h) - 8 * f(t - h) + f(t - 2 * h)) / (12 * h)


class VehicleMotion:
    def __init__(self, duration=60.0, z0=0.0):
        self.duration = float(duration)
        self.z0 = z0
        self.s = self.duration / 60.0  # manoeuvre schedule is defined for 60 s and scaled
        self.speed_steps = [(2.0, 7.0, 7.0), (8.0, 9.5, -1.5), (15.0, 16.5, 1.5), (17.0, 18.0, -1.0),
                            (24.0, 26.0, 3.0), (35.0, 37.0, -3.5), (43.0, 45.0, 3.0), (45.5, 47.0, -3.0),
                            (54.0, 55.5, 1.0)]
        total = sum(d for _, _, d in self.speed_steps)
        self.speed_steps.append((55.5, 59.5, -total))
        self.turns = [(9.0, 15.0, np.pi / 2), (18.0, 24.0, -np.pi / 2), (37.0, 43.0, -np.pi / 2),
                      (47.0, 54.0, 2 * np.pi / 3)]
        self.bumps = [(4.5, 1.6, 1.0), (16.6, 1.5, -0.8), (31.0, 1.5, 1.0), (45.6, 1.5, 0.7), (55.0, 1.4, -1.0)]
        self.k_pitch = 0.012   # rad per m/s^2 of longitudinal acceleration
        self.k_roll = 0.016    # rad per m/s^2 of lateral acceleration
        self._integrate()

    # ----------------------------------------------------------- scalar inputs
    def _sched(self, a, b):
        return a * self.s, b * self.s

    def _osc_env(self, t):
        return sstep((t - 10 * self.s) / 3.0) * (1 - sstep((t - 50 * self.s) / 3.0))

    def speed(self, t):
        t = np.asarray(t, float)
        v = np.zeros_like(t)
        for a, b, dv in self.speed_steps:
            a, b = self._sched(a, b)
            v = v + dv * sstep((t - a) / (b - a))
        return v + 0.6 * np.sin(2 * np.pi * t / 6.5) * self._osc_env(t)

    def speed_dot(self, t):
        t = np.asarray(t, float)
        out = np.zeros_like(t)
        for a, b, dv in self.speed_steps:
            a, b = self._sched(a, b)
            out = out + dv * spulse((t - a) / (b - a)) / (b - a)
        osc = lambda x: 0.6 * np.sin(2 * np.pi * x / 6.5) * self._osc_env(x)
        return out + _d1(osc, t)

    def yaw_rate(self, t):
        t = np.asarray(t, float)
        r = np.zeros_like(t)
        for a, b, ang in self.turns:
            a, b = self._sched(a, b)
            r = r + ang * spulse((t - a) / (b - a)) / (b - a)
        a, b = self._sched(25.0, 35.0)
        env = sstep((t - a) / 1.5) * (1 - sstep((t - b + 1.5) / 1.5))
        return r + 0.22 * np.sin(2 * np.pi * (t - a) / 5.0) * env

    def _bump(self, t, amp, phase=0.0):
        t = np.asarray(t, float)
        out = np.zeros_like(t)
        for tb, dur, sgn in self.bumps:
            tb = tb * self.s
            out = out + amp * sgn * np.sin(2 * np.pi * 1.6 * (t - tb) + phase) * spulse((t - tb) / dur) / 2.1875
        return out

    def pitch(self, t):
        return -self.k_pitch * self.speed_dot(t) + self._bump(t, np.radians(1.4))

    def roll(self, t):
        return self.k_roll * self.speed(t) * self.yaw_rate(t) + self._bump(t, np.radians(0.7), 0.8)

    def heave(self, t):
        return self._bump(t, 0.025, 1.3)

    # ------------------------------------------------------------ integration
    def _integrate(self):
        tg = np.arange(-1.0, self.duration + 1.0 + 1e-9, 1e-3)
        r = self.yaw_rate(tg)
        psi = cumulative_simpson(r, x=tg, initial=0.0)
        self._psi = CubicHermiteSpline(tg, psi, r)
        v = self.speed(tg)
        vx, vy = v * np.cos(psi), v * np.sin(psi)
        x = cumulative_simpson(vx, x=tg, initial=0.0)
        y = cumulative_simpson(vy, x=tg, initial=0.0)
        i0 = np.searchsorted(tg, 0.0)
        self._x = CubicHermiteSpline(tg, x - x[i0], vx)
        self._y = CubicHermiteSpline(tg, y - y[i0], vy)

    def yaw(self, t):
        return self._psi(t)

    # ------------------------------------------------------------- kinematics
    def pose_v(self, t):
        """R_WV (n,3,3), p_WV (n,3)."""
        t = np.atleast_1d(np.asarray(t, float))
        yaw, pit, rol = self.yaw(t), self.pitch(t), self.roll(t)
        rot = np.einsum('nij,njk,nkl->nil', _rz(yaw), _ry(pit), _rx(rol))
        pos = np.stack([self._x(t), self._y(t), self.z0 + self.heave(t)], 1)
        return rot, pos

    def omega_v(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        th, ph = self.pitch(t), self.roll(t)
        dpsi, dth, dph = self.yaw_rate(t), _d1(self.pitch, t), _d1(self.roll, t)
        return np.stack([dph - dpsi * np.sin(th),
                         dth * np.cos(ph) + dpsi * np.cos(th) * np.sin(ph),
                         -dth * np.sin(ph) + dpsi * np.cos(th) * np.cos(ph)], 1)

    def alpha_v(self, t):
        return _d1(self.omega_v, np.atleast_1d(np.asarray(t, float)))

    def vel_acc_v(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        psi, v, dv, r = self.yaw(t), self.speed(t), self.speed_dot(t), self.yaw_rate(t)
        dz = _d1(self.heave, t)
        ddz = _d1(lambda x: _d1(self.heave, x, 1e-3), t, 1e-3)
        vel = np.stack([v * np.cos(psi), v * np.sin(psi), dz], 1)
        acc = np.stack([dv * np.cos(psi) - v * r * np.sin(psi), dv * np.sin(psi) + v * r * np.cos(psi), ddz], 1)
        return vel, acc

    def imu_state(self, t, r_vi, p_vi):
        """True IMU pose, velocity, body rate and specific force at times t."""
        r_wv, p_wv = self.pose_v(t)
        w_v = self.omega_v(t)
        al_v = self.alpha_v(t)
        vel_v, acc_v = self.vel_acc_v(t)
        r_wi = r_wv @ r_vi
        p_wi = p_wv + r_wv @ p_vi
        lever_acc = np.cross(al_v, p_vi) + np.cross(w_v, np.cross(w_v, p_vi))
        acc_i = acc_v + np.einsum('nij,nj->ni', r_wv, lever_acc)
        vel_i = vel_v + np.einsum('nij,nj->ni', r_wv, np.cross(w_v, p_vi))
        w_i = w_v @ r_vi
        f_i = np.einsum('nji,nj->ni', r_wi, acc_i - np.array([0.0, 0.0, -GRAVITY]))
        return dict(R=r_wi, p=p_wi, v=vel_i, w=w_i, f=f_i)

    def path_xy(self, step=0.05):
        t = np.arange(0.0, self.duration + 1e-9, step)
        return t, np.stack([self._x(t), self._y(t)], 1)


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)
