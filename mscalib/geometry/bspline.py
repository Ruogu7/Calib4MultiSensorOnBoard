"""Uniform cumulative cubic B-spline trajectory on SO(3) x R^3 (split representation).

The trajectory represents T_WI(t) (IMU -> world). For segment i (t in [t0+i*dt, t0+(i+1)*dt))
the curve depends on control points i..i+3:

    R(t) = R_i * prod_{j=1..3} Exp(B~_j(u) d_j),   d_j = Log(R_{i+j-1}^T R_{i+j})
    p(t) = sum_{j=0..3} w_j(u) p_{i+j},            w_j = B~_j - B~_{j+1}

Control point k is associated with time t0 + (k - 1) * dt.
Jacobians are expressed w.r.t. right perturbations of the control rotations
(R_k <- R_k Exp(eps_k)) and additive perturbations of control positions.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import so3

_C = np.array([[6.0, 0.0, 0.0, 0.0],
               [5.0, 3.0, -3.0, 1.0],
               [1.0, 3.0, 3.0, -2.0],
               [0.0, 0.0, 0.0, 1.0]]) / 6.0


def _cum_to_weights(b):
    """Cumulative basis (n,4) -> ordinary basis weights (n,4)."""
    w = np.empty_like(b)
    w[:, 0] = b[:, 0] - b[:, 1]
    w[:, 1] = b[:, 1] - b[:, 2]
    w[:, 2] = b[:, 2] - b[:, 3]
    w[:, 3] = b[:, 3]
    return w


def _swap(m):
    return np.swapaxes(m, -1, -2)


class SplineTrajectory:
    def __init__(self, t0, dt, rotations, positions):
        self.t0 = float(t0)
        self.dt = float(dt)
        self.R = np.array(rotations, dtype=float)
        self.p = np.array(positions, dtype=float)
        if self.R.shape[0] < 4 or self.R.shape[0] != self.p.shape[0]:
            raise ValueError('a cubic spline needs at least 4 control points of each type')
        self._cache_pairs()

    # ------------------------------------------------------------------ basics
    @classmethod
    def covering(cls, t_start, t_end, dt, margin):
        t0 = t_start - margin
        k = int(np.ceil((t_end + margin - t0) / dt)) + 3
        return cls(t0, dt, np.repeat(np.eye(3)[None], k, 0), np.zeros((k, 3)))

    @property
    def num_knots(self):
        return self.R.shape[0]

    @property
    def t_end(self):
        return self.t0 + (self.num_knots - 3) * self.dt

    def knot_times(self):
        return self.t0 + (np.arange(self.num_knots) - 1.0) * self.dt

    def copy(self):
        return SplineTrajectory(self.t0, self.dt, self.R.copy(), self.p.copy())

    def _cache_pairs(self):
        self.D = so3.log(_swap(self.R[:-1]) @ self.R[1:])
        self.jr_inv_d = so3.jr_inv(self.D)
        self.jl_inv_d = so3.jl_inv(self.D)

    def apply_update(self, d_rot=None, d_pos=None):
        if d_rot is not None:
            self.R = self.R @ so3.exp(d_rot)
            self.R = so3.project_to_so3(self.R)
        if d_pos is not None:
            self.p = self.p + d_pos
        self._cache_pairs()

    def segment(self, t):
        s = (np.atleast_1d(np.asarray(t, dtype=float)) - self.t0) / self.dt
        i = np.floor(s).astype(np.int64)
        valid = (i >= 0) & (i <= self.num_knots - 4)
        i = np.clip(i, 0, self.num_knots - 4)
        return i, s - i, valid

    def basis(self, u):
        one, zero = np.ones_like(u), np.zeros_like(u)
        bt = np.stack([one, u, u * u, u * u * u], 1) @ _C.T
        dbt = np.stack([zero, one, 2 * u, 3 * u * u], 1) @ _C.T / self.dt
        ddbt = np.stack([zero, zero, 2 * one, 6 * u], 1) @ _C.T / self.dt ** 2
        return bt, dbt, ddbt

    # ------------------------------------------------------------- evaluation
    def evaluate(self, t, jac=False):
        """Evaluate pose, body angular rate, world velocity and acceleration at times t.

        Returns a dict with R (n,3,3), p, v, a (n,3), w (n,3) body rate, index i (n,),
        validity flag, the position weights Wp/Wv/Wa (n,4) and, if jac=True, the
        rotation Jacobians M (n,4,3,3): delta_R(t) = sum_k M_k eps_k.
        """
        i, u, valid = self.segment(t)
        bt, dbt, ddbt = self.basis(u)
        d = np.stack([self.D[i], self.D[i + 1], self.D[i + 2]], 1)
        a_mats = so3.exp(bt[:, 1:, None] * d)
        r = self.R[i] @ a_mats[:, 0] @ a_mats[:, 1] @ a_mats[:, 2]
        w = dbt[:, 1, None] * d[:, 0]
        w = np.einsum('nji,nj->ni', a_mats[:, 1], w) + dbt[:, 2, None] * d[:, 1]
        w = np.einsum('nji,nj->ni', a_mats[:, 2], w) + dbt[:, 3, None] * d[:, 2]
        wp, wv, wa = _cum_to_weights(bt), _cum_to_weights(dbt), _cum_to_weights(ddbt)
        pts = self.p[i[:, None] + np.arange(4)]
        out = dict(i=i, u=u, valid=valid, R=r, w=w,
                   p=np.einsum('nk,nkc->nc', wp, pts),
                   v=np.einsum('nk,nkc->nc', wv, pts),
                   a=np.einsum('nk,nkc->nc', wa, pts),
                   Wp=wp, Wv=wv, Wa=wa)
        if jac:
            out['M'] = self._rotation_jacobians(i, bt, d, a_mats)
        return out

    def _rotation_jacobians(self, i, bt, d, a_mats):
        a1, a2, a3 = a_mats[:, 0], a_mats[:, 1], a_mats[:, 2]
        s1 = a2 @ a3
        q0 = a1 @ s1
        jrb = so3.jr(bt[:, 1:, None] * d)
        g1 = _swap(s1) @ (bt[:, 1, None, None] * jrb[:, 0])
        g2 = _swap(a3) @ (bt[:, 2, None, None] * jrb[:, 1])
        g3 = bt[:, 3, None, None] * jrb[:, 2]
        ri = [self.jr_inv_d[i + j] for j in range(3)]
        li = [self.jl_inv_d[i + j] for j in range(3)]
        m0 = _swap(q0) - g1 @ li[0]
        m1 = g1 @ ri[0] - g2 @ li[1]
        m2 = g2 @ ri[1] - g3 @ li[2]
        m3 = g3 @ ri[2]
        return np.stack([m0, m1, m2, m3], 1)

    @staticmethod
    def _local_rotation_and_rate(r_loc, bt, dbt):
        d = so3.log(_swap(r_loc[:, :3]) @ r_loc[:, 1:])
        a_mats = so3.exp(bt[:, 1:, None] * d)
        r = r_loc[:, 0] @ a_mats[:, 0] @ a_mats[:, 1] @ a_mats[:, 2]
        w = dbt[:, 1, None] * d[:, 0]
        w = np.einsum('nji,nj->ni', a_mats[:, 1], w) + dbt[:, 2, None] * d[:, 1]
        w = np.einsum('nji,nj->ni', a_mats[:, 2], w) + dbt[:, 3, None] * d[:, 2]
        return r, w

    def rate_jacobian_fd(self, t, h=1e-6):
        """d omega_body / d eps_k for the 4 local control rotations, shape (n,4,3,3)."""
        i, u, _ = self.segment(t)
        bt, dbt, _ = self.basis(u)
        r_loc = self.R[i[:, None] + np.arange(4)]
        out = np.empty((len(i), 4, 3, 3))
        for k in range(4):
            for m in range(3):
                e = np.zeros(3)
                e[m] = h
                rp = r_loc.copy()
                rm = r_loc.copy()
                rp[:, k] = rp[:, k] @ so3.exp(e)
                rm[:, k] = rm[:, k] @ so3.exp(-e)
                wp = self._local_rotation_and_rate(rp, bt, dbt)[1]
                wm = self._local_rotation_and_rate(rm, bt, dbt)[1]
                out[:, k, :, m] = (wp - wm) / (2 * h)
        return out

    def rotation_and_rate_local(self, i, u, r_loc):
        """Rotation and body rate for explicitly supplied local control rotations."""
        bt, dbt, _ = self.basis(u)
        return self._local_rotation_and_rate(r_loc, bt, dbt)

    # ----------------------------------------------------------------- fitting
    def fit_to_samples(self, times, rotations, positions, iters=4, smooth=1e-6):
        """Least-squares fit of control points to sampled poses (initialisation)."""
        times = np.asarray(times, float)
        kt = self.knot_times()
        # rotation initial guess: nearest sample to each knot time
        idx = np.clip(np.searchsorted(times, kt), 0, len(times) - 1)
        self.R = np.array(rotations[idx], dtype=float)
        n_k = self.num_knots
        i, u, valid = self.segment(times)
        times, rotations, positions = times[valid], rotations[valid], positions[valid]
        i, u = i[valid], u[valid]
        bt, _, _ = self.basis(u)
        wp = _cum_to_weights(bt)
        rows = np.repeat(np.arange(len(times)), 4)
        cols = (i[:, None] + np.arange(4)).ravel()
        a = sp.csr_matrix((wp.ravel(), (rows, cols)), shape=(len(times), n_k))
        d2 = sp.diags([np.ones(n_k - 2), -2 * np.ones(n_k - 2), np.ones(n_k - 2)], [0, 1, 2],
                      shape=(n_k - 2, n_k))
        n_mat = (a.T @ a + smooth * (d2.T @ d2) + 1e-9 * sp.eye(n_k)).tocsc()
        solve = spla.factorized(n_mat)
        self.p = np.stack([solve(a.T @ positions[:, c]) for c in range(3)], 1)
        self._cache_pairs()
        for _ in range(iters):
            ev = self.evaluate(times, jac=True)
            res = so3.log(_swap(rotations) @ ev['R'])
            jac = np.einsum('nab,nkbc->nkac', so3.jr_inv(res), ev['M'])
            rows = np.repeat(np.arange(len(times) * 3), 12)
            cols = ((ev['i'][:, None] + np.arange(4))[:, :, None] * 3 + np.arange(3)[None, None, :])
            cols = np.broadcast_to(cols[:, None, :, :], (len(times), 3, 4, 3)).reshape(-1)
            vals = np.transpose(jac, (0, 2, 1, 3)).reshape(-1)
            j = sp.csr_matrix((vals, (rows, cols)), shape=(len(times) * 3, 3 * n_k))
            h = (j.T @ j + 1e-6 * sp.eye(3 * n_k)).tocsc()
            delta = spla.spsolve(h, -(j.T @ res.ravel()))
            self.R = so3.project_to_so3(self.R @ so3.exp(delta.reshape(-1, 3)))
            self._cache_pairs()
            if np.max(np.abs(delta)) < 1e-9:
                break
        return self
