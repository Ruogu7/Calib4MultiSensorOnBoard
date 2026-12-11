"""SO(3) utilities (batched over leading dimensions).

Conventions
-----------
* R_AB maps coordinates expressed in frame B into frame A: x_A = R_AB x_B.
* Perturbations are right perturbations: R <- R Exp(dphi).
* Quaternions are Hamilton [w, x, y, z] with w >= 0 on output.
"""
import numpy as np

_SMALL = 1e-5


def hat(v):
    v = np.asarray(v, dtype=float)
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1] = -v[..., 2]
    out[..., 0, 2] = v[..., 1]
    out[..., 1, 0] = v[..., 2]
    out[..., 1, 2] = -v[..., 0]
    out[..., 2, 0] = -v[..., 1]
    out[..., 2, 1] = v[..., 0]
    return out


def vee(m):
    m = np.asarray(m, dtype=float)
    return np.stack([m[..., 2, 1], m[..., 0, 2], m[..., 1, 0]], axis=-1)


def _theta(phi):
    return np.linalg.norm(phi, axis=-1)


def exp(phi):
    """Rodrigues formula, phi (..., 3) -> R (..., 3, 3)."""
    phi = np.asarray(phi, dtype=float)
    th = _theta(phi)
    th2 = th * th
    small = th < _SMALL
    ths = np.where(small, 1.0, th)
    a = np.where(small, 1.0 - th2 / 6.0, np.sin(ths) / ths)
    b = np.where(small, 0.5 - th2 / 24.0, (1.0 - np.cos(ths)) / (ths * ths))
    k = hat(phi)
    return np.eye(3) + a[..., None, None] * k + b[..., None, None] * (k @ k)


def rot_to_quat(r):
    """Shepperd's method, batched. Returns [w, x, y, z] with w >= 0."""
    r = np.asarray(r, dtype=float)
    shape = r.shape[:-2]
    r = r.reshape(-1, 3, 3)
    q = np.empty((r.shape[0], 4))
    tr = r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2]
    case = np.argmax(np.stack([tr, r[:, 0, 0], r[:, 1, 1], r[:, 2, 2]], axis=1), axis=1)
    m = case == 0
    if np.any(m):
        s = np.sqrt(1.0 + tr[m]) * 2.0
        q[m, 0] = 0.25 * s
        q[m, 1] = (r[m, 2, 1] - r[m, 1, 2]) / s
        q[m, 2] = (r[m, 0, 2] - r[m, 2, 0]) / s
        q[m, 3] = (r[m, 1, 0] - r[m, 0, 1]) / s
    m = case == 1
    if np.any(m):
        s = np.sqrt(1.0 + r[m, 0, 0] - r[m, 1, 1] - r[m, 2, 2]) * 2.0
        q[m, 0] = (r[m, 2, 1] - r[m, 1, 2]) / s
        q[m, 1] = 0.25 * s
        q[m, 2] = (r[m, 0, 1] + r[m, 1, 0]) / s
        q[m, 3] = (r[m, 0, 2] + r[m, 2, 0]) / s
    m = case == 2
    if np.any(m):
        s = np.sqrt(1.0 + r[m, 1, 1] - r[m, 0, 0] - r[m, 2, 2]) * 2.0
        q[m, 0] = (r[m, 0, 2] - r[m, 2, 0]) / s
        q[m, 1] = (r[m, 0, 1] + r[m, 1, 0]) / s
        q[m, 2] = 0.25 * s
        q[m, 3] = (r[m, 1, 2] + r[m, 2, 1]) / s
    m = case == 3
    if np.any(m):
        s = np.sqrt(1.0 + r[m, 2, 2] - r[m, 0, 0] - r[m, 1, 1]) * 2.0
        q[m, 0] = (r[m, 1, 0] - r[m, 0, 1]) / s
        q[m, 1] = (r[m, 0, 2] + r[m, 2, 0]) / s
        q[m, 2] = (r[m, 1, 2] + r[m, 2, 1]) / s
        q[m, 3] = 0.25 * s
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1.0
    return q.reshape(shape + (4,))


def quat_to_rot(q):
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.isfinite(q).all() or np.any(norm < 1e-12):
        raise ValueError("Quaternion must be finite and nonzero")
    q = q / norm
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    out = np.empty(q.shape[:-1] + (3, 3))
    out[..., 0, 0] = 1 - 2 * (y * y + z * z)
    out[..., 0, 1] = 2 * (x * y - z * w)
    out[..., 0, 2] = 2 * (x * z + y * w)
    out[..., 1, 0] = 2 * (x * y + z * w)
    out[..., 1, 1] = 1 - 2 * (x * x + z * z)
    out[..., 1, 2] = 2 * (y * z - x * w)
    out[..., 2, 0] = 2 * (x * z - y * w)
    out[..., 2, 1] = 2 * (y * z + x * w)
    out[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return out


def log(r):
    """Inverse of exp, robust over the full range [0, pi] via quaternions."""
    q = rot_to_quat(r)
    qv = q[..., 1:]
    nv = np.linalg.norm(qv, axis=-1)
    ang = 2.0 * np.arctan2(nv, q[..., 0])
    small = nv < 1e-12
    scale = np.where(small, 2.0 / np.maximum(q[..., 0], 1e-12), ang / np.where(small, 1.0, nv))
    return qv * scale[..., None]


def jr(phi):
    """Right Jacobian of SO(3): Exp(phi + d) ~= Exp(phi) Exp(Jr(phi) d)."""
    phi = np.asarray(phi, dtype=float)
    th = _theta(phi)
    th2 = th * th
    small = th < _SMALL
    ths = np.where(small, 1.0, th)
    a = np.where(small, 0.5 - th2 / 24.0, (1.0 - np.cos(ths)) / (ths * ths))
    b = np.where(small, 1.0 / 6.0 - th2 / 120.0, (ths - np.sin(ths)) / (ths ** 3))
    k = hat(phi)
    return np.eye(3) - a[..., None, None] * k + b[..., None, None] * (k @ k)


def jr_inv(phi):
    phi = np.asarray(phi, dtype=float)
    th = _theta(phi)
    th2 = th * th
    small = th < _SMALL
    ths = np.where(small, 1.0, th)
    c = np.where(small, 1.0 / 12.0 + th2 / 720.0,
                 1.0 / (ths * ths) - (1.0 + np.cos(ths)) / (2.0 * ths * np.sin(ths)))
    k = hat(phi)
    return np.eye(3) + 0.5 * k + c[..., None, None] * (k @ k)


def jl(phi):
    return jr(-np.asarray(phi, dtype=float))


def jl_inv(phi):
    return jr_inv(-np.asarray(phi, dtype=float))


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def from_ypr(yaw, pitch, roll):
    """R = Rz(yaw) Ry(pitch) Rx(roll), angles in radians."""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def to_ypr(r):
    """Inverse of from_ypr: (yaw, pitch, roll) in radians (ZYX)."""
    r = np.asarray(r, dtype=float)
    yaw = np.arctan2(r[..., 1, 0], r[..., 0, 0])
    pitch = np.arcsin(np.clip(-r[..., 2, 0], -1.0, 1.0))
    roll = np.arctan2(r[..., 2, 1], r[..., 2, 2])
    return np.stack([yaw, pitch, roll], axis=-1)


def project_to_so3(m):
    u, _, vt = np.linalg.svd(m)
    d = np.sign(np.linalg.det(u @ vt))
    corr = np.ones(np.shape(m)[:-2] + (3,))
    corr[..., 2] = d
    return (u * corr[..., None, :]) @ vt


def angle_deg(r_a, r_b):
    """Geodesic angle between rotations in degrees."""
    return np.degrees(np.linalg.norm(log(np.swapaxes(r_a, -1, -2) @ r_b), axis=-1))


def kabsch(a, b, w=None):
    """R minimising sum w ||a - R b||^2 for paired vectors a, b (N,3).

    Returns R and the singular values of the weighted cross-covariance, which are
    used to judge whether the rotation is well determined (two non-zero values needed).
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    w = np.ones(len(a)) if w is None else np.asarray(w, float)
    h = (b * w[:, None]).T @ a
    u, s, vt = np.linalg.svd(h)
    v = vt.T
    d = np.sign(np.linalg.det(v @ u.T))
    return v @ np.diag([1.0, 1.0, d]) @ u.T, s


# Optical camera frame (x right, y down, z forward) expressed in a body frame with
# x forward, y left, z up. Columns are the optical axes in body coordinates.
R_BODY_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
