"""Camera projection models.

* pinhole_radtan : pinhole + radial-tangential distortion (k1, k2, p1, p2[, k3])
* kannala_brandt : equidistant fisheye, theta_d = theta (1 + k1 th^2 + k2 th^4 + k3 th^6 + k4 th^8)

Camera frame: x right, y down, z forward (optical frame).
"""
import numpy as np


class CameraModel:
    def __init__(self, name, model, width, height, intrinsics, distortion, max_fov_deg=None):
        self.name = name
        self.model = model
        self.width = int(width)
        self.height = int(height)
        self.fx, self.fy, self.cx, self.cy = [float(v) for v in intrinsics]
        if self.width < 1 or self.height < 1 or not np.isfinite(intrinsics).all() or min(self.fx, self.fy) <= 0:
            raise ValueError('Camera requires positive resolution/focal lengths and finite intrinsics')
        dist = [float(v) for v in (distortion or [])]
        if not np.isfinite(dist).all():
            raise ValueError('Camera distortion coefficients must be finite')
        if model == 'pinhole_radtan':
            if len(dist) not in (0, 4, 5):
                raise ValueError('pinhole_radtan needs 4 or 5 coefficients (or [] for ideal pinhole)')
            dist = (dist + [0.0] * 5)[:5]
            self.k1, self.k2, self.p1, self.p2, self.k3 = dist
            self.max_theta = np.radians(max_fov_deg / 2.0) if max_fov_deg else np.radians(85.0)
            self._r2_max = self._monotonic_radius() ** 2
        elif model == 'kannala_brandt':
            if len(dist) not in (0, 4):
                raise ValueError('kannala_brandt needs four coefficients (or [] for ideal equidistant)')
            dist = (dist + [0.0] * 4)[:4]
            self.k = np.array(dist)
            self.max_theta = np.radians(max_fov_deg / 2.0) if max_fov_deg else np.radians(95.0)
            angle = np.linspace(0.0, self.max_theta, 256)
            derivative = 1 + sum((2 * j + 3) * coefficient * angle ** (2 * j + 2)
                                 for j, coefficient in enumerate(self.k))
            if not np.isfinite(self.max_theta) or not 0 < self.max_theta < np.pi or np.any(derivative <= 0):
                raise ValueError('Fisheye projection must be monotonic throughout a field smaller than 360 degrees')
        else:
            raise ValueError('unknown camera model: %s' % model)

    @property
    def is_fisheye(self):
        return self.model == 'kannala_brandt'

    def _monotonic_radius(self):
        r = np.linspace(0.0, 4.0, 4001)
        r2 = r * r
        rd = r * (1 + self.k1 * r2 + self.k2 * r2 * r2 + self.k3 * r2 ** 3)
        dr = np.diff(rd)
        bad = np.nonzero(dr <= 0)[0]
        return r[bad[0]] if len(bad) else r[-1]

    # ---------------------------------------------------------------- project
    def project(self, x_cam):
        """(n,3) points in the camera frame -> (n,2) pixels and a validity mask."""
        x_cam = np.asarray(x_cam, float)
        x, y, z = x_cam[:, 0], x_cam[:, 1], x_cam[:, 2]
        if self.model == 'pinhole_radtan':
            zs = np.where(z > 1e-6, z, 1e-6)
            xn, yn = x / zs, y / zs
            r2 = xn * xn + yn * yn
            radial = 1 + self.k1 * r2 + self.k2 * r2 * r2 + self.k3 * r2 ** 3
            xd = xn * radial + 2 * self.p1 * xn * yn + self.p2 * (r2 + 2 * xn * xn)
            yd = yn * radial + self.p1 * (r2 + 2 * yn * yn) + 2 * self.p2 * xn * yn
            valid = (z > 0.05) & (r2 < self._r2_max) & (np.arctan(np.sqrt(r2)) < self.max_theta)
        else:
            r = np.hypot(x, y)
            theta = np.arctan2(r, z)
            t2 = theta * theta
            thd = theta * (1 + t2 * (self.k[0] + t2 * (self.k[1] + t2 * (self.k[2] + t2 * self.k[3]))))
            scale = np.where(r > 1e-9, thd / np.where(r > 1e-9, r, 1.0), 1.0 / np.maximum(z, 1e-9))
            xd, yd = x * scale, y * scale
            valid = (theta < self.max_theta) & (np.linalg.norm(x_cam, axis=1) > 0.05)
        uv = np.stack([self.fx * xd + self.cx, self.fy * yd + self.cy], 1)
        valid &= (uv[:, 0] >= 0) & (uv[:, 0] <= self.width - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= self.height - 1)
        return uv, valid

    # -------------------------------------------------------------- unproject
    def unproject(self, uv):
        """(n,2) pixels -> (n,3) unit bearing vectors and a validity mask."""
        uv = np.asarray(uv, float)
        xd = (uv[:, 0] - self.cx) / self.fx
        yd = (uv[:, 1] - self.cy) / self.fy
        if self.model == 'pinhole_radtan':
            x, y = xd.copy(), yd.copy()
            for _ in range(25):
                r2 = x * x + y * y
                radial = 1 + self.k1 * r2 + self.k2 * r2 * r2 + self.k3 * r2 ** 3
                dx = 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x)
                dy = self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y
                x = (xd - dx) / radial
                y = (yd - dy) / radial
            b = np.stack([x, y, np.ones_like(x)], 1)
            b /= np.linalg.norm(b, axis=1, keepdims=True)
            valid = (x * x + y * y) < self._r2_max
        else:
            thd = np.hypot(xd, yd)
            th = thd.copy()
            k1, k2, k3, k4 = self.k
            for _ in range(20):
                t2 = th * th
                f = th * (1 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4) - thd
                df = 1 + 3 * k1 * t2 + 5 * k2 * t2 ** 2 + 7 * k3 * t2 ** 3 + 9 * k4 * t2 ** 4
                th = th - f / df
            s = np.where(thd > 1e-12, np.sin(th) / np.where(thd > 1e-12, thd, 1.0), 1.0)
            b = np.stack([xd * s, yd * s, np.cos(th)], 1)
            b /= np.linalg.norm(b, axis=1, keepdims=True)
            valid = (th < self.max_theta) & (th >= 0)
        return b, valid

    def pixel_to_angle_sigma(self, sigma_px):
        """Approximate angular std (rad) of a bearing for a pixel std (used by fisheye residuals)."""
        return sigma_px / (0.5 * (self.fx + self.fy))

    def ray_grid(self):
        """Unit rays for every pixel centre, (H, W, 3), plus validity mask (simulation helper)."""
        vv, uu = np.mgrid[0:self.height, 0:self.width]
        uv = np.stack([uu.ravel(), vv.ravel()], 1).astype(float)
        b, valid = self.unproject(uv)
        return b.reshape(self.height, self.width, 3), valid.reshape(self.height, self.width)

    def image_mask(self):
        return self.ray_grid()[1]


def tangent_basis(b):
    """Two orthonormal vectors spanning the tangent plane of unit vectors b (n,3) -> (n,3,2)."""
    a = np.where(np.abs(b[:, [0]]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    t1 = np.cross(b, a)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    t2 = np.cross(b, t1)
    return np.stack([t1, t2], 2)


def sphere_residual(b_obs, basis_obs, x_cam):
    """Geodesic tangent-plane residual (rad) between observed bearing and predicted point."""
    v = x_cam / np.linalg.norm(x_cam, axis=1, keepdims=True)
    proj = np.einsum('nij,ni->nj', basis_obs, v)
    s = np.linalg.norm(proj, axis=1)
    c = np.einsum('ni,ni->n', b_obs, v)
    if np.any(c < -0.999):
        raise ValueError('Antipodal sphere residual is undefined; reject the correspondence')
    alpha = np.arctan2(s, c)
    scale = np.where(s > 1e-12, alpha / np.where(s > 1e-12, s, 1.0), 1.0)
    return proj * scale[:, None]
