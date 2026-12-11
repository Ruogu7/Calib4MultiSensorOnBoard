"""Synthetic street scene: ground plane z = 0 plus axis-aligned boxes (buildings, poles, cars).

Used by the simulator for both camera rendering (procedural texture + shading)
and LiDAR ray casting.
"""
import numpy as np

KIND_BUILDING, KIND_POLE, KIND_CAR = 0, 1, 2
SUN = np.array([0.45, 0.30, 0.84]) / np.linalg.norm([0.45, 0.30, 0.84])
SKY = 0.80


def _hash2(ix, iy, seed):
    h = np.sin(ix * 127.1 + iy * 311.7 + seed * 74.7) * 43758.5453
    return h - np.floor(h)


def vnoise(x, y, seed):
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = x - ix, y - iy
    sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a = _hash2(ix, iy, seed)
    b = _hash2(ix + 1, iy, seed)
    c = _hash2(ix, iy + 1, seed)
    d = _hash2(ix + 1, iy + 1, seed)
    return a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy


class Scene:
    def __init__(self, bmin, bmax, kind, seed):
        self.bmin = np.asarray(bmin, float)
        self.bmax = np.asarray(bmax, float)
        self.kind = np.asarray(kind, int)
        self.seed = np.asarray(seed, float)
        self.center = 0.5 * (self.bmin + self.bmax)
        self.radius = 0.5 * np.linalg.norm(self.bmax - self.bmin, axis=1)

    # ------------------------------------------------------------ generation
    @classmethod
    def along_path(cls, path_xy, rng, spacing=12.0):
        path = np.asarray(path_xy, float)
        keep = np.concatenate([[True], np.linalg.norm(np.diff(path, axis=0), axis=1) > 0.2])
        path = path[keep]
        d0 = path[1] - path[0]
        d0 /= np.linalg.norm(d0)
        lead = path[0] - d0[None] * np.arange(40, 0, -1)[:, None] * 1.0
        d1 = path[-1] - path[-2]
        d1 /= np.linalg.norm(d1)
        tail = path[-1] + d1[None] * np.arange(1, 41)[:, None] * 1.0
        ext = np.vstack([lead, path, tail])
        seg = np.linalg.norm(np.diff(ext, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        boxes = []
        for s0 in np.arange(0.0, s[-1], spacing):
            k = min(np.searchsorted(s, s0), len(ext) - 2)
            pt = ext[k]
            tan = ext[k + 1] - ext[max(k - 1, 0)]
            tan /= np.linalg.norm(tan)
            nor = np.array([-tan[1], tan[0]])
            along_x = abs(tan[0]) >= abs(tan[1])
            for side in (1.0, -1.0):
                off = rng.uniform(8.5, 12.5)
                length, depth, height = rng.uniform(7, 12), rng.uniform(6, 12), rng.uniform(6, 24)
                c = pt + side * (off + depth / 2) * nor + rng.uniform(-1.5, 1.5) * tan
                hx, hy = (length / 2, depth / 2) if along_x else (depth / 2, length / 2)
                boxes.append([c[0] - hx, c[1] - hy, 0.0, c[0] + hx, c[1] + hy, height, KIND_BUILDING])
                if rng.random() < 0.55:
                    c = pt + side * rng.uniform(5.0, 6.0) * nor + rng.uniform(-4, 4) * tan
                    boxes.append([c[0] - 0.13, c[1] - 0.13, 0.0, c[0] + 0.13, c[1] + 0.13, rng.uniform(4, 7), KIND_POLE])
                if rng.random() < 0.35:
                    c = pt + side * rng.uniform(3.6, 4.4) * nor + rng.uniform(-4, 4) * tan
                    hx, hy = (2.25, 0.95) if along_x else (0.95, 2.25)
                    boxes.append([c[0] - hx, c[1] - hy, 0.0, c[0] + hx, c[1] + hy, rng.uniform(1.4, 1.8), KIND_CAR])
        boxes = np.array(boxes)
        corridor = np.where(boxes[:, 6] == KIND_BUILDING, 6.5, 3.0)
        dense = ext[::2]
        dx = np.maximum(np.maximum(boxes[:, None, 0] - dense[None, :, 0], 0), dense[None, :, 0] - boxes[:, None, 3])
        dy = np.maximum(np.maximum(boxes[:, None, 1] - dense[None, :, 1], 0), dense[None, :, 1] - boxes[:, None, 4])
        dmin = np.hypot(dx, dy).min(1)
        boxes = boxes[dmin > corridor]
        seeds = rng.uniform(0, 1000, len(boxes))
        return cls(boxes[:, :3], boxes[:, 3:6], boxes[:, 6].astype(int), seeds)

    # -------------------------------------------------------------- queries
    def cull(self, origin, max_range, axis=None, half_angle=None):
        rel = self.center - np.asarray(origin, float)[None]
        dist = np.linalg.norm(rel, axis=1)
        ok = dist - self.radius < max_range
        if axis is not None and half_angle is not None and half_angle < np.pi:
            cosang = rel @ axis / np.maximum(dist, 1e-9)
            ang = np.arccos(np.clip(cosang, -1, 1))
            slack = np.arcsin(np.clip(self.radius / np.maximum(dist, 1e-9), 0, 1))
            ok &= (ang - slack < half_angle) | (dist < self.radius)
        return np.nonzero(ok)[0]

    def raycast(self, origins, dirs, max_range, idx=None):
        """Returns hit distance t (inf if none), hit id (-1 ground, -2 none, >=0 box) and face axis."""
        # Float32 suffices for sub-millimetre ray precision at these scene ranges.
        dirs = np.asarray(dirs, np.float32)
        n = len(dirs)
        o = np.broadcast_to(np.asarray(origins, np.float32), dirs.shape)
        t_best = np.full(n, np.inf, dtype=np.float32)
        hid = np.full(n, -2, dtype=np.int64)
        axis = np.full(n, 2, dtype=np.int64)
        with np.errstate(divide='ignore', invalid='ignore'):
            tg = -o[:, 2] / dirs[:, 2]
        g = (dirs[:, 2] < -1e-9) & (tg > 0)
        t_best[g] = tg[g]
        hid[g] = -1
        if idx is None:
            idx = np.arange(len(self.bmin))
        if len(idx):
            bmin = self.bmin[idx].astype(np.float32)
            bmax = self.bmax[idx].astype(np.float32)
            inv = 1.0 / np.where(np.abs(dirs) < 1e-12, 1e-12, dirs)
            step = max(1, int(1.0e6 // len(idx)))
            for s0 in range(0, n, step):
                sl = slice(s0, s0 + step)
                near, far = [], []
                for c in range(3):
                    t1 = (bmin[None, :, c] - o[sl, c, None]) * inv[sl, c, None]
                    t2 = (bmax[None, :, c] - o[sl, c, None]) * inv[sl, c, None]
                    near.append(np.minimum(t1, t2))
                    far.append(np.maximum(t1, t2))
                tn = np.maximum(np.maximum(near[0], near[1]), near[2])
                tf = np.minimum(np.minimum(far[0], far[1]), far[2])
                tn = np.where((tf >= tn) & (tn > 1e-4), tn, np.inf)
                j = np.argmin(tn, 1)
                rows = np.arange(len(j))
                tj = tn[rows, j]
                better = tj < t_best[sl]
                ts, hs, ax = t_best[sl], hid[sl], axis[sl]
                ts[better] = tj[better]
                hs[better] = idx[j[better]]
                faces = np.stack([v[rows, j] for v in near], axis=1)
                ax[better] = np.argmax(faces, axis=1)[better]
                t_best[sl], hid[sl], axis[sl] = ts, hs, ax
        far = t_best > max_range
        t_best[far] = np.inf
        hid[far] = -2
        return t_best, hid, axis

    def intensity(self, pts, hid, axis, dirs, dist):
        """Procedural albedo * Lambert shading * distance fog, in [0, 1]."""
        n = len(hid)
        out = np.full(n, SKY)
        sky = hid == -2
        out[sky] = SKY - 0.12 * np.clip(dirs[sky, 2], 0, 1)
        g = hid == -1
        if np.any(g):
            x, y = pts[g, 0], pts[g, 1]
            val = 0.30 + 0.17 * vnoise(x / 0.55, y / 0.55, 3.0) + 0.10 * vnoise(x / 0.17, y / 0.17, 5.0)
            cx, cy = np.floor(x / 2.5), np.floor(y / 2.5)
            fx, fy = x / 2.5 - cx, y / 2.5 - cy
            mark = (_hash2(cx, cy, 11.0) > 0.78) & (fx > 0.2) & (fx < 0.75) & (fy > 0.35) & (fy < 0.55)
            out[g] = np.where(mark, 0.88, val)
        b = hid >= 0
        if np.any(b):
            p, ax, h = pts[b], axis[b], hid[b]
            u = np.where(ax == 0, p[:, 1], p[:, 0])
            v = np.where(ax == 2, p[:, 1], p[:, 2])
            seed = self.seed[h]
            kind = self.kind[h]
            base = 0.40 + 0.22 * vnoise(u / 0.9 + seed, v / 0.9, seed) + 0.12 * vnoise(u / 0.3, v / 0.3, seed + 7)
            wu, wv = u / 2.4 + 0.37 * seed, v / 3.1
            fu, fv = wu - np.floor(wu), wv - np.floor(wv)
            top = self.bmax[h, 2]
            win = (fu > 0.22) & (fu < 0.78) & (fv > 0.28) & (fv < 0.78) & (p[:, 2] > 1.2) & (p[:, 2] < top - 0.8) & (ax != 2)
            winval = 0.12 + 0.55 * _hash2(np.floor(wu), np.floor(wv), seed + 3)
            val = np.where((kind == KIND_BUILDING) & win, winval, base)
            val = np.where(kind == KIND_POLE, 0.55 + 0.1 * vnoise(u / 0.2, v / 0.2, seed), val)
            car = 0.15 + 0.5 * _hash2(seed, seed, 1.0) + 0.08 * vnoise(u / 0.3, v / 0.3, seed)
            val = np.where(kind == KIND_CAR, car, val)
            out[b] = val
        normal = np.zeros((n, 3))
        normal[np.arange(n), axis] = -np.sign(dirs[np.arange(n), axis])
        normal[g] = [0.0, 0.0, 1.0]
        lam = 0.55 + 0.45 * np.clip(normal @ SUN, 0, 1)
        out = np.where(sky, out, out * lam)
        fog = np.clip((np.where(np.isfinite(dist), dist, 0.0) - 40.0) / 50.0, 0, 1) * 0.85
        out = np.where(sky, out, out * (1 - fog) + SKY * fog)
        return np.clip(out, 0, 1)
