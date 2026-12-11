"""Training-only geometry associations, rebuilt between nonlinear solves."""
import logging
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

LOG = logging.getLogger(__name__)


@dataclass
class CameraObservations:
    sensor_index: int
    times: np.ndarray
    pixels: np.ndarray
    bearings: np.ndarray
    landmark_ids: np.ndarray


@dataclass
class LidarObservations:
    sensor_index: int
    times: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    centres: np.ndarray


@dataclass
class PlaneMap:
    centres: np.ndarray
    normals: np.ndarray
    thickness: np.ndarray
    voxel: float
    tree: object
    source_scans: set

    def match(self, points, gate):
        if len(self.centres) == 0:
            return np.full(len(points), -1, dtype=int)
        distance, ids = self.tree.query(points, k=min(8, len(self.centres)), workers=1)
        if distance.ndim == 1:
            distance, ids = distance[:, None], ids[:, None]
        delta = points[:, None, :] - self.centres[ids]
        signed = np.abs(np.einsum("nki,nki->nk", delta, self.normals[ids]))
        score = np.where((distance < 1.8 * self.voxel) & (signed < gate), signed, np.inf)
        chosen = np.argmin(score, axis=1)
        best = ids[np.arange(len(points)), chosen].copy()
        best[~np.isfinite(score[np.arange(len(points)), chosen])] = -1
        return best


def camera_pose(state, sensor, times):
    ext = state.extrinsics[sensor.index]
    ev = state.trajectory.evaluate(times + ext.dt)
    return ev["R"] @ ext.R, ev["p"] + ev["R"] @ ext.p


def initialise_landmarks(state, vision, setup, params):
    observations, points = [], []
    maximum = params["association"]["landmarks_per_camera"]
    for sensor in setup.cameras:
        candidates = []
        for track in vision.tracks[sensor.name]:
            times = track.times + (track.pixels[:, 1] - sensor.camera.height / 2) * sensor.line_time
            rotation, origin = camera_pose(state, sensor, times)
            rays = np.einsum("nij,nj->ni", rotation, track.bearings)
            projections = np.eye(3) - rays[:, :, None] * rays[:, None, :]
            normal = projections.sum(axis=0)
            eigenvalues = np.linalg.eigvalsh(normal)
            if eigenvalues[0] < 1e-4:
                continue
            xyz = np.linalg.solve(normal, np.einsum("nij,nj->i", projections, origin))
            ray_depth = np.einsum("ni,ni->n", xyz - origin, rays)
            if (ray_depth < 0.5).any() or np.median(ray_depth) > params["association"]["landmark_max_depth"]:
                continue
            parallax = np.degrees(np.arccos(np.clip(np.min(rays @ rays.T), -1, 1)))
            if parallax < params["association"]["landmark_min_parallax_deg"]:
                continue
            predicted = np.einsum("nji,nj->ni", rotation, xyz - origin)
            pixels, _ = sensor.camera.project(predicted)
            error = np.linalg.norm(pixels - track.pixels, axis=1)
            good = error < params["association"]["landmark_max_reproj_px"]
            if good.sum() < params["data"]["min_track_keyframes"]:
                continue
            candidates.append((float(parallax * np.sqrt(good.sum())), track, times, good, xyz))
        candidates.sort(key=lambda v: v[0], reverse=True)
        candidates = candidates[:maximum]
        ids, times, pixels, bearings = [], [], [], []
        for _, track, stamp, good, xyz in candidates:
            ident = len(points)
            points.append(xyz)
            ids.extend([ident] * int(good.sum()))
            times.extend(stamp[good])
            pixels.extend(track.pixels[good])
            bearings.extend(track.bearings[good])
        observations.append(CameraObservations(sensor.index, np.array(times), np.array(pixels).reshape(-1, 2),
                                               np.array(bearings).reshape(-1, 3), np.array(ids, dtype=int)))
        LOG.info("S3 %s: %d triangulated landmarks, %d bearing/pixel observations",
                 sensor.name, len(candidates), len(ids))
    state.landmarks = np.array(points).reshape(-1, 3)
    return observations


def scan_world(scan, state, index, keep=None):
    keep = np.arange(len(scan.xyz)) if keep is None else keep
    ext = state.extrinsics[index]
    ev = state.trajectory.evaluate(scan.point_times[keep] + ext.dt)
    if not ev["valid"].all():
        raise ValueError("LiDAR point times exceed spline coverage")
    body = scan.xyz[keep] @ ext.R.T + ext.p
    return np.einsum("nij,nj->ni", ev["R"], body) + ev["p"]


def build_plane_map(state, lidar, setup, params):
    all_points, scan_identifiers, source_scans = [], [], set()
    number = 0
    for sensor in setup.lidars:
        scans = lidar.training[sensor.name]
        for k in range(0, len(scans), 7):
            scan = scans[k]
            keep = np.linspace(0, len(scan.xyz) - 1, min(len(scan.xyz), 1200), dtype=int)
            world = scan_world(scan, state, sensor.index, keep)
            all_points.append(world)
            scan_identifiers.extend([number] * len(world))
            source_scans.add((sensor.index, k))
            number += 1
    if not all_points:
        raise ValueError("No training clouds available for the plane map")
    points = np.vstack(all_points)
    voxel = params["association"]["plane_voxel"]
    _, inv = np.unique(np.floor(points / voxel).astype(np.int64), axis=0, return_inverse=True)
    count = np.bincount(inv)
    n = len(count)
    means = np.stack([np.bincount(inv, weights=points[:, j], minlength=n) for j in range(3)], axis=1) / count[:, None]
    covariance = np.empty((n, 3, 3))
    for a in range(3):
        for b in range(3):
            covariance[:, a, b] = np.bincount(inv, weights=points[:, a] * points[:, b], minlength=n) / count - means[:, a] * means[:, b]
    eigen, vectors = np.linalg.eigh(covariance)
    provenance = np.unique(np.stack([inv, scan_identifiers], axis=1), axis=0)
    independent_scans = np.bincount(provenance[:, 0], minlength=n)
    ratio = params["association"]["plane_max_thickness_ratio"]
    good = ((count >= params["association"]["plane_min_points"]) & (independent_scans >= 3) &
            (eigen[:, 1] > 0.005) & (eigen[:, 0] < ratio ** 2 * eigen[:, 1]))
    centres, normal = means[good], vectors[good, :, 0]
    if len(centres) < 20:
        raise ValueError("Too few stable multi-scan plane cells; initial geometry or scene is degenerate")
    LOG.info("S3 map: %d planar cells from %d disjoint map scans", len(centres), number)
    return PlaneMap(centres, normal, np.sqrt(np.maximum(eigen[good, 0], 0.0)), voxel,
                    cKDTree(centres), source_scans)


def associate_lidar(state, lidar, setup, params, plane_map):
    observations = []
    limit = params["association"]["lidar_points_per_scan"]
    for sensor in setup.lidars:
        times, points, planes = [], [], []
        for k, scan in enumerate(lidar.training[sensor.name]):
            # Map construction and residual points are disjoint.
            if (sensor.index, k) in plane_map.source_scans:
                continue
            keep = np.linspace(0, len(scan.xyz) - 1, min(len(scan.xyz), limit * 3), dtype=int)
            world = scan_world(scan, state, sensor.index, keep)
            matches = plane_map.match(world, params["association"]["plane_gate"])
            good = np.flatnonzero(matches >= 0)
            if len(good) > limit:
                good = good[np.linspace(0, len(good) - 1, limit, dtype=int)]
            times.extend(scan.point_times[keep[good]])
            points.extend(scan.xyz[keep[good]])
            planes.extend(matches[good])
        planes = np.array(planes, dtype=int)
        observations.append(LidarObservations(sensor.index, np.array(times), np.array(points).reshape(-1, 3),
                                              plane_map.normals[planes], plane_map.centres[planes]))
        LOG.info("S3 %s: %d disjoint fitting point/plane observations", sensor.name, len(times))
    return observations
