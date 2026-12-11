import logging
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..geometry import so3
from ..io.dataset import Scan
from ..preprocess.quality import voxel_indices

LOG = logging.getLogger(__name__)


@dataclass
class LidarFrontend:
    training: dict
    heldout: dict


def downsample_scan(scan, voxel):
    keep = voxel_indices(scan.xyz, voxel)
    return Scan(scan.time, scan.xyz[keep], scan.point_times[keep], scan.intensity[keep], scan.frame_id)


def run_lidar(data, setup, params):
    training, heldout = {}, {}
    for sensor in setup.lidars:
        train, test = [], []
        last = -np.inf
        for k, scan in enumerate(data.scans[sensor.name]):
            reduced = downsample_scan(scan, params["data"]["lidar_voxel"])
            if k % 5 == 0:
                test.append(reduced)
            elif scan.time - last >= params["data"]["lidar_keyframe_interval"] - 1e-6:
                train.append(reduced)
                last = scan.time
        training[sensor.name], heldout[sensor.name] = train, test
        LOG.info("S1 %s: %d fitting scans, %d held-out scans", sensor.name, len(train), len(test))
    return LidarFrontend(training, heldout)


def deskew(scan, trajectory, rotation, translation, offset, max_points=2500):
    index = np.linspace(0, len(scan.xyz) - 1, min(len(scan.xyz), max_points), dtype=int)
    times = scan.point_times[index] + offset
    ev = trajectory.evaluate(times)
    if not ev["valid"].all():
        raise ValueError("Scan deskew time is outside the spline support")
    body = scan.xyz[index] @ rotation.T + translation
    world = np.einsum("nij,nj->ni", ev["R"], body) + ev["p"]
    middle = float(np.mean(times))
    pose = trajectory.evaluate([middle])
    r_ws = pose["R"][0] @ rotation
    p_ws = pose["p"][0] + pose["R"][0] @ translation
    return (world - p_ws) @ r_ws, middle


def normals(points, k=12):
    tree = cKDTree(points)
    _, nearest = tree.query(points, k=min(k, len(points)), workers=1)
    neighbours = points[nearest]
    centres = neighbours.mean(axis=1)
    d = neighbours - centres[:, None, :]
    covariance = np.einsum("nki,nkj->nij", d, d) / neighbours.shape[1]
    eigen, vectors = np.linalg.eigh(covariance)
    good = (eigen[:, 1] > 1e-5) & (eigen[:, 0] < 0.05 * eigen[:, 1])
    return vectors[:, :, 0], good, tree


def icp_relative(source, target, initial_rotation, initial_translation, iterations=12):
    """Map the current scan into a preceding scan, starting from inertial/CAD motion."""
    n, planar, tree = normals(target)
    rotation, translation = initial_rotation.copy(), initial_translation.copy()
    singular_values = np.zeros(6)
    error = np.inf
    for _ in range(iterations):
        mapped = source @ rotation.T + translation
        distances, ids = tree.query(mapped, workers=1)
        good = (distances < 0.8) & planar[ids]
        if good.sum() < 30:
            return None
        p, n0 = mapped[good], n[ids[good]]
        residual = np.einsum("ni,ni->n", n0, p - target[ids[good]])
        weight = np.minimum(1.0, 0.10 / np.maximum(np.abs(residual), 1e-12))
        jacobian = np.concatenate([np.cross(p, n0), n0], axis=1)
        matrix = jacobian * np.sqrt(weight)[:, None]
        delta, _, _, singular_values = np.linalg.lstsq(matrix, -residual * np.sqrt(weight), rcond=1e-5)
        dr = so3.exp(delta[:3])
        rotation = dr @ rotation
        translation = dr @ translation + delta[3:]
        error = float(np.sqrt(np.mean(residual ** 2)))
        if np.linalg.norm(delta) < 1e-5:
            break
    return rotation, translation, error, singular_values
