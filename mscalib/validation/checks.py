"""Held-out raw-observation checks; no truth is consumed by calibration/validation."""
import logging
from itertools import combinations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..backend.associations import camera_pose, scan_world
from ..frontend.lidar import normals
from ..frontend.vision import extract_camera_tracks
from ..geometry import so3

LOG = logging.getLogger(__name__)


def statistics(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(status="no_data", count=0, rmse=None, median=None, p95=None)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite validation measurements")
    return dict(status="measured", count=len(values), rmse=float(np.sqrt(np.mean(values ** 2))),
                median=float(np.median(values)), p95=float(np.percentile(values, 95)))


def validate_gnss(state, data, quality):
    keep = quality["gnss_test"]
    times = data.gnss_t[keep] + state.gnss_dt
    ev = state.trajectory.evaluate(times)
    residual = ev["p"] + ev["R"] @ state.lever - data.gnss_p[keep]
    return dict(position_m=statistics(np.linalg.norm(residual, axis=1)),
                axis_rmse_m=np.sqrt(np.mean(residual ** 2, axis=0)).tolist(),
                holdout_time_s=times.tolist(), residual_m=residual.tolist(),
                note="Every fifth RTK epoch and matching velocity withheld; not an independent route/scene test")


def triangulate_validation_track(track, sensor, state):
    split = max(2, len(track.times) // 2)
    if len(track.times) <= split:
        return None
    t = track.times + sensor.line_time * (track.pixels[:, 1] - sensor.camera.height / 2)
    rotation, origin = camera_pose(state, sensor, t)
    directions = np.einsum("nij,nj->ni", rotation, track.bearings)
    proj = np.eye(3) - directions[:split, :, None] * directions[:split, None, :]
    normal = proj.sum(axis=0)
    if np.linalg.eigvalsh(normal)[0] < 1e-4:
        return None
    xyz = np.linalg.solve(normal, np.einsum("nij,nj->i", proj, origin[:split]))
    ray_depth = np.einsum("ni,ni->n", xyz - origin, directions)
    if (ray_depth[:split] < 0.5).any() or (ray_depth[split:] < 0.2).any():
        return None
    camera = np.einsum("nji,nj->ni", rotation, xyz - origin)
    if (camera[:split, 2] < 0.2).any() and not sensor.camera.is_fisheye:
        return None
    if np.linalg.norm(xyz - origin[0]) > 100:
        return None
    pixels, valid = sensor.camera.project(camera[split:])
    if not valid.any():
        return None
    error = np.linalg.norm(pixels[valid] - track.pixels[split:][valid], axis=1)
    return xyz, error


def validate_cameras(state, data, setup, vision, plane_map, params):
    camera_checks, cross = {}, {}
    for sensor in setup.cameras:
        frames = vision.validation_frames[sensor.name]
        if len(frames) < 5:
            camera_checks[sensor.name] = dict(status="insufficient_heldout_images")
            continue
        tracks, _, _, _ = extract_camera_tracks(frames, sensor, params, training_fraction=1.0)
        errors, xyz = [], []
        for track in sorted(tracks, key=lambda v: len(v.times), reverse=True)[:150]:
            result = triangulate_validation_track(track, sensor, state)
            if result is not None:
                xyz.append(result[0])
                errors.extend(result[1])
        check = statistics(errors)
        check.update(triangulated_tracks=len(xyz), candidate_tracks=min(len(tracks), 150),
                     rejected_depth_or_parallax_tracks=min(len(tracks), 150) - len(xyz),
                     note="New final-block tracks; first half determines depth, remaining pixels are predictions")
        camera_checks[sensor.name] = check
        if xyz:
            points = np.array(xyz)
            ids = plane_map.match(points, gate=0.8)
            good = ids >= 0
            distances = np.abs(np.einsum("ni,ni->n", plane_map.normals[ids[good]],
                                         points[good] - plane_map.centres[ids[good]]))
            cross[sensor.name] = dict(landmark_to_plane_m=statistics(distances),
                                      matched_fraction=float(good.mean()), candidates=len(points),
                                      association_gate_m=0.8,
                                      note="Association-conditioned cross-modal diagnostic; not a ground-truth pose error")
        else:
            cross[sensor.name] = dict(status="no_triangulated_validation_tracks")
        LOG.info("S6 %s held-out reprojection: %s", sensor.name, check)
    return camera_checks, cross


def validate_lidar_maps(state, lidar, setup, plane_map):
    output = {}
    for sensor in setup.lidars:
        residual, candidates, matched = [], 0, 0
        for scan in lidar.heldout[sensor.name]:
            keep = np.linspace(0, len(scan.xyz) - 1, min(len(scan.xyz), 500), dtype=int)
            world = scan_world(scan, state, sensor.index, keep)
            ids = plane_map.match(world, gate=0.5)
            good = ids >= 0
            residual.extend(np.einsum("ni,ni->n", plane_map.normals[ids[good]],
                                      world[good] - plane_map.centres[ids[good]]))
            candidates += len(world)
            matched += good.sum()
        check = statistics(np.abs(residual))
        check.update(unit="m", matched_fraction=float(matched / max(candidates, 1)),
                     association_gate_m=0.5, heldout_scans=len(lidar.heldout[sensor.name]))
        output[sensor.name] = check
        LOG.info("S6 %s held-out map point-plane RMS %.4f m", sensor.name, check["rmse"] or 0.0)
    return output


def validate_lidar_pairs(state, lidar, setup):
    output = {}
    # Select three held-out acquisition instants for each sensor, retaining its own point times.
    clouds = {}
    for sensor in setup.lidars:
        scans = lidar.heldout[sensor.name]
        if not scans:
            continue
        selected = np.unique(np.linspace(0, len(scans) - 1, min(3, len(scans)), dtype=int))
        clouds[sensor.name] = []
        for k in selected:
            scan = scans[k]
            keep = np.linspace(0, len(scan.xyz) - 1, min(len(scan.xyz), 2000), dtype=int)
            points = scan_world(scan, state, sensor.index, keep)
            normal, good, tree = normals(points)
            clouds[sensor.name].append((scan.time, points, normal, good, tree))
    for a, b in combinations(setup.lidars, 2):
        values = []
        for source in clouds.get(a.name, []):
            targets = clouds.get(b.name, [])
            if not targets:
                continue
            target = min(targets, key=lambda item: abs(item[0] - source[0]))
            if abs(target[0] - source[0]) > 0.2:
                continue
            distance, ids = target[4].query(source[1], workers=1)
            good = (distance < 0.7) & target[3][ids]
            values.extend(np.abs(np.einsum("ni,ni->n", target[2][ids[good]],
                                           source[1][good] - target[1][ids[good]])))
        output[a.name + "__" + b.name] = statistics(values)
    return output


def validate_camera_pairs(state, setup, vision):
    # Image-only descriptor/ransac filtering precedes evaluation against the fixed calibrated geometry.
    cache, output = {}, {}
    orb = cv2.ORB_create(nfeatures=800)
    for sensor in setup.cameras:
        frames = vision.validation_frames[sensor.name]
        if not frames:
            continue
        frame = frames[len(frames) // 2]
        keys, descriptor = orb.detectAndCompute(frame.gray(), None)
        pixels = np.array([key.pt for key in keys]).reshape(-1, 2)
        cache[sensor.name] = (frame.time, pixels, descriptor)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    for a, b in combinations(setup.cameras, 2):
        name = a.name + "__" + b.name
        if a.name not in cache or b.name not in cache:
            output[name] = dict(status="no_images")
            continue
        ta, pa, da = cache[a.name]
        tb, pb, db = cache[b.name]
        if da is None or db is None or len(db) < 2:
            output[name] = dict(status="no_descriptors")
            continue
        matches = matcher.knnMatch(da, db, k=2)
        matches = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.72 * n.distance]
        if len(matches) < 15:
            output[name] = dict(status="insufficient_feature_overlap", matches=len(matches))
            continue
        rays_a, va = a.camera.unproject(pa[[m.queryIdx for m in matches]])
        rays_b, vb = b.camera.unproject(pb[[m.trainIdx for m in matches]])
        good = va & vb & (rays_a[:, 2] > 0.25) & (rays_b[:, 2] > 0.25)
        if good.sum() < 15:
            output[name] = dict(status="insufficient_front_facing_matches")
            continue
        rays_a, rays_b = rays_a[good], rays_b[good]
        ua, ub = rays_a[:, :2] / rays_a[:, 2, None], rays_b[:, :2] / rays_b[:, 2, None]
        _, inliers = cv2.findEssentialMat(ua, ub, focal=1.0, pp=(0, 0), method=cv2.RANSAC,
                                        prob=0.999, threshold=0.005)
        if inliers is None:
            output[name] = dict(status="image_geometry_ransac_failed")
            continue
        inliers = inliers.ravel().astype(bool)
        rays_a, rays_b = rays_a[inliers], rays_b[inliers]
        ra, oa = camera_pose(state, a, np.array([ta]))
        rb, ob = camera_pose(state, b, np.array([tb]))
        baseline = rb[0].T @ (oa[0] - ob[0])
        if np.linalg.norm(baseline) < 0.02:
            output[name] = dict(status="degenerate_baseline")
            continue
        essential = so3.hat(baseline) @ rb[0].T @ ra[0]
        ea = rays_a @ essential.T
        etb = rays_b @ essential
        numerator = np.abs(np.einsum("ni,ni->n", rays_b, ea))
        denominator = np.sqrt(np.sum(ea * ea, axis=1) + np.sum(etb * etb, axis=1))
        output[name] = statistics(numerator / np.maximum(denominator, 1e-12))
        output[name]["unit"] = "bearing_sampson_proxy"
    return output


def outage_diagnostic(state, data, quality):
    start = data.imu_t[0] + 0.5 * data.duration
    end = min(start + 5.0, data.imu_t[-1])
    ids = np.flatnonzero((data.imu_t >= start) & (data.imu_t <= end))
    if len(ids) < 2:
        return dict(status="insufficient_outage_samples")
    first = state.trajectory.evaluate([data.imu_t[ids[0]]])
    rotation, position, velocity = first["R"][0], first["p"][0], first["v"][0]
    positions, rotations = [position.copy()], [rotation.copy()]
    for before, after in zip(ids[:-1], ids[1:]):
        dt = data.imu_t[after] - data.imu_t[before]
        gyro = 0.5 * (data.gyro[before] + data.gyro[after]) - state.gyro_bias
        force = 0.5 * (data.accel[before] + data.accel[after]) - state.accel_bias
        middle = rotation @ so3.exp(gyro * dt / 2)
        acceleration = middle @ force + np.array([0.0, 0.0, -9.80665])
        position = position + velocity * dt + acceleration * (dt * dt / 2)
        velocity += acceleration * dt
        rotation = rotation @ so3.exp(gyro * dt)
        positions.append(position.copy())
        rotations.append(rotation.copy())
    times = data.imu_t[ids]
    position = np.array(positions) + np.array(rotations) @ state.lever
    target_t = data.gnss_t[quality["gnss_test"]] + state.gnss_dt
    target_p = data.gnss_p[quality["gnss_test"]]
    keep = (target_t >= times[0]) & (target_t <= times[-1])
    estimate = np.stack([np.interp(target_t[keep], times, position[:, c]) for c in range(3)], axis=1)
    return dict(duration_s=float(times[-1] - times[0]),
                position_error_m=statistics(np.linalg.norm(estimate - target_p[keep], axis=1)),
                note="No GNSS updates during propagation; initial state/calibration learned from this recording. "
                     "Not an independent navigation performance certification.")


def validate(state, data, setup, params, quality, vision, lidar, plane_map, posterior):
    LOG.info("S6 independent raw-observation prediction and cross-sensor diagnostics")
    cameras, cross = validate_cameras(state, data, setup, vision, plane_map, params)
    groups = {}
    for group in posterior["residual_groups"]:
        if group["prior"]:
            continue
        white = group["whitened"]
        groups[group["name"]] = dict(count=white.size,
                                     whitened_rmse=float(np.sqrt(np.mean(white ** 2))),
                                     fraction_abs_over_3_29=float(np.mean(np.abs(white) > 3.29)),
                                     note="Whitened residual diagnostic, not a strict Baarda w-test")
    return dict(gnss_imu=validate_gnss(state, data, quality),
                camera_reprojection_px=cameras, camera_lidar=cross,
                lidar_imu_map_m=validate_lidar_maps(state, lidar, setup, plane_map),
                lidar_lidar=validate_lidar_pairs(state, lidar, setup),
                camera_camera=validate_camera_pairs(state, setup, vision),
                imu_outage=outage_diagnostic(state, data, quality),
                fitting_residual_diagnostics=groups,
                scope="single-recording reference validation; no real-data precision certified")
