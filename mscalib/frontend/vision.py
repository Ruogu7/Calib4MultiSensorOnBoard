"""KLT tracks and a bearing-based essential-matrix rotation initializer."""
import logging
from dataclasses import dataclass

import cv2
import numpy as np

from ..geometry import so3

LOG = logging.getLogger(__name__)


@dataclass
class Track:
    sensor: str
    track_id: int
    times: np.ndarray
    pixels: np.ndarray
    bearings: np.ndarray


@dataclass
class VisualFrontend:
    tracks: dict
    relative_rotations: dict
    image_quality: dict
    validation_frames: dict


def extract_camera_tracks(frames, sensor, params, training_fraction=0.8):
    cv2.setNumThreads(1)
    camera = sensor.camera
    mask = camera.image_mask().astype(np.uint8) * 255
    # A fixed lens/image boundary is not a scene feature.
    mask = cv2.erode(mask, np.ones((9, 9), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if sensor.mask:
        custom = cv2.imread(sensor.mask, cv2.IMREAD_GRAYSCALE)
        if custom is None or custom.shape != mask.shape:
            raise ValueError(sensor.name + ": invalid camera mask path/size")
        mask[custom == 0] = 0
    # Do not fit to the final image block; it is held out for a new tracking pass.
    split = max(5, int(training_fraction * len(frames)))
    training = frames[:split]
    heldout = frames[split:]
    observations, current_ids = {}, np.empty(0, dtype=int)
    current = np.empty((0, 2), dtype=np.float32)
    previous = None
    previous_time = None
    next_id = 0
    pairs = []
    blur_values = []
    ambiguous_pairs = 0
    for frame in training:
        gray = frame.gray()
        blur = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        blur_values.append(blur)
        if previous is not None and len(current):
            following, ok, _ = cv2.calcOpticalFlowPyrLK(
                previous, gray, current.reshape(-1, 1, 2), None, winSize=(31, 31), maxLevel=4,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
            reverse, ok_back, _ = cv2.calcOpticalFlowPyrLK(
                gray, previous, following, None, winSize=(31, 31), maxLevel=4)
            following = following.reshape(-1, 2)
            reverse = reverse.reshape(-1, 2)
            in_bounds = ((following[:, 0] >= 2) & (following[:, 0] < gray.shape[1] - 2) &
                         (following[:, 1] >= 2) & (following[:, 1] < gray.shape[0] - 2))
            keep = (ok.ravel().astype(bool) & ok_back.ravel().astype(bool) & in_bounds &
                    (np.linalg.norm(reverse - current, axis=1) < 0.8))
            locations = following[keep].astype(int)
            if len(locations):
                good_mask = mask[locations[:, 1], locations[:, 0]] > 0
                keep[np.flatnonzero(keep)[~good_mask]] = False
            old = current[keep]
            current = following[keep]
            current_ids = current_ids[keep]
            if len(current) >= 15:
                geometric, reliable_geometry = bearing_inliers(camera, old, current)
                ambiguous_pairs += int(not reliable_geometry)
                old = old[geometric]
                current = current[geometric]
                current_ids = current_ids[geometric]
                rotation = relative_rotation(camera, old, current)
                if rotation is not None:
                    pairs.append((previous_time, frame.time, rotation))
        for ident, pixel in zip(current_ids, current):
            observations[ident].append((frame.time, pixel.copy()))
        detection_mask = mask.copy()
        for x, y in current:
            cv2.circle(detection_mask, (int(round(x)), int(round(y))),
                       params["data"]["min_feature_distance"], 0, -1)
        needed = params["data"]["max_features"] - len(current)
        if needed > 0 and blur >= params["quality"]["blur_laplacian_min"]:
            detected = cv2.goodFeaturesToTrack(
                gray, maxCorners=needed, qualityLevel=0.01,
                minDistance=params["data"]["min_feature_distance"], mask=detection_mask, blockSize=5)
            if detected is not None:
                detected = detected.reshape(-1, 2)
                # Subpixel locations reduce projection bias in the bundle adjustment.
                cv2.cornerSubPix(gray, detected, (3, 3), (-1, -1),
                                 (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01))
                identifiers = np.arange(next_id, next_id + len(detected))
                for ident, pixel in zip(identifiers, detected):
                    observations[int(ident)] = [(frame.time, pixel.copy())]
                current = np.vstack([current, detected])
                current_ids = np.concatenate([current_ids, identifiers])
                next_id += len(detected)
        previous, previous_time = gray, frame.time
    tracks = []
    interval = params["data"]["camera_keyframe_interval"]
    for ident, obs in observations.items():
        chosen, last = [], -np.inf
        for time, pixel in obs:
            if time - last >= interval - 1e-6:
                chosen.append((time, pixel))
                last = time
        if len(chosen) < params["data"]["min_track_keyframes"]:
            continue
        times = np.array([v[0] for v in chosen])
        pixels = np.array([v[1] for v in chosen])
        bearings, valid = camera.unproject(pixels)
        if not valid.all():
            continue
        tracks.append(Track(sensor.name, int(ident), times, pixels, bearings))
    LOG.info("S1 %s: %d tracks, %d relative rotations; %d images held out",
             sensor.name, len(tracks), len(pairs), len(heldout))
    if ambiguous_pairs:
        LOG.warning("S1 %s: %d ambiguous bearing pairs; KLT checks retained, not treated as geometric certification",
                    sensor.name, ambiguous_pairs)
    return tracks, pairs, dict(median_laplacian_variance=float(np.median(blur_values)),
                              training_images=len(training), low_texture_tracks=len(tracks),
                              ambiguous_geometry_pairs=ambiguous_pairs), heldout


def bearing_inliers(camera, first, second):
    """Eight-point unit-bearing RANSAC, including rays behind a fisheye's optical plane."""
    a, va = camera.unproject(first)
    b, vb = camera.unproject(second)
    valid = va & vb
    if valid.sum() < 16:
        return valid, False
    rows = np.flatnonzero(valid)
    a0, b0 = a[rows], b[rows]
    design = (b0[:, :, None] * a0[:, None, :]).reshape(-1, 9)
    threshold = 1.5 / (0.5 * (camera.fx + camera.fy))
    best = np.ones(len(rows), dtype=bool)
    best_count = 0
    rng = np.random.default_rng(31)
    for _ in range(30):
        sample = rng.choice(len(rows), 8, replace=False)
        _, singular, v = np.linalg.svd(design[sample], full_matrices=True)
        if singular[-1] < 1e-10:
            continue
        essential = v[-1].reshape(3, 3)
        u, s, vt = np.linalg.svd(essential)
        essential = u @ np.diag([0.5 * (s[0] + s[1])] * 2 + [0.0]) @ vt
        ea, eb = a0 @ essential.T, b0 @ essential
        residual = np.abs(np.einsum("ni,ni->n", b0, ea))
        denominator = np.sqrt(np.sum(ea * ea, axis=1) + np.sum(eb * eb, axis=1))
        inliers = residual / np.maximum(denominator, 1e-12) < threshold
        if inliers.sum() > best_count:
            best, best_count = inliers, int(inliers.sum())
    # A nearly stationary/planar pair can be geometrically ambiguous; KLT checks remain in effect.
    reliable = best_count >= max(12, int(0.5 * len(rows)))
    if reliable:
        valid[rows] = best
    return valid, reliable


def relative_rotation(camera, first, second):
    a, va = camera.unproject(first)
    b, vb = camera.unproject(second)
    # Central essential-matrix initialization needs front-facing non-grazing rays.
    # The final fisheye factors still support the whole >180-degree field.
    mask = va & vb & (a[:, 2] > 0.25) & (b[:, 2] > 0.25)
    if mask.sum() < 15:
        return None
    a = a[mask, :2] / a[mask, 2, None]
    b = b[mask, :2] / b[mask, 2, None]
    focal = 0.5 * (camera.fx + camera.fy)
    e, inliers = cv2.findEssentialMat(a, b, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC,
                                    prob=0.999, threshold=1.2 / focal)
    if e is None or e.shape != (3, 3):
        return None
    count, rotation, _, _ = cv2.recoverPose(e, a, b, focal=1.0, pp=(0.0, 0.0), mask=inliers)
    if count < 12 or np.linalg.norm(so3.log(rotation)) > np.radians(20):
        return None
    return rotation.T


def run_vision(data, setup, params):
    tracks, pairs, quality, heldout = {}, {}, {}, {}
    for sensor in setup.cameras:
        tracks[sensor.name], pairs[sensor.name], quality[sensor.name], heldout[sensor.name] = \
            extract_camera_tracks(data.images[sensor.name], sensor, params)
    return VisualFrontend(tracks, pairs, quality, heldout)
