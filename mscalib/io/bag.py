"""Header-time ROS1/ROS2 reader; no ROS installation or truth file is required."""
import logging
from pathlib import Path

import cv2
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

from ..errors import InputError
from ..geometry.geodesy import LocalENU
from .dataset import Dataset, ImageFrame, Scan

LOG = logging.getLogger(__name__)
FIELD_TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def stamp_ns(message):
    if not hasattr(message, "header"):
        raise InputError("Configured message lacks a Header acquisition timestamp")
    stamp = message.header.stamp
    value = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
    if value <= 0 or not 0 <= int(stamp.nanosec) < 1_000_000_000:
        raise InputError("Invalid or zero header timestamp; record time is not a safe replacement")
    return value


def _covariance(values, size, label):
    a = np.asarray(values, dtype=float).reshape(size, size)
    if not np.all(np.isfinite(a)) or not np.allclose(a, a.T, atol=1e-10):
        raise InputError(label + ": covariance must be finite and symmetric")
    if np.linalg.eigvalsh(a).min() <= 0:
        raise InputError(label + ": positive measurement covariance is required")
    return a


def decode_points(message, spec, stamp_time, epoch_ns):
    names, formats, offsets = [], [], []
    endian = ">" if message.is_bigendian else "<"
    for f in message.fields:
        if f.datatype not in FIELD_TYPES or f.count < 1:
            raise InputError(f"Unsupported PointCloud2 field {f.name}: type={f.datatype}, count={f.count}")
        if f.name in names:
            raise InputError("Duplicate PointCloud2 field: " + f.name)
        names.append(f.name)
        base = endian + FIELD_TYPES[f.datatype]
        formats.append(base if f.count == 1 else (base, (f.count,)))
        offsets.append(f.offset)
    if not set(("x", "y", "z")).issubset(names):
        raise InputError("PointCloud2 requires x, y and z fields")
    time_field = spec.get("time_field", "t")
    if time_field not in names:
        raise InputError(f"PointCloud2 has no '{time_field}' point time; configure the correct time_field")
    if any(f.count != 1 for f in message.fields if f.name in ("x", "y", "z", time_field)):
        raise InputError("PointCloud2 coordinate and time fields must be scalar")
    dtype = np.dtype(dict(names=names, formats=formats, offsets=offsets, itemsize=message.point_step))
    if message.row_step < message.width * message.point_step:
        raise InputError("PointCloud2 row_step is smaller than its row payload")
    raw = np.ascontiguousarray(message.data, dtype=np.uint8)
    required = message.height * message.row_step
    if raw.nbytes < required:
        raise InputError("Truncated PointCloud2 payload")
    points = np.ndarray((message.height, message.width), dtype=dtype, buffer=raw,
                        strides=(message.row_step, message.point_step)).ravel()
    xyz = np.stack([points[name] for name in ("x", "y", "z")], axis=1).astype(np.float32)
    relative = np.asarray(points[time_field], dtype=np.float64)
    unit = spec.get("time_unit", "s")
    scale = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}.get(unit)
    if scale is None:
        raise InputError("LiDAR time_unit must be s, ms, us or ns")
    reference = spec.get("time_reference", "relative")
    if reference == "relative":
        relative *= scale
        if len(relative) and np.nanmax(np.abs(relative)) > spec.get("max_scan_duration", 0.5):
            raise InputError("LiDAR point offsets exceed max_scan_duration; check units/reference")
        point_times = stamp_time + relative
    elif reference == "absolute":
        # Subtract the epoch before float conversion for integer nanosecond fields.
        if unit == "ns" and points[time_field].dtype.kind in "iu":
            point_times = (points[time_field].astype(np.int64) - epoch_ns).astype(float) * 1e-9
        else:
            point_times = relative * scale - epoch_ns * 1e-9
    else:
        raise InputError("LiDAR time_reference must be relative or absolute")
    intensity = (np.asarray(points["intensity"], dtype=np.float32)
                 if "intensity" in names else np.zeros(len(xyz), dtype=np.float32))
    radius = np.linalg.norm(xyz, axis=1)
    keep = (np.isfinite(xyz).all(axis=1) & np.isfinite(point_times) &
            (radius >= spec.get("min_range", 1.0)) & (radius <= spec.get("max_range", 150.0)))
    if not np.any(keep):
        raise InputError("LiDAR scan contains no valid in-range timed points")
    return Scan(stamp_time, xyz[keep], point_times[keep], intensity[keep], message.header.frame_id)


def decode_image(message, time):
    if message.__msgtype__ == "sensor_msgs/msg/CompressedImage":
        if not any(codec in message.format.lower() for codec in ("jpeg", "jpg", "png")):
            raise InputError("Only JPEG/PNG CompressedImage is supported: " + message.format)
        return ImageFrame(time, np.array(message.data, dtype=np.uint8), True, message.header.frame_id)
    if message.__msgtype__ != "sensor_msgs/msg/Image":
        raise InputError("Camera topic must contain Image or CompressedImage")
    channels = {"mono8": 1, "8UC1": 1, "bgr8": 3, "rgb8": 3}.get(message.encoding)
    if channels is None:
        raise InputError("Unsupported raw image encoding: " + message.encoding)
    if message.step < message.width * channels or len(message.data) < message.height * message.step:
        raise InputError("Invalid raw Image step or truncated data")
    rows = np.asarray(message.data, dtype=np.uint8).reshape(message.height, message.step)
    image = rows[:, :message.width * channels].reshape(message.height, message.width, channels)
    if channels == 1:
        image = image[:, :, 0].copy()
    else:
        flag = cv2.COLOR_BGR2GRAY if message.encoding == "bgr8" else cv2.COLOR_RGB2GRAY
        image = cv2.cvtColor(image, flag)
    return ImageFrame(time, image, False, message.header.frame_id)


def read_bag(path, setup, params):
    bag_path = Path(path)
    if not bag_path.exists():
        raise InputError("Bag path does not exist: " + str(bag_path))
    sensor_topics = {s.topic: s for s in setup.sensors}
    requested = set(sensor_topics) | {setup.imu.topic, setup.gnss.topic_fix}
    if setup.gnss.topic_vel:
        requested.add(setup.gnss.topic_vel)
    images = {s.name: [] for s in setup.cameras}
    scans = {s.name: [] for s in setup.lidars}
    imu, fixes, velocities = [], [], []
    last_stamp, frames, counts = {}, {}, {}
    epoch_ns = None
    with AnyReader([bag_path], default_typestore=get_typestore(Stores.ROS1_NOETIC)) as reader:
        missing = requested - {c.topic for c in reader.connections}
        if missing:
            raise InputError("Configured topics missing from bag: " + ", ".join(sorted(missing)))
        connections = [c for c in reader.connections if c.topic in requested]
        # Read a single IMU stamp to define a stable epoch in integer nanoseconds.
        for c, _, raw in reader.messages(connections=[c for c in connections if c.topic == setup.imu.topic]):
            epoch_ns = stamp_ns(reader.deserialize(raw, c.msgtype))
            break
        if epoch_ns is None:
            raise InputError("IMU topic is empty")
        lower, upper = params["data"]["time_window"]
        for c, _, raw in reader.messages(connections=connections):
            msg = reader.deserialize(raw, c.msgtype)
            ns = stamp_ns(msg)
            if c.topic in last_stamp and ns <= last_stamp[c.topic]:
                raise InputError("Duplicate/reversed acquisition timestamps on " + c.topic)
            last_stamp[c.topic] = ns
            t = (ns - epoch_ns) * 1e-9
            if (lower is not None and t < lower) or (upper is not None and t > upper):
                continue
            frames.setdefault(c.topic, set()).add(msg.header.frame_id)
            counts[c.topic] = counts.get(c.topic, 0) + 1
            if c.topic == setup.imu.topic:
                if msg.__msgtype__ != "sensor_msgs/msg/Imu":
                    raise InputError("IMU topic requires sensor_msgs/Imu")
                w, a = msg.angular_velocity, msg.linear_acceleration
                imu.append((t, [w.x, w.y, w.z], [a.x, a.y, a.z]))
            elif c.topic == setup.gnss.topic_fix:
                if msg.__msgtype__ != "sensor_msgs/msg/NavSatFix":
                    raise InputError("GNSS position topic requires NavSatFix")
                if int(msg.status.status) < 0:
                    continue
                if not np.isfinite([msg.latitude, msg.longitude, msg.altitude]).all() or \
                        not -90 <= msg.latitude <= 90 or not -180 <= msg.longitude <= 180:
                    raise InputError("GNSS geodetic coordinates are non-finite or out of range")
                if int(msg.position_covariance_type) == 0:
                    raise InputError("GNSS position covariance is unknown")
                cov = _covariance(msg.position_covariance, 3, "GNSS position")
                fixes.append((t, msg.latitude, msg.longitude, msg.altitude, cov, int(msg.status.status)))
            elif c.topic == setup.gnss.topic_vel:
                if msg.__msgtype__ != "geometry_msgs/msg/TwistWithCovarianceStamped":
                    raise InputError("GNSS velocity topic requires TwistWithCovarianceStamped in ENU")
                if msg.header.frame_id.lower() not in ("enu", "map", "world"):
                    raise InputError("GNSS velocity must explicitly be expressed in ENU/map/world")
                v = msg.twist.twist.linear
                if not np.isfinite([v.x, v.y, v.z]).all():
                    raise InputError("GNSS velocity is non-finite")
                cov = _covariance(np.asarray(msg.twist.covariance).reshape(6, 6)[:3, :3], 3, "GNSS velocity")
                velocities.append((t, [v.x, v.y, v.z], cov))
            else:
                s = sensor_topics[c.topic]
                if s.kind == "camera":
                    image = decode_image(msg, t)
                    if not images[s.name]:
                        if image.gray().shape != (s.camera.height, s.camera.width):
                            raise InputError(s.name + ": image size does not match calibrated intrinsics")
                    images[s.name].append(image)
                else:
                    if msg.__msgtype__ != "sensor_msgs/msg/PointCloud2":
                        raise InputError("LiDAR topics require PointCloud2")
                    scans[s.name].append(decode_points(msg, s.lidar, t, epoch_ns))
        LOG.info("S0 read %d configured messages; acquisition time used throughout", sum(counts.values()))
    if len(imu) < 20 or len(fixes) < 10:
        raise InputError("Too few IMU/GNSS measurements in the selected time window")
    if any(len(v) < 5 for v in images.values()) or any(len(v) < 5 for v in scans.values()):
        raise InputError("Each configured camera and LiDAR needs at least five measurements")
    if any(len(ids) > 1 for ids in frames.values()):
        raise InputError("A configured topic changes frame_id within the recording")
    ti = np.array([v[0] for v in imu])
    gyro = np.array([v[1] for v in imu])
    accel = np.array([v[2] for v in imu])
    if not np.isfinite(gyro).all() or not np.isfinite(accel).all():
        raise InputError("IMU measurements contain non-finite values")
    enu = LocalENU(fixes[0][1], fixes[0][2], fixes[0][3])
    p = enu.to_enu(np.array([v[1] for v in fixes]), np.array([v[2] for v in fixes]),
                   np.array([v[3] for v in fixes]))
    n = len(velocities)
    return Dataset(epoch_ns, ti, gyro, accel, np.array([v[0] for v in fixes]), p,
                   np.array([v[4] for v in fixes]), np.array([v[5] for v in fixes]),
                   np.array([v[0] for v in velocities]), np.array([v[1] for v in velocities]).reshape(n, 3),
                   np.array([v[2] for v in velocities]).reshape(n, 3, 3), enu.origin, images, scans,
                   dict(message_counts=counts, frame_ids={k: sorted(v) for k, v in frames.items()}))
