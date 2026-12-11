from types import SimpleNamespace

import numpy as np
import pytest

from mscalib.errors import InputError
from mscalib.io.bag import decode_image, decode_points, stamp_ns
from mscalib.frontend.lidar import run_lidar
from mscalib.config import load_params
from mscalib.io.dataset import Scan


def message_points(big_endian=False, row_padding=0):
    dtype = np.dtype([("x", ">f4" if big_endian else "<f4"), ("y", ">f4" if big_endian else "<f4"),
                      ("z", ">f4" if big_endian else "<f4"), ("t", ">f4" if big_endian else "<f4")])
    p = np.zeros((2, 2), dtype=dtype)
    p["x"] = [[2, 3], [4, 5]]
    p["t"] = [[0, 0.01], [0.02, 0.03]]
    data = b"".join(p[row].tobytes() + b"\x00" * row_padding for row in range(2))
    fields = [SimpleNamespace(name=name, offset=k * 4, datatype=7, count=1)
              for k, name in enumerate(("x", "y", "z", "t"))]
    return SimpleNamespace(fields=fields, is_bigendian=big_endian, point_step=16,
                           row_step=32 + row_padding, height=2, width=2,
                           data=np.frombuffer(data, dtype=np.uint8), header=SimpleNamespace(frame_id="lidar"))


def test_pointcloud_padding_endian_and_times():
    for endian in (False, True):
        m = message_points(endian, 8)
        scan = decode_points(m, dict(time_field="t"), 1.0, 1_000_000_000)
        assert np.allclose(scan.xyz[:, 0], [2, 3, 4, 5])
        assert np.allclose(scan.point_times, [1, 1.01, 1.02, 1.03])


def test_missing_point_time_fails_explicitly():
    with pytest.raises(InputError, match="point time"):
        decode_points(message_points(), dict(time_field="unknown"), 0, 0)


def test_invalid_zero_stamp_is_not_replaced_by_record_time():
    header = SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0))
    with pytest.raises(InputError, match="zero"):
        stamp_ns(SimpleNamespace(header=header))


def test_raw_image_row_padding():
    m = SimpleNamespace(__msgtype__="sensor_msgs/msg/Image", encoding="mono8", height=2, width=2,
                        step=3, data=np.array([1, 2, 0, 3, 4, 0], dtype=np.uint8),
                        header=SimpleNamespace(frame_id="camera"))
    assert np.array_equal(decode_image(m, 0).gray(), [[1, 2], [3, 4]])


def test_epoch_quantization_does_not_drop_every_other_5hz_scan():
    epoch = 1_767_225_600.0
    scans = []
    for k in range(15):
        t = (epoch + 0.2 * k) - epoch
        xyz = np.array([[2.0, 0, 0], [3.0, 0, 0]])
        scans.append(Scan(t, xyz, np.array([t, t + 0.01]), np.zeros(2), "lidar"))
    data = SimpleNamespace(scans={"lidar": scans})
    setup = SimpleNamespace(lidars=[SimpleNamespace(name="lidar")])
    result = run_lidar(data, setup, load_params())
    assert len(result.training["lidar"]) == 12
    assert len(result.heldout["lidar"]) == 3
