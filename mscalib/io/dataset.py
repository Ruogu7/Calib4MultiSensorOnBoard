from dataclasses import dataclass, field

import cv2
import numpy as np

from ..errors import InputError


@dataclass
class ImageFrame:
    time: float
    data: np.ndarray
    compressed: bool
    frame_id: str

    def gray(self):
        if self.compressed:
            image = cv2.imdecode(self.data, cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise InputError("Cannot decode a compressed camera image")
            return image
        return self.data


@dataclass
class Scan:
    time: float
    xyz: np.ndarray
    point_times: np.ndarray
    intensity: np.ndarray
    frame_id: str


@dataclass
class Dataset:
    epoch_ns: int
    imu_t: np.ndarray
    gyro: np.ndarray
    accel: np.ndarray
    gnss_t: np.ndarray
    gnss_p: np.ndarray
    gnss_cov: np.ndarray
    gnss_status: np.ndarray
    vel_t: np.ndarray
    gnss_vel: np.ndarray
    vel_cov: np.ndarray
    enu_origin: tuple
    images: dict = field(default_factory=dict)
    scans: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)

    @property
    def duration(self):
        return float(self.imu_t[-1] - self.imu_t[0])
