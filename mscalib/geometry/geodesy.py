"""WGS-84 geodetic <-> ECEF <-> local ENU conversions."""
import numpy as np

_A = 6378137.0
_F = 1.0 / 298.257223563
_E2 = _F * (2.0 - _F)


def lla_to_ecef(lat_deg, lon_deg, alt):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    n = _A / np.sqrt(1.0 - _E2 * np.sin(lat) ** 2)
    x = (n + alt) * np.cos(lat) * np.cos(lon)
    y = (n + alt) * np.cos(lat) * np.sin(lon)
    z = (n * (1.0 - _E2) + alt) * np.sin(lat)
    return np.stack([x, y, z], -1)


def ecef_to_lla(xyz):
    xyz = np.asarray(xyz, float)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - _E2))
    for _ in range(8):
        n = _A / np.sqrt(1.0 - _E2 * np.sin(lat) ** 2)
        alt = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1.0 - _E2 * n / (n + alt)))
    n = _A / np.sqrt(1.0 - _E2 * np.sin(lat) ** 2)
    alt = p / np.cos(lat) - n
    return np.degrees(lat), np.degrees(lon), alt


def enu_rotation(lat_deg, lon_deg):
    """Rotation R_enu_ecef for the local tangent frame at (lat, lon)."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    return np.array([[-so, co, 0.0],
                     [-sl * co, -sl * so, cl],
                     [cl * co, cl * so, sl]])


class LocalENU:
    """Local ENU frame anchored at an origin given in geodetic coordinates."""

    def __init__(self, lat0, lon0, alt0):
        self.origin = (float(lat0), float(lon0), float(alt0))
        self.ecef0 = lla_to_ecef(lat0, lon0, alt0)
        self.r_enu_ecef = enu_rotation(lat0, lon0)

    def to_enu(self, lat, lon, alt):
        return (lla_to_ecef(lat, lon, alt) - self.ecef0) @ self.r_enu_ecef.T

    def to_lla(self, enu):
        return ecef_to_lla(np.asarray(enu, float) @ self.r_enu_ecef + self.ecef0)
