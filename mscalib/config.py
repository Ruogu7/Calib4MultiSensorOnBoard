"""Configuration: sensor manifest (YAML) and algorithm parameters (YAML merged over defaults).

Extrinsic convention: T_IS maps sensor coordinates into the IMU frame,
x_I = R_IS x_S + p_IS.  Time convention: t_imu = t_sensor + dt_S.
"""
import copy
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import yaml

from .geometry import so3
from .models.camera import CameraModel
from .errors import InputError

DEFAULT_PARAMS = {
    'data': {
        'time_window': [None, None],      # crop [start, end] seconds relative to bag start
        'imu_decimation': 2,              # average consecutive IMU samples (200 Hz -> 100 Hz)
        'camera_keyframe_interval': 0.2,  # s, frames used by the adjustment
        'max_features': 80,               # KLT features per frame
        'min_feature_distance': 18,       # px
        'min_track_keyframes': 4,
        'lidar_voxel': 0.4,               # m, per-scan voxel down-sampling
        'lidar_keyframe_interval': 0.2,   # s, scans used by the adjustment (others held out)
    },
    'quality': {
        'max_gap_factor': 3.0,            # gap > factor * nominal period => flagged
        'rtk_fixed_status': [2],          # NavSatStatus values treated as RTK fixed
        'rtk_float_status': [1],
        'float_inflation': 10.0,          # covariance inflation (kappa) for float solutions
        'min_rtk_fixed_ratio': 0.6,
        'blur_laplacian_min': 30.0,
        'excitation_window': 5.0,         # s
        'min_rotation_excitation': 1.0e-4,  # (rad/s)^2, smallest eigenvalue of M_omega
        'static_gyro_max': 0.02,          # rad/s
        'static_acc_std_max': 0.08,       # m/s^2
    },
    'spline': {'knot_interval': 0.1, 'margin': 0.25},
    'init': {
        'time_offset_search': 0.15,       # s, half width around prior
        'lidar_icp_max_iter': 15,
        'accept_handeye_median_deg': 0.5,
        'accept_prior_sigma_factor': 3.0,
        'kinematic_prefit_iterations': 12,
    },
    'noise': {
        'pixel_sigma': 0.8,               # px (pinhole) / converted to rad for fisheye
        'lidar_sigma': 0.03,              # m, point-to-plane
        'camera_lidar_sigma': 0.06,       # m, visual landmark to LiDAR plane
        'imu_model_inflation': 2.0,       # spline cannot follow vibration exactly
        'gnss_sigma_floor_h': 0.01,
        'gnss_sigma_floor_v': 0.015,
    },
    'association': {
        'plane_voxel': 1.0,
        'plane_min_points': 12,
        'plane_max_thickness_ratio': 0.1224744871391589,   # sqrt(l3/l2), squared ratio ~0.015
        'plane_gate': 0.4,
        'lidar_points_per_scan': 120,
        'landmark_max_reproj_px': 6.0,
        'landmark_min_parallax_deg': 1.0,
        'landmark_max_depth': 70.0,
        'landmarks_per_camera': 200,
        'camera_lidar_gate': 0.25,
    },
    'robust': {
        'camera': ['huber', 2.45],        # sqrt(chi2_{2,0.95})
        'lidar': ['cauchy', 2.0],
        'gnss': ['huber', 2.80],          # sqrt(chi2_{3,0.95})
        'camera_lidar': ['huber', 1.96],
        'imu': ['none', 0.0],
    },
    'solver': {
        'stages': [
            {'name': 'A_rotation_time', 'free': ['ext_rot', 'ext_dt', 'landmarks', 'planes'], 'outer': 2, 'lm': 6},
            {'name': 'B_translation', 'free': ['ext_rot', 'ext_dt', 'ext_pos', 'gnss', 'landmarks', 'planes'], 'outer': 2, 'lm': 6},
            {'name': 'C_joint', 'free': ['all'], 'outer': 3, 'lm': 8},
            {'name': 'D_vce_final', 'free': ['all'], 'outer': 1, 'lm': 8, 'vce': True},
        ],
        'convergence_rot_deg': 0.01,
        'convergence_pos_m': 0.001,
        'convergence_dt_s': 0.0001,
        'initial_lambda': 1e-3,
        'vce_probes': 12,
        'vce_min_redundancy': 50,
        'vce_clamp': [0.25, 4.0],
    },
    'nhc': {'enabled': False},
    'validation': {
        'gnss_holdout_every': 5,          # every n-th GNSS epoch is withheld from the adjustment
        'targets': {'rot_deg': 0.1, 'pos_m': 0.02, 'dt_s': 0.001, 'lever_m': 0.03},
        'w_test_threshold': 3.29,
        # Example acceptance limits of the Word validation report (RMSE is the judged statistic).
        'report_thresholds': {
            'gnss_holdout_rmse_m': 0.03,
            'camera_holdout_rmse_px': 1.0,
            'camera_lidar_rmse_m': 0.03,
            'lidar_imu_rmse_m': 0.03,
            'lidar_lidar_rmse_m': 0.03,
            'residual_whitened_rms_flag': 1.5,
            'residual_outlier_fraction_flag': 0.01,
        },
    },
    'output': {'write_figures': True, 'write_word_report': True},
}


def _merge(base, over, path=''):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if k not in base:
            raise InputError('Unknown algorithm parameter: ' + path + str(k))
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v, path + str(k) + '.')
        else:
            out[k] = v
    return out


def load_params(path=None):
    value = {}
    if path is not None:
        with open(path, 'r', encoding='utf-8') as f:
            try:
                value = yaml.safe_load(f) or {}
            except yaml.YAMLError as exc:
                raise InputError('Invalid parameter YAML: ' + str(exc)) from exc
    if not isinstance(value, dict):
        raise InputError('Parameter YAML must contain a mapping')
    params = _merge(DEFAULT_PARAMS, value)
    positive = [('data', 'imu_decimation'), ('data', 'max_features'), ('data', 'min_track_keyframes'),
                ('data', 'lidar_voxel'), ('data', 'camera_keyframe_interval'),
                ('data', 'lidar_keyframe_interval'), ('spline', 'knot_interval'),
                ('spline', 'margin'), ('init', 'time_offset_search'), ('init', 'kinematic_prefit_iterations'),
                ('noise', 'pixel_sigma'), ('noise', 'lidar_sigma'), ('noise', 'camera_lidar_sigma'),
                ('noise', 'imu_model_inflation'), ('validation', 'gnss_holdout_every'),
                ('solver', 'vce_probes')]
    for category, key in positive:
        v = params[category][key]
        if not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0:
            raise InputError(f'{category}.{key} must be finite and positive')
    for category, key in [('data', 'imu_decimation'), ('data', 'max_features'), ('data', 'min_track_keyframes'),
                          ('init', 'kinematic_prefit_iterations'), ('validation', 'gnss_holdout_every'),
                          ('solver', 'vce_probes')]:
        if not isinstance(params[category][key], int):
            raise InputError(f'{category}.{key} must be an integer')
    if params['validation']['gnss_holdout_every'] < 2:
        raise InputError('gnss_holdout_every must be at least 2')
    limits = list(params['validation']['report_thresholds'].values()) + list(params['validation']['targets'].values())
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) and v > 0
               for v in limits):
        raise InputError('validation.report_thresholds and validation.targets must be finite and positive')
    if params['validation']['report_thresholds']['residual_outlier_fraction_flag'] > 1:
        raise InputError('validation.report_thresholds.residual_outlier_fraction_flag must not exceed 1')
    if not all(isinstance(params['output'][k], bool) for k in ('write_figures', 'write_word_report')):
        raise InputError('output.write_figures and output.write_word_report must be true or false')
    for name, loss in params['robust'].items():
        if len(loss) != 2 or loss[0] not in ('none', 'huber', 'cauchy') or \
                (loss[0] != 'none' and (not np.isfinite(loss[1]) or loss[1] <= 0)):
            raise InputError('Invalid robust loss configuration: ' + name)
    stages = params['solver']['stages']
    if not stages or stages[-1].get('free') != ['all']:
        raise InputError('The final solver stage must release [all]')
    allowed = {'all', 'ext_rot', 'ext_pos', 'ext_dt', 'gnss', 'landmarks', 'planes', 'bias', 'trajectory'}
    for stage in stages:
        if not set(stage).issubset({'name', 'free', 'outer', 'lm', 'vce'}) or not set(stage['free']) <= allowed:
            raise InputError('Unknown solver stage field or parameter block')
        if not isinstance(stage['lm'], int) or stage['lm'] < 1 or not isinstance(stage['outer'], int) or stage['outer'] < 1:
            raise InputError('Solver stage outer/lm counts must be positive integers')
    return params


def pose_from_spec(spec, r_vi, p_vi):
    """Convert a mounting spec into (R_IS, p_IS).

    spec keys: frame (vehicle|imu), xyz, ypr_deg (yaw, pitch, roll; R = Rz Ry Rx) or quat_wxyz,
    optical (bool) - camera optical frame (x right, y down, z forward) attached to the body.
    """
    if spec.get('frame', 'imu') not in ('vehicle', 'imu'):
        raise InputError('Mounting prior frame must be vehicle or imu')
    if 'quat_wxyz' in spec:
        rot = so3.quat_to_rot(np.array(spec['quat_wxyz'], float))
    else:
        y, p, r = np.radians(np.array(spec.get('ypr_deg', [0.0, 0.0, 0.0]), float))
        rot = so3.from_ypr(y, p, r)
    if spec.get('optical', False):
        rot = rot @ so3.R_BODY_OPTICAL
    pos = np.array(spec.get('xyz', [0.0, 0.0, 0.0]), float)
    if spec.get('frame', 'imu') == 'vehicle':
        rot = r_vi.T @ rot
        pos = r_vi.T @ (pos - p_vi)
    return rot, pos


@dataclass
class SensorConfig:
    name: str
    kind: str                      # 'camera' | 'lidar'
    topic: str
    index: int
    prior_R: np.ndarray
    prior_p: np.ndarray
    prior_dt: float
    sigma_rot: float               # rad
    sigma_pos: float               # m
    sigma_dt: float                # s
    camera: Optional[CameraModel] = None
    line_time: float = 0.0         # rolling shutter, s per row (0 = global shutter)
    lidar: dict = field(default_factory=dict)
    mask: Optional[str] = None


@dataclass
class ImuConfig:
    topic: str
    rate: float
    gyro_noise: float
    acc_noise: float
    gyro_rw: float
    acc_rw: float
    r_vi: np.ndarray
    p_vi: np.ndarray


@dataclass
class GnssConfig:
    topic_fix: str
    topic_vel: Optional[str]
    antenna: str
    lever_prior: np.ndarray
    lever_sigma: float
    dt_prior: float
    dt_sigma: float


@dataclass
class Setup:
    imu: ImuConfig
    gnss: GnssConfig
    sensors: list
    raw: dict

    @property
    def cameras(self):
        return [s for s in self.sensors if s.kind == 'camera']

    @property
    def lidars(self):
        return [s for s in self.sensors if s.kind == 'lidar']

    def by_name(self, name):
        for s in self.sensors:
            if s.name == name:
                return s
        raise KeyError(name)


def load_setup(path):
    with open(path, 'r', encoding='utf-8') as f:
        try:
            raw = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise InputError('Invalid sensor YAML: ' + str(exc)) from exc
    if not isinstance(raw, dict) or not {'imu', 'gnss', 'cameras', 'lidars'} <= set(raw):
        raise InputError('Sensor YAML needs imu, gnss, cameras and lidars entries')
    veh = raw.get('vehicle', {}).get('imu_mount', {'xyz': [0, 0, 0], 'ypr_deg': [0, 0, 0]})
    r_vi = so3.from_ypr(*np.radians(veh.get('ypr_deg', [0, 0, 0])))
    p_vi = np.array(veh.get('xyz', [0, 0, 0]), float)
    im = raw['imu']
    imu = ImuConfig(im['topic'], float(im.get('rate_hz', 200.0)), float(im['gyro_noise_density']),
                    float(im['accel_noise_density']), float(im['gyro_random_walk']),
                    float(im['accel_random_walk']), r_vi, p_vi)
    g = raw['gnss']
    lever = np.array(g['lever_arm_prior']['xyz'], float)
    if g['lever_arm_prior'].get('frame', 'imu') == 'vehicle':
        lever = r_vi.T @ (lever - p_vi)
    gnss = GnssConfig(g['topic_fix'], g.get('topic_vel'), g.get('antenna', 'single'), lever,
                      float(g.get('lever_arm_sigma', 0.05)), float(g.get('time_offset_prior', 0.0)),
                      float(g.get('time_offset_sigma', 0.05)))
    ps = raw.get('prior_sigma', {})
    sensors = []
    for kind, key in (('camera', 'cameras'), ('lidar', 'lidars')):
        for spec in raw.get(key, []):
            rot, pos = pose_from_spec(spec['prior'], r_vi, p_vi)
            cam = None
            if kind == 'camera':
                cam = CameraModel(spec['name'], spec['model'], spec['resolution'][0], spec['resolution'][1],
                                  spec['intrinsics'], spec.get('distortion', []), spec.get('max_fov_deg'))
            sensors.append(SensorConfig(
                name=spec['name'], kind=kind, topic=spec['topic'], index=len(sensors),
                prior_R=rot, prior_p=pos, prior_dt=float(spec['prior'].get('dt', 0.0)),
                sigma_rot=np.radians(float(spec.get('sigma_rot_deg', ps.get('rotation_deg', 2.0)))),
                sigma_pos=float(spec.get('sigma_pos_m', ps.get('translation_m', 0.05))),
                sigma_dt=float(spec.get('sigma_dt_s', ps.get('time_offset_s', 0.05))),
                camera=cam, line_time=float(spec.get('rolling_shutter_line_time', 0.0)),
                lidar=spec.get('lidar', {}), mask=spec.get('mask')))
    topics = [imu.topic, gnss.topic_fix] + ([gnss.topic_vel] if gnss.topic_vel else []) + [s.topic for s in sensors]
    if len(set(topics)) != len(topics) or len({s.name for s in sensors}) != len(sensors):
        raise InputError('Sensor names and configured topics must be unique')
    if not sensors:
        raise InputError('No external sensors configured')
    for s in sensors:
        if not np.isfinite(s.prior_R).all() or not np.allclose(s.prior_R.T @ s.prior_R, np.eye(3), atol=1e-8) or \
                not np.isfinite(s.prior_p).all() or not np.isfinite(s.prior_dt):
            raise InputError(s.name + ': invalid mounting prior')
        if not np.isfinite([s.sigma_rot, s.sigma_pos, s.sigma_dt]).all() or min(s.sigma_rot, s.sigma_pos, s.sigma_dt) <= 0:
            raise InputError(s.name + ': prior standard deviations must be positive')
        if s.mask:
            from pathlib import Path
            s.mask = str((Path(path).parent / s.mask).resolve())
    noises = [imu.rate, imu.gyro_noise, imu.acc_noise, imu.gyro_rw, imu.acc_rw, gnss.lever_sigma, gnss.dt_sigma]
    if not np.isfinite(noises).all() or min(noises) <= 0:
        raise InputError('IMU noise/rate and GNSS prior standard deviations must be positive')
    return Setup(imu, gnss, sensors, raw)
