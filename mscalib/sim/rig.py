"""Sensor rig of the synthetic vehicle: nominal (CAD) mounting + sampled true mounting errors.

IMU + 7 pinhole cameras + 4 fisheye cameras + 6 LiDARs + single-antenna RTK GNSS.
Mounting poses are given in the vehicle frame V (x forward, y left, z up, origin rear axle on ground);
ypr_deg = (yaw, pitch, roll) with R = Rz Ry Rx, positive pitch looks downward.
"""
import numpy as np
import yaml

from ..geometry import so3

IMU_MOUNT = {'xyz': [1.20, 0.00, 0.45], 'ypr_deg': [0.6, -0.4, 0.3]}
GNSS_ANTENNA_V = [0.90, 0.00, 1.95]

_PIN = {'model': 'pinhole_radtan', 'resolution': [640, 400]}
_FISH = {'model': 'kannala_brandt', 'resolution': [640, 640], 'intrinsics': [180.0, 180.0, 320.0, 320.0],
         'distortion': [0.02, -0.004, 0.0008, -0.0001], 'max_fov_deg': 190.0}
_WIDE = {'intrinsics': [380.0, 380.0, 320.0, 200.0], 'distortion': [-0.26, 0.07, 0.0004, -0.0003]}

CAMERAS = [
    dict(_PIN, name='cam_front_narrow', intrinsics=[1000.0, 1000.0, 320.0, 200.0],
         distortion=[-0.08, 0.05, 0.0002, -0.0002], xyz=[2.30, 0.00, 1.55], ypr=[0.0, 2.0, 0.0]),
    dict(_PIN, **_WIDE, name='cam_front_wide', xyz=[2.30, 0.15, 1.55], ypr=[0.0, 5.0, 0.0]),
    dict(_PIN, **_WIDE, name='cam_front_left', xyz=[2.00, 0.85, 1.50], ypr=[55.0, 5.0, 0.0]),
    dict(_PIN, **_WIDE, name='cam_front_right', xyz=[2.00, -0.85, 1.50], ypr=[-55.0, 5.0, 0.0]),
    dict(_PIN, name='cam_rear', intrinsics=[420.0, 420.0, 320.0, 200.0], distortion=[-0.22, 0.05, 0.0, 0.0],
         xyz=[-0.90, 0.00, 1.45], ypr=[180.0, 8.0, 0.0]),
    dict(_PIN, **_WIDE, name='cam_rear_left', xyz=[0.20, 0.90, 1.50], ypr=[125.0, 5.0, 0.0]),
    dict(_PIN, **_WIDE, name='cam_rear_right', xyz=[0.20, -0.90, 1.50], ypr=[-125.0, 5.0, 0.0]),
    dict(_FISH, name='fisheye_front', xyz=[3.60, 0.00, 0.60], ypr=[0.0, 25.0, 0.0]),
    dict(_FISH, name='fisheye_rear', xyz=[-1.00, 0.00, 0.80], ypr=[180.0, 25.0, 0.0]),
    dict(_FISH, name='fisheye_left', xyz=[1.90, 0.95, 1.05], ypr=[90.0, 35.0, 0.0]),
    dict(_FISH, name='fisheye_right', xyz=[1.90, -0.95, 1.05], ypr=[-90.0, 35.0, 0.0]),
]

LIDARS = [
    dict(name='lidar_top', xyz=[1.30, 0.00, 2.05], ypr=[0.0, 0.0, 0.0], beams=32, vfov=[-25.0, 15.0],
         az=[-180.0, 180.0], cols=600, max_range=100.0),
    dict(name='lidar_front', xyz=[3.70, 0.00, 0.55], ypr=[0.0, 3.0, 0.0], beams=16, vfov=[-15.0, 15.0],
         az=[-70.0, 70.0], cols=280, max_range=80.0),
    dict(name='lidar_rear', xyz=[-1.10, 0.00, 0.70], ypr=[180.0, 3.0, 0.0], beams=16, vfov=[-15.0, 15.0],
         az=[-70.0, 70.0], cols=280, max_range=80.0),
    dict(name='lidar_left', xyz=[2.00, 0.95, 1.20], ypr=[90.0, 10.0, 0.0], beams=16, vfov=[-30.0, 15.0],
         az=[-90.0, 90.0], cols=300, max_range=60.0),
    dict(name='lidar_right', xyz=[2.00, -0.95, 1.20], ypr=[-90.0, 10.0, 0.0], beams=16, vfov=[-30.0, 15.0],
         az=[-90.0, 90.0], cols=300, max_range=60.0),
    dict(name='lidar_front_long', xyz=[2.40, 0.00, 1.75], ypr=[0.0, 1.0, 0.0], beams=16, vfov=[-8.0, 8.0],
         az=[-60.0, 60.0], cols=240, max_range=150.0),
]

IMU_NOISE = dict(gyro_noise_density=1.0e-4, accel_noise_density=1.0e-3, gyro_random_walk=1.0e-5,
                 accel_random_walk=1.0e-4)


def imu_mount():
    r_vi = so3.from_ypr(*np.radians(IMU_MOUNT['ypr_deg']))
    return r_vi, np.array(IMU_MOUNT['xyz'], float)


def nominal_r_vs(spec, optical):
    r = so3.from_ypr(*np.radians(spec['ypr']))
    return r @ so3.R_BODY_OPTICAL if optical else r


def build_rig(rng, rot_err_deg=1.0, pos_err_m=0.02, image_scale=1.0):
    """Returns the sensor list with nominal and true extrinsics (T_IS) and time offsets."""
    r_vi, p_vi = imu_mount()
    sensors = []
    for kind, specs in (('camera', CAMERAS), ('lidar', LIDARS)):
        for template in specs:
            spec = dict(template)
            if kind == 'camera':
                spec['resolution'] = [int(round(v * image_scale)) for v in template['resolution']]
                spec['intrinsics'] = [float(v * image_scale) for v in template['intrinsics']]
            r_vs = nominal_r_vs(spec, kind == 'camera')
            p_vs = np.array(spec['xyz'], float)
            r_is_nom = r_vi.T @ r_vs
            p_is_nom = r_vi.T @ (p_vs - p_vi)
            r_is = r_is_nom @ so3.exp(np.radians(rng.normal(0.0, rot_err_deg, 3)))
            p_is = p_is_nom + rng.normal(0.0, pos_err_m, 3)
            dt = rng.uniform(-0.035, -0.010) if kind == 'camera' else rng.uniform(-0.006, 0.006)
            sensors.append(dict(spec=spec, kind=kind, name=spec['name'], R_nom=r_is_nom, p_nom=p_is_nom,
                                R=r_is, p=p_is, dt=float(dt), phase=float(rng.uniform(0.0, 0.1))))
    lever_nom = r_vi.T @ (np.array(GNSS_ANTENNA_V) - p_vi)
    gnss = dict(lever_nom=lever_nom, lever=lever_nom + rng.normal(0.0, 0.015, 3), dt=-0.025)
    return dict(r_vi=r_vi, p_vi=p_vi, sensors=sensors, gnss=gnss)


def topic_of(s):
    return '/%s/image/compressed' % s['name'] if s['kind'] == 'camera' else '/%s/points' % s['name']


def write_config(rig, path):
    cams, lids = [], []
    for s in rig['sensors']:
        spec = s['spec']
        prior = {'frame': 'vehicle', 'xyz': [float(v) for v in spec['xyz']],
                 'ypr_deg': [float(v) for v in spec['ypr']], 'dt': 0.0}
        if s['kind'] == 'camera':
            prior['optical'] = True
            entry = {'name': s['name'], 'topic': topic_of(s), 'model': spec['model'],
                     'resolution': list(spec['resolution']), 'intrinsics': list(spec['intrinsics']),
                     'distortion': list(spec['distortion']), 'rolling_shutter_line_time': 0.0, 'prior': prior}
            if 'max_fov_deg' in spec:
                entry['max_fov_deg'] = spec['max_fov_deg']
            cams.append(entry)
        else:
            lids.append({'name': s['name'], 'topic': topic_of(s),
                         'lidar': {'time_field': 't', 'time_unit': 's', 'time_reference': 'relative',
                                   'min_range': 1.0, 'max_range': float(spec['max_range'])},
                         'prior': prior})
    cfg = {
        'reference': 'imu',
        'vehicle': {'imu_mount': {'xyz': IMU_MOUNT['xyz'], 'ypr_deg': IMU_MOUNT['ypr_deg']}},
        'imu': dict({'topic': '/imu/data', 'rate_hz': 200.0}, **IMU_NOISE),
        'gnss': {'topic_fix': '/gnss/fix', 'topic_vel': '/gnss/vel', 'antenna': 'single',
                 'lever_arm_prior': {'frame': 'vehicle', 'xyz': GNSS_ANTENNA_V},
                 'lever_arm_sigma': 0.05, 'time_offset_prior': 0.0, 'time_offset_sigma': 0.05},
        'prior_sigma': {'rotation_deg': 2.0, 'translation_m': 0.05, 'time_offset_s': 0.05},
        'cameras': cams,
        'lidars': lids,
    }
    header = ('# Sensor manifest (generated by tools/make_synthetic_bag.py).\n'
              '# prior = CAD/design mounting in the vehicle frame V (x fwd, y left, z up);\n'
              '# ypr_deg = yaw, pitch, roll with R = Rz*Ry*Rx (positive pitch looks down);\n'
              '# optical: true => camera optical frame (x right, y down, z forward).\n'
              '# Time convention: t_imu = t_sensor + dt.\n')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(header)
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def write_truth(rig, path, extra=None):
    sensors = {}
    for s in rig['sensors']:
        sensors[s['name']] = {'quat_wxyz': [float(v) for v in so3.rot_to_quat(s['R'])],
                              'xyz': [float(v) for v in s['p']], 'dt': float(s['dt'])}
    truth = {'note': 'Ground truth T_IS (sensor -> IMU) and time offsets (t_imu = t_sensor + dt).',
             'sensors': sensors,
             'gnss': {'lever_arm_xyz': [float(v) for v in rig['gnss']['lever']], 'dt': float(rig['gnss']['dt'])}}
    if extra:
        truth.update(extra)
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(truth, f, sort_keys=False)
