"""Generate a synthetic ROS1 bag for the joint-calibration pipeline (with ground truth).

Sensors: IMU 200 Hz, RTK GNSS 10 Hz (NavSatFix + ENU velocity), 7 pinhole + 4 fisheye cameras
(10 Hz, JPEG CompressedImage, global shutter), 6 LiDARs (10 Hz PointCloud2 with per-point time).

    python tools\\make_synthetic_bag.py --out data\\synthetic_1min --duration 60

Outputs <out>/synthetic.bag, <out>/sensors.yaml (CAD priors, no truth), <out>/truth.yaml,
<out>/preview_*.png.
"""
import argparse
import heapq
import multiprocessing as mp
import os
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from mscalib.geometry import so3  # noqa: E402
from mscalib.geometry.geodesy import LocalENU  # noqa: E402
from mscalib.models.camera import CameraModel  # noqa: E402
from mscalib.sim import rig as rigmod  # noqa: E402
from mscalib.sim.scene import Scene  # noqa: E402
from mscalib.sim.vehicle import VehicleMotion  # noqa: E402

EPOCH = 1767225600.0          # 2026-01-01 00:00:00 UTC, base of all header stamps
ORIGIN_LLA = (30.5280, 114.3560, 25.0)
FRAME_PERIOD = 0.1

_W = {}


def _worker_init(cfg):
    rng = np.random.default_rng(cfg['seed'])
    motion = VehicleMotion(cfg['duration'])
    cv2.setNumThreads(1)
    rig = rigmod.build_rig(rng, image_scale=cfg.get('image_scale', 0.5))
    _, path = motion.path_xy(0.5)
    scene = Scene.along_path(path, np.random.default_rng(cfg['seed'] + 1))
    cams = {}
    for s in rig['sensors']:
        if s['kind'] == 'camera':
            sp = s['spec']
            cm = CameraModel(sp['name'], sp['model'], sp['resolution'][0], sp['resolution'][1],
                             sp['intrinsics'], sp['distortion'], sp.get('max_fov_deg'))
            rays, valid = cm.ray_grid()
            cams[s['name']] = (cm, rays[valid], valid)
    _W.update(cfg=cfg, motion=motion, rig=rig, scene=scene, cams=cams)


def _imu_pose(t):
    st = _W['motion'].pose_v(t)
    r_vi, p_vi = _W['rig']['r_vi'], _W['rig']['p_vi']
    return st[0] @ r_vi, st[1] + st[0] @ p_vi


def _render_camera(s, t_true, seed):
    cm, rays, valid = _W['cams'][s['name']]
    r_wi, p_wi = _imu_pose(np.array([t_true]))
    r_wc = r_wi[0] @ s['R']
    p_wc = p_wi[0] + r_wi[0] @ s['p']
    dirs = rays @ r_wc.T
    scene = _W['scene']
    idx = scene.cull(p_wc, 130.0, r_wc[:, 2], cm.max_theta + np.radians(5))
    t, hid, ax = scene.raycast(p_wc, dirs, 120.0, idx)
    pts = p_wc[None] + dirs * np.where(np.isfinite(t), t, 0.0)[:, None]
    val = scene.intensity(pts, hid, ax, dirs, t)
    img = np.zeros(valid.shape, np.float32)
    img[valid] = val
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    img += np.random.default_rng(seed).normal(0, 1.5 / 255.0, img.shape).astype(np.float32)
    img[~valid] = 0
    img8 = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode('.jpg', img8, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return buf.tobytes()


def _scan_lidar(s, t_start_sensor, seed):
    sp = s['spec']
    rng = np.random.default_rng(seed)
    el = np.radians(np.linspace(sp['vfov'][0], sp['vfov'][1], sp['beams']))
    full = abs(sp['az'][1] - sp['az'][0]) >= 359.9
    az = np.radians(np.linspace(sp['az'][0], sp['az'][1], sp['cols'], endpoint=not full))
    period = _W['cfg'].get('period', FRAME_PERIOD)
    col_dt = np.arange(sp['cols']) / sp['cols'] * period
    t_true = t_start_sensor + col_dt + s['dt']
    r_wi, p_wi = _imu_pose(t_true)
    r_wl = r_wi @ s['R']
    p_wl = p_wi + r_wi @ s['p']
    dl = np.stack([np.cos(el)[None, :] * np.cos(az)[:, None], np.cos(el)[None, :] * np.sin(az)[:, None],
                   np.broadcast_to(np.sin(el)[None, :], (len(az), len(el)))], -1)       # (cols, beams, 3)
    dw = np.einsum('cij,cbj->cbi', r_wl, dl).reshape(-1, 3)
    orig = np.repeat(p_wl, len(el), axis=0)
    scene = _W['scene']
    idx = scene.cull(p_wl[len(p_wl) // 2], sp['max_range'] + 5.0)
    t, hid, ax = scene.raycast(orig, dw, sp['max_range'], idx)
    rng_noise = rng.normal(0.0, 0.015, len(t))
    keep = np.isfinite(t) & (t > 0.8) & (rng.random(len(t)) > 0.04)
    pts_w = orig + dw * np.where(np.isfinite(t), t, 0.0)[:, None]
    inten = scene.intensity(pts_w, hid, ax, dw, t)
    rr = (t + rng_noise)[keep]
    dl_flat = dl.reshape(-1, 3)[keep]
    xyz = dl_flat * rr[:, None]
    tt = np.repeat(col_dt, len(el))[keep]
    ring = np.tile(np.arange(len(el)), len(az))[keep]
    rec = np.zeros(len(rr), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'),
                                    ('t', '<f4'), ('ring', '<u2'), ('pad', '<u2')])
    rec['x'], rec['y'], rec['z'] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    rec['intensity'] = inten[keep] * 255.0
    rec['t'] = tt
    rec['ring'] = ring
    return rec.tobytes(), len(rec)


def _task(k):
    cfg = _W['cfg']
    out = []
    for si, s in enumerate(_W['rig']['sensors']):
        period = cfg.get('period', FRAME_PERIOD)
        stamp = k * period + s['phase']
        if stamp > cfg['duration'] - 0.15:
            continue
        seed = cfg['seed'] * 100003 + k * 101 + si
        if s['kind'] == 'camera':
            data = _render_camera(s, stamp + s['dt'], seed)
            out.append(('camera', s['name'], stamp, stamp + 0.030, data, 0))
        else:
            data, n = _scan_lidar(s, stamp, seed)
            out.append(('lidar', s['name'], stamp, stamp + period + 0.010, data, n))
    return k, out


class BagSink:
    """Collects serialized messages and writes them in record-time order."""

    def __init__(self, path):
        from rosbags.rosbag1 import Writer
        from rosbags.typesys import Stores, get_typestore
        self.ts = get_typestore(Stores.ROS1_NOETIC)
        self.T = self.ts.types
        if os.path.exists(path):
            raise FileExistsError('Refusing to overwrite an existing bag: ' + str(path))
        self.writer = Writer(path)
        self.writer.open()
        self.conns = {}
        self.heap = []
        self.count = 0
        self.seq = {}

    def connection(self, topic, msgtype):
        if topic not in self.conns:
            self.conns[topic] = self.writer.add_connection(topic, msgtype, typestore=self.ts)
        return self.conns[topic]

    def header(self, topic, stamp, frame):
        sec = EPOCH + stamp
        s = int(np.floor(sec))
        ns = int(round((sec - s) * 1e9))
        if ns >= 1000000000:
            s, ns = s + 1, ns - 1000000000
        self.seq[topic] = self.seq.get(topic, -1) + 1
        return self.T['std_msgs/msg/Header'](seq=self.seq[topic], stamp=self.T['builtin_interfaces/msg/Time'](sec=s, nanosec=ns),
                                             frame_id=frame)

    def push(self, topic, msgtype, record_time, msg):
        data = bytes(self.ts.serialize_ros1(msg, msgtype))
        self.count += 1
        heapq.heappush(self.heap, (int(round((EPOCH + record_time) * 1e9)), self.count, topic, msgtype, data))

    def flush(self, upto=None):
        limit = None if upto is None else int(round((EPOCH + upto) * 1e9))
        while self.heap and (limit is None or self.heap[0][0] <= limit):
            ts_ns, _, topic, msgtype, data = heapq.heappop(self.heap)
            self.writer.write(self.connection(topic, msgtype), ts_ns, data)

    def close(self):
        self.flush()
        self.writer.close()


def imu_messages(sink, motion, rig, duration, rng):
    T = sink.T
    rate = 200.0
    t = np.arange(0.0, duration + 1e-9, 1.0 / rate)
    st = motion.imu_state(t, rig['r_vi'], rig['p_vi'])
    nz = rigmod.IMU_NOISE
    bg0 = np.array([0.0020, -0.0012, 0.0015])
    ba0 = np.array([0.045, -0.030, 0.050])
    dtt = 1.0 / rate
    bg = bg0 + np.cumsum(rng.normal(0, nz['gyro_random_walk'] * np.sqrt(dtt), (len(t), 3)), 0)
    ba = ba0 + np.cumsum(rng.normal(0, nz['accel_random_walk'] * np.sqrt(dtt), (len(t), 3)), 0)
    w = st['w'] + bg + rng.normal(0, nz['gyro_noise_density'] * np.sqrt(rate), (len(t), 3))
    f = st['f'] + ba + rng.normal(0, nz['accel_noise_density'] * np.sqrt(rate), (len(t), 3))
    v3, q = T['geometry_msgs/msg/Vector3'], T['geometry_msgs/msg/Quaternion']
    cov_o = np.zeros(9)
    cov_o[0] = -1.0
    cg = np.diag([(nz['gyro_noise_density'] * np.sqrt(rate)) ** 2] * 3).ravel()
    ca = np.diag([(nz['accel_noise_density'] * np.sqrt(rate)) ** 2] * 3).ravel()
    for k in range(len(t)):
        msg = T['sensor_msgs/msg/Imu'](
            header=sink.header('/imu/data', t[k], 'imu'), orientation=q(x=0.0, y=0.0, z=0.0, w=1.0),
            orientation_covariance=cov_o, angular_velocity=v3(x=w[k, 0], y=w[k, 1], z=w[k, 2]),
            angular_velocity_covariance=cg, linear_acceleration=v3(x=f[k, 0], y=f[k, 1], z=f[k, 2]),
            linear_acceleration_covariance=ca)
        sink.push('/imu/data', 'sensor_msgs/msg/Imu', t[k] + 0.002, msg)
    return {'gyro_bias_initial': bg0.tolist(), 'accel_bias_initial': ba0.tolist()}


def gnss_messages(sink, motion, rig, duration, rng):
    T = sink.T
    enu = LocalENU(*ORIGIN_LLA)
    t = np.arange(0.05, duration - 0.05, 0.1)
    st = motion.imu_state(t + rig['gnss']['dt'], rig['r_vi'], rig['p_vi'])
    lever = rig['gnss']['lever']
    p_ant = st['p'] + np.einsum('nij,j->ni', st['R'], lever)
    v_ant = st['v'] + np.einsum('nij,nj->ni', st['R'], np.cross(st['w'], lever))
    float_seg = (t > 0.67 * duration) & (t < 0.72 * duration)        # short RTK float episode
    sig_h = np.where(float_seg, 0.08, 0.010)
    sig_v = np.where(float_seg, 0.12, 0.015)
    noise = rng.normal(0, 1, (len(t), 3)) * np.stack([sig_h, sig_h, sig_v], 1)
    lat, lon, alt = enu.to_lla(p_ant + noise)
    vel = v_ant + rng.normal(0, 0.03, v_ant.shape)
    for k in range(len(t)):
        cov = np.diag([sig_h[k] ** 2, sig_h[k] ** 2, sig_v[k] ** 2]).ravel()
        status = T['sensor_msgs/msg/NavSatStatus'](status=1 if float_seg[k] else 2, service=1)
        fix = T['sensor_msgs/msg/NavSatFix'](header=sink.header('/gnss/fix', t[k], 'gnss'), status=status,
                                             latitude=float(lat[k]), longitude=float(lon[k]), altitude=float(alt[k]),
                                             position_covariance=cov, position_covariance_type=3)
        sink.push('/gnss/fix', 'sensor_msgs/msg/NavSatFix', t[k] + 0.05, fix)
        v3 = T['geometry_msgs/msg/Vector3']
        tw = T['geometry_msgs/msg/Twist'](linear=v3(x=vel[k, 0], y=vel[k, 1], z=vel[k, 2]), angular=v3(x=0.0, y=0.0, z=0.0))
        cv = np.zeros(36)
        cv[[0, 7, 14]] = 0.03 ** 2
        cv[[21, 28, 35]] = -1.0
        msg = T['geometry_msgs/msg/TwistWithCovarianceStamped'](
            header=sink.header('/gnss/vel', t[k], 'enu'),
            twist=T['geometry_msgs/msg/TwistWithCovariance'](twist=tw, covariance=cv))
        sink.push('/gnss/vel', 'geometry_msgs/msg/TwistWithCovarianceStamped', t[k] + 0.05, msg)


def sensor_message(sink, item):
    T = sink.T
    kind, name, stamp, record, data, n = item
    if kind == 'camera':
        topic = '/%s/image/compressed' % name
        msg = T['sensor_msgs/msg/CompressedImage'](header=sink.header(topic, stamp, name), format='jpeg',
                                                   data=np.frombuffer(data, np.uint8))
        sink.push(topic, 'sensor_msgs/msg/CompressedImage', record, msg)
    else:
        topic = '/%s/points' % name
        pf = T['sensor_msgs/msg/PointField']
        fields = [pf(name='x', offset=0, datatype=7, count=1), pf(name='y', offset=4, datatype=7, count=1),
                  pf(name='z', offset=8, datatype=7, count=1), pf(name='intensity', offset=12, datatype=7, count=1),
                  pf(name='t', offset=16, datatype=7, count=1), pf(name='ring', offset=20, datatype=4, count=1)]
        msg = T['sensor_msgs/msg/PointCloud2'](header=sink.header(topic, stamp, name), height=1, width=n,
                                               fields=fields, is_bigendian=False, point_step=24, row_step=24 * n,
                                               data=np.frombuffer(data, np.uint8), is_dense=True)
        sink.push(topic, 'sensor_msgs/msg/PointCloud2', record, msg)


def save_previews(out_dir, items, scene, motion):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tiles = []
    for kind, name, stamp, record, data, n in items:
        if kind == 'camera':
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            tiles.append((name, img))
    fig, axs = plt.subplots(3, 4, figsize=(16, 10))
    for ax in axs.ravel():
        ax.axis('off')
    for ax, (name, img) in zip(axs.ravel(), tiles):
        ax.imshow(img, cmap='gray', vmin=0, vmax=255)
        ax.set_title(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'preview_cameras.png'), dpi=80)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 6))
    _, path = motion.path_xy(0.2)
    for lo, hi, kd in zip(scene.bmin, scene.bmax, scene.kind):
        color = {0: '#9db4c0', 1: '#333333', 2: '#c97b63'}[int(kd)]
        ax.add_patch(plt.Rectangle((lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1], color=color))
    ax.plot(path[:, 0], path[:, 1], 'r-', lw=1.5, label='vehicle path')
    ax.plot(path[0, 0], path[0, 1], 'go', label='start')
    ax.set_aspect('equal')
    ax.legend()
    ax.set_xlabel('East [m]')
    ax.set_ylabel('North [m]')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'preview_scene.png'), dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join('data', 'synthetic_1min'))
    ap.add_argument('--duration', type=float, default=60.0)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--workers', type=int, default=min(4, max(1, (os.cpu_count() or 2) - 1)))
    ap.add_argument('--image-scale', type=float, default=0.5,
                    help='Image size/intrinsics scale for the demo; 1.0 renders the full-size rig')
    ap.add_argument('--sensor-rate', type=float, default=5.0,
                    help='Camera and LiDAR sample rate in Hz; IMU remains 200 Hz and GNSS 10 Hz')
    args = ap.parse_args()
    if args.duration <= 0 or not 0.1 <= args.image_scale <= 2 or args.sensor_rate <= 0 or args.workers < 1:
        ap.error('positive duration, rate and worker count and image scale in [0.1, 2] required')
    bag = os.path.join(args.out, 'synthetic.bag')
    if os.path.exists(bag):
        ap.error('Output bag already exists; choose a new output directory')
    os.makedirs(args.out, exist_ok=True)
    cfg = dict(duration=args.duration, seed=args.seed, image_scale=args.image_scale,
               period=1.0 / args.sensor_rate)
    _worker_init(cfg)
    motion, rig, scene = _W['motion'], _W['rig'], _W['scene']
    rigmod.write_config(rig, os.path.join(args.out, 'sensors.yaml'))
    rng = np.random.default_rng(args.seed + 7)
    sink = BagSink(bag)
    t0 = time.time()
    imu_extra = imu_messages(sink, motion, rig, args.duration, rng)
    gnss_messages(sink, motion, rig, args.duration, rng)
    rigmod.write_truth(rig, os.path.join(args.out, 'truth.yaml'),
                       {'imu': imu_extra, 'origin_lla': list(ORIGIN_LLA), 'epoch': EPOCH,
                        'scene_boxes': int(len(scene.bmin))})
    n_frames = int(np.floor(args.duration / cfg['period']))
    print('scene boxes: %d, frames: %d, workers: %d' % (len(scene.bmin), n_frames, args.workers), flush=True)
    preview_done = False
    with mp.Pool(args.workers, initializer=_worker_init, initargs=(cfg,)) as pool:
        for k, items in pool.imap(_task, range(n_frames), chunksize=1):
            for it in items:
                sensor_message(sink, it)
            if not preview_done and k * cfg['period'] >= min(12.0, 0.2 * args.duration):
                save_previews(args.out, items, scene, motion)
                preview_done = True
            sink.flush(upto=k * cfg['period'] - 0.5)
            if k % 50 == 0:
                print('  frame %d/%d  (%.0f s)' % (k, n_frames, time.time() - t0), flush=True)
    sink.close()
    size = os.path.getsize(bag) / 1e6
    print('wrote %s (%.0f MB, %d messages) in %.0f s' % (bag, size, sink.count, time.time() - t0))


if __name__ == '__main__':
    main()
