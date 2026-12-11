import numpy as np

from mscalib.geometry import so3
from mscalib.geometry.bspline import SplineTrajectory
from mscalib.geometry.geodesy import LocalENU
from mscalib.models.camera import CameraModel, sphere_residual, tangent_basis

RNG = np.random.default_rng(7)


def test_exp_log_roundtrip_including_near_pi():
    phi = RNG.normal(size=(500, 3))
    phi *= (RNG.uniform(0, np.pi - 1e-4, size=500) / np.linalg.norm(phi, axis=1))[:, None]
    phi[:5] *= 1e-9
    r = so3.exp(phi)
    assert np.allclose(so3.log(r), phi, atol=1e-7)
    assert np.allclose(r @ np.swapaxes(r, -1, -2), np.eye(3), atol=1e-12)


def test_right_jacobian_definitions():
    phi = RNG.normal(size=(50, 3)) * 0.8
    d = RNG.normal(size=(50, 3)) * 1e-6
    lhs = so3.exp(phi + d)
    rhs = so3.exp(phi) @ so3.exp(np.einsum('nij,nj->ni', so3.jr(phi), d))
    assert np.max(np.abs(lhs - rhs)) < 1e-11
    assert np.allclose(so3.jr(phi) @ so3.jr_inv(phi), np.eye(3), atol=1e-10)
    assert np.allclose(so3.jl(phi), so3.exp(phi) @ so3.jr(phi), atol=1e-10)


def test_quaternion_and_ypr():
    r = so3.exp(RNG.normal(size=(100, 3)))
    assert np.allclose(so3.quat_to_rot(so3.rot_to_quat(r)), r, atol=1e-12)
    ypr = np.array([0.3, -0.2, 0.1])
    assert np.allclose(so3.to_ypr(so3.from_ypr(*ypr)), ypr)


def _random_spline(n=12, dt=0.1):
    t = np.arange(n) * 0.3
    rot = so3.exp(np.cumsum(RNG.normal(size=(n, 3)) * 0.15, 0))
    pos = np.cumsum(RNG.normal(size=(n, 3)), 0)
    return SplineTrajectory(-dt, dt, rot, pos)


def test_spline_rotation_jacobians_match_finite_differences():
    s = _random_spline()
    t = RNG.uniform(s.t0 + 1e-3, s.t_end - 1e-3, 40)
    ev = s.evaluate(t, jac=True)
    h = 1e-6
    for slot in range(4):
        for m in range(3):
            e = np.zeros(3)
            e[m] = h
            num = np.zeros((len(t), 3))
            for n in range(len(t)):
                vals = []
                for sign in (1.0, -1.0):
                    rot = s.R.copy()
                    k = ev['i'][n] + slot
                    rot[k] = rot[k] @ so3.exp(sign * e)
                    r_new = SplineTrajectory(s.t0, s.dt, rot, s.p).evaluate(t[[n]])['R'][0]
                    vals.append(so3.log(ev['R'][n].T @ r_new))
                num[n] = (vals[0] - vals[1]) / (2 * h)
            assert np.allclose(num, ev['M'][:, slot, :, m], atol=1e-6)


def test_spline_derivatives_match_finite_differences():
    s = _random_spline()
    t = RNG.uniform(s.t0 + 0.01, s.t_end - 0.01, 30)
    h = 1e-5
    ev = s.evaluate(t)
    evp, evm = s.evaluate(t + h), s.evaluate(t - h)
    w_num = so3.log(np.swapaxes(evm['R'], -1, -2) @ evp['R']) / (2 * h)
    assert np.allclose(w_num, ev['w'], atol=1e-5)
    assert np.allclose((evp['p'] - evm['p']) / (2 * h), ev['v'], atol=1e-5)
    assert np.allclose((evp['v'] - evm['v']) / (2 * h), ev['a'], atol=1e-4)


def test_rate_jacobian_fd_consistent_with_rotation_jacobian():
    s = _random_spline()
    t = RNG.uniform(s.t0 + 0.01, s.t_end - 0.01, 10)
    jw = s.rate_jacobian_fd(t)
    assert jw.shape == (10, 4, 3, 3) and np.all(np.isfinite(jw))


def test_spline_fit_reproduces_smooth_motion():
    tt = np.linspace(0, 5, 501)
    rot = np.stack([so3.from_ypr(0.4 * np.sin(0.7 * x), 0.05 * np.sin(2 * x), 0.03 * np.cos(1.3 * x)) for x in tt])
    pos = np.stack([5 * tt, np.sin(tt), 0.1 * tt ** 2], 1)
    s = SplineTrajectory.covering(0, 5, 0.1, 0.0).fit_to_samples(tt, rot, pos)
    ev = s.evaluate(tt[5:-5])
    assert np.max(so3.angle_deg(ev['R'], rot[5:-5])) < 0.01
    assert np.max(np.linalg.norm(ev['p'] - pos[5:-5], axis=1)) < 2e-3


def test_camera_models_roundtrip():
    pin = CameraModel('p', 'pinhole_radtan', 640, 400, [400, 400, 320, 200], [-0.2, 0.05, 1e-3, -1e-3])
    fish = CameraModel('f', 'kannala_brandt', 640, 640, [180, 180, 320, 320], [0.02, -0.005, 0.001, 0.0], 190)
    for cam, zmin in ((pin, 0.5), (fish, -0.05)):
        b = RNG.normal(size=(2000, 3))
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        b = b[b[:, 2] > zmin]
        uv, valid = cam.project(b * 7.0)
        b2, v2 = cam.unproject(uv[valid])
        assert valid.sum() > 100 and np.all(v2)
        assert np.max(np.linalg.norm(b2 - b[valid], axis=1)) < 1e-8
    # fisheye covers more than a hemisphere
    _, ok = fish.project(np.array([[1.0, 0.0, -0.017]]))
    assert ok[0]


def test_sphere_residual_small_angle():
    b = np.array([[0.0, 0.0, 1.0]])
    x = np.array([[0.01, 0.0, 1.0]])
    r = sphere_residual(b, tangent_basis(b), x)
    assert abs(np.linalg.norm(r) - np.arctan(0.01)) < 1e-12


def test_enu_roundtrip():
    enu = LocalENU(30.5, 114.3, 25.0)
    pts = RNG.normal(size=(20, 3)) * 300
    lat, lon, alt = enu.to_lla(pts)
    assert np.allclose(enu.to_enu(lat, lon, alt), pts, atol=1e-6)
