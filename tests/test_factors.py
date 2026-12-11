from types import SimpleNamespace

import numpy as np
from scipy import sparse

from mscalib.backend.associations import CameraObservations, LidarObservations, PlaneMap
from mscalib.backend.factors import FactorProblem, point_residual
from mscalib.backend.solver import SchurSystem, solve_lm
from mscalib.backend.state import CalibrationState, Extrinsic
from mscalib.config import SensorConfig, load_params
from mscalib.geometry import so3
from mscalib.geometry.bspline import SplineTrajectory
from mscalib.models.camera import CameraModel, tangent_basis


def tiny_problem():
    rng = np.random.default_rng(18)
    params = load_params()
    params["data"]["imu_decimation"] = 1
    trajectory = SplineTrajectory(-0.3, 0.2,
                                  so3.exp(rng.normal(0, 0.02, (12, 3))),
                                  rng.normal(0, 0.1, (12, 3)))
    cameras = [
        CameraModel("cam", "pinhole_radtan", 640, 480, [300, 300, 320, 240], [-0.1, 0.01, 0.001, 0.002]),
        CameraModel("fish", "kannala_brandt", 640, 640, [180, 180, 320, 320], [0.02, 0.001, 0, 0], 190)]
    sensors = [SensorConfig(camera.name, "camera", "/" + camera.name, k, np.eye(3), np.zeros(3),
                            0.0, 0.1, 0.1, 0.05, camera) for k, camera in enumerate(cameras)]
    sensors.append(SensorConfig("lidar", "lidar", "/lidar", 2, np.eye(3), np.zeros(3),
                                0.0, 0.1, 0.1, 0.05))
    setup = SimpleNamespace(sensors=sensors,
                            imu=SimpleNamespace(gyro_noise=0.001, acc_noise=0.01),
                            gnss=SimpleNamespace(lever_prior=np.ones(3) * 0.1, lever_sigma=0.1,
                                                 dt_prior=0.0, dt_sigma=0.05))
    state = CalibrationState(trajectory, [Extrinsic(so3.exp([0.01, -0.02, 0.01]), np.zeros(3), 0.002)
                                          for _ in sensors], np.ones(3) * 0.1, 0.001,
                             np.zeros(3), np.zeros(3), np.array([[0.1, 0.2, 5.0], [0.5, -0.4, 6.0]]))
    t = np.linspace(0.1, 1.1, 6)
    ev = trajectory.evaluate(t)
    data = SimpleNamespace(imu_t=t, gyro=ev["w"], accel=np.einsum("nji,nj->ni", ev["R"], ev["a"] + [0, 0, 9.80665]),
                           gnss_t=t, gnss_p=ev["p"] + ev["R"] @ state.lever,
                           vel_t=t, gnss_vel=ev["v"] + np.einsum("nij,nj->ni", ev["R"], np.cross(ev["w"], state.lever)),
                           vel_cov=np.repeat((np.eye(3) * 0.001)[None], len(t), axis=0))
    quality = dict(gnss_train=np.ones(len(t), dtype=bool), vel_train=np.ones(len(t), dtype=bool),
                   gnss_covariance=np.repeat((np.eye(3) * 0.01)[None], len(t), axis=0))
    observations = []
    for k, camera in enumerate(cameras):
        ext = state.extrinsics[k]
        ids = np.arange(len(t)) % 2
        body = np.einsum("nji,nj->ni", ev["R"], state.landmarks[ids] - ev["p"])
        point = (body - ext.p) @ ext.R
        pixel = camera.project(point)[0]
        ray = camera.unproject(pixel)[0]
        observations.append(CameraObservations(k, t.copy(), pixel, ray, ids))
    points = rng.normal(size=(len(t), 3)) * 2
    n = rng.normal(size=(len(t), 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    lidars = [LidarObservations(2, t, points, n, np.zeros_like(points))]
    plane_map = PlaneMap(np.empty((0, 3)), np.empty((0, 3)), np.empty(0), 1.0, None, set())
    return FactorProblem(data, setup, params, quality, observations, lidars, plane_map, state), state


def test_all_factor_jacobians_match_finite_differences():
    problem, state = tiny_problem()
    linear = problem.evaluate(state)
    matrix = linear.jacobian.toarray()
    h = 2e-6
    # Perturb all parameter kinds, including each of the four local rotation controls.
    columns = list(range(problem.layout.bias + 6))
    columns += list(range(problem.layout.rot + 3, problem.layout.rot + 18))
    columns += list(range(problem.layout.pos + 3, problem.layout.pos + 18))
    columns += list(range(problem.layout.global_size, problem.layout.size))
    for col in columns:
        delta = np.zeros(problem.layout.size)
        delta[col] = h
        plus, minus = state.copy(), state.copy()
        problem.layout.update(plus, delta)
        problem.layout.update(minus, -delta)
        # Compare using fixed robust weights; disable kernels for this derivative test.
        for key in problem.params["robust"]:
            problem.params["robust"][key] = ["none", 0.0]
        analytic = problem.evaluate(state).jacobian.toarray()[:, col]
        numeric = (problem.evaluate(plus, False).residual - problem.evaluate(minus, False).residual) / (2 * h)
        assert np.max(np.abs(analytic - numeric)) < 0.015, (col, np.max(np.abs(analytic - numeric)))


def test_schur_matches_full_damped_normal_equations():
    rng = np.random.default_rng(16)
    ng, nl = 7, 4
    j = np.zeros((50, ng + 3 * nl))
    j[:, :ng] = rng.normal(size=(50, ng))
    for row in range(50):
        k = row % nl
        j[row, ng + 3 * k:ng + 3 * k + 3] = rng.normal(size=3)
    residual = rng.normal(size=50)
    damping = 0.01
    system = SchurSystem(sparse.csr_matrix(j), residual, ng, damping)
    normal = j.T @ j + np.diag(damping * system.diagonal)
    full = np.linalg.solve(normal, -j.T @ residual)
    assert np.allclose(system.step(), full, atol=1e-10)


def test_antipodal_fisheye_is_not_zero_residual():
    camera = CameraModel("fish", "kannala_brandt", 640, 640, [180, 180, 320, 320], [], 190)
    b = np.array([[0.0, 0.0, 1.0]])
    import pytest
    from mscalib.backend.factors import InfeasibleTrial
    with pytest.raises(InfeasibleTrial):
        point_residual(camera, b, tangent_basis(b), np.zeros((1, 2)), -b)


def test_known_geometry_recovers_camera_lidar_pose_and_time():
    """A controlled model test, separate from the rendered-bag accuracy experiment."""
    problem, state = tiny_problem()
    trajectory = state.trajectory
    params = problem.params
    params["data"]["imu_decimation"] = 1
    for key in params["robust"]:
        params["robust"][key] = ["none", 0.0]
    times = np.linspace(0.1, 1.4, 30)
    truth = [Extrinsic(so3.exp([0.03, -0.02, 0.01]), np.array([0.1, -0.05, 0.02]), 0.007),
             Extrinsic(so3.exp([-0.01, 0.025, -0.02]), np.array([-0.1, 0.04, 0.05]), -0.009),
             Extrinsic(so3.exp([0.02, 0.01, -0.03]), np.array([0.15, 0.05, -0.04]), 0.006)]
    world = np.array([[0.2, 0.1, 5], [-0.4, 0.3, 6], [0.8, -0.5, 4], [-0.1, -0.6, 7]])
    state.landmarks = world.copy()
    cameras = []
    for k in (0, 1):
        sensor = problem.setup.sensors[k]
        ext = truth[k]
        t = np.repeat(times, len(world))
        ids = np.tile(np.arange(len(world)), len(times))
        ev = trajectory.evaluate(t)
        body = np.einsum("nji,nj->ni", ev["R"], world[ids] - ev["p"])
        camera_points = (body - ext.p) @ ext.R
        pixels = sensor.camera.project(camera_points)[0]
        bearings = sensor.camera.unproject(pixels)[0]
        cameras.append(CameraObservations(k, t - ext.dt, pixels, bearings, ids))
        sensor.sigma_pos, sensor.sigma_rot, sensor.sigma_dt = 10.0, 1.0, 1.0
    rng = np.random.default_rng(121)
    normals0 = np.repeat(np.eye(3), len(times), axis=0)
    t = np.tile(times, 3)
    world_points = rng.normal(size=(len(t), 3))
    ext = truth[2]
    ev = trajectory.evaluate(t)
    raw = (np.einsum("nji,nj->ni", ev["R"], world_points - ev["p"]) - ext.p) @ ext.R
    lidars = [LidarObservations(2, t - ext.dt, raw, normals0, world_points)]
    for sensor, ext in zip(problem.setup.sensors, truth):
        sensor.prior_R = ext.R @ so3.exp([0.005, -0.006, 0.004])
        sensor.prior_p = ext.p + np.array([0.01, -0.01, 0.01])
        sensor.prior_dt = ext.dt + 0.002
        sensor.sigma_pos, sensor.sigma_rot, sensor.sigma_dt = 10.0, 1.0, 1.0
        state.extrinsics[sensor.index] = Extrinsic(sensor.prior_R.copy(), sensor.prior_p.copy(), sensor.prior_dt)
    empty = PlaneMap(np.empty((0, 3)), np.empty((0, 3)), np.empty(0), 1.0, None, set())
    problem = FactorProblem(problem.data, problem.setup, params, problem.quality, cameras, lidars, empty, state)
    active = problem.layout.active(dict(free=["ext_rot", "ext_pos", "ext_dt"]), state, problem.data)
    result = solve_lm(problem, state, active, 12, params, {}, [])
    for estimate, expected in zip(result.extrinsics, truth):
        assert so3.angle_deg(estimate.R, expected.R) < 0.01
        assert np.linalg.norm(estimate.p - expected.p) < 0.003
        assert abs(estimate.dt - expected.dt) < 0.0005
