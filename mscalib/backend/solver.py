"""Sparse robust LM with exact block-Schur elimination of independent 3D landmarks."""
import logging
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from ..errors import NumericalFailure
from .associations import associate_lidar, build_plane_map
from .factors import FactorProblem, InfeasibleTrial

LOG = logging.getLogger(__name__)


class SchurSystem:
    def __init__(self, jacobian, residual, global_count, damping):
        self.j = jacobian
        self.ng = global_count
        self.nlocal = jacobian.shape[1] - global_count
        self.gradient = np.asarray(jacobian.T @ residual).ravel()
        jg, jl = jacobian[:, :global_count], jacobian[:, global_count:]
        self.hgg = (jg.T @ jg).tocsc()
        self.hgl = (jg.T @ jl).tocsc()
        local = (jl.T @ jl).tocoo()
        if self.nlocal % 3:
            raise NumericalFailure("Landmark Schur blocks must have three coordinates")
        self.diagonal = np.maximum(np.asarray(jacobian.power(2).sum(axis=0)).ravel(), 1e-8)
        if self.nlocal:
            if np.any(local.row // 3 != local.col // 3):
                raise NumericalFailure("A factor couples different landmarks; block-diagonal Schur is invalid")
            blocks = np.zeros((self.nlocal // 3, 3, 3))
            blocks[local.row // 3, local.row % 3, local.col % 3] = local.data
            blocks += np.eye(3)[None] * (damping * self.diagonal[global_count:]).reshape(-1, 3)[:, None, :]
            try:
                inverse = np.linalg.inv(blocks)
            except np.linalg.LinAlgError as exc:
                raise NumericalFailure("Singular landmark normal block") from exc
            indices = np.arange(self.nlocal).reshape(-1, 3)
            row = np.broadcast_to(indices[:, :, None], inverse.shape).ravel()
            col = np.broadcast_to(indices[:, None, :], inverse.shape).ravel()
            self.local_inverse = sp.coo_matrix((inverse.ravel(), (row, col)),
                                              shape=(self.nlocal, self.nlocal)).tocsc()
            schur = self.hgg - self.hgl @ self.local_inverse @ self.hgl.T
        else:
            self.local_inverse = sp.csc_matrix((0, 0))
            schur = self.hgg
        self.schur = (schur + sp.diags(damping * self.diagonal[:global_count])).tocsc()
        try:
            self.factor = splu(self.schur)
        except RuntimeError as exc:
            raise NumericalFailure("Singular reduced normal matrix: check data, gauge and excitation") from exc

    def solve(self, rhs):
        rhs = np.asarray(rhs)
        global_rhs = rhs[:self.ng]
        local_rhs = rhs[self.ng:]
        if self.nlocal:
            global_rhs = global_rhs - self.hgl @ (self.local_inverse @ local_rhs)
        global_delta = self.factor.solve(global_rhs)
        local_delta = self.local_inverse @ (local_rhs - self.hgl.T @ global_delta)
        return np.concatenate([global_delta, np.asarray(local_delta)])

    def step(self):
        return self.solve(-self.gradient)


def solve_lm(problem, state, active, iterations, params, variance, history):
    layout = problem.layout
    columns = np.flatnonzero(active)
    ng = int(np.sum(active[:layout.global_size]))
    trajectory_jacobian = bool(np.any(active[layout.rot:layout.global_size]))
    damping = params["solver"]["initial_lambda"]
    accepted = 0
    final = None
    for iteration in range(iterations):
        started = time.perf_counter()
        linear = problem.evaluate(state, True, trajectory_jacobian, variance)
        jacobian = linear.jacobian[:, columns]
        accepted_this = False
        reason = ""
        for attempt in range(8):
            try:
                system = SchurSystem(jacobian, linear.residual, ng, damping)
                step = system.step()
            except NumericalFailure as exc:
                damping *= 10
                reason = str(exc)
                continue
            delta = np.zeros(layout.size)
            delta[columns] = step
            candidate = state.copy()
            layout.update(candidate, delta)
            try:
                trial = problem.evaluate(candidate, False, False, variance)
                jp = jacobian @ step
                predicted = -linear.residual @ jp - 0.5 * (jp @ jp)
                gain = (linear.cost - trial.cost) / predicted if predicted > 0 else -np.inf
            except InfeasibleTrial as exc:
                gain = -np.inf
                reason = str(exc)
            if gain > 0 and np.isfinite(gain):
                state = candidate
                damping *= max(1 / 3, 1 - (2 * gain - 1) ** 3)
                damping = max(damping, 1e-12)
                accepted_this = True
                accepted += 1
                final = trial
                break
            damping *= 5
        entry = dict(iteration=iteration, cost=float(linear.cost),
                     trial_cost=float(final.cost) if accepted_this else None,
                     accepted=accepted_this, damping=float(damping),
                     duration_s=time.perf_counter() - started, rejection_reason=reason)
        history.append(entry)
        LOG.info("S5 LM %d cost %.2f -> %s, lambda %.2g, %.2f s", iteration, linear.cost,
                 f"{final.cost:.2f}" if accepted_this else "rejected", damping, entry["duration_s"])
        if not accepted_this:
            if accepted == 0:
                raise NumericalFailure("No usable LM step; " + (reason or "objective did not decrease"))
            LOG.warning("S5 step rejection limit; retaining the last explicitly accepted candidate")
            break
        ext_delta = delta[:7 * layout.num_sensors].reshape(-1, 7)
        small = (np.max(np.linalg.norm(ext_delta[:, :3], axis=1)) < np.radians(params["solver"]["convergence_rot_deg"]) and
                 np.max(np.linalg.norm(ext_delta[:, 3:6], axis=1)) < params["solver"]["convergence_pos_m"] and
                 np.max(np.abs(ext_delta[:, 6])) < params["solver"]["convergence_dt_s"])
        if small and np.linalg.norm(jp) / max(np.linalg.norm(linear.residual), 1e-12) < 1e-4:
            break
    return state


def variance_component_update(problem, state, active, params, previous):
    """Fixed-linearization Hutchinson redundancy diagnostic, not an unbiased robust VCE."""
    linear = problem.evaluate(state, True, True, previous)
    columns = np.flatnonzero(active)
    ng = int(np.sum(active[:problem.layout.global_size]))
    jacobian = linear.jacobian[:, columns]
    system = SchurSystem(jacobian, linear.residual, ng, 1e-9)
    rng = np.random.default_rng(17)
    variances, diagnostics = dict(previous), {}
    low, high = params["solver"]["vce_clamp"]
    probes = params["solver"]["vce_probes"]
    for group in linear.groups:
        if group["prior"]:
            continue
        rows = slice(group["start"], group["end"])
        matrix = jacobian[rows]
        samples = []
        for _ in range(probes):
            z = rng.choice([-1.0, 1.0], size=matrix.shape[0])
            rhs = np.asarray(matrix.T @ z).ravel()
            samples.append(float(rhs @ system.solve(rhs)))
        redundancy = matrix.shape[0] - np.mean(samples)
        name = group["name"]
        if redundancy < params["solver"]["vce_min_redundancy"]:
            diagnostics[name] = dict(status="skipped_low_redundancy", redundancy=float(redundancy))
            continue
        energy = float(np.sum(group["whitened"] ** 2 * group["robust_weights"][:, None]))
        value = float(np.clip(energy / redundancy, low, high))
        variances[name] = value
        diagnostics[name] = dict(status="robust_approximation", variance=value,
                                 redundancy=float(redundancy), probes=probes)
    LOG.info("S4 approximate VCE updated %d groups (fixed associations/IRLS weights)",
             sum(v["status"] != "skipped_low_redundancy" for v in diagnostics.values()))
    return variances, diagnostics


def posterior_information(problem, state, active, variances):
    linear = problem.evaluate(state, True, True, variances)
    columns = np.flatnonzero(active)
    ng = int(np.sum(active[:problem.layout.global_size]))
    matrix = linear.jacobian[:, columns]
    system = SchurSystem(matrix, linear.residual, ng, 0.0)
    ne = problem.layout.ext_size
    if not np.array_equal(columns[:ne], np.arange(ne)):
        raise NumericalFailure("Final covariance needs every external parameter released")
    rhs = np.zeros((ng, ne))
    rhs[:ne] = np.eye(ne)
    covariance = system.factor.solve(rhs)[:ne]
    covariance = 0.5 * (covariance + covariance.T)
    if not np.isfinite(covariance).all() or np.linalg.eigvalsh(covariance).min() <= 0:
        raise NumericalFailure("Posterior external covariance is not positive definite")
    information = np.linalg.inv(covariance)
    prior_rows = []
    for group in linear.groups:
        if group["prior"] and group["name"] != "bias_prior":
            prior_rows.extend(range(group["start"], group["end"]))
    ext_prior = linear.jacobian[prior_rows, :ne]
    without_external_priors = information - (ext_prior.T @ ext_prior).toarray()
    targets = problem.params["validation"]["targets"]
    scale = np.array(([np.radians(targets["rot_deg"])] * 3 + [targets["pos_m"]] * 3 +
                      [targets["dt_s"]]) * problem.layout.num_sensors +
                     [targets["lever_m"]] * 3 + [targets["dt_s"]])
    normalized = without_external_priors * scale[:, None] * scale[None, :]
    values, vectors = np.linalg.eigh(0.5 * (normalized + normalized.T))
    return dict(covariance=covariance, external_information=information,
                data_information=without_external_priors, scaled_eigenvalues=values,
                weak_eigenvectors=vectors[:, :min(8, ne)], residual_groups=linear.groups,
                conditional_on_fixed_plane_map=True)


def run_adjustment(state, data, setup, params, quality, cameras, lidar):
    history, variances, vce = [], {}, {}
    final_problem, active = None, None
    for stage in params["solver"]["stages"]:
        LOG.info("S5 stage %s", stage["name"])
        for outer in range(stage["outer"]):
            plane_map = build_plane_map(state, lidar, setup, params)
            lidar_observations = associate_lidar(state, lidar, setup, params, plane_map)
            problem = FactorProblem(data, setup, params, quality, cameras, lidar_observations, plane_map, state)
            active = problem.layout.active(stage, state, data)
            if stage.get("vce") and outer == 0:
                variances, vce = variance_component_update(problem, state, active, params, variances)
            start = len(history)
            state = solve_lm(problem, state, active, stage["lm"], params, variances, history)
            for h in history[start:]:
                h.update(stage=stage["name"], outer=outer)
            final_problem = problem
    if final_problem is None or not np.all(active[:final_problem.layout.ext_size]):
        raise NumericalFailure("A final stage releasing all external parameters is required")
    LOG.info("S5 posterior covariance and weak-direction analysis")
    posterior = posterior_information(final_problem, state, active, variances)
    return state, posterior, final_problem.plane_map, dict(history=history, variance_components=vce)
