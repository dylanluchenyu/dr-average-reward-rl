from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, xlogy


@dataclass(frozen=True)
class ModelSpec:

    name: str
    rectangularity: str
    uncertainty: str
    radius: float
    f_k: float = 2.0
    wasserstein_order: float = 1.0
    ground_distance: float = 1.0

    def __post_init__(self):
        if self.rectangularity not in {"SA", "S"}:
            raise ValueError("rectangularity must be 'SA' or 'S'")
        if self.uncertainty not in {"kl", "fk", "tv", "wasserstein"}:
            raise ValueError(f"unknown uncertainty family: {self.uncertainty}")
        if not np.isfinite(self.radius) or self.radius < 0:
            raise ValueError("radius must be finite and nonnegative")
        if self.f_k != 2:
            raise ValueError("only f2 (k=2) is supported")
        if not np.isfinite(self.wasserstein_order) or self.wasserstein_order < 1:
            raise ValueError("Wasserstein order must be finite and at least 1")
        if not np.isfinite(self.ground_distance) or self.ground_distance <= 0:
            raise ValueError("ground distance must be finite and positive")

    @property
    def radius_cost(self):
        return self.radius**self.wasserstein_order if self.uncertainty == "wasserstein" else self.radius


def make_spec(model_name, radius, **parameters):
    valid = {f"{rect}_{family}" for rect in ("sa", "s")
             for family in ("kl", "fk", "tv", "wasserstein")}
    if model_name not in valid:
        raise ValueError(f"unknown model {model_name!r}; choose from {sorted(valid)}")
    return ModelSpec(
        name=model_name,
        rectangularity="SA" if model_name.startswith("sa_") else "S",
        uncertainty=model_name.split("_", 1)[1],
        radius=float(radius),
        f_k=float(parameters.get("k", 2.0)),
        wasserstein_order=float(parameters.get("order", 2.0)),
        ground_distance=float(parameters.get("ground_distance", 1.0)),
    )


def _validate_mdp_inputs(kernel, reward):
    P, r = np.asarray(kernel, dtype=float), np.asarray(reward, dtype=float)
    if P.ndim != 3 or P.shape[0] != P.shape[2] or min(P.shape) == 0:
        raise ValueError("kernel must have shape (S,A,S)")
    if not np.isfinite(P).all() or np.any(P < 0) or not np.allclose(P.sum(-1), 1, atol=1e-13, rtol=0):
        raise ValueError("kernel rows must be finite probability distributions")
    if r.shape != P.shape or not np.isfinite(r).all():
        raise ValueError("reward must be finite and have shape (S,A,S)")
    return P / P.sum(-1, keepdims=True), r


def _tv_row_bounds(p, z, radius):

    order = np.argsort(z, axis=-1)
    descending = order[:, ::-1]
    sorted_p = np.take_along_axis(p, descending, axis=-1)
    sorted_z = np.take_along_axis(z, descending, axis=-1)
    min_index = order[:, :1]
    min_p = np.take_along_axis(p, min_index, axis=-1)[:, 0]
    min_z = np.take_along_axis(z, min_index, axis=-1)[:, 0]
    mass = np.minimum(radius, 1.0 - min_p)
    removed_before = np.cumsum(sorted_p, axis=-1) - sorted_p
    removed = np.minimum(sorted_p, np.maximum(0.0, mass[:, None] - removed_before))
    answer = np.sum(p * z, axis=-1) + mass * min_z - np.sum(removed * sorted_z, axis=-1)
    padding = 64 * np.finfo(float).eps * (p.shape[-1] + 1) * (1 + np.max(np.abs(z), axis=-1))
    return answer - padding, answer + padding


def _kl_row_bounds(p, z, radius, oracle_tol):

    size = p.shape[-1]
    eps = np.finfo(float).eps
    padding = 64 * eps * (size + 1) * (1 + np.max(np.abs(z), axis=-1))
    mean = np.sum(p * z, axis=-1)
    if radius == 0:
        return mean - padding, mean + padding
    minimum = np.min(np.where(p > 0, z, np.inf), axis=-1)
    maximum = np.max(np.where(p > 0, z, -np.inf), axis=-1)
    span = maximum - minimum
    min_mass = np.sum(np.where(z == minimum[:, None], p, 0.0), axis=-1)
    endpoint_cost = -np.log(min_mass)
    endpoint = (span == 0) | (radius >= endpoint_cost + 64 * eps * (size + 1))
    lower = minimum - padding
    upper = np.where(endpoint, minimum, mean) + padding
    active = np.flatnonzero(~endpoint)
    if not len(active):
        return lower, upper

    pa, za = p[active], z[active]
    scale, shift = span[active], minimum[active]
    y = np.where(pa > 0, (za - shift[:, None]) / scale[:, None], 0.0)
    logp = np.full_like(pa, -np.inf)
    np.log(pa, out=logp, where=pa > 0)
    nominal_y = np.sum(pa * y, axis=-1)
    lo, hi = np.zeros(len(active)), np.ones(len(active))

    def evaluate(t):
        log_weights = logp - t[:, None] * y
        log_normalizer = logsumexp(log_weights, axis=-1)
        small = t < .25
        log_normalizer[small] = np.log1p(np.sum(pa[small] * np.expm1(-t[small, None] * y[small]), axis=1))
        q = np.exp(log_weights - log_normalizer[:, None])
        q /= q.sum(axis=1, keepdims=True)
        log_ratio = -t[:, None] * y - log_normalizer[:, None]
        u = np.divide(q-pa, pa, out=np.zeros_like(pa), where=pa > 0)
        term = xlogy(1+u, 1+u) - u
        tiny = np.abs(u) < .01
        v = u[tiny]
        term[tiny] = v**2 * (.5 + v * (-1/6 + v * (1/12 + v * (-1/20 + v * (1/30 + v * (-1/42 + v/56))))))
        cost = np.maximum(0., np.sum(pa * term, axis=1))
        expected_y = np.sum(q * y, axis=-1)
        cost_padding = 64 * eps * (size + 1) * (
            cost + np.sum(pa * np.abs(u), axis=-1)
        )
        alpha = np.minimum(1.0, radius / np.maximum(radius, cost + cost_padding))
        feasible_y = alpha * expected_y + (1 - alpha) * nominal_y
        primal = shift + scale * feasible_y + padding[active]
        normalizer_roundoff = np.where(small, t + np.abs(log_normalizer), 1 + np.abs(log_normalizer))
        dual_padding = padding[active] + scale * 64 * eps * (size + 1) * normalizer_roundoff / t
        dual = shift - scale * (log_normalizer + radius) / t - dual_padding
        return cost, dual, primal

    for _ in range(100):
        cost, dual, primal = evaluate(hi)
        lower[active] = np.maximum(lower[active], dual)
        upper[active] = np.minimum(upper[active], primal)
        needs_larger = cost < radius
        if not np.any(needs_larger):
            break
        lo[needs_larger] = hi[needs_larger]
        hi[needs_larger] *= 2
    else:
        raise RuntimeError("KL dual could not bracket its scalar root")

    for _ in range(100):
        if np.max(upper[active] - lower[active]) <= oracle_tol:
            return lower, upper
        midpoint = (lo + hi) / 2
        cost, dual, primal = evaluate(midpoint)
        lower[active] = np.maximum(lower[active], dual)
        upper[active] = np.minimum(upper[active], primal)
        feasible = cost <= radius
        lo = np.where(feasible, midpoint, lo)
        hi = np.where(feasible, hi, midpoint)
    raise RuntimeError(
        f"KL oracle gap {np.max(upper - lower):.3g} exceeds tolerance {oracle_tol:.3g}"
    )


def _projection(p, z, target, family):

    count, size = p.shape
    eps = np.finfo(float).eps
    mean = np.sum(p * z, axis=1)
    minimum = np.min(np.where(p > 0, z, np.inf), axis=1) if family != "tv" else z.min(1)
    q, cost, beta, psi = p.copy(), np.zeros(count), np.zeros(count), np.zeros(count)
    cost_pad, psi_pad = np.zeros(count), np.zeros(count)
    endpoint = target <= minimum
    if np.any(endpoint):
        mask = z[endpoint] == minimum[endpoint, None]
        weights = p[endpoint] * mask
        if family == "tv":
            weights[np.arange(len(weights)), np.argmax(mask, axis=1)] += 1 - weights.sum(1)
        else:
            weights /= weights.sum(1, keepdims=True)
        q[endpoint] = weights
    active = np.flatnonzero((mean > target) & ~endpoint)
    if len(active):
        pa, za, ta = p[active], z[active], target[active]
        if family == "tv":
            order = np.argsort(-za, axis=1)
            pp, zz = np.take_along_axis(pa, order, 1), np.take_along_axis(za, order, 1)
            gaps = zz - minimum[active, None]
            drops = pp * gaps
            before = np.cumsum(drops, axis=1) - drops
            needed = mean[active] - ta
            removed = np.minimum(pp, np.maximum(0, (needed[:, None] - before) / np.where(gaps > 0, gaps, 1)))
            removed[gaps == 0] = 0
            qa = pa.copy()
            np.put_along_axis(qa, order, pp - removed, 1)
            qa[np.arange(len(active)), np.argmin(za, axis=1)] += removed.sum(1)
            q[active] = qa
            last = np.max(np.where(removed > 0, np.arange(size), -1), axis=1)
            beta[active] = 1 / gaps[np.arange(len(active)), last]
            b = beta[active]
            psi[active] = b * mean[active] - np.sum(pa * np.maximum(b[:, None] * (za - minimum[active, None]) - 1, 0), 1)
            psi_pad[active] = 64 * eps * (size + 1) * (1 + np.abs(b * mean[active]))
        elif family == "fk":
            keep = pa > 0
            for _ in range(size):
                mass = np.sum(pa * keep, 1)
                mu = np.sum(pa * keep * za, 1) / mass
                variance = np.sum(pa * keep * (za - mu[:, None])**2, 1) / mass
                b = (mu - ta) / (mass * variance)
                ratio = 1 / mass[:, None] - b[:, None] * (za - mu[:, None])
                new_keep = keep & (ratio > 0)
                if np.array_equal(new_keep, keep):
                    break
                keep = new_keep
            else:
                raise RuntimeError("f2 projection active set did not stabilize")
            q[active] = np.where(keep, pa * ratio, 0)
            beta[active] = b
            base = (1 - mass) / (2 * mass)
            psi[active] = base + b * mu - .5 * b**2 * mass * variance
            psi_pad[active] = 64 * eps * (size + 1) * (np.abs(base) + np.abs(b * mu) + b**2 * mass * variance)
        else:
            scale = np.max(np.where(pa > 0, za, -np.inf), 1) - minimum[active]
            y = np.where(pa > 0, (za - mean[active, None]) / scale[:, None], 0.)
            yt = (ta - mean[active]) / scale
            logp = np.full_like(pa, -np.inf)
            np.log(pa, out=logp, where=pa > 0)

            def tilted(b):
                x = -b[:, None] * y
                normalizer = logsumexp(logp + x, axis=1)
                small = np.max(np.where(pa > 0, np.abs(x), 0), 1) < .25
                normalizer[small] = np.log1p(np.sum(pa[small] * np.expm1(x[small]), 1))
                qa = np.exp(logp + x - normalizer[:, None])
                qa /= qa.sum(1, keepdims=True)
                m = np.sum(qa * y, 1)
                var = np.sum(qa * (y - m[:, None])**2, 1)
                return qa, m, var, normalizer

            lo, hi = np.zeros(len(active)), np.ones(len(active))
            for _ in range(100):
                _, m, _, _ = tilted(hi)
                grow = m > yt
                if not np.any(grow):
                    break
                hi[grow] *= 2
            else:
                raise RuntimeError("KL payoff projection could not bracket root")
            b = .5 * hi
            for _ in range(160):
                qa, m, var, normalizer = tilted(b)
                if np.max(np.abs(m - yt)) < 2e-14:
                    break
                lo = np.where(m > yt, b, lo)
                hi = np.where(m <= yt, b, hi)
                step = b + (m - yt) / np.maximum(var, 1e-300)
                b = np.where((step > lo) & (step < hi), step, .5 * (lo + hi))
            else:
                raise RuntimeError("KL payoff projection did not converge")
            q[active], beta[active] = qa, b / scale
            psi[active] = beta[active] * mean[active] - normalizer
            psi_pad[active] = 64 * eps * (size + 1) * (np.abs(beta[active] * mean[active]) + np.abs(normalizer) + b)

    q /= q.sum(1, keepdims=True)
    if family == "tv":
        cost = .5 * np.sum(np.abs(q - p), 1)
        cost_pad = 64 * eps * (size + 1) * (1 + cost)
    else:
        u = np.divide(q - p, p, out=np.zeros_like(p), where=p > 0)
        if family == "fk":
            cost = .5 * np.sum(p * u**2, 1)
        else:
            term = xlogy(1 + u, 1 + u) - u
            small = np.abs(u) < .01
            v = u[small]
            term[small] = v**2 * (.5 + v * (-1/6 + v * (1/12 + v * (-1/20 + v * (1/30 + v * (-1/42 + v/56))))))
            cost = np.maximum(0, np.sum(p * term, 1))
        cost_pad = 64 * eps * (size + 1) * (cost + np.sum(p * np.abs(u), 1))
    return q, cost, beta, psi, cost_pad, psi_pad


def _fk_row_bounds(p, z, radius, oracle_tol):

    mean = np.sum(p * z, 1)
    padding = 128 * np.finfo(float).eps * (p.shape[1] + 1) * (1 + np.max(np.abs(z), 1))
    if radius == 0:
        return mean - padding, mean + padding
    minimum = np.min(np.where(p > 0, z, np.inf), 1)
    maximum = np.max(np.where(p > 0, z, -np.inf), 1)
    min_mass = np.sum(p * (z == minimum[:, None]), 1)
    endpoint = radius >= .5 * (1 / min_mass - 1)
    constant_payoff = maximum == minimum
    answer = minimum.copy()
    active = np.flatnonzero(~endpoint & ~constant_payoff)
    if len(active):
        pa, za = p[active], z[active]
        keep = pa > 0
        for _ in range(p.shape[1]):
            mass = np.sum(pa * keep, 1)
            mass = np.where(np.all(keep == (pa > 0), 1), 1., mass)
            mu = np.sum(pa * keep * za, 1) / mass
            var = np.sum(pa * keep * (za - mu[:, None])**2, 1) / mass
            coefficient = np.maximum(0, 2 * mass * radius - (1 - mass))
            safe_var = np.where(var > 0, var, 1.0)
            eta = np.sqrt(coefficient / safe_var)
            ratio = (1 - eta[:, None] * (za - mu[:, None])) / mass[:, None]
            new_keep = keep & (ratio > 0)
            if np.array_equal(new_keep, keep):
                break
            keep = new_keep
        else:
            raise RuntimeError("f2 worst-case active set did not stabilize")
        answer[active] = mu - np.sqrt(coefficient * var)
    return answer - padding, answer + padding


def _s_row_bounds(p, z, budget, family, oracle_tol):

    states, actions, size = p.shape
    mean = np.sum(p * z, 2)
    pad = 64 * np.finfo(float).eps * (size + 1) * (1 + np.max(np.abs(z), (1, 2)))
    if budget == 0:
        return mean.max(1) - pad, mean.max(1) + pad
    row_solver = {"kl": _kl_row_bounds, "fk": _fk_row_bounds}
    best = np.argmax(mean, axis=1)
    pp, zz = p[np.arange(states), best], z[np.arange(states), best]
    if family == "tv":
        pure_low, pure_high = _tv_row_bounds(pp, zz, budget)
    else:
        pure_low, pure_high = row_solver[family](pp, zz, budget, oracle_tol * .8)
    other = mean.copy()
    other[np.arange(states), best] = -np.inf
    done = pure_low >= other.max(1) + pad
    lower, upper = pure_low.copy(), np.maximum(pure_high, other.max(1) + pad)
    pending = np.flatnonzero(~done)
    if not len(pending):
        return lower, upper
    pa, za = p[pending], z[pending]
    ma = mean[pending]
    minimum = np.min(np.where(pa > 0, za, np.inf), 2) if family != "tv" else za.min(2)
    left, right = minimum.max(1), ma.max(1)
    flatp, flatz = pa.reshape(-1, size), za.reshape(-1, size)
    for iteration in range(80):
        target = left if iteration == 0 else .5 * (left + right)
        q, cost, beta, psi, cost_pad, psi_pad = _projection(flatp, flatz, np.repeat(target, actions), family)
        used = cost.reshape(-1, actions).sum(1)
        used_hi = (cost + cost_pad).reshape(-1, actions).sum(1)
        alpha = np.minimum(1., budget / np.maximum(budget, used_hi))
        if family == "fk":
            alpha = np.sqrt(alpha)
        feasible_q = np.repeat(alpha, actions)[:, None] * q + (1 - np.repeat(alpha, actions))[:, None] * flatp
        candidate_upper = np.sum(feasible_q * flatz, 1).reshape(-1, actions).max(1) + pad[pending]
        beta_sum = beta.reshape(-1, actions).sum(1)
        candidate_lower = minimum.max(1) - pad[pending]
        positive = beta_sum > 0
        candidate_lower[positive] = np.maximum(candidate_lower[positive],
            ((psi - psi_pad).reshape(-1, actions).sum(1)[positive] - budget) / beta_sum[positive] - pad[pending][positive])
        lower[pending] = np.maximum(lower[pending], candidate_lower)
        upper[pending] = np.minimum(upper[pending], candidate_upper)
        if np.max(upper[pending] - lower[pending]) <= oracle_tol:
            return lower, upper
        feasible = used <= budget
        right = np.where(feasible, target, right)
        if iteration:
            left = np.where(feasible, left, target)
    raise RuntimeError(f"S-rec {family} primal/dual gap {np.max(upper-lower):.3g} exceeds {oracle_tol:.3g}")


def robust_bellman_operator(value, kernel, reward, gamma, spec, dual_tol=1e-10):
    p, r = _validate_mdp_inputs(kernel, reward)
    v = np.asarray(value, dtype=float)
    if v.shape != (p.shape[0],) or not np.all(np.isfinite(v)):
        raise ValueError("value must be a finite vector with S entries")
    if not 0 <= gamma <= 1 or not np.isfinite(dual_tol) or dual_tol <= 0:
        raise ValueError("require gamma in [0,1] and finite positive dual_tol")
    offset = gamma * v[0]
    z = r + gamma * (v - v[0])[None, None, :]
    rows_p = p.reshape(-1, p.shape[-1])
    rows_z = z.reshape(rows_p.shape)
    family = spec.uncertainty
    budget = spec.radius
    if family == "wasserstein":
        family = "tv"
        budget = (spec.radius / spec.ground_distance)**spec.wasserstein_order
    if spec.rectangularity == "S":
        low, high = _s_row_bounds(p, z, p.shape[1] * budget, family, dual_tol * .9)
    elif family == "kl":
        low, high = _kl_row_bounds(rows_p, rows_z, budget, dual_tol * .9)
    elif family == "fk":
        low, high = _fk_row_bounds(rows_p, rows_z, budget, dual_tol * .9)
    else:
        low, high = _tv_row_bounds(rows_p, rows_z, budget)
    shift_padding = 8 * np.finfo(float).eps * (
        1 + abs(offset) + np.maximum(np.abs(low), np.abs(high))
    )
    low, high = low + offset - shift_padding, high + offset + shift_padding
    gap = float(np.max(high - low))
    if not np.isfinite(low).all() or not np.isfinite(high).all() or gap > dual_tol or np.any(low > high):
        raise RuntimeError(f"oracle bounds failed: gap={gap:.3g}, tolerance={dual_tol:.3g}")
    if spec.rectangularity == "SA":
        low = low.reshape(p.shape[:2]).max(axis=1)
        high = high.reshape(p.shape[:2]).max(axis=1)
    return (low + high) / 2


@dataclass(frozen=True)
class RobustDiscountedValueSolution:

    value: np.ndarray
    scaled_value: np.ndarray
    residual: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class RobustAverageRewardSolution:

    gain: float
    bias: np.ndarray
    residual: float
    iterations: int
    converged: bool


def solve_robust_discounted_value(kernel, reward, gamma, spec, tolerance=1e-8,
                                  dual_tol=1e-10, max_iterations=10000):
    P, r = _validate_mdp_inputs(kernel, reward)
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0,1)")
    if not 0 < dual_tol < tolerance or max_iterations < 1:
        raise ValueError("require 0 < dual_tol < tolerance and max_iterations >= 1")
    h = np.zeros(len(P))
    for iteration in range(1, max_iterations + 1):
        bellman_h = robust_bellman_operator(h, P, r, gamma, spec, dual_tol)
        increment = bellman_h - h
        constant = float((increment.min() + increment.max()) / 2)
        relative_residual = float(np.max(np.abs(increment - constant)))
        value = h + constant / (1 - gamma)
        scaled_value = (1 - gamma) * h + constant
        if relative_residual <= tolerance or iteration == max_iterations:
            bellman_value = robust_bellman_operator(value, P, r, gamma, spec, dual_tol)
            full_residual = float(np.max(np.abs(bellman_value - value)))
            residual = max(relative_residual, full_residual)
            converged = residual <= tolerance
            if converged or iteration == max_iterations:
                return RobustDiscountedValueSolution(
                    value, scaled_value, residual, iteration, converged)
        h = bellman_h - bellman_h[0]


def solve_nonrobust_discounted_value(kernel, reward, gamma, tolerance=1e-8,
                                     max_iterations=10000):
    P, r = _validate_mdp_inputs(kernel, reward)
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0,1)")
    if not np.isfinite(tolerance) or tolerance <= 0 or max_iterations < 1:
        raise ValueError("require finite positive tolerance and max_iterations >= 1")
    mean_reward = np.sum(P * r, axis=2)
    H = np.zeros(len(P))
    for iteration in range(1, max_iterations + 1):
        bellman_H = np.max(mean_reward + gamma * (P @ H), axis=1)
        increment = bellman_H - H
        constant = float((increment.min() + increment.max()) / 2)
        relative_residual = float(np.max(np.abs(increment - constant)))
        V = H + constant / (1 - gamma)
        scaled_V = (1 - gamma) * H + constant
        if relative_residual <= tolerance or iteration == max_iterations:
            bellman_V = np.max(mean_reward + gamma * (P @ V), axis=1)
            residual = max(relative_residual, float(np.max(np.abs(bellman_V - V))))
            converged = residual <= tolerance
            if converged or iteration == max_iterations:
                return RobustDiscountedValueSolution(V, scaled_V, residual, iteration, converged)
        H = bellman_H - bellman_H[0]


def solve_robust_average_reward(kernel, reward, spec, tolerance=1e-8,
                                dual_tol=1e-10, max_iterations=10000):
    P, r = _validate_mdp_inputs(kernel, reward)
    if not 0 < dual_tol < tolerance or max_iterations < 1:
        raise ValueError("require 0 < dual_tol < tolerance and max_iterations >= 1")
    u_iterate = np.zeros(len(P))
    for iteration in range(1, max_iterations + 1):
        u_previous = u_iterate
        u_iterate = robust_bellman_operator(u_previous, P, r, 1., spec, dual_tol)
        increment = u_iterate - u_previous
        change = float(np.ptp(increment))
        if change <= tolerance or iteration == max_iterations:
            g = float((increment.min() + increment.max()) / 2)
            u = u_iterate - u_iterate[0]
            bellman_value = robust_bellman_operator(u, P, r, 1., spec, dual_tol)
            residual = float(np.max(np.abs(bellman_value - u - g)))
            converged = change <= tolerance and residual <= tolerance
            if converged or iteration == max_iterations:
                return RobustAverageRewardSolution(g, u, residual, iteration, converged)
