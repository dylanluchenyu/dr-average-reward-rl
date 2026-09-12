"""Independent reference oracles for the DR-AMDP numerical audit.

This module intentionally does not import ``robust_bellman``.  The small-state
certification path formulates the original optimization problem directly in
probability or transport variables.  The scalable path implements separate
KKT/projection derivations and returns feasible adversarial distributions that
can be checked against the original ambiguity constraints.

The implemented experiment scope is deliberately narrow: f2, and Wasserstein
order two (or another supplied order) with a discrete equidistant metric.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import brentq, linprog, minimize
from scipy.special import logsumexp, xlogy


@dataclass(frozen=True)
class RefSpec:
    name: str
    rectangularity: str
    family: str
    radius: float
    order: float = 2.0
    ground_distance: float = 1.0

    @classmethod
    def from_mapping(cls, item: dict) -> "RefSpec":
        family = str(item.get("uncertainty", item["name"].split("_", 1)[1]))
        return cls(
            name=str(item["name"]),
            rectangularity=str(item.get(
                "rectangularity", "SA" if str(item["name"]).startswith("sa_") else "S"
            )),
            family=family,
            radius=float(item["radius"]),
            order=float(item.get("wasserstein_order", item.get("order", 2.0))),
            ground_distance=float(item.get("ground_distance", 1.0)),
        )

    @property
    def is_sa(self) -> bool:
        return self.rectangularity == "SA"

    @property
    def effective_tv_radius(self) -> float:
        if self.family == "wasserstein":
            return (self.radius / self.ground_distance) ** self.order
        return self.radius


@dataclass
class LocalSolution:
    value: float
    q: np.ndarray
    cost: float
    success: bool = True
    message: str = ""
    method: str = ""


def _check_rows(p: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p, dtype=float)
    z = np.asarray(z, dtype=float)
    if p.ndim != 2 or z.shape != p.shape:
        raise ValueError("p and z must have matching (A,S) shapes")
    if np.any(p < 0) or not np.isfinite(p).all() or not np.isfinite(z).all():
        raise ValueError("non-finite or negative reference input")
    if not np.allclose(p.sum(1), 1.0, atol=2e-13, rtol=0):
        raise ValueError("reference probability rows do not sum to one")
    return p, z


def ambiguity_cost(q: np.ndarray, p: np.ndarray, family: str) -> float:
    """Evaluate the manuscript ambiguity cost, including support restrictions."""
    q, p = np.asarray(q, float), np.asarray(p, float)
    if family in {"kl", "fk"} and np.any((q > 2e-13) & (p == 0)):
        return float("inf")
    support = p > 0
    if family == "kl":
        return float(np.sum(xlogy(q[support], q[support] / p[support])))
    if family == "fk":
        return float(0.5 * np.sum((q[support] - p[support]) ** 2 / p[support]))
    if family == "tv":
        return float(0.5 * np.sum(np.abs(q - p)))
    raise ValueError(f"unsupported cost family {family}")


def _candidate_is_feasible(
    q: np.ndarray, p: np.ndarray, family: str, budget: float, atol: float = 2e-8
) -> bool:
    return bool(
        np.isfinite(q).all()
        and np.min(q) >= -atol
        and np.max(np.abs(q.sum(1) - 1)) <= atol
        and ambiguity_cost(q, p, family) <= budget + atol
        and not (family in {"kl", "fk"} and np.any((q > atol) & (p == 0)))
    )


def _direct_divergence_primal(p: np.ndarray, z: np.ndarray, family: str, budget: float) -> LocalSolution:
    """Direct S-rec KL/f2 epigraph primal in supported q entries plus t."""
    p, z = _check_rows(p, z)
    actions, size = p.shape
    support = p > 0
    centers = p[support]
    payoffs = z[support]
    action_ids = np.broadcast_to(np.arange(actions)[:, None], p.shape)[support]
    count = len(centers)
    eq = np.zeros((actions, count + 1))
    eq[action_ids, np.arange(count)] = 1
    payoff_jac = np.zeros((actions, count + 1))
    payoff_jac[action_ids, np.arange(count)] = -payoffs
    payoff_jac[:, -1] = 1

    def unpack(x: np.ndarray) -> np.ndarray:
        q = np.zeros_like(p)
        q[support] = x[:-1]
        return q

    def div(x: np.ndarray) -> float:
        q = np.maximum(x[:-1], 0)
        if family == "kl":
            return float(np.sum(xlogy(q, q / centers)))
        return float(0.5 * np.sum((q - centers) ** 2 / centers))

    def div_jac(x: np.ndarray) -> np.ndarray:
        q = np.maximum(x[:-1], 1e-300)
        if family == "kl":
            grad = np.log(q / centers) + 1
        else:
            grad = (q - centers) / centers
        return np.r_[grad, 0.0]

    constraints = [
        {"type": "eq", "fun": lambda x: eq @ x - 1, "jac": lambda x: eq},
        {"type": "ineq", "fun": lambda x: payoff_jac @ x, "jac": lambda x: payoff_jac},
        {"type": "ineq", "fun": lambda x: budget - div(x), "jac": lambda x: -div_jac(x)},
    ]
    objective_jac = np.r_[np.zeros(count), 1.0]
    nominal_t = float(np.max(np.sum(p * z, axis=1)))
    minima = np.argmin(np.where(support, z, np.inf), axis=1)
    endpoint = np.zeros_like(p)
    endpoint[np.arange(actions), minima] = 1
    starts: list[np.ndarray] = [np.r_[centers, nominal_t]]
    for fraction in (0.05, 0.25, 0.6):
        q0 = (1 - fraction) * p + fraction * endpoint
        if ambiguity_cost(q0, p, family) <= budget * 1.01 + 1e-14:
            starts.append(np.r_[q0[support], np.max(np.sum(q0 * z, axis=1))])
    lower = 1e-14 if family == "kl" else 0.0
    candidates = []
    diagnostics = []
    for start in starts:
        for ftol in (1e-10, 1e-12):
            result = minimize(
                lambda x: x[-1], start, jac=lambda x: objective_jac,
                method="SLSQP", bounds=[(lower, 1.0)] * count + [(None, None)],
                constraints=constraints, options={"ftol": ftol, "maxiter": 5000},
            )
            q = unpack(result.x)
            payoff_violation = float(np.max(np.sum(q * z, axis=1) - result.x[-1]))
            violation = max(
                float(np.max(np.abs(q.sum(1) - 1))),
                payoff_violation,
                ambiguity_cost(q, p, family) - budget,
                float(max(0.0, -np.min(q))),
            )
            diagnostics.append(f"{result.message}; ftol={ftol:.0e}; violation={violation:.3g}")
            # SLSQP may report a line-search warning at a numerically valid KKT point.
            if violation <= 2e-8:
                candidates.append((float(result.x[-1]), q, result))
    if not candidates:
        raise RuntimeError("direct divergence primal failed: " + " | ".join(diagnostics))
    successful = [item for item in candidates if item[2].success]
    value, q, result = min(successful or candidates, key=lambda item: item[0])
    return LocalSolution(value, q, ambiguity_cost(q, p, family), result.success,
                         str(result.message), f"direct-{family}-SLSQP")


def _direct_tv_primal(p: np.ndarray, z: np.ndarray, budget: float) -> LocalSolution:
    """Direct TV epigraph LP in (q, |q-p| auxiliaries, t)."""
    p, z = _check_rows(p, z)
    actions, size = p.shape
    count = p.size
    ub = np.zeros((2 * count + 1 + actions, 2 * count + 1))
    ub[:count, :count] = np.eye(count)
    ub[:count, count:2 * count] = -np.eye(count)
    ub[count:2 * count, :count] = -np.eye(count)
    ub[count:2 * count, count:2 * count] = -np.eye(count)
    ub[2 * count, count:2 * count] = 1
    eq = np.zeros((actions, 2 * count + 1))
    for action in range(actions):
        section = slice(action * size, (action + 1) * size)
        eq[action, section] = 1
        ub[2 * count + 1 + action, section] = z[action]
        ub[2 * count + 1 + action, -1] = -1
    result = linprog(
        np.r_[np.zeros(2 * count), 1.0],
        A_ub=ub,
        b_ub=np.r_[p.ravel(), -p.ravel(), 2 * budget, np.zeros(actions)],
        A_eq=eq,
        b_eq=np.ones(actions),
        bounds=[(0, None)] * (2 * count) + [(None, None)],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"direct TV LP failed: {result.message}")
    q = result.x[:count].reshape(p.shape)
    return LocalSolution(float(result.fun), q, ambiguity_cost(q, p, "tv"), True,
                         str(result.message), "direct-TV-linprog")


def _direct_transport_primal(p: np.ndarray, z: np.ndarray, spec: RefSpec, budget: float) -> LocalSolution:
    """Direct equidistant Wasserstein transport LP in xi[a,source,destination]."""
    p, z = _check_rows(p, z)
    actions, size = p.shape
    count = actions * size * size
    eq = np.zeros((actions * size, count + 1))
    ub = np.zeros((actions + 1, count + 1))
    ground_cost = spec.ground_distance ** spec.order * (1 - np.eye(size))
    for action in range(actions):
        for source in range(size):
            section = slice((action * size + source) * size,
                            (action * size + source + 1) * size)
            eq[action * size + source, section] = 1
            ub[action, section] = z[action]
            ub[-1, section] = ground_cost[source]
        ub[action, -1] = -1
    result = linprog(
        np.r_[np.zeros(count), 1.0],
        A_ub=ub,
        b_ub=np.r_[np.zeros(actions), budget],
        A_eq=eq,
        b_eq=p.ravel(),
        bounds=[(0, None)] * count + [(None, None)],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"direct transport LP failed: {result.message}")
    plan = result.x[:count].reshape(actions, size, size)
    q = plan.sum(axis=1)
    transport_cost = float(np.sum(plan * ground_cost[None, :, :]))
    return LocalSolution(float(result.fun), q, transport_cost, True,
                         str(result.message), "direct-transport-linprog")


def direct_state_primal(p: np.ndarray, z: np.ndarray, spec: RefSpec) -> LocalSolution:
    """Solve one manuscript local problem without production Bellman helpers."""
    p, z = _check_rows(p, z)
    actions = len(p)

    def joint(rows_p: np.ndarray, rows_z: np.ndarray, budget_multiplier: int) -> LocalSolution:
        if spec.family == "wasserstein":
            return _direct_transport_primal(
                rows_p, rows_z, spec, budget_multiplier * spec.radius ** spec.order
            )
        if spec.family == "tv":
            return _direct_tv_primal(rows_p, rows_z, budget_multiplier * spec.radius)
        return _direct_divergence_primal(
            rows_p, rows_z, spec.family, budget_multiplier * spec.radius
        )

    if not spec.is_sa:
        return joint(p, z, actions)
    row_answers = [joint(p[a:a + 1], z[a:a + 1], 1) for a in range(actions)]
    chosen = max(range(actions), key=lambda a: row_answers[a].value)
    answer = row_answers[chosen]
    return LocalSolution(answer.value, np.stack([row.q[0] for row in row_answers]),
                         max(row.cost for row in row_answers),
                         all(row.success for row in row_answers),
                         "; ".join(row.message for row in row_answers),
                         "SA-max-of-" + answer.method)


def _endpoint_distribution(p: np.ndarray, z: np.ndarray) -> np.ndarray:
    supported = p > 0
    minimum = np.min(np.where(supported, z, np.inf))
    mask = supported & np.isclose(z, minimum, atol=0, rtol=0)
    q = p * mask
    q /= q.sum()
    return q


def _kl_projection_cost(p: np.ndarray, z: np.ndarray, target: float) -> tuple[float, np.ndarray]:
    """Minimum KL(q||p) needed to make q@z <= target, with a primal witness."""
    support = p > 0
    ps, zs = p[support], z[support]
    mean = float(ps @ zs)
    minimum = float(np.min(zs))
    numerical_slack = 16 * np.finfo(float).eps * (1 + abs(mean) + np.max(np.abs(z)))
    if target >= mean - numerical_slack:
        return 0.0, p.copy()
    endpoint = _endpoint_distribution(p, z)
    endpoint_cost = ambiguity_cost(endpoint, p, "kl")
    if target <= minimum + 4e-15 * (1 + abs(minimum)):
        return endpoint_cost, endpoint
    span = float(np.max(zs) - minimum)
    y = (zs - minimum) / span
    target_y = (target - minimum) / span
    logp = np.log(ps)

    def tilted(beta: float) -> tuple[np.ndarray, float]:
        logw = logp - beta * y
        logz = logsumexp(logw)
        q = np.exp(logw - logz)
        return q, float(q @ y)

    at_zero = tilted(0.0)[1] - target_y
    if at_zero <= 8 * np.finfo(float).eps:
        return 0.0, p.copy()
    high = 1.0
    while tilted(high)[1] > target_y:
        high *= 2
        if high > 2.0 ** 100:
            raise RuntimeError("KL projection root did not bracket")
    beta = brentq(lambda b: tilted(b)[1] - target_y, 0.0, high,
                  xtol=2e-14, rtol=4 * np.finfo(float).eps, maxiter=300)
    qs, _ = tilted(beta)
    q = np.zeros_like(p)
    q[support] = qs
    return ambiguity_cost(q, p, "kl"), q


def _f2_projection_cost(p: np.ndarray, z: np.ndarray, target: float) -> tuple[float, np.ndarray]:
    """Weighted Euclidean projection onto the payoff halfspace and simplex."""
    mean = float(p @ z)
    supported = p > 0
    minimum = float(np.min(z[supported]))
    numerical_slack = 16 * np.finfo(float).eps * (1 + abs(mean) + np.max(np.abs(z)))
    if target >= mean - numerical_slack:
        return 0.0, p.copy()
    endpoint = _endpoint_distribution(p, z)
    if target <= minimum + 4e-15 * (1 + abs(minimum)):
        return ambiguity_cost(endpoint, p, "fk"), endpoint
    keep = supported.copy()
    for _ in range(len(p) + 1):
        mass = float(p[keep].sum())
        mu = float(p[keep] @ z[keep] / mass)
        variance = float(p[keep] @ (z[keep] - mu) ** 2 / mass)
        if variance <= 0:
            return ambiguity_cost(endpoint, p, "fk"), endpoint
        beta = (mu - target) / (mass * variance)
        ratio = 1 / mass - beta * (z - mu)
        new_keep = keep & (ratio > 0)
        if np.array_equal(new_keep, keep):
            q = np.where(keep, p * ratio, 0.0)
            q /= q.sum()
            return ambiguity_cost(q, p, "fk"), q
        keep = new_keep
    raise RuntimeError("independent f2 projection active set did not stabilize")


def _tv_projection_cost(p: np.ndarray, z: np.ndarray, target: float) -> tuple[float, np.ndarray]:
    """Minimum TV mass transfer needed to attain a payoff target."""
    mean = float(p @ z)
    minimum = float(np.min(z))
    numerical_slack = 16 * np.finfo(float).eps * (1 + abs(mean) + np.max(np.abs(z)))
    if target >= mean - numerical_slack:
        return 0.0, p.copy()
    receiver = int(np.argmin(z))
    q = p.copy()
    needed = mean - max(target, minimum)
    moved = 0.0
    for donor in np.argsort(-z):
        if donor == receiver or z[donor] <= z[receiver]:
            continue
        capacity = min(q[donor], 1.0 - q[receiver])
        take = min(capacity, needed / (z[donor] - z[receiver]))
        q[donor] -= take
        q[receiver] += take
        needed -= take * (z[donor] - z[receiver])
        moved += take
        if needed <= 5e-14 * (1 + abs(mean)):
            break
    return float(moved), q


def projection_cost(p: np.ndarray, z: np.ndarray, target: float, family: str) -> tuple[float, np.ndarray]:
    if family == "kl":
        return _kl_projection_cost(p, z, target)
    if family == "fk":
        return _f2_projection_cost(p, z, target)
    if family == "tv":
        return _tv_projection_cost(p, z, target)
    raise ValueError(f"unsupported scalable family {family}")


def _row_robust_value(p: np.ndarray, z: np.ndarray, family: str, budget: float) -> tuple[float, np.ndarray]:
    mean = float(p @ z)
    minimum = float(np.min(z[p > 0])) if family in {"kl", "fk"} else float(np.min(z))
    if budget <= 0:
        return mean, p.copy()
    endpoint_cost, endpoint = projection_cost(p, z, minimum, family)
    if budget >= endpoint_cost - 5e-14 * (1 + endpoint_cost):
        return minimum, endpoint
    value = brentq(
        lambda target: projection_cost(p, z, target, family)[0] - budget,
        minimum,
        mean,
        xtol=2e-13 * (1 + abs(mean) + abs(minimum)),
        rtol=4 * np.finfo(float).eps,
        maxiter=200,
    )
    _, q = projection_cost(p, z, value, family)
    return float(q @ z), q


def scalable_state_oracle(p: np.ndarray, z: np.ndarray, spec: RefSpec) -> LocalSolution:
    """Independent scalable oracle, calibrated against ``direct_state_primal``."""
    p, z = _check_rows(p, z)
    # The local problem is translation equivariant.  Removing one common raw
    # payoff offset keeps target-root tolerances in span units when discounted
    # values are O((1-gamma)^-1), without normalizing actions separately.
    payoff_offset = float(z[0, 0])
    z = z - payoff_offset
    family = "tv" if spec.family == "wasserstein" else spec.family
    per_action_budget = spec.effective_tv_radius if family == "tv" else spec.radius
    actions = len(p)
    if spec.is_sa:
        rows = [_row_robust_value(p[a], z[a], family, per_action_budget)
                for a in range(actions)]
        value = max(item[0] for item in rows) + payoff_offset
        q = np.stack([item[1] for item in rows])
        return LocalSolution(value, q,
                             max(ambiguity_cost(q[a], p[a], family) for a in range(actions)),
                             method="independent-row-KKT/TV-transfer")

    budget = actions * per_action_budget
    minima = np.array([
        np.min(z[a][p[a] > 0]) if family in {"kl", "fk"} else np.min(z[a])
        for a in range(actions)
    ])
    means = np.sum(p * z, axis=1)
    left, right = float(np.max(minima)), float(np.max(means))

    def total_cost(target: float, with_q: bool = False):
        pairs = [projection_cost(p[a], z[a], target, family) for a in range(actions)]
        cost = float(sum(item[0] for item in pairs))
        return (cost, np.stack([item[1] for item in pairs])) if with_q else cost

    left_cost = total_cost(left)
    if left_cost <= budget + 4e-13 * (1 + budget):
        target = left
    else:
        target = brentq(lambda t: total_cost(t) - budget, left, right,
                        xtol=2e-12 * (1 + abs(left) + abs(right)),
                        rtol=4 * np.finfo(float).eps, maxiter=200)
    used, q = total_cost(target, with_q=True)
    value = float(np.max(np.sum(q * z, axis=1))) + payoff_offset
    return LocalSolution(value, q, used, method="independent-shared-target-KKT/TV-transfer")


def reference_operator(
    value: np.ndarray, kernel: np.ndarray, reward: np.ndarray, gamma: float, spec: RefSpec
) -> tuple[np.ndarray, list[LocalSolution]]:
    """Evaluate z=R+gamma*V and solve every state local problem independently."""
    value = np.asarray(value, float)
    kernel = np.asarray(kernel, float)
    reward = np.asarray(reward, float)
    if kernel.ndim != 3 or reward.shape != kernel.shape or value.shape != (len(kernel),):
        raise ValueError("invalid reference MDP shapes")
    z = reward + gamma * value[None, None, :]
    details = [scalable_state_oracle(kernel[s], z[s], spec) for s in range(len(kernel))]
    return np.array([item.value for item in details]), details


def direct_operator(
    value: np.ndarray, kernel: np.ndarray, reward: np.ndarray, gamma: float, spec: RefSpec
) -> tuple[np.ndarray, list[LocalSolution]]:
    value = np.asarray(value, float)
    z = np.asarray(reward, float) + gamma * value[None, None, :]
    details = [direct_state_primal(np.asarray(kernel, float)[s], z[s], spec)
               for s in range(len(kernel))]
    return np.array([item.value for item in details]), details


def max_witness_violation(details: Iterable[LocalSolution], p: np.ndarray, spec: RefSpec) -> float:
    """Return a conservative raw feasibility violation for scalable witnesses."""
    worst = 0.0
    family = "tv" if spec.family == "wasserstein" else spec.family
    for state, item in enumerate(details):
        q = item.q
        worst = max(worst, float(max(0.0, -np.min(q))),
                    float(np.max(np.abs(q.sum(1) - 1))))
        if spec.is_sa:
            budget = spec.effective_tv_radius if family == "tv" else spec.radius
            worst = max(worst, max(ambiguity_cost(q[a], p[state, a], family) - budget
                                   for a in range(len(q))))
        else:
            budget = len(q) * (spec.effective_tv_radius if family == "tv" else spec.radius)
            worst = max(worst, sum(ambiguity_cost(q[a], p[state, a], family)
                                   for a in range(len(q))) - budget)
        if family in {"kl", "fk"}:
            worst = max(worst, float(np.max(np.where(p[state] == 0, q, 0))))
    return float(max(0.0, worst))
