"""Independent small-state primal solvers in q or transport variables.

These solvers are validation tools, not production Bellman implementations.
KL/f2 use scaled probability perturbations with analytical constraints; TV
uses absolute-deviation auxiliaries; Wasserstein uses source-destination
transport plans. They do not call either Bellman implementation's helpers.
"""

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import kl_div


def state_primal(p, z, spec):
    """Minimize the largest action payoff under one shared divergence budget."""
    actions, size = p.shape
    budget = actions * spec.radius
    means = (p*z).sum(1)
    if budget == 0:
        return float(means.max())
    if spec.uncertainty == "wasserstein":
        count = actions * size * size
        eq = np.zeros((actions*size, count+1))
        ub = np.zeros((actions+1, count+1))
        distances = spec.ground_distance**spec.wasserstein_order * (1-np.eye(size))
        for a in range(actions):
            for x in range(size):
                section = slice((a*size+x)*size, (a*size+x+1)*size)
                eq[a*size+x, section] = 1
                ub[a, section] = z[a]
                ub[-1, section] = distances[x]
            ub[a, -1] = -1
        result = linprog(np.r_[np.zeros(count), 1.], A_ub=ub,
                         b_ub=np.r_[np.zeros(actions), actions*spec.radius_cost],
                         A_eq=eq, b_eq=p.ravel(),
                         bounds=[(0, None)]*count+[(None, None)], method="highs")
    elif spec.uncertainty == "tv":
        count = p.size
        ub = np.zeros((2*count+1+actions, 2*count+1))
        ub[:count, :count], ub[:count, count:2*count] = np.eye(count), -np.eye(count)
        ub[count:2*count, :count], ub[count:2*count, count:2*count] = -np.eye(count), -np.eye(count)
        ub[2*count, count:2*count] = 1
        eq = np.zeros((actions, 2*count+1))
        for a in range(actions):
            eq[a, a*size:(a+1)*size] = 1
            ub[2*count+1+a, a*size:(a+1)*size] = z[a]
            ub[2*count+1+a, -1] = -1
        result = linprog(np.r_[np.zeros(2*count), 1.], A_ub=ub,
                         b_ub=np.r_[p.ravel(), -p.ravel(), 2*budget, np.zeros(actions)],
                         A_eq=eq, b_eq=np.ones(actions),
                         bounds=[(0, None)]*(2*count)+[(None, None)], method="highs")
    else:
        # q = p + scale*perturbation; t = max(nominal means) + scale*eta.
        support = p > 0
        centers, payoffs = p[support], z[support]
        action_index = np.broadcast_to(np.arange(actions)[:, None], p.shape)[support]
        scale = np.sqrt(min(budget, 1.))
        count = len(centers)
        eq = np.zeros((actions, count+1))
        eq[action_index, np.arange(count)] = 1
        ub = np.zeros_like(eq)
        ub[action_index, np.arange(count)] = -payoffs
        ub[:, -1] = 1
        rhs = (means.max()-means)/scale

        def cost(x):
            q = centers + scale*x[:-1]
            if spec.uncertainty == "fk":
                return .5*scale**2*np.sum(x[:-1]**2/centers)/budget
            return np.sum(kl_div(q, centers))/budget

        def cost_jac(x):
            if spec.uncertainty == "fk":
                grad = scale**2*x[:-1]/centers/budget
            else:
                q = np.maximum(centers+scale*x[:-1], 1e-300)
                grad = scale*np.log(q/centers)/budget
            return np.r_[grad, 0.]

        objective = np.r_[np.zeros(count), 1.]
        lower_q = np.minimum(centers, 1e-15) if spec.uncertainty == "kl" else np.zeros(count)
        constraints = [
            {"type": "eq", "fun": lambda x: eq@x, "jac": lambda x: eq},
            {"type": "ineq", "fun": lambda x: ub@x+rhs, "jac": lambda x: ub},
            {"type": "ineq", "fun": lambda x: 1-cost(x), "jac": lambda x: -cost_jac(x)},
        ]
        endpoint = np.zeros_like(p)
        endpoint[np.arange(actions), np.argmin(np.where(support, z, np.inf), axis=1)] = 1
        starts = [np.zeros(count+1)]
        for fraction in (.2, .8):
            q_start = (1-fraction)*p+fraction*endpoint
            eta = (((q_start*z).sum(1)).max()-means.max())/scale
            starts.append(np.r_[(q_start[support]-centers)/scale, eta])
        candidates, failures = [], []
        # Independently chosen starts avoid SLSQP's premature boundary stops.
        # Never accept an unsuccessful solve as the reference answer.
        for start in starts:
            for ftol in (1e-12, 1e-10):
                result = minimize(lambda x: x[-1], start, jac=lambda x: objective,
                                  method="SLSQP", bounds=list(zip((lower_q-centers)/scale,
                                                                  (1-centers)/scale))+[(None, None)],
                                  constraints=constraints, options={"ftol": ftol, "maxiter": 3000})
                violation = max(float(np.max(np.abs(eq@result.x))),
                                float(-np.min(ub@result.x+rhs)), cost(result.x)-1)
                if result.success and violation <= 1e-8:
                    candidates.append(result)
                else:
                    failures.append(f"{result.message}; violation={violation}")
        if not candidates:
            raise RuntimeError(f"primal solves failed: {failures}")
        result = min(candidates, key=lambda item: item.fun)
        return float(means.max()+scale*result.fun)
    if not result.success:
        raise RuntimeError(f"primal LP failed: {result.message}")
    return float(result.fun)


def primal_bellman_operator(value, p, r, gamma, spec):
    """Independent statewise primal formulation for every one of eight models."""
    z = r + gamma*value
    values = []
    for s in range(len(p)):
        if spec.rectangularity == "SA":
            values.append(max(state_primal(p[s, a:a+1], z[s, a:a+1], spec)
                              for a in range(p.shape[1])))
        else:
            values.append(state_primal(p[s], z[s], spec))
    return np.array(values)
