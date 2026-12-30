import numpy as np
import pytest
from scipy.optimize import linprog, minimize
from scipy.special import xlogy

from robust_bellman import (
    robust_bellman_operator, make_spec, solve_robust_average_reward,
    solve_robust_discounted_value, solve_nonrobust_discounted_value,
)
from tests.two_state_reference import (
    sa_effective_probability, s_effective_probability, solve_average, solve_discounted,
)
from validation.two_state_fixture import TwoStateInstance as HardInstance

MODELS = [f"{rect}_{kind}" for rect in ("sa", "s") for kind in ("kl", "fk", "tv", "wasserstein")]


@pytest.mark.parametrize("gamma", [0., .9, 1 - 1 / np.sqrt(100000)])
@pytest.mark.parametrize("multichain", [False, True])
def test_nonrobust_discounted_solution_against_independent_lp(gamma, multichain):
    rng = np.random.default_rng(817)
    P = rng.dirichlet(np.ones(3), size=(3, 2))
    r = rng.uniform(-.2, 1., size=P.shape)
    if multichain:
        P[1] = [0., 1., 0.]
        P[2] = [0., 0., 1.]
    matrix = gamma * P - np.eye(3)[:, None, :]
    reference = linprog(np.ones(3), A_ub=matrix.reshape(-1, 3),
                        b_ub=-np.sum(P*r, axis=2).ravel(), bounds=(None, None), method="highs")
    assert reference.success
    solution = solve_nonrobust_discounted_value(P, r, gamma, tolerance=1e-10)
    assert solution.converged and solution.residual <= 1e-10
    np.testing.assert_allclose(solution.value, reference.x, rtol=0, atol=2e-10/(1-gamma))
    np.testing.assert_allclose(solution.scaled_value, (1-gamma)*reference.x, rtol=0, atol=2e-10)
    residual = np.max(np.abs(np.max(np.sum(P*(r+gamma*solution.value), axis=2), axis=1)-solution.value))
    assert residual <= 1.01e-10


def test_nonrobust_reports_failure_when_iteration_limit_is_reached():
    P = np.broadcast_to(np.eye(2)[:, None, :], (2, 2, 2)).copy()
    r = np.broadcast_to(np.array([0., 1.])[:, None, None], P.shape)
    solution = solve_nonrobust_discounted_value(P, r, .9, max_iterations=1)
    assert not solution.converged
    assert solution.residual > 1e-8

def _one_row(p, z, model, radius):

    kernel = np.broadcast_to(np.asarray(p), (len(p), 1, len(p)))
    reward = np.broadcast_to(np.asarray(z), kernel.shape)
    value = robust_bellman_operator(
        np.zeros(len(p)), kernel, reward, 1.0, make_spec(model, radius)
    )
    return value[0]


@pytest.mark.parametrize("model", MODELS)
def test_general_zero_radius_and_transition_reward(model):
    rng = np.random.default_rng(120)
    p = rng.dirichlet(np.ones(4), size=(4, 3))
    reward = rng.uniform(size=(4, 3, 4))
    value = rng.normal(size=4)
    actual = robust_bellman_operator(value, p, reward, .97, make_spec(model, 0))
    expected = np.max(np.sum(p * (reward + .97 * value), axis=-1), axis=-1)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("radius", [.01, .2, .8, 1.0])
def test_tv_against_independent_linear_program(radius):
    p = np.array([.1, 0, .2, .7])
    z = np.array([.3, -.5, 1.2, .7])
    size = len(p)
    inequality = np.block([[np.eye(size), -np.eye(size)],
                           [-np.eye(size), -np.eye(size)],
                           [np.zeros((1, size)), np.ones((1, size))]])
    rhs = np.concatenate([p, -p, [2 * radius]])
    oracle = linprog(np.r_[z, np.zeros(size)], A_ub=inequality, b_ub=rhs,
                     A_eq=np.r_[np.ones(size), np.zeros(size)][None, :],
                     b_eq=[1], bounds=(0, None), method="highs")
    assert oracle.success
    actual = _one_row(p, z, "sa_tv", radius)
    assert actual == pytest.approx(oracle.fun, abs=1e-10)


@pytest.mark.parametrize("radius", [.0003, .01, .2, 2.0])
def test_kl_against_independent_constrained_primal(radius):
    p = np.array([.13, .24, .28, .35])
    z = np.array([.1, 1.0, .6, .4])
    endpoint = np.zeros(len(p))
    endpoint[np.argmin(z)] = 1
    candidates = []
    for start in [p, .99 * endpoint + .01 * p]:
        result = minimize(
            lambda q: q @ z, start, jac=lambda q: z, method="SLSQP", bounds=[(1e-15, 1)] * len(p),
            constraints=[{"type": "eq", "fun": lambda q: q.sum() - 1,
                          "jac": lambda q: np.ones_like(q)},
                         {"type": "ineq", "fun": lambda q: radius - np.sum(xlogy(q, q / p)),
                          "jac": lambda q: -np.log(q / p) - 1}],
            options={"ftol": 1e-13, "maxiter": 2000},
        )
        if result.success and np.sum(xlogy(result.x, result.x / p)) <= radius + 1e-9:
            candidates.append(result)
    assert candidates
    oracle = min(candidates, key=lambda result: result.fun)
    actual = _one_row(p, z, "sa_kl", radius)
    assert actual == pytest.approx(oracle.fun, abs=2e-7)


def test_zero_support_is_preserved_only_by_kl():
    assert _one_row([1, 0], [1, 0], "sa_kl", .2) == pytest.approx(1)
    assert _one_row([1, 0], [1, 0], "sa_tv", .2) == pytest.approx(.8)


def test_kl_endpoint_with_tied_minimum_and_zero_support():
    actual = _one_row([.3, .3, .4, 0], [0, 0, 1, -1], "sa_kl", -np.log(.6))
    assert actual == pytest.approx(0, abs=1e-10)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("delta", [1e-8, 1e-4, .01, .2, 2.])
@pytest.mark.parametrize("probabilities", [
    [.01, .2, .6, .95],
    [0., .2, .6, .95],
    [1e-5, .01, .2, .8],
    [.3, .3, .7, .7],
    [1., .2, .6, .95],
])
def test_asymmetric_actions_against_binary_primal(model, delta, probabilities):
    p_state0 = np.asarray(probabilities)
    P = np.broadcast_to(np.column_stack([p_state0, 1 - p_state0]), (2, 4, 2))
    spec = make_spec(model, delta)
    primal_solver = sa_effective_probability if spec.rectangularity == "SA" else s_effective_probability
    expected = primal_solver(p_state0, spec, "low")
    actual = robust_bellman_operator(np.array([1., 0.]), P, np.zeros(P.shape), 1., spec)
    np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=0)


@pytest.mark.parametrize("model", MODELS)
def test_full_discounted_bellman_residual(model):
    instance = HardInstance(.1)
    spec = make_spec(model, .01)
    solution = solve_robust_discounted_value(instance.transition, instance.reward,
                                        .8, spec, tolerance=1e-9)
    bellman_value = robust_bellman_operator(solution.value, instance.transition,
                                     instance.reward, .8, spec)
    checked = np.max(np.abs(bellman_value - solution.value))
    assert solution.converged
    assert checked == pytest.approx(solution.residual, abs=1e-12)


@pytest.mark.parametrize("model", MODELS)
def test_transition_reward_must_not_be_frozen_as_nominal_expectation(model):
    p = np.full((2, 1, 2), .5)
    reward = np.broadcast_to([0.0, 1.0], p.shape)
    correct = solve_robust_discounted_value(p, reward, .8, make_spec(model, .05))
    frozen = solve_robust_discounted_value(p, np.full(p.shape, .5), .8, make_spec(model, .05))
    assert correct.converged and frozen.converged
    assert correct.scaled_value[0] < frozen.scaled_value[0] - .001


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("p", [.1, .5, .9])
def test_general_solver_agrees_with_unchanged_hard_instance(model, p):
    instance = HardInstance(p)
    spec = make_spec(model, .01)
    average = solve_robust_average_reward(instance.transition, instance.reward, spec,
                                    tolerance=1e-9)
    old_average = solve_average(instance.transition, instance.reward[:, 0, 0], spec)
    assert average.converged
    assert average.gain == pytest.approx(old_average.gain, abs=2e-8)
    assert average.residual < 1e-9
    discounted = solve_robust_discounted_value(instance.transition, instance.reward,
                                          .8, spec, tolerance=1e-9)
    old_discounted = solve_discounted(instance.transition, instance.reward[:, 0, 0], .8, spec)
    assert discounted.converged
    assert np.max(np.abs(discounted.scaled_value - old_discounted.scaled_value)) <= 2e-8
    assert discounted.residual < 1e-9


def test_nominal_discounted_matches_dense_linear_algebra():
    rng = np.random.default_rng(521)
    p = rng.dirichlet(np.ones(5), size=(5, 1))
    reward = rng.uniform(size=p.shape)
    gamma = .99
    result = solve_robust_discounted_value(p, reward, gamma, make_spec("sa_kl", 0), tolerance=1e-10,
                                      dual_tol=1e-12)
    expected = np.linalg.solve(np.eye(5) - gamma * p[:, 0, :],
                               np.sum(p[:, 0, :] * reward[:, 0, :], axis=-1))
    assert result.converged
    assert np.max(np.abs(result.scaled_value - (1 - gamma) * expected)) < 1e-10


def test_discounted_solver_recovers_value_from_first_centered_update():
    instance = HardInstance(.1)
    spec = make_spec("sa_kl", 0)
    update = robust_bellman_operator(
        np.zeros(2), instance.transition, instance.reward, .9, spec
    )
    constant = (update.min() + update.max()) / 2
    result = solve_robust_discounted_value(
        instance.transition, instance.reward, .9, spec, max_iterations=1
    )
    np.testing.assert_allclose(result.value, np.full(2, constant / (1 - .9)))
    np.testing.assert_allclose(result.scaled_value, np.full(2, constant))
    assert not result.converged


def test_average_solver_starts_with_a_direct_relative_value_update():
    instance = HardInstance(.1)
    spec = make_spec("sa_kl", 0)
    expected = robust_bellman_operator(
        np.zeros(2), instance.transition, instance.reward, 1.0, spec
    )
    result = solve_robust_average_reward(
        instance.transition, instance.reward, spec, max_iterations=1
    )
    np.testing.assert_allclose(result.bias, expected - expected[0])
    assert not result.converged


@pytest.mark.parametrize("model", MODELS)
def test_general_radius_monotonicity(model):
    small_radius = _one_row([.1, .2, .7], [.2, .9, .1], model, .01)
    large_radius = _one_row([.1, .2, .7], [.2, .9, .1], model, .1)
    assert large_radius < small_radius


def test_nonconvergence_is_reported():
    instance = HardInstance(.1)
    result = solve_robust_average_reward(instance.transition, instance.reward,
                                    make_spec("sa_tv", .01), max_iterations=1)
    assert not result.converged
    discounted = solve_robust_discounted_value(
        instance.transition, instance.reward, .9, make_spec("sa_tv", .01), max_iterations=1)
    assert not discounted.converged


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("reward_value", [-.4, 0., 1.25])
@pytest.mark.parametrize("gamma", [0., .9, 1.])
def test_direct_iteration_with_constant_rewards(model, reward_value, gamma):
    p = np.full((3, 2, 3), 1/3)
    r = np.full(p.shape, reward_value)
    spec = make_spec(model, .05)
    if gamma == 1:
        result = solve_robust_average_reward(p, r, spec)
        assert result.gain == pytest.approx(reward_value, abs=1e-10)
        np.testing.assert_array_equal(result.bias, np.zeros(3))
        assert result.iterations == 1
    else:
        result = solve_robust_discounted_value(p, r, gamma, spec)
        np.testing.assert_allclose(result.value, reward_value/(1-gamma), atol=1e-7, rtol=0)
        np.testing.assert_allclose(result.scaled_value, reward_value, atol=1e-8, rtol=0)
    assert result.converged
    assert result.residual <= 1e-8


def test_periodic_average_iteration_does_not_report_false_convergence():
    p = np.array([[[0., 1.]], [[1., 0.]]])
    r = np.broadcast_to(np.array([0., 1.])[:, None, None], p.shape)
    result = solve_robust_average_reward(p, r, make_spec("sa_tv", 0.), max_iterations=7)
    assert not result.converged
    assert result.iterations == 7
    assert result.gain == .5
    assert result.residual == .5
    np.testing.assert_array_equal(result.bias, [0., 1.])


@pytest.mark.parametrize("average", [False, True])
@pytest.mark.parametrize("parameters", [
    {"dual_tol": 0.}, {"dual_tol": 1e-8}, {"tolerance": 0.}, {"max_iterations": 0},
])
def test_solvers_reject_invalid_accuracy_settings(average, parameters):
    instance = HardInstance(.1)
    spec = make_spec("sa_kl", .01)
    solver = solve_robust_average_reward if average else solve_robust_discounted_value
    args = (spec,) if average else (.9, spec)
    with pytest.raises(ValueError, match="dual_tol < tolerance"):
        solver(instance.transition, instance.reward, *args, **parameters)


@pytest.mark.parametrize("gamma", [-.1, 1., np.nan, np.inf])
def test_discounted_solver_rejects_invalid_gamma(gamma):
    instance = HardInstance(.1)
    with pytest.raises(ValueError, match="gamma must be"):
        solve_robust_discounted_value(instance.transition, instance.reward, gamma,
                                      make_spec("sa_kl", .01))


@pytest.mark.parametrize("model", MODELS)
def test_zero_support_all_models(model):
    actual = _one_row([1, 0], [1, 0], model, .2)
    expected = 1 if model.endswith(("kl", "fk")) else (.96 if model.endswith("wasserstein") else .8)
    assert actual == pytest.approx(expected, abs=1e-8)


def test_s_randomized_strategy_is_necessary():
    p = np.broadcast_to([[.4, .6], [.5, .5]], (2, 2, 2))
    r = np.broadcast_to([0., 1.], p.shape)
    actual = robust_bellman_operator(np.zeros(2), p, r, 1, make_spec("s_tv", .1))
    np.testing.assert_allclose(actual, .45, atol=1e-10, rtol=0)
    sa = robust_bellman_operator(np.zeros(2), p, r, 1, make_spec("sa_tv", .1))
    assert np.all(sa > .49)


@pytest.mark.parametrize("rect", ["sa", "s"])
def test_w2_is_tv_with_squared_radius(rect):
    rng = np.random.default_rng(736)
    p = rng.dirichlet(np.ones(4), size=(4, 3))
    r = rng.uniform(size=p.shape)
    v = rng.uniform(size=4)
    w = robust_bellman_operator(v, p, r, .99, make_spec(rect + "_wasserstein", .2))
    tv = robust_bellman_operator(v, p, r, .99, make_spec(rect + "_tv", .2**2))
    np.testing.assert_allclose(w, tv, atol=1e-9, rtol=0)


@pytest.mark.parametrize("kind", ["kl", "fk", "tv"])
@pytest.mark.parametrize("radius", [.01, .1, .7])
def test_s_against_independent_primal(kind, radius):
    p = np.array([[.2, .5, .3], [.4, .2, .4]])
    z = np.array([[.1, .8, .4], [.9, .2, .3]])
    a, size = p.shape
    def cost(q):
        if kind == "kl":
            return np.sum(xlogy(q, q / p))
        if kind == "fk":
            return .5 * np.sum((q - p)**2 / p)
        return .5 * np.abs(q - p).sum()
    constraints = [
        {"type": "eq", "fun": lambda x: x[:-1].reshape(p.shape).sum(1) - 1},
        {"type": "ineq", "fun": lambda x: x[-1] - (x[:-1].reshape(p.shape) * z).sum(1)},
        {"type": "ineq", "fun": lambda x: a * radius - cost(x[:-1].reshape(p.shape))},
    ]
    oracle = minimize(lambda x: x[-1], np.r_[p.ravel(), (p*z).sum(1).max()],
                      method="SLSQP", bounds=[(1e-14, 1)] * p.size + [(None, None)],
                      constraints=constraints, options={"ftol": 1e-12, "maxiter": 3000})
    if kind == "tv":
        d = p.size
        inequality = np.zeros((2*d + 1 + a, 2*d+1))
        inequality[:d, :d], inequality[:d, d:2*d] = np.eye(d), -np.eye(d)
        inequality[d:2*d, :d], inequality[d:2*d, d:2*d] = -np.eye(d), -np.eye(d)
        inequality[2*d, d:2*d] = 1
        eq = np.zeros((a, 2*d+1))
        for i in range(a):
            eq[i, i*size:(i+1)*size] = 1
            inequality[2*d+1+i, i*size:(i+1)*size] = z[i]
            inequality[2*d+1+i, -1] = -1
        oracle = linprog(np.r_[np.zeros(2*d), 1.], A_ub=inequality,
                         b_ub=np.r_[p.ravel(), -p.ravel(), 2*a*radius, np.zeros(a)],
                         A_eq=eq, b_eq=np.ones(a), bounds=[(0,None)]*(2*d)+[(None,None)], method="highs")
    assert oracle.success, oracle.message
    kernel = np.broadcast_to(p, (size, a, size))
    reward = np.broadcast_to(z, kernel.shape)
    actual = robust_bellman_operator(np.zeros(size), kernel, reward, 1, make_spec("s_"+kind, radius))
    assert actual[0] == pytest.approx(oracle.fun, abs=2e-7)


@pytest.mark.parametrize("radius", [.001, .1, .8, 4.])
def test_sa_f2_against_independent_primal(radius):
    p, z = np.array([.1, .2, .7]), np.array([.1, .8, .5])
    oracle = minimize(lambda q: q@z, p, method="SLSQP", bounds=[(0,1)]*3,
        constraints=[{"type":"eq", "fun":lambda q:q.sum()-1},
                     {"type":"ineq", "fun":lambda q:radius-.5*np.sum((q-p)**2/p)}],
        options={"ftol":1e-13, "maxiter":1000})
    assert oracle.success
    actual = _one_row(p, z, "sa_fk", radius)
    assert actual == pytest.approx(oracle.fun, abs=2e-7)


@pytest.mark.parametrize("rect", ["sa", "s"])
def test_f2_operator_against_primal(rect):
    p = np.array([[.2, .5, .3], [.4, .2, .4]])
    z = np.array([[.1, .8, .4], [.9, .2, .3]])
    radius = .1
    actions, size = p.shape

    def divergence(q, center):
        return .5 * np.sum((q-center)**2 / center)

    if rect == "sa":
        answers = []
        for center, payoff in zip(p, z):
            result = minimize(lambda q: q @ payoff, center, method="SLSQP",
                              bounds=[(0, 1)] * size, constraints=[
                                  {"type": "eq", "fun": lambda q: q.sum() - 1},
                                  {"type": "ineq", "fun": lambda q: radius - divergence(q, center)},
                              ], options={"ftol": 1e-12, "maxiter": 2000})
            assert result.success, result.message
            answers.append(result.fun)
        expected = max(answers)
    else:
        result = minimize(lambda x: x[-1], np.r_[p.ravel(), 1.], method="SLSQP",
                          bounds=[(0, 1)] * p.size + [(None, None)], constraints=[
                              {"type": "eq", "fun": lambda x: x[:-1].reshape(p.shape).sum(1) - 1},
                              {"type": "ineq", "fun": lambda x: x[-1] - (x[:-1].reshape(p.shape) * z).sum(1)},
                              {"type": "ineq", "fun": lambda x: actions * radius - divergence(x[:-1].reshape(p.shape), p)},
                          ], options={"ftol": 1e-12, "maxiter": 2000})
        assert result.success, result.message
        expected = result.fun
    kernel = np.broadcast_to(p, (size, actions, size))
    reward = np.broadcast_to(z, kernel.shape)
    actual = robust_bellman_operator(np.zeros(size), kernel, reward, 1, make_spec(rect + "_fk", radius))
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0)


@pytest.mark.parametrize("rect", ["sa", "s"])
@pytest.mark.parametrize("order,distance", [(1., 2.), (2., .7), (3., 1.4)])
def test_wasserstein_operator_against_transport_primal(rect, order, distance):
    p = np.array([[.2, 0., .8], [.4, .2, .4]])
    z = np.array([[.3, -.2, .8], [.9, .2, .3]])
    radius = .25
    actions, size = p.shape
    cost = distance**order * (1 - np.eye(size))

    def transport_primal(centers, payoffs):
        a_count = len(centers)
        count = a_count * size * size
        equality = np.zeros((a_count * size, count + 1))
        inequality = np.zeros((a_count + 1, count + 1))
        for a in range(a_count):
            for x in range(size):
                start = (a * size + x) * size
                equality[a * size + x, start:start + size] = 1
                inequality[a, start:start + size] = payoffs[a]
                inequality[-1, start:start + size] = cost[x]
            inequality[a, -1] = -1
        result = linprog(np.r_[np.zeros(count), 1.],
                         A_ub=inequality, b_ub=np.r_[np.zeros(a_count), a_count * radius**order],
                         A_eq=equality, b_eq=centers.ravel(),
                         bounds=[(0, None)] * count + [(None, None)], method="highs")
        assert result.success, result.message
        return result.fun

    expected = (max(transport_primal(p[a:a+1], z[a:a+1]) for a in range(actions))
                if rect == "sa" else transport_primal(p, z))
    kernel = np.broadcast_to(p, (size, actions, size))
    reward = np.broadcast_to(z, kernel.shape)
    spec = make_spec(rect + "_wasserstein", radius, order=order, ground_distance=distance)
    actual = robust_bellman_operator(np.zeros(size), kernel, reward, 1, spec)
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)


def test_high_discount_direct_solver_against_closed_form():
    instance = HardInstance(.1)
    spec = make_spec("sa_kl", .01)
    actual = solve_robust_discounted_value(instance.transition, instance.reward, .996, spec, tolerance=1e-9)
    expected = solve_discounted(instance.transition, instance.reward[:, 0, 0], .996, spec)
    assert actual.converged
    np.testing.assert_allclose(actual.scaled_value, expected.scaled_value, atol=2e-8, rtol=0)


@pytest.mark.parametrize("shape", [(), (2,), (2, 2), (2, 1, 2)])
def test_reward_shape_is_not_implicitly_broadcast(shape):
    instance = HardInstance(.1)
    with pytest.raises(ValueError, match=r"shape \(S,A,S\)"):
        robust_bellman_operator(np.zeros(2), instance.transition, np.ones(shape), .9, make_spec("sa_kl", 0))
