"""多状态补充接口的防错题；不改变原 hard-instance 的测试和结果。

其中 LP/SLSQP 是独立的 primal 解法，用来核对新接口的最坏分布计算。
"""

import numpy as np
import pytest
from scipy.optimize import linprog, minimize
from scipy.special import xlogy

from dr_rl_empirical import (
    general_backup_bounds, make_spec, solve_average, solve_average_general,
    solve_discounted, solve_discounted_general,
)
from hard_instance import HardInstance


def _one_row(p, z, model, radius):
    """把一个 distribution 的小问题广播为合法 S 状态单 action MDP。"""

    kernel = np.broadcast_to(np.asarray(p), (len(p), 1, len(p)))
    reward = np.broadcast_to(np.asarray(z), kernel.shape)
    low, high, gap = general_backup_bounds(
        np.zeros(len(p)), kernel, reward, 1.0, make_spec(model, radius)
    )
    assert gap <= 1e-10
    return low[0], high[0]


@pytest.mark.parametrize("model", ["sa_kl", "sa_tv"])
def test_general_zero_radius_and_transition_reward(model):
    rng = np.random.default_rng(120)
    p = rng.dirichlet(np.ones(4), size=(4, 3))
    reward = rng.uniform(size=(4, 3, 4))
    value = rng.normal(size=4)
    low, high, _ = general_backup_bounds(value, p, reward, .97, make_spec(model, 0))
    expected = np.max(np.sum(p * (reward + .97 * value), axis=-1), axis=-1)
    assert np.all(low <= expected)
    assert np.all(expected <= high)
    assert np.max(high - low) < 1e-10


@pytest.mark.parametrize("radius", [.01, .2, .8, 1.0])
def test_tv_against_independent_linear_program(radius):
    p = np.array([.1, 0, .2, .7])
    z = np.array([.3, -.5, 1.2, .7])
    size = len(p)
    # LP variables 是 (q, u)，约束 -u <= q-p <= u、sum(u)<=2*radius。
    inequality = np.block([[np.eye(size), -np.eye(size)],
                           [-np.eye(size), -np.eye(size)],
                           [np.zeros((1, size)), np.ones((1, size))]])
    rhs = np.concatenate([p, -p, [2 * radius]])
    oracle = linprog(np.r_[z, np.zeros(size)], A_ub=inequality, b_ub=rhs,
                     A_eq=np.r_[np.ones(size), np.zeros(size)][None, :],
                     b_eq=[1], bounds=(0, None), method="highs")
    assert oracle.success
    low, high = _one_row(p, z, "sa_tv", radius)
    assert low - 1e-12 <= oracle.fun <= high + 1e-12


@pytest.mark.parametrize("radius", [.0003, .01, .2, 2.0])
def test_kl_against_independent_constrained_primal(radius):
    p = np.array([.13, .24, .28, .35])
    z = np.array([.1, 1.0, .6, .4])
    # SLSQP 靠近 simplex 边界时可能提前停止；用两个独立初值核对较优可行解。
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
    low, high = _one_row(p, z, "sa_kl", radius)
    # SLSQP 的精度低于 primal/dual 夹逼本身；这里独立核对到 2e-7。
    assert low - 2e-7 <= oracle.fun <= high + 2e-7


def test_zero_support_is_preserved_only_by_kl():
    kl_low, kl_high = _one_row([1, 0], [1, 0], "sa_kl", .2)
    tv_low, tv_high = _one_row([1, 0], [1, 0], "sa_tv", .2)
    assert kl_low <= 1 <= kl_high
    assert tv_low <= .8 <= tv_high


def test_kl_endpoint_with_tied_minimum_and_zero_support():
    low, high = _one_row([.3, .3, .4, 0], [0, 0, 1, -1], "sa_kl", -np.log(.6))
    assert low <= 0 <= high
    assert high - low < 1e-10


@pytest.mark.parametrize("model", ["sa_kl", "sa_tv"])
def test_full_discounted_bellman_check_includes_constant_recovery(model):
    instance = HardInstance(.1)
    spec = make_spec(model, .01)
    solution = solve_discounted_general(instance.transition, instance.state_reward,
                                        .996, spec, tolerance=1e-9)
    low, high, _ = general_backup_bounds(solution.value, instance.transition,
                                         instance.state_reward, .996, spec)
    checked = max(np.max(high - solution.value), np.max(solution.value - low))
    assert checked <= solution.residual


@pytest.mark.parametrize("model", ["sa_kl", "sa_tv"])
def test_transition_reward_must_not_be_frozen_as_nominal_expectation(model):
    p = np.full((2, 1, 2), .5)
    reward = np.broadcast_to([0.0, 1.0], p.shape)
    correct = solve_discounted_general(p, reward, .99, make_spec(model, .05))
    frozen = solve_discounted_general(p, np.full((2, 1), .5), .99, make_spec(model, .05))
    assert correct.converged and frozen.converged
    assert correct.scaled_value[0] < frozen.scaled_value[0] - .04


@pytest.mark.parametrize("model", ["sa_kl", "sa_tv"])
@pytest.mark.parametrize("p", [.1, .5, .9])
def test_general_solver_agrees_with_unchanged_hard_instance(model, p):
    instance = HardInstance(p)
    spec = make_spec(model, .01)
    average = solve_average_general(instance.transition, instance.state_reward, spec,
                                    tolerance=1e-9)
    old_average = solve_average(instance.transition, instance.state_reward, spec)
    assert average.converged
    assert average.gain_lower <= old_average.gain <= average.gain_upper
    assert average.residual < 1e-9
    discounted = solve_discounted_general(instance.transition, instance.state_reward,
                                          .996, spec, tolerance=1e-9)
    old_discounted = solve_discounted(instance.transition, instance.state_reward, .996, spec)
    assert discounted.converged
    assert np.max(np.abs(discounted.scaled_value - old_discounted.scaled_value)) <= 1.1e-9
    assert discounted.residual < 1e-9


def test_nominal_discounted_matches_dense_linear_algebra():
    rng = np.random.default_rng(521)
    p = rng.dirichlet(np.ones(5), size=(5, 1))
    reward = rng.uniform(size=p.shape)
    gamma = .99
    result = solve_discounted_general(p, reward, gamma, make_spec("sa_kl", 0), tolerance=1e-10,
                                      oracle_tol=1e-12)
    expected = np.linalg.solve(np.eye(5) - gamma * p[:, 0, :],
                               np.sum(p[:, 0, :] * reward[:, 0, :], axis=-1))
    assert result.converged
    assert np.max(np.abs(result.scaled_value - (1 - gamma) * expected)) < 1e-10


@pytest.mark.parametrize("model", ["sa_kl", "sa_tv"])
def test_general_radius_monotonicity(model):
    low1, high1 = _one_row([.1, .2, .7], [.2, .9, .1], model, .01)
    low2, high2 = _one_row([.1, .2, .7], [.2, .9, .1], model, .1)
    assert high2 < low1


def test_nonconvergence_and_unsupported_models_are_not_hidden():
    instance = HardInstance(.1)
    result = solve_average_general(instance.transition, instance.state_reward,
                                    make_spec("sa_tv", .01), max_iterations=1)
    assert not result.converged
    with pytest.raises(ValueError, match="SA-KL and SA-TV"):
        solve_average_general(instance.transition, instance.state_reward, make_spec("s_kl", .01))
