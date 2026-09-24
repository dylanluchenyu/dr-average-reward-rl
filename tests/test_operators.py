"""robust operator 和 Bellman solver 的数值正确性测试。

运行 ``pytest`` 时，每个以 ``test_`` 开头的函数都会自动执行。测试不是正式
实验数据，而是很小的“防错题”：以后改代码时，只要理论性质被破坏，就能尽早
看到失败位置。
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize

from robust_bellman import make_spec
from tests.two_state_reference import (
    binary_cost,
    effective_probabilities,
    extreme_probability,
    fk_binary,
    kl_binary,
    s_effective_probability,
    sa_effective_probability,
    solve_average,
    solve_discounted,
)
from validation.two_state_fixture import TwoStateInstance as HardInstance


# 为八种模型各选一个合法的小 radius，供多个测试复用。
MODEL_RADII = {
    "sa_kl": 0.003, "s_kl": 0.003,
    "sa_fk": 0.003, "s_fk": 0.003,
    "sa_tv": 0.05, "s_tv": 0.05,
    "sa_wasserstein": 0.18, "s_wasserstein": 0.18,
}


@pytest.mark.parametrize("model", MODEL_RADII)
def test_zero_radius_reduces_to_nominal(model: str) -> None:
    """radius=0 时 adversary 不能移动分布，答案必须等于名义概率。"""

    # parametrize 会把字典中的八个模型名逐个传入本函数，相当于写了八个测试。
    spec = make_spec(model, 0.0)
    p_actions = np.array([0.27])
    solve = sa_effective_probability if spec.rectangularity == "SA" else s_effective_probability
    assert solve(p_actions, spec, "low") == pytest.approx(0.27)
    assert solve(p_actions, spec, "high") == pytest.approx(0.27)


@pytest.mark.parametrize("family_model,r1,r2", [
    ("sa_kl", 0.001, 0.006),
    ("sa_fk", 0.001, 0.006),
    ("sa_tv", 0.02, 0.08),
    ("sa_wasserstein", 0.1, 0.25),
])
def test_radius_monotonicity(family_model: str, r1: float, r2: float) -> None:
    """radius 变大给 adversary 更多选择，因此向下最坏概率不能增加。"""

    p = 0.3
    assert extreme_probability(p, make_spec(family_model, r2), "low") <= extreme_probability(p, make_spec(family_model, r1), "low")


@pytest.mark.parametrize("sa_name,s_name,radius", [
    ("sa_kl", "s_kl", 0.003),
    ("sa_fk", "s_fk", 0.003),
    ("sa_tv", "s_tv", 0.05),
    ("sa_wasserstein", "s_wasserstein", 0.18),
])
def test_one_action_sa_and_s_agree(sa_name: str, s_name: str, radius: float) -> None:
    """只有一个 action 时没有“跨 action 耦合”，SA-rec 与 S-rec 应相同。"""

    p_actions = np.array([0.31])
    sa_value = sa_effective_probability(p_actions, make_spec(sa_name, radius), "low")
    s_value = s_effective_probability(p_actions, make_spec(s_name, radius), "low")
    # approx 允许 1e-11 以内的浮点舍入误差，不要求二进制表示逐位相同。
    assert sa_value == pytest.approx(s_value, abs=1e-11)


def test_s_rectangular_is_not_sa_rectangular() -> None:
    """用一个非对称例子确认 S-rec 没有误写成 SA-rec 的同一套算法。"""

    p_actions = np.array([0.9, 0.85])
    sa = sa_effective_probability(p_actions, make_spec("sa_tv", 0.1), "low")
    state = s_effective_probability(p_actions, make_spec("s_tv", 0.1), "low")
    assert sa == pytest.approx(0.8)
    assert state == pytest.approx(0.775)


@pytest.mark.parametrize("model,radius", [
    ("s_kl", 0.006), ("s_fk", 0.006), ("s_tv", 0.05), ("s_wasserstein", 0.18),
])
def test_s_rectangular_against_independent_convex_oracle(model: str, radius: float) -> None:
    """把 S-rec 的一维解与 SciPy 独立约束优化结果（oracle）比较。

    oracle 指另一种、较慢但直观的计算方法。两种实现独立得到同一答案，能减少
    “测试和被测代码犯了同一个错误”的风险。
    """

    spec = make_spec(model, radius)
    p_actions = np.array([0.83, 0.76])
    computed = s_effective_probability(p_actions, spec, "low")
    budget = 2.0 * spec.radius_cost

    def objective(variables: np.ndarray) -> float:
        return float(variables[2])

    # variables=(x_action0, x_action1, threshold)。约束要求总 cost 不超预算，
    # 且 threshold 至少和两个 action 的概率一样大。
    constraints = [
        {
            "type": "ineq",
            "fun": lambda variables: budget - sum(
                binary_cost(float(xi), float(pi), spec)
                for xi, pi in zip(variables[:2], p_actions)
            ),
        },
        {"type": "ineq", "fun": lambda variables: variables[2] - variables[0]},
        {"type": "ineq", "fun": lambda variables: variables[2] - variables[1]},
    ]
    initial = np.array([p_actions[0], p_actions[1], p_actions.max()])
    bounds = [(0.0, float(p_actions[0])), (0.0, float(p_actions[1])), (0.0, 1.0)]
    oracle = minimize(objective, initial, bounds=bounds,
                      constraints=constraints, method="SLSQP", options={"ftol": 1e-12, "maxiter": 1000})
    assert oracle.success
    assert computed == pytest.approx(oracle.fun, abs=2e-7)


@pytest.mark.parametrize("family,radius", [
    ("kl", 0.003), ("fk", 0.003), ("tv", 0.05), ("wasserstein", 0.18),
])
def test_population_sa_s_gain_agree(family: str, radius: float) -> None:
    """对称 hard instance 在 population 层面的 SA/S optimal gain 应相同。"""

    instance = HardInstance(0.1)
    sa = solve_average(instance.transition, instance.reward[:, 0, 0], make_spec(f"sa_{family}", radius))
    state = solve_average(instance.transition, instance.reward[:, 0, 0], make_spec(f"s_{family}", radius))
    assert sa.gain == pytest.approx(state.gain, abs=2e-11)
    # residual 是把求得的值代回 Bellman 方程后的不一致量，越接近 0 越好。
    assert sa.residual < 1e-11
    assert state.residual < 1e-11


@pytest.mark.parametrize("model,radius", MODEL_RADII.items())
def test_discounted_and_average_residuals(model: str, radius: float) -> None:
    """八种模型的 discounted/average 方程都应解准，且不能出现 NaN/Inf。"""

    instance = HardInstance(0.1)
    spec = make_spec(model, radius)
    average = solve_average(instance.transition, instance.reward[:, 0, 0], spec)
    discounted = solve_discounted(instance.transition, instance.reward[:, 0, 0], 0.97, spec)
    assert average.residual < 1e-10
    assert discounted.residual < 1e-10
    assert np.all(np.isfinite(discounted.value))


@pytest.mark.parametrize("model", ["sa_kl", "sa_fk"])
def test_dense_primal_oracle(model: str) -> None:
    """用 200001 个网格点直接搜索，核对 KL/f2 的边界 root solver。"""

    spec = make_spec(model, 0.006)
    p = 0.23
    computed = extreme_probability(p, spec, "low")
    grid = np.linspace(0.0, 1.0, 200_001)
    feasible = np.array([binary_cost(x, p, spec) <= spec.radius_cost + 1e-12 for x in grid])
    oracle = float(grid[feasible].min())
    assert abs(computed - oracle) <= 6e-6


def test_f2_is_half_pearson() -> None:
    """锁定本文 f2=1/2 Pearson chi-square 的半径尺度约定。"""

    x, p = 0.17, 0.31
    expected = 0.5 * ((x - p) ** 2 / p + ((1 - x) - (1 - p)) ** 2 / (1 - p))
    assert fk_binary(x, p, 2.0) == pytest.approx(expected)


def test_fk_and_wasserstein_config_parameters_are_used() -> None:
    """确认配置中的 k/order 真的进入 ModelSpec 和距离半径换算。"""

    assert make_spec("sa_fk", 0.01, k=2.0).f_k == 2.0
    w2 = make_spec("sa_wasserstein", 0.2, order=2.0)
    assert w2.radius_cost == pytest.approx(0.04)
    assert extreme_probability(0.3, w2, "low") == pytest.approx(0.26)


@pytest.mark.parametrize("model", ["sa_fk", "s_fk"])
@pytest.mark.parametrize("k", [1., 1.5, 3., 4., np.nan, np.inf])
def test_unsupported_fk_exponents_are_rejected(model, k):
    with pytest.raises(ValueError, match="only f2"):
        make_spec(model, .01, k=k)


def test_support_endpoints_are_stable() -> None:
    """KL/f_k 在名义概率为 0/1 时不能把质量移出原 support。"""

    assert kl_binary(0.0, 0.0) == 0.0
    assert kl_binary(1.0, 1.0) == 0.0
    assert np.isinf(kl_binary(0.2, 0.0))
    for model in ("sa_kl", "sa_fk"):
        assert extreme_probability(0.0, make_spec(model, 0.1), "high") == 0.0
        assert extreme_probability(1.0, make_spec(model, 0.1), "low") == 1.0
    for model in ("s_kl", "s_fk"):
        spec = make_spec(model, 0.003)
        assert s_effective_probability(np.array([1.0, 0.9]), spec, "low") == 1.0
        assert s_effective_probability(np.array([0.0, 0.1]), spec, "high") == 0.0


@pytest.mark.parametrize("model,radius,parameters,expected_shift", [
    ("sa_tv", 0.1, {}, 0.1),
    # 二状态、单位 ground distance 下，W_2 的 cost 预算是 radius**2。
    ("sa_wasserstein", 0.2, {"order": 2.0}, 0.04),
])
def test_tv_and_wasserstein_can_move_off_nominal_support(
    model: str,
    radius: float,
    parameters: dict[str, float],
    expected_shift: float,
) -> None:
    """TV/Wasserstein 与 KL/f_k 不同：p=0/1 也允许产生新的 support。"""

    spec = make_spec(model, radius, **parameters)
    assert extreme_probability(0.0, spec, "high") == pytest.approx(expected_shift)
    assert extreme_probability(1.0, spec, "low") == pytest.approx(1.0 - expected_shift)


@pytest.mark.parametrize("model,radius,expected_low,expected_high", [
    ("s_tv", 0.1, 0.85, 0.15),
    # W2 的联合 cost 预算为 2*0.2**2=0.08。
    ("s_wasserstein", 0.2, 0.92, 0.08),
])
def test_s_tv_and_wasserstein_endpoints_use_joint_budget(
    model: str,
    radius: float,
    expected_low: float,
    expected_high: float,
) -> None:
    """S-rec 的 metric balls 在 empirical endpoint 也应正确使用联合预算。"""

    spec = make_spec(model, radius)
    assert s_effective_probability(np.array([1.0, 0.9]), spec, "low") == pytest.approx(expected_low)
    assert s_effective_probability(np.array([0.0, 0.1]), spec, "high") == pytest.approx(expected_high)
