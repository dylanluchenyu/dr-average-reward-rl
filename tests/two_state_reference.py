"""二状态闭式参考解，仅用于与正式通用 solver 交叉核对。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from robust_bellman import ModelSpec

_TOL = 1e-14


# ---------------------------------------------------------------------------
# 2. 四类 uncertainty：计算二状态分布之间的距离
# ---------------------------------------------------------------------------


def kl_binary(x: float, p: float) -> float:
    """计算 ``KL((x,1-x) || (p,1-p))``。"""

    x = float(np.clip(x, 0.0, 1.0))
    p = float(np.clip(p, 0.0, 1.0))
    if p <= _TOL:
        return 0.0 if x <= _TOL else math.inf
    if p >= 1.0 - _TOL:
        return 0.0 if x >= 1.0 - _TOL else math.inf
    value = 0.0
    if x > 0.0:
        value += x * math.log(x / p)
    if x < 1.0:
        value += (1.0 - x) * math.log((1.0 - x) / (1.0 - p))
    return max(0.0, value)


def fk_binary(x: float, p: float, k: float = 2.0) -> float:
    """计算论文中的 f_k divergence；k=2 时为半 Pearson chi-square。"""

    x = float(np.clip(x, 0.0, 1.0))
    p = float(np.clip(p, 0.0, 1.0))
    if p <= _TOL:
        return 0.0 if x <= _TOL else math.inf
    if p >= 1.0 - _TOL:
        return 0.0 if x >= 1.0 - _TOL else math.inf
    if abs(k - 2.0) < 1e-12:
        return (x - p) ** 2 / (2.0 * p * (1.0 - p))

    def generator(t: float) -> float:
        return (t**k - k * t + k - 1.0) / (k * (k - 1.0))

    return p * generator(x / p) + (1.0 - p) * generator((1.0 - x) / (1.0 - p))


def binary_cost(x: float, p: float, spec: ModelSpec) -> float:
    """按模型选择 KL、f_k、TV 或 Wasserstein cost。"""

    if spec.uncertainty == "kl":
        return kl_binary(x, p)
    if spec.uncertainty == "fk":
        return fk_binary(x, p, spec.f_k)
    if spec.uncertainty in {"tv", "wasserstein"}:
        return abs(float(x) - float(p)) * spec.ground_distance**spec.wasserstein_order
    raise ValueError(spec.uncertainty)


def extreme_probability(p: float, spec: ModelSpec, direction: str) -> float:
    """在单个 action 的 radius 球内找最坏的 next-state-0 概率。"""

    if direction not in {"low", "high"}:
        raise ValueError("direction must be 'low' or 'high'")
    p = float(np.clip(p, 0.0, 1.0))
    budget = spec.radius_cost
    endpoint = 0.0 if direction == "low" else 1.0
    if budget <= 0.0:
        return p

    # KL/f_k 要求 q 的 support 包含在 p 的 support 中。
    if spec.uncertainty in {"kl", "fk"} and (p <= _TOL or p >= 1.0 - _TOL):
        return p

    # 二状态 TV/Wasserstein 的边界可直接写出。
    if spec.uncertainty in {"tv", "wasserstein"}:
        shift = budget / (spec.ground_distance**spec.wasserstein_order)
        return max(0.0, p - shift) if direction == "low" else min(1.0, p + shift)

    if binary_cost(endpoint, p, spec) <= budget:
        return endpoint

    # f_2 = 1/2 chi-square，所以位移量是 sqrt(2 delta p(1-p))。
    if spec.uncertainty == "fk" and abs(spec.f_k - 2.0) < 1e-12:
        shift = math.sqrt(2.0 * budget * p * (1.0 - p))
        return max(0.0, p - shift) if direction == "low" else min(1.0, p + shift)

    objective = lambda x: binary_cost(x, p, spec) - budget
    if direction == "low":
        return float(brentq(objective, 0.0, p, xtol=1e-13, rtol=1e-13))
    return float(brentq(objective, p, 1.0, xtol=1e-13, rtol=1e-13))


# ---------------------------------------------------------------------------
# 3. SA-rec 与 S-rec：这里是两种算法真正不同的地方
# ---------------------------------------------------------------------------


def sa_effective_probability(
    p_actions: np.ndarray, spec: ModelSpec, direction: str,
) -> float:
    """SA-rec：每个 action 独立使用完整 radius，再由 controller 选 action。"""

    extremes = np.array([extreme_probability(p, spec, direction) for p in p_actions])
    if direction == "low":
        return float(np.max(extremes))
    if direction == "high":
        return float(np.min(extremes))
    raise ValueError("direction must be 'low' or 'high'")


def s_effective_probability(
    p_actions: np.ndarray, spec: ModelSpec, direction: str,
) -> float:
    """S-rec：用 threshold root 精确保留同一 state 内的联合预算。"""

    p_actions = np.asarray(p_actions, dtype=float)
    if direction not in {"low", "high"}:
        raise ValueError("direction must be 'low' or 'high'")
    budget = len(p_actions) * spec.radius_cost
    if budget <= 0.0:
        return float(np.max(p_actions) if direction == "low" else np.min(p_actions))

    # KL/f_k 不能从经验概率为 0 的位置凭空产生概率质量。
    if spec.uncertainty in {"kl", "fk"}:
        if direction == "low" and np.any(p_actions >= 1.0 - _TOL):
            return 1.0
        if direction == "high" and np.any(p_actions <= _TOL):
            return 0.0

    if direction == "low":
        endpoint_cost = sum(binary_cost(0.0, p, spec) for p in p_actions)
        if endpoint_cost <= budget:
            return 0.0

        def used_cost(threshold: float) -> float:
            return sum(binary_cost(min(p, threshold), p, spec) for p in p_actions)

        upper = float(np.max(p_actions))
        return float(brentq(lambda t: used_cost(t) - budget, 0.0, upper,
                            xtol=1e-13, rtol=1e-13))

    endpoint_cost = sum(binary_cost(1.0, p, spec) for p in p_actions)
    if endpoint_cost <= budget:
        return 1.0

    def used_cost(threshold: float) -> float:
        return sum(binary_cost(max(p, threshold), p, spec) for p in p_actions)

    lower = float(np.min(p_actions))
    return float(brentq(lambda t: used_cost(t) - budget, lower, 1.0,
                        xtol=1e-13, rtol=1e-13))


def effective_probabilities(
    kernel: np.ndarray, spec: ModelSpec, direction: str,
) -> np.ndarray:
    """计算两个 current state 的鲁棒有效转移概率。"""

    kernel = np.asarray(kernel, dtype=float)
    if kernel.shape != (2, 2, 2):
        raise ValueError("kernel must have shape (2, 2, 2)")

    # 这一行是明确的 SA/S 分流，不是把同一结果换两个名字。
    local_solver = (
        sa_effective_probability
        if spec.rectangularity == "SA"
        else s_effective_probability
    )
    return np.array([
        local_solver(kernel[state, :, 0], spec, direction)
        for state in range(2)
    ])


def backup(
    value: np.ndarray,
    kernel: np.ndarray,
    reward: np.ndarray,
    gamma: float,
    spec: ModelSpec,
) -> np.ndarray:
    """执行一次当前 hard instance 的 robust Bellman backup。"""

    value = np.asarray(value, dtype=float)
    direction = "low" if value[0] >= value[1] else "high"
    coefficient = effective_probabilities(kernel, spec, direction)
    return reward + gamma * (
        value[1] + coefficient * (value[0] - value[1])
    )


# ---------------------------------------------------------------------------
# 4. 论文 Reduction to DR-DMDP 所需的 average/discounted 解
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AverageSolution:
    gain: float
    bias: np.ndarray
    residual: float
    effective_probability: np.ndarray


@dataclass(frozen=True)
class DiscountedSolution:
    value: np.ndarray
    scaled_value: np.ndarray
    residual: float
    effective_probability: np.ndarray


def _direction(reward: np.ndarray) -> str:
    if reward[0] == reward[1]:
        return "low"
    return "low" if reward[0] > reward[1] else "high"


def solve_average(
    kernel: np.ndarray, reward: np.ndarray, spec: ModelSpec,
) -> AverageSolution:
    """求 population average-reward 真值 ``g_delta^*``。"""

    reward = np.asarray(reward, dtype=float)
    coefficient = effective_probabilities(kernel, spec, _direction(reward))
    denominator = 1.0 - coefficient[0] + coefficient[1]
    if denominator <= 1e-13:
        raise RuntimeError("average Bellman equation is singular")
    difference = (reward[0] - reward[1]) / denominator
    bias = np.array([difference, 0.0])
    gain = float(reward[1] + coefficient[1] * difference)
    residual = float(np.max(np.abs(
        backup(bias, kernel, reward, 1.0, spec) - bias - gain
    )))
    return AverageSolution(gain, bias, residual, coefficient)


def solve_discounted(
    kernel: np.ndarray,
    reward: np.ndarray,
    gamma: float,
    spec: ModelSpec,
) -> DiscountedSolution:
    """求经验 discounted value，并返回 ``(1-gamma) V_hat``。"""

    if not 0.0 <= gamma < 1.0:
        raise ValueError("gamma must be in [0, 1)")
    reward = np.asarray(reward, dtype=float)
    coefficient = effective_probabilities(kernel, spec, _direction(reward))
    difference = (reward[0] - reward[1]) / (
        1.0 - gamma * (coefficient[0] - coefficient[1])
    )
    value_1 = (
        reward[1] + gamma * coefficient[1] * difference
    ) / (1.0 - gamma)
    value = np.array([value_1 + difference, value_1])
    residual = float(np.max(np.abs(
        backup(value, kernel, reward, gamma, spec) - value
    )))
    return DiscountedSolution(
        value=value,
        scaled_value=(1.0 - gamma) * value,
        residual=residual,
        effective_probability=coefficient,
    )
