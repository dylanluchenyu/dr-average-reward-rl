"""Lu 论文 hard-instance 实验的全部鲁棒 Bellman 数学。

这个文件故意写成一个可以从上往下阅读的脚本，风格接近 Chen 文件夹里的
``dr_rl_empirical_kl.py``。原来分散在 ``specs.py``、``divergences.py``、
``operators.py``、``solvers.py`` 和 8 个十几行包装文件中的内容都合并到这里。

最重要的分流在 ``effective_probabilities``：

* SA-rec：每个 (state, action) 各自使用一份完整 radius；
* S-rec：同一 state 的 action 共享 ``|A| * radius``（Wasserstein 为
  ``|A| * radius**order``）总预算，并保留 action 之间的耦合。

这里利用的是本文两状态、两动作且 action payoff 对称的 hard instance，因此
它不是任意大规模 MDP 的通用 S-rec 求解器。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp


_TOL = 1e-14


# ---------------------------------------------------------------------------
# 1. 模型参数：8 个模型只需一个类，不再各放一个十几行的包装文件
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """描述一个 SA/S rectangularity 与 uncertainty 的组合。"""

    name: str
    rectangularity: str
    uncertainty: str
    radius: float
    f_k: float = 2.0
    wasserstein_order: float = 1.0
    ground_distance: float = 1.0

    def __post_init__(self) -> None:
        if self.rectangularity not in {"SA", "S"}:
            raise ValueError("rectangularity must be 'SA' or 'S'")
        if self.uncertainty not in {"kl", "fk", "tv", "wasserstein"}:
            raise ValueError(f"unknown uncertainty family: {self.uncertainty}")
        if self.radius < 0:
            raise ValueError("radius must be non-negative")
        if self.f_k <= 1:
            raise ValueError("f_k must exceed 1")
        if self.wasserstein_order < 1:
            raise ValueError("Wasserstein order must be at least 1")
        if self.ground_distance <= 0:
            raise ValueError("ground distance must be positive")

    @property
    def radius_cost(self) -> float:
        """返回 primal 约束右侧的预算。"""

        if self.uncertainty == "wasserstein":
            return self.radius**self.wasserstein_order
        return self.radius


def make_spec(model_name: str, radius: float, **parameters: float) -> ModelSpec:
    """由 ``sa_kl`` 这样的名字创建模型参数。

    ``sa_`` 与 ``s_`` 在这里明确映射到不同 rectangularity。KL/TV 不需要
    额外参数；f_k 可传 ``k``；Wasserstein 可传 ``order`` 和
    ``ground_distance``。
    """

    valid = {
        "sa_kl", "sa_fk", "sa_tv", "sa_wasserstein",
        "s_kl", "s_fk", "s_tv", "s_wasserstein",
    }
    if model_name not in valid:
        raise ValueError(f"unknown model {model_name!r}; choose from {sorted(valid)}")
    rectangularity = "SA" if model_name.startswith("sa_") else "S"
    uncertainty = model_name.split("_", 1)[1]
    return ModelSpec(
        name=model_name,
        rectangularity=rectangularity,
        uncertainty=uncertainty,
        radius=float(radius),
        f_k=float(parameters.get("k", 2.0)),
        wasserstein_order=float(parameters.get("order", 2.0)),
        ground_distance=float(parameters.get("ground_distance", 1.0)),
    )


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


# ---------------------------------------------------------------------------
# 5. 附录的多状态 SA-KL / SA-TV：只补充旧二状态公式不能处理的部分
# ---------------------------------------------------------------------------
# 这部分是按本文 Bellman 定义补充的实现，不是外部作者代码的复制品。
# 上面所有旧接口不变；尤其没有把多状态 SA 求解器冒充为 S-rec 求解器。
# 实验背景参考 Wang 等 https://arxiv.org/html/2301.00858#S5；以下为独立实现，
# TV 统一使用本文的半 L1 约定，transition-dependent reward 也以本文定义为准。


def _general_inputs(kernel, reward, spec):
    """检查数组；r(s,a) 可以广播，但一般 R(s,a,x) 必须保留 x 这一维。"""

    p = np.asarray(kernel, dtype=float)
    if p.ndim != 3 or p.shape[0] != p.shape[2] or min(p.shape) == 0:
        raise ValueError("kernel must have shape (S, A, S)")
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        raise ValueError("kernel must contain finite nonnegative probabilities")
    if not np.allclose(p.sum(axis=-1), 1.0, atol=1e-13, rtol=0):
        raise ValueError("each transition row must sum to one")
    if spec.rectangularity != "SA" or spec.uncertainty not in {"kl", "tv"}:
        raise ValueError("general solver supports SA-KL and SA-TV only")
    if not np.isfinite(spec.radius):
        raise ValueError("radius must be finite")
    r = np.asarray(reward, dtype=float)
    if r.shape == p.shape[:2]:
        r = r[..., None]
    elif r.shape == (p.shape[0],):
        r = r[:, None, None]
    try:
        r = np.broadcast_to(r, p.shape)
    except ValueError as exc:
        raise ValueError("reward must have shape (S,A,S), (S,A), or (S,)") from exc
    if not np.all(np.isfinite(r)):
        raise ValueError("reward must be finite")
    # 只校正浮点求和误差；这里没有添加 pseudocount，也不改变任何零概率。
    return p / p.sum(axis=-1, keepdims=True), r


def _tv_row_bounds(p, z, radius):
    """TV=半 L1：把至多 radius 的质量从最高 payoff 移到最低 payoff。"""

    order = np.argsort(z, axis=-1)
    descending = order[:, ::-1]
    sorted_p = np.take_along_axis(p, descending, axis=-1)
    sorted_z = np.take_along_axis(z, descending, axis=-1)
    min_index = order[:, :1]
    min_p = np.take_along_axis(p, min_index, axis=-1)[:, 0]
    min_z = np.take_along_axis(z, min_index, axis=-1)[:, 0]
    mass = np.minimum(radius, 1.0 - min_p)
    # 前面已经移走多少质量？每个后续状态只需要补足尚未移走的部分。
    removed_before = np.cumsum(sorted_p, axis=-1) - sorted_p
    removed = np.minimum(sorted_p, np.maximum(0.0, mass[:, None] - removed_before))
    answer = np.sum(p * z, axis=-1) + mass * min_z - np.sum(removed * sorted_z, axis=-1)
    padding = 64 * np.finfo(float).eps * (p.shape[-1] + 1) * (1 + np.max(np.abs(z), axis=-1))
    return answer - padding, answer + padding


def _kl_row_bounds(p, z, radius, oracle_tol):
    """KL(q||p) 的 primal/dual 夹逼；不向 p=0 的状态添加质量。

    q_t(x) 与 p(x)*exp(-t*z(x)) 成比例。二分 t 使 KL 接近 radius。
    任意正 t 给出 dual 下界；可行 q 给出 primal 上界。停止标准是这两个
    目标值之差，而不是仅检查优化器报告 success。浮点运算另加保守 padding；
    这属于数值证书，不是使用任意精度区间算术的形式化证明。
    """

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
    # 所有质量集中于最低 payoff 的 support 时，最优值已经达到绝对下界。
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
        q = np.exp(log_weights - log_normalizer[:, None])
        log_ratio = -t[:, None] * y - log_normalizer[:, None]
        cost = np.sum(q * log_ratio, axis=-1)
        expected_y = np.sum(q * y, axis=-1)
        # KL 的舍入上界用于可行性保护；必要时与 nominal p 混合。
        cost_padding = 64 * eps * (size + 1) * (
            1 + np.sum(q * np.abs(log_ratio), axis=-1)
        )
        alpha = np.minimum(1.0, radius / np.maximum(radius, cost + cost_padding))
        feasible_y = alpha * expected_y + (1 - alpha) * nominal_y
        primal = shift + scale * feasible_y + padding[active]
        dual_padding = padding[active] + scale * 64 * eps * (size + 1) * (
            1 + np.abs(log_normalizer)
        ) / t
        dual = shift - scale * (log_normalizer + radius) / t - dual_padding
        return cost, dual, primal

    # 先找出能够夹住 root 的区间；每一行有自己的 t。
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


def general_backup_bounds(value, kernel, reward, gamma, spec, oracle_tol=1e-10):
    """多状态 SA Bellman 的逐状态上下界，以及最大的 action oracle gap。

    关键：adversary 最小化的是 R(s,a,x)+gamma*V(x)，因此立即奖励也随 q
    改变；不能预先用 nominal P 计算一次期望奖励再将其固定。
    """

    p, r = _general_inputs(kernel, reward, spec)
    v = np.asarray(value, dtype=float)
    if v.shape != (p.shape[0],) or not np.all(np.isfinite(v)):
        raise ValueError("value must be a finite vector with S entries")
    if not 0 <= gamma <= 1 or oracle_tol <= 0:
        raise ValueError("require gamma in [0,1] and positive oracle_tol")
    # Bellman 具有平移恒等式。先去掉公共常数，避免 V 在 gamma 接近 1 时
    # 很大、而真正需要分辨的 action 差异很小造成精度损失。
    offset = gamma * v[0]
    z = r + gamma * (v - v[0])[None, None, :]
    rows_p = p.reshape(-1, p.shape[-1])
    rows_z = z.reshape(rows_p.shape)
    if spec.uncertainty == "kl":
        low, high = _kl_row_bounds(rows_p, rows_z, spec.radius, oracle_tol)
    else:
        low, high = _tv_row_bounds(rows_p, rows_z, spec.radius)
    # 恢复公共常数时的加减乘舍入也计入区间，供直接检查完整 V 使用。
    shift_padding = 8 * np.finfo(float).eps * (
        1 + abs(offset) + np.maximum(np.abs(low), np.abs(high))
    )
    low, high = low + offset - shift_padding, high + offset + shift_padding
    gap = float(np.max(high - low))
    if gap > oracle_tol or np.any(low > high):
        raise RuntimeError(f"oracle bounds failed: gap={gap:.3g}, tolerance={oracle_tol:.3g}")
    # SA 的每个 action 各自有 radius，先分别求 inf，再由 controller 求 max。
    return low.reshape(p.shape[:2]).max(axis=1), high.reshape(p.shape[:2]).max(axis=1), gap


@dataclass(frozen=True)
class GeneralAverageSolution:
    gain: float
    bias: np.ndarray
    gain_lower: float
    gain_upper: float
    residual: float
    oracle_gap: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class GeneralDiscountedSolution:
    value: np.ndarray
    scaled_value: np.ndarray
    residual: float
    oracle_gap: float
    iterations: int
    converged: bool


def solve_average_general(kernel, reward, spec, tolerance=1e-8,
                          oracle_tol=1e-10, max_iterations=10000):
    """population robust average gain：relative value iteration + Bellman 区间。

    对给定 bias h，min(T(h)-h) 和 max(T(h)-h) 夹住共同的 optimal gain。
    下界使用 oracle 下界，上界使用 oracle 上界，因此区间计入内部误差。
    0.5 的松弛只用于稳定数值迭代，不改变待求解的 Bellman 方程。
    """

    p, r = _general_inputs(kernel, reward, spec)
    if tolerance <= oracle_tol or max_iterations < 1:
        raise ValueError("require tolerance > oracle_tol and max_iterations >= 1")
    bias = np.zeros(p.shape[0])
    for iteration in range(1, max_iterations + 1):
        low, high, gap = general_backup_bounds(bias, p, r, 1.0, spec, oracle_tol)
        gain_lower = float(np.min(low - bias))
        gain_upper = float(np.max(high - bias))
        gain = (gain_lower + gain_upper) / 2
        residual = (gain_upper - gain_lower) / 2
        if residual <= tolerance or iteration == max_iterations:
            return GeneralAverageSolution(gain, bias, gain_lower, gain_upper,
                                          residual, gap, iteration, residual <= tolerance)
        midpoint = (low + high) / 2
        bias = 0.5 * (bias + midpoint - midpoint[0])
        bias -= bias[0]


def solve_discounted_general(kernel, reward, gamma, spec, tolerance=1e-8,
                             oracle_tol=1e-10, max_iterations=10000):
    """经验 robust discounted optimal value，返回完整 Bellman residual。

    每次减去 state 0 的值，只迭代相对值 h。若 T_gamma(h)=h+c，则
    V=h+c/(1-gamma)。因此无需为了一个很大的公共常数做数千次迭代。
    residual 是原始 V 方程的上界（利用平移恒等式计算，避免大数相减）。
    它同时界定 scaled value 的求解误差：||(1-gamma)(V-V*)|| <= residual。
    """

    p, r = _general_inputs(kernel, reward, spec)
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0,1)")
    if tolerance <= oracle_tol or max_iterations < 1:
        raise ValueError("require tolerance > oracle_tol and max_iterations >= 1")
    bias = np.zeros(p.shape[0])
    for iteration in range(1, max_iterations + 1):
        low, high, gap = general_backup_bounds(bias, p, r, gamma, spec, oracle_tol)
        # 用区间中心确定公共常数，使 residual 尽可能小。
        constant = (float(np.min(low - bias)) + float(np.max(high - bias))) / 2
        residual = float(max(np.max(high - bias - constant), np.max(bias + constant - low)))
        value = bias + constant / (1 - gamma)
        # 报告的 residual 还包含恢复大常数、存储完整 V 时的浮点舍入余量。
        residual += 16 * np.finfo(float).eps * (1 + float(np.max(np.abs(value))))
        if residual <= tolerance or iteration == max_iterations:
            scaled = (1 - gamma) * bias + constant
            return GeneralDiscountedSolution(value, scaled, residual, gap,
                                             iteration, residual <= tolerance)
        midpoint = (low + high) / 2
        bias = midpoint - midpoint[0]
