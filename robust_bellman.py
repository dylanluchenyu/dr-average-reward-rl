"""Historical fast robust Bellman operator with centered discounted recovery.

The five numerical helpers are from dea267a, validated against the manuscript
dual/LP implementation 807e5c8. Only the current public interface, strict reward
shape, centered discounted solve, and direct average-reward iteration are
retained.
See docs/robust_bellman.md for the function guide and notation.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, xlogy


@dataclass(frozen=True)
class ModelSpec:
    """模型配置；radius 对应 delta，f_k 是指数 k，wasserstein_order 对应 ell。

    ground_distance 是离散 ground metric 在 x != y 时的 rho(x,y)，不是 delta。
    f_k 固定为 2，保留字段以兼容实验配置和结果格式。
    """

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
    """kernel 对应 P，reward 对应 r；两者均为 (S,A,S)。"""
    P, r = np.asarray(kernel, dtype=float), np.asarray(reward, dtype=float)
    if P.ndim != 3 or P.shape[0] != P.shape[2] or min(P.shape) == 0:
        raise ValueError("kernel must have shape (S,A,S)")
    if not np.isfinite(P).all() or np.any(P < 0) or not np.allclose(P.sum(-1), 1, atol=1e-13, rtol=0):
        raise ValueError("kernel rows must be finite probability distributions")
    if r.shape != P.shape or not np.isfinite(r).all():
        raise ValueError("reward must be finite and have shape (S,A,S)")
    return P / P.sum(-1, keepdims=True), r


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
        # 小半径下 t 很小。log1p/expm1 不会把接近 1 的 normalizer 的小量抹掉。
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
        # KL 的舍入上界用于可行性保护；必要时与 nominal p 混合。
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


def _projection(p, z, target, family):
    """把每行 payoff 降到 target 所需的最小距离及其对偶证书。

    返回 q、distance、beta、psi 和舍入余量。beta 是 payoff 约束的乘子，
    psi=min_q{distance(q,p)+beta*q@z}；S-rec 用它构造联合问题的下界。
    只给 target 小于 nominal mean 的行做计算；其余行直接保留 p。
    """

    count, size = p.shape
    eps = np.finfo(float).eps
    mean = np.sum(p * z, axis=1)
    minimum = np.min(np.where(p > 0, z, np.inf), axis=1) if family != "tv" else z.min(1)
    q, cost, beta, psi = p.copy(), np.zeros(count), np.zeros(count), np.zeros(count)
    cost_pad, psi_pad = np.zeros(count), np.zeros(count)
    endpoint = target <= minimum
    # 可达到的最小 payoff：KL/f2 只用 nominal support；TV 可以移入零概率状态。
    if np.any(endpoint):
        mask = z[endpoint] == minimum[endpoint, None]
        weights = p[endpoint] * mask
        if family == "tv":
            # 保留已经位于最低 payoff 的质量；不能在并列最低点间白白搬运。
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
            # 空质量的末端格不能决定乘子；找出真正被使用的最后一段。
            last = np.max(np.where(removed > 0, np.arange(size), -1), axis=1)
            beta[active] = 1 / gaps[np.arange(len(active)), last]
            b = beta[active]
            psi[active] = b * mean[active] - np.sum(pa * np.maximum(b[:, None] * (za - minimum[active, None]) - 1, 0), 1)
            psi_pad[active] = 64 * eps * (size + 1) * (1 + np.abs(b * mean[active]))
        elif family == "fk":
            # f2 投影是截断的仿射倾斜 q=p*(a-beta*z)_+。逐步去掉负质量，
            # 而不是先裁剪负数后继续假装原来的闭式答案仍然成立。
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
            # 稳定的投影对偶值，避免两个接近 1/2 的数相减。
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
                # 小 beta 时 logsumexp 的常数相消较大；log1p/expm1 保留小量。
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
            # hi 可能在前一段 bracket 中被反复翻倍。70 次二分对普通行已足够，
            # 但对 large-scale S-KL 的极小 nominal mass 行不一定能把很宽的
            # bracket 收到 2e-14 的 payoff 精度；提高上限不改变 root 或准则。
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
            # (1+u)log(1+u)-u 的级数避免小 KL 半径时的一阶量相消。
            term = xlogy(1 + u, 1 + u) - u
            small = np.abs(u) < .01
            v = u[small]
            term[small] = v**2 * (.5 + v * (-1/6 + v * (1/12 + v * (-1/20 + v * (1/30 + v * (-1/42 + v/56))))))
            cost = np.maximum(0, np.sum(p * term, 1))
        cost_pad = 64 * eps * (size + 1) * (cost + np.sum(p * np.abs(u), 1))
    return q, cost, beta, psi, cost_pad, psi_pad


def _fk_row_bounds(p, z, radius, oracle_tol):
    """半 Pearson χ² 的 active-set 闭式解；支持 p 中的零概率。"""

    mean = np.sum(p * z, 1)
    padding = 128 * np.finfo(float).eps * (p.shape[1] + 1) * (1 + np.max(np.abs(z), 1))
    if radius == 0:
        return mean - padding, mean + padding
    minimum = np.min(np.where(p > 0, z, np.inf), 1)
    maximum = np.max(np.where(p > 0, z, -np.inf), 1)
    min_mass = np.sum(p * (z == minimum[:, None]), 1)
    endpoint = radius >= .5 * (1 / min_mass - 1)
    # 若 nominal support 上的 payoff 完全相同，任何可行 q 的期望都等于该
    # 常数；不应进入需要除以 variance 的 active-set 公式。hard-instance 的
    # 第一次 relative-value backup 正好会产生这种行。
    constant_payoff = maximum == minimum
    answer = minimum.copy()
    active = np.flatnonzero(~endpoint & ~constant_payoff)
    if len(active):
        pa, za = p[active], z[active]
        keep = pa > 0
        for _ in range(p.shape[1]):
            mass = np.sum(pa * keep, 1)
            # 所有 nominal support 都保留时，数学上的 mass 恰为 1。
            mass = np.where(np.all(keep == (pa > 0), 1), 1., mass)
            mu = np.sum(pa * keep * za, 1) / mass
            var = np.sum(pa * keep * (za - mu[:, None])**2, 1) / mass
            coefficient = np.maximum(0, 2 * mass * radius - (1 - mass))
            # active-set 收缩后可能只剩相同 payoff 的 support。此时 var=0，
            # 极限解就是 mu；以 1 作安全分母可保持 ratio=1/mass，令本轮
            # 立即稳定，同时 answer=mu-sqrt(coefficient*0)=mu。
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
    """S-rec 的联合 minimax：min_{sum D<=budget} max_a q_a@z_a。

    这是 max_phi min_q 的等价形式，不限制 phi 为纯策略。公共 target 给出
    每个 action 的最小所需预算；用投影的 beta 构造 phi=beta/sum(beta)，
    从而同时得到合法随机策略的 dual 下界和联合可行 q 的 primal 上界。
    """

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
    # 只有在证书成立时才走纯策略快捷路径；不是把 S-rec 当成 SA-rec。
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
        # 第一次检查绝对下界是否已经可行（大半径可能直接达到该端点）。
        target = left if iteration == 0 else .5 * (left + right)
        q, cost, beta, psi, cost_pad, psi_pad = _projection(flatp, flatz, np.repeat(target, actions), family)
        used = cost.reshape(-1, actions).sum(1)
        used_hi = (cost + cost_pad).reshape(-1, actions).sum(1)
        # 与 nominal 联合混合，确保总预算可行；f2 混合成本按 alpha² 缩放。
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
    """Return the midpoint of the historical fast Bellman bounds, shape (S,).

    This is dea267a's operator flow with the current name, strict (S,A,S)
    rewards, and a value-only return. Centering here is local conditioning;
    the discounted outer solver also uses centering to recover the complete
    value without slowly iterating its common offset.
    """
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
    r"""value 近似 V_\gamma^*，scaled_value = (1-gamma)*value。"""

    value: np.ndarray
    scaled_value: np.ndarray
    residual: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class RobustAverageRewardSolution:
    r"""gain、bias 近似 g_\delta^*、u_\delta^*；目标方程为 \mathcal{T}^*(u)=u+g*1。"""

    gain: float
    bias: np.ndarray
    residual: float
    iterations: int
    converged: bool


def solve_robust_discounted_value(kernel, reward, gamma, spec, tolerance=1e-8,
                                  dual_tol=1e-10, max_iterations=10000):
    r"""求解 V_\gamma^* = \mathcal{T}_\gamma^*(V_\gamma^*)。

    内部迭代相对值 h_j，并利用 Bellman 平移恒等式恢复完整 V。
    这里的 h 只是 discounted relative value，不是 average-reward bias。
    residual 是完整 discounted Bellman 方程的数值残差。
    """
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


def solve_robust_average_reward(kernel, reward, spec, tolerance=1e-8,
                                dual_tol=1e-10, max_iterations=10000):
    r"""求解 \mathcal{T}^*(u_\delta^*) = u_\delta^* + g_\delta^* * 1。

    直接迭代 u_{j+1}=\mathcal{T}^*(u_j)，按 Span(u_{j+1}-u_j) 判停。
    u_iterate 是尚未平移的迭代向量；u 在输出时平移到 u[0]=0。
    g 由最后一步增量估计，输出字段 gain/bias 分别保存 g/u。
    residual = ||\mathcal{T}^*(u)-u-g*1||_infinity，算子由数值优化计算。
    """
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
