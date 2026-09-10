r"""用论文 Lemma 1--8 的对偶式计算 optimal robust Bellman operator。

robust_bellman_backup() 对应 \mathcal{T}_\gamma^*(V)；
gamma=1 时对应 \mathcal{T}^*(V)，不是 nominal 算子 T_\gamma^*。
P[s,a,x] = p_{s,a}(x)，r[s,a,x] = r(s,a,x)，z = r + gamma*V。
局部对偶函数固定 s：SA 的 p,z 为 (S,)，S 的 p,z 为 (A,S)。
q 专指论文中的对手转移分布；对偶目标的梯度权重不视为已验证可行的 q。
delta、phi、lam、theta、mu、k_star、ell 分别对应论文的
\delta、\phi、\lambda、\theta、\mu、k^*、\ell；lambda 是 Python 关键字。
V 用于 discounted value；u、g 用于 average-reward 的 relative value 和 gain。
num_states、num_actions 是 |\mathcal S|、|\mathcal A|，不是状态或动作集合。
内层是对偶变量上的数值优化，返回近似最优值，不提供 primal/dual 误差区间。
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, minimize, minimize_scalar
from scipy.special import logsumexp
from scipy.sparse import lil_matrix


@dataclass(frozen=True)
class ModelSpec:
    """模型配置；radius 对应 delta，f_k 是指数 k，wasserstein_order 对应 ell。

    ground_distance 是离散 ground metric 在 x != y 时的 rho(x,y)，不是 delta。
    保留这些描述性配置字段；对偶函数使用论文中的符号。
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
        if not np.isfinite(self.f_k) or self.f_k <= 1:
            raise ValueError("f_k must be finite and exceed 1")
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


def _optimized_value(result, label):
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"{label} optimization failed: {result.message}")
    return float(-result.fun)


def kl_sa_dual(p, z, delta, dual_tol):
    """Lemma 1: 固定 (s,a)，返回 sup_lam {-lam*delta-lam*log p[exp(-z/lam)]}。

    lam=0 按右极限延拓为 min_{x:p(x)>0} z(x)，不是把 0 代入指数。
    若 delta >= -log p[argmin z]，该端点就是最优值。
    """
    support = p > 0
    p, z = p[support], z[support]
    z_min = float(z.min())
    z_shifted = z - z_min
    if delta == 0:
        return float(p @ z)
    if delta >= -np.log(p[z_shifted == 0].sum()):
        return z_min

    def negative_dual(lam):
        return lam * (delta + logsumexp(np.log(p) - z_shifted / lam))

    # Jensen gives dual(lambda) <= p[z-min(z)] - lambda*delta.
    lam_upper = float(p @ z_shifted) / delta
    result = minimize_scalar(negative_dual, bounds=(0, lam_upper), method="bounded",
                             options={"xatol": dual_tol, "maxiter": 1000})
    return z_min + max(0., _optimized_value(result, "Lemma 1 (SA-KL)"))


def _simplex_constraint(num_actions, num_variables):
    """优化向量的前 num_actions 项是 phi，约束 sum_a phi(a)=1。"""
    jacobian = np.r_[np.ones(num_actions), np.zeros(num_variables - num_actions)]
    return {"type": "eq", "fun": lambda dual_variables: dual_variables[:num_actions].sum() - 1,
            "jac": lambda dual_variables: jacobian}


def kl_s_dual(p, z, delta, dual_tol):
    """Lemma 2: 固定 s，联合优化 phi、lam，返回该状态的 Bellman value。

    对偶目标为 -lam*|A|*delta - lam*sum_a log p_a[exp(-phi_a*z_a/lam)]。
    """
    num_actions = len(p)
    state_budget = num_actions * delta
    z_min = np.min(np.where(p > 0, z, np.inf), axis=1)
    z_shifted = z - z_min[:, None]
    logp = np.full_like(p, -np.inf)
    np.log(p, out=logp, where=p > 0)

    def negative_dual(dual_variables):
        phi, lam = dual_variables[:num_actions], dual_variables[-1]
        logits = logp - phi[:, None] * z_shifted / lam
        log_expectation = logsumexp(logits, axis=1)
        weights = np.exp(logits - log_expectation[:, None])
        expected_shift = np.sum(weights * z_shifted, axis=1)
        objective_value = lam * (state_budget + log_expectation.sum()) - phi @ z_min
        gradient_phi = -z_min - expected_shift
        gradient_lam = state_budget + np.sum(log_expectation + phi * expected_shift / lam)
        return objective_value, np.r_[gradient_phi, gradient_lam]

    # lambda=0 is the limiting value max_a min_{p_a(x)>0} z_a(x).
    endpoint = float(z_min.max())
    lam_upper = max(float(np.sum(p * z, axis=1).max()) - endpoint, 0.) / state_budget
    if lam_upper == 0:
        return endpoint
    lam_lower = min(dual_tol * .01, lam_upper * .01)
    initial = np.r_[np.full(num_actions, 1 / num_actions), min(1., lam_upper)]
    result = minimize(negative_dual, initial, jac=True, method="SLSQP",
                      bounds=[(0, 1)] * num_actions + [(lam_lower, lam_upper)],
                      constraints=[_simplex_constraint(num_actions, num_actions + 1)],
                      options={"ftol": dual_tol, "maxiter": 2000})
    return max(endpoint, _optimized_value(result, "Lemma 2 (S-KL)"))


def fk_sa_dual(p, z, delta, k, dual_tol):
    """Lemma 3: 固定 (s,a)，返回 theta-c*||(theta-z)_+||_{L^{k*}(p)} 对 theta 的上确界。

    k_star = k/(k-1)，c = (1+k*(k-1)*delta)^(1/k)。
    """
    support = p > 0
    p, z = p[support], z[support]
    z_min, z_max = float(z.min()), float(z.max())
    if delta == 0:
        return float(p @ z)
    if z_min == z_max:
        return z_min
    k_star = k / (k - 1)
    c_minus_one = np.expm1(np.log1p(k * (k - 1) * delta) / k)
    c = 1 + c_minus_one

    def negative_dual(theta):
        theta_minus_z_positive = np.maximum(theta - z, 0.)
        norm = np.linalg.norm(p**(1 / k_star) * theta_minus_z_positive, ord=k_star)
        return c * norm - theta

    # The compact theta domain is given by manuscript Lemma 13 (A=1).
    theta_upper = z_max + (z_max - z_min) / c_minus_one
    result = minimize_scalar(negative_dual, bounds=(z_min, theta_upper), method="bounded",
                             options={"xatol": dual_tol, "maxiter": 1000})
    return max(z_min, _optimized_value(result, "Lemma 3 (SA-fk)"))


def fk_s_dual(p, z, delta, k, dual_tol):
    """Lemma 4: 固定 s，联合优化 phi、theta，返回该状态的 Bellman value。

    对偶目标为 sum_a theta_a-c*(sum_a p_a[(theta_a-phi_a*z_a)_+^{k*}])^{1/k*}。
    c = |A|^(1/k)*(1+k*(k-1)*delta)^(1/k)，与 Lemma 13 相同。
    z 由调用端平移缩放至 [0,1]，故 theta 的搜索下界可取 0。
    """
    num_actions = len(p)
    k_star = k / (k - 1)
    c_minus_base = num_actions**(1 / k) * np.expm1(np.log1p(k * (k - 1) * delta) / k)
    c = num_actions**(1 / k) + c_minus_base
    z_min = np.min(np.where(p > 0, z, np.inf), axis=1)
    z_max = np.max(np.where(p > 0, z, -np.inf), axis=1)

    def negative_dual(dual_variables):
        phi, theta = dual_variables[:num_actions], dual_variables[num_actions:]
        theta_minus_phi_z_positive = np.maximum(theta[:, None] - phi[:, None] * z, 0.)
        norm = np.linalg.norm((p**(1 / k_star) * theta_minus_phi_z_positive).ravel(), ord=k_star)
        penalty_gradient = (c * p * (theta_minus_phi_z_positive / norm)**(k_star - 1)
                            if norm > 0 else np.zeros_like(p))
        gradient = np.r_[-np.sum(penalty_gradient * z, axis=1), penalty_gradient.sum(axis=1) - 1]
        return c * norm - theta.sum(), gradient

    # Lemma 13, enlarged to cover every phi in the action simplex.
    theta_upper = float(z_max.max() + (z_max - z_min).max() / c_minus_base)
    initial = np.r_[np.full(num_actions, 1 / num_actions), z_max / num_actions + 1]
    result = minimize(negative_dual, initial, jac=True, method="SLSQP",
                      bounds=[(0, 1)] * num_actions + [(0, theta_upper)] * num_actions,
                      constraints=[_simplex_constraint(num_actions, 2 * num_actions)],
                      options={"ftol": dual_tol, "maxiter": 2000})
    return max(float(z_min.max()), _optimized_value(result, "Lemma 4 (S-fk)"))


def tv_s_dual(p, z, delta, dual_tol):
    """Lemma 6: 固定 s，对 (phi,mu) 优化，返回该状态的 Bellman value。

    对偶目标为 sum_a p_a[phi_a*z_a-mu_a]-|A|*delta*max_a Span(phi_a*z_a-mu_a)。
    lower、upper、span 是代码中线性化 Span 的辅助变量，不是论文新增符号：
    lower[a] <= phi[a]*z[a,x]-mu[a,x] <= upper[a]，upper[a]-lower[a] <= span。
    优化向量按 phi、mu、lower、upper、span 排列；*_start/index 只表示数组位置。
    """
    num_actions, num_states = p.shape
    mu_start, lower_start = num_actions, num_actions + p.size
    upper_start, span_index = lower_start + num_actions, lower_start + 2 * num_actions
    num_variables = span_index + 1
    negative_dual_coefficients = np.r_[
        -np.sum(p * z, axis=1), p.ravel(), np.zeros(2 * num_actions), num_actions * delta]
    inequality = lil_matrix((2 * p.size + num_actions, num_variables))
    row = 0
    for a in range(num_actions):
        for x in range(num_states):
            mu_index = mu_start + a * num_states + x
            inequality[row, [a, mu_index, upper_start + a]] = [z[a, x], -1, -1]
            inequality[row + 1, [a, mu_index, lower_start + a]] = [-z[a, x], 1, 1]
            row += 2
        inequality[2 * p.size + a, [upper_start + a, lower_start + a, span_index]] = [1, -1, -1]
    equality = np.zeros((1, num_variables))
    equality[0, :num_actions] = 1
    result = linprog(negative_dual_coefficients, A_ub=inequality.tocsr(), b_ub=np.zeros(inequality.shape[0]),
                     A_eq=equality, b_eq=[1],
                     bounds=[(0, 1)] * num_actions + [(0, None)] * p.size
                            + [(None, None)] * (2 * num_actions) + [(0, None)],
                     method="highs", options=_lp_options(dual_tol))
    return _optimized_value(result, "Lemma 6 (S-TV)")


def tv_sa_dual(p, z, delta, dual_tol):
    """Lemma 5: 固定 (s,a)，返回 sup_mu>=0 {p[z-mu]-delta*Span(z-mu)}。

    数值实现复用单 action 的 Lemma 6 LP，此时 phi=1。
    """
    return tv_s_dual(p[None, :], z[None, :], delta, dual_tol)


def wasserstein_s_dual(p, z, delta, ell, ground_distance, dual_tol):
    """Lemma 8: 固定 s，联合优化 phi、lam，返回该状态的 Bellman value。

    对偶目标为 -lam*|A|*delta^ell + sum_a p_a[inf_y(phi_a*z_a(y)+lam*rho(x,y)^ell)]。
    transport_envelope[a,x] 是用于线性化 inf_y 的代码辅助变量：
    transport_envelope[a,x] <= phi[a]*z[a,y]+lam*rho(x,y)^ell，对所有 a,x,y 成立。
    优化向量按 phi、lam、transport_envelope 排列，不占用 relative value 的符号 u。
    """
    num_actions, num_states = p.shape
    lam_index, envelope_start = num_actions, num_actions + 1
    num_variables = envelope_start + p.size
    negative_dual_coefficients = np.r_[np.zeros(num_actions), num_actions * delta**ell, -p.ravel()]
    inequality = lil_matrix((num_actions * num_states * num_states, num_variables))
    row = 0
    for a in range(num_actions):
        for x in range(num_states):
            for y in range(num_states):
                rho_power = 0. if x == y else ground_distance**ell
                envelope_index = envelope_start + a * num_states + x
                inequality[row, [a, lam_index, envelope_index]] = [-z[a, y], -rho_power, 1]
                row += 1
    equality = np.zeros((1, num_variables))
    equality[0, :num_actions] = 1
    result = linprog(negative_dual_coefficients, A_ub=inequality.tocsr(), b_ub=np.zeros(row),
                     A_eq=equality, b_eq=[1],
                     bounds=[(0, 1)] * num_actions + [(0, None)] + [(None, None)] * p.size,
                     method="highs", options=_lp_options(dual_tol))
    return _optimized_value(result, "Lemma 8 (S-Wasserstein)")


def wasserstein_sa_dual(p, z, delta, ell, ground_distance, dual_tol):
    """Lemma 7: 固定 (s,a)，返回 sup_lam>=0 {-lam*delta^ell+p[inf_y(z(y)+lam*rho(x,y)^ell)]}。

    数值实现复用单 action 的 Lemma 8 LP，此时 phi=1。
    """
    return wasserstein_s_dual(p[None, :], z[None, :], delta, ell, ground_distance, dual_tol)


def _lp_options(dual_tol):
    # HiGHS supports feasibility tolerances >= 1e-10 and IPM optimality >= 1e-12.
    return {"primal_feasibility_tolerance": max(1e-10, dual_tol),
            "dual_feasibility_tolerance": max(1e-10, dual_tol),
            "ipm_optimality_tolerance": max(1e-12, dual_tol)}


def robust_bellman_backup(value, kernel, reward, gamma, spec, dual_tol=1e-10):
    r"""对应论文 \mathcal{T}_\gamma^*(V)，返回长度 |\mathcal S| 的数值向量。

    value、kernel、reward 分别对应 V、P、r，P 和 r 必须为 (S,A,S)。
    gamma=1 时返回 \mathcal{T}^*(V)；传入 relative value u 可计算 \mathcal{T}^*(u)。
    SA-rec 逐 action 优化再取 max；
    S-rec 联合优化 phi 与对偶变量。dual_tol 是优化器容差，不是误差上界。
    """
    P, r = _validate_mdp_inputs(kernel, reward)
    V = np.asarray(value, dtype=float)
    if V.shape != (P.shape[0],) or not np.isfinite(V).all():
        raise ValueError("value must be a finite vector with S entries")
    if not 0 <= gamma <= 1 or not np.isfinite(dual_tol) or dual_tol <= 0:
        raise ValueError("require gamma in [0,1] and finite positive dual_tol")
    z = r + gamma * V[None, None, :]
    delta = spec.radius
    if delta == 0:
        return np.sum(P * z, axis=-1).max(axis=1)
    sa = spec.rectangularity == "SA"
    family = spec.uncertainty

    def solve_local_dual(p, z):
        # A positive affine change only conditions this one-step optimization.
        shift, scale = float(z.min()), float(np.ptp(z))
        if scale == 0:
            return shift
        z_normalized = (z - shift) / scale
        scaled_dual_tol = dual_tol / max(1., scale)
        if family == "kl":
            result = (kl_sa_dual if sa else kl_s_dual)(p, z_normalized, delta, scaled_dual_tol)
        elif family == "fk":
            result = (fk_sa_dual if sa else fk_s_dual)(p, z_normalized, delta, spec.f_k, scaled_dual_tol)
        elif family == "tv":
            result = (tv_sa_dual if sa else tv_s_dual)(p, z_normalized, delta, scaled_dual_tol)
        else:
            result = (wasserstein_sa_dual if sa else wasserstein_s_dual)(
                p, z_normalized, delta, spec.wasserstein_order, spec.ground_distance, scaled_dual_tol)
        return shift + scale * result

    return np.asarray([max(solve_local_dual(P[s, a], z[s, a]) for a in range(P.shape[1]))
                       if sa else solve_local_dual(P[s], z[s]) for s in range(P.shape[0])])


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

    直接迭代 V_{j+1}=\mathcal{T}_\gamma^*(V_j)，不使用 average-reward bias。
    j 是迭代下标，与 f_k 的指数 k 无关；residual 是数值 Bellman 残差。
    """
    P, r = _validate_mdp_inputs(kernel, reward)
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0,1)")
    if not 0 < dual_tol < tolerance or max_iterations < 1:
        raise ValueError("require 0 < dual_tol < tolerance and max_iterations >= 1")
    V = np.zeros(len(P))
    for iteration in range(1, max_iterations + 1):
        V_previous = V
        V = robust_bellman_backup(V_previous, P, r, gamma, spec, dual_tol)
        change = float(np.max(np.abs(V - V_previous)))
        if change <= tolerance or iteration == max_iterations:
            bellman_value = robust_bellman_backup(V, P, r, gamma, spec, dual_tol)
            residual = float(np.max(np.abs(bellman_value - V)))
            converged = change <= tolerance and residual <= tolerance
            if converged or iteration == max_iterations:
                return RobustDiscountedValueSolution(
                    V, (1 - gamma) * V, residual, iteration, converged)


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
        u_iterate = robust_bellman_backup(u_previous, P, r, 1., spec, dual_tol)
        increment = u_iterate - u_previous
        change = float(np.ptp(increment))
        if change <= tolerance or iteration == max_iterations:
            g = float((increment.min() + increment.max()) / 2)
            u = u_iterate - u_iterate[0]
            bellman_value = robust_bellman_backup(u, P, r, 1., spec, dual_tol)
            residual = float(np.max(np.abs(bellman_value - u - g)))
            converged = change <= tolerance and residual <= tolerance
            if converged or iteration == max_iterations:
                return RobustAverageRewardSolution(g, u, residual, iteration, converged)
