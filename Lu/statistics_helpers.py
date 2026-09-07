"""把逐次实验误差汇总成均值、置信区间和 log-log 收敛斜率。

``run.py`` 先产生一行一行的原始结果；本文件只做统计，不重新抽 MDP 数据。
bootstrap 也使用固定派生 seed，所以同一份输入每次会得到相同的 CSV。
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np
from scipy.stats import linregress


def _stable_seed(base_seed: int, *parts: object) -> int:
    """为一条指定曲线生成稳定的 bootstrap seed。

    Python 内置 ``hash`` 可能随进程改变；SHA-256 对相同文字永远给出相同
    bytes，因此串行和并行环境不会改变置信区间。
    """

    payload = "|".join(map(str, (base_seed, *parts))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _mean_interval(values: np.ndarray, draws: int, seed: int) -> tuple[float, float]:
    """用 percentile bootstrap 计算“均值”的 95% 置信区间。

    若有 30 个 replicate，就从这 30 个误差中“有放回”抽 30 个并求均值；
    重复 ``draws`` 次后，取这些均值的 2.5% 和 97.5% 分位数。
    """

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[indices].mean(axis=1)
    return tuple(float(x) for x in np.quantile(means, [0.025, 0.975]))


def summarize(
    raw_rows: list[dict[str, object]],
    bootstrap_samples: int,
    base_seed: int,
    fit_min_n: int,
    slope_target: tuple[float, float],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """返回 point-level summary 和 curve-level slope 两张表。

    一条曲线由 ``(model, hard_p)`` 唯一确定；一个点还要再指定 ``n``。
    radius 对每个 model 固定，不再作为曲线分组变量。
    ``raw_rows`` 中失败的行不进入统计，不过 ``run.py`` 会把任何失败视为
    整次实验失败，因此正式输出正常情况下全部是 ``status='ok'``。
    """

    # defaultdict(list) 会在第一次见到 key 时自动创建空列表。row["error"]
    # 已经是“该 replicate 在两个 state 中较大的绝对误差”。这里把 30 个
    # replicate 的这种 l_infinity error 收集到同一个 (model, p, n) 组。
    groups: dict[tuple[str, float, int], list[float]] = defaultdict(list)
    model_radius: dict[str, float] = {}
    for row in raw_rows:
        if row["status"] == "ok":
            model = str(row["model"])
            radius = float(row["radius"])
            if model in model_radius and model_radius[model] != radius:
                raise RuntimeError(f"{model} has more than one radius")
            model_radius[model] = radius
            groups[(model, float(row["hard_p"]), int(row["n"]))].append(
                float(row["error"])
            )

    point_rows: list[dict[str, object]] = []
    curves: dict[tuple[str, float], list[tuple[int, np.ndarray]]] = defaultdict(list)
    for (model, hard_p, n), values_list in sorted(groups.items()):
        values = np.asarray(values_list, dtype=float)
        # 图上的 mean l_infinity error：先前已经对 state 取 max，现在才对
        # replicate 求 mean。两层聚合的次序不能颠倒。
        mean_error = float(values.mean())
        # 每个图上数据点的误差棒，是该点“平均误差”的 bootstrap CI。
        low, high = _mean_interval(
            values,
            bootstrap_samples,
            _stable_seed(base_seed, "point", model, hard_p, n),
        )
        point_rows.append(
            {
                "model": model,
                "hard_p": hard_p,
                "radius": model_radius[model],
                "n": n,
                "replicates": len(values),
                "mean_error": mean_error,
                # ddof=1 得到 30 次 error 的样本标准差；它不是均值标准误。
                "sample_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "ci95_low": low,
                "ci95_high": high,
            }
        )
        curves[(model, hard_p)].append((n, values))

    slope_rows: list[dict[str, object]] = []
    slope_lookup: dict[tuple[str, float], dict[str, object]] = {}
    for (model, hard_p), points in sorted(curves.items()):
        # fit_min_n 在看结果前已固定为 1000：小样本点仍画出，但不参与斜率。
        fitted = [(n, values) for n, values in points if n >= fit_min_n]
        x = np.log(np.asarray([n for n, _ in fitted], dtype=float))
        means = np.asarray([values.mean() for _, values in fitted], dtype=float)
        if len(fitted) < 3 or np.any(means <= 0):
            raise RuntimeError(
                f"cannot fit positive log-log curve for {model}, p={hard_p}"
            )
        # 拟合 log(mean error) = intercept + slope * log(n)。若理论预测正确，
        # slope 应接近 -1/2。
        regression = linregress(x, np.log(means))
        rng = np.random.default_rng(
            _stable_seed(base_seed, "slope", model, hard_p)
        )
        bootstrap_slopes = np.empty(bootstrap_samples, dtype=float)
        # 这是“整条曲线斜率”的 bootstrap，与上面的单点均值 CI 是两回事：
        # 每次在每个 n 内重采样 30 个误差，再重新拟合一次整条直线。
        for draw in range(bootstrap_samples):
            boot_means = []
            for _, values in fitted:
                sample = values[rng.integers(0, len(values), size=len(values))]
                boot_means.append(sample.mean())
            bootstrap_slopes[draw] = linregress(x, np.log(np.maximum(boot_means, 1e-300))).slope
        slope_low, slope_high = np.quantile(bootstrap_slopes, [0.025, 0.975])
        # target_met 只检查斜率点估计是否落在预设区间，并不要求整个 CI 都在。
        target_met = slope_target[0] <= regression.slope <= slope_target[1]
        slope_row = {
            "model": model,
            "hard_p": hard_p,
            "radius": model_radius[model],
            "fit_min_n": fit_min_n,
            "fit_points": len(fitted),
            "slope": float(regression.slope),
            "slope_ci95_low": float(slope_low),
            "slope_ci95_high": float(slope_high),
            "r_squared": float(regression.rvalue**2),
            # error ~ n^slope；令 error=epsilon 后反解，样本复杂度的正指数是
            # -1/slope。slope=-1/2 时便得到 n ~ epsilon^(-2)。
            "epsilon_exponent": float(-1.0 / regression.slope),
            "target_low": slope_target[0],
            "target_high": slope_target[1],
            "target_met": target_met,
        }
        slope_rows.append(slope_row)
        slope_lookup[(model, hard_p)] = slope_row

    # plot.py 只需读取 summary_results.csv；把曲线级拟合结果复制到每个点，
    # 它就不必再同时 join slope_results.csv。
    for row in point_rows:
        fit = slope_lookup[(str(row["model"]), float(row["hard_p"]))]
        row.update({
            key: value
            for key, value in fit.items()
            if key not in {"model", "hard_p", "radius"}
        })
    return point_rows, slope_rows
