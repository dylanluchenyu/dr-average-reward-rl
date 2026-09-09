"""两种环境共用的 CSV、误差汇总、斜率与绘图；不计算 bootstrap 或 CI。"""

import csv
from collections import defaultdict
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress

from environments import case_definitions


MODEL_ORDER = tuple(f"{rect}_{family}" for rect in ("sa", "s")
                    for family in ("kl", "fk", "tv", "wasserstein"))
RAW_FIELDS = [
    "sample_index", "model_index", "case_index", "case_id", "environment", "hard_p", "instance_seed",
    "model", "rectangularity", "uncertainty", "radius", "f_k", "wasserstein_order", "ground_distance",
    "states", "actions", "n", "total_samples", "replicate", "seed", "gamma",
    "gain_true", "gain_lower", "gain_upper", "average_residual", "average_oracle_gap",
    "empirical_zero_entries", "error", "error_numerical_bound", "discounted_residual", "oracle_gap",
    "iterations", "estimate_min", "estimate_max", "status", "message",
]


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(rows, config):
    """在 (model, case_id, n) 内对 trial 的最大状态误差求均值，再逐曲线做 OLS。"""
    groups = defaultdict(list)
    for row in rows:
        if row["status"] != "ok":
            raise ValueError("cannot summarize failed solves")
        groups[(row["model"], row["case_id"], int(row["n"]))].append(row)
    cases = case_definitions(config["environment"])
    expected = set(product(MODEL_ORDER, [c["case_id"] for c in cases], config["sampling"]["n_values"]))
    if set(groups) != expected:
        raise ValueError("missing or unexpected (model, case, n) cells")
    replicates = config["sampling"]["replicates"]
    points, curves = [], defaultdict(list)
    for (model, case_id, n), cell in sorted(groups.items()):
        if len(cell) != replicates or {int(r["replicate"]) for r in cell} != set(range(replicates)):
            raise ValueError(f"incomplete or duplicated trials: {model}, {case_id}, n={n}")
        values = np.asarray([float(r["error"]) for r in cell])
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("errors must be finite and nonnegative")
        if len({float(r["radius"]) for r in cell}) != 1:
            raise ValueError("radius changes within a cell")
        first = cell[0]
        point = {key: first[key] for key in (
            "case_id", "environment", "hard_p", "instance_seed", "model", "radius", "states", "actions")}
        point.update(n=n, replicates=replicates, mean_error=float(values.mean()),
                     sample_std=float(values.std(ddof=1)))
        points.append(point)
        curves[(model, case_id)].append(point)
    slopes = []
    fit_min_n, target = config["statistics"]["fit_min_n"], config["statistics"]["slope_target"]
    for (model, case_id), curve in sorted(curves.items()):
        if len({p["radius"] for p in curve}) != 1:
            raise ValueError("radius must stay fixed along a curve")
        fitted = [p for p in curve if p["n"] >= fit_min_n]
        if len(fitted) < 3 or any(p["mean_error"] <= 0 for p in curve):
            raise ValueError(f"need positive errors and >=3 fitted points: {model}, {case_id}")
        regression = linregress(np.log([p["n"] for p in fitted]), np.log([p["mean_error"] for p in fitted]))
        fit = {
            "fit_min_n": fit_min_n, "fit_points": len(fitted),
            "slope": float(regression.slope), "intercept": float(regression.intercept),
            "r_squared": float(regression.rvalue**2),
            "epsilon_exponent": float(-1 / regression.slope) if regression.slope < 0 else "",
            "target_low": target[0] if target else "", "target_high": target[1] if target else "",
            "target_met": bool(target[0] <= regression.slope <= target[1]) if target else "",
        }
        slopes.append({"model": model, "case_id": case_id, "radius": curve[0]["radius"], **fit})
        for point in curve:
            point.update(fit)
    return points, slopes


def _plot_curve(ax, curve, case, index, config):
    """保留既有拟合参数，将直线画满样本量范围；Garnet 拟合线用黑色且不标 seed。"""
    ns = np.asarray([int(r["n"]) for r in curve])
    mean = np.asarray([float(r["mean_error"]) for r in curve])
    if (ns.tolist() != config["sampling"]["n_values"] or np.any(mean <= 0)
            or not np.isfinite(mean).all()
            or any(int(r["replicates"]) != config["sampling"]["replicates"] for r in curve)):
        raise ValueError(f"summary data differs from config: {curve[0]['model']}, {case['case_id']}")
    colors, markers = ["green", "red", "blue", "#8B5DA8", "#B77721"], ["^", "s", "o", "D", "v"]
    color, marker = colors[index % len(colors)], markers[index % len(markers)]
    slope, intercept = float(curve[0]["slope"]), float(curve[0]["intercept"])
    if config["environment"]["type"] == "hard":
        point_label, fit_label = f"{case['case_id']}, slope={slope:.2f}", "_nolegend_"
        fit_color = color
    else:
        prefix = f"case {index + 1}, " if len(config["environment"]["instance_seeds"]) > 1 else ""
        point_label, fit_label = f"{prefix}mean error", f"{prefix}slope={slope:.2f}"
        fit_color = "black"
    points, = ax.plot(ns, mean, linestyle="none", marker=marker, color=color,
                      markersize=3, label=point_label, zorder=3)
    # fit_min_n 仅决定回归所用的数据；较小 n 上画出的部分是同一直线的外推。
    fit_ns = np.geomspace(ns[0], ns[-1], 160)
    fitted, = ax.plot(fit_ns, np.exp(intercept) * fit_ns**slope, "--",
                      color=fit_color, linewidth=.9, label=fit_label, zorder=2)
    return points, fitted


def plot_results(data, graph, config, smoke=False):
    """每个 model 一张图，每个 case 一条曲线；所有实验用同一种版式和命名。"""
    rows = read_csv(data / "summary_results.csv")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["case_id"])].append(row)
    cases = case_definitions(config["environment"])
    if set(groups) != set(product(MODEL_ORDER, [c["case_id"] for c in cases])):
        raise ValueError("summary model/case set differs from config")
    graph.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIX Two Text", "DejaVu Serif"],
        "mathtext.fontset": "cm", "font.size": 8, "axes.linewidth": .65,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    names = {"kl": "KL", "fk": r"$f_2$", "tv": "TV", "wasserstein": r"$W_2$"}
    for model in MODEL_ORDER:
        fig, ax = plt.subplots(figsize=(5, 3), constrained_layout=True)
        try:
            for index, case in enumerate(cases):
                curve = sorted(groups[(model, case["case_id"])], key=lambda r: int(r["n"]))
                _plot_curve(ax, curve, case, index, config)
            rect, family = model.split("_", 1)
            suffix = " · smoke" if smoke else ""
            ax.set(xscale="log", yscale="log", title=f"{rect.upper()}-rectangular · {names[family]}{suffix}",
                   xlabel="number of samples per state-action pair", ylabel=r"mean $\ell_\infty$ error")
            env = config["environment"]
            radii = {float(r["radius"]) for r in rows if r["model"] == model}
            radius_text = rf"; $\delta={next(iter(radii)):.4g}$" if len(radii) == 1 else "; case-specific radii"
            ax.text(.025, .035, f"{env['states']} states, {env['actions']} actions" + radius_text,
                    transform=ax.transAxes, fontsize=7)
            ax.grid(which="major", color="#B8B8B8", linestyle="--", linewidth=.46, alpha=.52)
            ax.grid(which="minor", color="#D4D4D4", linestyle="--", linewidth=.28, alpha=.34)
            ax.legend(loc="upper right", fontsize=7)
            fig.savefig(graph / f"{model}.png", dpi=600)
        finally:
            plt.close(fig)
