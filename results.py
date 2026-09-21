"""两种环境共用的 CSV、误差汇总、斜率与绘图"""

import csv
import hashlib
from collections import defaultdict
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress

from environments import case_definitions
from seeding import UNCERTAINTY_FAMILIES


MODEL_ORDER = tuple(f"{rect}_{family}" for rect in ("sa", "s")
                    for family in UNCERTAINTY_FAMILIES)
BOOTSTRAP_REPETITIONS = 10000
BOOTSTRAP_CONFIDENCE = .95
PLOT_FONT_SIZE = 10.5
RAW_FIELDS = [
    "sample_index", "model_index", "family_index", "case_index", "case_id", "environment", "hard_p", "instance_seed",
    "model", "rectangularity", "uncertainty", "radius", "f_k", "wasserstein_order", "ground_distance",
    "states", "actions", "n", "total_samples", "replicate", "seed", "gamma",
    "gain_true", "average_residual",
    "empirical_zero_entries", "error", "discounted_residual",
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


def _stable_seed(*parts):
    payload = "\0".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _bootstrap_mean_intervals(raw_rows, config):
    """从 raw trial 误差现场计算 percentile bootstrap 95% CI；不写回数据文件。"""
    groups = defaultdict(list)
    for row in raw_rows:
        if row["status"] != "ok":
            raise ValueError("cannot plot confidence intervals for failed solves")
        groups[(row["model"], row["case_id"], int(row["n"]))].append(row)
    cases = case_definitions(config["environment"])
    expected = set(product(MODEL_ORDER, [c["case_id"] for c in cases], config["sampling"]["n_values"]))
    if set(groups) != expected:
        raise ValueError("raw model/case/n set differs from config")
    replicates = config["sampling"]["replicates"]
    lower_pct = 50 * (1 - BOOTSTRAP_CONFIDENCE)
    upper_pct = 100 - lower_pct
    intervals = {}
    for key, cell in groups.items():
        if len(cell) != replicates or {int(r["replicate"]) for r in cell} != set(range(replicates)):
            raise ValueError(f"incomplete or duplicated raw trials: {key[0]}, {key[1]}, n={key[2]}")
        values = np.asarray([float(r["error"]) for r in cell])
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("raw errors must be finite and nonnegative")
        if replicates == 1:
            intervals[key] = (float(values[0]), float(values[0]))
            continue
        rng = np.random.default_rng(_stable_seed("mean-ci", *key, replicates, BOOTSTRAP_REPETITIONS))
        indices = rng.integers(0, replicates, size=(BOOTSTRAP_REPETITIONS, replicates))
        means = values[indices].mean(axis=1)
        low, high = np.percentile(means, [lower_pct, upper_pct])
        intervals[key] = (float(low), float(high))
    return intervals


def _slope_label(slope):
    return rf"slope = ${slope:.2f}$"


def _plot_curve(ax, curve, case, index, config, intervals=None):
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
        point_label, fit_label = f"{case['case_id']}, {_slope_label(slope)}", "_nolegend_"
        fit_color = color
    else:
        prefix = f"case {index + 1}, " if len(config["environment"]["instance_seeds"]) > 1 else ""
        point_label, fit_label = f"{prefix}mean error", f"{prefix}{_slope_label(slope)}"
        fit_color = "black"
    band = None
    if intervals is not None:
        lows, highs = np.asarray([intervals[(curve[0]["model"], case["case_id"], int(r["n"]))]
                                  for r in curve]).T
        positive = np.r_[mean[mean > 0], lows[lows > 0], highs[highs > 0]]
        if not len(positive):
            raise ValueError("confidence intervals are not positive on a log scale")
        lows = np.maximum(lows, positive.min() * .25)
        band = ax.fill_between(ns, lows, highs, color=color, alpha=.16, linewidth=0,
                               label="_nolegend_", zorder=1)
    points, = ax.plot(ns, mean, linestyle="none", marker=marker, color=color,
                      markersize=3, label=point_label, zorder=3)
    # fit_min_n 仅决定回归所用的数据；较小 n 上画出的部分是同一直线的外推。
    fit_ns = np.geomspace(ns[0], ns[-1], 160)
    fitted, = ax.plot(fit_ns, np.exp(intercept) * fit_ns**slope, "--",
                      color=fit_color, linewidth=.9, label=fit_label, zorder=2)
    return points, band, fitted


def _align_legend_markers(legend, y_shift=-.3):
    """Slightly lower marker-only legend handles to align with the text baseline."""
    handles = getattr(legend, "legend_handles", None) or getattr(legend, "legendHandles", ())
    for handle in handles:
        marker = getattr(handle, "get_marker", lambda: None)()
        linestyle = getattr(handle, "get_linestyle", lambda: None)()
        if marker in (None, "", "None") or linestyle not in (None, "", "None"):
            continue
        handle.set_ydata(np.asarray(handle.get_ydata(), dtype=float) + y_shift)


def _draw_model(ax, model, groups, cases, config, intervals, *, axis_labels):
    for index, case in enumerate(cases):
        curve = sorted(groups[(model, case["case_id"])], key=lambda r: int(r["n"]))
        _plot_curve(ax, curve, case, index, config, intervals)
    ax.set(xscale="log", yscale="log")
    ax.set_box_aspect(1)
    if axis_labels:
        ax.set(xlabel="number of samples per state-action pair",
               ylabel=r"mean $\ell_\infty$ error with 95% CI")
    env = config["environment"]
    radii = {float(r["radius"]) for case in cases for r in groups[(model, case["case_id"])]}
    radius_text = rf"; $\delta={next(iter(radii)):.4g}$" if len(radii) == 1 else "; case-specific radii"
    ax.text(.025, .035, f"{env['states']} states, {env['actions']} actions" + radius_text,
            transform=ax.transAxes, fontsize=PLOT_FONT_SIZE)
    ax.grid(which="major", color="#B8B8B8", linestyle="--", linewidth=.46, alpha=.52)
    ax.grid(which="minor", color="#D4D4D4", linestyle="--", linewidth=.28, alpha=.34)
    legend = ax.legend(loc="upper right", fontsize=PLOT_FONT_SIZE, borderpad=.38, labelspacing=.42,
                       handlelength=1.15, handletextpad=.38, frameon=True)
    _align_legend_markers(legend)
    legend.get_frame().set_linewidth(.9)
    legend.get_frame().set_edgecolor("#B8B8B8")


def _fit_square_plot(fig, ax, padding_inches=.06):
    """放大正方形绘图区并整体居中，文字外仅留少量安全边距。"""
    padding = padding_inches / fig.get_figwidth()
    # 绘图区变大后刻度可能变化，因此重新测量文字边界。
    for _ in range(3):
        fig.canvas.draw()
        content = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        position = ax.get_position()
        left, right = position.x0 - content.x0, content.x1 - position.x1
        bottom, top = position.y0 - content.y0, content.y1 - position.y1
        side = min(1 - 2*padding - left - right, 1 - 2*padding - bottom - top)
        ax.set_position(((1 - side + left - right) / 2,
                         (1 - side + bottom - top) / 2, side, side))


def plot_results(data, graph, config, smoke=False, raw_rows=None):
    """仅输出正方形单图，预定放在论文左下角的模型保留横纵轴名称。"""
    rows = read_csv(data / "summary_results.csv")
    intervals = _bootstrap_mean_intervals(raw_rows if raw_rows is not None else read_csv(data / "raw_results.csv"), config)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["case_id"])].append(row)
    cases = case_definitions(config["environment"])
    if set(groups) != set(product(MODEL_ORDER, [c["case_id"] for c in cases])):
        raise ValueError("summary model/case set differs from config")
    graph.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIX Two Text", "DejaVu Serif"],
        "mathtext.fontset": "cm", "font.size": PLOT_FONT_SIZE, "axes.linewidth": .65,
        "axes.labelsize": PLOT_FONT_SIZE, "xtick.labelsize": PLOT_FONT_SIZE,
        "ytick.labelsize": PLOT_FONT_SIZE, "legend.fontsize": PLOT_FONT_SIZE,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    labeled_models = {"s_tv"} if config["environment"]["type"] == "hard" else {"sa_tv", "s_tv"}
    for model in MODEL_ORDER:
        fig = plt.figure(figsize=(5, 5), dpi=600)
        ax = fig.add_axes((.10, .10, .80, .80))
        try:
            _draw_model(ax, model, groups, cases, config, intervals, axis_labels=model in labeled_models)
            _fit_square_plot(fig, ax)
            fig.savefig(graph / f"{model}.png", dpi=600)
        finally:
            plt.close(fig)
