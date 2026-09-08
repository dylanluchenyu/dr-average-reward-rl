"""读取汇总 CSV，为八个 hard-instance 模型生成论文图。

这个文件**不会重新抽样或求解 MDP**。它只读取 ``summary_results.csv``，
把每个 ``(model, p, n)`` 的平均误差和 95% CI 画出来。因此，改作图样式
时不用重新跑耗时实验；但如果数据文件还不存在，要先运行
``run_experiments.py``。

作图语法参照 Chen、Wang 和 Si 的 hard-instance 实验：三角/方块/圆点表示三组
参数，虚线表示 log-log 回归。本实验同样使用 ``p=0.1/0.5/0.9`` 三组 hard
instance 参数，并保留 30 次重复的均值与 95% CI；radius 固定为 0.1。

输出仅包括 8 个模型各自的一张 600-dpi PNG，不再生成 2×2、2×4、SVG 或 PDF。
小 marker 和很细的误差棒表示样本均值及其置信区间，同色细虚线表示由大样本
区间估计的 log-log 拟合；不使用实线连接数据点。拟合区间内用清晰虚线，左侧
未参与拟合的延伸段稍微变淡。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# 参考图使用 serif/Computer Modern 数学字体。保留常见 fallback，避免不同电脑
# 没装完全相同字体时作图失败。
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "STIX Two Text", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "cm"


MODEL_ORDER = [
    "sa_kl", "sa_fk", "sa_tv", "sa_wasserstein",
    "s_kl", "s_fk", "s_tv", "s_wasserstein",
]
# f_k 和 W_l 的具体下标会优先从实验 metadata.json 中读取。没有 metadata
# 时使用下面的通用标题，避免用户把 k/order 改掉后图仍错误地显示 f_2/W_2。
MODEL_TITLES = {
    "sa_kl": "SA-rectangular · KL",
    "sa_fk": r"SA-rectangular · $f_k$",
    "sa_tv": "SA-rectangular · TV",
    "sa_wasserstein": r"SA-rectangular · $W_\ell$",
    "s_kl": "S-rectangular · KL",
    "s_fk": r"S-rectangular · $f_k$",
    "s_tv": "S-rectangular · TV",
    "s_wasserstein": r"S-rectangular · $W_\ell$",
}
# 三组 p 从小到大固定使用参考论文的绿三角、红方块、蓝圆点。
# 除颜色外还有 marker 形状编码，因此黑白打印时仍能区分三条曲线。
COLORS = ["green", "red", "blue"]
MARKERS = ["^", "s", "o"]

def _read_csv(path: Path) -> list[dict[str, str]]:
    """读取 CSV；``DictReader`` 会把每行变成“列名 -> 字符串”的字典。"""

    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _math_number(value: float) -> str:
    """把 2.0 显示为 ``2``，同时保留 1.5 之类的非整数参数。"""

    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def _titles_from_metadata(summary_path: Path) -> dict[str, str]:
    """从 summary 旁边的 metadata 读取 f_k 的 k 和 Wasserstein 的阶数。

    ``summary_results.csv`` 本身不保存这两个参数，所以这里查看同目录的
    ``metadata.json``。若用户只复制了 summary，函数仍可作图，但会显示
    通用的 ``f_k``/``W_l``。一个 panel 若混入多个 k 或 order，则无法用单一
    标题准确描述，程序会直接报错提醒用户分开作图。
    """

    titles = MODEL_TITLES.copy()
    metadata_path = summary_path.with_name("metadata.json")
    if not metadata_path.exists():
        return titles

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    specs = metadata.get("model_specs", [])
    for model in ("sa_fk", "s_fk"):
        values = {float(spec["f_k"]) for spec in specs if spec.get("name") == model}
        if len(values) > 1:
            raise ValueError(f"{model} contains multiple k values; make separate panels")
        if values:
            prefix = "SA-rectangular" if model.startswith("sa_") else "S-rectangular"
            titles[model] = rf"{prefix} · $f_{{{_math_number(values.pop())}}}$"
    for model in ("sa_wasserstein", "s_wasserstein"):
        values = {
            float(spec["wasserstein_order"])
            for spec in specs
            if spec.get("name") == model
        }
        if len(values) > 1:
            raise ValueError(f"{model} contains multiple Wasserstein orders; make separate panels")
        if values:
            prefix = "SA-rectangular" if model.startswith("sa_") else "S-rectangular"
            titles[model] = rf"{prefix} · $W_{{{_math_number(values.pop())}}}$"
    return titles


def _style() -> None:
    """集中设置字号、边框和线宽，让全部输出保持参考论文的视觉语法。"""

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIX Two Text", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 8.0,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.2,
        "axes.titleweight": "regular",
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#3A3A3A",
        "axes.spines.right": True,
        "axes.spines.top": True,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.4,
        "legend.frameon": True,
        "legend.framealpha": 1.0,
        "legend.fancybox": True,
        "lines.linewidth": 0.95,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def _group(summary_rows: list[dict[str, str]]) -> dict[tuple[str, float], list[dict[str, str]]]:
    """按 ``(model, hard_p)`` 分组，并让每条曲线按 n 从小到大排列。"""

    grouped: dict[tuple[str, float], list[dict[str, str]]] = defaultdict(list)
    for row in summary_rows:
        grouped[(row["model"], float(row["hard_p"]))].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda row: int(row["n"]))
    return grouped


def _draw_model(
    ax: plt.Axes,
    model: str,
    grouped: dict,
    title: str,
    compact: bool = False,
) -> None:
    """在一个坐标轴上画三组 p、小 marker、CI 和细回归虚线。"""

    keys = sorted(key for key in grouped if key[0] == model)
    if not keys:
        raise ValueError(f"summary contains no rows for model {model!r}")
    if len(keys) > len(COLORS):
        raise ValueError(
            f"{model} has {len(keys)} p values, but this layout supports at most 3"
        )

    for index, (_, hard_p) in enumerate(keys):
        rows = grouped[(model, hard_p)]
        # CSV 读进来都是字符串；画图前转换成整数或浮点数组。
        n = np.asarray([int(row["n"]) for row in rows])
        mean = np.asarray([float(row["mean_error"]) for row in rows])
        low = np.asarray([float(row["ci95_low"]) for row in rows])
        high = np.asarray([float(row["ci95_high"]) for row in rows])
        slope = float(rows[0]["slope"])
        fit_min_n = int(rows[0]["fit_min_n"])
        color, marker = COLORS[index], MARKERS[index]
        # 括号里的 slope 是 log(error) 对 log(n) 的回归斜率；理论预期约 -0.5。
        label = rf"$\mathfrak{{p}}={hard_p:g}$ (slope={slope:.2f})"
        # 与参考论文相同，原始结果只画 marker，不用实线相连。这里额外保留竖直
        # bootstrap 95% CI，因为每个点是 30 次独立重复的均值。
        ax.errorbar(
            n, mean,
            yerr=np.vstack((np.maximum(0.0, mean - low), np.maximum(0.0, high - mean))),
            fmt="none", ecolor=color, elinewidth=0.34 if compact else 0.46,
            capsize=0.7 if compact else 1.0, capthick=0.34,
            alpha=0.18 if compact else 0.24, label="_nolegend_", zorder=2.8,
        )
        ax.plot(
            n, mean, color=color, marker=marker,
            markersize=2.4 if compact else 3.1,
            markerfacecolor=color, markeredgecolor=color, markeredgewidth=0.15,
            linestyle="none", alpha=0.98, label="_nolegend_", zorder=4,
        )
        # 斜率只用 n >= fit_min_n 的点拟合，但原始均值点全部保留在图上。
        mask = n >= fit_min_n
        fit_x = np.log(n[mask])
        intercept = float(np.mean(np.log(mean[mask]) - slope * fit_x))
        # slope 仍只由 n>=fit_min_n 的点估计。为了像参考论文一样清楚显示完整
        # 斜线，把同一个函数向左延伸；但未参与拟合的 n<fit_min_n 段显著变淡，
        # 让读者一眼看出它只是外推。括号中的数始终是真实的 tail-fit slope。
        fit_start = max(float(fit_min_n), float(n.min()))
        if float(n.min()) < fit_start:
            extrapolated_n = np.geomspace(float(n.min()), fit_start, 120)
            extrapolated = np.exp(intercept) * extrapolated_n**slope
            ax.plot(
                extrapolated_n, extrapolated, color=color, linestyle="--",
                dashes=(4.0, 2.2), linewidth=0.72 if compact else 0.9,
                alpha=0.56, label="_nolegend_", zorder=2,
            )
        fit_n = np.geomspace(fit_start, float(n.max()), 160)
        fitted = np.exp(intercept) * fit_n**slope
        ax.plot(
            fit_n, fitted, color=color, linestyle="--", dashes=(4.0, 2.2),
            linewidth=0.72 if compact else 0.9, alpha=0.90,
            label=label, zorder=2,
        )

    # 双 log 坐标把 error ≈ C*n^slope 变成近似直线，便于检查 slope≈-1/2。
    # shared-axis 网格中，第一个 panel 设置 log scale 后会同步到其余 panel。
    # 不重复设置已经是 log 的空坐标轴，否则 Matplotlib 会把共享 xlim 意外扩到
    # 10^0，产生一个数据范围之外的刻度。
    if ax.get_xscale() != "log":
        ax.set_xscale("log")
    if ax.get_yscale() != "log":
        ax.set_yscale("log")
    ax.set_title(title, pad=4, fontsize=9.2 if compact else 12.0)
    ax.set_axisbelow(True)
    # 参考图在 major/minor ticks 都使用浅灰虚线网格。
    ax.grid(which="major", color="#B8B8B8", linestyle="--", linewidth=0.46, alpha=0.52)
    ax.grid(which="minor", color="#D4D4D4", linestyle="--", linewidth=0.28, alpha=0.34)
    ax.tick_params(
        which="major", direction="out", length=2.8 if compact else 3.4,
        width=0.62, labelsize=6.8 if compact else 9.0,
    )
    ax.tick_params(
        which="minor", direction="out", length=1.6 if compact else 2.0,
        width=0.42,
    )
    legend = ax.legend(
        loc="upper right", handlelength=2.45, borderaxespad=0.38,
        borderpad=0.42, labelspacing=0.34,
        fontsize=6.2 if compact else 9.0,
        facecolor="white", edgecolor="#BEBEBE",
    )
    legend.get_frame().set_linewidth(0.55)


def make_figures(summary_path: Path, graph_dir: Path) -> list[Path]:
    """从 summary CSV 生成 8 张独立的 600-dpi PNG。"""

    _style()
    summary_rows = _read_csv(summary_path)
    if not summary_rows:
        raise ValueError(f"summary CSV is empty: {summary_path}")
    grouped = _group(summary_rows)
    titles = _titles_from_metadata(summary_path)
    graph_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    # 每个模型只输出一张图；文件名就是模型名，例如 sa_kl.png。
    for model in MODEL_ORDER:
        # 参考图约为 10:6；5×3 保持同一宽高比，元素尺寸也按比例缩小。
        fig, ax = plt.subplots(figsize=(5.0, 3.0), constrained_layout=True)
        _draw_model(ax, model, grouped, titles[model])
        ax.set_xlabel(r"number of samples per state--action pair, $n$", fontsize=12.0)
        ax.set_ylabel(r"mean $\ell_\infty$ error", fontsize=12.0)
        stem = graph_dir / model
        fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
        outputs.append(stem.with_suffix(".png"))
        plt.close(fig)
    return outputs


def plot_large_scale(
    summary_path: Path,
    output_dir: Path,
    *,
    states: int,
    actions: int,
    num_trials: int,
    smoke: bool = False,
) -> list[Path]:
    """复用正文图风格，画附录固定 Garnet 环境的 SA-KL、SA-TV 两张图。

    输入每行是一个 (model, n) 的汇总；CI 必须来自独立 trial 的 percentile
    bootstrap。每个 trial 先对状态取最大绝对误差，再对 trial 求平均。
    灰色虚线固定为 n^(-1/2)，在最大 n 的均值处对齐，仅作为速率参考，
    不是回归线。全部样本点都展示；输出文件已存在时拒绝覆盖旧结果。
    """

    summary_path, output_dir = Path(summary_path), Path(output_dir)
    rows = _read_csv(summary_path)
    models = ("sa_kl", "sa_tv")
    if {row["model"] for row in rows} != set(models):
        raise ValueError("large-scale summary must contain exactly sa_kl and sa_tv")
    if states < 1 or actions < 1 or num_trials < 2:
        raise ValueError("positive state/action counts and at least 2 trials are required")
    outputs = [output_dir / f"{model}.{extension}"
               for model in models for extension in ("pdf", "png")]
    for target in outputs:
        if target.exists():
            raise FileExistsError(f"figure already exists; choose a new output directory: {target}")

    # 先检查两张图的数据，再创建文件，避免发现第二个模型有问题时留下半套图。
    groups = {}
    for model in models:
        group = sorted((row for row in rows if row["model"] == model),
                       key=lambda row: int(row["n"]))
        n = np.array([int(row["n"]) for row in group])
        mean = np.array([float(row["mean_error"]) for row in group])
        low = np.array([float(row["ci95_low"]) for row in group])
        high = np.array([float(row["ci95_high"]) for row in group])
        radii = {float(row["radius"]) for row in group}
        if len(radii) != 1 or any(int(row["replicates"]) != num_trials for row in group):
            raise ValueError(f"{model}: use one fixed radius and {num_trials} trials at every n")
        if len(n) < 2 or len(set(n)) != len(n) or np.any(n <= 0):
            raise ValueError(f"{model}: need at least two distinct positive sample sizes")
        if not np.all(np.isfinite([mean, low, high])) or np.any(low > high):
            raise ValueError(f"{model}: invalid mean or confidence interval")
        if np.any(mean <= 0) or np.any(low <= 0) or np.any(high <= 0):
            raise ValueError(f"{model}: log axes require positive errors and CI bounds; no points were removed")
        groups[model] = (n, mean, low, high, radii.pop())

    output_dir.mkdir(parents=True, exist_ok=True)
    # rc_context 恢复进入函数前的设置，不影响已有 hard-instance 作图命令。
    with mpl.rc_context():
        _style()
        mpl.rcParams["pdf.fonttype"] = 42
        for index, model in enumerate(models):
            n, mean, low, high, radius = groups[model]
            color, marker = COLORS[index], MARKERS[index]
            fig, ax = plt.subplots(figsize=(5.0, 3.0))
            try:
                fig.subplots_adjust(left=0.14, right=0.975, bottom=0.27, top=0.87)
                ax.set_xscale("log")
                ax.set_yscale("log")
                # 直接画区间上下界，不要求 percentile CI 必须包含样本均值。
                ax.vlines(n, low, high, color=color, linewidth=0.65, alpha=0.5,
                          label="95% percentile bootstrap CI", zorder=3)
                ax.plot(n, mean, linestyle="none", marker=marker, markersize=3.2,
                        markeredgewidth=0.2, color=color, zorder=4,
                        label=f"mean error ({num_trials} independent trials)")
                reference_n = np.geomspace(float(n[0]), float(n[-1]), 160)
                reference = mean[-1] * np.sqrt(float(n[-1]) / reference_n)
                ax.plot(reference_n, reference, color="#555555", linestyle="--",
                        linewidth=0.9, label=r"$n^{-1/2}$ reference", zorder=2)
                suffix = " · smoke test" if smoke else ""
                ax.set_title(MODEL_TITLES[model] + suffix, fontsize=11, pad=7)
                ax.set_xlabel("number of samples per state-action pair", fontsize=10)
                ax.set_ylabel("average error", fontsize=11)
                ax.text(0.025, 0.035,
                        f"{states} states, {actions} actions; " + rf"$\delta={radius:g}$",
                        transform=ax.transAxes, fontsize=7.4,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1})
                ax.set_axisbelow(True)
                ax.grid(which="major", color="#B8B8B8", linestyle="--", linewidth=0.46, alpha=0.52)
                ax.grid(which="minor", color="#D4D4D4", linestyle="--", linewidth=0.28, alpha=0.34)
                ax.tick_params(which="major", direction="out", length=3.4, width=0.62, labelsize=9)
                ax.tick_params(which="minor", direction="out", length=2.0, width=0.42)
                ax.margins(x=0.07, y=0.15)
                # 某些 Matplotlib 版本的 vlines 会让空 log 轴保留默认 x=1。
                # 根据实际 n 显式设置范围，避免空白区域和被图例遮住的小样本点。
                x_padding = (float(n[-1]) / float(n[0])) ** 0.07
                ax.set_xlim(float(n[0]) / x_padding, float(n[-1]) * x_padding)
                y_min = min(float(low.min()), float(reference.min()))
                y_max = max(float(high.max()), float(reference.max()))
                y_padding = max(1.1, (y_max / y_min) ** 0.12)
                ax.set_ylim(y_min / y_padding, y_max * y_padding)
                # 先显示实测均值，再显示区间和理论参考的图例，清楚区分含义。
                handles, labels = ax.get_legend_handles_labels()
                legend = ax.legend([handles[i] for i in (1, 0, 2)],
                                   [labels[i] for i in (1, 0, 2)],
                                   loc="upper right", fontsize=6.8, handlelength=2.2,
                                   facecolor="white", edgecolor="#BEBEBE")
                legend.get_frame().set_linewidth(0.55)
                fig.text(0.14, 0.055,
                         "Error: maximum over states, then mean over independent trials.\n"
                         "Reference aligned at largest n; fixed environment and radius.",
                         ha="left", va="center", fontsize=6.8)
                for extension in ("pdf", "png"):
                    fig.savefig(output_dir / f"{model}.{extension}", dpi=600)
            finally:
                plt.close(fig)
    return outputs


def main() -> None:
    """解析命令行参数；不传参数时读取正式数据并写入 ``graph/``。"""

    lu_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=lu_root / "data" / "hard_instance_8models" / "summary_results.csv")
    parser.add_argument("--graph-dir", type=Path, default=lu_root / "graph")
    args = parser.parse_args()
    outputs = make_figures(args.summary, args.graph_dir)
    print(f"created {len(outputs)} figure files in {args.graph_dir}")


if __name__ == "__main__":
    # 只有 ``python plot_experiments.py`` 直接运行本文件时才进入 main()。
    main()
