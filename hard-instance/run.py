"""Hard-instance 的唯一入口：运行八模型实验、统计结果并生成八张图。

数据流可以概括为：读取 config -> 生成三组 p 的真实模型 -> 为每个
``(p, n, replicate)`` 抽一次经验转移核 -> 让同一 p 下的 8 个模型共享该核
-> 求误差 -> 汇总 -> 写文件。每个 uncertainty 的 radius 固定为 0.1。
所有鲁棒 Bellman 数学仍在 ``dr_rl_empirical.py``，环境和抽样在
``hard_instance.py``，统计在 ``statistics_helpers.py``。
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import matplotlib as mpl
import matplotlib.pyplot as plt

from dr_rl_empirical import make_spec, solve_average, solve_discounted
from hard_instance import HardInstance, derive_seed
from statistics_helpers import summarize


# 下面两个列表固定 CSV 的列顺序。这样即使 dict 的构造顺序改变，输出表也
# 仍然便于阅读和逐字节比较。
RAW_FIELDS = [
    "sample_id", "model", "rectangularity", "uncertainty", "radius", "f_k",
    "wasserstein_order", "ground_distance", "hard_p", "n", "gamma", "replicate",
    "seed", "estimate_state0", "estimate_state1", "true_gain", "error",
    "discounted_residual", "average_residual", "effective_p_state0",
    "effective_p_state1", "status", "message",
]
KERNEL_FIELDS = [
    "sample_id", "n", "replicate", "seed", "hard_p",
    "count_s0_a0_to0", "count_s0_a1_to0", "count_s1_a0_to0", "count_s1_a1_to0",
    "phat_s0_a0_to0", "phat_s0_a1_to0", "phat_s1_a0_to0", "phat_s1_a1_to0",
]


def _write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    """创建父目录并把一组 dict 写成带表头的 CSV。

    文件以 ``w`` 模式打开，因此重复使用同一 output 目录会覆盖同名旧表。
    ``extrasaction='ignore'`` 表示 row 中不属于这张表的额外 key 不会被写入。
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _git_commit(path: Path) -> str | None:
    """若代码位于 Git 仓库中，记录 commit；否则返回 ``None``。

    这个值只用于 metadata 追溯代码版本，不参与任何数值计算。
    """

    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _evaluate_sample(task: tuple[dict, list, dict]) -> tuple[dict, list[dict]]:
    """完成一个 ``(n, replicate)`` 任务。

    一个 worker 在这里先独立抽取 1 个经验 kernel，然后让同一个 p 下的
    8 个模型共享它。返回值是 1 条 sampled-kernel 记录和 8 条模型结果；
    共享样本能让模型之间的比较具有配对性。
    """

    # ProcessPoolExecutor 需要容易序列化的数据，所以 task 中只放普通
    # dict/list；进入子进程后再创建 HardInstance 和 ModelSpec。
    settings, serialized_specs, truth = task
    instance = HardInstance(float(settings["hard_p"]))
    n = int(settings["n"])
    replicate = int(settings["replicate"])
    seed = int(settings["seed"])
    # sample_id 是人能读懂的唯一编号，例如 p0.1_n001000_r07。
    sample_id = f"p{instance.transition_probability:.1f}_n{n:06d}_r{replicate:02d}"
    # 这是本任务唯一一次 MDP 抽样。后面的模型循环不会再次抽数据。
    empirical, counts = instance.sample_empirical_kernel(n, seed)
    # 二状态下记录“去 state 0 的次数/概率”就够了；去 state 1 可由
    # n-count 或 1-phat 恢复。
    kernel_row = {
        "sample_id": sample_id,
        "n": n,
        "replicate": replicate,
        "seed": seed,
        "hard_p": instance.transition_probability,
        "count_s0_a0_to0": int(counts[0, 0, 0]),
        "count_s0_a1_to0": int(counts[0, 1, 0]),
        "count_s1_a0_to0": int(counts[1, 0, 0]),
        "count_s1_a1_to0": int(counts[1, 1, 0]),
        "phat_s0_a0_to0": float(empirical[0, 0, 0]),
        "phat_s0_a1_to0": float(empirical[0, 1, 0]),
        "phat_s1_a0_to0": float(empirical[1, 0, 0]),
        "phat_s1_a1_to0": float(empirical[1, 1, 0]),
    }
    # 论文 discounted reduction 指定 gamma_n = 1 - n^{-1/2}。
    gamma = 1.0 - n**-0.5
    rows: list[dict[str, object]] = []
    for model_name, radius, parameters in serialized_specs:
        spec = make_spec(model_name, float(radius), **parameters)
        # truth 是该 p 和模型在 population kernel 上的 g_delta^*。
        truth_row = truth[
            f"{instance.transition_probability:.17g}|{model_name}|{radius:.17g}"
        ]
        base = {
            "sample_id": sample_id,
            "model": model_name,
            "rectangularity": spec.rectangularity,
            "uncertainty": spec.uncertainty,
            "radius": spec.radius,
            "f_k": spec.f_k if spec.uncertainty == "fk" else "",
            "wasserstein_order": spec.wasserstein_order if spec.uncertainty == "wasserstein" else "",
            "ground_distance": spec.ground_distance if spec.uncertainty == "wasserstein" else "",
            "hard_p": instance.transition_probability,
            "n": n,
            "gamma": gamma,
            "replicate": replicate,
            "seed": seed,
            "true_gain": truth_row["gain"],
            "average_residual": truth_row["residual"],
        }
        try:
            solution = solve_discounted(empirical, instance.state_reward, gamma, spec)
            estimate = solution.scaled_value
            # 先分别计算两个 state 的绝对误差，再取较大的那个。这就是一次
            # replicate 的 l_infinity error；此处绝对不能对两个 state 求平均。
            state_errors = np.abs(estimate - truth_row["gain"])
            linf_error = float(np.max(state_errors))
            # ``base | {...}`` 是 Python 3.9+ 的字典合并语法：公共列在 base，
            # 本次成功求解产生的列放在右边。
            rows.append(
                base
                | {
                    "estimate_state0": float(estimate[0]),
                    "estimate_state1": float(estimate[1]),
                    "error": linf_error,
                    "discounted_residual": solution.residual,
                    "effective_p_state0": float(solution.effective_probability[0]),
                    "effective_p_state1": float(solution.effective_probability[1]),
                    "status": "ok",
                    "message": "",
                }
            )
        except Exception as exc:  # recorded instead of silently dropping a failed cell
            rows.append(
                base
                | {
                    "estimate_state0": "", "estimate_state1": "", "error": "",
                    "discounted_residual": "", "effective_p_state0": "",
                    "effective_p_state1": "", "status": "failed",
                    "message": f"{type(exc).__name__}: {exc}",
                }
            )
    return kernel_row, rows


def run(config_path: Path, output_dir: Path, workers_override: int | None = None,
        smoke: bool = False) -> None:
    """根据 JSON 配置完成抽样、求解、统计和落盘。

    ``config_path`` 指定参数文件；``output_dir`` 是数据输出目录；命令行的
    ``--workers`` 若给出，会覆盖 JSON 中的 worker 数，但仍最多使用 8 个。
    """

    started = time.perf_counter()
    # 第 1 步：读配置。p_values 决定每张图的三条线；states/actions/reward
    # 等文字用于自说明，模型结构仍固定在 hard_instance.py 中。
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if smoke:
        # 小测试沿用正式模型、半径和 p；只缩小样本点、重复次数和 bootstrap 次数。
        # 这使 smoke 检查的是当前 config，而不是另一份可能过期的配置文件。
        config["experiment_name"] = str(config["experiment_name"]) + "_smoke"
        config["sampling"].update({
            "n_values": [100, 1000, 10000, 100000],
            "replicates": 2,
            "workers": 2,
        })
        config["statistics"]["bootstrap_samples"] = 50
    p_values = [float(p) for p in config["hard_instance"]["p_values"]]
    if len(p_values) != 3 or len(set(p_values)) != 3:
        raise ValueError("hard_instance.p_values must contain three distinct values")
    # 逐个构造一次可以尽早发现 p=0/1 等非法设置。
    instances = {hard_p: HardInstance(hard_p) for hard_p in p_values}

    # 第 2 步：8 个模型各固定一个 radius。三条曲线来自 p，而不是 radius。
    serialized_specs: list[tuple[str, float, dict[str, float]]] = []
    for model_name, model_config in config["models"].items():
        parameters: dict[str, float] = {}
        if "k" in model_config:
            parameters["k"] = float(model_config["k"])
        if "order" in model_config:
            parameters["order"] = float(model_config["order"])
        if "ground_distance" in model_config:
            parameters["ground_distance"] = float(model_config["ground_distance"])
        serialized_specs.append((
            model_name, float(model_config["radius"]), parameters.copy(),
        ))

    # 第 3 步：为每个 (p, model) 在真实 population kernel 上求 benchmark。
    truth: dict[str, dict[str, float]] = {}
    for hard_p, instance in instances.items():
        for model_name, radius, parameters in serialized_specs:
            spec = make_spec(model_name, radius, **parameters)
            solution = solve_average(
                instance.transition, instance.state_reward, spec,
            )
            key = f"{hard_p:.17g}|{model_name}|{radius:.17g}"
            truth[key] = {
                "gain": solution.gain,
                "residual": solution.residual,
            }

    # 第 4 步：构造 3 个 p x 20 个 n x 30 个 replicate = 1800 个任务。
    # 派生 seed 由 (base_seed,p,n,replicate) 决定，并行顺序不影响数据。
    tasks = []
    for hard_p in p_values:
        for n in config["sampling"]["n_values"]:
            for replicate in range(int(config["sampling"]["replicates"])):
                seed = derive_seed(
                    int(config["sampling"]["base_seed"]),
                    hard_p,
                    int(n),
                    replicate,
                )
                tasks.append(({
                    "hard_p": hard_p,
                    "n": int(n),
                    "replicate": replicate,
                    "seed": seed,
                }, serialized_specs, truth))

    # 第 5 步：学习/调试可用 1 worker；正式实验最多并行使用 8 个进程。
    workers = workers_override or int(config["sampling"]["workers"])
    workers = max(1, min(workers, 8, os.cpu_count() or 1))
    if workers == 1:
        outputs = map(_evaluate_sample, tasks)
    else:
        executor = ProcessPoolExecutor(max_workers=workers)
        outputs = executor.map(_evaluate_sample, tasks, chunksize=1)

    # map/executor.map 都按 task 输入顺序产出结果。这里仍在末尾显式排序，
    # 防止以后改变并行实现时破坏“不同 worker 数得到相同 CSV”的性质。
    kernel_rows: list[dict[str, object]] = []
    raw_rows: list[dict[str, object]] = []
    try:
        for kernel_row, result_rows in outputs:
            kernel_rows.append(kernel_row)
            raw_rows.extend(result_rows)
    finally:
        if workers != 1:
            executor.shutdown(wait=True)

    kernel_rows.sort(key=lambda row: (
        float(row["hard_p"]), int(row["n"]), int(row["replicate"]),
    ))
    raw_rows.sort(key=lambda row: (
        str(row["model"]), float(row["hard_p"]), int(row["n"]),
        int(row["replicate"]),
    ))
    # 第 6 步：完整性检查。正式配置应为 8 specs x 1800 kernels = 14400 行；
    # 任何求解失败都会使程序报错，而不是悄悄删掉难看的数据点。
    expected = len(serialized_specs) * len(tasks)
    failed = sum(row["status"] != "ok" for row in raw_rows)
    if len(raw_rows) != expected or failed:
        raise RuntimeError(f"expected {expected} successful rows; got {len(raw_rows)} rows with {failed} failures")

    # 第 7 步：计算每个点的均值/CI，以及每条曲线的 slope/CI/R^2。
    point_rows, slope_rows = summarize(
        raw_rows,
        int(config["statistics"]["bootstrap_samples"]),
        int(config["sampling"]["base_seed"]),
        int(config["statistics"]["fit_min_n"]),
        tuple(float(x) for x in config["statistics"]["slope_target"]),
    )

    # 第 8 步：写出四张机器可读表。相同目录中的同名文件会被覆盖。
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "sampled_kernels.csv", kernel_rows, KERNEL_FIELDS)
    _write_csv(output_dir / "raw_results.csv", raw_rows, RAW_FIELDS)
    _write_csv(output_dir / "summary_results.csv", point_rows, list(point_rows[0]))
    _write_csv(output_dir / "slope_results.csv", slope_rows, list(slope_rows[0]))

    duration = time.perf_counter() - started
    total_transitions = (
        len(p_values)
        * sum(int(n) for n in config["sampling"]["n_values"])
        * int(config["sampling"]["replicates"])
        * 4
    )
    # metadata 记录“用什么参数和软件跑的”；它和 RUN_REPORT 都不参与作图。
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": duration,
        "status": "completed",
        "config_file": str(config_path.resolve()),
        "config": config,
        "model_specs": [asdict(make_spec(name, radius, **parameters)) for name, radius, parameters in serialized_specs],
        "rows": {"sampled_kernels": len(kernel_rows), "raw_results": len(raw_rows), "summary_results": len(point_rows), "slope_results": len(slope_rows)},
        "total_generated_transitions": total_transitions,
        "workers": workers,
        "git_commit": _git_commit(Path(__file__).resolve().parent),
        "environment": {
            "platform": platform.platform(), "python": sys.version.split()[0],
            "numpy": np.__version__, "scipy": scipy.__version__,
            "matplotlib": importlib.metadata.version("matplotlib"),
        },
        "checks": {
            "all_cells_have_requested_replicates": all(int(row["replicates"]) == int(config["sampling"]["replicates"]) for row in point_rows),
            "max_discounted_residual": max(float(row["discounted_residual"]) for row in raw_rows),
            "max_average_residual": max(float(row["average_residual"]) for row in raw_rows),
            "slope_target_passed": sum(bool(row["target_met"]) for row in slope_rows),
            "slope_target_total": len(slope_rows),
        },
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = f"""## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run
- Origin Date: {metadata['created_utc']}
- Verification Status: RUN COMPLETED; independent checks are recorded separately
- Version Label: hard_instance_8models_v1

## Experiment Result

- **ID**: hard-instance-8-models
- **Type**: simulation
- **Status**: completed
- **Command**: `python run.py`
- **Duration**: {duration:.3f} seconds
- **Rows**: {len(raw_rows)} raw results; {len(kernel_rows)} independently sampled kernels
- **Failures**: {failed}
- **Maximum discounted residual**: {metadata['checks']['max_discounted_residual']:.3e}
- **Maximum average residual**: {metadata['checks']['max_average_residual']:.3e}
- **Slope target met**: {metadata['checks']['slope_target_passed']}/{metadata['checks']['slope_target_total']} curves

### Output Files

`sampled_kernels.csv`, `raw_results.csv`, `summary_results.csv`, `slope_results.csv`, and `metadata.json` are in this directory.

### Anomalies Detected

See `slope_results.csv`: curves outside the pre-specified [-0.6, -0.4] range are retained and marked `target_met=False`.
"""
    (output_dir / "RUN_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps({"status": "completed", "raw_rows": len(raw_rows), "duration_seconds": round(duration, 3), "output": str(output_dir)}, ensure_ascii=False))


MODEL_ORDER = [
    "sa_kl", "sa_fk", "sa_tv", "sa_wasserstein",
    "s_kl", "s_fk", "s_tv", "s_wasserstein",
]
MODEL_TITLES = {
    "sa_kl": "SA-rectangular · KL", "sa_fk": r"SA-rectangular · $f_k$",
    "sa_tv": "SA-rectangular · TV", "sa_wasserstein": r"SA-rectangular · $W_\ell$",
    "s_kl": "S-rectangular · KL", "s_fk": r"S-rectangular · $f_k$",
    "s_tv": "S-rectangular · TV", "s_wasserstein": r"S-rectangular · $W_\ell$",
}
COLORS, MARKERS = ["green", "red", "blue"], ["^", "s", "o"]


def _read_rows(path: Path) -> list[dict[str, str]]:
    """把 summary CSV 读成“列名 -> 字符串”的字典列表。"""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _titles(summary_path: Path) -> dict[str, str]:
    """图标题固定使用论文的一般记号 f_k 与 W_ell。"""
    del summary_path  # 标题不再从 metadata 展开为具体的 k 或 ell。
    return MODEL_TITLES.copy()


def _plot_style() -> None:
    """统一八张图的字体、线宽和网格。"""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIX Two Text", "DejaVu Serif"],
        "mathtext.fontset": "cm", "font.size": 8.0,
        "axes.labelsize": 9.0, "axes.titlesize": 9.2,
        "axes.linewidth": 0.65, "axes.edgecolor": "#3A3A3A",
        "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
        "legend.fontsize": 6.4, "legend.frameon": True,
        "legend.framealpha": 1.0, "legend.fancybox": True,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def make_figures(summary_path: Path, graph_dir: Path) -> list[Path]:
    """从 summary 直接生成八张 600-dpi PNG。"""
    rows = _read_rows(summary_path)
    grouped: dict[tuple[str, float], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["model"], float(row["hard_p"]))].append(row)
    for group in grouped.values():
        group.sort(key=lambda row: int(row["n"]))
    if {key[0] for key in grouped} != set(MODEL_ORDER):
        raise ValueError("summary must contain all eight models")

    _plot_style()
    titles = _titles(summary_path)
    graph_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for model in MODEL_ORDER:
        fig, ax = plt.subplots(figsize=(5.0, 3.0), constrained_layout=True)
        try:
            keys = sorted(key for key in grouped if key[0] == model)
            if len(keys) != 3:
                raise ValueError(f"{model} must contain exactly three p curves")
            for index, (_, hard_p) in enumerate(keys):
                group = grouped[(model, hard_p)]
                n = np.asarray([int(row["n"]) for row in group])
                mean = np.asarray([float(row["mean_error"]) for row in group])
                slope = float(group[0]["slope"])
                fit_min_n = int(group[0]["fit_min_n"])
                color, marker = COLORS[index], MARKERS[index]
                # Markers show the mean over all repeated experiments.
                ax.plot(n, mean, color=color, marker=marker, markersize=3.1,
                    markerfacecolor=color, markeredgecolor=color, markeredgewidth=.15,
                    linestyle="none", alpha=.98, label="_nolegend_", zorder=4)
                mask = n >= fit_min_n
                intercept = float(np.mean(np.log(mean[mask])-slope*np.log(n[mask])))
                fit_start = max(float(fit_min_n), float(n.min()))
                # 斜率只由 n>=fit_min_n 的点估计；左侧虚线只是同一拟合函数的外推。
                if float(n.min()) < fit_start:
                    extrapolated_n = np.geomspace(float(n.min()), fit_start, 120)
                    ax.plot(extrapolated_n, np.exp(intercept)*extrapolated_n**slope,
                        color="black", linestyle="--", dashes=(4, 2.2), linewidth=.9,
                        alpha=.56, label="_nolegend_", zorder=2)
                fit_n = np.geomspace(fit_start, float(n.max()), 160)
                ax.plot(fit_n, np.exp(intercept)*fit_n**slope, color="black",
                    linestyle="--", dashes=(4, 2.2), linewidth=.9, alpha=.90,
                    label=rf"$\mathfrak{{p}}={hard_p:g}$, slope = {slope:.2f}")
            ax.set(xscale="log", yscale="log", title=titles[model],
                   xlabel=r"number of samples per state--action pair, $n$",
                   ylabel=r"mean $\ell_\infty$ error")
            ax.title.set_fontsize(12)
            ax.xaxis.label.set_fontsize(12)
            ax.yaxis.label.set_fontsize(12)
            ax.set_axisbelow(True)
            ax.grid(which="major", color="#B8B8B8", linestyle="--", linewidth=.46, alpha=.52)
            ax.grid(which="minor", color="#D4D4D4", linestyle="--", linewidth=.28, alpha=.34)
            ax.tick_params(which="major", direction="out", length=3.4, width=.62, labelsize=9)
            ax.tick_params(which="minor", direction="out", length=2.0, width=.42)
            legend = ax.legend(loc="upper right", fontsize=9, handlelength=2.45,
                               facecolor="white", edgecolor="#BEBEBE")
            legend.get_frame().set_linewidth(.55)
            output = graph_dir / f"{model}.png"
            fig.savefig(output, dpi=600, bbox_inches="tight")
            outputs.append(output)
        finally:
            plt.close(fig)
    return outputs


def _check_figures(paths: list[Path]) -> None:
    expected = {f"{model}.png" for model in MODEL_ORDER}
    if {path.name for path in paths} != expected:
        raise RuntimeError("the complete set of eight figures was not generated")


def _publish_figures(summary_path: Path, graph_dir: Path) -> None:
    """八张图全部画好后才替换 graph 中的正式图片。"""
    with TemporaryDirectory(prefix=".hard-figures-", dir=graph_dir.parent) as temporary:
        paths = make_figures(summary_path, Path(temporary))
        _check_figures(paths)
        graph_dir.mkdir(parents=True, exist_ok=True)
        for source in paths:
            source.replace(graph_dir / source.name)


def main() -> None:
    """三个模式共用一个入口，用户不再需要单独运行绘图文件。"""
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "config.json")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.plot_only:
        parser.error("choose --smoke or --plot-only, not both")

    if args.smoke:
        with TemporaryDirectory(prefix="dr-amdp-hard-smoke-") as temporary:
            output = Path(temporary)
            run(args.config, output / "data", args.workers, smoke=True)
            paths = make_figures(output / "data" / "summary_results.csv", output / "graph")
            _check_figures(paths)
        print("Smoke passed; temporary output removed, formal data/graph unchanged.")
    elif args.plot_only:
        summary = root / "data" / "summary_results.csv"
        if not summary.exists():
            parser.error(f"missing data: {summary}")
        _publish_figures(summary, root / "graph")
        print("Redrew 8 PNG in hard-instance/graph (no resampling).")
    else:
        run(args.config, root / "data", args.workers)
        _publish_figures(root / "data" / "summary_results.csv", root / "graph")
        print("Formal hard-instance experiment completed: data updated and 8 PNG generated.")


if __name__ == "__main__":
    main()
