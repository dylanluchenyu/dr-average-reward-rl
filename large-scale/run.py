"""附录入口：复用 hard-instance 的抽样、八种算子、求解、统计和绘图。

--smoke 在临时目录做小测试；--plot-only 从 data 重画；默认跑正式实验。
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import scipy
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / "hard-instance"
sys.path.insert(0, str(SHARED))
from dr_rl_empirical import make_spec, solve_average_general, solve_discounted_general
from hard_instance import sample_kernel
from statistics_helpers import _mean_interval, _stable_seed
from garnet import make_garnet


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


def _write_csv(path, rows, fields):
    """把字典列表保存为列顺序稳定的 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _git_commit(path):
    """记录当前 Git commit；目录不是仓库时返回 None。"""
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _plot_style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIX Two Text", "DejaVu Serif"],
        "mathtext.fontset": "cm", "font.size": 8,
        "axes.linewidth": .65, "axes.edgecolor": "#3A3A3A",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def plot_large_scale(summary_path, output_dir, *, states, actions, num_trials, smoke=False):
    """从汇总数据生成八张平均误差点和 log-log 拟合线，不重新抽样。"""
    rows = _read_csv(summary_path)
    if {row["model"] for row in rows} != set(MODEL_ORDER):
        raise ValueError("large-scale summary must contain all eight models")
    groups = {}
    for model in MODEL_ORDER:
        group = sorted((row for row in rows if row["model"] == model), key=lambda row: int(row["n"]))
        n = np.asarray([int(row["n"]) for row in group])
        mean = np.asarray([float(row["mean_error"]) for row in group])
        radii = {float(row["radius"]) for row in group}
        if len(radii) != 1 or any(int(row["replicates"]) != num_trials for row in group):
            raise ValueError(f"{model}: inconsistent radius or number of trials")
        if len(n) < 2 or len(set(n)) != len(n) or np.any(n <= 0):
            raise ValueError(f"{model}: invalid sample sizes")
        if not np.all(np.isfinite(mean)) or np.any(mean <= 0):
            raise ValueError(f"{model}: invalid values for log axes")
        groups[model] = n, mean, radii.pop()

    output_dir.mkdir(parents=True, exist_ok=True)
    _plot_style()
    outputs = []
    for index, model in enumerate(MODEL_ORDER):
        n, mean, radius = groups[model]
        color, marker = COLORS[index % 3], MARKERS[index % 3]
        fig, ax = plt.subplots(figsize=(5, 3))
        try:
            fig.subplots_adjust(left=.14, right=.975, bottom=.18, top=.87)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.plot(n, mean, linestyle="none", marker=marker, markersize=2.5,
                    markeredgewidth=.2, color=color, zorder=4, label="_nolegend_")
            slope, intercept = np.polyfit(np.log(n), np.log(mean), 1)
            fit_n = np.geomspace(float(n[0]), float(n[-1]), 160)
            fit = np.exp(intercept) * fit_n**slope
            ax.plot(fit_n, fit, color="black", linestyle="--", linewidth=.9,
                    label=rf"slope = {slope:.2f}", zorder=2)
            suffix = " · smoke test" if smoke else ""
            ax.set_title(MODEL_TITLES[model] + suffix, fontsize=11, pad=7)
            ax.set_xlabel("number of samples per state-action pair", fontsize=10)
            ax.set_ylabel("average error", fontsize=11)
            ax.text(.025, .035, f"{states} states, {actions} actions; " + rf"$\delta={radius:.4g}$",
                    transform=ax.transAxes, fontsize=7.4,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": 1})
            ax.grid(which="major", color="#B8B8B8", linestyle="--", linewidth=.46, alpha=.52)
            ax.grid(which="minor", color="#D4D4D4", linestyle="--", linewidth=.28, alpha=.34)
            x_padding = (float(n[-1])/float(n[0]))**.07
            ax.set_xlim(float(n[0])/x_padding, float(n[-1])*x_padding)
            y_min, y_max = min(float(mean.min()), float(fit.min())), max(float(mean.max()), float(fit.max()))
            y_padding = max(1.1, (y_max/y_min)**.12)
            ax.set_ylim(y_min/y_padding, y_max*y_padding)
            legend = ax.legend(loc="upper right", fontsize=6.8, handlelength=2.2,
                facecolor="white", edgecolor="#BEBEBE")
            legend.get_frame().set_linewidth(.55)
            output = output_dir / f"{model}.png"
            fig.savefig(output, dpi=600)
            outputs.append(output)
        finally:
            plt.close(fig)
    return outputs


def _save_json(path, value):
    """先写临时文件再替换，避免中断时留下半个 JSON。"""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                   indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _source_hashes():
    """记录实际代码指纹；Git commit 无法单独标识尚未提交的修改。"""
    paths = [ROOT / "run.py", ROOT / "garnet.py"] + [SHARED / name for name in (
        "dr_rl_empirical.py", "hard_instance.py", "statistics_helpers.py")]
    return {str(p.relative_to(ROOT.parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def _instance(config, data):
    """固定环境只存一次；缓存必须与配置对应，不重新挑选环境。"""
    path = data / "instance.npz"
    if not path.exists():
        np.savez_compressed(path, **make_garnet(**config["environment"]))
    with np.load(path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    env = config["environment"]
    p, r = arrays["P"], arrays["R"]
    if (p.shape != (env["states"], env["actions"], env["states"])
            or r.shape != p.shape or int(arrays["instance_seed"]) != env["instance_seed"]):
        raise ValueError("instance.npz differs from config; refusing to overwrite a fixed instance")
    if (not np.isfinite(p).all() or np.any(p <= 0)
            or not np.allclose(p.sum(-1), 1, atol=1e-12, rtol=0)
            or not np.isfinite(r).all() or r.min() < 0 or r.max() > 1):
        raise ValueError("invalid population P or R")
    return arrays, hashlib.sha256(path.read_bytes()).hexdigest()


def _models(config, population):
    """KL/f_k 取基本 Assumption 上界的一部分；S-rec 再按动作数缩放。"""
    if set(config["models"]) != set(MODEL_ORDER):
        raise ValueError("config must include exactly eight models")
    p_min = float(population.min())
    actions = population.shape[1]
    specs = []
    for name in MODEL_ORDER:
        parameters = config["models"][name]
        if name.endswith(("kl", "fk")):
            bound = -np.log1p(-p_min) if name.endswith("kl") else p_min / 2
            if name.startswith("s_"):
                bound /= actions
            fraction = float(parameters["radius_fraction_of_assumption_bound"])
            if not np.isfinite(fraction) or not 0 < fraction < 1:
                raise ValueError(f"{name}: radius fraction must lie strictly in (0, 1)")
            if parameters.get("k", 2) != 2:
                raise ValueError(f"{name}: the current general f_k oracle requires k=2")
            radius = fraction * bound
        else:
            radius = float(parameters["radius"])
            if not np.isfinite(radius) or not 0 < radius <= 1:
                raise ValueError("TV/W_l radius must be in (0,1]")
        specs.append(make_spec(name, radius, k=2, order=2, ground_distance=1))
    return specs, p_min


def _truth(arrays, specs, solver, data, instance_hash, hashes):
    """八个 population 真值集中缓存；gain 区间已经计入 oracle 误差。"""
    key = {"instance_sha256": instance_hash, "solver": solver,
           "source_sha256": hashes["hard-instance/dr_rl_empirical.py"],
           "model_specs": [asdict(spec) for spec in specs]}
    path = data / "truth.json"
    cached = json.loads(path.read_text()) if path.exists() else {}
    if cached.get("key") != key:
        cached = {"key": key, "models": {}}
    for spec in specs:
        if spec.name not in cached["models"]:
            answer = solve_average_general(arrays["P"], arrays["R"], spec, **solver)
            saved = asdict(answer)
            saved["bias"] = answer.bias.tolist()
            cached["models"][spec.name] = saved
            _save_json(path, cached)
        item = cached["models"][spec.name]
        if (not item["converged"] or item["residual"] > solver["tolerance"]
                or item["oracle_gap"] > solver["oracle_tol"]
                or not item["gain_lower"] <= item["gain"] <= item["gain_upper"]
                or item["gain_upper"] - item["gain_lower"] > 2 * solver["tolerance"]):
            raise RuntimeError(f"population certificate failed: {spec.name}")
    return cached["models"]


def _summarize(rows, config):
    """每个点是 trial 最大状态误差的均值；CI 复用原 percentile bootstrap。"""
    summary = []
    for model in MODEL_ORDER:
        for n in config["sampling"]["n_values"]:
            cell = [r for r in rows if r["model"] == model and r["n"] == n]
            trials = config["sampling"]["num_trials"]
            if (len(cell) != trials or {r["replicate"] for r in cell} != set(range(trials))
                    or any(r["status"] != "ok" for r in cell)):
                raise RuntimeError(f"incomplete cell: {model}, n={n}; no failed points may be hidden")
            values = np.asarray([r["error"] for r in cell])
            low, high = _mean_interval(values, config["statistics"]["bootstrap_samples"],
                _stable_seed(config["sampling"]["base_seed"], "large-scale", model, n))
            summary.append({"model": model, "radius": cell[0]["radius"], "n": n,
                            "replicates": trials, "mean_error": float(values.mean()),
                            "sample_std": float(values.std(ddof=1)), "ci95_low": low, "ci95_high": high})
    return summary


def _plot(data, graph, config, smoke=False):
    """八张图全部绘制成功才更新正式图，计算失败时不发布半套新图。"""
    graph.parent.mkdir(parents=True, exist_ok=True)
    # 同一文件系统内整套替换；若替换失败，把原图目录恢复。
    with TemporaryDirectory(prefix=".dr-amdp-figures-", dir=graph.parent) as temporary:
        staging, previous = Path(temporary) / "new", Path(temporary) / "previous"
        plot_large_scale(data / "summary_results.csv", staging,
            **{k: config["environment"][k] for k in ("states", "actions")},
            num_trials=config["sampling"]["num_trials"], smoke=smoke)
        if graph.exists():
            if {p.name for p in graph.iterdir()} != {f"{m}.png" for m in MODEL_ORDER}:
                raise ValueError("graph contains unexpected files; refusing to remove them")
            graph.rename(previous)
        try:
            staging.rename(graph)
        except Exception:
            if previous.exists():
                previous.rename(graph)
            raise


def _experiment(config, data, graph, smoke):
    """固定 P/R → population 真值 → 每个 (n,trial) 共用 P_hat → 汇总/出图。"""
    data.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    sampling, solver = config["sampling"], config["solver"]
    hashes = _source_hashes()
    metadata = {
        "status": "running", "mode": "smoke" if smoke else "formal", "config": config,
        "created_utc": datetime.now(timezone.utc).isoformat(), "git_commit": _git_commit(ROOT),
        "source_hashes": hashes,
        "dependencies": {"python": sys.version.split()[0], "numpy": np.__version__,
                         "scipy": scipy.__version__, "matplotlib": importlib.metadata.version("matplotlib"),
                         "platform": platform.platform()},
        "error_definition": "max_s |(1-gamma)*V_hat[s] - population_gain|; then mean over independent trials",
        "n_definition": "samples per state-action pair; total n*S*A; no pseudocount; eight models share counts",
        "interval": "pointwise percentile bootstrap 95% CI for trial mean; retained in data but not displayed",
        "fit_line": "ordinary least-squares fit of log(mean error) on log(n); slope displayed in the graph",
        "wasserstein": "discrete distance 1{x!=y}; W2^2=TV; S budget=A*radius^2",
        "sampling_archive": "counts indexed by n/replicate/seed; scaled_value in raw_results.csv row order",
        "numerical_certificate": "floating-point primal/dual bounds with roundoff padding; not formal interval arithmetic",
    }
    rows, counts_list, keys, estimates = [], [], [], []
    try:
        arrays, instance_hash = _instance(config, data)
        specs, p_min = _models(config, arrays["P"])
        metadata.update(instance_sha256=instance_hash, p_min=p_min, model_specs=[asdict(s) for s in specs])
        truths = _truth(arrays, specs, solver, data, instance_hash, hashes)
        states, actions = arrays["P"].shape[:2]
        for n in sampling["n_values"]:
            for trial in range(sampling["num_trials"]):
                seed = _stable_seed(sampling["base_seed"], "large-scale", config["environment"]["instance_seed"], n, trial)
                empirical, counts = sample_kernel(arrays["P"], n, seed)
                counts_list.append(counts)
                keys.append((n, trial, seed))
                for spec in specs:
                    gamma = float(1 - 1 / np.sqrt(n))
                    truth = truths[spec.name]
                    row = {"model": spec.name, "rectangularity": spec.rectangularity,
                           "uncertainty": spec.uncertainty, "radius": spec.radius, "states": states, "actions": actions,
                           "instance_seed": config["environment"]["instance_seed"], "n": n,
                           "total_samples": n*states*actions, "replicate": trial, "seed": seed, "gamma": gamma,
                           "gain_true": truth["gain"], "gain_lower": truth["gain_lower"], "gain_upper": truth["gain_upper"],
                           "average_residual": truth["residual"], "average_oracle_gap": truth["oracle_gap"],
                           "empirical_zero_entries": int(np.count_nonzero(counts == 0)), "status": "failed"}
                    rows.append(row)
                    solution = solve_discounted_general(empirical, arrays["R"], gamma, spec, **solver)
                    error = float(np.max(np.abs(solution.scaled_value - truth["gain"])))
                    row.update(error=error, error_numerical_bound=solution.residual + truth["residual"],
                               discounted_residual=solution.residual, oracle_gap=solution.oracle_gap,
                               iterations=solution.iterations, estimate_min=float(solution.scaled_value.min()),
                               estimate_max=float(solution.scaled_value.max()))
                    if (not solution.converged or solution.residual > solver["tolerance"]
                            or solution.oracle_gap > solver["oracle_tol"]
                            or not np.isfinite(solution.value).all() or not np.isfinite(error)):
                        raise RuntimeError(f"discounted certificate failed: {spec.name}, n={n}, trial={trial}")
                    estimates.append(solution.scaled_value)
                    row["status"] = "ok"
            print(f"{metadata['mode']}: n={n}, {sampling['num_trials']} trials × 8 models completed", flush=True)
        summary = _summarize(rows, config)
        _write_csv(data / "summary_results.csv", summary, list(summary[0]))
        metadata.update(status="completed", summary_rows=len(summary),
                        max_discounted_residual=max(r["discounted_residual"] for r in rows),
                        max_oracle_gap=max(r["oracle_gap"] for r in rows))
    except Exception as exc:
        metadata.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        # 失败也保存实际已做的计算并明确标记，不删点、不伪造误差。
        if rows:
            _write_csv(data / "raw_results.csv", rows, list(dict.fromkeys(k for r in rows for k in r)))
        np.savez_compressed(data / "samples.npz", counts=np.asarray(counts_list),
            n=np.asarray([k[0] for k in keys], dtype=np.int64),
            replicate=np.asarray([k[1] for k in keys], dtype=np.int64),
            seed=np.asarray([k[2] for k in keys], dtype=np.uint64), scaled_value=np.asarray(estimates))
        metadata.update(raw_rows=len(rows), independent_kernels=len(keys), duration_seconds=time.perf_counter()-start)
        _save_json(data / "metadata.json", metadata)
    try:
        _plot(data, graph, config, smoke)
    except Exception as exc:
        metadata.update(status="failed", failure=f"plotting: {type(exc).__name__}: {exc}")
        _save_json(data / "metadata.json", metadata)
        raise
    print(f"Completed: {len(rows)} valid rows, {len(summary)} mean points, 8 PNG", flush=True)


def run(config_path, smoke=False):
    """YAML 使用 JSON 子集，无需额外依赖；smoke 的临时目录在完成后自动清除。"""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if smoke:
        config["environment"].update({k: config["smoke"][k] for k in ("states", "actions")})
        config["sampling"].update({k: config["smoke"][k] for k in ("n_values", "num_trials")})
    ns, trials = config["sampling"]["n_values"], config["sampling"]["num_trials"]
    if (len(ns) < 3 or len(set(ns)) != len(ns) or any(int(n) != n or n < 2 for n in ns)
            or trials < 2 or int(trials) != trials):
        raise ValueError("require >=3 distinct integer sample sizes >=2 and >=2 trials")
    config["sampling"]["n_values"] = sorted(ns)
    if not 0 < config["solver"]["oracle_tol"] <= 1e-10 < config["solver"]["tolerance"] <= 1e-9:
        raise ValueError("require oracle_tol <= 1e-10 and 1e-10 < Bellman tolerance <= 1e-9")
    if smoke:
        with TemporaryDirectory(prefix="dr-amdp-smoke-") as temporary:
            base = Path(temporary)
            _experiment(config, base / "data", base / "graph", True)
        print("Smoke passed; temporary outputs removed, formal data/graph unchanged.")
    else:
        _experiment(config, ROOT / "data", ROOT / "graph", False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--plot-only", action="store_true", help="redraw eight PNG from data")
    args = parser.parse_args()
    if args.smoke and args.plot_only:
        parser.error("choose --smoke or --plot-only, not both")
    if args.plot_only:
        metadata = json.loads((ROOT / "data" / "metadata.json").read_text())
        if metadata["status"] != "completed":
            parser.error("data are incomplete; refusing to publish partial figures")
        current_config = json.loads(args.config.read_text(encoding="utf-8"))
        if metadata.get("config") != current_config:
            parser.error(
                "existing data use a different config; run the formal experiment before --plot-only"
            )
        _plot(ROOT / "data", ROOT / "graph", metadata["config"])
        print("Redrew 8 PNG in large-scale/graph (no resampling).")
    else:
        run(args.config, args.smoke)


if __name__ == "__main__":
    main()
