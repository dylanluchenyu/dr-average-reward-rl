"""附录实验的薄入口：生成固定环境，调用 hard-instance 的抽样/求解/统计/作图。

先运行 python large-scale/run.py --smoke；正式规模去掉 --smoke。
每次运行使用新的结果目录；--plot-only 只重画已有数据，不重新做实验。
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / "hard-instance"
# 直接使用已有目录里的函数；没有复制一套 solver/oracle 到 large-scale。
sys.path.insert(0, str(SHARED))
from dr_rl_empirical import make_spec, solve_average_general, solve_discounted_general
from hard_instance import sample_kernel
from plot_experiments import plot_large_scale
from run_experiments import _git_commit, _write_csv
from statistics_helpers import _mean_interval, _stable_seed
from garnet import make_garnet


def _identity(value: object) -> str:
    """由设置生成稳定文件标识；不用会随 Python 进程改变的 hash()。"""

    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def _save_json(path: Path, value: object) -> None:
    """x 表示只创建新文件；若已存在，拒绝覆盖。"""

    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _source_hashes() -> dict[str, str]:
    """记录未提交代码的 SHA256；只记 Git commit 不能确定本次运行用了哪版代码。"""

    paths = [ROOT / "run.py", ROOT / "garnet.py"] + [SHARED / name for name in (
        "dr_rl_empirical.py", "hard_instance.py", "statistics_helpers.py", "plot_experiments.py",
    )]
    return {str(path.relative_to(ROOT.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def _instance(config: dict, cache: Path) -> tuple[dict[str, np.ndarray], Path]:
    """环境不依赖 n 或 trial。相同环境设置/生成代码复用同一个 NPZ。"""

    key = _identity([config["environment"], _source_hashes()["large-scale/garnet.py"]])
    path = cache / f"instance_{key}.npz"
    if not path.exists():
        arrays = make_garnet(**config["environment"])
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    states, actions = config["environment"]["states"], config["environment"]["actions"]
    if arrays["P"].shape != (states, actions, states) or arrays["R"].shape != arrays["P"].shape:
        raise ValueError("cached instance has incorrect shape")
    if not (np.isfinite(arrays["P"]).all() and np.all(arrays["P"] > 0)
            and np.allclose(arrays["P"].sum(-1), 1, rtol=0, atol=1e-12)
            and np.isfinite(arrays["R"]).all() and 0 <= arrays["R"].min() <= arrays["R"].max() <= 1):
        raise ValueError("cached population/reward failed validation")
    return arrays, path


def _models(config: dict, population: np.ndarray) -> tuple[list, float, float]:
    """KL 半径在固定 population 上确定一次；绝不使用 empirical p_min 改半径。"""

    p_min = float(population[population > 0].min())
    kl_bound = float(-np.log1p(-p_min))
    specs = []
    for model, parameters in sorted(config["models"].items()):
        if model not in ("sa_kl", "sa_tv"):
            raise ValueError("the appendix supports only existing SA-KL / SA-TV extensions")
        radius = (float(parameters["radius"]) if "radius" in parameters else
                  float(parameters["radius_fraction_of_bound"]) * kl_bound)
        if model == "sa_kl" and not 0 < radius < kl_bound:
            raise ValueError("SA-KL requires 0 < radius < -log(1-p_min) (manuscript Assumption 1)")
        if model == "sa_tv" and not 0 < radius <= 1:
            raise ValueError("TV radius must be in (0,1]")
        specs.append(make_spec(model, radius))
    if not specs:
        raise ValueError("at least one model is required")
    return specs, p_min, kl_bound


def _truth(arrays: dict, instance_path: Path, spec, solver: dict, cache: Path) -> tuple[dict, Path]:
    """population robust average gain：每个固定模型求一次，并缓存 bias 和数值区间。"""

    key = _identity([hashlib.sha256(instance_path.read_bytes()).hexdigest(), asdict(spec),
                     solver, _source_hashes()["hard-instance/dr_rl_empirical.py"]])
    path = cache / f"truth_{spec.name}_{key}.json"
    if not path.exists():
        solution = solve_average_general(arrays["P"], arrays["R"], spec, **solver)
        if not solution.converged:
            raise RuntimeError(f"population {spec.name} did not converge: {solution.residual}")
        saved = asdict(solution)
        saved["bias"] = solution.bias.tolist()
        saved["model_spec"] = asdict(spec)
        saved["instance_file"] = instance_path.name
        _save_json(path, saved)
    saved = json.loads(path.read_text(encoding="utf-8"))
    if (not saved["converged"] or saved["residual"] > solver["tolerance"]
            or saved["gain_upper"] - saved["gain_lower"] > 2 * solver["tolerance"]
            or not saved["gain_lower"] <= saved["gain"] <= saved["gain_upper"]):
        raise ValueError(f"invalid cached gain certificate: {path}")
    return saved, path


def _summarize(rows: list[dict], config: dict) -> list[dict]:
    """复用原 bootstrap：先对 state 取最大误差，再对独立 trials 求均值。"""

    summary = []
    for model in sorted(config["models"]):
        for n in config["sampling"]["n_values"]:
            cell = [row for row in rows if row["model"] == model and row["n"] == n]
            if len(cell) != config["sampling"]["num_trials"] or any(row["status"] != "ok" for row in cell):
                raise RuntimeError(f"incomplete cell: {model}, n={n}; failed rows are not hidden")
            values = np.asarray([row["error"] for row in cell])
            low, high = _mean_interval(values, config["statistics"]["bootstrap_samples"],
                _stable_seed(config["sampling"]["base_seed"], "large-scale", model, n))
            summary.append({"model": model, "radius": cell[0]["radius"], "n": n,
                            "replicates": len(values), "mean_error": float(values.mean()),
                            "sample_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                            "ci95_low": low, "ci95_high": high})
    return summary


def run(config_path: Path, smoke: bool) -> Path:
    """一轮实验：固定环境 → population 真值 → 抽样 → discounted 求解 → 统计/图。"""

    # config.yaml 使用 JSON 语法（合法 YAML 子集），沿用已有 json，无需 PyYAML。
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if smoke:
        config["environment"].update({name: config["smoke"][name] for name in ("states", "actions")})
        config["sampling"].update({name: config["smoke"][name] for name in ("n_values", "num_trials")})
    sampling = config["sampling"]
    ns = sampling["n_values"]
    if (len(ns) < 2 or len(set(ns)) != len(ns) or any(int(n) != n or n < 2 for n in ns)
            or sampling["num_trials"] < 2 or int(sampling["num_trials"]) != sampling["num_trials"]):
        raise ValueError("need >=2 distinct n values (integers >=2) and >=2 independent trials")
    if set(config["models"]) != {"sa_kl", "sa_tv"}:
        raise ValueError("this appendix entry point expects exactly sa_kl and sa_tv")
    sampling["n_values"] = sorted(ns)
    result_root = ROOT / "results"
    cache = result_root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = result_root / f"{'smoke' if smoke else 'formal'}_{timestamp}"
    output.mkdir()  # 不允许 exist_ok=True，避免覆盖任何已有 run。
    start = time.perf_counter()
    try:
        arrays, instance_path = _instance(config, cache)
        specs, p_min, kl_bound = _models(config, arrays["P"])
        truths, truth_files = {}, {}
        for spec in specs:
            truths[spec.name], path = _truth(arrays, instance_path, spec, config["solver"], cache)
            truth_files[spec.name] = str(path.relative_to(output.parent))
    except Exception as exc:
        _save_json(output / "metadata.json", {
            "status": "failed", "phase": "population setup", "config": config,
            "source_hashes": _source_hashes(), "created_utc": timestamp,
            "failure": f"{type(exc).__name__}: {exc}", "duration_seconds": time.perf_counter() - start,
        })
        raise
    states, actions = arrays["P"].shape[:2]
    metadata = {
        "status": "running", "mode": "smoke" if smoke else "formal", "config": config,
        "created_utc": timestamp, "source_hashes": _source_hashes(),
        "git_commit": _git_commit(ROOT), "config_file": str(config_path.resolve()),
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "scipy": scipy.__version__, "matplotlib": importlib.metadata.version("matplotlib"),
                        "platform": platform.platform()},
        "instance_file": str(instance_path.relative_to(output.parent)), "truth_files": truth_files,
        "instance_sha256": hashlib.sha256(instance_path.read_bytes()).hexdigest(),
        "model_specs": [asdict(spec) for spec in specs], "p_min": p_min, "sa_kl_radius_bound": kl_bound,
        "uncertainty_interval": "pointwise percentile bootstrap 95% CI of the trial mean; fixed environment",
        "reference_line": "slope -1/2; anchored at the final mean point, not a regression",
        "n_definition": "independent next-state samples per state-action pair; total n*S*A; no pseudocount",
    }
    rows, sample_counts, sample_keys, estimates = [], [], [], []
    failure = None
    try:
        for n in sampling["n_values"]:
            for trial in range(sampling["num_trials"]):
                # 两个 model 共用本次 P_hat。Seed 不含 model、radius 或任务顺序。
                seed = _stable_seed(sampling["base_seed"], "large-scale", config["environment"]["instance_seed"], n, trial)
                empirical, counts = sample_kernel(arrays["P"], n, seed)
                sample_counts.append(counts)
                sample_keys.append((n, trial, seed))
                for spec in specs:
                    gamma = 1.0 - 1.0 / np.sqrt(n)
                    truth = truths[spec.name]
                    row = {"model": spec.name, "rectangularity": "sa", "uncertainty": spec.uncertainty,
                           "radius": spec.radius, "states": states, "actions": actions,
                           "instance_seed": config["environment"]["instance_seed"],
                           "n": n, "total_samples": n * states * actions, "replicate": trial,
                           "seed": seed, "gamma": float(gamma), "gain_true": truth["gain"],
                           "gain_lower": truth["gain_lower"], "gain_upper": truth["gain_upper"],
                           "average_residual": truth["residual"], "average_oracle_gap": truth["oracle_gap"],
                           "empirical_zero_entries": int(np.count_nonzero(counts == 0)), "status": "failed"}
                    rows.append(row)
                    solution = solve_discounted_general(empirical, arrays["R"], float(gamma), spec, **config["solver"])
                    error = float(np.max(np.abs(solution.scaled_value - truth["gain"])))
                    # 真值用区间中点；加上半区间宽度和 discounted residual，给出
                    # “图上 error 相对精确 error 的数值误差上界”。scaled value 的
                    # 误差 <= Bellman residual，不需再除以 (1-gamma)。
                    numerical_bound = float(solution.residual + (truth["gain_upper"] - truth["gain_lower"]) / 2)
                    row.update({"error": error, "error_numerical_bound": numerical_bound,
                                "discounted_residual": float(solution.residual), "oracle_gap": float(solution.oracle_gap),
                                "iterations": solution.iterations, "estimate_min": float(solution.scaled_value.min()),
                                "estimate_max": float(solution.scaled_value.max())})
                    if not solution.converged or not np.isfinite(solution.value).all() or not np.isfinite(error):
                        raise RuntimeError(f"discounted solve failed: {spec.name}, n={n}, trial={trial}")
                    row["status"] = "ok"
                    estimates.append(solution.scaled_value)
            print(f"{metadata['mode']}: n={n}, trials={sampling['num_trials']} completed", flush=True)
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
    # 成功或失败都保留实际原始行与抽样计数；失败不出图、不偷偷删掉失败 trial。
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        _write_csv(output / "raw_results.csv", rows, fields)
    with (output / "sampled_kernels.npz").open("xb") as stream:
        np.savez_compressed(stream, counts=np.asarray(sample_counts),
                            n=np.asarray([key[0] for key in sample_keys], dtype=np.int64),
                            replicate=np.asarray([key[1] for key in sample_keys], dtype=np.int64),
                            seed=np.asarray([key[2] for key in sample_keys], dtype=np.uint64))
    with (output / "gain_estimates.npz").open("xb") as stream:
        np.savez_compressed(stream, scaled_value=np.asarray(estimates))
    metadata.update(status="failed" if failure else "completed", failure=failure,
                    duration_seconds=time.perf_counter() - start, raw_rows=len(rows),
                    independent_kernels=len(sample_keys), total_generated_transitions=sum(k[0] * states * actions for k in sample_keys))
    if failure:
        _save_json(output / "metadata.json", metadata)
        raise RuntimeError(f"{failure}; actual partial results preserved in {output}")
    try:
        summary = _summarize(rows, config)
        _write_csv(output / "summary_results.csv", summary, list(summary[0]))
        plot_large_scale(output / "summary_results.csv", output, states=states, actions=actions,
                         num_trials=sampling["num_trials"], smoke=smoke)
    except Exception as exc:
        metadata.update(status="failed", failure=f"summary/plot: {type(exc).__name__}: {exc}")
        raise
    finally:
        metadata["duration_seconds"] = time.perf_counter() - start
        _save_json(output / "metadata.json", metadata)
    print(json.dumps({"status": "completed", "output": str(output), "raw_rows": len(rows),
                      "max_residual": max(row["discounted_residual"] for row in rows)}), flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--plot-only", type=Path, help="已有 run 目录；只读 CSV，在新子目录出图")
    args = parser.parse_args()
    if args.plot_only:
        # 重画也不能覆盖旧图；只准写 large-scale/results 以内。
        source = args.plot_only.resolve()
        if not source.is_relative_to((ROOT / "results").resolve()):
            parser.error("--plot-only must name a run inside large-scale/results")
        meta = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
        cfg = meta["config"]
        output = source / datetime.now(timezone.utc).strftime("replot_%Y%m%dT%H%M%S_%fZ")
        plot_large_scale(source / "summary_results.csv", output, **{k: cfg["environment"][k] for k in ("states", "actions")},
                         num_trials=cfg["sampling"]["num_trials"], smoke=meta["mode"] == "smoke")
        print(output)
    else:
        run(args.config, args.smoke)


if __name__ == "__main__":
    main()
