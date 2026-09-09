"""统一实验入口：配置 → nominal cases → 八个 model → 抽样/通用求解 → 统一结果。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import scipy

from environments import build_cases, case_definitions
from results import MODEL_ORDER, RAW_FIELDS, plot_results, summarize, write_csv
from robust_bellman import make_spec, solve_average_general, solve_discounted_general
from sampling import sample_kernel
from seeding import sampling_seed

ROOT = Path(__file__).resolve().parent
DATA_FILES = {"instance.npz", "truth.json", "samples.npz", "raw_results.csv",
              "summary_results.csv", "slope_results.csv", "metadata.json"}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_config(config):
    """在写输出前检查尺寸、半径规则、重复次数和拟合样本点。"""
    def integer(value, lower, label):
        if type(value) is not int or value < lower:
            raise ValueError(f"{label} must be an integer >= {lower}")

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", config["name"]):
        raise ValueError("name must contain only letters, digits, hyphens and underscores")
    env, sampling, solver = config["environment"], config["sampling"], config["solver"]
    integer(env["states"], 2, "states")
    integer(env["actions"], 1, "actions")
    if env["type"] == "hard":
        if env["states"] != 2:
            raise ValueError("hard environment requires exactly two states; use garnet for other sizes")
        ps = env["p_values"]
        if not ps or any(not np.isfinite(p) or not 0 < p < 1 for p in ps):
            raise ValueError("p_values must be nonempty and lie in (0,1)")
        if len({int(round(p * 1_000_000_000)) for p in ps}) != len(ps):
            raise ValueError("p_values must have distinct seed encodings at 1e-9 resolution")
    elif env["type"] == "garnet":
        if not env["instance_seeds"]:
            raise ValueError("instance_seeds must be nonempty")
        for seed in env["instance_seeds"]:
            integer(seed, 0, "instance_seed")
    else:
        raise ValueError("environment.type must be hard or garnet")
    cases = case_definitions(env)
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("case IDs must be unique")
    integer(sampling["replicates"], 2, "replicates")
    integer(sampling["workers"], 1, "workers")
    integer(sampling["base_seed"], 0, "base_seed")
    for n in sampling["n_values"]:
        integer(n, 2, "n")
    if sampling["n_values"] != sorted(set(sampling["n_values"])):
        raise ValueError("n_values must be sorted and distinct")
    integer(config["statistics"]["fit_min_n"], 0, "fit_min_n")
    if sum(n >= config["statistics"]["fit_min_n"] for n in sampling["n_values"]) < 3:
        raise ValueError("at least three n_values must meet fit_min_n")
    target = config["statistics"]["slope_target"]
    if target is not None and (len(target) != 2 or not np.isfinite(target).all() or target[0] >= target[1]):
        raise ValueError("slope_target must be null or an increasing finite pair")
    if not (np.isfinite(solver["tolerance"]) and np.isfinite(solver["oracle_tol"])
            and 0 < solver["oracle_tol"] < solver["tolerance"]):
        raise ValueError("require 0 < oracle_tol < tolerance")
    integer(solver["max_iterations"], 1, "max_iterations")
    if set(config["models"]) != set(MODEL_ORDER):
        raise ValueError("models must include exactly SA/S x KL/f2/TV/W2")


def build_model_specs(config, population):
    """一个入口构造八个模型；每个模型可指定固定 radius 或 Assumption 上界的比例。"""
    p_min = float(population[population > 0].min())
    actions, specs = population.shape[1], []
    for name in MODEL_ORDER:
        parameters = config["models"][name]
        if ("radius" in parameters) == ("radius_fraction_of_assumption_bound" in parameters):
            raise ValueError(f"{name}: specify exactly one radius rule")
        if "radius" in parameters:
            radius = float(parameters["radius"])
        else:
            if not name.endswith(("kl", "fk")):
                raise ValueError("Assumption radius rule is supported only for KL/f2")
            fraction = parameters["radius_fraction_of_assumption_bound"]
            if not np.isfinite(fraction) or not 0 < fraction < 1:
                raise ValueError("radius fraction must be in (0,1)")
            bound = -np.log1p(-p_min) if name.endswith("kl") else p_min / 2
            radius = fraction * bound / (actions if name.startswith("s_") else 1)
        if not np.isfinite(radius) or radius < 0:
            raise ValueError("radius must be finite and nonnegative")
        spec = make_spec(name, radius, **{k: parameters[k] for k in ("k", "order", "ground_distance") if k in parameters})
        if spec.f_k != 2 or spec.wasserstein_order != 2 or spec.ground_distance != 1:
            raise ValueError("this experiment runner uses f2 and W2 with unit discrete distance")
        specs.append(spec)
    return specs


def load_cases(config, data, previous_data=None):
    """保存/读取统一 instance.npz；已有输出的 nominal 环境保持固定。"""
    path = data / "instance.npz"
    cached = previous_data / "instance.npz" if previous_data else None
    if cached and cached.exists():
        with np.load(cached, allow_pickle=False) as saved:
            if json.loads(str(saved["environment_config"])) != config["environment"]:
                raise ValueError("environment differs from saved instance; choose a new name or --output")
            cases = []
            for i, definition in enumerate(case_definitions(config["environment"])):
                arrays = {k: saved[k][i].copy() for k in saved.files if k not in {"environment_config", "case_ids"}}
                cases.append({**definition, "case_index": i, "environment": config["environment"]["type"], "arrays": arrays})
        shutil.copyfile(cached, path)
    else:
        cases = build_cases(config["environment"])
        arrays = {key: np.stack([case["arrays"][key] for case in cases]) for key in cases[0]["arrays"]}
        np.savez_compressed(path, **arrays, case_ids=np.asarray([c["case_id"] for c in cases]),
                            environment_config=np.asarray(json.dumps(config["environment"], sort_keys=True)))
    for case in cases:
        p, r = case["arrays"]["P"], case["arrays"]["R"]
        env = config["environment"]
        if (p.shape != (env["states"], env["actions"], env["states"]) or r.shape != p.shape
                or not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(-1), 1, atol=1e-12, rtol=0)
                or not np.isfinite(r).all() or r.min() < 0 or r.max() > 1):
            raise ValueError("invalid saved nominal P/R")
    return cases, hashlib.sha256(path.read_bytes()).hexdigest()


def population_truth(cases, specs, solver, data, instance_hash, source_hashes, previous_data=None):
    """同一 average solver 为每个 (case, model) 计算误差基准。"""
    key = {"instance_sha256": instance_hash, "solver": solver,
           "source_sha256": source_hashes["robust_bellman.py"],
           "model_specs": [[asdict(s) for s in group] for group in specs]}
    cached_path = previous_data / "truth.json" if previous_data else None
    saved = json.loads(cached_path.read_text()) if cached_path and cached_path.exists() else {}
    truth = saved.get("cases", {}) if saved.get("key") == key else {}
    for case, group in zip(cases, specs):
        cells = truth.setdefault(case["case_id"], {})
        for spec in group:
            if spec.name not in cells:
                answer = solve_average_general(case["arrays"]["P"], case["arrays"]["R"], spec, **solver)
                cells[spec.name] = {**asdict(answer), "bias": answer.bias.tolist()}
            item = cells[spec.name]
            if (not item["converged"] or not np.isfinite([item["gain"], item["residual"], item["oracle_gap"]]).all()
                    or item["residual"] > solver["tolerance"] or item["oracle_gap"] > solver["oracle_tol"]
                    or not item["gain_lower"] <= item["gain"] <= item["gain_upper"]):
                raise RuntimeError(f"population solve failed: {case['case_id']}, {spec.name}")
        save_json(data / "truth.json", {"key": key, "cases": truth})
    return truth


def evaluate_sample(task):
    """一个 (case,n,replicate) 只抽一份 P_hat；八个 model 共用它并保存完整 scaled value。"""
    sample_index, case, specs, truth, config, n, replicate = task
    seed = sampling_seed(config["sampling"]["base_seed"], case, n, replicate)
    p, r = case["arrays"]["P"], case["arrays"]["R"]
    empirical, counts = sample_kernel(p, n, seed)
    gamma, solver = float(1 - 1 / np.sqrt(n)), config["solver"]
    values = np.full((len(specs), p.shape[0]), np.nan)
    rows = []
    for model_index, spec in enumerate(specs):
        target = truth[spec.name]
        row = dict.fromkeys(RAW_FIELDS, "")
        row.update({k: case[k] for k in ("case_index", "case_id", "environment", "hard_p", "instance_seed")})
        row.update(sample_index=sample_index, model_index=model_index, model=spec.name,
                   rectangularity=spec.rectangularity, uncertainty=spec.uncertainty, radius=spec.radius,
                   f_k=spec.f_k if spec.uncertainty == "fk" else "",
                   wasserstein_order=spec.wasserstein_order if spec.uncertainty == "wasserstein" else "",
                   ground_distance=spec.ground_distance if spec.uncertainty == "wasserstein" else "",
                   states=p.shape[0], actions=p.shape[1], n=n, total_samples=n*p.shape[0]*p.shape[1],
                   replicate=replicate, seed=seed, gamma=gamma, gain_true=target["gain"],
                   gain_lower=target["gain_lower"], gain_upper=target["gain_upper"], average_residual=target["residual"],
                   average_oracle_gap=target["oracle_gap"], empirical_zero_entries=int(np.count_nonzero(counts == 0)), status="failed")
        try:
            solution = solve_discounted_general(empirical, r, gamma, spec, **solver)
            if (not solution.converged or not np.isfinite(solution.value).all()
                    or not np.isfinite(solution.scaled_value).all() or not np.isfinite(solution.residual)
                    or not np.isfinite(solution.oracle_gap) or solution.residual > solver["tolerance"]
                    or solution.oracle_gap > solver["oracle_tol"]):
                raise RuntimeError("discounted solve failed to meet tolerance")
            values[model_index] = solution.scaled_value
            row.update(error=float(np.max(np.abs(solution.scaled_value - target["gain"]))),
                       error_numerical_bound=solution.residual + target["residual"],
                       discounted_residual=solution.residual, oracle_gap=solution.oracle_gap,
                       iterations=solution.iterations, estimate_min=float(solution.scaled_value.min()),
                       estimate_max=float(solution.scaled_value.max()), status="ok")
        except Exception as exc:
            row["message"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows, counts, values


def run_experiment(config, output, previous_data=None, smoke=False):
    """环境差异在 build_cases 结束；后续调度、求解、误差、输出全部共用。"""
    started = time.perf_counter()
    data = output / "data"
    data.mkdir(parents=True)
    sources = sorted(ROOT.glob("*.py"))
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    metadata = {"schema_version": 1, "status": "running", "mode": "smoke" if smoke else "formal",
                "config": config, "created_utc": datetime.now(timezone.utc).isoformat(), "source_hashes": hashes,
                "dependencies": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                                 "platform": platform.platform()},
                "error_definition": "max_s abs(scaled_value - gain_true); then mean over replicates",
                "samples_indexing": "counts[sample_index,s,a,x]; scaled_value[sample_index,model_index,s]"}
    rows, counts, values, sample_keys = [], [], [], []
    try:
        cases, instance_hash = load_cases(config, data, previous_data)
        specs = [build_model_specs(config, c["arrays"]["P"]) for c in cases]
        metadata.update(instance_sha256=instance_hash, cases=[{k: v for k, v in c.items() if k != "arrays"} for c in cases],
                        model_specs=[[asdict(s) for s in group] for group in specs])
        truth = population_truth(cases, specs, config["solver"], data, instance_hash, hashes, previous_data)
        tasks = []
        for case, group in zip(cases, specs):
            for n in config["sampling"]["n_values"]:
                for replicate in range(config["sampling"]["replicates"]):
                    tasks.append((len(tasks), case, group, truth[case["case_id"]], config, n, replicate))
        workers = min(config["sampling"]["workers"], os.cpu_count() or 1, 8)
        metadata["workers"] = workers
        executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
        try:
            outputs = executor.map(evaluate_sample, tasks, chunksize=1) if executor else map(evaluate_sample, tasks)
            for result_rows, count, value in outputs:
                first = result_rows[0]
                rows.extend(result_rows)
                counts.append(count)
                values.append(value)
                sample_keys.append({k: first[k] for k in ("case_index", "n", "replicate", "seed")})
                if any(row["status"] != "ok" for row in result_rows):
                    failed = next(row for row in result_rows if row["status"] != "ok")
                    raise RuntimeError(f"{first['case_id']}, n={first['n']}, trial={first['replicate']}: {failed['message']}")
                if first["replicate"] == config["sampling"]["replicates"] - 1:
                    print(f"{config['name']}: {first['case_id']}, n={first['n']}, {first['replicate']+1} trials x 8 models", flush=True)
        finally:
            if executor:
                executor.shutdown(wait=True, cancel_futures=True)
        points, slopes = summarize(rows, config)
        write_csv(data / "summary_results.csv", points)
        write_csv(data / "slope_results.csv", slopes)
        plot_results(data, output / "graph", config, smoke)
        metadata.update(status="completed", summary_rows=len(points), slope_rows=len(slopes),
                        max_discounted_residual=max(r["discounted_residual"] for r in rows),
                        max_oracle_gap=max(r["oracle_gap"] for r in rows))
    except BaseException as exc:
        metadata.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_csv(data / "raw_results.csv", rows, RAW_FIELDS)
        env = config["environment"]
        np.savez_compressed(data / "samples.npz",
            counts=np.asarray(counts, dtype=np.int64).reshape(-1, env["states"], env["actions"], env["states"]),
            scaled_value=np.asarray(values).reshape(-1, len(MODEL_ORDER), env["states"]), model_names=np.asarray(MODEL_ORDER),
            **{k: np.asarray([s[k] for s in sample_keys], dtype=np.uint64 if k == "seed" else np.int64)
               for k in ("case_index", "n", "replicate", "seed")})
        metadata.update(raw_rows=len(rows), independent_kernels=len(counts), duration_seconds=time.perf_counter()-started)
        save_json(data / "metadata.json", metadata)
    print(f"Completed: {len(rows)} rows, {len(points)} mean points, 8 PNG ({metadata['duration_seconds']:.1f}s)", flush=True)


def check_existing_output(output):
    """只替换本入口生成的结果目录，禁止把任意目录作为可覆盖的输出。"""
    if not output.exists():
        return
    if ({p.name for p in output.iterdir()} != {"data", "graph"}
            or {p.name for p in (output / "data").iterdir()} != DATA_FILES
            or {p.name for p in (output / "graph").iterdir()} != {f"{m}.png" for m in MODEL_ORDER}
            or json.loads((output / "data" / "metadata.json").read_text()).get("schema_version") != 1):
        raise ValueError("output is not a complete unified experiment directory; choose a new --output")


def execute(config, output, *, smoke=False, plot_only=False):
    config = deepcopy(config)
    if smoke:
        for key in ("environment", "sampling"):
            config[key].update(config["smoke"][key])
    validate_config(config)
    if smoke:
        with TemporaryDirectory(prefix="dr-amdp-smoke-") as temporary:
            run_experiment(config, Path(temporary) / "run", smoke=True)
        return
    output = Path(output).resolve()
    check_existing_output(output)
    if plot_only and not output.exists():
        raise ValueError("no saved results to plot")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{config['name']}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "new"
        if plot_only:
            saved = json.loads((output / "data" / "metadata.json").read_text())
            if saved["status"] != "completed" or saved["config"] != config:
                raise ValueError("saved configuration differs; rerun the experiment or use its original config")
            # 只替换 graph；不改原数据及其运行时间、source hashes。
            staging.mkdir()
            plot_results(output / "data", staging / "graph", config)
            previous_graph = Path(temporary) / "previous_graph"
            (output / "graph").rename(previous_graph)
            try:
                (staging / "graph").rename(output / "graph")
            except BaseException:
                previous_graph.rename(output / "graph")
                raise
            return
        try:
            run_experiment(config, staging, output / "data" if output.exists() else None)
        except BaseException:
            if staging.exists():
                failed_path = output.with_name(f"{output.name}-failed-{Path(temporary).name.rsplit('-', 1)[-1]}")
                staging.rename(failed_path)
                print(f"Failed run saved to {failed_path}; previous results retained.", file=sys.stderr)
            raise
        previous = Path(temporary) / "previous"
        if output.exists():
            output.rename(previous)
        try:
            staging.rename(output)
        except BaseException:
            if previous.exists():
                previous.rename(output)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="default: results/<config.name>")
    parser.add_argument("--workers", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.workers is not None:
        config["sampling"]["workers"] = args.workers
    execute(config, args.output or ROOT / "results" / config["name"], smoke=args.smoke, plot_only=args.plot_only)


if __name__ == "__main__":
    main()
