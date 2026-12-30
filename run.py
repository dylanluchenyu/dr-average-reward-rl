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

from environments import (HardInstance, build_cases, case_definitions,
                          make_weakly_communicating_garnet, validate_garnet_structure)
from results import MODEL_ORDER, RAW_FIELDS, plot_results, summarize, write_csv
from robust_bellman import (make_spec, solve_robust_average_reward, solve_robust_discounted_value,
                            solve_nonrobust_discounted_value)
from sampling import sample_kernel
from seeding import UNCERTAINTY_FAMILIES, sampling_seed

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
    def integer(value, lower, label):
        if type(value) is not int or value < lower:
            raise ValueError(f"{label} must be an integer >= {lower}")

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", config["name"]):
        raise ValueError("name must contain only letters, digits, hyphens and underscores")
    env, sampling, solver = config["environment"], config["sampling"], config["solver"]
    integer(env["states"], 2, "states")
    integer(env["actions"], 1, "actions")
    if env["type"] == "hard":
        if not isinstance(env.get("p_values"), list) or not env["p_values"]:
            raise ValueError("p_values must be a nonempty list of state-0 stay probabilities")
        for p in env["p_values"]:
            HardInstance(stay_probability=p, n_states=env["states"], n_actions=env["actions"])
    elif env["type"] in {"garnet", "weakly_communicating_garnet"}:
        if env["type"] == "weakly_communicating_garnet":
            validate_garnet_structure(env)
        if not env["instance_seeds"]:
            raise ValueError("instance_seeds must be nonempty")
        for seed in env["instance_seeds"]:
            integer(seed, 0, "instance_seed")
    else:
        raise ValueError("environment.type must be hard, garnet or weakly_communicating_garnet")
    cases = case_definitions(env)
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("case IDs must be unique")
    integer(sampling["replicates"], 2, "replicates")
    integer(sampling["workers"], 1, "workers")
    family_seeds = sampling.get("family_seeds", {})
    if set(family_seeds) != set(UNCERTAINTY_FAMILIES):
        raise ValueError("family_seeds must include exactly kl, fk, tv, wasserstein")
    for family, seed in family_seeds.items():
        integer(seed, 0, f"family_seeds.{family}")
    if len(set(family_seeds.values())) != len(UNCERTAINTY_FAMILIES):
        raise ValueError("family_seeds must be distinct across uncertainty families")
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
    if not (np.isfinite(solver["tolerance"]) and np.isfinite(solver["dual_tol"])
            and 0 < solver["dual_tol"] < solver["tolerance"]):
        raise ValueError("require 0 < dual_tol < tolerance")
    integer(solver["max_iterations"], 1, "max_iterations")
    if set(config["models"]) != set(MODEL_ORDER):
        raise ValueError("models must include exactly SA/S x KL/f2/TV/W2")


def build_model_specs(config, population):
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
        if env["type"] == "hard":
            expected = HardInstance(stay_probability=case["hard_p"])
            if not np.array_equal(p, expected.transition) or not np.array_equal(r, expected.reward):
                raise ValueError("saved hard instance differs from the configured three-state MDP")
        elif env["type"] == "weakly_communicating_garnet":
            expected = make_weakly_communicating_garnet(env, case["instance_seed"])
            if not np.array_equal(p, expected["P"]) or not np.array_equal(r, expected["R"]):
                raise ValueError("saved structured Garnet differs from configured P/R")
    return cases, hashlib.sha256(path.read_bytes()).hexdigest()


def population_truth(cases, specs, solver, data, instance_hash, source_hashes, previous_data=None):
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
                answer = solve_robust_average_reward(case["arrays"]["P"], case["arrays"]["R"], spec, **solver)
                cells[spec.name] = {**asdict(answer), "bias": answer.bias.tolist()}
            item = cells[spec.name]
            if (not item["converged"] or not np.isfinite([item["gain"], item["residual"]]).all()
                    or item["residual"] > solver["tolerance"]):
                raise RuntimeError(f"population solve failed: {case['case_id']}, {spec.name}")
        save_json(data / "truth.json", {"key": key, "cases": truth})
    return truth


def evaluate_sample(task):
    sample_index, case, specs, truth, config, n, replicate = task
    p, r = case["arrays"]["P"], case["arrays"]["R"]
    family_samples = {}
    for family_index, family in enumerate(UNCERTAINTY_FAMILIES):
        base_seed = config["sampling"]["family_seeds"][family]
        seed = sampling_seed(base_seed, case, n, replicate)
        empirical, counts = sample_kernel(p, n, seed)
        family_samples[family] = (family_index, seed, empirical, counts)
    gamma, solver = float(1 - 1 / np.sqrt(n)), config["solver"]
    values = np.full((len(specs), p.shape[0]), np.nan)
    nonrobust_values = np.full((len(UNCERTAINTY_FAMILIES), p.shape[0]), np.nan)
    nonrobust_solutions = {}
    rows = []
    for model_index, spec in enumerate(specs):
        family_index, seed, empirical, counts = family_samples[spec.uncertainty]
        target = truth[spec.name]
        row = dict.fromkeys(RAW_FIELDS, "")
        row.update({k: case[k] for k in ("case_index", "case_id", "environment", "hard_p", "instance_seed")})
        row.update(sample_index=sample_index, model_index=model_index, family_index=family_index, model=spec.name,
                   rectangularity=spec.rectangularity, uncertainty=spec.uncertainty, radius=spec.radius,
                   f_k=spec.f_k if spec.uncertainty == "fk" else "",
                   wasserstein_order=spec.wasserstein_order if spec.uncertainty == "wasserstein" else "",
                   ground_distance=spec.ground_distance if spec.uncertainty == "wasserstein" else "",
                   states=p.shape[0], actions=p.shape[1], n=n, total_samples=n*p.shape[0]*p.shape[1],
                   replicate=replicate, seed=seed, gamma=gamma, gain_true=target["gain"],
                   average_residual=target["residual"],
                   empirical_zero_entries=int(np.count_nonzero(counts == 0)), status="failed")
        try:
            solution = solve_robust_discounted_value(empirical, r, gamma, spec, **solver)
            if (not solution.converged or not np.isfinite(solution.value).all()
                    or not np.isfinite(solution.scaled_value).all() or not np.isfinite(solution.residual)
                    or solution.residual > solver["tolerance"]):
                raise RuntimeError("discounted solve failed to meet tolerance")
            values[model_index] = solution.scaled_value
            if spec.uncertainty not in nonrobust_solutions:
                nonrobust_solutions[spec.uncertainty] = solve_nonrobust_discounted_value(
                    empirical, r, gamma, tolerance=solver["tolerance"],
                    max_iterations=solver["max_iterations"])
            baseline = nonrobust_solutions[spec.uncertainty]
            if (not baseline.converged or not np.isfinite(baseline.value).all()
                    or not np.isfinite(baseline.scaled_value).all() or not np.isfinite(baseline.residual)
                    or baseline.residual > solver["tolerance"]):
                raise RuntimeError("non-robust discounted solve failed to meet tolerance")
            nonrobust_values[family_index] = baseline.scaled_value
            row.update(error=float(np.max(np.abs(solution.scaled_value - target["gain"]))),
                       discounted_residual=solution.residual,
                       iterations=solution.iterations, estimate_min=float(solution.scaled_value.min()),
                       estimate_max=float(solution.scaled_value.max()),
                       nonrobust_error=float(np.max(np.abs(baseline.scaled_value - target["gain"]))),
                       nonrobust_discounted_residual=baseline.residual,
                       nonrobust_iterations=baseline.iterations,
                       nonrobust_estimate_min=float(baseline.scaled_value.min()),
                       nonrobust_estimate_max=float(baseline.scaled_value.max()), status="ok")
        except Exception as exc:
            row["message"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    counts_by_family = np.stack([family_samples[family][3] for family in UNCERTAINTY_FAMILIES])
    return rows, counts_by_family, values, nonrobust_values


def run_experiment(config, output, previous_data=None, smoke=False):
    started = time.perf_counter()
    data = output / "data"
    data.mkdir(parents=True)
    sources = sorted(ROOT.glob("*.py"))
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    metadata = {"schema_version": 4, "status": "running", "mode": "smoke" if smoke else "formal",
                "bellman_method": "validated_specialized_bellman_operator",
                "residual_definition": "numerical Bellman residual; not a certified solution error bound",
                "config": config, "created_utc": datetime.now(timezone.utc).isoformat(), "source_hashes": hashes,
                "dependencies": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                                 "platform": platform.platform()},
                "error_definition": "max_s abs(scaled_value - gain_true); then mean over replicates",
                "nonrobust_error_definition": "max_s abs(nonrobust_scaled_value - gain_true); same robust gain_true and sampled kernel",
                "sampling_design": "independent uncertainty families; paired SA/S within each family",
                "samples_indexing": "counts[sample_index,family_index,s,a,x]; seed[sample_index,family_index]; scaled_value[sample_index,model_index,s]; nonrobust_scaled_value[sample_index,family_index,s]"}
    rows, counts, values, nonrobust_values, sample_keys = [], [], [], [], []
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
            for result_rows, count, value, nonrobust_value in outputs:
                first = result_rows[0]
                rows.extend(result_rows)
                counts.append(count)
                values.append(value)
                nonrobust_values.append(nonrobust_value)
                family_seeds = {row["uncertainty"]: row["seed"] for row in result_rows}
                sample_keys.append({**{k: first[k] for k in ("case_index", "n", "replicate")},
                                    "seed": [family_seeds[family] for family in UNCERTAINTY_FAMILIES]})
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
        plot_results(data, output / "graph", config, smoke, raw_rows=rows)
        metadata.update(status="completed", summary_rows=len(points), slope_rows=len(slopes),
                        max_discounted_residual=max(r["discounted_residual"] for r in rows),
                        max_nonrobust_discounted_residual=max(r["nonrobust_discounted_residual"] for r in rows))
    except BaseException as exc:
        metadata.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_csv(data / "raw_results.csv", rows, RAW_FIELDS)
        env = config["environment"]
        np.savez_compressed(data / "samples.npz",
            counts=np.asarray(counts, dtype=np.int64).reshape(-1, len(UNCERTAINTY_FAMILIES), env["states"], env["actions"], env["states"]),
            scaled_value=np.asarray(values).reshape(-1, len(MODEL_ORDER), env["states"]), model_names=np.asarray(MODEL_ORDER),
            nonrobust_scaled_value=np.asarray(nonrobust_values).reshape(-1, len(UNCERTAINTY_FAMILIES), env["states"]),
            family_names=np.asarray(UNCERTAINTY_FAMILIES),
            model_family_index=np.asarray([UNCERTAINTY_FAMILIES.index(model.split("_", 1)[1]) for model in MODEL_ORDER]),
            **{k: np.asarray([s[k] for s in sample_keys], dtype=np.uint64 if k == "seed" else np.int64)
                 .reshape((-1, len(UNCERTAINTY_FAMILIES)) if k == "seed" else (-1,))
               for k in ("case_index", "n", "replicate", "seed")})
        metadata.update(raw_rows=len(rows), independent_kernels=len(counts)*len(UNCERTAINTY_FAMILIES),
                        duration_seconds=time.perf_counter()-started)
        save_json(data / "metadata.json", metadata)
    print(f"Completed: {len(rows)} rows, {len(points)} mean points, {len(MODEL_ORDER)} PNG ({metadata['duration_seconds']:.1f}s)", flush=True)


def check_existing_output(output):
    if not output.exists():
        return
    if ({p.name for p in output.iterdir()} != {"data", "graph"}
            or {p.name for p in (output / "data").iterdir()} != DATA_FILES):
        raise ValueError("output is not a complete unified experiment directory; choose a new --output")
    metadata = json.loads((output / "data" / "metadata.json").read_text())
    graph_files = {p.name for p in (output / "graph").iterdir()}
    if metadata.get("schema_version") not in {1, 2, 3, 4} or graph_files != {f"{m}.png" for m in MODEL_ORDER}:
        raise ValueError("output is not a complete unified experiment directory; choose a new --output")


def execute(config, output, *, smoke=False):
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
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{config['name']}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "new"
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
    parser = argparse.ArgumentParser(description='统一实验入口：配置 → nominal cases → 八个 model → 抽样/通用求解 → 统一结果。')
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="default: results/<config.name>")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.workers is not None:
        config["sampling"]["workers"] = args.workers
    execute(config, args.output or ROOT / "results" / config["name"], smoke=args.smoke)


if __name__ == "__main__":
    main()
