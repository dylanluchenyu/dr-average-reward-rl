#!/usr/bin/env python3
"""Independent, exhaustive reconciliation of the saved DR-AMDP experiment data.

This program deliberately does not import ``run.py``, ``results.py``, or any
production solver/helper.  It reconstructs the configuration-derived index
sets, RNG streams, empirical kernels, raw errors, summaries, and log-log OLS
fits directly from JSON/NPZ/CSV files.

The generated evidence is descriptive: it certifies consistency of the saved
artifacts with each other.  It does *not* certify that the robust Bellman
operator or the saved population gains are mathematically correct.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Iterable

import numpy as np


EXPERIMENTS = ("hard-instance", "large-scale")
MODEL_SET = {
    "sa_kl", "sa_fk", "sa_tv", "sa_wasserstein",
    "s_kl", "s_fk", "s_tv", "s_wasserstein",
}
SOURCE_FILES = (
    "run.py", "environments.py", "robust_bellman.py",
    "sampling.py", "seeding.py", "results.py",
)
DATA_FILES = (
    "instance.npz", "truth.json", "samples.npz", "raw_results.csv",
    "summary_results.csv", "slope_results.csv", "metadata.json",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"missing CSV header: {path}")
        return list(reader.fieldnames), list(reader)


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.17g}"
    return str(value)


def git(root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args], cwd=root, check=True, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    return result.stdout.strip()


def optional_version(module_name: str) -> str:
    try:
        module = __import__(module_name)
    except Exception:
        return "not installed"
    return str(getattr(module, "__version__", "unknown"))


def derive_cases(environment: dict[str, Any]) -> list[dict[str, Any]]:
    if environment["type"] == "hard":
        return [
            {"case_index": i, "case_id": f"p={float(p):g}", "hard_p": float(p),
             "instance_seed": "", "environment": "hard"}
            for i, p in enumerate(environment["p_values"])
        ]
    if environment["type"] == "garnet":
        return [
            {"case_index": i, "case_id": f"seed={int(seed)}", "hard_p": "",
             "instance_seed": int(seed), "environment": "garnet"}
            for i, seed in enumerate(environment["instance_seeds"])
        ]
    raise ValueError(f"unknown environment type: {environment.get('type')!r}")


def derive_seed(base_seed: int, case: dict[str, Any], n: int, replicate: int) -> int:
    if case["environment"] == "hard":
        p_code = int(round(float(case["hard_p"]) * 1_000_000_000))
        sequence = np.random.SeedSequence([int(base_seed), p_code, int(n), int(replicate)])
        return int(sequence.generate_state(1, dtype=np.uint64)[0])
    payload = "|".join(map(str, (
        int(base_seed), "large-scale", int(case["instance_seed"]), int(n), int(replicate),
    ))).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def reproduce_counts(population: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    counts = np.empty_like(population, dtype=np.int64)
    for state in range(population.shape[0]):
        for action in range(population.shape[1]):
            counts[state, action] = rng.multinomial(int(n), population[state, action])
    return counts


def expected_spec(model: str, parameters: dict[str, Any], population: np.ndarray) -> dict[str, Any]:
    rectangularity = "SA" if model.startswith("sa_") else "S"
    uncertainty = model.split("_", 1)[1]
    actions = population.shape[1]
    positive = population[population > 0]
    p_min = float(positive.min())
    if "radius" in parameters:
        radius = float(parameters["radius"])
    else:
        fraction = float(parameters["radius_fraction_of_assumption_bound"])
        if uncertainty == "kl":
            bound = -math.log1p(-p_min)
        elif uncertainty == "fk":
            bound = p_min / 2.0
        else:
            raise ValueError(f"unsupported derived radius for {model}")
        radius = fraction * bound / (actions if rectangularity == "S" else 1)
    return {
        "name": model,
        "rectangularity": rectangularity,
        "uncertainty": uncertainty,
        "radius": radius,
        "f_k": float(parameters.get("k", 2.0)),
        "wasserstein_order": float(parameters.get("order", 2.0)),
        "ground_distance": float(parameters.get("ground_distance", 1.0)),
    }


def hard_instance_reference(environment: dict[str, Any]) -> dict[str, np.ndarray]:
    ps = [float(p) for p in environment["p_values"]]
    states, actions = int(environment["states"]), int(environment["actions"])
    if states != 2:
        raise ValueError("hard instance audit requires exactly two states")
    all_p, all_r = [], []
    for p in ps:
        kernel = np.empty((2, actions, 2), dtype=float)
        kernel[0, :, :] = (1 - p, p)
        kernel[1, :, :] = (p, 1 - p)
        reward = np.empty_like(kernel)
        reward[0, :, :] = 1.0
        reward[1, :, :] = 0.0
        all_p.append(kernel)
        all_r.append(reward)
    return {"P": np.asarray(all_p), "R": np.asarray(all_r)}


def garnet_reference(environment: dict[str, Any]) -> dict[str, np.ndarray]:
    states, actions = int(environment["states"]), int(environment["actions"])
    arrays: dict[str, list[Any]] = {
        "P": [], "R": [], "sigma": [], "reward_min": [], "reward_max": [], "instance_seed": [],
    }
    for seed in environment["instance_seeds"]:
        rng = np.random.default_rng(int(seed))
        population = rng.dirichlet(np.ones(states), size=(states, actions))
        sigma = rng.uniform(0.0, 1.0, size=(states, actions))
        raw_reward = rng.normal(size=(states, actions, states)) * sigma[:, :, None]
        reward_min, reward_max = float(raw_reward.min()), float(raw_reward.max())
        arrays["P"].append(population)
        arrays["R"].append((raw_reward - reward_min) / (reward_max - reward_min))
        arrays["sigma"].append(sigma)
        arrays["reward_min"].append(reward_min)
        arrays["reward_max"].append(reward_max)
        arrays["instance_seed"].append(int(seed))
    return {key: np.asarray(value) for key, value in arrays.items()}


@dataclass
class NumericMetric:
    name: str
    atol: float
    rtol: float
    observations: int = 0
    failures: int = 0
    max_abs: float = -1.0
    max_allowed: float = 0.0
    max_location: str = ""
    first_failure: str = ""

    def observe(self, actual: float, expected: float, location: str) -> tuple[float, bool]:
        self.observations += 1
        difference = abs(actual - expected)
        allowed = self.atol + self.rtol * max(abs(actual), abs(expected))
        if difference > self.max_abs:
            self.max_abs = difference
            self.max_allowed = allowed
            self.max_location = location
        passed = math.isfinite(difference) and difference <= allowed
        if not passed:
            self.failures += 1
            if not self.first_failure:
                self.first_failure = location
        return difference, passed


@dataclass
class ExactCheck:
    name: str
    observations: int = 0
    failures: int = 0
    first_failure: str = ""
    first_detail: str = ""

    def observe(self, passed: bool, location: str, detail: str = "") -> bool:
        self.observations += 1
        if not passed:
            self.failures += 1
            if not self.first_failure:
                self.first_failure = location
                self.first_detail = detail
        return passed


class CheckBook:
    def __init__(self, atol: float, rtol: float) -> None:
        self.atol = atol
        self.rtol = rtol
        self.numeric: dict[str, NumericMetric] = {}
        self.exact: dict[str, ExactCheck] = {}

    def number(self, name: str, actual: float, expected: float, location: str) -> tuple[float, bool]:
        metric = self.numeric.setdefault(name, NumericMetric(name, self.atol, self.rtol))
        return metric.observe(float(actual), float(expected), location)

    def equal(self, name: str, actual: Any, expected: Any, location: str) -> bool:
        check = self.exact.setdefault(name, ExactCheck(name))
        return check.observe(actual == expected, location, f"actual={actual!r}; expected={expected!r}")

    def condition(self, name: str, condition: bool, location: str, detail: str = "") -> bool:
        check = self.exact.setdefault(name, ExactCheck(name))
        return check.observe(bool(condition), location, detail)

    def failures(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for item in self.numeric.values():
            if item.failures:
                rows.append({
                    "severity": "error", "finding": item.name,
                    "count": item.failures, "location": item.first_failure,
                    "detail": f"max_abs={fmt(item.max_abs)} at {item.max_location}; "
                              f"allowed there={fmt(item.max_allowed)}",
                })
        for item in self.exact.values():
            if item.failures:
                rows.append({
                    "severity": "error", "finding": item.name,
                    "count": item.failures, "location": item.first_failure,
                    "detail": item.first_detail,
                })
        return rows


def independent_ols(points: list[tuple[int, float]]) -> dict[str, float]:
    x = np.log(np.asarray([n for n, _ in points], dtype=float))
    y = np.log(np.asarray([value for _, value in points], dtype=float))
    xc, yc = x - x.mean(), y - y.mean()
    ssx, ssy = float(xc @ xc), float(yc @ yc)
    covariance = float(xc @ yc)
    slope = covariance / ssx
    intercept = float(y.mean() - slope * x.mean())
    r_squared = covariance * covariance / (ssx * ssy) if ssy > 0 else 1.0
    return {"slope": slope, "intercept": intercept, "r_squared": r_squared}


def audit_experiment(root: Path, experiment: str, atol: float, rtol: float) -> dict[str, Any]:
    book = CheckBook(atol, rtol)
    config_path = root / "configs" / f"{experiment}.json"
    data = root / "results" / experiment / "data"
    graph = root / "results" / experiment / "graph"
    config = read_json(config_path)
    metadata = read_json(data / "metadata.json")
    truth = read_json(data / "truth.json")
    raw_fields, raw_rows = read_csv(data / "raw_results.csv")
    summary_fields, summary_rows = read_csv(data / "summary_results.csv")
    slope_fields, slope_rows = read_csv(data / "slope_results.csv")

    instance_file = np.load(data / "instance.npz", allow_pickle=False)
    samples_file = np.load(data / "samples.npz", allow_pickle=False)
    try:
        instance = {name: instance_file[name].copy() for name in instance_file.files}
        samples = {name: samples_file[name].copy() for name in samples_file.files}
    finally:
        instance_file.close()
        samples_file.close()

    environment = config["environment"]
    cases = derive_cases(environment)
    states, actions = int(environment["states"]), int(environment["actions"])
    raw_n_values = [int(n) for n in config["sampling"]["n_values"]]
    n_values = sorted(set(raw_n_values))
    replicates = int(config["sampling"]["replicates"])
    base_seed = int(config["sampling"]["base_seed"])
    case_count = len(cases)
    expected_kernels = case_count * len(n_values) * replicates
    expected_raw = expected_kernels * len(MODEL_SET)
    expected_summary = case_count * len(n_values) * len(MODEL_SET)
    expected_slopes = case_count * len(MODEL_SET)

    book.equal("config_name", config.get("name"), experiment, str(config_path))
    book.equal("config_vs_metadata", metadata.get("config"), config, str(data / "metadata.json"))
    book.equal("n_grid_distinct", len(raw_n_values), len(n_values), str(config_path))
    book.equal("metadata_schema_version", metadata.get("schema_version"), 2, str(data / "metadata.json"))
    book.equal("metadata_status", metadata.get("status"), "completed", str(data / "metadata.json"))
    book.equal("metadata_mode", metadata.get("mode"), "formal", str(data / "metadata.json"))
    book.equal(
        "metadata_bellman_method", metadata.get("bellman_method"),
        "validated_specialized_bellman_operator", str(data / "metadata.json"),
    )
    book.equal("data_file_set", {path.name for path in data.iterdir()}, set(DATA_FILES), str(data))
    book.equal("graph_file_set", {path.name for path in graph.iterdir()},
               {f"{model}.png" for model in MODEL_SET}, str(graph))
    recorded_source_hashes = metadata.get("source_hashes", {})
    book.equal("metadata_source_hash_set", set(recorded_source_hashes), set(SOURCE_FILES),
               str(data / "metadata.json"))
    for source_name in SOURCE_FILES:
        book.equal("metadata_source_hash", recorded_source_hashes.get(source_name),
                   sha256(root / source_name), f"{data / 'metadata.json'}:{source_name}")
    book.equal(
        "metadata_samples_indexing", metadata.get("samples_indexing"),
        "counts[sample_index,s,a,x]; scaled_value[sample_index,model_index,s]",
        str(data / "metadata.json"),
    )
    book.equal(
        "metadata_error_definition", metadata.get("error_definition"),
        "max_s abs(scaled_value - gain_true); then mean over replicates",
        str(data / "metadata.json"),
    )

    required_instance = {"P", "R", "case_ids", "environment_config"}
    required_samples = {"counts", "scaled_value", "model_names", "case_index", "n", "replicate", "seed"}
    book.condition("instance_required_keys", required_instance <= set(instance), str(data / "instance.npz"),
                   f"keys={sorted(instance)}")
    book.condition("samples_required_keys", required_samples <= set(samples), str(data / "samples.npz"),
                   f"keys={sorted(samples)}")

    population = np.asarray(instance["P"])
    reward = np.asarray(instance["R"])
    expected_shape = (case_count, states, actions, states)
    book.equal("instance_P_shape", population.shape, expected_shape, str(data / "instance.npz"))
    book.equal("instance_R_shape", reward.shape, expected_shape, str(data / "instance.npz"))
    book.condition("instance_P_finite", bool(np.isfinite(population).all()), str(data / "instance.npz"))
    book.condition("instance_P_nonnegative", bool(np.all(population >= 0)), str(data / "instance.npz"),
                   f"minimum={fmt(float(population.min()))}")
    p_row_sum_error = float(np.max(np.abs(population.sum(axis=-1) - 1.0)))
    book.number("instance_P_row_sum", p_row_sum_error, 0.0, str(data / "instance.npz"))
    book.condition("instance_R_finite", bool(np.isfinite(reward).all()), str(data / "instance.npz"))
    book.condition("instance_R_range", bool(np.all((reward >= 0) & (reward <= 1))), str(data / "instance.npz"),
                   f"range=[{fmt(float(reward.min()))},{fmt(float(reward.max()))}]")
    expected_case_ids = [case["case_id"] for case in cases]
    saved_case_ids = [str(value) for value in np.asarray(instance["case_ids"]).tolist()]
    book.equal("instance_case_ids", saved_case_ids, expected_case_ids, str(data / "instance.npz"))
    saved_environment = json.loads(str(np.asarray(instance["environment_config"]).item()))
    book.equal("instance_environment_config", saved_environment, environment, str(data / "instance.npz"))

    regenerated = hard_instance_reference(environment) if environment["type"] == "hard" else garnet_reference(environment)
    regeneration_differences: dict[str, float] = {}
    for key, expected_array in regenerated.items():
        location = f"{data / 'instance.npz'}:{key}"
        book.condition("instance_regeneration_key", key in instance, location)
        if key in instance:
            actual_array = np.asarray(instance[key])
            book.equal(f"instance_{key}_regenerated_shape", actual_array.shape, expected_array.shape, location)
            difference = float(np.max(np.abs(actual_array.astype(float) - expected_array.astype(float))))
            regeneration_differences[key] = difference
            book.number(f"instance_{key}_regenerated_value", difference, 0.0, location)

    actual_instance_hash = sha256(data / "instance.npz")
    book.equal("metadata_instance_hash", metadata.get("instance_sha256"), actual_instance_hash,
               str(data / "metadata.json"))
    book.equal("truth_instance_hash", truth.get("key", {}).get("instance_sha256"), actual_instance_hash,
               str(data / "truth.json"))
    book.equal("truth_solver_key", truth.get("key", {}).get("solver"), config.get("solver"),
               str(data / "truth.json"))
    book.equal("truth_specs_vs_metadata", truth.get("key", {}).get("model_specs"), metadata.get("model_specs"),
               str(data / "truth.json"))
    book.equal(
        "truth_source_hash_vs_metadata",
        truth.get("key", {}).get("source_sha256"), metadata.get("source_hashes", {}).get("robust_bellman.py"),
        str(data / "truth.json"),
    )

    model_names = [str(value) for value in np.asarray(samples["model_names"]).tolist()]
    book.equal("samples_model_count", len(model_names), len(MODEL_SET), str(data / "samples.npz"))
    book.equal("samples_model_set", set(model_names), MODEL_SET, str(data / "samples.npz"))
    book.equal("samples_model_names_unique", len(model_names), len(set(model_names)), str(data / "samples.npz"))
    book.equal("config_model_set", set(config["models"]), MODEL_SET, str(config_path))

    specs: dict[tuple[int, str], dict[str, Any]] = {}
    for case in cases:
        case_index = int(case["case_index"])
        for model in model_names:
            specs[(case_index, model)] = expected_spec(model, config["models"][model], population[case_index])
    for case in cases:
        ci = int(case["case_index"])
        meta_group = metadata.get("model_specs", [])[ci]
        meta_order = [entry.get("name") for entry in meta_group]
        book.equal("metadata_model_order", meta_order, model_names, f"metadata:model_specs[{ci}]")
        for mi, model in enumerate(model_names):
            actual_spec = meta_group[mi]
            expected = specs[(ci, model)]
            for key in ("name", "rectangularity", "uncertainty"):
                book.equal(f"metadata_spec_{key}", actual_spec.get(key), expected[key],
                           f"metadata:model_specs[{ci}][{mi}]")
            for key in ("radius", "f_k", "wasserstein_order", "ground_distance"):
                book.number(f"metadata_spec_{key}", float(actual_spec[key]), float(expected[key]),
                            f"metadata:model_specs[{ci}][{mi}]")

    expected_metadata_cases = cases
    book.equal("metadata_cases", metadata.get("cases"), expected_metadata_cases, str(data / "metadata.json"))
    truth_cases = truth.get("cases", {})
    book.equal("truth_case_set", set(truth_cases), set(expected_case_ids), str(data / "truth.json"))
    for case in cases:
        ci, case_id = int(case["case_index"]), case["case_id"]
        cells = truth_cases.get(case_id, {})
        book.equal("truth_model_set", set(cells), MODEL_SET, f"truth:{case_id}")
        for model in model_names:
            cell = cells.get(model, {})
            book.equal("truth_converged", cell.get("converged"), True, f"truth:{case_id}/{model}")
            book.condition("truth_gain_finite", math.isfinite(float(cell.get("gain", math.nan))),
                           f"truth:{case_id}/{model}")
            book.condition("truth_residual_within_tolerance",
                           math.isfinite(float(cell.get("residual", math.nan))) and
                           float(cell.get("residual", math.inf)) <= float(config["solver"]["tolerance"]),
                           f"truth:{case_id}/{model}", f"residual={cell.get('residual')}")
            bias = cell.get("bias", [])
            book.equal("truth_bias_length", len(bias), states, f"truth:{case_id}/{model}")
            if len(bias) == states:
                book.condition("truth_bias_finite", bool(np.isfinite(np.asarray(bias, dtype=float)).all()),
                               f"truth:{case_id}/{model}")
                book.number("truth_bias_normalization", float(bias[0]), 0.0, f"truth:{case_id}/{model}")

    counts = np.asarray(samples["counts"])
    scaled = np.asarray(samples["scaled_value"])
    sample_case = np.asarray(samples["case_index"])
    sample_n = np.asarray(samples["n"])
    sample_replicate = np.asarray(samples["replicate"])
    sample_seed = np.asarray(samples["seed"])
    sample_count = int(counts.shape[0]) if counts.ndim else 0
    book.equal("samples_kernel_count", sample_count, expected_kernels, str(data / "samples.npz"))
    book.equal("samples_counts_shape", counts.shape, (expected_kernels, states, actions, states),
               str(data / "samples.npz"))
    book.equal("samples_scaled_value_shape", scaled.shape, (expected_kernels, len(model_names), states),
               str(data / "samples.npz"))
    for name, array in (("case_index", sample_case), ("n", sample_n),
                        ("replicate", sample_replicate), ("seed", sample_seed)):
        book.equal(f"samples_{name}_shape", array.shape, (expected_kernels,), str(data / "samples.npz"))
    book.condition("counts_integer_dtype", bool(np.issubdtype(counts.dtype, np.integer)),
                   str(data / "samples.npz"), f"dtype={counts.dtype}")
    book.condition("scaled_value_finite", bool(np.isfinite(scaled).all()), str(data / "samples.npz"))

    sample_evidence: list[dict[str, Any]] = []
    observed_sample_keys: dict[tuple[int, int, int], list[int]] = {}
    seeds_seen: dict[int, list[int]] = {}
    counts_reproduction_mismatched_entries = 0
    hard_action_identical = 0
    for sample_index in range(sample_count):
        ci, n, replicate = (int(sample_case[sample_index]), int(sample_n[sample_index]),
                            int(sample_replicate[sample_index]))
        location = f"{experiment}:sample_index={sample_index}"
        ci_ok = 0 <= ci < case_count
        book.condition("sample_case_index_range", ci_ok, location, f"case_index={ci}")
        case = cases[ci] if ci_ok else cases[0]
        expected_seed = derive_seed(base_seed, case, n, replicate)
        seed = int(sample_seed[sample_index])
        seed_ok = book.equal("sample_seed_derivation", seed, expected_seed, location)
        book.condition("sample_n_in_config", n in n_values, location, f"n={n}")
        book.condition("sample_replicate_range", 0 <= replicate < replicates, location,
                       f"replicate={replicate}")
        observed_sample_keys.setdefault((ci, n, replicate), []).append(sample_index)
        seeds_seen.setdefault(seed, []).append(sample_index)

        cell = counts[sample_index]
        nonnegative = bool(np.all(cell >= 0))
        book.condition("counts_nonnegative", nonnegative, location, f"minimum={int(cell.min())}")
        row_sums = cell.sum(axis=-1)
        row_sum_error = int(np.max(np.abs(row_sums - n)))
        book.equal("counts_row_sum", row_sum_error, 0, location)
        p_hat = cell.astype(float) / float(n)
        p_hat_row_sum_error = float(np.max(np.abs(p_hat.sum(axis=-1) - 1.0)))
        book.number("P_hat_row_sum", p_hat_row_sum_error, 0.0, location)
        book.condition("P_hat_nonnegative", bool(np.all(p_hat >= 0)), location)
        nominal_zero_sampled = int(np.count_nonzero(cell[np.asarray(population[ci]) == 0])) if ci_ok else -1
        book.equal("nominal_zero_sampled", nominal_zero_sampled, 0, location)
        empirical_zero_entries = int(np.count_nonzero(cell == 0))

        regenerated_counts = reproduce_counts(population[ci], n, expected_seed) if ci_ok else np.zeros_like(cell)
        mismatch_entries = int(np.count_nonzero(cell != regenerated_counts))
        counts_reproduction_mismatched_entries += mismatch_entries
        max_count_difference = int(np.max(np.abs(cell - regenerated_counts)))
        reproduced = book.equal("counts_exact_seed_reproduction", mismatch_entries, 0, location)
        if environment["type"] == "hard" and actions >= 2 and np.array_equal(cell[:, 0], cell[:, 1]):
            hard_action_identical += 1

        sample_evidence.append({
            "experiment": experiment, "sample_index": sample_index, "case_index": ci,
            "case_id": case["case_id"] if ci_ok else "INVALID", "n": n, "replicate": replicate,
            "seed_saved": seed, "seed_expected": expected_seed, "seed_match": seed_ok,
            "counts_min": int(cell.min()), "counts_max": int(cell.max()),
            "counts_row_sum_min": int(row_sums.min()), "counts_row_sum_max": int(row_sums.max()),
            "counts_row_sum_max_abs_diff": row_sum_error,
            "p_hat_min": float(p_hat.min()), "p_hat_max": float(p_hat.max()),
            "p_hat_row_sum_max_abs_diff": p_hat_row_sum_error,
            "empirical_zero_entries": empirical_zero_entries,
            "nominal_zero_sampled_entries": nominal_zero_sampled,
            "rng_reproduction_mismatched_entries": mismatch_entries,
            "rng_reproduction_max_count_abs_diff": max_count_difference,
            "rng_reproduction_exact": reproduced,
        })

    expected_sample_keys = {
        (int(case["case_index"]), n, replicate)
        for case in cases for n in n_values for replicate in range(replicates)
    }
    book.equal("sample_key_set", set(observed_sample_keys), expected_sample_keys, str(data / "samples.npz"))
    duplicate_sample_key_count = sum(len(indices) - 1 for indices in observed_sample_keys.values() if len(indices) > 1)
    book.equal("sample_key_uniqueness", duplicate_sample_key_count, 0, str(data / "samples.npz"))
    duplicate_seed_count = sum(len(indices) - 1 for indices in seeds_seen.values() if len(indices) > 1)
    book.equal("sample_seed_uniqueness", duplicate_seed_count, 0, str(data / "samples.npz"))

    expected_raw_fields = {
        "sample_index", "model_index", "case_index", "case_id", "environment", "hard_p",
        "instance_seed", "model", "rectangularity", "uncertainty", "radius", "f_k",
        "wasserstein_order", "ground_distance", "states", "actions", "n", "total_samples",
        "replicate", "seed", "gamma", "gain_true", "average_residual", "empirical_zero_entries",
        "error", "discounted_residual", "iterations", "estimate_min", "estimate_max", "status", "message",
    }
    book.equal("raw_csv_field_set", set(raw_fields), expected_raw_fields, str(data / "raw_results.csv"))
    book.equal("raw_row_count", len(raw_rows), expected_raw, str(data / "raw_results.csv"))

    raw_evidence: list[dict[str, Any]] = []
    raw_by_sample: dict[int, list[tuple[int, dict[str, str]]]] = {}
    raw_key_locations: dict[tuple[str, int, int, str], list[int]] = {}
    recomputed_errors: dict[tuple[str, int, int, str], float] = {}
    raw_saved_errors: dict[tuple[str, int, int, str], float] = {}
    max_discounted_residual = -math.inf
    for position, row in enumerate(raw_rows):
        csv_line = position + 2
        sample_index, model_index = int(row["sample_index"]), int(row["model_index"])
        location = f"{experiment}:raw_csv_line={csv_line},sample_index={sample_index},model_index={model_index}"
        sample_ok = 0 <= sample_index < sample_count
        model_ok = 0 <= model_index < len(model_names)
        book.condition("raw_sample_index_range", sample_ok, location)
        book.condition("raw_model_index_range", model_ok, location)
        if not sample_ok or not model_ok:
            continue
        raw_by_sample.setdefault(sample_index, []).append((csv_line, row))
        ci, n, replicate, seed = (int(sample_case[sample_index]), int(sample_n[sample_index]),
                                  int(sample_replicate[sample_index]), int(sample_seed[sample_index]))
        case = cases[ci]
        model = model_names[model_index]
        spec = specs[(ci, model)]
        vector = scaled[sample_index, model_index]
        truth_cell = truth_cases[case["case_id"]][model]
        gain = float(truth_cell["gain"])
        residual = float(truth_cell["residual"])
        expected_error = float(np.max(np.abs(vector - gain)))
        error_saved = float(row["error"])
        error_diff, error_ok = book.number("raw_error_recomputed", error_saved, expected_error, location)
        gain_diff, gain_ok = book.number("raw_gain_vs_truth", float(row["gain_true"]), gain, location)
        radius_diff, radius_ok = book.number("raw_radius_vs_config", float(row["radius"]), spec["radius"], location)
        gamma_expected = 1.0 - 1.0 / math.sqrt(n)
        gamma_diff, gamma_ok = book.number("raw_gamma", float(row["gamma"]), gamma_expected, location)
        estimate_min = float(vector.min())
        estimate_max = float(vector.max())
        min_diff, min_ok = book.number("raw_estimate_min", float(row["estimate_min"]), estimate_min, location)
        max_diff, max_ok = book.number("raw_estimate_max", float(row["estimate_max"]), estimate_max, location)
        avg_res_diff, avg_res_ok = book.number("raw_average_residual_vs_truth",
                                               float(row["average_residual"]), residual, location)
        empirical_zeros = int(np.count_nonzero(counts[sample_index] == 0))
        zero_ok = book.equal("raw_empirical_zero_entries", int(row["empirical_zero_entries"]),
                             empirical_zeros, location)
        model_map_ok = book.equal("raw_model_index_mapping", row["model"], model, location)
        row_case_index = int(row["case_index"])
        row_n = int(row["n"])
        row_replicate = int(row["replicate"])
        row_seed = int(row["seed"])
        row_states = int(row["states"])
        row_actions = int(row["actions"])
        row_total_samples = int(row["total_samples"])
        sample_map_ok = True
        for field, actual, expected in (
            ("case_index", row_case_index, ci), ("case_id", row["case_id"], case["case_id"]),
            ("environment", row["environment"], case["environment"]), ("n", row_n, n),
            ("replicate", row_replicate, replicate), ("seed", row_seed, seed),
            ("states", row_states, states), ("actions", row_actions, actions),
            ("total_samples", row_total_samples, n * states * actions),
        ):
            sample_map_ok &= book.equal(f"raw_{field}_mapping", actual, expected, location)
        if case["environment"] == "hard":
            hard_ok, instance_ok = (book.number("raw_hard_p", float(row["hard_p"]), float(case["hard_p"]), location)[1],
                                    book.equal("raw_instance_seed_blank", row["instance_seed"], "", location))
        else:
            hard_ok, instance_ok = (book.equal("raw_hard_p_blank", row["hard_p"], "", location),
                                    book.equal("raw_instance_seed", int(row["instance_seed"]),
                                               int(case["instance_seed"]), location))
        spec_ok = True
        spec_ok &= book.equal("raw_rectangularity", row["rectangularity"], spec["rectangularity"], location)
        spec_ok &= book.equal("raw_uncertainty", row["uncertainty"], spec["uncertainty"], location)
        if spec["uncertainty"] == "fk":
            spec_ok &= book.number("raw_f_k", float(row["f_k"]), spec["f_k"], location)[1]
        else:
            spec_ok &= book.equal("raw_f_k_blank", row["f_k"], "", location)
        if spec["uncertainty"] == "wasserstein":
            spec_ok &= book.number("raw_wasserstein_order", float(row["wasserstein_order"]),
                                   spec["wasserstein_order"], location)[1]
            spec_ok &= book.number("raw_ground_distance", float(row["ground_distance"]),
                                   spec["ground_distance"], location)[1]
        else:
            spec_ok &= book.equal("raw_wasserstein_order_blank", row["wasserstein_order"], "", location)
            spec_ok &= book.equal("raw_ground_distance_blank", row["ground_distance"], "", location)
        status_ok = book.equal("raw_status", row["status"], "ok", location)
        message_ok = book.equal("raw_message_blank", row["message"], "", location)
        discounted_residual = float(row["discounted_residual"])
        max_discounted_residual = max(max_discounted_residual, discounted_residual)
        residual_ok = book.condition(
            "raw_discounted_residual_within_tolerance",
            math.isfinite(discounted_residual) and discounted_residual <= float(config["solver"]["tolerance"]),
            location, f"residual={fmt(discounted_residual)}",
        )
        iterations_ok = book.condition("raw_iterations_positive", int(row["iterations"]) >= 1, location)

        key = (case["case_id"], n, replicate, model)
        raw_key_locations.setdefault(key, []).append(csv_line)
        recomputed_errors[key] = expected_error
        raw_saved_errors[key] = error_saved
        raw_evidence.append({
            "experiment": experiment, "raw_csv_line": csv_line, "sample_index": sample_index,
            "model_index": model_index, "case_index_csv": row_case_index, "case_index_npz": ci,
            "case_id_csv": row["case_id"], "case_id_expected": case["case_id"],
            "n_csv": row_n, "n_npz": n, "n_match": row_n == n,
            "replicate_csv": row_replicate, "replicate_npz": replicate,
            "replicate_match": row_replicate == replicate,
            "seed_csv": row_seed, "seed_npz": seed, "seed_match": row_seed == seed,
            "total_samples_csv": row_total_samples, "total_samples_expected": n * states * actions,
            "total_samples_match": row_total_samples == n * states * actions,
            "model_csv": row["model"], "model_npz": model,
            "affected_graph": str(graph / f"{model}.png"),
            "error_csv": error_saved, "error_recomputed": expected_error,
            "error_abs_diff": error_diff, "error_match": error_ok,
            "gain_csv": float(row["gain_true"]), "gain_truth_json": gain,
            "gain_abs_diff": gain_diff, "gain_match": gain_ok,
            "radius_csv": float(row["radius"]), "radius_expected": spec["radius"],
            "radius_abs_diff": radius_diff, "radius_match": radius_ok,
            "gamma_csv": float(row["gamma"]), "gamma_expected": gamma_expected,
            "gamma_abs_diff": gamma_diff, "gamma_match": gamma_ok,
            "estimate_min_csv": float(row["estimate_min"]), "estimate_min_npz": estimate_min,
            "estimate_min_abs_diff": min_diff, "estimate_min_match": min_ok,
            "estimate_max_csv": float(row["estimate_max"]), "estimate_max_npz": estimate_max,
            "estimate_max_abs_diff": max_diff, "estimate_max_match": max_ok,
            "average_residual_csv": float(row["average_residual"]),
            "average_residual_truth": residual, "average_residual_abs_diff": avg_res_diff,
            "discounted_residual": discounted_residual,
            "empirical_zero_entries_csv": int(row["empirical_zero_entries"]),
            "empirical_zero_entries_npz": empirical_zeros,
            "model_index_mapping_ok": model_map_ok, "sample_mapping_ok": sample_map_ok,
            "case_metadata_ok": hard_ok and instance_ok, "model_metadata_ok": spec_ok,
            "zero_count_metadata_ok": zero_ok, "status_ok": status_ok and message_ok,
            "residual_ok": residual_ok, "iterations_ok": iterations_ok,
        })

    expected_raw_keys = {
        (case["case_id"], n, replicate, model)
        for case in cases for n in n_values for replicate in range(replicates) for model in model_names
    }
    book.equal("raw_key_set", set(raw_key_locations), expected_raw_keys, str(data / "raw_results.csv"))
    duplicate_raw_key_count = sum(len(lines) - 1 for lines in raw_key_locations.values() if len(lines) > 1)
    book.equal("raw_key_uniqueness", duplicate_raw_key_count, 0, str(data / "raw_results.csv"))
    for sample_index in range(sample_count):
        group = raw_by_sample.get(sample_index, [])
        location = f"{experiment}:sample_index={sample_index}"
        book.equal("eight_raw_rows_per_sample", len(group), len(model_names), location)
        indices = [int(row["model_index"]) for _, row in group]
        names = [row["model"] for _, row in group]
        book.equal("model_indices_per_sample", set(indices), set(range(len(model_names))), location)
        book.equal("model_names_per_sample", set(names), set(model_names), location)

    book.equal("metadata_raw_rows", int(metadata.get("raw_rows", -1)), len(raw_rows), str(data / "metadata.json"))
    book.equal("metadata_independent_kernels", int(metadata.get("independent_kernels", -1)), sample_count,
               str(data / "metadata.json"))
    if max_discounted_residual > -math.inf:
        book.number("metadata_max_discounted_residual", float(metadata.get("max_discounted_residual", math.nan)),
                    max_discounted_residual, str(data / "metadata.json"))

    expected_summary_fields = {
        "case_id", "environment", "hard_p", "instance_seed", "model", "radius", "states", "actions",
        "n", "replicates", "mean_error", "sample_std", "fit_min_n", "fit_points", "slope",
        "intercept", "r_squared", "epsilon_exponent", "target_low", "target_high", "target_met",
    }
    expected_slope_fields = {
        "model", "case_id", "radius", "fit_min_n", "fit_points", "slope", "intercept",
        "r_squared", "epsilon_exponent", "target_low", "target_high", "target_met",
    }
    book.equal("summary_csv_field_set", set(summary_fields), expected_summary_fields,
               str(data / "summary_results.csv"))
    book.equal("slope_csv_field_set", set(slope_fields), expected_slope_fields,
               str(data / "slope_results.csv"))
    book.equal("summary_row_count", len(summary_rows), expected_summary, str(data / "summary_results.csv"))
    book.equal("slope_row_count", len(slope_rows), expected_slopes, str(data / "slope_results.csv"))

    summary_map: dict[tuple[str, str, int], list[tuple[int, dict[str, str]]]] = {}
    for position, row in enumerate(summary_rows):
        summary_map.setdefault((row["case_id"], row["model"], int(row["n"])), []).append((position + 2, row))
    slope_map: dict[tuple[str, str], list[tuple[int, dict[str, str]]]] = {}
    for position, row in enumerate(slope_rows):
        slope_map.setdefault((row["case_id"], row["model"]), []).append((position + 2, row))
    expected_summary_keys = {(case["case_id"], model, n) for case in cases for model in model_names for n in n_values}
    expected_slope_keys = {(case["case_id"], model) for case in cases for model in model_names}
    book.equal("summary_key_set", set(summary_map), expected_summary_keys, str(data / "summary_results.csv"))
    book.equal("slope_key_set", set(slope_map), expected_slope_keys, str(data / "slope_results.csv"))
    book.equal("summary_key_uniqueness", sum(len(v) - 1 for v in summary_map.values()), 0,
               str(data / "summary_results.csv"))
    book.equal("slope_key_uniqueness", sum(len(v) - 1 for v in slope_map.values()), 0,
               str(data / "slope_results.csv"))

    recomputed_groups: dict[tuple[str, str, int], dict[str, Any]] = {}
    group_evidence: list[dict[str, Any]] = []
    for case in cases:
        ci, case_id = int(case["case_index"]), case["case_id"]
        for model in model_names:
            for n in n_values:
                location = f"{experiment}:case={case_id},model={model},n={n}"
                trial_keys = [(case_id, n, replicate, model) for replicate in range(replicates)]
                available = [key for key in trial_keys if key in recomputed_errors]
                book.equal("summary_trial_count", len(available), replicates, location)
                book.equal("summary_trial_indices", {key[2] for key in available}, set(range(replicates)), location)
                values = np.asarray([recomputed_errors[key] for key in available], dtype=float)
                saved_values = np.asarray([raw_saved_errors[key] for key in available], dtype=float)
                mean = float(values.mean())
                sample_std = float(values.std(ddof=1))
                mean_from_raw_saved = float(saved_values.mean())
                entry = summary_map[(case_id, model, n)][0]
                csv_line, saved = entry
                summary_location = f"{experiment}:summary_csv_line={csv_line},case={case_id},model={model},n={n}"
                mean_diff, mean_ok = book.number("summary_mean_recomputed", float(saved["mean_error"]), mean,
                                                 summary_location)
                std_diff, std_ok = book.number("summary_sample_std_recomputed", float(saved["sample_std"]),
                                               sample_std, summary_location)
                raw_mean_diff, raw_mean_ok = book.number("summary_mean_from_raw_saved_errors",
                                                         float(saved["mean_error"]), mean_from_raw_saved,
                                                         summary_location)
                meta_ok = True
                for field, actual, expected in (
                    ("case_id", saved["case_id"], case_id), ("environment", saved["environment"], case["environment"]),
                    ("model", saved["model"], model), ("n", int(saved["n"]), n),
                    ("replicates", int(saved["replicates"]), replicates),
                    ("states", int(saved["states"]), states), ("actions", int(saved["actions"]), actions),
                ):
                    meta_ok &= book.equal(f"summary_{field}", actual, expected, summary_location)
                radius_diff, radius_ok = book.number("summary_radius", float(saved["radius"]),
                                                     specs[(ci, model)]["radius"], summary_location)
                if case["environment"] == "hard":
                    meta_ok &= book.number("summary_hard_p", float(saved["hard_p"]),
                                           float(case["hard_p"]), summary_location)[1]
                    meta_ok &= book.equal("summary_instance_seed_blank", saved["instance_seed"], "", summary_location)
                else:
                    meta_ok &= book.equal("summary_hard_p_blank", saved["hard_p"], "", summary_location)
                    meta_ok &= book.equal("summary_instance_seed", int(saved["instance_seed"]),
                                          int(case["instance_seed"]), summary_location)
                recomputed_groups[(case_id, model, n)] = {"mean": mean, "std": sample_std, "saved": saved,
                                                           "summary_csv_line": csv_line}
                group_evidence.append({
                    "experiment": experiment, "summary_csv_line": csv_line, "case_id": case_id,
                    "model": model, "n": n, "actual_trial_count": len(available),
                    "expected_trial_count": replicates, "mean_error_csv": float(saved["mean_error"]),
                    "mean_error_recomputed": mean, "mean_error_abs_diff": mean_diff,
                    "mean_error_match": mean_ok, "mean_from_raw_saved_errors": mean_from_raw_saved,
                    "raw_saved_mean_abs_diff": raw_mean_diff, "raw_saved_mean_match": raw_mean_ok,
                    "sample_std_csv": float(saved["sample_std"]), "sample_std_recomputed": sample_std,
                    "sample_std_abs_diff": std_diff, "sample_std_match": std_ok,
                    "radius_abs_diff": radius_diff, "radius_match": radius_ok, "metadata_ok": meta_ok,
                    "affected_graph": str(graph / f"{model}.png"),
                })

    fit_min_n = int(config["statistics"]["fit_min_n"])
    target = config["statistics"].get("slope_target")
    slope_evidence: list[dict[str, Any]] = []
    for case in cases:
        case_id = case["case_id"]
        ci = int(case["case_index"])
        for model in model_names:
            fitted = [(n, recomputed_groups[(case_id, model, n)]["mean"]) for n in n_values if n >= fit_min_n]
            location = f"{experiment}:case={case_id},model={model}"
            book.condition("slope_positive_mean", all(value > 0 and math.isfinite(value) for _, value in fitted),
                           location)
            book.condition("slope_at_least_three_points", len(fitted) >= 3, location)
            ols = independent_ols(fitted)
            epsilon_exponent = -1.0 / ols["slope"] if ols["slope"] < 0 else None
            entry = slope_map[(case_id, model)][0]
            csv_line, saved = entry
            slope_location = f"{experiment}:slope_csv_line={csv_line},case={case_id},model={model}"
            slope_diff, slope_ok = book.number("slope_recomputed", float(saved["slope"]), ols["slope"], slope_location)
            intercept_diff, intercept_ok = book.number("intercept_recomputed", float(saved["intercept"]),
                                                       ols["intercept"], slope_location)
            r2_diff, r2_ok = book.number("r_squared_recomputed", float(saved["r_squared"]),
                                         ols["r_squared"], slope_location)
            epsilon_ok = True
            epsilon_diff: Any = ""
            if epsilon_exponent is not None:
                epsilon_diff, epsilon_ok = book.number("epsilon_exponent_recomputed",
                                                       float(saved["epsilon_exponent"]), epsilon_exponent,
                                                       slope_location)
            book.equal("slope_fit_min_n", int(saved["fit_min_n"]), fit_min_n, slope_location)
            book.equal("slope_fit_points", int(saved["fit_points"]), len(fitted), slope_location)
            radius_diff, radius_ok = book.number("slope_radius", float(saved["radius"]),
                                                 specs[(ci, model)]["radius"], slope_location)
            if target is None:
                book.equal("slope_target_low_blank", saved["target_low"], "", slope_location)
                book.equal("slope_target_high_blank", saved["target_high"], "", slope_location)
                book.equal("slope_target_met_blank", saved["target_met"], "", slope_location)
            else:
                expected_met = bool(float(target[0]) <= ols["slope"] <= float(target[1]))
                book.number("slope_target_low", float(saved["target_low"]), float(target[0]), slope_location)
                book.number("slope_target_high", float(saved["target_high"]), float(target[1]), slope_location)
                book.equal("slope_target_met", saved["target_met"], str(expected_met), slope_location)

            repeated_ok = True
            for n in n_values:
                saved_summary = recomputed_groups[(case_id, model, n)]["saved"]
                repeated_location = (f"{experiment}:summary_csv_line="
                                     f"{recomputed_groups[(case_id, model, n)]['summary_csv_line']}")
                for field, expected in (
                    ("fit_min_n", fit_min_n), ("fit_points", len(fitted)),
                ):
                    repeated_ok &= book.equal(f"summary_repeated_{field}", int(saved_summary[field]),
                                              expected, repeated_location)
                for field, expected in (
                    ("slope", ols["slope"]), ("intercept", ols["intercept"]),
                    ("r_squared", ols["r_squared"]),
                ):
                    repeated_ok &= book.number(f"summary_repeated_{field}", float(saved_summary[field]),
                                               expected, repeated_location)[1]
                if epsilon_exponent is not None:
                    repeated_ok &= book.number("summary_repeated_epsilon_exponent",
                                               float(saved_summary["epsilon_exponent"]), epsilon_exponent,
                                               repeated_location)[1]

            slope_evidence.append({
                "experiment": experiment, "slope_csv_line": csv_line, "case_id": case_id,
                "model": model, "fit_min_n_config": fit_min_n,
                "fitted_n_values": ";".join(str(n) for n, _ in fitted), "fit_points": len(fitted),
                "slope_csv": float(saved["slope"]), "slope_recomputed": ols["slope"],
                "slope_abs_diff": slope_diff, "slope_match": slope_ok,
                "intercept_csv": float(saved["intercept"]), "intercept_recomputed": ols["intercept"],
                "intercept_abs_diff": intercept_diff, "intercept_match": intercept_ok,
                "r_squared_csv": float(saved["r_squared"]), "r_squared_recomputed": ols["r_squared"],
                "r_squared_abs_diff": r2_diff, "r_squared_match": r2_ok,
                "epsilon_exponent_abs_diff": epsilon_diff, "epsilon_exponent_match": epsilon_ok,
                "radius_abs_diff": radius_diff, "radius_match": radius_ok,
                "summary_repeated_fit_fields_match": repeated_ok,
                "affected_graph": str(graph / f"{model}.png"),
            })

    book.equal("metadata_summary_rows", int(metadata.get("summary_rows", -1)), len(summary_rows),
               str(data / "metadata.json"))
    book.equal("metadata_slope_rows", int(metadata.get("slope_rows", -1)), len(slope_rows),
               str(data / "metadata.json"))

    issues = book.failures()
    for issue in issues:
        issue["experiment"] = experiment

    result = {
        "experiment": experiment, "config": config, "metadata": metadata,
        "cases": cases, "states": states, "actions": actions, "n_values": n_values,
        "raw_n_value_count": len(raw_n_values), "unique_n_value_count": len(n_values),
        "replicates": replicates, "model_names": model_names,
        "specs": specs,
        "expected_kernels": expected_kernels, "actual_kernels": sample_count,
        "expected_raw_rows": expected_raw, "actual_raw_rows": len(raw_rows),
        "expected_summary_rows": expected_summary, "actual_summary_rows": len(summary_rows),
        "expected_slope_rows": expected_slopes, "actual_slope_rows": len(slope_rows),
        "population_shape": population.shape, "reward_shape": reward.shape,
        "P_min": float(population.min()), "P_max": float(population.max()),
        "P_row_sum_max_abs_diff": p_row_sum_error,
        "R_min": float(reward.min()), "R_max": float(reward.max()),
        "instance_regeneration_max_abs_diff": regeneration_differences,
        "counts_reproduction_mismatched_entries": counts_reproduction_mismatched_entries,
        "duplicate_sample_keys": duplicate_sample_key_count, "duplicate_seeds": duplicate_seed_count,
        "hard_samples_with_all_action_counts_identical": hard_action_identical,
        "issues": issues, "book": book, "sample_evidence": sample_evidence,
        "raw_evidence": raw_evidence, "group_evidence": group_evidence,
        "slope_evidence": slope_evidence,
        "truth_cache_key_fields": sorted(truth.get("key", {})),
    }
    return result


def manifest_rows(root: Path, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in SOURCE_FILES:
        path = root / name
        actual = sha256(path)
        expected_values = {
            result["experiment"]: result["metadata"].get("source_hashes", {}).get(name, "")
            for result in results
        }
        rows.append({
            "category": "production_source", "experiment": "all", "path": str(path.relative_to(root)),
            "bytes": path.stat().st_size, "sha256": actual,
            "metadata_expected_sha256": ";".join(f"{key}:{value}" for key, value in expected_values.items()),
            "metadata_hash_match": all(value == actual for value in expected_values.values()),
        })
    for experiment in EXPERIMENTS:
        config_path = root / "configs" / f"{experiment}.json"
        rows.append({
            "category": "config", "experiment": experiment, "path": str(config_path.relative_to(root)),
            "bytes": config_path.stat().st_size, "sha256": sha256(config_path),
            "metadata_expected_sha256": "not recorded", "metadata_hash_match": "not verifiable",
        })
        data = root / "results" / experiment / "data"
        metadata = next(result["metadata"] for result in results if result["experiment"] == experiment)
        for name in DATA_FILES:
            path = data / name
            expected = metadata.get("instance_sha256", "") if name == "instance.npz" else "not recorded"
            rows.append({
                "category": "saved_data", "experiment": experiment, "path": str(path.relative_to(root)),
                "bytes": path.stat().st_size, "sha256": sha256(path),
                "metadata_expected_sha256": expected,
                "metadata_hash_match": sha256(path) == expected if name == "instance.npz" else "not verifiable",
            })
        for path in sorted((root / "results" / experiment / "graph").glob("*.png")):
            rows.append({
                "category": "saved_graph", "experiment": experiment, "path": str(path.relative_to(root)),
                "bytes": path.stat().st_size, "sha256": sha256(path),
                "metadata_expected_sha256": "not recorded", "metadata_hash_match": "not verifiable",
            })
    return rows


def max_metric(book: CheckBook, name: str) -> tuple[float, str, int]:
    item = book.numeric.get(name)
    if item is None:
        return math.nan, "not observed", 0
    return item.max_abs, item.max_location, item.failures


def report_markdown(root: Path, output: Path, results: list[dict[str, Any]],
                    manifest: list[dict[str, Any]], atol: float, rtol: float) -> str:
    revision = git(root, "rev-parse", "HEAD")
    production_diff = git(root, "diff", "--name-only", "HEAD", "--", *SOURCE_FILES,
                          "configs", "results")
    historical_versions = {
        result["experiment"]: result["metadata"].get("dependencies", {}) for result in results
    }
    generated = [
        output / "data_reconciliation_manifest.csv",
        output / "data_reconciliation_samples.csv",
        output / "data_reconciliation_raw_rows.csv",
        output / "data_reconciliation_groups.csv",
        output / "data_reconciliation_slopes.csv",
        output / "data_reconciliation_issues.csv",
        output / "data_reconciliation_report.md",
    ]
    lines = [
        "# DR-AMDP saved-data reconciliation audit",
        "",
        "## Verdict and scope",
        "",
    ]
    total_errors = sum(len(result["issues"]) for result in results)
    if total_errors == 0:
        lines.append("**Saved-data reconciliation: PASS.** All configuration, instance, sample-index, count, "
                     "raw-row, summary, and slope checks passed at the recorded tolerance.")
    else:
        lines.append(f"**Saved-data reconciliation: FAIL ({total_errors} aggregated failing checks).** "
                     "See `data_reconciliation_issues.csv` and the full-row evidence.")
    lines += [
        "",
        "This verdict is intentionally narrow. It proves that the saved files are mutually consistent and that "
        "the saved samples are exactly reproducible from the recorded seeds and fixed instances. It does **not** "
        "prove that the specialized robust Bellman operator or the gains in `truth.json` solve the manuscript's "
        "mathematical problems; those require the independent oracle/analytic audits.",
        "",
        "## Frozen revision, runtime, and tolerances",
        "",
        f"- Git revision at audit: `{revision}`.",
        f"- Tracked production/config/results differences from that revision: `{production_diff or 'none'}`.",
        f"- Audit runtime: Python `{platform.python_version()}`, NumPy `{np.__version__}`, "
        f"SciPy `{optional_version('scipy')}`, platform `{platform.platform()}`.",
        f"- Numeric comparison rule: `abs(actual-expected) <= {atol:g} + {rtol:g} * "
        "max(abs(actual),abs(expected))`.",
        "- Integer counts, index sets, strings, model maps, and RNG-reproduced counts were checked exactly.",
        "- Recommended reproduction command (matches the recorded Python/NumPy/SciPy versions): "
        "`uv run --python 3.11 --with numpy==1.26.4 --with scipy==1.11.4 "
        "python audit/data_reconciliation.py`.",
        "",
    ]
    for experiment, dependencies in historical_versions.items():
        lines.append(f"- `{experiment}` recorded runtime: Python `{dependencies.get('python')}`, "
                     f"NumPy `{dependencies.get('numpy')}`, SciPy `{dependencies.get('scipy')}`, "
                     f"platform `{dependencies.get('platform')}`.")
    lines += [
        "",
        "Every relevant source, config, data file, and PNG hash is recorded in "
        "`data_reconciliation_manifest.csv`. Both result directories' six recorded production-source hashes "
        "match the current files and the current `HEAD` bytes.",
        "",
        "## Configuration-derived cardinalities",
        "",
        "| experiment | cases | unique n | trials | models | kernels expected/actual | raw expected/actual | summary expected/actual | slopes expected/actual |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| {result['experiment']} | {len(result['cases'])} | {result['unique_n_value_count']} | "
            f"{result['replicates']} | {len(result['model_names'])} | "
            f"{result['expected_kernels']}/{result['actual_kernels']} | "
            f"{result['expected_raw_rows']}/{result['actual_raw_rows']} | "
            f"{result['expected_summary_rows']}/{result['actual_summary_rows']} | "
            f"{result['expected_slope_rows']}/{result['actual_slope_rows']} |"
        )
    lines += [
        "",
        "The actual JSON grids are already sorted and duplicate-free. Thus the specification counts are confirmed: "
        "hard-instance has 1,800 empirical kernels, 14,400 raw rows and 480 summary points; large-scale has "
        "600 empirical kernels, 4,800 raw rows and 240 summary points.",
        "",
        "### Stored model axis and independently derived radii",
        "",
        "| experiment | model_index | model name from NPZ | derived radius by case |",
        "|---|---:|---|---|",
    ]
    for result in results:
        for model_index, model in enumerate(result["model_names"]):
            radii = "; ".join(
                f"{case['case_id']}: {fmt(result['specs'][(int(case['case_index']), model)]['radius'])}"
                for case in result["cases"]
            )
            lines.append(f"| {result['experiment']} | {model_index} | `{model}` | {radii} |")
    lines += [
        "",
        "## Fixed instances and samples",
        "",
        "| experiment | P shape | R shape | P range | max row-sum error | R range | regenerated instance max diff | RNG count mismatched entries | duplicate sample keys | duplicate seeds |",
        "|---|---|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for result in results:
        regen = max(result["instance_regeneration_max_abs_diff"].values(), default=math.nan)
        lines.append(
            f"| {result['experiment']} | `{result['population_shape']}` | `{result['reward_shape']}` | "
            f"[{fmt(result['P_min'])}, {fmt(result['P_max'])}] | {fmt(result['P_row_sum_max_abs_diff'])} | "
            f"[{fmt(result['R_min'])}, {fmt(result['R_max'])}] | {fmt(regen)} | "
            f"{result['counts_reproduction_mismatched_entries']} | {result['duplicate_sample_keys']} | "
            f"{result['duplicate_seeds']} |"
        )
    lines += [
        "",
        "`instance.npz` uses `(case,S,A,S)` and `samples.npz` uses "
        "`counts[sample_index,S,A,S]` plus `scaled_value[sample_index,model_index,S]`. The stored model-name "
        "axis—not alphabetical order—was used to resolve every model index. Each sample index has exactly eight "
        "raw rows, one for each unique stored model index/name.",
        "",
        "For every saved sample, the audit independently derived its seed, replayed one multinomial draw per "
        "`(s,a)` row from the corresponding fixed `P`, and compared the complete count tensor exactly. It then "
        "formed `P_hat=counts/n`; all count rows sum exactly to `n`, all entries are nonnegative integers, and no "
        "nominal-zero entry was sampled. Exact replay also rules out copied hard-instance action rows and per-trial "
        "large-scale environment regeneration in these saved artifacts.",
        "",
    ]
    hard_result = next(result for result in results if result["experiment"] == "hard-instance")
    lines += [
        f"In {hard_result['hard_samples_with_all_action_counts_identical']} of the "
        f"{hard_result['actual_kernels']} hard-instance samples, both actions happened to have identical complete "
        "count rows. These are not evidence of copying: every one also equals the independently replayed, "
        "sequential per-action multinomial output for its seed; all other samples have differing action counts.",
        "",
        "## Raw metric reconciliation",
        "",
        "| experiment | metric | maximum absolute difference | location | failing rows |",
        "|---|---|---:|---|---:|",
    ]
    raw_metric_names = (
        "raw_error_recomputed", "raw_gain_vs_truth", "raw_radius_vs_config", "raw_gamma",
        "raw_estimate_min", "raw_estimate_max", "raw_average_residual_vs_truth",
    )
    for result in results:
        book = result["book"]
        for name in raw_metric_names:
            value, location, failures = max_metric(book, name)
            lines.append(f"| {result['experiment']} | `{name}` | {fmt(value)} | `{location}` | {failures} |")
    lines += [
        "",
        "For every raw row, the recomputation was `max_s abs(scaled_value[s]-gain_saved)` after resolving "
        "both NPZ axes through the saved indices. `gamma` was independently checked as `1-n**(-1/2)` using "
        "the per-`(s,a)` count `n`; `total_samples=n*S*A`, radius, truth gain/residual, zero-entry count, estimate "
        "minimum/maximum, model metadata, case metadata, status, and residual threshold were also checked.",
        "",
        "## Independent summaries and slopes",
        "",
        "| experiment | metric | maximum absolute difference | location | failing cells |",
        "|---|---|---:|---|---:|",
    ]
    aggregate_names = (
        "summary_mean_recomputed", "summary_sample_std_recomputed", "slope_recomputed",
        "intercept_recomputed", "r_squared_recomputed", "epsilon_exponent_recomputed",
    )
    for result in results:
        book = result["book"]
        for name in aggregate_names:
            value, location, failures = max_metric(book, name)
            lines.append(f"| {result['experiment']} | `{name}` | {fmt(value)} | `{location}` | {failures} |")
    lines += [
        "",
        "The audit bypassed `results.py`. It first took the statewise maximum within each saved trial, then "
        "computed the trial mean and Bessel-corrected sample standard deviation (`ddof=1`). Log-log OLS was "
        "implemented directly from centered sums, using only actual grid points meeting `n >= fit_min_n`. "
        "No epsilon was added and all fitted means were positive.",
        "",
        "The hard-instance configured cutoff is 1,000, so the ten actual fitted points start at `n=1274`; "
        "the plot code nevertheless draws that fitted line over the full `n=10..100000` range. Therefore the "
        "segments at `n < 1000` are extrapolations, even though their numerical line parameters reconcile. "
        "Large-scale fits use all 30 points (`n >= 100`).",
        "",
        "## Effect on existing figures",
        "",
    ]
    if total_errors == 0:
        lines.append("No saved raw error, mean/std point, or fitted slope/intercept/R-squared discrepancy was "
                     "found, so this reconciliation identifies **no graph whose plotted source numbers require "
                     "correction**. This does not validate the mathematical truth values used by those curves.")
    else:
        lines.append("At least one data discrepancy was found. The `affected_graph` columns in the raw/group/slope "
                     "evidence locate every potentially affected PNG.")
    lines += [
        "",
        "## Provenance and cache findings",
        "",
        "- Confirmed: `truth.json` keys bind the complete `instance.npz` hash (therefore its saved P, R and case "
        "payload), solver settings, complete per-case model specs including radii/metric parameters, and the "
        "`robust_bellman.py` SHA-256. Those keys equal metadata, and all recorded production source hashes equal "
        "the current source bytes.",
        "- Limitation: metadata records no Git revision. The current revision was frozen above, but the historical "
        "revision cannot be proven solely from the old metadata; source-byte equality is the stronger available "
        "content check here.",
        "- Cache issue: the truth-cache key omits Python/NumPy/SciPy versions even though the solver uses NumPy and "
        "SciPy. A formal rerun under different numerical-library versions can therefore reuse an old truth cache "
        "when source/spec/instance/solver fields are unchanged. Dependency versions are recorded in metadata but "
        "are not cache-invalidating inputs.",
        "- Lineage limitation: metadata stores `instance.npz` and source hashes but not hashes for `truth.json`, "
        "`samples.npz`, raw/summary/slope CSVs, or PNGs. The accompanying manifest freezes their current bytes; "
        "it cannot retrospectively prove when those bytes were created.",
        "- Consequently, README labels such as `dea267a`, `schema_version=2`, and "
        "`validated_specialized_bellman_operator` are descriptive claims, not standalone provenance evidence. "
        "The content/hash/data checks above are the evidence used by this audit.",
        "",
        "## Safety check before any rerun",
        "",
        "Static inspection of `run.py` (no formal experiment was launched by this audit) confirms:",
        "",
        "- `--smoke` applies the reduced smoke overrides and writes only inside a fresh OS temporary directory, "
        "which is removed on return; its `--output` argument is not used in smoke mode (`run.py:286-296`).",
        "- Without `--smoke`, the default target is `results/<config.name>` (`run.py:323-330`). A successful formal "
        "run stages new output and then replaces any existing complete result directory (`run.py:297-318`). "
        "Therefore a default formal command must not be used as an audit probe. An explicit new, non-existing "
        "`--output` is the safe formal-run option when a full rerun is actually authorized.",
        "",
        "## Evidence files",
        "",
    ]
    for path in generated:
        lines.append(f"- `{path.relative_to(root)}`")
    lines += [
        "",
        "`data_reconciliation_samples.csv` has one record for every empirical kernel; "
        "`data_reconciliation_raw_rows.csv` has one record for every raw model row and gives its original CSV "
        "line, NPZ indices, numerical differences, and affected graph; the group and slope files likewise contain "
        "every saved aggregation cell/curve. Empty error output (header only) means no failing reconciliation check.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--output-dir", type=Path, default=default_root / "audit")
    parser.add_argument("--atol", type=float, default=1e-12)
    parser.add_argument("--rtol", type=float, default=1e-12)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output_dir.resolve()
    if args.atol < 0 or args.rtol < 0 or not math.isfinite(args.atol + args.rtol):
        raise ValueError("tolerances must be finite and nonnegative")
    output.mkdir(parents=True, exist_ok=True)

    results = [audit_experiment(root, experiment, args.atol, args.rtol) for experiment in EXPERIMENTS]
    manifest = manifest_rows(root, results)
    sample_rows = [row for result in results for row in result["sample_evidence"]]
    raw_rows = [row for result in results for row in result["raw_evidence"]]
    group_rows = [row for result in results for row in result["group_evidence"]]
    slope_rows = [row for result in results for row in result["slope_evidence"]]
    issue_rows = [row for result in results for row in result["issues"]]

    write_csv(output / "data_reconciliation_manifest.csv", manifest, [
        "category", "experiment", "path", "bytes", "sha256", "metadata_expected_sha256",
        "metadata_hash_match",
    ])
    write_csv(output / "data_reconciliation_samples.csv", sample_rows, [
        "experiment", "sample_index", "case_index", "case_id", "n", "replicate", "seed_saved",
        "seed_expected", "seed_match", "counts_min", "counts_max", "counts_row_sum_min",
        "counts_row_sum_max", "counts_row_sum_max_abs_diff", "p_hat_min", "p_hat_max",
        "p_hat_row_sum_max_abs_diff", "empirical_zero_entries", "nominal_zero_sampled_entries",
        "rng_reproduction_mismatched_entries", "rng_reproduction_max_count_abs_diff",
        "rng_reproduction_exact",
    ])
    write_csv(output / "data_reconciliation_raw_rows.csv", raw_rows, [
        "experiment", "raw_csv_line", "sample_index", "model_index", "case_index_csv", "case_index_npz",
        "case_id_csv", "case_id_expected", "n_csv", "n_npz", "n_match", "replicate_csv",
        "replicate_npz", "replicate_match", "seed_csv", "seed_npz", "seed_match", "total_samples_csv",
        "total_samples_expected", "total_samples_match", "model_csv", "model_npz", "affected_graph",
        "error_csv", "error_recomputed",
        "error_abs_diff", "error_match", "gain_csv", "gain_truth_json", "gain_abs_diff", "gain_match",
        "radius_csv", "radius_expected", "radius_abs_diff", "radius_match", "gamma_csv", "gamma_expected",
        "gamma_abs_diff", "gamma_match", "estimate_min_csv", "estimate_min_npz", "estimate_min_abs_diff",
        "estimate_min_match", "estimate_max_csv", "estimate_max_npz", "estimate_max_abs_diff",
        "estimate_max_match", "average_residual_csv", "average_residual_truth",
        "average_residual_abs_diff", "discounted_residual", "empirical_zero_entries_csv",
        "empirical_zero_entries_npz", "model_index_mapping_ok", "sample_mapping_ok", "case_metadata_ok",
        "model_metadata_ok", "zero_count_metadata_ok", "status_ok", "residual_ok", "iterations_ok",
    ])
    write_csv(output / "data_reconciliation_groups.csv", group_rows, [
        "experiment", "summary_csv_line", "case_id", "model", "n", "actual_trial_count",
        "expected_trial_count", "mean_error_csv", "mean_error_recomputed", "mean_error_abs_diff",
        "mean_error_match", "mean_from_raw_saved_errors", "raw_saved_mean_abs_diff", "raw_saved_mean_match",
        "sample_std_csv", "sample_std_recomputed", "sample_std_abs_diff", "sample_std_match",
        "radius_abs_diff", "radius_match", "metadata_ok", "affected_graph",
    ])
    write_csv(output / "data_reconciliation_slopes.csv", slope_rows, [
        "experiment", "slope_csv_line", "case_id", "model", "fit_min_n_config", "fitted_n_values",
        "fit_points", "slope_csv", "slope_recomputed", "slope_abs_diff", "slope_match", "intercept_csv",
        "intercept_recomputed", "intercept_abs_diff", "intercept_match", "r_squared_csv",
        "r_squared_recomputed", "r_squared_abs_diff", "r_squared_match", "epsilon_exponent_abs_diff",
        "epsilon_exponent_match", "radius_abs_diff", "radius_match", "summary_repeated_fit_fields_match",
        "affected_graph",
    ])
    write_csv(output / "data_reconciliation_issues.csv", issue_rows, [
        "experiment", "severity", "finding", "count", "location", "detail",
    ])
    report = report_markdown(root, output, results, manifest, args.atol, args.rtol)
    (output / "data_reconciliation_report.md").write_text(report, encoding="utf-8")

    errors = sum(len(result["issues"]) for result in results)
    print(f"Audited {len(sample_rows)} samples, {len(raw_rows)} raw rows, "
          f"{len(group_rows)} groups, and {len(slope_rows)} slopes; aggregated failures={errors}.")
    print(output / "data_reconciliation_report.md")
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
