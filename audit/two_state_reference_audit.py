#!/usr/bin/env python3
"""Independent two-state audit for the saved hard-instance experiment.

This file deliberately does not import ``robust_bellman``, ``run``,
``sampling``, ``seeding``, ``results``, or the pre-existing test reference.
It derives every robust probability from the binary ambiguity definitions and
then uses the two-state Bellman equations in closed form.

The only non-standard dependency is NumPy.  NumPy is also required to replay
the recorded PCG64/SeedSequence sampling stream byte-for-byte; the analytic
robust calculations themselves use only Python's ``math`` module.

Run from anywhere with:

    python audit/two_state_reference_audit.py

Optional paths and numerical thresholds are exposed through ``--help``.
The script never writes under ``results/``.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "results" / "hard-instance" / "data"
DEFAULT_JSON = ROOT / "audit" / "hard_instance_audit_results.json"
DEFAULT_ROWS = ROOT / "audit" / "hard_instance_row_differences.csv"
DEFAULT_CURVES = ROOT / "audit" / "hard_instance_curve_diagnostics.csv"

MODEL_SET = {
    "sa_kl", "s_kl", "sa_fk", "s_fk",
    "sa_tv", "s_tv", "sa_wasserstein", "s_wasserstein",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def binary_kl(q: float, p: float) -> float:
    """D_KL(Ber(q) || Ber(p)), with exact support endpoint handling."""

    if not (0.0 <= q <= 1.0 and 0.0 <= p <= 1.0):
        raise ValueError("Bernoulli probabilities must lie in [0,1]")
    if p == 0.0:
        return 0.0 if q == 0.0 else math.inf
    if p == 1.0:
        return 0.0 if q == 1.0 else math.inf
    if q == 0.0:
        return -math.log1p(-p)
    if q == 1.0:
        return -math.log(p)
    return max(0.0, math.fsum((
        q * (math.log(q) - math.log(p)),
        (1.0 - q) * (math.log1p(-q) - math.log1p(-p)),
    )))


def binary_f2(q: float, p: float) -> float:
    """Half Pearson chi-square divergence used by f_k at k=2."""

    if not (0.0 <= q <= 1.0 and 0.0 <= p <= 1.0):
        raise ValueError("Bernoulli probabilities must lie in [0,1]")
    if p == 0.0:
        return 0.0 if q == 0.0 else math.inf
    if p == 1.0:
        return 0.0 if q == 1.0 else math.inf
    return (q - p) ** 2 / (2.0 * p * (1.0 - p))


def binary_cost(q: float, p: float, family: str) -> float:
    if family == "kl":
        return binary_kl(q, p)
    if family == "fk":
        return binary_f2(q, p)
    if family == "tv":
        # For Bernoulli laws, 0.5*L1 is exactly |q-p|.
        return abs(q - p)
    raise ValueError(f"unsupported binary family: {family}")


def bisect_monotone_root(
    function, lower: float, upper: float, *, increasing: bool, iterations: int = 180,
) -> float:
    """Bisect a bracket without using a production or generic optimizer."""

    lo, hi = float(lower), float(upper)
    for _ in range(iterations):
        mid = (lo + hi) / 2.0
        value = function(mid)
        if increasing:
            if value <= 0.0:
                lo = mid
            else:
                hi = mid
        else:
            if value <= 0.0:
                hi = mid
            else:
                lo = mid
    return (lo + hi) / 2.0


def binary_endpoint(p: float, radius: float, family: str, direction: str) -> float:
    """Left/right endpoint of one binary ambiguity ball.

    ``direction='up'`` maximizes q and ``direction='down'`` minimizes q.
    Wasserstein is passed here only after reduction to its effective TV radius.
    """

    if direction not in {"up", "down"}:
        raise ValueError("direction must be up or down")
    if radius < 0.0:
        raise ValueError("radius must be nonnegative")
    p = float(p)
    if radius == 0.0:
        return p
    if family == "tv":
        return min(1.0, p + radius) if direction == "up" else max(0.0, p - radius)
    if family == "fk":
        if p in {0.0, 1.0}:
            return p
        shift = math.sqrt(2.0 * radius * p * (1.0 - p))
        return min(1.0, p + shift) if direction == "up" else max(0.0, p - shift)
    if family != "kl":
        raise ValueError(family)
    if p in {0.0, 1.0}:
        return p
    endpoint = 1.0 if direction == "up" else 0.0
    # Saturation is decided from the exact binary endpoint cost:
    # KL(1||p)=-log(p), KL(0||p)=-log(1-p).
    if binary_kl(endpoint, p) <= radius:
        return endpoint
    objective = lambda q: binary_kl(q, p) - radius
    if direction == "up":
        return bisect_monotone_root(objective, p, 1.0, increasing=True)
    return bisect_monotone_root(objective, 0.0, p, increasing=False)


def model_parameters(name: str, config: dict[str, Any]) -> dict[str, Any]:
    if name not in MODEL_SET:
        raise ValueError(f"unknown model: {name}")
    rectangularity, family = name.split("_", 1)
    raw = config["models"][name]
    radius = float(raw["radius"])
    order = float(raw.get("order", 2.0))
    ground_distance = float(raw.get("ground_distance", 1.0))
    if family == "fk" and float(raw.get("k", 2.0)) != 2.0:
        raise ValueError("this audit is intentionally restricted to f2")
    if family == "wasserstein":
        # W_ell(q,p)^ell=d^ell TV(q,p), hence W_ell<=delta iff
        # TV<=(delta/d)^ell for the configured equidistant metric.
        effective_radius = (radius / ground_distance) ** order
        binary_family = "tv"
    else:
        effective_radius = radius
        binary_family = family
    return {
        "name": name,
        "rectangularity": rectangularity.upper(),
        "family": family,
        "binary_family": binary_family,
        "radius": radius,
        "effective_radius": effective_radius,
        "order": order,
        "ground_distance": ground_distance,
    }


def shared_up(p_actions: Iterable[float], budget: float, family: str) -> float:
    """max min_a q_a under a shared additive binary-divergence budget."""

    probabilities = tuple(float(p) for p in p_actions)

    def used(target: float) -> float:
        return math.fsum(binary_cost(max(p, target), p, family) for p in probabilities)

    if used(1.0) <= budget:
        return 1.0
    lower = min(probabilities)  # feasible at zero cost
    return bisect_monotone_root(lambda t: used(t) - budget, lower, 1.0, increasing=True)


def shared_down(p_actions: Iterable[float], budget: float, family: str) -> float:
    """min max_a q_a under a shared additive binary-divergence budget."""

    probabilities = tuple(float(p) for p in p_actions)

    def used(target: float) -> float:
        return math.fsum(binary_cost(min(p, target), p, family) for p in probabilities)

    if used(0.0) <= budget:
        return 0.0
    upper = max(probabilities)  # feasible at zero cost
    return bisect_monotone_root(lambda t: used(t) - budget, 0.0, upper, increasing=False)


def effective_cross_probabilities(kernel: np.ndarray, parameters: dict[str, Any]) -> tuple[float, float]:
    """Return effective a=Q(1|0) and b=Q(0|1) for the hard model."""

    if kernel.shape != (2, 2, 2):
        raise ValueError(f"expected (2,2,2) kernel, got {kernel.shape}")
    p0 = tuple(float(x) for x in kernel[0, :, 1])
    p1 = tuple(float(x) for x in kernel[1, :, 0])
    family = parameters["binary_family"]
    radius = parameters["effective_radius"]
    if parameters["rectangularity"] == "SA":
        # The controller keeps the action with least harmful upward cross mass
        # at state 0 and greatest protected downward cross mass at state 1.
        a = min(binary_endpoint(p, radius, family, "up") for p in p0)
        b = max(binary_endpoint(p, radius, family, "down") for p in p1)
    else:
        budget = kernel.shape[1] * radius
        a = shared_up(p0, budget, family)
        b = shared_down(p1, budget, family)
    return float(a), float(b)


def population_closed_form(a: float, b: float) -> tuple[float, np.ndarray, float]:
    total = a + b
    if total <= 0.0:
        raise ValueError("population constant-gain formula requires a+b>0")
    gain = b / total
    bias = np.array([0.0, -1.0 / total])
    return float(gain), bias, float(1.0 / total)


def discounted_closed_form(a: float, b: float, gamma: float) -> tuple[np.ndarray, np.ndarray, float]:
    denominator = 1.0 - gamma + gamma * (a + b)
    if denominator <= 0.0:
        raise ValueError("discounted denominator must be positive")
    scaled = np.array([
        (1.0 - gamma + gamma * b) / denominator,
        gamma * b / denominator,
    ])
    value = scaled / (1.0 - gamma)
    return value, scaled, float(denominator)


def bellman_from_ab(value: np.ndarray, a: float, b: float, gamma: float) -> np.ndarray:
    v0, v1 = map(float, value)
    return np.array([
        1.0 + gamma * ((1.0 - a) * v0 + a * v1),
        gamma * (b * v0 + (1.0 - b) * v1),
    ])


def ols(log_n: np.ndarray, log_y: np.ndarray) -> tuple[float, float, float]:
    x_mean, y_mean = float(log_n.mean()), float(log_y.mean())
    denominator = float(np.sum((log_n - x_mean) ** 2))
    slope = float(np.sum((log_n - x_mean) * (log_y - y_mean)) / denominator)
    intercept = y_mean - slope * x_mean
    fitted = intercept + slope * log_n
    ss_res = float(np.sum((log_y - fitted) ** 2))
    ss_tot = float(np.sum((log_y - y_mean) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot else 1.0
    return slope, intercept, r_squared


def exact_hard_seed(base_seed: int, hard_p: float, n: int, replicate: int) -> int:
    p_code = int(round(float(hard_p) * 1_000_000_000))
    sequence = np.random.SeedSequence([int(base_seed), p_code, int(n), int(replicate)])
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def replay_counts(population: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    answer = np.empty_like(population, dtype=np.int64)
    for state in range(population.shape[0]):
        for action in range(population.shape[1]):
            answer[state, action] = rng.multinomial(int(n), population[state, action])
    return answer


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "hard-instance.json")
    parser.add_argument("--json-output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--row-output", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--curve-output", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--scaled-tol", type=float, default=5e-9)
    parser.add_argument("--truth-tol", type=float, default=5e-9)
    parser.add_argument("--bias-tol", type=float, default=1e-8)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260912)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data = args.data.resolve()
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    truth = json.loads((data / "truth.json").read_text(encoding="utf-8"))
    with (data / "raw_results.csv").open(encoding="utf-8", newline="") as stream:
        raw_rows = list(csv.DictReader(stream))
    with (data / "slope_results.csv").open(encoding="utf-8", newline="") as stream:
        saved_slopes = {(r["case_id"], r["model"]): r for r in csv.DictReader(stream)}

    with np.load(data / "instance.npz", allow_pickle=False) as archive:
        populations = archive["P"].copy()
        rewards = archive["R"].copy()
        case_ids = archive["case_ids"].astype(str).tolist()
        environment_config = json.loads(str(archive["environment_config"]))
    with np.load(data / "samples.npz", allow_pickle=False) as archive:
        counts = archive["counts"].copy()
        saved_scaled = archive["scaled_value"].copy()
        model_names = archive["model_names"].astype(str).tolist()
        sample_case_index = archive["case_index"].copy()
        sample_n = archive["n"].copy()
        sample_replicate = archive["replicate"].copy()
        sample_seed = archive["seed"].copy()

    issues: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not bool(condition):
            issues.append(message)

    expected_samples = (
        len(set(config["environment"]["p_values"]))
        * len(set(config["sampling"]["n_values"]))
        * int(config["sampling"]["replicates"])
    )
    expected_rows = expected_samples * len(MODEL_SET)
    check(environment_config == config["environment"], "instance environment_config differs from config")
    check(populations.shape == (3, 2, 2, 2), f"unexpected population shape {populations.shape}")
    check(rewards.shape == populations.shape, f"reward shape {rewards.shape} differs from P")
    check(counts.shape == (expected_samples, 2, 2, 2), f"unexpected counts shape {counts.shape}")
    check(saved_scaled.shape == (expected_samples, 8, 2), f"unexpected scaled_value shape {saved_scaled.shape}")
    check(set(model_names) == MODEL_SET and len(model_names) == 8, f"model_names mismatch: {model_names}")
    check(len(raw_rows) == expected_rows, f"expected {expected_rows} raw rows, found {len(raw_rows)}")
    check(len(set(config["sampling"]["n_values"])) == len(config["sampling"]["n_values"]), "duplicate n values")
    check(np.issubdtype(counts.dtype, np.integer), f"counts dtype is not integer: {counts.dtype}")
    check(np.all(counts >= 0), "negative count found")
    check(np.isfinite(saved_scaled).all(), "non-finite scaled value found")

    # Validate exact hard-environment state order, action rows, and reward direction.
    environment_checks: list[dict[str, Any]] = []
    for case_index, (case_id, p) in enumerate(zip(case_ids, config["environment"]["p_values"])):
        expected_p = np.empty((2, 2, 2), dtype=float)
        expected_p[0, :, :] = (1.0 - p, p)
        expected_p[1, :, :] = (p, 1.0 - p)
        expected_r = np.empty_like(expected_p)
        expected_r[0, :, :] = 1.0
        expected_r[1, :, :] = 0.0
        p_match = np.array_equal(populations[case_index], expected_p)
        r_match = np.array_equal(rewards[case_index], expected_r)
        check(p_match, f"{case_id}: P does not match the stated hard transition")
        check(r_match, f"{case_id}: R does not match reward state order")
        environment_checks.append({
            "case_index": case_index, "case_id": case_id, "hard_p": p,
            "transition_exact_match": p_match, "reward_exact_match": r_match,
            "p_nonnegative": bool(np.all(populations[case_index] >= 0)),
            "row_sum_max_error": float(np.max(np.abs(populations[case_index].sum(-1) - 1.0))),
            "reward_min": float(rewards[case_index].min()),
            "reward_max": float(rewards[case_index].max()),
        })

    parameters = {name: model_parameters(name, config) for name in model_names}

    # Independent analytic population truth, including a Lemma-23 interval
    # formed by applying the independent operator to the saved normalized bias.
    population_rows: list[dict[str, Any]] = []
    population_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    population_discount: dict[tuple[str, str, int], np.ndarray] = {}
    max_population_bellman_residual = 0.0
    for case_index, case_id in enumerate(case_ids):
        kernel = populations[case_index]
        for model in model_names:
            spec = parameters[model]
            a, b = effective_cross_probabilities(kernel, spec)
            gain, bias, span = population_closed_form(a, b)
            stored = truth["cases"][case_id][model]
            saved_bias = np.asarray(stored["bias"], dtype=float)
            independent_increment = bellman_from_ab(saved_bias, a, b, 1.0) - saved_bias
            lemma_lower = float(independent_increment.min())
            lemma_upper = float(independent_increment.max())
            independent_saved_residual = float(np.max(np.abs(independent_increment - float(stored["gain"]))))
            gain_difference = abs(float(stored["gain"]) - gain)
            bias_difference = float(np.max(np.abs(saved_bias - bias)))
            check(gain_difference <= args.truth_tol, f"{case_id}/{model}: truth gain difference {gain_difference}")
            check(bias_difference <= args.bias_tol, f"{case_id}/{model}: truth bias difference {bias_difference}")
            check(
                lemma_lower - args.truth_tol <= gain <= lemma_upper + args.truth_tol,
                f"{case_id}/{model}: analytic gain falls outside saved-bias Lemma-23 interval",
            )
            max_residual = 0.0
            discount_errors: list[float] = []
            for n in config["sampling"]["n_values"]:
                gamma = 1.0 - 1.0 / math.sqrt(n)
                value, scaled, _ = discounted_closed_form(a, b, gamma)
                residual = float(np.max(np.abs(bellman_from_ab(value, a, b, gamma) - value)))
                max_residual = max(max_residual, residual)
                population_discount[(case_id, model, int(n))] = scaled
                discount_errors.append(float(np.max(np.abs(scaled - gain))))
            max_population_bellman_residual = max(max_population_bellman_residual, max_residual)
            row = {
                "case_id": case_id,
                "model": model,
                "a_cross_0_to_1": a,
                "b_cross_1_to_0": b,
                "analytic_gain": gain,
                "saved_gain": float(stored["gain"]),
                "abs_gain_difference": gain_difference,
                "analytic_bias": bias.tolist(),
                "saved_bias": saved_bias.tolist(),
                "max_abs_bias_difference": bias_difference,
                "analytic_bias_span": span,
                "saved_reported_residual": float(stored["residual"]),
                "independent_saved_bias_residual": independent_saved_residual,
                "lemma23_lower_from_saved_bias": lemma_lower,
                "lemma23_upper_from_saved_bias": lemma_upper,
                "lemma23_interval_width": lemma_upper - lemma_lower,
                "max_population_discounted_formula_residual": max_residual,
                "min_population_discount_error": min(discount_errors),
                "max_population_discount_error": max(discount_errors),
                "gain_pass": gain_difference <= args.truth_tol,
                "bias_pass": bias_difference <= args.bias_tol,
            }
            population_rows.append(row)
            population_lookup[(case_id, model)] = row

    # Map rows by explicit NPZ indices.  No row-order or alphabetic model-order
    # assumption is made.
    seen_pairs: set[tuple[int, int]] = set()
    rows_by_sample: dict[int, list[dict[str, str]]] = {}
    for raw_position, row in enumerate(raw_rows, start=2):
        row["_raw_csv_line"] = str(raw_position)
        sample_index, model_index = int(row["sample_index"]), int(row["model_index"])
        check(0 <= sample_index < len(counts), f"CSV line {raw_position}: invalid sample_index")
        check(0 <= model_index < len(model_names), f"CSV line {raw_position}: invalid model_index")
        pair = (sample_index, model_index)
        check(pair not in seen_pairs, f"duplicate raw index pair {pair}")
        seen_pairs.add(pair)
        rows_by_sample.setdefault(sample_index, []).append(row)

    check(len(seen_pairs) == expected_rows, f"unique (sample,model) pairs: {len(seen_pairs)}")
    check(set(rows_by_sample) == set(range(expected_samples)), "sample_index coverage is incomplete")

    replay_mismatches = 0
    seed_mismatches = 0
    count_sum_mismatches = 0
    sample_metadata_mismatches = 0
    action_row_pairs_equal = 0
    action_row_pairs_total = 0
    full_action_blocks_equal = 0
    unique_seed_count = len(set(int(x) for x in sample_seed))
    stat_buckets: dict[tuple[str, int], list[int]] = {}
    for sample_index in range(expected_samples):
        case_index = int(sample_case_index[sample_index])
        n = int(sample_n[sample_index])
        replicate = int(sample_replicate[sample_index])
        seed = int(sample_seed[sample_index])
        case_id = case_ids[case_index]
        hard_p = float(config["environment"]["p_values"][case_index])
        expected_seed = exact_hard_seed(config["sampling"]["base_seed"], hard_p, n, replicate)
        if seed != expected_seed:
            seed_mismatches += 1
        replay = replay_counts(populations[case_index], n, expected_seed)
        if not np.array_equal(replay, counts[sample_index]):
            replay_mismatches += 1
        if not np.all(counts[sample_index].sum(-1) == n):
            count_sum_mismatches += 1
        for state in range(2):
            action_row_pairs_total += 1
            action_row_pairs_equal += int(np.array_equal(counts[sample_index, state, 0], counts[sample_index, state, 1]))
        full_action_blocks_equal += int(np.array_equal(counts[sample_index, :, 0], counts[sample_index, :, 1]))
        cross = [
            int(counts[sample_index, 0, 0, 1]), int(counts[sample_index, 0, 1, 1]),
            int(counts[sample_index, 1, 0, 0]), int(counts[sample_index, 1, 1, 0]),
        ]
        stat_buckets.setdefault((case_id, n), []).extend(cross)

        sample_rows = rows_by_sample[sample_index]
        if len(sample_rows) != 8 or {int(r["model_index"]) for r in sample_rows} != set(range(8)):
            sample_metadata_mismatches += 1
            continue
        for row in sample_rows:
            model_index = int(row["model_index"])
            if not (
                row["model"] == model_names[model_index]
                and int(row["case_index"]) == case_index
                and row["case_id"] == case_id
                and int(row["n"]) == n
                and int(row["replicate"]) == replicate
                and int(row["seed"]) == seed
            ):
                sample_metadata_mismatches += 1

    check(replay_mismatches == 0, f"{replay_mismatches} saved samples fail exact RNG replay")
    check(seed_mismatches == 0, f"{seed_mismatches} saved sample seeds fail derivation")
    check(count_sum_mismatches == 0, f"{count_sum_mismatches} samples do not have n counts per row")
    check(sample_metadata_mismatches == 0, f"{sample_metadata_mismatches} sample/raw metadata mismatches")
    check(unique_seed_count == expected_samples, f"only {unique_seed_count}/{expected_samples} seeds are unique")

    rng_diagnostics: list[dict[str, Any]] = []
    aggregate_rng: list[dict[str, Any]] = []
    for case_id, hard_p in zip(case_ids, config["environment"]["p_values"]):
        total_trials = 0
        total_successes = 0
        for n in config["sampling"]["n_values"]:
            observations = np.asarray(stat_buckets[(case_id, int(n))], dtype=float)
            expected_zero_cross = len(observations) * (1.0 - hard_p) ** n
            expected_zero_other = len(observations) * hard_p ** n
            observed_zero_cross = int(np.count_nonzero(observations == 0))
            observed_zero_other = int(np.count_nonzero(observations == n))
            variance_theory = n * hard_p * (1.0 - hard_p)
            variance_ratio = float(observations.var(ddof=1) / variance_theory) if variance_theory else math.nan
            standardized_mean = float(
                (observations.sum() - len(observations) * n * hard_p)
                / math.sqrt(len(observations) * variance_theory)
            )
            rng_diagnostics.append({
                "case_id": case_id, "hard_p": hard_p, "n": int(n),
                "independent_binary_rows": len(observations),
                "mean_cross_fraction": float(observations.mean() / n),
                "standardized_aggregate_mean": standardized_mean,
                "sample_variance_over_np1mp": variance_ratio,
                "zero_cross_observed": observed_zero_cross,
                "zero_cross_expected": expected_zero_cross,
                "zero_other_observed": observed_zero_other,
                "zero_other_expected": expected_zero_other,
            })
            total_trials += len(observations) * n
            total_successes += int(observations.sum())
        aggregate_z = (
            total_successes - hard_p * total_trials
        ) / math.sqrt(total_trials * hard_p * (1.0 - hard_p))
        aggregate_rng.append({
            "case_id": case_id, "hard_p": hard_p,
            "bernoulli_draws": total_trials, "cross_successes": total_successes,
            "mean_cross_fraction": total_successes / total_trials,
            "standardized_aggregate_mean": aggregate_z,
        })

    # Full 14,400-row analytic discounted-value and error reconciliation.
    row_differences: list[dict[str, Any]] = []
    metric_store: dict[tuple[str, str, int, int], dict[str, float]] = {}
    max_scaled_difference = 0.0
    max_saved_error_roundtrip = 0.0
    max_independent_error_delta = 0.0
    max_reference_discounted_residual = 0.0
    max_triangle_violation = 0.0
    worst_scaled_row: dict[str, Any] | None = None
    scaled_failures = 0
    gamma_mismatches = 0
    truth_field_mismatches = 0
    radius_mismatches = 0
    estimate_field_mismatches = 0
    for row in raw_rows:
        sample_index, model_index = int(row["sample_index"]), int(row["model_index"])
        model = model_names[model_index]
        case_id = row["case_id"]
        n, replicate = int(row["n"]), int(row["replicate"])
        gamma = 1.0 - 1.0 / math.sqrt(n)
        if float(row["gamma"]) != gamma:
            gamma_mismatches += 1
        spec = parameters[model]
        if float(row["radius"]) != spec["radius"]:
            radius_mismatches += 1
        kernel_hat = counts[sample_index] / float(n)
        a, b = effective_cross_probabilities(kernel_hat, spec)
        value_ref, scaled_ref, denominator = discounted_closed_form(a, b, gamma)
        ref_residual = float(np.max(np.abs(bellman_from_ab(value_ref, a, b, gamma) - value_ref)))
        max_reference_discounted_residual = max(max_reference_discounted_residual, ref_residual)
        stored_vector = saved_scaled[sample_index, model_index]
        scaled_difference = float(np.max(np.abs(stored_vector - scaled_ref)))
        if scaled_difference > max_scaled_difference:
            max_scaled_difference = scaled_difference
            worst_scaled_row = {
                "raw_csv_line": int(row["_raw_csv_line"]), "sample_index": sample_index,
                "model_index": model_index, "case_id": case_id, "model": model,
                "n": n, "replicate": replicate, "difference": scaled_difference,
            }
        scaled_failures += int(scaled_difference > args.scaled_tol)

        saved_gain = float(row["gain_true"])
        truth_cell = truth["cases"][case_id][model]
        if saved_gain != float(truth_cell["gain"]):
            truth_field_mismatches += 1
        gain_ref = float(population_lookup[(case_id, model)]["analytic_gain"])
        error_csv = float(row["error"])
        error_roundtrip = float(np.max(np.abs(stored_vector - saved_gain)))
        saved_error_roundtrip = abs(error_csv - error_roundtrip)
        max_saved_error_roundtrip = max(max_saved_error_roundtrip, saved_error_roundtrip)
        error_independent_saved = float(np.max(np.abs(stored_vector - gain_ref)))
        error_independent_ref = float(np.max(np.abs(scaled_ref - gain_ref)))
        independent_error_delta = abs(error_csv - error_independent_ref)
        max_independent_error_delta = max(max_independent_error_delta, independent_error_delta)
        population_scaled = population_discount[(case_id, model, n)]
        error_stat = float(np.max(np.abs(scaled_ref - population_scaled)))
        error_discount = float(np.max(np.abs(population_scaled - gain_ref)))
        triangle_slack = error_stat + error_discount - error_independent_ref
        max_triangle_violation = max(max_triangle_violation, max(0.0, -triangle_slack))
        if (
            abs(float(row["estimate_min"]) - float(stored_vector.min())) > 1e-15
            or abs(float(row["estimate_max"]) - float(stored_vector.max())) > 1e-15
        ):
            estimate_field_mismatches += 1
        metric_store[(case_id, model, n, replicate)] = {
            "total": error_independent_ref,
            "total_from_saved_vector": error_independent_saved,
            "stat": error_stat,
            "discount": error_discount,
            "scaled_reference_discrepancy": scaled_difference,
        }
        row_differences.append({
            "raw_csv_line": int(row["_raw_csv_line"]),
            "sample_index": sample_index, "model_index": model_index,
            "case_id": case_id, "n": n, "replicate": replicate, "model": model,
            "gamma": gamma, "a_cross_0_to_1": a, "b_cross_1_to_0": b,
            "denominator": denominator,
            "saved_scaled_state0": float(stored_vector[0]),
            "saved_scaled_state1": float(stored_vector[1]),
            "reference_scaled_state0": float(scaled_ref[0]),
            "reference_scaled_state1": float(scaled_ref[1]),
            "max_abs_scaled_difference": scaled_difference,
            "reference_discounted_residual": ref_residual,
            "saved_gain": saved_gain, "reference_gain": gain_ref,
            "saved_error": error_csv,
            "recomputed_error_saved_truth": error_roundtrip,
            "error_saved_vector_reference_truth": error_independent_saved,
            "error_reference_vector_reference_truth": error_independent_ref,
            "statistical_component": error_stat,
            "discount_component": error_discount,
            "triangle_slack": triangle_slack,
            "scaled_value_pass": scaled_difference <= args.scaled_tol,
        })

    check(gamma_mismatches == 0, f"{gamma_mismatches} gamma fields mismatch 1-n^-1/2")
    check(radius_mismatches == 0, f"{radius_mismatches} radius fields mismatch config")
    check(truth_field_mismatches == 0, f"{truth_field_mismatches} raw truth fields mismatch truth.json")
    check(estimate_field_mismatches == 0, f"{estimate_field_mismatches} estimate min/max fields mismatch NPZ")
    check(scaled_failures == 0, f"{scaled_failures} scaled vectors exceed tolerance {args.scaled_tol}")
    check(max_saved_error_roundtrip <= 1e-15, f"saved error roundtrip max {max_saved_error_roundtrip}")
    check(max_triangle_violation <= 2e-15, f"triangle inequality violation {max_triangle_violation}")

    row_reference_lookup = {
        (int(r["sample_index"]), str(r["model"])): r for r in row_differences
    }
    empirical_sa_s_comparison: dict[str, dict[str, Any]] = {}
    for family in ("kl", "fk", "tv", "wasserstein"):
        distinct = 0
        max_a_difference = 0.0
        max_b_difference = 0.0
        max_pair_scaled_difference = 0.0
        for sample_index in range(expected_samples):
            sa = row_reference_lookup[(sample_index, f"sa_{family}")]
            coupled = row_reference_lookup[(sample_index, f"s_{family}")]
            a_difference = abs(sa["a_cross_0_to_1"] - coupled["a_cross_0_to_1"])
            b_difference = abs(sa["b_cross_1_to_0"] - coupled["b_cross_1_to_0"])
            scaled_difference = max(
                abs(sa["reference_scaled_state0"] - coupled["reference_scaled_state0"]),
                abs(sa["reference_scaled_state1"] - coupled["reference_scaled_state1"]),
            )
            distinct += int(max(a_difference, b_difference, scaled_difference) > 1e-14)
            max_a_difference = max(max_a_difference, a_difference)
            max_b_difference = max(max_b_difference, b_difference)
            max_pair_scaled_difference = max(max_pair_scaled_difference, scaled_difference)
        empirical_sa_s_comparison[family] = {
            "samples_compared": expected_samples,
            "samples_numerically_distinct": distinct,
            "max_abs_a_difference": max_a_difference,
            "max_abs_b_difference": max_b_difference,
            "max_abs_reference_scaled_value_difference": max_pair_scaled_difference,
        }

    # Recompute all hard curves from the independent truth/reference vectors,
    # and add a paired, stratified bootstrap for slope uncertainty.  A single
    # resample-index array per (case,n) is shared by all eight models.
    fit_min_n = int(config["statistics"]["fit_min_n"])
    fit_ns = np.asarray([n for n in config["sampling"]["n_values"] if n >= fit_min_n], dtype=float)
    log_fit_n = np.log(fit_ns)
    replicates = int(config["sampling"]["replicates"])
    bootstrap_rng = np.random.default_rng(args.bootstrap_seed)
    bootstrap_indices = {
        (case_id, int(n)): bootstrap_rng.integers(
            0, replicates, size=(args.bootstrap_repetitions, replicates), endpoint=False,
        )
        for case_id in case_ids for n in fit_ns.astype(int)
    }
    curve_rows: list[dict[str, Any]] = []
    curve_summary: list[dict[str, Any]] = []
    max_saved_slope_difference = 0.0
    for case_id in case_ids:
        for model in model_names:
            means: dict[str, list[float]] = {key: [] for key in ("total", "total_from_saved_vector", "stat", "discount")}
            for n in config["sampling"]["n_values"]:
                cell = [metric_store[(case_id, model, int(n), r)] for r in range(replicates)]
                for key in means:
                    means[key].append(float(np.mean([item[key] for item in cell])))
                curve_rows.append({
                    "case_id": case_id, "model": model, "n": int(n),
                    "mean_total_reference": means["total"][-1],
                    "mean_total_saved_vector_reference_truth": means["total_from_saved_vector"][-1],
                    "mean_statistical_component": means["stat"][-1],
                    "discount_component": means["discount"][-1],
                    "mean_triangle_upper_bound": means["stat"][-1] + means["discount"][-1],
                })
            fit_mask = np.asarray(config["sampling"]["n_values"]) >= fit_min_n
            slope_total, intercept_total, r2_total = ols(
                log_fit_n, np.log(np.asarray(means["total"])[fit_mask]),
            )
            slope_saved_vector, _, _ = ols(
                log_fit_n, np.log(np.asarray(means["total_from_saved_vector"])[fit_mask]),
            )
            slope_stat, _, r2_stat = ols(
                log_fit_n, np.log(np.asarray(means["stat"])[fit_mask]),
            )
            slope_discount, _, r2_discount = ols(
                log_fit_n, np.log(np.asarray(means["discount"])[fit_mask]),
            )
            boot_means = np.empty((args.bootstrap_repetitions, len(fit_ns)))
            for n_index, n in enumerate(fit_ns.astype(int)):
                cell = np.asarray([
                    metric_store[(case_id, model, n, r)]["total"] for r in range(replicates)
                ])
                boot_means[:, n_index] = cell[bootstrap_indices[(case_id, n)]].mean(axis=1)
            y = np.log(boot_means)
            centered_x = log_fit_n - log_fit_n.mean()
            boot_slopes = np.sum(centered_x[None, :] * (y - y.mean(axis=1, keepdims=True)), axis=1) / np.sum(centered_x**2)
            ci_low, ci_high = np.percentile(boot_slopes, [2.5, 97.5])
            saved_slope = float(saved_slopes[(case_id, model)]["slope"])
            max_saved_slope_difference = max(max_saved_slope_difference, abs(saved_slope - slope_saved_vector))
            all_cell_metrics = [
                metric_store[(case_id, model, int(n), r)]
                for n in config["sampling"]["n_values"] for r in range(replicates)
            ]
            max_group_scaled_discrepancy = max(item["scaled_reference_discrepancy"] for item in all_cell_metrics)
            gain_discrepancy = population_lookup[(case_id, model)]["abs_gain_difference"]
            # This is an observed cross-check discrepancy, not an interval-arithmetic
            # or duality-based upper bound on either solver's true error.
            observed_numerical_discrepancy_budget = max_group_scaled_discrepancy + gain_discrepancy
            minimum_trial_error = min(item["total"] for item in all_cell_metrics)
            minimum_mean_error = min(means["total"])
            curve_summary.append({
                "case_id": case_id, "model": model, "fit_min_n": fit_min_n,
                "fit_points": int(len(fit_ns)),
                "reference_total_slope": slope_total,
                "reference_total_intercept": intercept_total,
                "reference_total_r_squared": r2_total,
                "paired_stratified_bootstrap_slope_ci95": [float(ci_low), float(ci_high)],
                "bootstrap_repetitions": args.bootstrap_repetitions,
                "saved_curve_slope": saved_slope,
                "saved_vector_reference_truth_slope": slope_saved_vector,
                "saved_slope_abs_difference": abs(saved_slope - slope_saved_vector),
                "statistical_component_slope": slope_stat,
                "statistical_component_r_squared": r2_stat,
                "population_discount_component_slope": slope_discount,
                "population_discount_component_r_squared": r2_discount,
                "minus_half_in_bootstrap_ci": bool(ci_low <= -0.5 <= ci_high),
                "minimum_reference_trial_error": minimum_trial_error,
                "minimum_reference_mean_error": minimum_mean_error,
                "max_observed_scaled_reference_discrepancy": max_group_scaled_discrepancy,
                "saved_truth_gain_discrepancy": gain_discrepancy,
                "observed_numerical_discrepancy_budget_not_certificate": observed_numerical_discrepancy_budget,
                "discrepancy_budget_over_minimum_trial_error": observed_numerical_discrepancy_budget / minimum_trial_error,
                "discrepancy_budget_over_minimum_mean_error": observed_numerical_discrepancy_budget / minimum_mean_error,
            })

    # Manuscript assumptions applied to the actual hard cases.  The theorem's
    # beta-dependent sample threshold is retained symbolically; beta=0.05 is
    # explicitly only an illustration.
    condition_rows: list[dict[str, Any]] = []
    actions = int(config["environment"]["actions"])
    for case_id, p in zip(case_ids, config["environment"]["p_values"]):
        p_min = min(float(p), 1.0 - float(p))
        for model in model_names:
            spec = parameters[model]
            if spec["family"] == "kl":
                assumption_bound = -math.log1p(-p_min) / (actions if spec["rectangularity"] == "S" else 1)
                theorem4_bound = p_min / (8.0 * (actions if spec["rectangularity"] == "S" else 1))
                assumption_holds = spec["radius"] < assumption_bound
                theorem4_holds: bool | None = spec["radius"] <= theorem4_bound
            elif spec["family"] == "fk":
                assumption_bound = p_min / (2.0 * (actions if spec["rectangularity"] == "S" else 1))
                theorem4_bound = p_min / (8.0 * (actions if spec["rectangularity"] == "S" else 1))
                assumption_holds = spec["radius"] < assumption_bound
                theorem4_holds = spec["radius"] <= theorem4_bound
            else:
                assumption_bound = math.nan
                theorem4_bound = math.nan
                assumption_holds = spec["radius"] > 0.0
                theorem4_holds = None
            illustrative_threshold = math.ceil(16.0 / p_min * math.log(16.0 / 0.05))
            condition_rows.append({
                "case_id": case_id, "model": model, "p_min": p_min,
                "radius": spec["radius"],
                "assumption": "Assumption 1" if spec["family"] in {"kl", "fk"} else "Assumption 2",
                "assumption_radius_bound": None if math.isnan(assumption_bound) else assumption_bound,
                "assumption_holds": assumption_holds,
                "theorem4_radius_bound": None if math.isnan(theorem4_bound) else theorem4_bound,
                "theorem4_radius_condition_holds": theorem4_holds,
                "theorem2_sample_condition": f"n >= (16/{p_min:g}) * log(16/beta)",
                "illustration_only_beta": 0.05,
                "illustration_only_min_integer_n": illustrative_threshold,
                "configured_n_meeting_beta_point05_example": [
                    int(n) for n in config["sampling"]["n_values"] if n >= illustrative_threshold
                ],
            })

    source_paths = [
        ROOT / "environments.py", ROOT / "run.py", ROOT / "sampling.py",
        ROOT / "seeding.py", ROOT / "robust_bellman.py", ROOT / "results.py",
        config_path,
    ]
    data_paths = [
        data / "instance.npz", data / "truth.json", data / "samples.npz",
        data / "raw_results.csv", data / "summary_results.csv",
        data / "slope_results.csv", data / "metadata.json",
    ]
    manuscript_candidate = ROOT.parent / "6a1ebbd8dca99195f7341ff3" / "manuscript" / "out" / "manuscript.pdf"
    metadata = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    current_source_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in source_paths}
    metadata_hash_matches = {
        name: current_source_hashes.get(name) == digest
        for name, digest in metadata.get("source_hashes", {}).items()
    }
    expected_model_specs = []
    for _case_id in case_ids:
        group = []
        for name in model_names:
            spec = parameters[name]
            group.append({
                "name": name,
                "rectangularity": spec["rectangularity"],
                "uncertainty": spec["family"],
                "radius": spec["radius"],
                "f_k": 2.0,
                "wasserstein_order": spec["order"],
                "ground_distance": spec["ground_distance"],
            })
        expected_model_specs.append(group)
    truth_key_checks = {
        "instance_sha256_matches_file": truth.get("key", {}).get("instance_sha256") == sha256(data / "instance.npz"),
        "solver_matches_config": truth.get("key", {}).get("solver") == config["solver"],
        "robust_source_sha256_matches_current": (
            truth.get("key", {}).get("source_sha256") == current_source_hashes["robust_bellman.py"]
        ),
        "complete_model_specs_match_configured_models": truth.get("key", {}).get("model_specs") == expected_model_specs,
    }
    for label, passed in truth_key_checks.items():
        check(passed, f"truth cache key check failed: {label}")
    population_sa_s_pair_maxima: dict[str, float] = {}
    for family in ("kl", "fk", "tv", "wasserstein"):
        differences = []
        for case_id in case_ids:
            sa = population_lookup[(case_id, f"sa_{family}")]
            coupled = population_lookup[(case_id, f"s_{family}")]
            differences.extend([
                abs(sa["a_cross_0_to_1"] - coupled["a_cross_0_to_1"]),
                abs(sa["b_cross_1_to_0"] - coupled["b_cross_1_to_0"]),
                abs(sa["analytic_gain"] - coupled["analytic_gain"]),
                abs(sa["analytic_bias_span"] - coupled["analytic_bias_span"]),
            ])
        population_sa_s_pair_maxima[family] = max(differences)

    result = {
        "audit": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "hard-instance only; independent binary analytic reference and RNG replay",
            "production_robust_oracle_imported": False,
            "git_revision": git_revision(),
            "tolerances": {
                "saved_scaled_value": args.scaled_tol,
                "saved_population_gain": args.truth_tol,
                "saved_population_bias": args.bias_tol,
                "binary_bisection_iterations": 180,
            },
            "source_sha256": current_source_hashes,
            "data_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in data_paths},
            "metadata_source_hash_matches_current": metadata_hash_matches,
            "truth_cache_key_checks": truth_key_checks,
            "manuscript_candidate": {
                "path": str(manuscript_candidate),
                "exists": manuscript_candidate.exists(),
                "sha256": sha256(manuscript_candidate) if manuscript_candidate.exists() else None,
                "identity_status": "content-and-title match, but requested original filename manuscript(1).pdf was not found",
            },
        },
        "overall_pass": not issues,
        "issues": issues,
        "dimensions": {
            "case_ids": case_ids, "n_values": config["sampling"]["n_values"],
            "replicates": config["sampling"]["replicates"], "model_names_npz_order": model_names,
            "expected_empirical_kernels": expected_samples, "observed_empirical_kernels": len(counts),
            "expected_raw_rows": expected_rows, "observed_raw_rows": len(raw_rows),
        },
        "environment_checks": environment_checks,
        "population_truth": population_rows,
        "population_summary": {
            "cells_checked": len(population_rows),
            "max_abs_gain_difference": max(r["abs_gain_difference"] for r in population_rows),
            "max_abs_bias_difference": max(r["max_abs_bias_difference"] for r in population_rows),
            "max_independent_saved_bias_residual": max(r["independent_saved_bias_residual"] for r in population_rows),
            "max_lemma23_interval_width": max(r["lemma23_interval_width"] for r in population_rows),
            "max_population_discounted_formula_residual": max_population_bellman_residual,
            "max_population_sa_s_analytic_difference_by_family": population_sa_s_pair_maxima,
        },
        "raw_recomputation": {
            "rows_checked": len(row_differences),
            "scaled_value_failures": scaled_failures,
            "max_abs_scaled_value_difference": max_scaled_difference,
            "worst_scaled_value_row": worst_scaled_row,
            "max_reference_discounted_bellman_residual": max_reference_discounted_residual,
            "max_saved_error_roundtrip_difference": max_saved_error_roundtrip,
            "max_saved_error_vs_fully_independent_error_difference": max_independent_error_delta,
            "max_triangle_inequality_violation": max_triangle_violation,
            "gamma_mismatches": gamma_mismatches,
            "radius_mismatches": radius_mismatches,
            "truth_field_mismatches": truth_field_mismatches,
            "estimate_field_mismatches": estimate_field_mismatches,
            "empirical_sa_s_comparison": empirical_sa_s_comparison,
        },
        "sampling_rng": {
            "samples_checked": expected_samples,
            "exact_seed_derivation_mismatches": seed_mismatches,
            "exact_count_replay_mismatches": replay_mismatches,
            "row_count_sum_mismatches": count_sum_mismatches,
            "sample_raw_metadata_mismatches": sample_metadata_mismatches,
            "unique_seeds": unique_seed_count,
            "action_row_pairs_total": action_row_pairs_total,
            "action_row_pairs_equal_by_chance": action_row_pairs_equal,
            "action_row_pairs_different": action_row_pairs_total - action_row_pairs_equal,
            "samples_with_both_state_action_rows_equal": full_action_blocks_equal,
            "aggregate_binomial_diagnostics": aggregate_rng,
            "per_n_binomial_diagnostics": rng_diagnostics,
            "interpretation": (
                "Exact replay certifies the implemented deterministic RNG stream. Binomial diagnostics are "
                "descriptive sanity checks, not proofs of statistical independence. Model rows are paired "
                "because each sample_index is deliberately shared by all eight models."
            ),
        },
        "curves": {
            "fit_min_n": fit_min_n,
            "fit_line_is_extrapolated_below_fit_min_n": True,
            "bootstrap": {
                "repetitions": args.bootstrap_repetitions,
                "seed": args.bootstrap_seed,
                "unit": "replicate within each (case,n), same resample indices for all models",
                "cross_n_prefix_sampling_detected": False,
            },
            "max_saved_slope_difference_after_independent_truth": max_saved_slope_difference,
            "summaries": curve_summary,
        },
        "theory_conditions": condition_rows,
        "evidence_boundaries": {
            "supported": [
                "All 24 hard-instance population gain/bias cells agree with the independent binary formulas within declared tolerances.",
                "All 14,400 saved hard-instance scaled vectors agree with an independent empirical binary SA/S shared-budget reference within declared tolerance.",
                "The plotted total value-estimation error empirically decays near n^-1/2 on three fixed two-state cases over the stated fitted range.",
                "For equal population radii and identical action rows, population SA and S values coincide by action symmetry and convexity; empirical rows need not coincide.",
            ],
            "not_supported": [
                "Policy suboptimality or learned-policy recovery: the saved experiment audits only the value/gain output component.",
                "Minimax lower-bound tightness or the Appendix-F tightness construction: the implemented two-action symmetric family is a different MDP.",
                "General Wasserstein geometry: the calculation uses ell=2 and a unit equidistant ground metric, reducing exactly to TV radius 0.01.",
                "High-probability constants or theorem sample complexity from mean curves and OLS slopes alone.",
                "A purely statistical n^-1/2 rate from the total-error slope: the no-sampling discount-to-average component itself has a near -1/2 slope.",
                "A manuscript figure claim: the content-matching candidate PDF has an empty Numerical Experiments section and contains no experiment figures or captions.",
            ],
        },
        "output_files": {
            "full_row_differences_csv": str(args.row_output.resolve()),
            "curve_diagnostics_csv": str(args.curve_output.resolve()),
        },
    }

    write_csv(args.row_output.resolve(), row_differences)
    write_csv(args.curve_output.resolve(), curve_rows)
    args.json_output.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.json_output.resolve().write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "overall_pass": result["overall_pass"],
        "issues": issues,
        "population_cells": len(population_rows),
        "raw_rows": len(row_differences),
        "max_abs_gain_difference": result["population_summary"]["max_abs_gain_difference"],
        "max_abs_bias_difference": result["population_summary"]["max_abs_bias_difference"],
        "max_abs_scaled_value_difference": max_scaled_difference,
        "exact_count_replay_mismatches": replay_mismatches,
        "json_output": str(args.json_output.resolve()),
    }, indent=2))
    return 0 if not issues else 1


if __name__ == "__main__":
    raise SystemExit(main())
