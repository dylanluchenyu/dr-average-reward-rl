#!/usr/bin/env python3
"""Theory-condition, no-sampling, error-decomposition, and bootstrap audit.

The no-sampling calculations deliberately call the frozen production outer
solver: they are diagnostics, not an independent oracle certificate.  The
hard-instance independent reference and local primal programs live in separate
audit scripts.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import numpy as np


AUDIT_DIR = Path(__file__).resolve().parent
ROOT = AUDIT_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robust_bellman import make_spec, solve_robust_discounted_value  # noqa: E402


MODEL_ORDER = tuple(
    f"{rect}_{family}"
    for rect in ("sa", "s")
    for family in ("kl", "fk", "tv", "wasserstein")
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def spec_from_dict(item: dict):
    return make_spec(
        item["name"], item["radius"], k=item["f_k"],
        order=item["wasserstein_order"],
        ground_distance=item["ground_distance"],
    )


def ols(log_n: np.ndarray, log_y: np.ndarray) -> tuple[float, float, float]:
    x_centered = log_n - log_n.mean()
    slope = float(np.dot(x_centered, log_y) / np.dot(x_centered, x_centered))
    intercept = float(log_y.mean() - slope * log_n.mean())
    residual = log_y - (intercept + slope * log_n)
    total = log_y - log_y.mean()
    r_squared = 1.0 - float(np.dot(residual, residual) / np.dot(total, total))
    return slope, intercept, r_squared


def theory_rows(experiment: str, config: dict, metadata: dict, population: np.ndarray) -> list[dict]:
    rows = []
    n_values = config["sampling"]["n_values"]
    states = config["environment"]["states"]
    actions = config["environment"]["actions"]
    log_factor = 2 * states * states * actions
    for case_index, case in enumerate(metadata["cases"]):
        p = population[case_index]
        p_min = float(p[p > 0].min())
        threshold_beta_to_one = 16 / p_min * math.log(log_factor)
        threshold_beta_005 = 16 / p_min * math.log(log_factor / 0.05)
        for item in metadata["model_specs"][case_index]:
            spec = spec_from_dict(item)
            delta = spec.radius
            if spec.uncertainty == "kl":
                assumption_bound = -math.log1p(-p_min) / (actions if spec.rectangularity == "S" else 1)
                theorem4_bound = p_min / (8 * (actions if spec.rectangularity == "S" else 1))
                assumption = delta < assumption_bound
                theorem4 = delta <= theorem4_bound
                theorem3 = None
            elif spec.uncertainty == "fk":
                assumption_bound = p_min / (spec.f_k * (actions if spec.rectangularity == "S" else 1))
                theorem4_bound = p_min / (
                    max(8, 4 * spec.f_k) * (actions if spec.rectangularity == "S" else 1)
                )
                assumption = delta < assumption_bound
                theorem4 = delta <= theorem4_bound
                theorem3 = None
            elif spec.uncertainty == "tv":
                assumption_bound = None
                theorem4_bound = None
                assumption = delta > 0
                theorem4 = None
                theorem3 = 0 < delta <= 1
            else:
                assumption_bound = None
                theorem4_bound = None
                assumption = delta > 0
                theorem4 = None
                theorem3 = 0 < delta <= spec.ground_distance
            rows.append({
                "experiment": experiment,
                "case_index": case_index,
                "case_id": case["case_id"],
                "model": spec.name,
                "p_min": p_min,
                "radius": delta,
                "basic_assumption": "pass" if assumption else "fail",
                "basic_radius_bound": "" if assumption_bound is None else assumption_bound,
                "theorem4_radius": "not_applicable" if theorem4 is None else ("pass" if theorem4 else "fail"),
                "theorem4_radius_bound": "" if theorem4_bound is None else theorem4_bound,
                "theorem3_radius_range": "not_applicable" if theorem3 is None else ("pass" if theorem3 else "fail"),
                "sample_threshold_expression": f"(16/{p_min:.17g})*log({log_factor}/beta)",
                "threshold_infimum_beta_in_0_1": threshold_beta_to_one,
                "threshold_beta_0_05_example": threshold_beta_005,
                "n_count": len(n_values),
                "n_max": max(n_values),
                "n_meeting_infimum_threshold": sum(n >= threshold_beta_to_one for n in n_values),
                "n_meeting_beta_0_05_example": sum(n >= threshold_beta_005 for n in n_values),
            })
    return rows


def no_sampling_and_decomposition(
    experiment: str,
    config: dict,
    metadata: dict,
    population: np.ndarray,
    reward: np.ndarray,
    truth: dict,
    raw: list[dict[str, str]],
    scaled_value: np.ndarray,
) -> tuple[list[dict], list[dict], dict]:
    controls: list[dict] = []
    control_values: dict[tuple[int, str, int], np.ndarray] = {}
    solver = config["solver"]
    for case_index, case in enumerate(metadata["cases"]):
        case_id = case["case_id"]
        specs = {item["name"]: spec_from_dict(item) for item in metadata["model_specs"][case_index]}
        for model in MODEL_ORDER:
            spec = specs[model]
            gain = float(truth[case_id][model]["gain"])
            curve = []
            for n in config["sampling"]["n_values"]:
                gamma = float(1 - n ** -0.5)
                solution = solve_robust_discounted_value(
                    population[case_index], reward[case_index], gamma, spec, **solver,
                )
                if not solution.converged:
                    raise RuntimeError(f"population discounted solve failed: {experiment}, {case_id}, {model}, n={n}")
                estimate = np.asarray(solution.scaled_value, dtype=float)
                discount_error = float(np.max(np.abs(estimate - gain)))
                control_values[(case_index, model, n)] = estimate
                row = {
                    "experiment": experiment,
                    "case_index": case_index,
                    "case_id": case_id,
                    "model": model,
                    "n": n,
                    "gamma": gamma,
                    "saved_gain": gain,
                    "scaled_population_min": float(estimate.min()),
                    "scaled_population_max": float(estimate.max()),
                    "discount_error": discount_error,
                    "discounted_residual": solution.residual,
                    "iterations": solution.iterations,
                    "evidence_level": "diagnostic_using_frozen_production_solver",
                }
                controls.append(row)
                curve.append(row)
            fitted = [row for row in curve if row["n"] >= config["statistics"]["fit_min_n"]]
            slope, intercept, r_squared = ols(
                np.log([row["n"] for row in fitted]),
                np.log([row["discount_error"] for row in fitted]),
            )
            for row in curve:
                row["discount_error_slope"] = slope
                row["discount_error_intercept"] = intercept
                row["discount_error_r_squared"] = r_squared

    decomposition: list[dict] = []
    min_slack = math.inf
    violating = 0
    for row in raw:
        sample_index = int(row["sample_index"])
        model_index = int(row["model_index"])
        case_index = int(row["case_index"])
        n = int(row["n"])
        model = row["model"]
        empirical_scaled = scaled_value[sample_index, model_index]
        population_scaled = control_values[(case_index, model, n)]
        gain = float(row["gain_true"])
        total = float(np.max(np.abs(empirical_scaled - gain)))
        statistical = float(np.max(np.abs(empirical_scaled - population_scaled)))
        discount = float(np.max(np.abs(population_scaled - gain)))
        slack = statistical + discount - total
        min_slack = min(min_slack, slack)
        violating += slack < -2e-12
        decomposition.append({
            "experiment": experiment,
            "raw_row_index": len(decomposition),
            "sample_index": sample_index,
            "model_index": model_index,
            "case_index": case_index,
            "case_id": row["case_id"],
            "n": n,
            "replicate": int(row["replicate"]),
            "model": model,
            "E_total": total,
            "E_stat": statistical,
            "E_discount": discount,
            "triangle_slack": slack,
        })
    return controls, decomposition, {"minimum_triangle_slack": min_slack, "triangle_violations": violating}


def bootstrap(
    experiment: str,
    config: dict,
    metadata: dict,
    raw: list[dict[str, str]],
    replicates: int,
    draws: int,
    rng: np.random.Generator,
) -> tuple[list[dict], list[dict]]:
    values: dict[tuple[str, int, str], np.ndarray] = {}
    for row in raw:
        key = (row["case_id"], int(row["n"]), row["model"])
        values.setdefault(key, np.full(replicates, np.nan))[int(row["replicate"])] = float(row["error"])
    if any(not np.isfinite(x).all() for x in values.values()):
        raise ValueError(f"incomplete bootstrap cells in {experiment}")

    mean_rows: list[dict] = []
    slope_rows: list[dict] = []
    fit_min_n = config["statistics"]["fit_min_n"]
    n_values = config["sampling"]["n_values"]
    for case in metadata["cases"]:
        case_id = case["case_id"]
        boot_means: dict[tuple[str, int], np.ndarray] = {}
        # One resample per (case,n), shared by all eight models.  Different n
        # have distinct seeds/streams in the experiment and are resampled independently.
        for n in n_values:
            indices = rng.integers(0, replicates, size=(draws, replicates))
            for model in MODEL_ORDER:
                observed = values[(case_id, n, model)]
                samples = observed[indices].mean(axis=1)
                boot_means[(model, n)] = samples
                low, high = np.quantile(samples, [0.025, 0.975])
                mean_rows.append({
                    "experiment": experiment,
                    "case_id": case_id,
                    "model": model,
                    "n": n,
                    "replicates": replicates,
                    "bootstrap_draws": draws,
                    "mean_error": float(observed.mean()),
                    "bootstrap_95_low": float(low),
                    "bootstrap_95_high": float(high),
                    "resampling_unit": "replicate_within_case_and_n",
                    "pairing": "same_resampled_indices_for_all_models",
                })
        fitted_n = [n for n in n_values if n >= fit_min_n]
        log_n = np.log(fitted_n)
        x_centered = log_n - log_n.mean()
        denominator = float(np.dot(x_centered, x_centered))
        for model in MODEL_ORDER:
            mean_curve = np.array([values[(case_id, n, model)].mean() for n in fitted_n])
            observed_slope, observed_intercept, observed_r2 = ols(log_n, np.log(mean_curve))
            bootstrap_curves = np.stack([boot_means[(model, n)] for n in fitted_n], axis=1)
            log_curves = np.log(bootstrap_curves)
            slopes = (log_curves @ x_centered) / denominator
            low, high = np.quantile(slopes, [0.025, 0.975])
            slope_rows.append({
                "experiment": experiment,
                "case_id": case_id,
                "model": model,
                "fit_min_n": fit_min_n,
                "fit_points": len(fitted_n),
                "bootstrap_draws": draws,
                "slope": observed_slope,
                "intercept": observed_intercept,
                "r_squared": observed_r2,
                "bootstrap_95_low": float(low),
                "bootstrap_95_high": float(high),
                "minus_half_inside_interval": bool(low <= -0.5 <= high),
                "resampling_note": "independent_by_n; model pairing preserved within each n",
            })
    return mean_rows, slope_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260912)
    args = parser.parse_args()
    if args.bootstrap_draws < 100:
        parser.error("--bootstrap-draws must be at least 100")
    rng = np.random.default_rng(args.seed)

    all_theory: list[dict] = []
    all_controls: list[dict] = []
    all_decomposition: list[dict] = []
    all_mean_intervals: list[dict] = []
    all_slope_intervals: list[dict] = []
    summary = {
        "bootstrap_seed": args.seed,
        "bootstrap_draws": args.bootstrap_draws,
        "no_sampling_evidence_level": "diagnostic_using_frozen_production_solver",
        "experiments": {},
    }
    for experiment in ("hard-instance", "large-scale"):
        data = ROOT / "results" / experiment / "data"
        config = json.loads((ROOT / "configs" / f"{experiment}.json").read_text(encoding="utf-8"))
        metadata = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
        truth = json.loads((data / "truth.json").read_text(encoding="utf-8"))["cases"]
        raw = read_csv(data / "raw_results.csv")
        with np.load(data / "instance.npz", allow_pickle=False) as instance:
            population, reward = instance["P"].copy(), instance["R"].copy()
        with np.load(data / "samples.npz", allow_pickle=False) as samples:
            scaled_value = samples["scaled_value"].copy()

        theory = theory_rows(experiment, config, metadata, population)
        controls, decomposition, triangle = no_sampling_and_decomposition(
            experiment, config, metadata, population, reward, truth, raw, scaled_value,
        )
        means, slopes = bootstrap(
            experiment, config, metadata, raw, config["sampling"]["replicates"],
            args.bootstrap_draws, rng,
        )
        all_theory.extend(theory)
        all_controls.extend(controls)
        all_decomposition.extend(decomposition)
        all_mean_intervals.extend(means)
        all_slope_intervals.extend(slopes)
        summary["experiments"][experiment] = {
            "theory_rows": len(theory),
            "no_sampling_controls": len(controls),
            "decomposition_rows": len(decomposition),
            "bootstrap_mean_rows": len(means),
            "bootstrap_slope_rows": len(slopes),
            **triangle,
            "maximum_no_sampling_residual": max(row["discounted_residual"] for row in controls),
            "discount_slope_range": [
                min(row["discount_error_slope"] for row in controls),
                max(row["discount_error_slope"] for row in controls),
            ],
        }

    write_csv(AUDIT_DIR / "theory_conditions.csv", all_theory)
    write_csv(AUDIT_DIR / "no_sampling_controls.csv", all_controls)
    write_csv(AUDIT_DIR / "error_decomposition.csv", all_decomposition)
    write_csv(AUDIT_DIR / "bootstrap_mean_intervals.csv", all_mean_intervals)
    write_csv(AUDIT_DIR / "bootstrap_slope_intervals.csv", all_slope_intervals)
    (AUDIT_DIR / "theory_statistics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
