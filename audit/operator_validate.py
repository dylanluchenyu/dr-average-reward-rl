"""Run the independent robust-operator and outer-solver numerical audit.

Usage (from the repository root):

    PYTHONPATH=. /opt/miniconda3/envs/dr-amdp/bin/python \
        audit/operator_validate.py --output audit/operator_validation_results.json

Only the requested output file is written.  Production code and ``results/``
are opened read-only.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import linprog

from audit.operator_reference import (
    RefSpec,
    ambiguity_cost,
    direct_state_primal,
    max_witness_violation,
    reference_operator,
    scalable_state_oracle,
)
import robust_bellman as production


ROOT = Path(__file__).resolve().parents[1]
MODELS = [f"{rect}_{family}" for rect in ("sa", "s")
          for family in ("kl", "fk", "tv", "wasserstein")]
DIRECT_TOL = 2e-7
PROPERTY_TOL = 2e-8
REFERENCE_EPSILON = 2e-9


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prod_spec(spec: RefSpec):
    return production.make_spec(
        spec.name, spec.radius, order=spec.order, ground_distance=spec.ground_distance
    )


def _prod_operator(value, p, r, gamma, spec):
    return production.robust_bellman_operator(
        value, p, r, gamma, _prod_spec(spec), dual_tol=1e-10
    )


def _spec(model: str, radius: float | None = None) -> RefSpec:
    family = model.split("_", 1)[1]
    if radius is None:
        radius = {"kl": 0.04, "fk": 0.04, "tv": 0.14, "wasserstein": 0.28}[family]
    return RefSpec(model, "SA" if model.startswith("sa_") else "S", family, radius, 2.0, 1.0)


def direct_primal_calibration() -> list[dict]:
    """Cross-check all eight branches against q/transport-variable primals."""
    rng = np.random.default_rng(910221)
    dense_p = rng.dirichlet(np.array([0.7, 1.3, 2.0]), size=2)
    dense_z = rng.normal(size=(2, 3)) + np.array([[0.3], [-0.2]])
    sparse_p = np.array([[0.0, 0.25, 0.75], [0.6, 0.4, 0.0]])
    sparse_z = np.array([[-0.7, 1.2, 0.1], [0.8, -0.4, -1.5]])
    # Different row offsets and spans specifically exercise a common raw target.
    scale_p = np.array([[0.2, 0.5, 0.3], [0.45, 0.1, 0.45]])
    scale_z = np.array([[0.0, 1.0, 0.55], [0.4997, 0.5004, 0.50002]])
    cases = [
        ("dense-next-state-payoff", dense_p, dense_z),
        ("sparse-support", sparse_p, sparse_z),
        ("unequal-payoff-scale", scale_p, scale_z),
    ]
    records = []
    for model in MODELS:
        spec = _spec(model)
        for name, p, z in cases:
            started = perf_counter()
            direct = direct_state_primal(p, z, spec)
            scalable = scalable_state_oracle(p, z, spec)
            kernel = np.broadcast_to(p, (len(z[0]),) + p.shape).copy()
            reward = np.broadcast_to(z, kernel.shape).copy()
            actual = float(_prod_operator(np.zeros(len(z[0])), kernel, reward, 0.0, spec)[0])
            direct_scalable = abs(direct.value - scalable.value)
            direct_production = abs(direct.value - actual)
            records.append({
                "case": name,
                "model": model,
                "spec": asdict(spec),
                "direct_value": direct.value,
                "scalable_value": scalable.value,
                "production_value": actual,
                "direct_scalable_difference": direct_scalable,
                "direct_production_difference": direct_production,
                "direct_method": direct.method,
                "direct_solver_success": direct.success,
                "direct_solver_message": direct.message,
                "direct_cost": direct.cost,
                "seconds": perf_counter() - started,
                "pass": direct_scalable <= DIRECT_TOL and direct_production <= DIRECT_TOL,
            })
    return records


def transport_identity_checks() -> list[dict]:
    """Verify W_ell^ell=d^ell*TV with independent fixed-marginal LPs."""
    rng = np.random.default_rng(910222)
    records = []
    for size in (2, 3, 5):
        for replicate in range(4):
            p = rng.dirichlet(np.ones(size))
            q = rng.dirichlet(np.ones(size))
            if replicate == 0:
                p[0] = 0
                p /= p.sum()
            order = 2.0
            distance = 0.7 + 0.4 * replicate
            objective = (distance ** order * (1 - np.eye(size))).ravel()
            eq = np.zeros((2 * size, size * size))
            for x in range(size):
                eq[x, x * size:(x + 1) * size] = 1
            for y in range(size):
                eq[size + y, y::size] = 1
            result = linprog(objective, A_eq=eq, b_eq=np.r_[p, q], bounds=(0, None), method="highs")
            if not result.success:
                raise RuntimeError(result.message)
            expected = distance ** order * 0.5 * np.sum(np.abs(q - p))
            records.append({
                "size": size, "replicate": replicate, "distance": distance, "order": order,
                "transport_lp_cost": result.fun, "d_power_times_tv": expected,
                "difference": abs(result.fun - expected),
                "pass": abs(result.fun - expected) <= 2e-12,
            })
    # Also test both experiment routing branches against an actual transport primal.
    p = np.array([[0.2, 0.0, 0.8], [0.4, 0.2, 0.4]])
    z = np.array([[0.3, -0.2, 0.8], [0.9, 0.2, 0.3]])
    for rectangularity in ("sa", "s"):
        wspec = _spec(rectangularity + "_wasserstein", 0.25)
        tvspec = _spec(rectangularity + "_tv", wspec.effective_tv_radius)
        transport = direct_state_primal(p, z, wspec)
        tv = direct_state_primal(p, z, tvspec)
        records.append({
            "case": rectangularity + "-routing", "effective_tv_radius": wspec.effective_tv_radius,
            "transport_value": transport.value, "tv_value": tv.value,
            "difference": abs(transport.value - tv.value),
            "pass": abs(transport.value - tv.value) <= 2e-10,
        })
    return records


def endpoint_and_support_checks() -> list[dict]:
    p = np.array([[0.3, 0.3, 0.4, 0.0]])
    z = np.array([[0.0, 0.0, 1.0, -1.0]])
    records = []
    endpoints = {
        "kl": -np.log(0.6),
        "fk": 0.5 * (1 / 0.6 - 1),
        "tv": 1.0,
        "wasserstein": 1.0,
    }
    for rect in ("sa", "s"):
        for family, radius in endpoints.items():
            spec = _spec(f"{rect}_{family}", radius)
            direct = direct_state_primal(p, z, spec)
            scalable = scalable_state_oracle(p, z, spec)
            kernel = np.broadcast_to(p, (4, 1, 4)).copy()
            reward = np.broadcast_to(z, kernel.shape).copy()
            actual = float(_prod_operator(np.zeros(4), kernel, reward, 0, spec)[0])
            off_support_mass = float(np.max(np.where(p == 0, scalable.q, 0)))
            expected = 0.0 if family in {"kl", "fk"} else -1.0
            records.append({
                "model": spec.name, "radius": radius, "direct_value": direct.value,
                "scalable_value": scalable.value, "production_value": actual,
                "expected_endpoint_value": expected,
                "off_nominal_support_mass": off_support_mass,
                "direct_production_difference": abs(direct.value - actual),
                "pass": abs(direct.value - actual) <= DIRECT_TOL
                        and abs(actual - expected) <= DIRECT_TOL
                        and ((off_support_mass <= 2e-12) if family in {"kl", "fk"}
                             else (off_support_mass >= 1 - 2e-12)),
            })

    # radius=0 must exactly recover max_a p_a[z_a], for every routing branch.
    p0 = np.array([[0.2, 0.5, 0.3], [0.4, 0.2, 0.4]])
    z0 = np.array([[0.1, 0.8, 0.4], [0.9, 0.2, 0.3]])
    nominal = float(np.max(np.sum(p0 * z0, axis=1)))
    for model in MODELS:
        spec = _spec(model, 0.0)
        direct = direct_state_primal(p0, z0, spec)
        scalable = scalable_state_oracle(p0, z0, spec)
        kernel = np.broadcast_to(p0, (3, 2, 3)).copy()
        reward = np.broadcast_to(z0, kernel.shape).copy()
        actual = float(_prod_operator(np.zeros(3), kernel, reward, 0.0, spec)[0])
        records.append({
            "case": "zero-radius", "model": model, "nominal_value": nominal,
            "direct_value": direct.value, "scalable_value": scalable.value,
            "production_value": actual,
            "pass": max(abs(direct.value - nominal), abs(scalable.value - nominal),
                        abs(actual - nominal)) <= DIRECT_TOL,
        })
    return records


def structural_property_checks() -> list[dict]:
    rng = np.random.default_rng(910223)
    states, actions = 4, 3
    p = rng.dirichlet(np.ones(states), size=(states, actions))
    r = rng.uniform(-0.2, 1.2, size=p.shape)
    v = rng.normal(size=states)
    gamma = 0.973
    state_perm = np.array([2, 0, 3, 1])
    action_perm = np.array([2, 0, 1])
    records = []
    for model in MODELS:
        spec = _spec(model)
        base = _prod_operator(v, p, r, gamma, spec)
        shift = 100.0
        shifted = _prod_operator(v + shift, p, r, gamma, spec)
        scaled = _prod_operator(7.25 * v, p, 7.25 * r, gamma, spec)
        p_perm = p[state_perm][:, action_perm][:, :, state_perm]
        r_perm = r[state_perm][:, action_perm][:, :, state_perm]
        permuted = _prod_operator(v[state_perm], p_perm, r_perm, gamma, spec)
        reference, details = reference_operator(v, p, r, gamma, spec)
        constant_r = np.full_like(r, 0.37)
        constant = _prod_operator(np.full(states, -3.4), p, constant_r, gamma, spec)
        expected_constant = 0.37 + gamma * -3.4
        item = {
            "model": model,
            "production_reference_difference": float(np.max(np.abs(base - reference))),
            "translation_error": float(np.max(np.abs(shifted - base - gamma * shift))),
            "positive_scale_error": float(np.max(np.abs(scaled - 7.25 * base))),
            "state_action_permutation_error": float(np.max(np.abs(permuted - base[state_perm]))),
            "constant_payoff_error": float(np.max(np.abs(constant - expected_constant))),
            "witness_violation": max_witness_violation(details, p, spec),
        }
        item["pass"] = max(item[k] for k in item if k.endswith(("difference", "error", "violation"))) <= PROPERTY_TOL
        records.append(item)

    # The shared TV budget example separates the correct mixed controller (.45)
    # from the deterministic-controller value (.40).
    p2 = np.array([[0.4, 0.6], [0.5, 0.5]])
    z2 = np.array([[0.0, 1.0], [0.0, 1.0]])
    spec = _spec("s_tv", 0.1)
    direct = direct_state_primal(p2, z2, spec)
    scalable = scalable_state_oracle(p2, z2, spec)
    kernel = np.broadcast_to(p2, (2, 2, 2)).copy()
    reward = np.broadcast_to(z2, kernel.shape).copy()
    actual = float(_prod_operator(np.zeros(2), kernel, reward, 0, spec)[0])
    records.append({
        "case": "shared-budget-randomized-controller", "model": "s_tv",
        "direct_value": direct.value, "scalable_value": scalable.value,
        "production_value": actual, "expected_value": 0.45,
        "wrong_deterministic_controller_value": 0.40,
        "separation_from_wrong_value": abs(actual - 0.40),
        "pass": abs(actual - 0.45) <= 2e-10 and abs(direct.value - 0.45) <= 2e-10,
    })

    # A transition-dependent reward must remain inside the adversarial q-expectation.
    p3 = np.full((2, 1, 2), 0.5)
    r3 = np.broadcast_to(np.array([0.0, 1.0]), p3.shape).copy()
    frozen_r = np.sum(p3 * r3, axis=-1)[..., None] * np.ones_like(r3)
    for model in MODELS:
        spec = _spec(model, 0.05 if model.endswith(("kl", "fk")) else 0.2)
        correct = _prod_operator(np.zeros(2), p3, r3, 0.0, spec)
        frozen = _prod_operator(np.zeros(2), p3, frozen_r, 0.0, spec)
        reference, _ = reference_operator(np.zeros(2), p3, r3, 0.0, spec)
        records.append({
            "case": "next-state-dependent-reward-dataflow", "model": model,
            "correct_value": correct.tolist(), "reference_value": reference.tolist(),
            "incorrect_frozen_reward_value": frozen.tolist(),
            "correct_reference_difference": float(np.max(np.abs(correct - reference))),
            "separation_from_frozen_path": float(np.max(np.abs(correct - frozen))),
            "pass": np.max(np.abs(correct - reference)) <= PROPERTY_TOL
                    and np.max(np.abs(correct - frozen)) >= 1e-3,
        })
    return records


def _reference_discounted(p, r, gamma, spec, tolerance=2e-12, max_iterations=3000):
    value = np.zeros(len(p))
    for iteration in range(1, max_iterations + 1):
        update, _ = reference_operator(value, p, r, gamma, spec)
        if np.max(np.abs(update - value)) <= tolerance:
            value = update
            break
        value = update
    else:
        raise RuntimeError("independent direct discounted iteration did not converge")
    bellman, _ = reference_operator(value, p, r, gamma, spec)
    return value, float(np.max(np.abs(bellman - value))), iteration


def _reference_average(p, r, spec, start, tolerance=2e-11, max_iterations=5000):
    u = np.asarray(start, float)
    u = u - u[0]
    for iteration in range(1, max_iterations + 1):
        update, _ = reference_operator(u, p, r, 1.0, spec)
        normalized = update - update[0]
        if np.max(np.abs(normalized - u)) <= tolerance:
            u = normalized
            break
        u = normalized
    else:
        raise RuntimeError("independent normalized average iteration did not converge")
    bellman, _ = reference_operator(u, p, r, 1.0, spec)
    increment = bellman - u
    return u, float((increment.min() + increment.max()) / 2), float(np.ptp(increment)), iteration


def _trace_production_discounted(p, r, gamma, spec, iterations):
    h = np.zeros(len(p))
    for iteration in range(1, iterations + 1):
        y = _prod_operator(h, p, r, gamma, spec)
        increment = y - h
        constant = float((increment.min() + increment.max()) / 2)
        candidate_value = h + constant / (1 - gamma)
        candidate_scaled = (1 - gamma) * h + constant
        if iteration == iterations:
            return candidate_value, candidate_scaled, constant, h, y
        h = y - y[0]
    raise AssertionError


def _trace_production_average(p, r, spec, iterations):
    u_iterate = np.zeros(len(p))
    for iteration in range(1, iterations + 1):
        previous = u_iterate
        u_iterate = _prod_operator(previous, p, r, 1.0, spec)
        increment = u_iterate - previous
        if iteration == iterations:
            gain = float((increment.min() + increment.max()) / 2)
            return gain, u_iterate - u_iterate[0], previous, u_iterate
    raise AssertionError


def outer_solver_checks() -> list[dict]:
    rng = np.random.default_rng(910224)
    states, actions = 3, 2
    # Dense positive rows make this a communicating small MDP suitable for RVI.
    p = rng.dirichlet(np.ones(states) + 1, size=(states, actions))
    r = rng.uniform(size=p.shape)
    gamma = 0.83
    records = []
    for model in MODELS:
        spec = _spec(model, 0.015 if model.endswith(("kl", "fk")) else 0.08)
        prod_spec = _prod_spec(spec)
        discounted = production.solve_robust_discounted_value(
            p, r, gamma, prod_spec, tolerance=1e-9, dual_tol=1e-10, max_iterations=10000
        )
        ref_value, ref_residual, ref_iterations = _reference_discounted(p, r, gamma, spec)
        checked, _ = reference_operator(discounted.value, p, r, gamma, spec)
        independent_residual = float(np.max(np.abs(checked - discounted.value)))
        trace_value, trace_scaled, constant, h, y = _trace_production_discounted(
            p, r, gamma, spec, discounted.iterations
        )
        identity_error = float(np.max(np.abs(
            (_prod_operator(discounted.value, p, r, gamma, spec) - discounted.value)
            - (y - h - constant)
        )))
        records.append({
            "solver": "centered_discounted", "model": model, "gamma": gamma,
            "production_iterations": discounted.iterations,
            "reference_direct_iterations": ref_iterations,
            "production_converged": discounted.converged,
            "value_reference_difference": float(np.max(np.abs(discounted.value - ref_value))),
            "scaled_reference_difference": float(np.max(np.abs(
                discounted.scaled_value - (1 - gamma) * ref_value
            ))),
            "independent_raw_residual": independent_residual,
            "independent_scaled_residual": (1 - gamma) * independent_residual,
            "reference_direct_residual": ref_residual,
            "returned_value_trace_difference": float(np.max(np.abs(discounted.value - trace_value))),
            "returned_scaled_trace_difference": float(np.max(np.abs(discounted.scaled_value - trace_scaled))),
            "translation_recovery_identity_error": identity_error,
            "pass": discounted.converged
                    and np.max(np.abs(discounted.scaled_value - (1 - gamma) * ref_value)) <= PROPERTY_TOL
                    and independent_residual <= PROPERTY_TOL
                    and np.max(np.abs(discounted.value - trace_value)) <= 2e-12
                    and np.max(np.abs(discounted.scaled_value - trace_scaled)) <= 2e-12
                    and identity_error <= 2e-10,
        })

        average = production.solve_robust_average_reward(
            p, r, prod_spec, tolerance=1e-9, dual_tol=1e-10, max_iterations=10000
        )
        ref_bias0, ref_gain0, ref_width0, ref_iter0 = _reference_average(
            p, r, spec, np.zeros(states)
        )
        ref_bias1, ref_gain1, ref_width1, ref_iter1 = _reference_average(
            p, r, spec, rng.normal(size=states)
        )
        bellman, _ = reference_operator(average.bias, p, r, 1.0, spec)
        increment = bellman - average.bias
        gain_lower, gain_upper = float(increment.min()), float(increment.max())
        trace_gain, trace_bias, _, _ = _trace_production_average(
            p, r, spec, average.iterations
        )
        records.append({
            "solver": "average_reward", "model": model,
            "production_iterations": average.iterations,
            "reference_iterations_zero_start": ref_iter0,
            "reference_iterations_random_start": ref_iter1,
            "production_converged": average.converged,
            "independent_gain_lower": gain_lower,
            "independent_gain_upper": gain_upper,
            "independent_gain_interval_width": gain_upper - gain_lower,
            "saved_gain_interval_distance": max(gain_lower - average.gain, average.gain - gain_upper, 0.0),
            "independent_residual_at_saved_gain": float(np.max(np.abs(increment - average.gain))),
            "gain_reference_difference": abs(average.gain - ref_gain0),
            "bias_reference_difference": float(np.max(np.abs(average.bias - ref_bias0))),
            "two_initialization_gain_difference": abs(ref_gain0 - ref_gain1),
            "two_initialization_bias_difference": float(np.max(np.abs(ref_bias0 - ref_bias1))),
            "reference_interval_widths": [ref_width0, ref_width1],
            "returned_gain_trace_difference": abs(average.gain - trace_gain),
            "returned_bias_trace_difference": float(np.max(np.abs(average.bias - trace_bias))),
            "bias_normalization_error": abs(float(average.bias[0])),
            "pass": average.converged
                    and max(gain_lower - average.gain, average.gain - gain_upper, 0.0) <= REFERENCE_EPSILON
                    and np.max(np.abs(increment - average.gain)) <= PROPERTY_TOL
                    and abs(average.gain - trace_gain) <= 2e-12
                    and np.max(np.abs(average.bias - trace_bias)) <= 2e-12,
            "bias_note": "Two-start agreement is empirical, not a proof of normalized-bias uniqueness.",
        })
    return records


def _load_preset(preset: str):
    data = ROOT / "results" / preset / "data"
    truth = json.loads((data / "truth.json").read_text())
    with np.load(data / "instance.npz", allow_pickle=False) as saved:
        p = saved["P"].copy()
        r = saved["R"].copy()
        case_ids = saved["case_ids"].astype(str).tolist()
    return data, truth, p, r, case_ids


def truth_checks() -> list[dict]:
    """Evaluate every one of the saved 24+8 truth candidates with the independent oracle."""
    records = []
    for preset in ("hard-instance", "large-scale"):
        data, truth, kernels, rewards, case_ids = _load_preset(preset)
        for case_index, case_id in enumerate(case_ids):
            mappings = {item["name"]: item for item in truth["key"]["model_specs"][case_index]}
            for model in MODELS:
                item = truth["cases"][case_id][model]
                spec = RefSpec.from_mapping(mappings[model])
                bias = np.asarray(item["bias"], float)
                started = perf_counter()
                bellman, details = reference_operator(
                    bias, kernels[case_index], rewards[case_index], 1.0, spec
                )
                production_bellman = _prod_operator(
                    bias, kernels[case_index], rewards[case_index], 1.0, spec
                )
                increment = bellman - bias
                lower = float(increment.min())
                upper = float(increment.max())
                gain = float(item["gain"])
                interval_distance = max(lower - gain, gain - upper, 0.0)
                witness_violation = max_witness_violation(details, kernels[case_index], spec)
                trace_gain, trace_bias, trace_previous, trace_iterate = _trace_production_average(
                    kernels[case_index], rewards[case_index], spec, int(item["iterations"])
                )
                records.append({
                    "preset": preset, "case_index": case_index, "case_id": case_id,
                    "model": model, "spec": asdict(spec), "saved_gain": gain,
                    "saved_bias": bias.tolist(), "saved_residual": item["residual"],
                    "saved_iterations": item["iterations"], "saved_converged": item["converged"],
                    "independent_gain_lower": lower,
                    "independent_gain_upper": upper,
                    "independent_gain_interval_width": upper - lower,
                    "empirically_expanded_gain_lower": lower - REFERENCE_EPSILON,
                    "empirically_expanded_gain_upper": upper + REFERENCE_EPSILON,
                    "saved_gain_interval_distance": interval_distance,
                    "independent_residual_at_saved_gain": float(np.max(np.abs(increment - gain))),
                    "production_reference_operator_difference": float(np.max(np.abs(
                        production_bellman - bellman
                    ))),
                    "witness_feasibility_violation": witness_violation,
                    "bias_normalization_error": abs(float(bias[0])),
                    "returned_gain_trace_difference": abs(gain - trace_gain),
                    "returned_bias_trace_difference": float(np.max(np.abs(bias - trace_bias))),
                    "raw_previous_iterate_magnitude": float(np.max(np.abs(trace_previous))),
                    "raw_return_iterate_magnitude": float(np.max(np.abs(trace_iterate))),
                    "seconds": perf_counter() - started,
                    "pass": item["converged"]
                            and interval_distance <= REFERENCE_EPSILON
                            and np.max(np.abs(increment - gain)) <= REFERENCE_EPSILON
                            and np.max(np.abs(production_bellman - bellman)) <= REFERENCE_EPSILON
                            and witness_violation <= REFERENCE_EPSILON
                            and abs(float(bias[0])) <= 2e-14
                            and abs(gain - trace_gain) <= 2e-14
                            and np.max(np.abs(bias - trace_bias)) <= 2e-14,
                    "bias_status": "Bellman equation and normalization checked; vector uniqueness not proved.",
                })
    return records


def discounted_saved_candidate_checks() -> list[dict]:
    """Check 3 paired large-scale samples (min/mid/max n), all eight models."""
    data, truth, kernels, rewards, case_ids = _load_preset("large-scale")
    with np.load(data / "samples.npz", allow_pickle=False) as saved:
        scaled_values = saved["scaled_value"].copy()
        n_values = saved["n"].astype(int)
        replicates = saved["replicate"].astype(int)
        case_indices = saved["case_index"].astype(int)
        model_names = saved["model_names"].astype(str).tolist()
    raw = {}
    with (data / "raw_results.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            raw[(int(row["sample_index"]), row["model"])] = row
    grid = sorted(set(n_values.tolist()))
    selected_n = [grid[0], grid[len(grid) // 2], grid[-1]]
    records = []
    for n in selected_n:
        matches = np.flatnonzero((n_values == n) & (replicates == 0) & (case_indices == 0))
        if len(matches) != 1:
            raise RuntimeError(f"could not resolve unique selected sample for n={n}")
        sample_index = int(matches[0])
        gamma = float(1 - n ** -0.5)
        mappings = {item["name"]: item for item in truth["key"]["model_specs"][0]}
        for model_index, model in enumerate(model_names):
            spec = RefSpec.from_mapping(mappings[model])
            scaled = scaled_values[sample_index, model_index]
            value = scaled / (1 - gamma)
            # Rebuild P_hat only from the saved counts, without production sampling code.
            with np.load(data / "samples.npz", allow_pickle=False) as saved:
                counts = saved["counts"][sample_index].astype(float)
            p_hat = counts / n
            started = perf_counter()
            bellman, details = reference_operator(value, p_hat, rewards[0], gamma, spec)
            production_bellman = _prod_operator(value, p_hat, rewards[0], gamma, spec)
            independent_residual = float(np.max(np.abs(bellman - value)))
            saved_row = raw[(sample_index, model)]
            records.append({
                "sample_index": sample_index, "case_id": case_ids[0], "n": n,
                "replicate": 0, "model_index": model_index, "model": model,
                "gamma": gamma,
                "saved_discounted_residual": float(saved_row["discounted_residual"]),
                "independent_raw_residual": independent_residual,
                "independent_scaled_residual": (1 - gamma) * independent_residual,
                "production_reference_operator_difference": float(np.max(np.abs(
                    production_bellman - bellman
                ))),
                "witness_feasibility_violation": max_witness_violation(details, p_hat, spec),
                "value_magnitude": float(np.max(np.abs(value))),
                "payoff_span": float(np.ptp(rewards[0] + gamma * value[None, None, :])),
                "seconds": perf_counter() - started,
                "pass": independent_residual <= REFERENCE_EPSILON
                        and np.max(np.abs(production_bellman - bellman)) <= REFERENCE_EPSILON
                        and max_witness_violation(details, p_hat, spec) <= REFERENCE_EPSILON,
            })
    return records


def summarize(report: dict) -> dict:
    groups = {}
    for key in (
        "direct_primal_calibration", "transport_identity", "endpoint_support",
        "structural_properties", "outer_solvers", "truth_checks",
        "large_scale_discounted_candidates",
    ):
        records = report[key]
        groups[key] = {
            "records": len(records),
            "passed": sum(bool(item.get("pass")) for item in records),
            "failed": sum(not bool(item.get("pass")) for item in records),
        }
    truth = report["truth_checks"]
    direct = report["direct_primal_calibration"]
    report["maxima"] = {
        "direct_primal_production_difference": max(x["direct_production_difference"] for x in direct),
        "direct_primal_scalable_difference": max(x["direct_scalable_difference"] for x in direct),
        "truth_production_reference_operator_difference": max(
            x["production_reference_operator_difference"] for x in truth
        ),
        "truth_independent_gain_interval_width": max(
            x["independent_gain_interval_width"] for x in truth
        ),
        "truth_independent_residual_at_saved_gain": max(
            x["independent_residual_at_saved_gain"] for x in truth
        ),
        "truth_witness_feasibility_violation": max(
            x["witness_feasibility_violation"] for x in truth
        ),
        "discounted_candidate_independent_raw_residual": max(
            x["independent_raw_residual"] for x in report["large_scale_discounted_candidates"]
        ),
        "discounted_candidate_independent_scaled_residual": max(
            x["independent_scaled_residual"] for x in report["large_scale_discounted_candidates"]
        ),
    }
    report["summary"] = groups
    report["overall_pass"] = all(group["failed"] == 0 for group in groups.values())
    return report


def _write_selected_csv(path: Path, records: list[dict], fields: list[str]):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field, "") for field in fields})


def main(output: Path):
    started = perf_counter()
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
        text=True, stdout=subprocess.PIPE
    ).stdout.strip()
    evidence_files = [
        ROOT / "robust_bellman.py", ROOT / "docs" / "robust_bellman.md",
        ROOT / "results" / "hard-instance" / "data" / "truth.json",
        ROOT / "results" / "large-scale" / "data" / "truth.json",
        ROOT / "results" / "hard-instance" / "data" / "instance.npz",
        ROOT / "results" / "large-scale" / "data" / "instance.npz",
    ]
    report = {
        "audit_scope": "eight local robust Bellman branches and two outer solvers",
        "revision": revision,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "source_and_input_sha256": {str(path.relative_to(ROOT)): _sha256(path) for path in evidence_files},
        "tolerances": {
            "direct_primal_comparison": DIRECT_TOL,
            "structural_property": PROPERTY_TOL,
            "empirical_reference_epsilon": REFERENCE_EPSILON,
            "warning": "The empirical reference epsilon is calibrated numerically; it is not an interval-arithmetic proof bound.",
        },
        "direct_primal_calibration": direct_primal_calibration(),
        "transport_identity": transport_identity_checks(),
        "endpoint_support": endpoint_and_support_checks(),
        "structural_properties": structural_property_checks(),
        "outer_solvers": outer_solver_checks(),
        "truth_checks": truth_checks(),
        "large_scale_discounted_candidates": discounted_saved_candidate_checks(),
    }
    summarize(report)
    report["duration_seconds"] = perf_counter() - started
    output.parent.mkdir(parents=True, exist_ok=True)
    truth_csv = output.with_name("operator_truth_checks.csv")
    discounted_csv = output.with_name("operator_large_scale_discounted_checks.csv")
    model_csv = output.with_name("operator_model_coverage.csv")
    report["output_artifacts"] = {
        "json": str(output), "truth_csv": str(truth_csv),
        "large_scale_discounted_csv": str(discounted_csv), "model_coverage_csv": str(model_csv),
    }
    output.write_text(json.dumps(_jsonable(report), indent=2, sort_keys=True, allow_nan=False) + "\n")
    _write_selected_csv(truth_csv, report["truth_checks"], [
        "preset", "case_index", "case_id", "model", "saved_gain", "saved_residual",
        "saved_iterations", "saved_converged", "independent_gain_lower",
        "independent_gain_upper", "independent_gain_interval_width",
        "saved_gain_interval_distance", "independent_residual_at_saved_gain",
        "production_reference_operator_difference", "witness_feasibility_violation",
        "bias_normalization_error", "returned_gain_trace_difference",
        "returned_bias_trace_difference", "raw_previous_iterate_magnitude",
        "raw_return_iterate_magnitude", "pass", "bias_status",
    ])
    _write_selected_csv(discounted_csv, report["large_scale_discounted_candidates"], [
        "sample_index", "case_id", "n", "replicate", "model_index", "model", "gamma",
        "saved_discounted_residual", "independent_raw_residual", "independent_scaled_residual",
        "production_reference_operator_difference", "witness_feasibility_violation",
        "value_magnitude", "payoff_span", "pass",
    ])
    model_rows = []
    for model in MODELS:
        direct = [r for r in report["direct_primal_calibration"] if r["model"] == model]
        truths = [r for r in report["truth_checks"] if r["model"] == model]
        discounted = [r for r in report["large_scale_discounted_candidates"] if r["model"] == model]
        model_rows.append({
            "model": model,
            "direct_primal_max_difference": max(r["direct_production_difference"] for r in direct),
            "truth_operator_max_difference": max(r["production_reference_operator_difference"] for r in truths),
            "truth_gain_interval_max_width": max(r["independent_gain_interval_width"] for r in truths),
            "truth_saved_gain_max_residual": max(r["independent_residual_at_saved_gain"] for r in truths),
            "large_scale_discounted_max_raw_residual": max(r["independent_raw_residual"] for r in discounted),
            "large_scale_discounted_max_scaled_residual": max(r["independent_scaled_residual"] for r in discounted),
            "all_pass": all(r["pass"] for r in direct + truths + discounted),
        })
    _write_selected_csv(model_csv, model_rows, list(model_rows[0]))
    print(json.dumps({
        "overall_pass": report["overall_pass"], "summary": report["summary"],
        "maxima": report["maxima"], "duration_seconds": report["duration_seconds"],
        "output": str(output),
    }, indent=2))
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "audit" / "operator_validation_results.json")
    raise SystemExit(main(parser.parse_args().output))
