"""Reproducible small-MDP solver comparison and 20x30 operator timing.

Run sequentially, without a simultaneous experiment or pytest run:
    python -m validation.compare_solvers --output validation/results
This never reads or overwrites experiment results or starts workers.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy

import robust_bellman as working
from environments import make_garnet
from validation.two_state_fixture import TwoStateInstance as HardInstance
from run import build_model_specs
from sampling import sample_kernel
from validation.compare_operators import DUAL_TOL, MODELS, OperatorCase, evaluate
from validation.references import load_reference

ROOT = Path(__file__).resolve().parents[1]


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


def solve_case(module, p, r, gamma, spec):
    started = perf_counter()
    try:
        params = dict(tolerance=1e-9, dual_tol=DUAL_TOL, max_iterations=10000)
        solution = (module.solve_robust_average_reward(p, r, spec, **params) if gamma == 1
                    else module.solve_robust_discounted_value(p, r, gamma, spec, **params))
        record = {key: value.tolist() if isinstance(value, np.ndarray) else value
                  for key, value in asdict(solution).items()}
        record["seconds"] = perf_counter()-started
        return record
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "seconds": perf_counter()-started}


def compare_solvers():
    dual = load_reference("dual")
    cases = []
    for probability in (.1, .5, .9):
        env = HardInstance(probability)
        cases.append((f"hard-{probability}", env.transition, env.reward, (.9, 1.)))
    env = make_garnet(3, 2, 1801)
    cases.append(("garnet-3-2", env["P"], env["R"], (.9, .99, 1.)))
    empirical, _ = sample_kernel(env["P"], 100, 1802)
    cases.append(("empirical-3-2-n100", empirical, env["R"], (.9, 1.)))
    records = []
    for name, p, r, gammas in cases:
        for model in MODELS:
            spec = working.make_spec(model, .01 if model.endswith(("kl", "fk")) else .1)
            for gamma in gammas:
                record = {"case": name, "model": model, "gamma": gamma, "spec": asdict(spec)}
                for label, module in (("dual", dual), ("working", working)):
                    record[label] = solve_case(module, p, r, gamma, spec)
                if all("error" not in record[label] for label in ("dual", "working")):
                    fields = ("gain", "bias") if gamma == 1 else ("value", "scaled_value")
                    for field in fields:
                        record[f"{field}_difference"] = float(np.max(np.abs(
                            np.asarray(record["working"][field])-record["dual"][field])))
                    vector = np.array(record["working"]["bias" if gamma == 1 else "value"])
                    cross_operator_value = dual.robust_bellman_backup(vector, p, r, gamma, spec, DUAL_TOL)
                    record["working_residual_under_dual"] = float(np.max(np.abs(
                        cross_operator_value-vector-(record["working"]["gain"] if gamma == 1 else 0))))
                records.append(record)
            print(f"solver comparison: {name} {model}", flush=True)
    return records


def benchmark(repeats):
    config = json.loads((ROOT / "configs/large-scale.json").read_text())
    env = make_garnet(20, 30, 20260828)
    specs = build_model_specs(config, env["P"])
    empirical, _ = sample_kernel(env["P"], 100, 1901)
    value = np.random.default_rng(1902).normal(size=20)
    cases = [OperatorCase("nominal-20-30", env["P"], env["R"], value, .99),
             OperatorCase("empirical-20-30-n100", empirical, env["R"], value, .99)]
    modules = [("legacy", load_reference("legacy")), ("dual", load_reference("dual")),
               ("working", working)]
    records = []
    for case in cases:
        for spec in specs:
            record = {"case": case.name, "model": spec.name, "spec": asdict(spec),
                      "states": len(value), "actions": 30, "gamma": case.gamma}
            for label, module in modules:
                warmup = evaluate(module, case, spec, label == "legacy")
                runs = [evaluate(module, case, spec, label == "legacy") for _ in range(repeats)]
                record[label] = {"warmup": warmup, "runs": runs,
                                 "median_seconds": float(np.median([r["seconds"] for r in runs]))}
            for label in ("legacy", "working"):
                if all("value" in run for name in (label, "dual") for run in record[name]["runs"]):
                    record[f"{label}_dual_difference"] = max(float(np.max(np.abs(
                        np.array(a["value"])-b["value"])))
                        for a, b in zip(record[label]["runs"], record["dual"]["runs"]))
            record["dual_over_working_time"] = record["dual"]["median_seconds"]/record["working"]["median_seconds"]
            records.append(record)
            print(f"benchmark: {case.name} {spec.name}: "
                  f"ratio={record['dual_over_working_time']:.1f}, "
                  f"difference={record.get('working_dual_difference', 'FAILED')}", flush=True)
    return records


def main(output, repeats):
    report = {"legacy_revision": load_reference("legacy").revision,
              "dual_revision": load_reference("dual").revision,
              "working_source_sha256": hashlib.sha256(Path(working.__file__).read_bytes()).hexdigest(),
              "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
              "dual_tol": DUAL_TOL, "outer_tolerance": 1e-9, "repeats": repeats}
    report["solver_comparisons"] = compare_solvers()
    save(output / "solvers_and_timing.json", report)
    report["operator_benchmarks"] = benchmark(repeats)
    save(output / "solvers_and_timing.json", report)
    failed = any("error" in row[label] or not row[label]["converged"]
                 for row in report["solver_comparisons"] for label in ("dual", "working"))
    for row in report["solver_comparisons"]:
        failed |= any(row[key] > 2e-8 for key in (
            "gain_difference", "bias_difference", "value_difference", "scaled_value_difference",
            "working_residual_under_dual") if key in row)
    for row in report["operator_benchmarks"]:
        failed |= any("error" in run for label in ("legacy", "dual", "working")
                      for run in [row[label]["warmup"], *row[label]["runs"]])
        failed |= row.get("working_dual_difference", float("inf")) > 2e-8
        failed |= row.get("legacy_dual_difference", float("inf")) > 2e-8
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("validation/results"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    raise SystemExit(main(args.output, args.repeats))
