"""Compare identical Bellman inputs, preserving failures and per-model timings.

Run with: python -m validation.compare_operators --output validation/results
The first comparison uses two unmodified historical implementations. The
working implementation is evaluated separately, so fixes cannot conceal an
original disagreement. No production experiment output is read or changed.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy

import robust_bellman as working
from validation.two_state_fixture import TwoStateInstance as HardInstance
from validation.references import load_reference
from validation.primal_reference import primal_bellman_operator

MODELS = [f"{rect}_{kind}" for rect in ("sa", "s")
          for kind in ("kl", "fk", "tv", "wasserstein")]
RADII = (0., 1e-8, 1e-4, .01, .2, 2.)
DUAL_TOL = 1e-10
COMPARISON_ATOL = 2e-8


@dataclass
class OperatorCase:
    name: str
    p: np.ndarray
    r: np.ndarray
    v: np.ndarray
    gamma: float


def operator_cases():
    """Small actual MDP arrays, including asymmetric actions and zero support."""
    cases = []
    for seed, (states, actions) in enumerate(((2, 2), (3, 2), (4, 3), (5, 4)), 701):
        rng = np.random.default_rng(seed)
        p = rng.dirichlet(np.ones(states), size=(states, actions))
        r, v = rng.uniform(size=p.shape), rng.normal(size=states)
        cases.append(OperatorCase(f"dense-{states}-{actions}", p, r, v, .97))
        sparse = p.copy()
        sparse[..., 0] = 0
        sparse /= sparse.sum(-1, keepdims=True)
        cases.append(OperatorCase(f"sparse-{states}-{actions}", sparse, r, v, 1.))
    for probability in (.1, .5, .9):
        env = HardInstance(probability)
        cases.append(OperatorCase(f"hard-{probability}", env.transition,
                                  env.reward, np.array([1., -.4]), .8))
    p = np.broadcast_to([[.4, .6], [.5, .5]], (2, 2, 2)).copy()
    cases.append(OperatorCase("mixed-policy", p, np.broadcast_to([0., 1.], p.shape),
                              np.zeros(2), 1.))
    p = np.broadcast_to([[.3, .3, .4, 0.], [0., .2, .3, .5]], (4, 2, 4)).copy()
    r = np.broadcast_to([[0., 0., 1., -1.], [2., .5, .5, 1.]], p.shape)
    cases.append(OperatorCase("tied-minima", p, r, np.zeros(4), 0.))
    cases.append(OperatorCase("constant", p, np.full(p.shape, .4), np.ones(4), .99))
    p = np.broadcast_to([[1., 0.], [0., 1.]], (2, 2, 2)).copy()
    cases.append(OperatorCase("deterministic", p, np.broadcast_to([1., 0.], p.shape),
                              np.array([.2, -.3]), 1.))
    # Widely separated nominal probabilities exercise the small-radius path.
    p = np.broadcast_to([[1e-6, .2, .799999], [.4, .599999, 1e-6]], (3, 2, 3)).copy()
    r = np.broadcast_to([[.1, .8, .4], [.9, .2, .3]], p.shape)
    cases.append(OperatorCase("rare-state", p, r, np.array([.2, -.1, .5]), .99))
    return cases


def evaluate(module, case, spec, legacy=False):
    start = perf_counter()
    try:
        if legacy:
            low, high, gap = module.general_backup_bounds(
                case.v, case.p, case.r, case.gamma, spec, oracle_tol=DUAL_TOL)
            value = (low + high) / 2
        else:
            # The frozen dual module retains its historical API.
            operator = (module.robust_bellman_operator if module is working
                        else module.robust_bellman_backup)
            value = operator(
                case.v, case.p, case.r, case.gamma, spec, dual_tol=DUAL_TOL)
            gap = None
        if not np.isfinite(value).all():
            raise RuntimeError("nonfinite Bellman value")
        return {"value": value.tolist(), "gap": gap, "seconds": perf_counter()-start}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "seconds": perf_counter()-start}


def compare(output):
    legacy, dual = load_reference("legacy"), load_reference("dual")
    records, summary = [], []
    for model in MODELS:
        group = []
        for case in operator_cases():
            for radius in RADII:
                spec = working.make_spec(model, radius)
                record = {"model": model, "case": case.name, "radius": radius,
                          "gamma": case.gamma, "states": len(case.v), "actions": case.p.shape[1]}
                for name, module in (("legacy", legacy), ("dual", dual), ("working", working)):
                    record[name] = evaluate(module, case, spec, name == "legacy")
                for name in ("legacy", "working"):
                    if "value" in record[name] and "value" in record["dual"]:
                        difference = float(np.max(np.abs(
                            np.array(record[name]["value"]) - record["dual"]["value"])))
                        record[f"{name}_dual_difference"] = difference
                group.append(record)
        item = {"model": model, "cases": len(group)}
        for name in ("legacy", "dual", "working"):
            item[f"{name}_failures"] = sum("error" in row[name] for row in group)
            item[f"{name}_seconds"] = sum(row[name]["seconds"] for row in group)
        for name in ("legacy", "working"):
            diffs = [row[f"{name}_dual_difference"] for row in group
                     if f"{name}_dual_difference" in row]
            item[f"{name}_max_difference"] = max(diffs, default=None)
            item[f"{name}_mismatches"] = sum(diff > COMPARISON_ATOL for diff in diffs)
        summary.append(item)
        records.extend(group)
        print(json.dumps(item), flush=True)
    independent = []
    for seed in (141, 142, 143):
        rng = np.random.default_rng(seed)
        p = rng.dirichlet(np.ones(3)*2, size=(3, 2))
        r, v = rng.uniform(size=p.shape), rng.normal(size=3)
        case = OperatorCase(f"primal-seed-{seed}", p, r, v, .9)
        for radius in (.001, .05, .4):
            for model in MODELS:
                independent.append(compare_primal(case, working.make_spec(model, radius)))
    case = next(case for case in operator_cases() if case.name == "sparse-5-4")
    independent.append(compare_primal(case, working.make_spec("s_fk", 1e-8)))
    report = {"legacy_revision": legacy.revision, "dual_revision": dual.revision,
              "working_source_sha256": hashlib.sha256(Path(working.__file__).read_bytes()).hexdigest(),
              "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
              "dual_tol": DUAL_TOL, "comparison_atol": COMPARISON_ATOL,
              "summary": summary, "records": records, "independent_primal": independent}
    output.mkdir(parents=True, exist_ok=True)
    (output / "operators.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def compare_primal(case, spec):
    record = {"case": case.name, "model": spec.name, "radius": spec.radius}
    try:
        primal = primal_bellman_operator(case.v, case.p, case.r, case.gamma, spec)
        record["primal_value"] = primal.tolist()
        for label, module in (("legacy", load_reference("legacy")),
                              ("dual", load_reference("dual")), ("working", working)):
            record[label] = evaluate(module, case, spec, label == "legacy")
            if "value" in record[label]:
                record[f"{label}_primal_difference"] = float(np.max(np.abs(record[label]["value"]-primal)))
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("validation/results"))
    report = compare(parser.parse_args().output)
    failed = any(row[f"{name}_failures"] for row in report["summary"]
                 for name in ("legacy", "dual", "working"))
    failed |= any(row[f"{name}_mismatches"] for row in report["summary"] for name in ("legacy", "working"))
    failed |= any("error" in row or row.get("working_primal_difference", float("inf")) > COMPARISON_ATOL
                  for row in report["independent_primal"])
    raise SystemExit(1 if failed else 0)
