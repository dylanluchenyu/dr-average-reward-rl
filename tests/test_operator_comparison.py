import ast
from pathlib import Path
import subprocess

import numpy as np
import pytest

import robust_bellman as bellman
from validation.compare_operators import MODELS, RADII, operator_cases
from validation.primal_reference import primal_bellman_operator
from validation.references import load_reference
from environments import make_garnet


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("radius", RADII)
@pytest.mark.parametrize("case", operator_cases(), ids=lambda case: case.name)
def test_specialized_matches_frozen_dual_and_historical_operator(model, radius, case):
    spec = bellman.make_spec(model, radius)
    actual = bellman.robust_bellman_operator(case.v, case.p, case.r, case.gamma, spec)
    expected = load_reference("dual").robust_bellman_backup(
        case.v, case.p, case.r, case.gamma, spec)
    low, high, _ = load_reference("legacy").general_backup_bounds(
        case.v, case.p, case.r, case.gamma, spec)
    np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=0)
    np.testing.assert_array_equal(actual, (low+high)/2)


def executable_function_trees(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and ast.get_docstring(node, clean=False) is not None):
            node.body = node.body[1:]
    return {node.name: ast.dump(node) for node in tree.body if isinstance(node, ast.FunctionDef)}


def test_fast_helpers_are_the_validated_historical_implementation():
    legacy = load_reference("legacy")
    source = subprocess.check_output(
        ["git", "show", f"{legacy.revision}:robust_bellman.py"], text=True,
        cwd=Path(bellman.__file__).parent)
    original = executable_function_trees(source)
    current = executable_function_trees(Path(bellman.__file__).read_text())
    for name in ("_tv_row_bounds", "_kl_row_bounds", "_projection", "_fk_row_bounds", "_s_row_bounds"):
        assert current[name] == original[name], name


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("radius", [.001, .05, .4])
@pytest.mark.parametrize("seed", [141, 142, 143])
def test_specialized_against_independent_primal(model, radius, seed):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(3)*2, size=(3, 2))
    r = rng.uniform(size=p.shape)
    v = rng.normal(size=3)
    spec = bellman.make_spec(model, radius)
    expected = primal_bellman_operator(v, p, r, .9, spec)
    actual = bellman.robust_bellman_operator(v, p, r, .9, spec)
    np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=0)


def test_small_radius_s_f2_discrepancy_is_resolved_by_primal():
    case = next(case for case in operator_cases() if case.name == "sparse-5-4")
    spec = bellman.make_spec("s_fk", 1e-8)
    expected = primal_bellman_operator(case.v, case.p, case.r, case.gamma, spec)
    actual = bellman.robust_bellman_operator(case.v, case.p, case.r, case.gamma, spec)
    np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=0)


@pytest.mark.parametrize("model", MODELS)
def test_batching_does_not_couple_different_states(model):
    rng = np.random.default_rng(721)
    p = rng.dirichlet(np.ones(3), size=(3, 2))
    z = rng.uniform(size=p.shape)
    spec = bellman.make_spec(model, .04)
    actual = bellman.robust_bellman_operator(np.zeros(3), p, z, 1., spec)
    for s in range(3):
        repeated_p = np.broadcast_to(p[s], p.shape)
        repeated_z = np.broadcast_to(z[s], z.shape)
        expected = bellman.robust_bellman_operator(np.zeros(3), repeated_p, repeated_z, 1., spec)
        np.testing.assert_allclose(expected, actual[s], atol=1e-10, rtol=0)


@pytest.mark.parametrize("model", MODELS)
def test_translation_and_positive_scaling(model):
    rng = np.random.default_rng(145)
    p = rng.dirichlet(np.ones(4), size=(4, 3))
    r, v = rng.uniform(size=p.shape), rng.normal(size=4)
    spec = bellman.make_spec(model, .03)
    original = bellman.robust_bellman_operator(v, p, r, .9, spec)
    translated = bellman.robust_bellman_operator(v+10000, p, r, .9, spec)
    scaled = bellman.robust_bellman_operator(v*3, p, r*3, .9, spec)
    np.testing.assert_allclose(translated, original+9000, atol=1e-9, rtol=0)
    np.testing.assert_allclose(scaled, 3*original, atol=2e-10, rtol=0)


@pytest.mark.parametrize("model", MODELS)
def test_complete_small_mdp_solutions_match_dual_revision(model):
    env = make_garnet(3, 2, 1801)
    p, r = env["P"], env["R"]
    spec = bellman.make_spec(model, .01 if model.endswith(("kl", "fk")) else .1)
    dual = load_reference("dual")
    params = dict(tolerance=1e-9, dual_tol=1e-10)
    actual = bellman.solve_robust_discounted_value(p, r, .9, spec, **params)
    expected = dual.solve_robust_discounted_value(p, r, .9, spec, **params)
    assert actual.converged and expected.converged
    np.testing.assert_allclose(actual.value, expected.value, atol=2e-8, rtol=0)
    actual = bellman.solve_robust_average_reward(p, r, spec, **params)
    expected = dual.solve_robust_average_reward(p, r, spec, **params)
    assert actual.converged and expected.converged
    assert abs(actual.gain-expected.gain) < 2e-8
    np.testing.assert_allclose(actual.bias, expected.bias, atol=2e-8, rtol=0)
