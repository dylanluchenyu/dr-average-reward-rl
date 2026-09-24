import json
from pathlib import Path

import numpy as np
import pytest

from environments import HardInstance, build_cases
from results import MODEL_ORDER
from robust_bellman import (make_spec, robust_bellman_operator,
                            solve_robust_average_reward, solve_robust_discounted_value)
from run import build_model_specs, load_cases
from sampling import sample_kernel
from seeding import sampling_seed
from validation.primal_reference import primal_bellman_operator

ROOT = Path(__file__).resolve().parents[1]
STAY_PROBABILITIES = (.2, .5, .8)


def hard_config():
    return json.loads((ROOT / "configs/hard-instance.json").read_text())


@pytest.mark.parametrize("stay", STAY_PROBABILITIES)
def test_exact_transition_reward_and_cases(stay):
    cases = build_cases(hard_config()["environment"])
    assert [c["case_id"] for c in cases] == ["p=0.2", "p=0.5", "p=0.8"]
    case = next(c for c in cases if c["hard_p"] == stay)
    p, r = case["arrays"]["P"], case["arrays"]["R"]
    assert case["case_id"] == f"p={stay:g}" and case["instance_seed"] == ""
    np.testing.assert_array_equal(p, [
        [[stay, 1-stay, 0.], [stay, 0., 1-stay]],
        [[0., 1., 0.], [0., 0., 1.]],
        [[0., 0., 1.], [0., 1., 0.]],
    ])
    np.testing.assert_array_equal(r, np.repeat(
        np.asarray([[0., 0.], [1., 5/6], [1., 5/6]])[:, :, None], 3, axis=2))
    assert r.min() == 0 and r.max() == 1
    np.testing.assert_array_equal(p.sum(-1), 1.)
    np.testing.assert_array_equal(p[0, :, 0], stay)
    np.testing.assert_array_equal(p[1:, :, 0], 0.)
    assert p[1, 1, 2] == p[2, 1, 1] == 1
    assert p[1, 0, 1] == p[2, 0, 2] == 1


@pytest.mark.parametrize("stay", STAY_PROBABILITIES)
def test_sampling_preserves_structural_zeros_and_deterministic_core(stay):
    p = HardInstance(stay_probability=stay).transition
    for n in (10, 1000):
        empirical, counts = sample_kernel(p, n, 123)
        np.testing.assert_array_equal(counts.sum(-1), n)
        np.testing.assert_array_equal(counts[p == 0], 0)
        np.testing.assert_array_equal(empirical[1:], p[1:])
        np.testing.assert_array_equal(counts, sample_kernel(p, n, 123)[1])


@pytest.mark.parametrize("model", MODEL_ORDER)
@pytest.mark.parametrize("stay", STAY_PROBABILITIES)
def test_zero_radius_solutions_match_closed_form(model, stay):
    env, gamma = HardInstance(stay_probability=stay), .97
    spec = make_spec(model, 0.)
    params = dict(tolerance=1e-9, dual_tol=1e-10)
    discounted = solve_robust_discounted_value(env.transition, env.reward, gamma, spec, **params)
    core = 1/(1-gamma)
    expected = [(1-stay)*gamma*core/(1-stay*gamma), core, core]
    assert discounted.converged and discounted.residual <= params["tolerance"]
    np.testing.assert_allclose(discounted.value, expected, atol=4e-8, rtol=0)
    average = solve_robust_average_reward(env.transition, env.reward, spec, **params)
    assert average.converged and average.gain == pytest.approx(1., abs=1e-9)
    np.testing.assert_allclose(average.bias, [0., 1/(1-stay), 1/(1-stay)], atol=1e-8, rtol=0)


@pytest.mark.parametrize("model", MODEL_ORDER)
@pytest.mark.parametrize("stay", STAY_PROBABILITIES)
def test_sparse_operator_matches_independent_primal(model, stay):
    config, env = hard_config(), HardInstance(stay_probability=stay)
    spec = next(s for s in build_model_specs(config, env.transition) if s.name == model)
    value = np.array([-4., .7, 2.])
    actual = robust_bellman_operator(value, env.transition, env.reward, .97, spec)
    expected = primal_bellman_operator(value, env.transition, env.reward, .97, spec)
    np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=0)


@pytest.mark.parametrize("stay", STAY_PROBABILITIES)
def test_divergence_radii_meet_manuscript_basic_assumption(stay):
    config, env = hard_config(), HardInstance(stay_probability=stay)
    p = env.transition
    p_min = p[p > 0].min()
    for spec in build_model_specs(config, p):
        zeta = 2 if spec.rectangularity == "S" else 1
        if spec.uncertainty == "kl":
            assert spec.radius < -np.log1p(-p_min)/zeta
        elif spec.uncertainty == "fk":
            assert spec.radius < p_min/(2*zeta)


@pytest.mark.parametrize("stay", (*STAY_PROBABILITIES, .9))
def test_tv_cost_to_make_state_zero_absorbing(stay):
    p = HardInstance(stay_probability=stay).transition
    q = p.copy()
    q[0, :, :] = [1., 0., 0.]
    costs = .5*np.abs(q-p).sum(-1)
    assert costs.max() == pytest.approx(1-stay)
    assert costs.sum(-1).max() == pytest.approx(2*(1-stay))
    assert (costs.max() <= .1+1e-14) == (stay == .9)
    assert (costs.sum(-1).max() <= 2*.1+1e-14) == (stay == .9)


@pytest.mark.parametrize("model", MODEL_ORDER)
def test_reward_normalization_is_uniform_affine_transform(model):
    env, config, gamma = HardInstance(), hard_config(), .9
    spec = next(s for s in build_model_specs(config, env.transition) if s.name == model)
    original_reward = np.repeat(
        np.asarray([[-5., -5.], [1., 0.], [1., 0.]])[:, :, None], 3, axis=2)
    np.testing.assert_array_equal(env.reward, (original_reward+5)/6)
    value = np.array([-4., .7, 2.])
    original = robust_bellman_operator(value, env.transition, original_reward, gamma, spec)
    transformed = robust_bellman_operator(
        value/6+5/(6*(1-gamma)), env.transition, env.reward, gamma, spec)
    np.testing.assert_allclose(transformed, original/6+5/(6*(1-gamma)), atol=1e-10, rtol=0)


def test_sampling_seeds_distinguish_p_and_do_not_depend_on_case_order():
    env = hard_config()["environment"]
    seeds = {c["case_id"]: sampling_seed(20260828, c, 1000, 0) for c in build_cases(env)}
    assert len(set(seeds.values())) == 3
    reversed_env = {**env, "p_values": list(reversed(env["p_values"]))}
    assert seeds == {c["case_id"]: sampling_seed(20260828, c, 1000, 0) for c in build_cases(reversed_env)}


def test_saved_hard_rewards_and_obsolete_two_state_cache_are_checked(tmp_path):
    config = hard_config()
    previous, current = tmp_path / "previous", tmp_path / "current"
    previous.mkdir()
    current.mkdir()
    cases, _ = load_cases(config, previous)
    assert len(cases) == 3 and cases[0]["arrays"]["R"].min() == 0
    load_cases(config, current, previous)
    with np.load(previous / "instance.npz", allow_pickle=False) as saved:
        arrays = {k: saved[k].copy() for k in saved.files}
    arrays["R"][0, 0, 0, 0] = .5
    np.savez_compressed(previous / "instance.npz", **arrays)
    with pytest.raises(ValueError, match="configured three-state"):
        load_cases(config, current, previous)
    arrays["environment_config"] = np.asarray(json.dumps(
        {"type": "hard", "states": 2, "actions": 2, "p_values": [.1, .5, .9]}))
    np.savez_compressed(previous / "instance.npz", **arrays)
    with pytest.raises(ValueError, match="environment differs"):
        load_cases(config, current, previous)
