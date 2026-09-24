"""Exact Figure 2(b) environment and negative-reward / sparse-kernel regressions."""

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
from validation.primal_reference import primal_bellman_operator

ROOT = Path(__file__).resolve().parents[1]


def hard_config():
    return json.loads((ROOT / "configs/hard-instance.json").read_text())


def test_exact_transition_reward_and_single_case():
    case, = build_cases(hard_config()["environment"])
    p, r = case["arrays"]["P"], case["arrays"]["R"]
    assert case["case_id"] == "weakly-communicating"
    assert case["hard_p"] == case["instance_seed"] == ""
    np.testing.assert_array_equal(p, [
        [[.9, .1, 0.], [.9, 0., .1]],
        [[0., 1., 0.], [0., 0., 1.]],
        [[0., 0., 1.], [0., 1., 0.]],
    ])
    np.testing.assert_array_equal(r, np.repeat(
        np.asarray([[-5., -5.], [1., 0.], [1., 0.]])[:, :, None], 3, axis=2))
    np.testing.assert_array_equal(p.sum(-1), 1.)
    # Every action leaves 0 with probability .1; the core cannot return to 0.
    np.testing.assert_array_equal(p[0, :, 0], .9)
    np.testing.assert_array_equal(p[1:, :, 0], 0.)
    assert p[1, 1, 2] == p[2, 1, 1] == 1  # dashed connects the core
    assert p[1, 0, 1] == p[2, 0, 2] == 1  # solid induces two recurrent classes


def test_sampling_preserves_structural_zeros_and_deterministic_core():
    p = HardInstance().transition
    for n in (10, 1000):
        empirical, counts = sample_kernel(p, n, 123)
        np.testing.assert_array_equal(counts.sum(-1), n)
        np.testing.assert_array_equal(counts[p == 0], 0)
        np.testing.assert_array_equal(empirical[1:], p[1:])
        np.testing.assert_array_equal(counts, sample_kernel(p, n, 123)[1])


@pytest.mark.parametrize("model", MODEL_ORDER)
def test_zero_radius_solutions_match_closed_form(model):
    env, gamma = HardInstance(), .97
    spec = make_spec(model, 0.)
    params = dict(tolerance=1e-9, dual_tol=1e-10)
    discounted = solve_robust_discounted_value(env.transition, env.reward, gamma, spec, **params)
    # V(1)=V(2)=1/(1-gamma); V(0)=-5+gamma*(.9*V(0)+.1*V(1)).
    core = 1/(1-gamma)
    expected = [(-5+.1*gamma*core)/(1-.9*gamma), core, core]
    assert discounted.converged and discounted.residual <= params["tolerance"]
    np.testing.assert_allclose(discounted.value, expected, atol=4e-8, rtol=0)
    average = solve_robust_average_reward(env.transition, env.reward, spec, **params)
    assert average.converged and average.gain == pytest.approx(1., abs=1e-9)
    np.testing.assert_allclose(average.bias, [0., 60., 60.], atol=1e-8, rtol=0)


@pytest.mark.parametrize("model", MODEL_ORDER)
def test_sparse_negative_reward_operator_matches_independent_primal(model):
    config, env = hard_config(), HardInstance()
    spec = next(s for s in build_model_specs(config, env.transition) if s.name == model)
    value = np.array([-4., .7, 2.])
    actual = robust_bellman_operator(value, env.transition, env.reward, .97, spec)
    expected = primal_bellman_operator(value, env.transition, env.reward, .97, spec)
    np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=0)


def test_divergence_radii_meet_manuscript_basic_assumption():
    config, env = hard_config(), HardInstance()
    p = env.transition
    p_min = p[p > 0].min()
    for spec in build_model_specs(config, p):
        zeta = 2 if spec.rectangularity == "S" else 1
        if spec.uncertainty == "kl":
            assert spec.radius < -np.log1p(-p_min)/zeta
        elif spec.uncertainty == "fk":
            assert spec.radius < p_min/(2*zeta)


def test_tv_ball_does_not_preserve_nominal_transience():
    # A feasible kernel makes 0 absorbing under both actions. Do not silently
    # replace ordinary metric balls by support-preserving ambiguity sets.
    p = HardInstance().transition
    q = p.copy()
    q[0, :, :] = [1., 0., 0.]
    costs = .5*np.abs(q-p).sum(-1)
    assert costs.max() == pytest.approx(.1)
    assert costs.sum(-1).max() == pytest.approx(2*.1)


def test_saved_hard_rewards_and_obsolete_two_state_cache_are_checked(tmp_path):
    config = hard_config()
    previous, current = tmp_path / "previous", tmp_path / "current"
    previous.mkdir()
    current.mkdir()
    cases, _ = load_cases(config, previous)
    assert cases[0]["arrays"]["R"].min() == -5
    load_cases(config, current, previous)
    with np.load(previous / "instance.npz", allow_pickle=False) as saved:
        arrays = {k: saved[k].copy() for k in saved.files}
    arrays["R"][0, 0, 0, 0] = 0.
    np.savez_compressed(previous / "instance.npz", **arrays)
    with pytest.raises(ValueError, match="fixed three-state"):
        load_cases(config, current, previous)
    arrays["environment_config"] = np.asarray(json.dumps(
        {"type": "hard", "states": 2, "actions": 2, "p_values": [.1, .5, .9]}))
    np.savez_compressed(previous / "instance.npz", **arrays)
    with pytest.raises(ValueError, match="environment differs"):
        load_cases(config, current, previous)
