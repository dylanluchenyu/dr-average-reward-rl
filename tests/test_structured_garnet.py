from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

from environments import build_cases, make_garnet, make_weakly_communicating_garnet
from results import MODEL_ORDER
from robust_bellman import robust_bellman_operator
from run import build_model_specs, load_cases, validate_config
from sampling import sample_kernel
from seeding import sampling_seed
from validation.primal_reference import primal_bellman_operator

ROOT = Path(__file__).resolve().parents[1]


def large_config():
    return json.loads((ROOT / "configs/large-scale.json").read_text())


def closed_classes(kernel):
    adjacency = kernel > 0
    _, labels = connected_components(adjacency, directed=True, connection="strong")
    return {frozenset(np.flatnonzero(labels == label)) for label in np.unique(labels)
            if not adjacency[np.ix_(labels == label, labels != label)].any()}


@pytest.mark.parametrize("seed", [20260828, 20260829, 123])
def test_structured_support_mass_and_policy_witnesses(seed):
    env = large_config()["environment"]
    p = make_weakly_communicating_garnet(env, seed)["P"]
    assert p.shape == (20, 30, 20)
    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-14, rtol=0)
    assert (p >= 0).all() and np.isfinite(p).all()
    expected_support = np.zeros_like(p, dtype=bool)
    expected_support[:4] = True
    expected_support[4:12, :15, 4:12] = True
    expected_support[12:, :15, 12:] = True
    expected_support[4:, 15:, 4:] = True
    np.testing.assert_array_equal(p > 0, expected_support)
    assert np.count_nonzero(p == 0) == 3840
    np.testing.assert_allclose(p[:4, :, :4].sum(-1), .5, atol=1e-14, rtol=0)
    np.testing.assert_allclose(p[:4, :, 4:].sum(-1), .5, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(p[4:, :, :4], 0)
    assert p[p > 0].min() >= .5*.2/16
    assert closed_classes(p[:, 15]) == {frozenset(range(4, 20))}
    assert closed_classes(p[:, 0]) == {frozenset(range(4, 12)), frozenset(range(12, 20))}
    for s in range(20):
        assert np.unique(p[s, :15], axis=0).shape[0] == 15
        assert np.unique(p[s, 15:], axis=0).shape[0] == 15


@pytest.mark.parametrize("seed", [20260828, 20260829])
def test_reward_stream_is_exactly_preserved_and_independent_of_structure(seed):
    env = large_config()["environment"]
    original = make_garnet(env["states"], env["actions"], seed)
    structured = make_weakly_communicating_garnet(env, seed)
    repeated = make_weakly_communicating_garnet(env, seed)
    changed = make_weakly_communicating_garnet({**env, "uniform_mix": .4,
                                               "transient_stay_probability": .8}, seed)
    for name in original:
        np.testing.assert_array_equal(structured[name], repeated[name])
        if name != "P":
            np.testing.assert_array_equal(structured[name], original[name])
            np.testing.assert_array_equal(changed[name], original[name])
    assert not np.array_equal(original["P"], structured["P"])
    assert structured["R"].min() == 0 and structured["R"].max() == 1


def test_model_radii_and_sampling_remain_population_based_and_unsmoothed():
    config = large_config()
    case = build_cases(config["environment"])[0]
    p = case["arrays"]["P"]
    minimum = p[p > 0].min()
    specs = build_model_specs(config, p)
    for spec in specs:
        zeta = 30 if spec.rectangularity == "S" else 1
        if spec.uncertainty == "kl":
            assert spec.radius == pytest.approx(-.5*np.log1p(-minimum)/zeta)
        elif spec.uncertainty == "fk":
            assert spec.radius == pytest.approx(minimum/(4*zeta))
        else:
            assert spec.radius == .1
    for n in (100, 100000):
        for family, base_seed in config["sampling"]["family_seeds"].items():
            seed = sampling_seed(base_seed, case, n, 0)
            empirical, counts = sample_kernel(p, n, seed)
            np.testing.assert_array_equal(counts.sum(-1), n)
            np.testing.assert_array_equal(counts[p == 0], 0)
            np.testing.assert_array_equal(empirical, counts/n)
            np.testing.assert_array_equal(counts, sample_kernel(p, n, seed)[1])


@pytest.mark.parametrize("model", MODEL_ORDER)
def test_structured_sparse_operator_matches_independent_primal(model):
    config = large_config()
    config["environment"].update(config["smoke"]["environment"])
    case = build_cases(config["environment"])[0]
    p, r = case["arrays"]["P"], case["arrays"]["R"]
    value = np.array([-.8, .3, 1.4, -.2, .7])
    spec = next(s for s in build_model_specs(config, p) if s.name == model)
    actual = robust_bellman_operator(value, p, r, .97, spec)
    expected = primal_bellman_operator(value, p, r, .97, spec)
    np.testing.assert_allclose(actual, expected, atol=2e-8, rtol=0)


@pytest.mark.parametrize("field,value", [
    ("transient_states", []), ("transient_states", [0, 1, 2, 4]),
    ("transient_states", [False, 1, 2, 3]), ("transient_states", [0, 1, 2, 30]),
    ("core_groups", []), ("core_groups", [list(range(4, 20))]),
    ("core_groups", [list(range(4, 20)), []]), ("core_groups", [[4, 5], [5, 6]]),
    ("local_actions", 0), ("local_actions", 30), ("local_actions", True),
    ("transient_stay_probability", 0), ("transient_stay_probability", 1),
    ("transient_stay_probability", float("nan")), ("transient_stay_probability", True),
    ("uniform_mix", 0), ("uniform_mix", 1), ("uniform_mix", float("inf")),
    ("states", 2), ("actions", 1),
])
def test_invalid_structure_is_rejected_before_running(field, value):
    config = large_config()
    config["environment"][field] = value
    with pytest.raises(ValueError):
        validate_config(config)


def test_smoke_partition_remains_weakly_communicating_and_non_unichain():
    config = large_config()
    config["environment"].update(config["smoke"]["environment"])
    validate_config(config)
    p = build_cases(config["environment"])[0]["arrays"]["P"]
    assert p.shape == (5, 3, 5)
    assert closed_classes(p[:, 1]) == {frozenset((1, 2, 3, 4))}
    assert closed_classes(p[:, 0]) == {frozenset((1, 2)), frozenset((3, 4))}


@pytest.mark.parametrize("array", ["P", "R"])
def test_saved_structured_arrays_cannot_be_silently_replaced(tmp_path, array):
    config = large_config()
    config["environment"].update(config["smoke"]["environment"])
    previous, current = tmp_path/"previous", tmp_path/"current"
    previous.mkdir()
    current.mkdir()
    load_cases(config, previous)
    load_cases(config, current, previous)
    with np.load(previous/"instance.npz", allow_pickle=False) as saved:
        arrays = {name: saved[name].copy() for name in saved.files}
    if array == "P":
        arrays["P"][0, 1, 0] = [0, 0, 0, .5, .5]
    else:
        arrays["R"][0, 1, 0, 0] = 1-arrays["R"][0, 1, 0, 0]
    np.savez_compressed(previous/"instance.npz", **arrays)
    with pytest.raises(ValueError, match="structured Garnet differs"):
        load_cases(config, current, previous)


def test_old_dense_garnet_cache_is_not_reused(tmp_path):
    config = large_config()
    old = deepcopy(config)
    old["environment"] = {k: v for k, v in config["environment"].items()
                          if k in ("type", "states", "actions", "instance_seeds")}
    old["environment"]["type"] = "garnet"
    previous, current = tmp_path/"previous", tmp_path/"current"
    previous.mkdir()
    current.mkdir()
    load_cases(old, previous)
    with pytest.raises(ValueError, match="environment differs"):
        load_cases(config, current, previous)
