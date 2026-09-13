"""用真实小环境验证统一入口的落盘、索引、聚合、自动作图及失败保护。"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from environments import case_definitions
from results import RAW_FIELDS, _bootstrap_mean_intervals, _plot_curve, _slope_label, plot_results, plt, read_csv, summarize
from run import DATA_FILES, execute, validate_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def experiments(tmp_path_factory):
    base = tmp_path_factory.mktemp("unified-pipeline")
    runs = {}
    for preset in ("hard-instance", "large-scale"):
        config = json.loads((ROOT / "configs" / f"{preset}.json").read_text())
        config["sampling"].update(n_values=[100, 1000, 10000], replicates=2, workers=1)
        config["statistics"]["fit_min_n"] = 100
        if preset == "hard-instance":
            config["environment"]["p_values"] = [.5]
            config["sampling"]["n_values"] = [100, 1000, 10000, 100000]
            config["statistics"]["fit_min_n"] = 1000
        else:
            config["environment"].update(states=3, actions=2)
        output = base / preset
        execute(config, output)
        runs[preset] = config, output
    return runs


@pytest.mark.parametrize("preset", ["hard-instance", "large-scale"])
def test_full_vectors_counts_errors_and_shared_schema(experiments, preset):
    config, output = experiments[preset]
    data = output / "data"
    assert {p.name for p in data.iterdir()} == DATA_FILES
    assert {p.name for p in (output / "graph").iterdir()} == {f"{model}.png" for model in config["models"]}
    raw = read_csv(data / "raw_results.csv")
    summary = read_csv(data / "summary_results.csv")
    assert list(raw[0]) == RAW_FIELDS
    kernels = len(config["sampling"]["n_values"]) * config["sampling"]["replicates"]
    assert len(raw) == kernels * 8
    assert len(summary) == len(config["sampling"]["n_values"]) * 8
    assert not any("ci95" in field for field in summary[0])
    metadata = json.loads((data / "metadata.json").read_text())
    assert metadata["schema_version"] == 2
    assert metadata["bellman_method"] == "validated_specialized_bellman_operator"
    assert not {"gain_lower", "gain_upper", "oracle_gap", "average_oracle_gap", "error_numerical_bound"} & set(raw[0])
    assert set(metadata["source_hashes"]) == {
        "run.py", "environments.py", "robust_bellman.py", "sampling.py", "seeding.py", "results.py",
    }
    for name, checksum in metadata["source_hashes"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == checksum
    env = config["environment"]
    with np.load(data / "samples.npz", allow_pickle=False) as samples:
        assert samples["counts"].shape == (kernels, env["states"], env["actions"], env["states"])
        assert samples["scaled_value"].shape == (kernels, 8, env["states"])
        for row in raw:
            i, j = int(row["sample_index"]), int(row["model_index"])
            np.testing.assert_array_equal(samples["counts"][i].sum(-1), int(row["n"]))
            assert int(samples["seed"][i]) == int(row["seed"])
            assert samples["model_names"][j] == row["model"]
            vector = samples["scaled_value"][i, j]
            assert float(row["error"]) == np.max(np.abs(vector - float(row["gain_true"])))
            assert int(row["total_samples"]) == int(row["n"]) * env["states"] * env["actions"]
    for point in summary:
        errors = [float(r["error"]) for r in raw if r["model"] == point["model"] and r["n"] == point["n"]]
        assert float(point["mean_error"]) == np.mean(errors)
        assert float(point["sample_std"]) == np.std(errors, ddof=1)


def _data_hashes(output):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (output / "data").iterdir()}


@pytest.mark.parametrize("preset", ["hard-instance", "large-scale"])
def test_full_range_fit_lines_and_seed_free_garnet_legend(experiments, preset):
    config, output = experiments[preset]
    rows = read_csv(output / "data" / "summary_results.csv")
    case = case_definitions(config["environment"])[0]
    for model in config["models"]:
        curve = sorted([r for r in rows if r["model"] == model], key=lambda r: int(r["n"]))
        fig, ax = plt.subplots()
        try:
            points, band, fitted = _plot_curve(ax, curve, case, 0, config)
            assert band is None
            ns = np.asarray(config["sampling"]["n_values"])
            np.testing.assert_array_equal(points.get_xdata(), ns)
            np.testing.assert_array_equal(points.get_ydata(), [float(r["mean_error"]) for r in curve])
            assert fitted.get_xdata()[0] == ns[0] and fitted.get_xdata()[-1] == ns[-1]
            np.testing.assert_allclose(fitted.get_ydata(),
                np.exp(float(curve[0]["intercept"])) * fitted.get_xdata()**float(curve[0]["slope"]))
            labels = ax.get_legend_handles_labels()[1]
            if preset == "hard-instance":
                assert ns[0] < int(curve[0]["fit_min_n"])
                assert fitted.get_color() == points.get_color()
                assert labels == [f"{case['case_id']}, {_slope_label(float(curve[0]['slope']))}"]
            else:
                assert fitted.get_color() == "black"
                assert labels == ["mean error", _slope_label(float(curve[0]["slope"]))]
                assert all("seed" not in label for label in labels)
        finally:
            plt.close(fig)


@pytest.mark.parametrize("preset", ["hard-instance", "large-scale"])
def test_plot_curve_draws_bootstrap_ci_from_raw_rows(experiments, preset):
    config, output = experiments[preset]
    summary = read_csv(output / "data" / "summary_results.csv")
    raw = read_csv(output / "data" / "raw_results.csv")
    intervals = _bootstrap_mean_intervals(raw, config)
    case = case_definitions(config["environment"])[0]
    curve = sorted([r for r in summary if r["model"] == "sa_kl"], key=lambda r: int(r["n"]))
    fig, ax = plt.subplots()
    try:
        points, band, fitted = _plot_curve(ax, curve, case, 0, config, intervals)
        assert points is not None and fitted is not None
        assert band is not None
        labels = ax.get_legend_handles_labels()[1]
        assert all("CI" not in label for label in labels)
    finally:
        plt.close(fig)


def test_plot_results_has_no_axes_titles(experiments, monkeypatch, tmp_path):
    config, output = experiments["large-scale"]
    saved_titles = []

    def capture_savefig(self, *args, **kwargs):
        saved_titles.extend(ax.get_title() for ax in self.axes)

    monkeypatch.setattr(plt.Figure, "savefig", capture_savefig)
    plot_results(output / "data", tmp_path / "graph", config)
    assert saved_titles
    assert set(saved_titles) == {""}


def test_failed_recompute_preserves_previous_results(experiments):
    config, output = experiments["hard-instance"]
    before = _data_hashes(output)
    changed = deepcopy(config)
    changed["solver"]["max_iterations"] = 1
    with pytest.raises(RuntimeError, match="population solve failed"):
        execute(changed, output)
    assert _data_hashes(output) == before
    failed = list(output.parent.glob("hard-instance-failed-*"))
    assert len(failed) == 1
    assert json.loads((failed[0] / "data" / "metadata.json").read_text())["status"] == "failed"


def test_cached_instance_and_parallel_order_are_reproducible(experiments, tmp_path):
    config, original = experiments["hard-instance"]
    output = tmp_path / "parallel"
    shutil.copytree(original, output)
    instance_before = (output / "data" / "instance.npz").read_bytes()
    raw_before = (output / "data" / "raw_results.csv").read_bytes()
    changed = deepcopy(config)
    changed["sampling"]["workers"] = 2
    execute(changed, output)
    assert (output / "data" / "instance.npz").read_bytes() == instance_before
    assert (output / "data" / "raw_results.csv").read_bytes() == raw_before


def test_missing_or_duplicated_trials_cannot_be_hidden(experiments):
    config, output = experiments["large-scale"]
    raw = read_csv(output / "data" / "raw_results.csv")
    with pytest.raises(ValueError, match="incomplete or duplicated"):
        summarize(raw[:-1], config)
    with pytest.raises(ValueError, match="incomplete or duplicated"):
        summarize(raw + [raw[0]], config)


def test_both_presets_produce_identical_column_sets(experiments):
    for name in ("raw_results.csv", "summary_results.csv", "slope_results.csv"):
        headers = [list(read_csv(output / "data" / name)[0]) for _, output in experiments.values()]
        assert headers[0] == headers[1]


@pytest.mark.parametrize("field,value", [("states", 3), ("actions", 0)])
def test_invalid_hard_dimensions_fail_before_running(field, value):
    config = json.loads((ROOT / "configs" / "hard-instance.json").read_text())
    config["environment"][field] = value
    with pytest.raises(ValueError):
        validate_config(config)
