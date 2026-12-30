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
from sampling import sample_kernel
from seeding import UNCERTAINTY_FAMILIES, sampling_seed

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("slope,expected", [
    (-.5, "slope = $-0.500$"),
    (-.4961546564130915, "slope = $-0.496$"),
    (-.5030464254513005, "slope = $-0.503$"),
    (.1236, "slope = $0.124$"),
])
def test_slope_label_uses_three_decimal_places(slope, expected):
    assert _slope_label(slope) == expected


@pytest.fixture(scope="module")
def experiments(tmp_path_factory):
    base = tmp_path_factory.mktemp("unified-pipeline")
    runs = {}
    for preset in ("hard-instance", "large-scale"):
        config = json.loads((ROOT / "configs" / f"{preset}.json").read_text())
        config["sampling"].update(n_values=[100, 1000, 10000], replicates=2, workers=1)
        config["statistics"]["fit_min_n"] = 100
        if preset == "hard-instance":
            config["sampling"]["n_values"] = [100, 1000, 10000, 100000]
            config["statistics"]["fit_min_n"] = 1000
        else:
            config["environment"].update(states=3, actions=2, transient_states=[0],
                                         core_groups=[[1], [2]], local_actions=1)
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
    cases = case_definitions(config["environment"])
    kernels = len(cases) * len(config["sampling"]["n_values"]) * config["sampling"]["replicates"]
    assert len(raw) == kernels * 8
    assert len(summary) == len(cases) * len(config["sampling"]["n_values"]) * 8
    assert not any("ci95" in field for field in summary[0])
    metadata = json.loads((data / "metadata.json").read_text())
    assert metadata["schema_version"] == 4
    assert metadata["independent_kernels"] == kernels * 4
    assert metadata["bellman_method"] == "validated_specialized_bellman_operator"
    assert not {"gain_lower", "gain_upper", "oracle_gap", "average_oracle_gap", "error_numerical_bound"} & set(raw[0])
    assert set(metadata["source_hashes"]) == {
        "run.py", "environments.py", "robust_bellman.py", "sampling.py", "seeding.py", "results.py",
    }
    for name, checksum in metadata["source_hashes"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == checksum
    env = config["environment"]
    with np.load(data / "samples.npz", allow_pickle=False) as samples:
        assert samples["counts"].shape == (kernels, 4, env["states"], env["actions"], env["states"])
        assert samples["seed"].shape == (kernels, 4)
        assert samples["family_names"].tolist() == list(UNCERTAINTY_FAMILIES)
        assert samples["scaled_value"].shape == (kernels, 8, env["states"])
        assert samples["nonrobust_scaled_value"].shape == (kernels, 4, env["states"])
        for row in raw:
            i, j = int(row["sample_index"]), int(row["model_index"])
            f = int(row["family_index"])
            np.testing.assert_array_equal(samples["counts"][i, f].sum(-1), int(row["n"]))
            assert int(samples["seed"][i, f]) == int(row["seed"])
            assert samples["family_names"][f] == row["uncertainty"]
            assert int(samples["model_family_index"][j]) == f
            assert samples["model_names"][j] == row["model"]
            vector = samples["scaled_value"][i, j]
            assert float(row["error"]) == np.max(np.abs(vector - float(row["gain_true"])))
            baseline = samples["nonrobust_scaled_value"][i, f]
            assert float(row["nonrobust_error"]) == np.max(np.abs(baseline - float(row["gain_true"])))
            assert float(row["nonrobust_discounted_residual"]) <= config["solver"]["tolerance"]
            assert int(row["total_samples"]) == int(row["n"]) * env["states"] * env["actions"]
        with np.load(data / "instance.npz", allow_pickle=False) as instance:
            populations = instance["P"].copy()
            rewards = instance["R"].copy()
        for i in range(kernels):
            case_index = int(samples["case_index"][i])
            case = {**cases[case_index], "environment": env["type"]}
            population = populations[case_index]
            assert len(set(map(int, samples["seed"][i]))) == 4
            for f, family in enumerate(UNCERTAINTY_FAMILIES):
                seed = sampling_seed(config["sampling"]["family_seeds"][family], case,
                                     int(samples["n"][i]), int(samples["replicate"][i]))
                assert int(samples["seed"][i, f]) == seed
                expected = sample_kernel(population, int(samples["n"][i]), seed)[1]
                np.testing.assert_array_equal(samples["counts"][i, f], expected)
                gamma = 1 - 1 / np.sqrt(int(samples["n"][i]))
                V = samples["nonrobust_scaled_value"][i, f] / (1-gamma)
                empirical = samples["counts"][i, f] / int(samples["n"][i])
                bellman_V = np.sum(empirical * (rewards[case_index] + gamma*V), axis=2).max(1)
                assert np.max(np.abs(bellman_V - V)) <= config["solver"]["tolerance"] + 1e-11
                paired = [r for r in raw if int(r["sample_index"]) == i and r["uncertainty"] == family]
                assert {r["rectangularity"] for r in paired} == {"SA", "S"}
                assert {int(r["seed"]) for r in paired} == {seed}
    for point in summary:
        errors = [float(r["error"]) for r in raw if r["model"] == point["model"]
                  and r["case_id"] == point["case_id"] and r["n"] == point["n"]]
        assert float(point["mean_error"]) == np.mean(errors)
        assert float(point["sample_std"]) == np.std(errors, ddof=1)
        baseline = [float(r["nonrobust_error"]) for r in raw if r["model"] == point["model"]
                    and r["case_id"] == point["case_id"] and r["n"] == point["n"]]
        assert float(point["nonrobust_mean_error"]) == np.mean(baseline)
        assert float(point["nonrobust_sample_std"]) == np.std(baseline, ddof=1)


def _data_hashes(output):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (output / "data").iterdir()}


@pytest.mark.parametrize("preset", ["hard-instance", "large-scale"])
def test_full_range_fit_lines_and_seed_free_garnet_legend(experiments, preset):
    config, output = experiments[preset]
    rows = read_csv(output / "data" / "summary_results.csv")
    case = case_definitions(config["environment"])[0]
    for model in config["models"]:
        curve = sorted([r for r in rows if r["model"] == model and r["case_id"] == case["case_id"]],
                       key=lambda r: int(r["n"]))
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
    curve = sorted([r for r in summary if r["model"] == "sa_kl" and r["case_id"] == case["case_id"]],
                   key=lambda r: int(r["n"]))
    fig, ax = plt.subplots()
    try:
        points, band, fitted = _plot_curve(ax, curve, case, 0, config, intervals)
        assert points is not None and fitted is not None
        assert band is not None
        labels = ax.get_legend_handles_labels()[1]
        assert all("CI" not in label for label in labels)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("preset", ["hard-instance", "large-scale"])
def test_square_plots_have_tight_centered_margins_and_selected_axis_labels(experiments, monkeypatch, tmp_path, preset):
    config, output = experiments[preset]
    saved = {}
    labeled_models = set() if preset == "hard-instance" else {"sa_tv"}

    def capture_savefig(self, path, *args, **kwargs):
        assert self.get_figwidth() == self.get_figheight()
        self.canvas.draw()
        flags = []
        for ax in self.axes:
            cases = case_definitions(config["environment"])
            has_baseline = preset == "large-scale"
            assert len(ax.lines) == (3 if has_baseline else 2)*len(cases)
            assert len(ax.collections) == (2 if has_baseline else 1)*len(cases)
            labels = [text.get_text() for text in ax.get_legend().get_texts()]
            assert ("Non-robust" in labels) == has_baseline
            for case, baseline in zip(cases, ax.lines[2::3] if has_baseline else []):
                curve = sorted([r for r in read_csv(output / "data" / "summary_results.csv")
                                if r["model"] == Path(path).stem and r["case_id"] == case["case_id"]],
                               key=lambda r: int(r["n"]))
                np.testing.assert_array_equal(baseline.get_xdata(), config["sampling"]["n_values"])
                np.testing.assert_array_equal(baseline.get_ydata(), [float(r["nonrobust_mean_error"]) for r in curve])
                assert baseline.get_linestyle() == "-"
            if preset == "hard-instance":
                assert len(labels) == 3
                for label, case, points, color, marker in zip(
                        labels, cases, ax.lines[::2], ("green", "red", "blue"), ("^", "s", "o")):
                    assert label.startswith(f"{case['case_id']}, slope =")
                    assert points.get_color() == color and points.get_marker() == marker
            assert ax.get_title() == ""
            assert ax.bbox.width == pytest.approx(ax.bbox.height)
            assert ax.bbox.width > self.bbox.width * .8
            content = ax.get_tightbbox(self.canvas.get_renderer())
            left, right = content.x0, self.bbox.width - content.x1
            bottom, top = content.y0, self.bbox.height - content.y1
            assert min(left, right, bottom, top) > 0
            assert min(left, right, bottom, top) == pytest.approx(.06 * self.dpi, abs=1)
            max_side = min(self.bbox.width - .12*self.dpi - (content.width - ax.bbox.width),
                           self.bbox.height - .12*self.dpi - (content.height - ax.bbox.height))
            assert ax.bbox.width == pytest.approx(max_side, abs=1)
            assert left == pytest.approx(right, abs=1)
            assert bottom == pytest.approx(top, abs=1)
            assert all(text.get_fontsize() == 12 for text in [ax.xaxis.label, ax.yaxis.label])
            tick_size = 16 if preset == "hard-instance" else 12
            legend_size = 16 if preset == "hard-instance" else 12
            annotation_size = 20 if preset == "hard-instance" else 12
            assert all(text.get_fontsize() == tick_size for text in ax.get_xticklabels() + ax.get_yticklabels())
            assert all(text.get_fontsize() == legend_size for text in ax.get_legend().get_texts())
            assert all(text.get_fontsize() == annotation_size for text in ax.texts)
            for artist in [*ax.texts, ax.get_legend()]:
                box = artist.get_window_extent(self.canvas.get_renderer())
                assert ax.bbox.contains(box.x0, box.y0)
                assert ax.bbox.contains(box.x1, box.y1)
            legend_box = ax.get_legend().get_window_extent(self.canvas.get_renderer())
            assert all(not legend_box.overlaps(text.get_window_extent(self.canvas.get_renderer())) for text in ax.texts)
            assert bool(ax.get_xlabel()) == bool(ax.get_ylabel())
            flags.append(bool(ax.get_xlabel()))
        saved[Path(path).stem] = flags

    monkeypatch.setattr(plt.Figure, "savefig", capture_savefig)
    plot_results(output / "data", tmp_path / "graph", config)
    assert set(saved) == set(config["models"])
    for name, flags in saved.items():
        assert flags == [name in labeled_models]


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


@pytest.mark.parametrize("field,value", [("states", 2), ("actions", 0), ("actions", 1), ("actions", 3)])
def test_invalid_hard_dimensions_fail_before_running(field, value):
    config = json.loads((ROOT / "configs" / "hard-instance.json").read_text())
    config["environment"][field] = value
    with pytest.raises(ValueError):
        validate_config(config)


@pytest.mark.parametrize("p_values", [None, [], [0.], [1.], [-.1], [float("nan")],
                                      [float("inf")], ["0.1"], [True], [.1, .1]])
def test_invalid_hard_p_sweep_is_rejected(p_values):
    config = json.loads((ROOT / "configs" / "hard-instance.json").read_text())
    config["environment"]["p_values"] = p_values
    with pytest.raises(ValueError):
        validate_config(config)


@pytest.mark.parametrize("family_seeds", [
    {"kl": 1, "fk": 1, "tv": 2, "wasserstein": 3},
    {"kl": 1, "fk": 2, "tv": 3},
    {"kl": 1, "fk": 2, "tv": 3, "wasserstein": -1},
])
def test_family_seeds_must_be_complete_distinct_nonnegative_integers(family_seeds):
    config = json.loads((ROOT / "configs" / "hard-instance.json").read_text())
    config["sampling"]["family_seeds"] = family_seeds
    with pytest.raises(ValueError, match="family_seeds"):
        validate_config(config)


def test_previous_output_layout_can_be_recomputed(experiments, tmp_path):
    config, original = experiments["large-scale"]
    output = tmp_path / "previous-layout"
    shutil.copytree(original, output)
    metadata_path = output / "data" / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["schema_version"] = 2
    metadata["config"]["sampling"].pop("family_seeds")
    metadata["config"]["sampling"]["base_seed"] = 20260828
    metadata_path.write_text(json.dumps(metadata))
    execute(config, output)
    assert json.loads(metadata_path.read_text())["schema_version"] == 4
