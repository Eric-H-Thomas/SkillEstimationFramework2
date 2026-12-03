import numpy as np

from HJEEDS.hockey_adapter import HockeySituation
from HJEEDS.hockey_pipeline import make_hockey_log_lambda_grid, make_hockey_sigma_grid
from HJEEDS.hockey_synthetic_player import summarize_posterior, uniform_skill_prior
from HJEEDS.run_hockey_skill_recovery import (
    evaluate_recovery_sequence,
    iter_sigma_nodes,
    lambda_lattice,
    lattice_indices,
    load_slice_rows,
    plot_skill_recovery,
    recovery_rate_table,
    resolve_prefixes,
    sigma_lattice,
    skill_recovered,
    write_slice_csvs,
)


def _toy_situation() -> HockeySituation:
    return HockeySituation(
        event_id=1,
        target_angles=np.array(
            [[0.0, 0.0], [0.0, 0.3], [0.3, 0.0], [0.3, 0.3]],
            dtype=float,
        ),
        executed_action=np.array([0.3, 0.3], dtype=float),
        utility_grid=np.array([[0.0, 0.0], [0.0, 6.0]], dtype=float),
        bin_size=0.15,
    )


def _result(
    *,
    seed: int,
    n_shots: int = 200,
    true_sigma: float = 0.074,
    true_lambda: float = 5.5,
    recovered_sigma: bool = False,
    recovered_log_lambda: bool = False,
    status: str = "ok",
    sigma_index: int = 2,
) -> dict[str, object]:
    return {
        "seed": seed,
        "sigma_index": sigma_index,
        "lambda_index": 3,
        "n_shots": n_shots,
        "true_sigma": true_sigma,
        "true_lambda": true_lambda,
        "covered_sigma": recovered_sigma,
        "tight_sigma": recovered_sigma,
        "recovered_sigma": recovered_sigma,
        "covered_log_lambda": recovered_log_lambda,
        "tight_log_lambda": recovered_log_lambda,
        "recovered_log_lambda": recovered_log_lambda,
        "status": status,
    }


def test_lattice_includes_both_endpoints():
    sigma_grid = make_hockey_sigma_grid(50)
    log_lambda_grid = make_hockey_log_lambda_grid(100)
    sigma_nodes = sigma_lattice(sigma_grid, 8)
    lambda_nodes = lambda_lattice(log_lambda_grid, 8)

    assert [node.lattice_index for node in sigma_nodes] == list(range(8))
    assert [node.lattice_index for node in lambda_nodes] == list(range(8))
    assert sigma_nodes[0].grid_index == 0
    assert sigma_nodes[-1].grid_index == 49
    assert lambda_nodes[0].grid_index == 0
    assert lambda_nodes[-1].grid_index == 99
    np.testing.assert_allclose(sigma_nodes[0].value, sigma_grid[0])
    np.testing.assert_allclose(sigma_nodes[-1].value, sigma_grid[-1])
    np.testing.assert_allclose(lambda_nodes[0].value, np.exp(log_lambda_grid[0]))
    np.testing.assert_allclose(lambda_nodes[-1].value, np.exp(log_lambda_grid[-1]))
    assert list(lattice_indices(50, 8)) == [node.grid_index for node in sigma_nodes]
    assert np.all(np.diff(lattice_indices(100, 8)) > 0)


def test_sigma_slice_keeps_its_lattice_index():
    nodes = sigma_lattice(make_hockey_sigma_grid(50), 8)
    chosen = iter_sigma_nodes(nodes, 3)

    assert len(chosen) == 1
    assert chosen[0].lattice_index == 3
    assert chosen[0].grid_index == nodes[3].grid_index
    assert chosen[0].value == nodes[3].value


def test_default_prefixes_nest_200_inside_500():
    assert resolve_prefixes(500, None) == [200, 500]


def test_shorter_prefix_matches_the_first_shots():
    situation = _toy_situation()
    sigma_grid = np.array([0.05, 0.1], dtype=float)
    log_lambda_grid = np.log(np.array([0.5, 5.0, 20.0]))
    indices = np.array([0, 0, 0, 0])
    shared = dict(
        sigma_true=0.05,
        lambda_true=5.0,
        sigma_index=0,
        lambda_index=1,
        sigma_grid_index=0,
        lambda_grid_index=1,
        sigma_grid=sigma_grid,
        log_lambda_grid=log_lambda_grid,
    )
    long_rows = evaluate_recovery_sequence(
        [situation],
        indices,
        prefix_lengths=(2, 4),
        rng=np.random.default_rng(1),
        **shared,
    )
    short_rows = evaluate_recovery_sequence(
        [situation],
        indices[:2],
        prefix_lengths=(2,),
        rng=np.random.default_rng(1),
        **shared,
    )

    long_at_2 = next(row for row in long_rows if row["n_shots"] == 2)
    assert {int(row["n_shots"]) for row in long_rows} == {2, 4}
    assert long_at_2["num_unique_situations"] == short_rows[0]["num_unique_situations"]
    np.testing.assert_allclose(long_at_2["posterior_mean_sigma"], short_rows[0]["posterior_mean_sigma"])
    np.testing.assert_allclose(long_at_2["posterior_mean_log_lambda"], short_rows[0]["posterior_mean_log_lambda"])
    np.testing.assert_allclose(long_at_2["ci_low_sigma"], short_rows[0]["ci_low_sigma"])
    np.testing.assert_allclose(long_at_2["ci_high_log_lambda"], short_rows[0]["ci_high_log_lambda"])


def test_recovery_requires_coverage_and_tightness():
    truth = 0.1
    half_factor = float(np.log(2.0) / 2.0)

    assert skill_recovered(0.05, 0.2, truth, half_factor)
    assert not skill_recovered(0.05, 0.2, truth, np.log(2.0))
    assert not skill_recovered(0.05, 0.2, truth, np.log(4.0))
    assert not skill_recovered(0.2, 0.4, truth, half_factor / 2.0)
    assert not skill_recovered(np.nan, 0.2, truth, half_factor)


def test_posterior_sigma_interval_feeds_the_recovery_rule():
    sigma_grid = np.array([0.02, 0.05, 0.25])
    log_lambda_grid = np.linspace(np.log(0.5), np.log(20.0), 5)
    prior = uniform_skill_prior(sigma_grid, log_lambda_grid)

    concentrated = np.full((3, 5), -40.0)
    concentrated[0, 2] = 0.0
    tight = summarize_posterior(concentrated, prior, sigma_grid, log_lambda_grid)
    assert tight["status"] == "ok"
    assert np.isfinite(tight["posterior_sd_sigma"])
    assert np.isfinite(tight["posterior_sd_log_sigma"])
    np.testing.assert_allclose(tight["ci_low_sigma"], 0.02)
    np.testing.assert_allclose(tight["ci_high_sigma"], 0.02)
    assert skill_recovered(tight["ci_low_sigma"], tight["ci_high_sigma"], 0.02, tight["posterior_sd_log_sigma"])

    wide = summarize_posterior(np.zeros((3, 5)), prior, sigma_grid, log_lambda_grid)
    assert wide["ci_low_sigma"] <= 0.05 <= wide["ci_high_sigma"]
    assert wide["posterior_sd_log_sigma"] > np.log(2.0)
    assert not skill_recovered(wide["ci_low_sigma"], wide["ci_high_sigma"], 0.05, wide["posterior_sd_log_sigma"])

    empty = summarize_posterior(np.zeros((3, 5)), np.zeros((3, 5)), sigma_grid, log_lambda_grid)
    assert empty["status"] == "invalid_prior"
    assert np.isnan(empty["posterior_sd_sigma"])
    assert np.isnan(empty["posterior_sd_log_sigma"])
    assert np.isnan(empty["ci_low_sigma"])
    assert np.isnan(empty["ci_high_sigma"])


def test_recovery_rate_is_the_fraction_of_successful_seeds():
    rows = [
        _result(seed=0, recovered_sigma=True, recovered_log_lambda=False),
        _result(seed=1, recovered_sigma=False, recovered_log_lambda=False),
        _result(seed=0, n_shots=500, recovered_sigma=True, recovered_log_lambda=True, status="no_finite_posterior"),
    ]
    table = recovery_rate_table(rows)

    assert len(table) == 1
    assert table[0]["n_shots"] == 200
    assert table[0]["num_seeds"] == 2
    assert table[0]["recovered_sigma_rate"] == 0.5
    assert table[0]["recovered_log_lambda_rate"] == 0.0


def test_slice_csv_round_trip_keeps_the_recovery_rate(tmp_path):
    rows = [
        _result(seed=0, sigma_index=1, recovered_sigma=True, recovered_log_lambda=False),
        _result(seed=1, sigma_index=1, recovered_sigma=False, recovered_log_lambda=True),
    ]
    paths = write_slice_csvs(rows, tmp_path)
    loaded = load_slice_rows(tmp_path)
    table = recovery_rate_table(loaded)

    assert len(paths) == 2
    assert {path.name for path in paths} == {"seed0_sigma1.csv", "seed1_sigma1.csv"}
    assert len(table) == 1
    assert table[0]["recovered_sigma_rate"] == 0.5
    assert table[0]["recovered_log_lambda_rate"] == 0.5


def test_plot_writes_the_heatmap(tmp_path):
    rows = [
        _result(seed=0, n_shots=200, recovered_sigma=True, recovered_log_lambda=False),
        _result(seed=0, n_shots=500, recovered_sigma=False, recovered_log_lambda=True),
    ]
    destination = tmp_path / "skill_recovery.png"
    plot_skill_recovery(rows, destination)

    assert destination.is_file()
    assert destination.stat().st_size > 0
