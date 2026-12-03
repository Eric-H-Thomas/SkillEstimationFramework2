"""Recover known (sigma, lambda) agents on a donor's shot situations.

Truths are an even lattice over the full hockey skill grid, including both
endpoints. Each seed draws situations with replacement and reuses that
sequence for every truth. The uniform-prior posterior is scored at each
prefix. A seed recovers a skill when the central 95% interval contains the
truth and the posterior sd of the log skill is below ``log(2)``.

Submit from the repository root::

    sbatch run_hockey_skill_recovery.sbatch

After the array finishes, the heatmap is local::

    conda run -n skill-estimation python -m HJEEDS.run_hockey_skill_recovery \\
        --plot-from-dir Data/Hockey/experiments/skill_grid_recovery
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, NamedTuple, Sequence

import numpy as np

from BlackhawksSkillEstimation.player_subsample_stability import DEFAULT_DATA_ROOT, DEFAULT_PLAYER_ID
from HJEEDS.hockey_adapter import HockeySituation
from HJEEDS.hockey_pipeline import (
    DEFAULT_HOCKEY_NUM_LOG_LAMBDA_GRID,
    DEFAULT_HOCKEY_NUM_SIGMA_GRID,
    make_hockey_log_lambda_grid,
    make_hockey_sigma_grid,
)
from HJEEDS.hockey_synthetic_player import (
    draw_situation_indices,
    execution_rng,
    load_donor_situations,
    prefix_log_likelihoods,
    simulate_truth_sequence,
    situation_rng,
    summarize_posterior,
    uniform_skill_prior,
)


DEFAULT_OUTPUT_DIR = DEFAULT_DATA_ROOT / "experiments" / "skill_grid_recovery"
DEFAULT_PREFIXES = (200, 500)
DEFAULT_NUM_SHOTS = 500
DEFAULT_NUM_SEEDS = 10
DEFAULT_LATTICE_COUNT = 8
DEFAULT_BASE_SEED = 20261203
LOG_SD_TOLERANCE = math.log(2.0)
SLICE_GLOB = "seed*_sigma*.csv"

CSV_FIELDS = [
    "player_id",
    "shot_group",
    "donor_pool_size",
    "seed",
    "sigma_index",
    "lambda_index",
    "sigma_grid_index",
    "lambda_grid_index",
    "true_sigma",
    "true_lambda",
    "true_log_sigma",
    "true_log_lambda",
    "n_shots",
    "num_unique_situations",
    "posterior_mean_sigma",
    "posterior_sd_sigma",
    "posterior_sd_log_sigma",
    "posterior_mean_log_lambda",
    "posterior_sd_log_lambda",
    "ci_low_sigma",
    "ci_high_sigma",
    "ci_low_log_lambda",
    "ci_high_log_lambda",
    "abs_error_sigma",
    "abs_error_log_sigma",
    "abs_error_log_lambda",
    "covered_sigma",
    "tight_sigma",
    "recovered_sigma",
    "covered_log_lambda",
    "tight_log_lambda",
    "recovered_log_lambda",
    "status",
]

FLAG_NAMES = (
    "covered_sigma",
    "tight_sigma",
    "recovered_sigma",
    "covered_log_lambda",
    "tight_log_lambda",
    "recovered_log_lambda",
)


class LatticeNode(NamedTuple):
    """One truth on the estimation grid."""

    lattice_index: int
    grid_index: int
    value: float


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def lattice_indices(num_grid: int, count: int) -> np.ndarray:
    """Evenly spaced grid indexes, including both endpoints."""

    length = int(num_grid)
    nodes = int(count)
    if length < 2:
        raise ValueError(f"Grid needs at least 2 points. Received {length}.")
    if nodes < 2:
        raise ValueError(f"Lattice needs at least 2 nodes. Received {nodes}.")
    if nodes > length:
        raise ValueError(f"Lattice has {nodes} nodes on a grid of {length}.")
    indexes = np.rint(np.linspace(0, length - 1, nodes)).astype(int)
    indexes[0] = 0
    indexes[-1] = length - 1
    if indexes.size != nodes or np.any(np.diff(indexes) <= 0):
        raise ValueError(f"Could not place {nodes} distinct nodes on a grid of {length}.")
    return indexes


def sigma_lattice(sigma_grid: np.ndarray, count: int) -> list[LatticeNode]:
    """Execution-skill truths taken from ``sigma_grid``."""

    values = np.asarray(sigma_grid, dtype=float)
    return [
        LatticeNode(lattice_index=position, grid_index=int(grid_index), value=float(values[int(grid_index)]))
        for position, grid_index in enumerate(lattice_indices(values.size, count))
    ]


def lambda_lattice(log_lambda_grid: np.ndarray, count: int) -> list[LatticeNode]:
    """Rationality truths, stored as lambda, taken from ``log_lambda_grid``."""

    log_values = np.asarray(log_lambda_grid, dtype=float)
    return [
        LatticeNode(
            lattice_index=position,
            grid_index=int(grid_index),
            value=float(np.exp(log_values[int(grid_index)])),
        )
        for position, grid_index in enumerate(lattice_indices(log_values.size, count))
    ]


def resolve_prefixes(num_shots: int, requested: Sequence[int] | None) -> list[int]:
    shots = int(num_shots)
    if shots < 1:
        raise ValueError(f"num_shots must be positive. Received {shots}.")
    if requested:
        prefixes = sorted({int(value) for value in requested})
    else:
        prefixes = [value for value in DEFAULT_PREFIXES if value <= shots]
        if shots not in prefixes:
            prefixes.append(shots)
    if not prefixes:
        raise ValueError("At least one prefix length is required.")
    if prefixes[0] < 1 or prefixes[-1] > shots:
        raise ValueError(f"Prefix lengths must lie in 1..{shots}. Received {prefixes}.")
    return prefixes


def iter_seeds(seed: int | None, num_seeds: int) -> list[int]:
    count = int(num_seeds)
    if count < 1:
        raise ValueError(f"num_seeds must be positive. Received {count}.")
    if seed is None:
        return list(range(count))
    chosen = int(seed)
    if chosen < 0 or chosen >= count:
        raise ValueError(f"Seed {chosen} is outside 0..{count - 1}.")
    return [chosen]


def iter_sigma_nodes(nodes: Sequence[LatticeNode], sigma_index: int | None) -> list[LatticeNode]:
    if sigma_index is None:
        return list(nodes)
    chosen = int(sigma_index)
    if chosen < 0 or chosen >= len(nodes):
        raise ValueError(f"Sigma index {chosen} is outside 0..{len(nodes) - 1}.")
    return [nodes[chosen]]


def skill_recovered(
    ci_low: float,
    ci_high: float,
    truth: float,
    posterior_sd_log: float,
    *,
    tolerance: float = LOG_SD_TOLERANCE,
) -> bool:
    """True when the 95% interval contains the truth and the log-skill sd is tight."""

    values = (ci_low, ci_high, truth, posterior_sd_log, tolerance)
    if not all(np.isfinite(value) for value in values):
        return False
    if float(tolerance) <= 0.0:
        raise ValueError(f"tolerance must be positive. Received {tolerance}.")
    covered = float(ci_low) <= float(truth) <= float(ci_high)
    tight = float(posterior_sd_log) < float(tolerance)
    return bool(covered and tight)


def _covers(ci_low: float, ci_high: float, truth: float) -> bool:
    if not all(np.isfinite(value) for value in (ci_low, ci_high, truth)):
        return False
    return float(ci_low) <= float(truth) <= float(ci_high)


def _tight(posterior_sd_log: float, tolerance: float) -> bool:
    if not np.isfinite(posterior_sd_log) or not np.isfinite(tolerance):
        return False
    return float(posterior_sd_log) < float(tolerance)


def _abs_error(estimate: float, truth: float) -> float:
    if not np.isfinite(estimate) or not np.isfinite(truth):
        return float("nan")
    return float(abs(float(estimate) - float(truth)))


def _abs_log_ratio(estimate: float, truth: float) -> float:
    if not np.isfinite(estimate) or not np.isfinite(truth) or float(estimate) <= 0.0 or float(truth) <= 0.0:
        return float("nan")
    return float(abs(np.log(float(estimate)) - np.log(float(truth))))


def evaluate_recovery_sequence(
    situations: Sequence[HockeySituation],
    situation_indices: np.ndarray,
    *,
    sigma_true: float,
    lambda_true: float,
    sigma_index: int,
    lambda_index: int,
    sigma_grid_index: int,
    lambda_grid_index: int,
    sigma_grid: np.ndarray,
    log_lambda_grid: np.ndarray,
    prefix_lengths: Sequence[int],
    rng: np.random.Generator,
    true_log_lambda: float | None = None,
    tolerance: float = LOG_SD_TOLERANCE,
) -> list[dict[str, object]]:
    """Posterior rows for one truth at each prefix of one simulated sequence."""

    indices = np.asarray(situation_indices, dtype=int)
    per_shot = simulate_truth_sequence(
        situations,
        indices,
        sigma_true=float(sigma_true),
        lambda_true=float(lambda_true),
        sigma_grid=sigma_grid,
        log_lambda_grid=log_lambda_grid,
        rng=rng,
    )
    prior = uniform_skill_prior(sigma_grid, log_lambda_grid)
    prefix_grids = prefix_log_likelihoods(per_shot, prefix_lengths)
    log_truth = float(np.log(lambda_true) if true_log_lambda is None else true_log_lambda)
    rows: list[dict[str, object]] = []
    for length, log_likelihood in prefix_grids.items():
        summary = summarize_posterior(log_likelihood, prior, sigma_grid, log_lambda_grid)
        ci_low_sigma = float(summary["ci_low_sigma"])
        ci_high_sigma = float(summary["ci_high_sigma"])
        ci_low_log_lambda = float(summary["ci_low_log_lambda"])
        ci_high_log_lambda = float(summary["ci_high_log_lambda"])
        sd_log_sigma = float(summary["posterior_sd_log_sigma"])
        sd_log_lambda = float(summary["posterior_sd_log_lambda"])
        mean_sigma = float(summary["posterior_mean_sigma"])
        mean_log_lambda = float(summary["posterior_mean_log_lambda"])
        rows.append(
            {
                "sigma_index": int(sigma_index),
                "lambda_index": int(lambda_index),
                "sigma_grid_index": int(sigma_grid_index),
                "lambda_grid_index": int(lambda_grid_index),
                "true_sigma": float(sigma_true),
                "true_lambda": float(lambda_true),
                "true_log_sigma": float(np.log(sigma_true)),
                "true_log_lambda": log_truth,
                "n_shots": int(length),
                "num_unique_situations": int(np.unique(indices[: int(length)]).size),
                "posterior_mean_sigma": mean_sigma,
                "posterior_sd_sigma": float(summary["posterior_sd_sigma"]),
                "posterior_sd_log_sigma": sd_log_sigma,
                "posterior_mean_log_lambda": mean_log_lambda,
                "posterior_sd_log_lambda": sd_log_lambda,
                "ci_low_sigma": ci_low_sigma,
                "ci_high_sigma": ci_high_sigma,
                "ci_low_log_lambda": ci_low_log_lambda,
                "ci_high_log_lambda": ci_high_log_lambda,
                "abs_error_sigma": _abs_error(mean_sigma, float(sigma_true)),
                "abs_error_log_sigma": _abs_log_ratio(mean_sigma, float(sigma_true)),
                "abs_error_log_lambda": _abs_error(mean_log_lambda, log_truth),
                "covered_sigma": _covers(ci_low_sigma, ci_high_sigma, float(sigma_true)),
                "tight_sigma": _tight(sd_log_sigma, tolerance),
                "recovered_sigma": skill_recovered(
                    ci_low_sigma,
                    ci_high_sigma,
                    float(sigma_true),
                    sd_log_sigma,
                    tolerance=tolerance,
                ),
                "covered_log_lambda": _covers(ci_low_log_lambda, ci_high_log_lambda, log_truth),
                "tight_log_lambda": _tight(sd_log_lambda, tolerance),
                "recovered_log_lambda": skill_recovered(
                    ci_low_log_lambda,
                    ci_high_log_lambda,
                    log_truth,
                    sd_log_lambda,
                    tolerance=tolerance,
                ),
                "status": summary["status"],
            }
        )
    return rows


def run_slice(args: argparse.Namespace) -> tuple[list[dict[str, object]], tuple[int, ...], dict[str, object]]:
    """Simulate the requested seeds and sigma nodes."""

    donor = load_donor_situations(
        args.player_id,
        seasons=args.seasons,
        data_dir=args.data_dir,
        shot_group=args.shot_group,
        max_situations=args.max_situations,
    )
    situations = donor.situations
    sigma_grid = np.asarray(args.sigma_grid, dtype=float)
    log_lambda_grid = np.asarray(args.log_lambda_grid, dtype=float)
    prefixes = resolve_prefixes(args.num_shots, args.prefix_ns)
    all_sigmas = sigma_lattice(sigma_grid, args.sigma_count)
    all_lambdas = lambda_lattice(log_lambda_grid, args.lambda_count)
    chosen_sigmas = iter_sigma_nodes(all_sigmas, args.sigma_index)
    seeds = iter_seeds(args.seed, args.num_seeds)
    print(
        f"player {args.player_id}: {len(situations)} usable situations "
        f"from {donor.rows_in} {args.shot_group} rows "
        f"in seasons {list(donor.seasons)}"
    )
    print(
        f"seeds {seeds}, sigma nodes {[node.lattice_index for node in chosen_sigmas]}, "
        f"lambda nodes {len(all_lambdas)}, prefixes {prefixes}",
        flush=True,
    )

    rows: list[dict[str, object]] = []
    for seed in seeds:
        indices = draw_situation_indices(
            len(situations),
            args.num_shots,
            situation_rng(args.base_seed, seed),
        )
        for sigma_node in chosen_sigmas:
            for lambda_node in all_lambdas:
                print(
                    f"seed {seed} sigma[{sigma_node.lattice_index}] {sigma_node.value:.6g} "
                    f"lambda[{lambda_node.lattice_index}] {lambda_node.value:.6g}",
                    flush=True,
                )
                evaluated = evaluate_recovery_sequence(
                    situations,
                    indices,
                    sigma_true=sigma_node.value,
                    lambda_true=lambda_node.value,
                    true_log_lambda=float(log_lambda_grid[lambda_node.grid_index]),
                    sigma_index=sigma_node.lattice_index,
                    lambda_index=lambda_node.lattice_index,
                    sigma_grid_index=sigma_node.grid_index,
                    lambda_grid_index=lambda_node.grid_index,
                    sigma_grid=sigma_grid,
                    log_lambda_grid=log_lambda_grid,
                    prefix_lengths=prefixes,
                    rng=execution_rng(
                        args.base_seed,
                        seed,
                        sigma_node.lattice_index,
                        lambda_node.lattice_index,
                    ),
                )
                for row in evaluated:
                    row["player_id"] = int(args.player_id)
                    row["shot_group"] = args.shot_group
                    row["donor_pool_size"] = len(situations)
                    row["seed"] = int(seed)
                rows.extend(evaluated)
    metadata = {
        "written_at": _now(),
        "sampling": "with_replacement",
        "prior": "uniform",
        "player_id": int(args.player_id),
        "shot_group": args.shot_group,
        "seasons": [int(season) for season in donor.seasons],
        "donor_pool_size": len(situations),
        "num_shots": int(args.num_shots),
        "prefix_ns": prefixes,
        "num_seeds": int(args.num_seeds),
        "base_seed": int(args.base_seed),
        "sigma_count": int(args.sigma_count),
        "lambda_count": int(args.lambda_count),
        "log_sd_tolerance": LOG_SD_TOLERANCE,
        "sigma_lattice": [node.value for node in all_sigmas],
        "lambda_lattice": [node.value for node in all_lambdas],
        "sigma_lattice_grid_indices": [node.grid_index for node in all_sigmas],
        "lambda_lattice_grid_indices": [node.grid_index for node in all_lambdas],
        "sigma_grid": {
            "min": float(sigma_grid[0]),
            "max": float(sigma_grid[-1]),
            "num": int(sigma_grid.size),
        },
        "log_lambda_grid": {
            "min": float(log_lambda_grid[0]),
            "max": float(log_lambda_grid[-1]),
            "num": int(log_lambda_grid.size),
        },
    }
    return rows, donor.seasons, metadata


def slice_csv_path(output_dir: Path, seed: int, sigma_index: int) -> Path:
    return Path(output_dir) / f"seed{int(seed)}_sigma{int(sigma_index)}.csv"


def write_slice_csv(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            encoded = dict(row)
            for flag in FLAG_NAMES:
                encoded[flag] = int(bool(row[flag]))
            writer.writerow(encoded)


def write_slice_csvs(rows: Sequence[Mapping[str, object]], output_dir: Path) -> list[Path]:
    grouped: dict[tuple[int, int], list[Mapping[str, object]]] = {}
    for row in rows:
        key = (int(row["seed"]), int(row["sigma_index"]))
        grouped.setdefault(key, []).append(row)
    paths: list[Path] = []
    for (seed, sigma_index), group in sorted(grouped.items()):
        path = slice_csv_path(output_dir, seed, sigma_index)
        write_slice_csv(group, path)
        paths.append(path)
        print(f"wrote {path}")
    return paths


def write_metadata(payload: Mapping[str, object], path: Path) -> None:
    """Write the experiment description once. A later slice leaves the file in place."""

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        print(f"kept {path}")
        return
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(f"wrote {path}")


def _flag(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value) != 0
    text = str(value).strip().lower()
    if text in {"1", "true", "yes"}:
        return True
    if text in {"0", "false", "no", ""}:
        return False
    raise ValueError(f"Unrecognized flag {value!r}.")


def _skill_key(value: object) -> float:
    return round(float(value), 12)


def load_slice_rows(directory: Path) -> list[dict[str, str]]:
    paths = sorted(Path(directory).glob(SLICE_GLOB))
    if not paths:
        raise FileNotFoundError(f"No slice CSVs matching {SLICE_GLOB} under {directory}.")
    rows: list[dict[str, str]] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def recovery_rate_table(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Fraction of successful seeds recovered, one row per truth and shot count."""

    grouped: dict[tuple[int, float, float], list[Mapping[str, object]]] = {}
    for row in rows:
        if str(row["status"]) != "ok":
            continue
        key = (int(row["n_shots"]), _skill_key(row["true_sigma"]), _skill_key(row["true_lambda"]))
        grouped.setdefault(key, []).append(row)
    table: list[dict[str, object]] = []
    for (n_shots, true_sigma, true_lambda), group in sorted(grouped.items()):
        table.append(
            {
                "n_shots": n_shots,
                "true_sigma": true_sigma,
                "true_lambda": true_lambda,
                "num_seeds": len(group),
                "recovered_sigma_rate": float(np.mean([_flag(row["recovered_sigma"]) for row in group])),
                "recovered_log_lambda_rate": float(np.mean([_flag(row["recovered_log_lambda"]) for row in group])),
            }
        )
    return table


def _tick_label(value: float) -> str:
    if value >= 100.0:
        return f"{value:.0f}"
    if value >= 10.0:
        return f"{value:.1f}"
    if value >= 1.0:
        return f"{value:.2f}"
    return f"{value:.3f}"


def plot_skill_recovery(rows: Sequence[Mapping[str, object]], path: Path) -> Path:
    """Four panels when both shot counts are present: skill by shot count."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = recovery_rate_table(rows)
    if not table:
        raise ValueError("No successful recovery rows to plot.")
    shot_counts = sorted({int(row["n_shots"]) for row in table})
    sigmas = sorted({float(row["true_sigma"]) for row in table})
    lambdas = sorted({float(row["true_lambda"]) for row in table})
    sigma_pos = {value: index for index, value in enumerate(sigmas)}
    lambda_pos = {value: index for index, value in enumerate(lambdas)}
    metrics = (
        ("recovered_sigma_rate", "Execution skill"),
        ("recovered_log_lambda_rate", "Rationality"),
    )
    figure, axes = plt.subplots(
        len(metrics),
        len(shot_counts),
        figsize=(4.6 * len(shot_counts) + 1.4, 3.8 * len(metrics) + 0.8),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#d9d9d9")
    image_handle = None
    for row_index, (metric, label) in enumerate(metrics):
        for column, n_shots in enumerate(shot_counts):
            axis = axes[row_index, column]
            image = np.full((len(sigmas), len(lambdas)), np.nan)
            for entry in table:
                if int(entry["n_shots"]) != n_shots:
                    continue
                image[sigma_pos[float(entry["true_sigma"])], lambda_pos[float(entry["true_lambda"])]] = float(
                    entry[metric]
                )
            image_handle = axis.imshow(
                np.ma.masked_invalid(image),
                vmin=0.0,
                vmax=1.0,
                cmap=cmap,
                origin="lower",
                aspect="equal",
            )
            for sigma_index, true_sigma in enumerate(sigmas):
                for lambda_index, true_lambda in enumerate(lambdas):
                    rate = image[sigma_index, lambda_index]
                    if not np.isfinite(rate):
                        continue
                    axis.text(
                        lambda_index,
                        sigma_index,
                        f"{rate:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if rate < 0.55 else "black",
                    )
            axis.set_xticks(range(len(lambdas)))
            axis.set_xticklabels([_tick_label(value) for value in lambdas], rotation=45, ha="right")
            axis.set_yticks(range(len(sigmas)))
            axis.set_yticklabels([f"{value:.3f}" for value in sigmas])
            if row_index == 0:
                axis.set_title(f"{n_shots} shots")
            if column == 0:
                axis.set_ylabel(f"{label}\ntrue σ")
            if row_index == len(metrics) - 1:
                axis.set_xlabel("true λ")
    figure.colorbar(image_handle, ax=axes, fraction=0.046, pad=0.04, label="Fraction of seeds recovered")
    figure.suptitle("Uniform-prior recovery on donor shot situations", fontsize=13)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player-id", type=int, default=DEFAULT_PLAYER_ID)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seasons", type=int, nargs="+", default=None)
    parser.add_argument("--shot-group", default="wristshot_snapshot")
    parser.add_argument("--num-shots", type=int, default=DEFAULT_NUM_SHOTS)
    parser.add_argument("--prefix-ns", type=int, nargs="+", default=None)
    parser.add_argument("--num-seeds", type=int, default=DEFAULT_NUM_SEEDS)
    parser.add_argument("--seed", type=int, default=None, help="Run one seed. Default: every seed.")
    parser.add_argument("--base-seed", type=int, default=DEFAULT_BASE_SEED)
    parser.add_argument("--sigma-count", type=int, default=DEFAULT_LATTICE_COUNT)
    parser.add_argument("--lambda-count", type=int, default=DEFAULT_LATTICE_COUNT)
    parser.add_argument(
        "--sigma-index",
        type=int,
        default=None,
        help="Run one sigma lattice node. Default: every sigma node.",
    )
    parser.add_argument("--num-sigma-grid", type=int, default=DEFAULT_HOCKEY_NUM_SIGMA_GRID)
    parser.add_argument("--num-log-lambda-grid", type=int, default=DEFAULT_HOCKEY_NUM_LOG_LAMBDA_GRID)
    parser.add_argument(
        "--max-situations",
        type=int,
        default=None,
        help="Use only the first N chronological donor rows. For smoke tests.",
    )
    parser.add_argument(
        "--plot-from-dir",
        type=Path,
        default=None,
        help="Write skill_recovery.png from slice CSVs in this directory and exit.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.plot_from_dir is not None:
        rows = load_slice_rows(args.plot_from_dir)
        destination = args.plot_from_dir / "skill_recovery.png"
        plot_skill_recovery(rows, destination)
        print(f"wrote {destination}")
        return 0
    try:
        resolve_prefixes(args.num_shots, args.prefix_ns)
        iter_seeds(args.seed, args.num_seeds)
    except ValueError as exc:
        parser.error(str(exc))
    args.sigma_grid = make_hockey_sigma_grid(args.num_sigma_grid)
    args.log_lambda_grid = make_hockey_log_lambda_grid(args.num_log_lambda_grid)
    try:
        iter_sigma_nodes(sigma_lattice(args.sigma_grid, args.sigma_count), args.sigma_index)
        lambda_lattice(args.log_lambda_grid, args.lambda_count)
    except ValueError as exc:
        parser.error(str(exc))
    rows, _seasons, metadata = run_slice(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_slice_csvs(rows, args.output_dir)
    write_metadata(metadata, args.output_dir / "run_metadata.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
