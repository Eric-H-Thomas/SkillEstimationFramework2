"""Independent hockey JEEDS under three EV scalings, on the pooled five-season roster.

Every player in the pooled HJEEDS manifest is scored once per shot on an
effective-sharpness grid (see :mod:`HJEEDS.hockey_ev_normalization`). The
scalings, and the narrowed 1-10 lambda grid, are read off those curves. The
sigma grid and shot filter match the pooled run, so ``peak_avg`` reproduces its
independent JEEDS estimates.

Locally, from the repo root::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
    conda run -n skill-estimation python -m HJEEDS.run_hockey_ev_normalization run --workers 7
    conda run -n skill-estimation python -m HJEEDS.run_hockey_ev_normalization aggregate

Players run in a fixed shuffled order, so a partial run is a random subset of
the roster. Finished players are skipped on rerun.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from BlackhawksSkillEstimation.BlackhawksJEEDS import EV_BLUR_MAX_SIGMA_BINS, load_player_data
from HJEEDS.hockey_adapter import prepare_hockey_situations
from HJEEDS.hockey_ev_normalization import (
    SCALINGS,
    posterior_summary,
    profile_log_likelihood,
    scaling_factor,
    scaling_log_likelihood,
    shot_curves,
)
from HJEEDS.hockey_pipeline import _filter_shot_group, make_hockey_sigma_grid


DEFAULT_MANIFEST = Path("Data/Hockey/experiments/hjeeds_pooled_20212022_20252026/manifest.json")
DEFAULT_POOLED_RESULTS = Path("Data/Hockey/experiments/hjeeds_pooled_20212022_20252026/agent_level_results.csv")
DEFAULT_OUTPUT_DIR = Path("Data/Hockey/experiments/ev_normalization")
DEFAULT_NUM_SIGMA = 100
DEFAULT_LOG10_G_BOUNDS = (-5.0, 6.0)
DEFAULT_NUM_G = 530
DEFAULT_REFERENCE_SIGMAS = (0.03, 0.05, 0.08)
DEFAULT_SHUFFLE_SEED = 0

ESTIMATE_FIELDS = [
    "player_id",
    "scaling",
    "num_shots",
    "num_situations",
    "status",
    "mean_sigma",
    "sd_sigma",
    "sigma_q05",
    "sigma_q95",
    "map_sigma",
    "mean_log_lambda",
    "sd_log_lambda",
    "log_lambda_q05",
    "log_lambda_q95",
    "map_log_lambda",
    "lambda_mass_low_edge",
    "lambda_mass_high_edge",
    "sigma_mass_low_edge",
    "sigma_mass_high_edge",
    "lambda_top_profile_gap",
    "lambda_bottom_profile_gap",
]
UNBOUNDED_PROFILE_GAP = 2.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_config(args: argparse.Namespace) -> dict[str, Any]:
    sigma_grid = make_hockey_sigma_grid(args.num_sigma)
    low, high = args.log10_g_bounds
    log_g_grid = np.linspace(low * np.log(10.0), high * np.log(10.0), args.num_g)
    return {
        "manifest": str(args.manifest),
        "sigma_grid": sigma_grid.tolist(),
        "log_g_grid": log_g_grid.tolist(),
        "reference_sigmas": [float(value) for value in args.reference_sigmas],
        "scalings": {
            name: {
                "label": scaling.label,
                "factor": scaling.factor,
                "log10_lambda_bounds": list(scaling.log10_lambda_bounds),
                "num_lambda": scaling.num_lambda,
            }
            for name, scaling in SCALINGS.items()
        },
        "ev_blur_max_sigma_bins": float(EV_BLUR_MAX_SIGMA_BINS),
        "shuffle_seed": int(args.shuffle_seed),
    }


def _check_config(output_dir: Path, config: dict[str, Any]) -> None:
    path = output_dir / "run_config.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        keys = ("sigma_grid", "log_g_grid", "reference_sigmas", "scalings", "ev_blur_max_sigma_bins")
        changed = [key for key in keys if saved.get(key) != config[key]]
        if changed:
            raise ValueError(
                f"{path} was written with different {changed}. Use a new --output-dir or delete the old run."
            )
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**config, "created_at": _now()}, indent=2), encoding="utf-8")


def player_path(output_dir: Path, player_id: int) -> Path:
    return output_dir / "players" / f"player_{int(player_id)}.npz"


def score_player(
    player_id: int,
    seasons: list[int],
    data_dir: str,
    shot_group: str,
    config: dict[str, Any],
    output_dir: str,
) -> dict[str, Any]:
    started = time.time()
    sigma_grid = np.asarray(config["sigma_grid"], dtype=float)
    log_g_grid = np.asarray(config["log_g_grid"], dtype=float)
    reference_sigmas = np.asarray(config["reference_sigmas"], dtype=float)
    reference_index = np.array([int(np.argmin(np.abs(sigma_grid - value))) for value in reference_sigmas])

    shots, maps = load_player_data(player_id, seasons, data_dir=Path(data_dir))
    shots = _filter_shot_group(shots, shot_group)
    situations = prepare_hockey_situations(shots, maps)
    if not situations:
        raise ValueError(f"player {player_id} has no usable situations")

    num_shots = len(situations)
    curves = np.empty((num_shots, sigma_grid.size, log_g_grid.size), dtype=np.float32)
    blurred_gap = np.empty((num_shots, sigma_grid.size), dtype=float)
    shot_gap = np.empty((num_shots, sigma_grid.size), dtype=float)
    unblurred_gap = np.empty(num_shots, dtype=float)
    raw_max = np.empty(num_shots, dtype=float)
    for index, situation in enumerate(situations):
        result = shot_curves(situation, sigma_grid, log_g_grid)
        curves[index] = result.curves
        blurred_gap[index] = result.blurred_gap
        shot_gap[index] = result.shot_gap
        unblurred_gap[index] = result.raw_gap
        raw_max[index] = result.raw_max

    arrays: dict[str, np.ndarray] = {}
    for name, scaling in SCALINGS.items():
        log_lambda_grid = scaling.log_lambda_grid()
        factor = scaling_factor(scaling, blurred_gap, unblurred_gap[:, None])
        arrays[f"log_lambda_{name}"] = log_lambda_grid
        arrays[f"loglik_{name}"] = scaling_log_likelihood(curves, log_g_grid, np.log(factor), log_lambda_grid)

    destination = player_path(Path(output_dir), player_id)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        player_id=np.int64(player_id),
        seasons=np.asarray(seasons, dtype=np.int64),
        num_rows=np.int64(len(shots)),
        num_situations=np.int64(num_shots),
        sigma_grid=sigma_grid,
        log_g_grid=log_g_grid,
        event_ids=np.asarray([situation.event_id for situation in situations], dtype=np.int64),
        raw_gap=unblurred_gap,
        raw_max=raw_max,
        blurred_gap=blurred_gap.astype(np.float32),
        shot_gap=shot_gap.astype(np.float32),
        reference_sigmas=sigma_grid[reference_index],
        reference_curves=curves[:, reference_index, :],
        elapsed_seconds=np.float64(time.time() - started),
        **arrays,
    )
    temporary.replace(destination)
    return {"player_id": player_id, "num_situations": num_shots, "seconds": time.time() - started}


def ordered_players(manifest: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    ready = set(int(value) for value in manifest["ready_player_ids"])
    records = [record for record in manifest["players"] if int(record["player_id"]) in ready]
    records.sort(key=lambda record: int(record["player_id"]))
    order = np.random.default_rng(seed).permutation(len(records))
    return [records[index] for index in order]


def run(args: argparse.Namespace) -> int:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    config = run_config(args)
    _check_config(args.output_dir, config)

    records = ordered_players(manifest, args.shuffle_seed)
    if args.player_ids:
        wanted = {int(value) for value in args.player_ids}
        records = [record for record in records if int(record["player_id"]) in wanted]
    if args.max_players is not None:
        records = records[: args.max_players]
    pending = [
        record
        for record in records
        if args.overwrite or not player_path(args.output_dir, int(record["player_id"])).exists()
    ]
    print(f"{len(records)} players selected, {len(pending)} to run, {args.workers} workers", flush=True)

    failures: dict[int, str] = {}
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                score_player,
                int(record["player_id"]),
                [int(season) for season in record["seasons"]],
                manifest["data_dir"],
                manifest["shot_group"],
                config,
                str(args.output_dir),
            ): int(record["player_id"])
            for record in pending
        }
        for done, future in enumerate(as_completed(futures), start=1):
            player_id = futures[future]
            try:
                result = future.result()
                print(
                    f"[{done}/{len(pending)}] player {player_id}: {result['num_situations']} shots "
                    f"in {result['seconds']:.0f}s (elapsed {(time.time() - started) / 60:.1f} min)",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                failures[player_id] = f"{type(exc).__name__}: {exc}"
                print(f"[{done}/{len(pending)}] player {player_id} failed: {failures[player_id]}", flush=True)
    if failures:
        (args.output_dir / "failed_players.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    return 1 if failures else 0


def load_player_results(output_dir: Path, skip: tuple[str, ...] = ("reference_curves",)) -> list[dict[str, Any]]:
    """Finished player files, each as a dict of numpy arrays, without the bulky ``skip`` keys."""

    results = []
    for path in sorted((output_dir / "players").glob("player_*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        with np.load(path) as archive:
            results.append({key: archive[key] for key in archive.files if key not in skip})
    return results


def estimate_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for result in results:
        sigma_grid = result["sigma_grid"]
        for name in SCALINGS:
            log_likelihood = result[f"loglik_{name}"]
            summary = posterior_summary(log_likelihood, sigma_grid, result[f"log_lambda_{name}"])
            profile = profile_log_likelihood(log_likelihood)
            rows.append(
                {
                    "player_id": int(result["player_id"]),
                    "scaling": name,
                    "num_shots": int(result["num_rows"]),
                    "num_situations": int(result["num_situations"]),
                    **summary,
                    "lambda_top_profile_gap": float(-profile[-1]),
                    "lambda_bottom_profile_gap": float(-profile[0]),
                }
            )
    return rows


def roster_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for name, scaling in SCALINGS.items():
        subset = [row for row in rows if row["scaling"] == name and row["status"] == "ok"]
        if not subset:
            continue
        log_lambda = np.array([row["mean_log_lambda"] for row in subset])
        within = np.array([row["sd_log_lambda"] for row in subset])
        sigma = np.array([row["mean_sigma"] for row in subset])
        shots = np.array([row["num_situations"] for row in subset], dtype=float)
        high_edge = np.array([row["lambda_mass_high_edge"] for row in subset])
        low_edge = np.array([row["lambda_mass_low_edge"] for row in subset])
        top_gap = np.array([row["lambda_top_profile_gap"] for row in subset])
        between = float(np.std(log_lambda))
        lower, upper = np.quantile(log_lambda, [0.25, 0.75])
        robust_between = float(upper - lower) / 1.349
        summary[name] = {
            "label": scaling.label,
            "players": len(subset),
            "lambda_grid": [float(10.0**bound) for bound in scaling.log10_lambda_bounds],
            "mean_lambda": float(np.exp(np.mean(log_lambda))),
            "median_lambda": float(np.exp(np.median(log_lambda))),
            "min_lambda": float(np.exp(np.min(log_lambda))),
            "max_lambda": float(np.exp(np.max(log_lambda))),
            "between_player_sd_log_lambda": between,
            "robust_between_player_sd_log_lambda": robust_between,
            "median_posterior_sd_log_lambda": float(np.median(within)),
            "separation_ratio": between / float(np.median(within)),
            "robust_separation_ratio": robust_between / float(np.median(within)),
            "mean_sigma": float(np.mean(sigma)),
            "between_player_sd_sigma": float(np.std(sigma)),
            "corr_log_lambda_log_sigma": float(np.corrcoef(log_lambda, np.log(sigma))[0, 1]),
            "corr_log_lambda_shots": float(np.corrcoef(log_lambda, shots)[0, 1]),
            "players_with_high_edge_mass_over_5pct": int(np.sum(high_edge > 0.05)),
            "players_with_low_edge_mass_over_5pct": int(np.sum(low_edge > 0.05)),
            "players_unbounded_above": int(np.sum(top_gap < UNBOUNDED_PROFILE_GAP)),
        }
    return summary


def compare_with_pooled(rows: list[dict[str, Any]], pooled_path: Path) -> dict[str, Any] | None:
    if not pooled_path.exists():
        return None
    with pooled_path.open(encoding="utf-8") as handle:
        pooled = {int(row["player_id"]): row for row in csv.DictReader(handle)}
    pairs = [
        (row["mean_log_lambda"], float(pooled[row["player_id"]]["jeeds_mean_log_lambda"]),
         row["mean_sigma"], float(pooled[row["player_id"]]["jeeds_mean_sigma"]))
        for row in rows
        if row["scaling"] == "peak_avg" and row["status"] == "ok" and row["player_id"] in pooled
    ]
    if not pairs:
        return None
    ours, theirs, our_sigma, their_sigma = (np.array(values) for values in zip(*pairs))
    return {
        "players": len(pairs),
        "max_abs_diff_log_lambda": float(np.max(np.abs(ours - theirs))),
        "median_abs_diff_log_lambda": float(np.median(np.abs(ours - theirs))),
        "corr_log_lambda": float(np.corrcoef(ours, theirs)[0, 1]),
        "max_abs_diff_sigma": float(np.max(np.abs(our_sigma - their_sigma))),
        "note": "pooled run used 100 sigma x 250 lambda; differences come from the effective-sharpness interpolation",
    }


def aggregate(args: argparse.Namespace) -> int:
    results = load_player_results(args.output_dir)
    if not results:
        print(f"No finished players under {args.output_dir}.")
        return 1
    rows = estimate_rows(results)
    estimates_path = args.output_dir / "player_estimates.csv"
    with estimates_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=ESTIMATE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "created_at": _now(),
        "players": len(results),
        "scalings": roster_summary(rows),
        "peak_avg_vs_pooled_run": compare_with_pooled(rows, args.pooled_results),
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {estimates_path}")
    print(f"wrote {summary_path}")
    for name, stats in payload["scalings"].items():
        print(
            f"{name:15s} n={stats['players']:3d}  λ {stats['min_lambda']:9.3g}–{stats['max_lambda']:<9.3g} "
            f"between sd {stats['between_player_sd_log_lambda']:.3f} (robust {stats['robust_between_player_sd_log_lambda']:.3f})  "
            f"within sd {stats['median_posterior_sd_log_lambda']:.3f}  ratio {stats['separation_ratio']:.2f} "
            f"(robust {stats['robust_separation_ratio']:.2f})  corr(logλ,logσ) {stats['corr_log_lambda_log_sigma']:+.2f}  "
            f"σ̄ {stats['mean_sigma']:.4f}  unbounded above {stats['players_unbounded_above']}"
        )
    if payload["peak_avg_vs_pooled_run"]:
        print("peak_avg vs pooled run:", payload["peak_avg_vs_pooled_run"])
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="Score players and save per-player likelihood grids.")
    run_parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    run_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    run_parser.add_argument("--workers", type=int, default=1)
    run_parser.add_argument("--max-players", type=int, default=None)
    run_parser.add_argument("--player-ids", type=int, nargs="+", default=None)
    run_parser.add_argument("--num-sigma", type=int, default=DEFAULT_NUM_SIGMA)
    run_parser.add_argument("--num-g", type=int, default=DEFAULT_NUM_G)
    run_parser.add_argument("--log10-g-bounds", type=float, nargs=2, default=DEFAULT_LOG10_G_BOUNDS)
    run_parser.add_argument("--reference-sigmas", type=float, nargs="+", default=list(DEFAULT_REFERENCE_SIGMAS))
    run_parser.add_argument("--shuffle-seed", type=int, default=DEFAULT_SHUFFLE_SEED)
    run_parser.add_argument("--overwrite", action="store_true")
    run_parser.set_defaults(func=run)

    aggregate_parser = sub.add_parser("aggregate", help="Posterior summaries for every finished player.")
    aggregate_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    aggregate_parser.add_argument("--pooled-results", type=Path, default=DEFAULT_POOLED_RESULTS)
    aggregate_parser.set_defaults(func=aggregate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
