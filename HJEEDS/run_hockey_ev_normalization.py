"""Independent hockey JEEDS under each EV scaling, on the pooled five-season roster.

Every player in the pooled HJEEDS manifest is scored once per shot on an
effective-sharpness grid (see :mod:`HJEEDS.hockey_ev_normalization`). The
scalings, and the narrowed 1-10 lambda grid, are read off those curves. The
sigma grid and shot filter match the pooled run, so ``peak_avg`` reproduces its
independent JEEDS estimates.

``div_max`` divides blurred xG by its max. Score it in a new directory. The
finished ``ev_normalization`` estimates stay the peak-above-average baseline:
``aggregate`` checks that this pass's ``peak_avg`` matches them and reports
Spearman rank agreement of ``div_max`` against ``peak_avg``.

Optional ``--min-raw-max`` drops shots whose unblurred xG-map peak is below the
cutoff before the likelihood is built. Optional ``--scalings`` limits which
scalings are scored (default: every scaling). Peak-cutoff reruns use a new
output directory per cutoff; the config check refuses to mix cutoffs.

On the cluster, one array task scores one player and a follow-up job aggregates::

    sbatch run_hockey_ev_normalization.sbatch
    sbatch run_hockey_ev_raw_min_peak.sbatch 0.1

Finished players are skipped, so submitting that script again continues the
roster. Do not point the output directory at the finished peak-above-average
run: its saved config does not list ``div_max``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from BlackhawksSkillEstimation.BlackhawksJEEDS import EV_BLUR_MAX_SIGMA_BINS, load_player_data
from HJEEDS.hockey_adapter import HockeySituation, prepare_hockey_situations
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
MAX_COMPARISON_OUTPUT_DIR = Path("Data/Hockey/experiments/ev_normalization_max")
DEFAULT_BASELINE_ESTIMATES = DEFAULT_OUTPUT_DIR / "player_estimates.csv"
DEFAULT_UNFILTERED_RAW_ESTIMATES = MAX_COMPARISON_OUTPUT_DIR / "player_estimates.csv"
DEFAULT_NUM_SIGMA = 100
DEFAULT_LOG10_G_BOUNDS = (-5.0, 6.0)
DEFAULT_NUM_G = 530
DEFAULT_REFERENCE_SIGMAS = (0.03, 0.05, 0.08)
DEFAULT_SHUFFLE_SEED = 0
CONFIG_MATCH_KEYS = (
    "sigma_grid",
    "log_g_grid",
    "reference_sigmas",
    "scalings",
    "scaling_names",
    "min_raw_max",
    "ev_blur_max_sigma_bins",
)

ESTIMATE_FIELDS = [
    "player_id",
    "scaling",
    "num_shots",
    "num_situations",
    "num_situations_before_filter",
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


def resolve_scaling_names(names: Sequence[str] | None) -> list[str]:
    """Ordered scaling names to score. Default is every entry in ``SCALINGS``."""

    if not names:
        return list(SCALINGS)
    unknown = [name for name in names if name not in SCALINGS]
    if unknown:
        valid = ", ".join(SCALINGS)
        raise ValueError(f"Unknown scaling(s) {unknown}. Valid names: {valid}")
    seen: set[str] = set()
    ordered: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def filter_by_min_raw_max(
    situations: Sequence[HockeySituation],
    min_raw_max: float | None,
) -> list[HockeySituation]:
    """Keep situations whose unblurred xG-map peak is at least ``min_raw_max``.

    ``None`` leaves the list unchanged. Dropped shots are never blurred.
    """

    if min_raw_max is None:
        return list(situations)
    cutoff = float(min_raw_max)
    return [
        situation
        for situation in situations
        if float(np.max(situation.utility_grid)) >= cutoff
    ]


def run_config(args: argparse.Namespace) -> dict[str, Any]:
    sigma_grid = make_hockey_sigma_grid(args.num_sigma)
    low, high = args.log10_g_bounds
    log_g_grid = np.linspace(low * np.log(10.0), high * np.log(10.0), args.num_g)
    scaling_names = resolve_scaling_names(getattr(args, "scalings", None))
    min_raw_max = getattr(args, "min_raw_max", None)
    return {
        "manifest": str(args.manifest),
        "sigma_grid": sigma_grid.tolist(),
        "log_g_grid": log_g_grid.tolist(),
        "reference_sigmas": [float(value) for value in args.reference_sigmas],
        "scaling_names": scaling_names,
        "scalings": {
            name: {
                "label": SCALINGS[name].label,
                "factor": SCALINGS[name].factor,
                "log10_lambda_bounds": list(SCALINGS[name].log10_lambda_bounds),
                "num_lambda": SCALINGS[name].num_lambda,
            }
            for name in scaling_names
        },
        "min_raw_max": None if min_raw_max is None else float(min_raw_max),
        "ev_blur_max_sigma_bins": float(EV_BLUR_MAX_SIGMA_BINS),
        "shuffle_seed": int(args.shuffle_seed),
    }


def _normalize_saved_config(saved: dict[str, Any]) -> dict[str, Any]:
    """Fill defaults for configs written before min-raw-max / scaling selection."""

    normalized = dict(saved)
    if "scaling_names" not in normalized:
        normalized["scaling_names"] = list(normalized.get("scalings", SCALINGS))
    if "min_raw_max" not in normalized:
        normalized["min_raw_max"] = None
    return normalized


def _config_matches(path: Path, config: dict[str, Any]) -> None:
    saved = _normalize_saved_config(json.loads(path.read_text(encoding="utf-8")))
    changed = [key for key in CONFIG_MATCH_KEYS if saved.get(key) != config[key]]
    if changed:
        raise ValueError(
            f"{path} was written with different {changed}. Use a new --output-dir or delete the old run."
        )


def _check_config(output_dir: Path, config: dict[str, Any]) -> None:
    """Refuse to mix grids, and let array tasks create the file once."""

    path = output_dir / "run_config.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    if path.exists():
        _config_matches(path, config)
        return
    temporary = output_dir / f"run_config.{os.getpid()}.tmp"
    temporary.write_text(json.dumps({**config, "created_at": _now()}, indent=2), encoding="utf-8")
    try:
        os.link(temporary, path)
    except FileExistsError:
        temporary.unlink(missing_ok=True)
        _config_matches(path, config)
        return
    temporary.unlink(missing_ok=True)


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
    scaling_names = resolve_scaling_names(config.get("scaling_names"))
    min_raw_max = config.get("min_raw_max")

    shots, maps = load_player_data(player_id, seasons, data_dir=Path(data_dir))
    shots = _filter_shot_group(shots, shot_group)
    situations = prepare_hockey_situations(shots, maps)
    num_before_filter = len(situations)
    situations = filter_by_min_raw_max(situations, min_raw_max)
    if not situations:
        cutoff = "none" if min_raw_max is None else f"{float(min_raw_max):g}"
        raise ValueError(
            f"player {player_id} has no usable situations "
            f"(saw {num_before_filter} before min_raw_max={cutoff})"
        )

    num_shots = len(situations)
    curves = np.empty((num_shots, sigma_grid.size, log_g_grid.size), dtype=np.float32)
    blurred_gap = np.empty((num_shots, sigma_grid.size), dtype=float)
    blurred_max = np.empty((num_shots, sigma_grid.size), dtype=float)
    shot_gap = np.empty((num_shots, sigma_grid.size), dtype=float)
    unblurred_gap = np.empty(num_shots, dtype=float)
    raw_max = np.empty(num_shots, dtype=float)
    for index, situation in enumerate(situations):
        result = shot_curves(situation, sigma_grid, log_g_grid)
        curves[index] = result.curves
        blurred_gap[index] = result.blurred_gap
        blurred_max[index] = result.blurred_max
        shot_gap[index] = result.shot_gap
        unblurred_gap[index] = result.raw_gap
        raw_max[index] = result.raw_max

    arrays: dict[str, np.ndarray] = {}
    for name in scaling_names:
        scaling = SCALINGS[name]
        log_lambda_grid = scaling.log_lambda_grid()
        factor = scaling_factor(scaling, blurred_gap, unblurred_gap[:, None], blurred_max)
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
        num_situations_before_filter=np.int64(num_before_filter),
        sigma_grid=sigma_grid,
        log_g_grid=log_g_grid,
        event_ids=np.asarray([situation.event_id for situation in situations], dtype=np.int64),
        raw_gap=unblurred_gap,
        raw_max=raw_max,
        blurred_gap=blurred_gap.astype(np.float32),
        blurred_max=blurred_max.astype(np.float32),
        shot_gap=shot_gap.astype(np.float32),
        reference_sigmas=sigma_grid[reference_index],
        reference_curves=curves[:, reference_index, :],
        elapsed_seconds=np.float64(time.time() - started),
        **arrays,
    )
    temporary.replace(destination)
    return {
        "player_id": player_id,
        "num_situations": num_shots,
        "num_situations_before_filter": num_before_filter,
        "seconds": time.time() - started,
    }


def _failure_path(output_dir: Path, player_id: int) -> Path:
    return output_dir / "failures" / f"player_{int(player_id)}.json"


def _record_failure(output_dir: Path, player_id: int, message: str) -> None:
    path = _failure_path(output_dir, player_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"player_id": int(player_id), "error": message}, indent=2), encoding="utf-8")


def _clear_failure(output_dir: Path, player_id: int) -> None:
    _failure_path(output_dir, player_id).unlink(missing_ok=True)


def load_failures(output_dir: Path) -> dict[str, str]:
    """Per-player errors written by array tasks. Keys are player ids."""

    failure_dir = output_dir / "failures"
    if not failure_dir.exists():
        return {}
    failures: dict[str, str] = {}
    for path in sorted(failure_dir.glob("player_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        failures[str(payload["player_id"])] = str(payload["error"])
    return failures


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
    if args.player_index is not None:
        index = int(args.player_index)
        if index < 0 or index >= len(records):
            raise IndexError(f"player index {index} outside 0..{len(records) - 1}")
        records = [records[index]]
    else:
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
    cutoff = config["min_raw_max"]
    cutoff_text = "none" if cutoff is None else f"{float(cutoff):g}"
    print(
        f"{len(records)} players selected, {len(pending)} to run, {args.workers} workers; "
        f"scalings={config['scaling_names']}; min_raw_max={cutoff_text}",
        flush=True,
    )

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
                _clear_failure(args.output_dir, player_id)
                before = result.get("num_situations_before_filter", result["num_situations"])
                print(
                    f"[{done}/{len(pending)}] player {player_id}: "
                    f"{result['num_situations']}/{before} shots "
                    f"in {result['seconds']:.0f}s (elapsed {(time.time() - started) / 60:.1f} min)",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                message = f"{type(exc).__name__}: {exc}"
                failures[player_id] = message
                _record_failure(args.output_dir, player_id, message)
                print(f"[{done}/{len(pending)}] player {player_id} failed: {message}", flush=True)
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
            if f"loglik_{name}" not in result or f"log_lambda_{name}" not in result:
                continue
            log_likelihood = result[f"loglik_{name}"]
            summary = posterior_summary(log_likelihood, sigma_grid, result[f"log_lambda_{name}"])
            profile = profile_log_likelihood(log_likelihood)
            before = result.get("num_situations_before_filter", result["num_situations"])
            rows.append(
                {
                    "player_id": int(result["player_id"]),
                    "scaling": name,
                    "num_shots": int(result["num_rows"]),
                    "num_situations": int(result["num_situations"]),
                    "num_situations_before_filter": int(before),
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


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    rank_left = np.argsort(np.argsort(left))
    rank_right = np.argsort(np.argsort(right))
    return float(np.corrcoef(rank_left, rank_right)[0, 1])


def _median_abs_rank_change(left: np.ndarray, right: np.ndarray) -> float:
    rank_left = np.argsort(np.argsort(left)).astype(float)
    rank_right = np.argsort(np.argsort(right)).astype(float)
    return float(np.median(np.abs(rank_left - rank_right)))


def _paired_rows(
    rows: list[dict[str, Any]],
    scaling: str,
    other_rows: list[dict[str, Any]],
    other_scaling: str,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    other = {
        int(row["player_id"]): row
        for row in other_rows
        if row["scaling"] == other_scaling and row.get("status", "ok") == "ok"
    }
    return [
        (row, other[int(row["player_id"])])
        for row in rows
        if row["scaling"] == scaling and row["status"] == "ok" and int(row["player_id"]) in other
    ]


def peak_avg_checksum(rows: list[dict[str, Any]], baseline_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """How far this pass's peak-above-average estimates sit from a saved run."""

    pairs = _paired_rows(rows, "peak_avg", baseline_rows, "peak_avg")
    if not pairs:
        return None
    ours_lambda = np.array([left["mean_log_lambda"] for left, _ in pairs])
    saved_lambda = np.array([right["mean_log_lambda"] for _, right in pairs])
    ours_sigma = np.array([left["mean_sigma"] for left, _ in pairs])
    saved_sigma = np.array([right["mean_sigma"] for _, right in pairs])
    lambda_gap = np.abs(ours_lambda - saved_lambda)
    sigma_gap = np.abs(ours_sigma - saved_sigma)
    return {
        "players": len(pairs),
        "max_abs_diff_log_lambda": float(np.max(lambda_gap)),
        "median_abs_diff_log_lambda": float(np.median(lambda_gap)),
        "max_abs_diff_sigma": float(np.max(sigma_gap)),
        "median_abs_diff_sigma": float(np.median(sigma_gap)),
    }


def rank_agreement(rows: list[dict[str, Any]], scaling: str, reference: str = "peak_avg") -> dict[str, Any] | None:
    """Spearman correlation and median absolute rank change against ``reference``."""

    pairs = _paired_rows(rows, scaling, rows, reference)
    if len(pairs) < 2:
        return None
    agreement = {"players": len(pairs)}
    for field, label in (("mean_log_lambda", "log_lambda"), ("mean_sigma", "sigma")):
        left = np.array([row[field] for row, _ in pairs])
        right = np.array([other[field] for _, other in pairs])
        agreement[f"spearman_{label}"] = _spearman(left, right)
        agreement[f"median_abs_rank_change_{label}"] = _median_abs_rank_change(left, right)
    return agreement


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


def compare_raw_with_unfiltered(
    rows: list[dict[str, Any]],
    unfiltered_rows: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """How many filtered raw fits remain on the λ ceiling vs the unfiltered raw run."""

    filtered = [row for row in rows if row["scaling"] == "raw" and row["status"] == "ok"]
    if not filtered:
        return None
    unfiltered = {
        int(row["player_id"]): row
        for row in unfiltered_rows
        if row["scaling"] == "raw" and row.get("status", "ok") == "ok"
    }
    filtered_unbounded = int(
        sum(1 for row in filtered if float(row["lambda_top_profile_gap"]) < UNBOUNDED_PROFILE_GAP)
    )
    unfiltered_matched = [unfiltered[int(row["player_id"])] for row in filtered if int(row["player_id"]) in unfiltered]
    unfiltered_unbounded = None
    if unfiltered_matched and all("lambda_top_profile_gap" in row for row in unfiltered_matched):
        unfiltered_unbounded = int(
            sum(
                1
                for row in unfiltered_matched
                if float(row["lambda_top_profile_gap"]) < UNBOUNDED_PROFILE_GAP
            )
        )
    elif unfiltered:
        # Lightweight CSV loads may omit the gap; fall back to high-edge mass when present.
        with_edge = [row for row in unfiltered_matched if "lambda_mass_high_edge" in row]
        if with_edge:
            unfiltered_unbounded = int(sum(1 for row in with_edge if float(row["lambda_mass_high_edge"]) > 0.05))
    return {
        "players": len(filtered),
        "players_matched_unfiltered": len(unfiltered_matched),
        "filtered_unbounded_above": filtered_unbounded,
        "unfiltered_unbounded_above": unfiltered_unbounded,
        "unfiltered_players": len(unfiltered),
    }


def load_estimate_rows(path: Path) -> list[dict[str, Any]]:
    """Rows of a ``player_estimates.csv``, with the comparison fields as floats."""

    float_fields = (
        "mean_log_lambda",
        "mean_sigma",
        "lambda_top_profile_gap",
        "lambda_bottom_profile_gap",
        "lambda_mass_high_edge",
        "lambda_mass_low_edge",
        "num_situations",
        "num_shots",
    )
    with path.open(encoding="utf-8") as handle:
        loaded = []
        for row in csv.DictReader(handle):
            parsed: dict[str, Any] = {
                "player_id": int(row["player_id"]),
                "scaling": row["scaling"],
                "status": row.get("status", "ok"),
            }
            for field in float_fields:
                text = row.get(field, "")
                if text not in (None, ""):
                    parsed[field] = float(text)
            loaded.append(parsed)
    return loaded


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
    baseline_rows = load_estimate_rows(args.baseline_estimates) if args.baseline_estimates.exists() else None
    unfiltered_path = getattr(args, "unfiltered_estimates", None)
    unfiltered_rows = (
        load_estimate_rows(unfiltered_path)
        if unfiltered_path is not None and Path(unfiltered_path).exists()
        else None
    )
    payload = {
        "created_at": _now(),
        "players": len(results),
        "scalings": roster_summary(rows),
        "peak_avg_vs_pooled_run": compare_with_pooled(rows, args.pooled_results),
        "peak_avg_vs_saved": peak_avg_checksum(rows, baseline_rows) if baseline_rows is not None else None,
        "div_max_vs_peak_avg": rank_agreement(rows, "div_max"),
        "raw_vs_unfiltered": (
            compare_raw_with_unfiltered(rows, unfiltered_rows) if unfiltered_rows is not None else None
        ),
        "failures": load_failures(args.output_dir),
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
    if payload["peak_avg_vs_saved"]:
        print("peak_avg vs saved baseline:", payload["peak_avg_vs_saved"])
    if payload["div_max_vs_peak_avg"]:
        print("div_max vs peak_avg:", payload["div_max_vs_peak_avg"])
    if payload["raw_vs_unfiltered"]:
        comparison = payload["raw_vs_unfiltered"]
        print(
            "raw vs unfiltered: "
            f"filtered unbounded above {comparison['filtered_unbounded_above']}/{comparison['players']}; "
            f"unfiltered unbounded above {comparison['unfiltered_unbounded_above']}"
            f"/{comparison['players_matched_unfiltered']}"
        )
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
    run_parser.add_argument(
        "--player-index",
        type=int,
        default=None,
        help="Score one player: the index into the shuffled ready roster. Slurm array tasks pass this.",
    )
    run_parser.add_argument("--num-sigma", type=int, default=DEFAULT_NUM_SIGMA)
    run_parser.add_argument("--num-g", type=int, default=DEFAULT_NUM_G)
    run_parser.add_argument("--log10-g-bounds", type=float, nargs=2, default=DEFAULT_LOG10_G_BOUNDS)
    run_parser.add_argument("--reference-sigmas", type=float, nargs="+", default=list(DEFAULT_REFERENCE_SIGMAS))
    run_parser.add_argument("--shuffle-seed", type=int, default=DEFAULT_SHUFFLE_SEED)
    run_parser.add_argument(
        "--min-raw-max",
        type=float,
        default=None,
        help="Keep only shots whose unblurred xG-map peak is at least this value.",
    )
    run_parser.add_argument(
        "--scalings",
        nargs="+",
        default=None,
        metavar="NAME",
        help=f"Scalings to score (default: all). Choices: {', '.join(SCALINGS)}.",
    )
    run_parser.add_argument("--overwrite", action="store_true")
    run_parser.set_defaults(func=run)

    aggregate_parser = sub.add_parser("aggregate", help="Posterior summaries for every finished player.")
    aggregate_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    aggregate_parser.add_argument("--pooled-results", type=Path, default=DEFAULT_POOLED_RESULTS)
    aggregate_parser.add_argument("--baseline-estimates", type=Path, default=DEFAULT_BASELINE_ESTIMATES)
    aggregate_parser.add_argument(
        "--unfiltered-estimates",
        type=Path,
        default=DEFAULT_UNFILTERED_RAW_ESTIMATES,
        help="Unfiltered player_estimates.csv used to compare raw unbounded counts.",
    )
    aggregate_parser.set_defaults(func=aggregate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
