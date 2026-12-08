"""Comparison figures for raw JEEDS after a peak-xG shot filter.

Reads estimates from a ``--min-raw-max`` run and the unfiltered raw estimates
from the finished EV-normalization study::

    conda run -n skill-estimation python -m HJEEDS.plot_hockey_ev_raw_min_peak \\
        --output-dir Data/Hockey/experiments/ev_raw_min_peak_0p1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from HJEEDS.hockey_ev_normalization import SCALINGS
from HJEEDS.run_hockey_ev_normalization import (
    DEFAULT_UNFILTERED_RAW_ESTIMATES,
    UNBOUNDED_PROFILE_GAP,
    compare_raw_with_unfiltered,
    load_estimate_rows,
)


def _raw_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row["scaling"] == "raw" and row.get("status", "ok") == "ok"]


def _load_run_cutoff(output_dir: Path, fallback: float | None) -> float | None:
    config_path = output_dir / "run_config.json"
    if config_path.exists():
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        value = payload.get("min_raw_max")
        if value is not None:
            return float(value)
    return fallback


def plot_filtered_lambda_vs_sigma(rows: list[dict[str, Any]], path: Path, min_raw_max: float | None) -> None:
    raw = _raw_rows(rows)
    if not raw:
        print(f"no raw estimates to plot at {path}")
        return
    sigma = np.array([row["mean_sigma"] for row in raw], dtype=float)
    lam = np.exp(np.array([row["mean_log_lambda"] for row in raw], dtype=float))
    shots = np.array([row.get("num_situations", np.nan) for row in raw], dtype=float)
    figure, axis = plt.subplots(figsize=(5.4, 4.6))
    points = axis.scatter(sigma, lam, c=shots, cmap="viridis", s=14, norm=LogNorm())
    axis.set_yscale("log")
    axis.set_xlabel("posterior mean σ (rad)")
    axis.set_ylabel("posterior mean λ")
    low, high = SCALINGS["raw"].log10_lambda_bounds
    axis.axhline(10.0**high, color="black", linestyle=":", linewidth=1.0)
    cutoff = "none" if min_raw_max is None else f"{float(min_raw_max):g}"
    unbounded = sum(1 for row in raw if float(row.get("lambda_top_profile_gap", np.inf)) < UNBOUNDED_PROFILE_GAP)
    axis.set_title(
        f"No normalization, shots with raw xG peak ≥ {cutoff}\n"
        f"{len(raw)} players; {unbounded} unbounded at the λ ceiling",
        fontsize=11,
    )
    figure.colorbar(points, ax=axis, label="player's number of shots kept")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {path}")


def plot_filtered_vs_unfiltered(
    filtered_rows: list[dict[str, Any]],
    unfiltered_rows: list[dict[str, Any]],
    path: Path,
    min_raw_max: float | None,
) -> None:
    filtered = {int(row["player_id"]): row for row in _raw_rows(filtered_rows)}
    unfiltered = {int(row["player_id"]): row for row in _raw_rows(unfiltered_rows)}
    shared = sorted(set(filtered) & set(unfiltered))
    if not shared:
        print(f"no shared players to plot at {path}")
        return
    x = np.exp(np.array([unfiltered[player_id]["mean_log_lambda"] for player_id in shared], dtype=float))
    y = np.exp(np.array([filtered[player_id]["mean_log_lambda"] for player_id in shared], dtype=float))
    shots = np.array(
        [filtered[player_id].get("num_situations", np.nan) for player_id in shared],
        dtype=float,
    )
    figure, axis = plt.subplots(figsize=(5.4, 4.6))
    points = axis.scatter(x, y, c=shots, cmap="viridis", s=14, norm=LogNorm())
    axis.set_xscale("log")
    axis.set_yscale("log")
    low, high = SCALINGS["raw"].log10_lambda_bounds
    ceiling = 10.0**high
    axis.axhline(ceiling, color="black", linestyle=":", linewidth=1.0)
    axis.axvline(ceiling, color="black", linestyle=":", linewidth=1.0)
    limits = [min(x.min(), y.min()), max(x.max(), y.max(), ceiling)]
    axis.plot(limits, limits, color="black", linewidth=0.8)
    axis.set_xlim(limits[0] / 1.5, limits[1] * 1.5)
    axis.set_ylim(limits[0] / 1.5, limits[1] * 1.5)
    cutoff = "none" if min_raw_max is None else f"{float(min_raw_max):g}"
    comparison = compare_raw_with_unfiltered(filtered_rows, unfiltered_rows) or {}
    axis.set_xlabel("λ̂, unfiltered raw (no peak cutoff)")
    axis.set_ylabel(f"λ̂, filtered raw (peak ≥ {cutoff})")
    axis.set_title(
        f"Same players before vs after the peak cutoff\n"
        f"filtered unbounded {comparison.get('filtered_unbounded_above', '?')}/"
        f"{comparison.get('players', len(shared))}; "
        f"unfiltered unbounded {comparison.get('unfiltered_unbounded_above', '?')}/"
        f"{comparison.get('players_matched_unfiltered', len(shared))}",
        fontsize=11,
    )
    figure.colorbar(points, ax=axis, label="shots kept after filter")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {path}")


def make_plots(args: argparse.Namespace) -> int:
    output_dir = args.output_dir
    estimates_path = output_dir / "player_estimates.csv"
    if not estimates_path.exists():
        print(f"No estimates at {estimates_path}. Run aggregate first.")
        return 1
    filtered_rows = load_estimate_rows(estimates_path)
    unfiltered_rows = (
        load_estimate_rows(args.unfiltered_estimates) if args.unfiltered_estimates.exists() else []
    )
    min_raw_max = _load_run_cutoff(output_dir, args.min_raw_max)
    figures_dir = output_dir / "figures"
    plot_filtered_lambda_vs_sigma(filtered_rows, figures_dir / "01_lambda_vs_sigma.png", min_raw_max)
    if unfiltered_rows:
        plot_filtered_vs_unfiltered(
            filtered_rows,
            unfiltered_rows,
            figures_dir / "02_filtered_vs_unfiltered.png",
            min_raw_max,
        )
        comparison = compare_raw_with_unfiltered(filtered_rows, unfiltered_rows)
        if comparison is not None:
            print(
                "raw vs unfiltered: "
                f"filtered unbounded above {comparison['filtered_unbounded_above']}/{comparison['players']}; "
                f"unfiltered unbounded above {comparison['unfiltered_unbounded_above']}"
                f"/{comparison['players_matched_unfiltered']}"
            )
    else:
        print(f"unfiltered estimates missing at {args.unfiltered_estimates}; skipped panel 02")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--unfiltered-estimates", type=Path, default=DEFAULT_UNFILTERED_RAW_ESTIMATES)
    parser.add_argument(
        "--min-raw-max",
        type=float,
        default=None,
        help="Cutoff label for titles when run_config.json is absent.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    return make_plots(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
