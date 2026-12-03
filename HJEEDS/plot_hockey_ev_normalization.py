"""Figures for the hockey EV-scaling comparison.

Reads the per-player grids written by :mod:`HJEEDS.run_hockey_ev_normalization`
and, for the surface gallery, one donor player's cached shot maps::

    conda run -n skill-estimation python -m HJEEDS.plot_hockey_ev_normalization
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from HJEEDS.hockey_ev_normalization import (
    SCALINGS,
    fed_surface,
    interpolate_curves,
    profile_log_likelihood,
    raw_gap,
    scaling_factor,
    softmax_policy,
)
from HJEEDS.hockey_synthetic_player import load_donor_situations
from HJEEDS.run_hockey_ev_normalization import (
    DEFAULT_BASELINE_ESTIMATES,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_POOLED_RESULTS,
    compare_with_pooled,
    estimate_rows,
    load_estimate_rows,
    load_player_results,
    peak_avg_checksum,
    rank_agreement,
    roster_summary,
)


MAIN_SCALINGS = ("raw", "peak_avg", "restored")
COLORS = {
    "raw": "#0072B2",
    "peak_avg": "#D55E00",
    "peak_avg_1_10": "#E69F00",
    "div_max": "#CC79A7",
    "restored": "#009E73",
}
SHORT_LABELS = {
    "raw": "No normalization",
    "peak_avg": "Peak-above-average\n(current)",
    "peak_avg_1_10": "Current,\nλ grid 1–10",
    "div_max": "Divide by max",
    "restored": "Blur shape, raw xG amplitude\n(experimental)",
}
FALLBACK_LAMBDAS = {"raw": 1e4, "peak_avg": 3.7, "restored": 10.0}
DEFAULT_DONOR = 950160
DEFAULT_SIGMA = 0.05
LOW_XG_PEAK = 0.1


def _rows_by_scaling(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {name: [] for name in SCALINGS}
    for row in rows:
        if row["status"] == "ok":
            grouped[row["scaling"]].append(row)
    return grouped


def roster_lambdas(grouped: dict[str, list[dict[str, Any]]]) -> dict[str, float]:
    lambdas = {}
    for name in MAIN_SCALINGS:
        values = [row["mean_log_lambda"] for row in grouped.get(name, [])]
        lambdas[name] = float(np.exp(np.median(values))) if values else FALLBACK_LAMBDAS[name]
    return lambdas


def _angular_extent(situation) -> list[float]:
    angles = situation.target_angles.reshape(*situation.utility_grid.shape, 2)
    return [
        float(angles[..., 0].min()),
        float(angles[..., 0].max()),
        float(angles[..., 1].min()),
        float(angles[..., 1].max()),
    ]


def pick_example_shots(situations, quantiles=(0.15, 0.5, 0.9)):
    """Shots at low, middle, and high unblurred xG peak-above-average.

    Shots on or near the ice line, where elevation is clamped, and shots
    outside the target window are skipped so the observed shot is visible.
    """

    def inside(situation) -> bool:
        left, right, bottom, top = _angular_extent(situation)
        direction, elevation = situation.executed_action
        return left <= direction <= right and 0.02 <= elevation <= top

    visible = [situation for situation in situations if inside(situation)]
    gaps = np.array([raw_gap(situation.utility_grid) for situation in visible])
    order = np.argsort(gaps)
    return [visible[order[int(q * (len(order) - 1))]] for q in quantiles]


def plot_fed_surfaces(examples, sigma: float, path: Path) -> None:
    """What reaches ``softmax(lambda * V)``: the same three shots under each scaling.

    Each column shares one color scale across shots, so a faint panel is a
    small surface, not a styling choice.
    """

    columns = [
        ("Raw xG map\n(before blur)", None),
        (f"No normalization\nV = blurred xG at σ = {sigma:g} rad", SCALINGS["raw"]),
        ("Peak-above-average (current)\nV = blurred / (blurred max − mean)", SCALINGS["peak_avg"]),
        ("Blur shape, raw xG amplitude (experimental)\nV = current V × (raw max − raw mean)", SCALINGS["restored"]),
    ]
    surfaces = []
    for situation in examples:
        row = [np.asarray(situation.utility_grid, dtype=float)]
        for _, scaling in columns[1:]:
            row.append(fed_surface(scaling, situation.utility_grid, sigma, situation.bin_size).reshape(situation.utility_grid.shape))
        surfaces.append(row)

    figure, axes = plt.subplots(
        len(examples),
        len(columns),
        figsize=(4.4 * len(columns), 3.1 * len(examples)),
        squeeze=False,
        layout="constrained",
    )
    for column, (title, _) in enumerate(columns):
        stack = np.stack([row[column] for row in surfaces])
        low, high = float(np.min(stack)), float(np.max(stack))
        for row_index, situation in enumerate(examples):
            axis = axes[row_index, column]
            values = surfaces[row_index][column]
            image = axis.imshow(values, origin="lower", extent=_angular_extent(situation), aspect="auto", cmap="magma", vmin=low, vmax=high)
            axis.plot(*situation.executed_action, marker="x", color="cyan", markersize=9, markeredgewidth=2, clip_on=False)
            peak = situation.target_angles[int(np.argmax(values.reshape(-1)))]
            axis.plot(*peak, marker="*", color="white", markersize=9, markeredgecolor="black", markeredgewidth=0.6)
            axis.text(
                0.02,
                0.97,
                f"max {values.max():.3g}\nmax − mean {values.max() - values.mean():.3g}",
                transform=axis.transAxes,
                va="top",
                fontsize=8,
                color="white",
                bbox={"facecolor": "black", "alpha": 0.45, "pad": 2, "edgecolor": "none"},
            )
            if row_index == 0:
                axis.set_title(title, fontsize=10)
            if column == 0:
                axis.set_ylabel(f"raw xG peak {situation.utility_grid.max():.2f}\nelevation (rad)", fontsize=9)
            if row_index == len(examples) - 1:
                axis.set_xlabel("direction (rad)", fontsize=9)
            axis.tick_params(labelsize=7)
        figure.colorbar(image, ax=axes[:, column], shrink=0.8, location="bottom")
    figure.suptitle(
        "What JEEDS hands to softmax(λ·V). Color scale is shared down each column.  ✕ = observed shot, ★ = surface peak",
        fontsize=12,
    )
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {path}")


AIM_RATIO_CAP = 1e4


def _aim_ratio_text(sharpness: float) -> str:
    """``exp(sharpness)``: how much likelier the best cell is than a cell of average value."""

    if sharpness > np.log(AIM_RATIO_CAP):
        return f"10^{sharpness / np.log(10):.0f}×"
    return f"{np.exp(sharpness):.3g}×"


def plot_fed_policies(examples, sigma: float, lambdas: dict[str, float], path: Path) -> None:
    """The target distribution each scaling implies at its own roster-median lambda."""

    figure, axes = plt.subplots(len(examples), len(MAIN_SCALINGS), figsize=(4.4 * len(MAIN_SCALINGS), 3.1 * len(examples)), squeeze=False)
    for column, name in enumerate(MAIN_SCALINGS):
        scaling = SCALINGS[name]
        lam = lambdas[name]
        for row_index, situation in enumerate(examples):
            axis = axes[row_index, column]
            values = fed_surface(scaling, situation.utility_grid, sigma, situation.bin_size)
            policy = softmax_policy(values, lam)
            effective = lam * float(values.max() - values.mean())
            top = np.sort(policy)[::-1]
            cells_for_half = int(np.searchsorted(np.cumsum(top), 0.5) + 1)
            axis.imshow(policy.reshape(situation.utility_grid.shape), origin="lower", extent=_angular_extent(situation), aspect="auto", cmap="viridis")
            axis.plot(*situation.executed_action, marker="x", color="red", markersize=9, markeredgewidth=2, clip_on=False)
            axis.text(
                0.02,
                0.97,
                f"best spot vs average spot: {_aim_ratio_text(effective)}\nhalf the aim in {cells_for_half} of {policy.size} cells",
                transform=axis.transAxes,
                va="top",
                fontsize=8,
                color="white",
                bbox={"facecolor": "black", "alpha": 0.45, "pad": 2, "edgecolor": "none"},
            )
            if row_index == 0:
                axis.set_title(f"{SHORT_LABELS[name].replace(chr(10), ' ')}\nmedian player λ = {lam:.3g}", fontsize=10)
            if column == 0:
                axis.set_ylabel(f"raw xG peak {situation.utility_grid.max():.2f}\nelevation (rad)", fontsize=9)
            if row_index == len(examples) - 1:
                axis.set_xlabel("direction (rad)", fontsize=9)
            axis.tick_params(labelsize=7)
    figure.suptitle(
        "Where the model thinks the player was aiming: softmax(λ·V), same shots and columns as figure 1\n"
        f"Brighter = more likely target. σ = {sigma:g} rad.  ✕ = observed shot",
        fontsize=12,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {path}")


def plot_scale_vs_sigma(results, grouped, path: Path, max_shots: int = 6000, seed: int = 0) -> None:
    """How much blur shrinks the peak-above-average, and how much shots differ before blur."""

    sigma_grid = results[0]["sigma_grid"]
    blurred = np.concatenate([result["blurred_gap"] for result in results]).astype(float)
    unblurred = np.concatenate([result["raw_gap"] for result in results])
    if blurred.shape[0] > max_shots:
        keep = np.random.default_rng(seed).choice(blurred.shape[0], size=max_shots, replace=False)
        blurred, unblurred = blurred[keep], unblurred[keep]
    ratio = blurred / unblurred[:, None]
    sigmas = [row["mean_sigma"] for row in grouped.get("peak_avg", [])]

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for axis, values, label in (
        (axes[0], blurred, "blurred max − mean (xG)"),
        (axes[1], ratio, "blurred gap / unblurred gap"),
    ):
        median = np.nanmedian(values, axis=0)
        low, high = np.nanpercentile(values, [10, 90], axis=0)
        axis.fill_between(sigma_grid, low, high, color="#888888", alpha=0.3, label="10–90% of shots")
        axis.plot(sigma_grid, median, color="black", linewidth=2, label="median shot")
        if sigmas:
            axis.axvspan(min(sigmas), max(sigmas), color=COLORS["peak_avg"], alpha=0.15, label="roster σ (current)")
        axis.set_yscale("log")
        axis.set_xlabel("execution skill hypothesis σ (rad)")
        axis.set_ylabel(label)
        axis.legend(fontsize=8)
    axes[0].axhline(np.median(unblurred), color="#009E73", linestyle="--", label="median unblurred gap")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Blur flattens the surface λ multiplies")
    axes[1].set_title("Share of the raw gap left after blur")

    axes[2].hist(unblurred, bins=np.logspace(np.log10(max(unblurred.min(), 1e-4)), np.log10(unblurred.max()), 50), color="#009E73", alpha=0.8)
    axes[2].set_xscale("log")
    axes[2].set_xlabel("unblurred max − mean (xG)")
    axes[2].set_ylabel("shots")
    p10, p50, p90 = np.percentile(unblurred, [10, 50, 90])
    axes[2].set_title(f"Shots differ before blur too\n10/50/90%: {p10:.3f} / {p50:.3f} / {p90:.3f}  (current scaling sets all to 1)")
    figure.suptitle("The two scales the current normalization divides out", fontsize=13)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {path}")


def plot_effective_sharpness(results, grouped, path: Path, max_points: int = 20000, seed: int = 0) -> None:
    """Per-shot sharpness ``lambda * (max - mean of V)`` at each player's own estimate."""

    estimates = {name: {row["player_id"]: row for row in grouped[name]} for name in MAIN_SCALINGS}
    figure, axes = plt.subplots(1, len(MAIN_SCALINGS), figsize=(5.2 * len(MAIN_SCALINGS), 4.6), sharey=True)
    rng = np.random.default_rng(seed)
    for axis, name in zip(axes, MAIN_SCALINGS):
        sharpness, peaks = [], []
        for result in results:
            row = estimates[name].get(int(result["player_id"]))
            if row is None:
                continue
            sigma_index = int(np.argmin(np.abs(result["sigma_grid"] - row["mean_sigma"])))
            lam = float(np.exp(row["mean_log_lambda"]))
            if name == "raw":
                gap = result["blurred_gap"][:, sigma_index].astype(float)
            elif name == "restored":
                gap = result["raw_gap"]
            else:
                gap = np.ones(result["raw_gap"].shape)
            sharpness.append(lam * gap)
            peaks.append(result["raw_max"])
        if not sharpness:
            continue
        sharpness = np.concatenate(sharpness)
        peaks = np.concatenate(peaks)
        if sharpness.size > max_points:
            keep = rng.choice(sharpness.size, size=max_points, replace=False)
            sharpness, peaks = sharpness[keep], peaks[keep]
        capped = sharpness > np.log(AIM_RATIO_CAP)
        ratio = np.exp(np.minimum(sharpness, np.log(AIM_RATIO_CAP)))
        axis.scatter(peaks[~capped], ratio[~capped], s=3, alpha=0.25, color=COLORS[name], rasterized=True)
        if np.any(capped):
            axis.scatter(peaks[capped], np.full(np.sum(capped), AIM_RATIO_CAP), s=3, alpha=0.25, marker="^", color=COLORS[name], rasterized=True)
            axis.text(0.5, 0.88, f"{np.mean(capped):.0%} of shots off the chart (> {AIM_RATIO_CAP:,.0f}×):\n"
                      "the model assumes the single best spot", transform=axis.transAxes, ha="center", va="top", fontsize=9)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_ylim(0.8, AIM_RATIO_CAP * 2.5)
        axis.set_xlabel("raw xG peak of the shot (how good the best spot was)")
        axis.set_title(SHORT_LABELS[name].replace("\n", " "))
        p10, p90 = np.percentile(sharpness, [10, 90])
        axis.text(0.03, 0.03, f"middle 80% of shots: {_aim_ratio_text(p10)} – {_aim_ratio_text(p90)}", transform=axis.transAxes, fontsize=9)
    axes[0].set_ylabel("best spot vs an average spot:\n× more likely to be the intended target")
    figure.suptitle(
        "How focused the model assumes each shot's aim was, at the shooter's own (σ̂, λ̂). "
        "1× = aiming at random; current scaling gives every shot the same value.",
        fontsize=12,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {path}")


def plot_player_lambdas(grouped, summary, path: Path) -> None:
    """Caterpillar of every player's log lambda, centered on the roster median, one panel per scaling."""

    limit = 2.5
    names = [name for name in MAIN_SCALINGS if grouped.get(name)]
    figure, axes = plt.subplots(1, len(names), figsize=(5.4 * len(names), 4.8), sharey=True, squeeze=False)
    for axis, name in zip(axes[0], names):
        rows = sorted(grouped[name], key=lambda row: row["mean_log_lambda"])
        center = float(np.median([row["mean_log_lambda"] for row in rows]))
        x = np.arange(len(rows))
        means = np.array([row["mean_log_lambda"] for row in rows]) - center
        lows = np.array([row["log_lambda_q05"] for row in rows]) - center
        highs = np.array([row["log_lambda_q95"] for row in rows]) - center
        axis.vlines(x, np.clip(lows, -limit, limit), np.clip(highs, -limit, limit), color=COLORS[name], alpha=0.35, linewidth=1.2)
        inside = np.abs(means) <= limit
        axis.plot(x[inside], means[inside], "o", color=COLORS[name], markersize=2.5)
        for sign, marker in ((1, "^"), (-1, "v")):
            beyond = sign * means > limit
            if np.any(beyond):
                axis.plot(x[beyond], np.full(np.sum(beyond), sign * limit * 0.97), marker, color=COLORS[name], markersize=6)
                spot = x[beyond].mean()
                axis.text(spot, sign * limit * 0.86, f"{np.sum(beyond)} off scale", fontsize=8,
                          ha="right" if spot > len(rows) / 2 else "left",
                          va="top" if sign > 0 else "bottom")
        axis.axhline(0.0, color="black", linewidth=0.8)
        stats = summary[name]
        axis.set_title(
            f"{SHORT_LABELS[name].replace(chr(10), ' ')}\nmedian λ ≈ {stats['median_lambda']:.3g};  "
            f"robust spread / own sd = {stats['robust_between_player_sd_log_lambda']:.3f} / "
            f"{stats['median_posterior_sd_log_lambda']:.3f} = {stats['robust_separation_ratio']:.2f}",
            fontsize=10,
        )
        axis.set_xlabel("players, sorted")
    axes[0, 0].set_ylim(-limit, limit)
    axes[0, 0].set_ylabel("log λ − roster median   (90% interval)")
    figure.suptitle("Do players separate? Same y-axis in every panel: 0.1 ≈ 10% higher λ", fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {path}")


def plot_separation_summary(summary, path: Path) -> None:
    names = [name for name in SCALINGS if name in summary]
    x = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(9, 5))
    between = [summary[name]["robust_between_player_sd_log_lambda"] for name in names]
    within = [summary[name]["median_posterior_sd_log_lambda"] for name in names]
    axis.bar(x - 0.2, between, width=0.4, color=[COLORS[name] for name in names],
             label="how far apart players' λ estimates are (spread across the roster)")
    axis.bar(x + 0.2, within, width=0.4, color="#bbbbbb",
             label="how uncertain one player's own λ estimate is (typical player)")
    for index, name in enumerate(names):
        axis.text(index, max(between[index], within[index]) * 1.12, f"ratio {summary[name]['robust_separation_ratio']:.2f}",
                  ha="center", fontsize=10, fontweight="bold")
    axis.set_yscale("log")
    axis.set_ylim(top=max(max(between), max(within)) * 3)
    axis.set_ylabel("standard deviation of log λ (log axis)\n0.05 ≈ ±5% in λ,  1.0 ≈ a factor of 2.7")
    axis.set_xticks(x)
    axis.set_xticklabels([SHORT_LABELS[name] for name in names], fontsize=9)
    axis.legend(fontsize=9, loc="upper right")
    players = summary[names[0]]["players"]
    figure.suptitle(
        f"Can the model tell players apart? {players} players, independent JEEDS, five seasons pooled\n"
        "Ratio ≫ 1: players differ by more than each estimate's uncertainty.  Ratio ≈ 1 or below: they are indistinguishable.",
        fontsize=11,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {path}")


def plot_lambda_vs_sigma(grouped, path: Path) -> None:
    names = [name for name in MAIN_SCALINGS if grouped.get(name)]
    figure, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.5), squeeze=False)
    for axis, name in zip(axes[0], names):
        rows = grouped[name]
        sigma = np.array([row["mean_sigma"] for row in rows])
        lam = np.exp([row["mean_log_lambda"] for row in rows])
        shots = np.array([row["num_situations"] for row in rows])
        points = axis.scatter(sigma, lam, c=shots, cmap="viridis", s=14, norm=LogNorm())
        axis.set_yscale("log")
        axis.set_xlabel("posterior mean σ (rad)")
        axis.set_ylabel("posterior mean λ")
        axis.set_title(SHORT_LABELS[name].replace("\n", " "))
        low, high = SCALINGS[name].log10_lambda_bounds
        axis.axhline(10.0**high, color="black", linestyle=":", linewidth=1.0)
    figure.colorbar(points, ax=axes[0, -1], label="player's number of shots")
    figure.suptitle(
        "One dot per player: execution noise σ (x) vs decision sharpness λ (y). "
        "Each panel has its own log y-axis. Dotted line: top of the λ grid",
        fontsize=12,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {path}")


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    rank_a = np.argsort(np.argsort(a))
    rank_b = np.argsort(np.argsort(b))
    return float(np.corrcoef(rank_a, rank_b)[0, 1])


def plot_scaling_agreement(grouped, path: Path) -> None:
    reference = {row["player_id"]: row for row in grouped.get("peak_avg", [])}
    others = [name for name in ("raw", "restored", "peak_avg_1_10", "div_max") if grouped.get(name)]
    figure, axes = plt.subplots(1, len(others), figsize=(5.0 * len(others), 4.5), squeeze=False)
    for axis, name in zip(axes[0], others):
        pairs = [(reference[row["player_id"]]["mean_log_lambda"], row["mean_log_lambda"]) for row in grouped[name] if row["player_id"] in reference]
        x, y = (np.exp(np.array(values)) for values in zip(*pairs))
        axis.scatter(x, y, s=10, color=COLORS[name], alpha=0.7)
        same_scale = name in ("peak_avg_1_10", "div_max")
        if not same_scale:
            axis.set_yscale("log")
        axis.set_xlabel("player's λ̂ under the current scaling")
        axis.set_ylabel(f"same player's λ̂ under:\n{SHORT_LABELS[name].replace(chr(10), ' ')}")
        axis.set_title(f"Current vs {SHORT_LABELS[name].replace(chr(10), ' ')}\nrank agreement (Spearman) = {_spearman(x, y):.2f}", fontsize=10)
        if same_scale:
            limits = [min(x.min(), y.min()), max(x.max(), y.max())]
            axis.plot(limits, limits, color="black", linewidth=0.8)
    figure.suptitle(
        "Do the scalings rank players in the same order? One dot per player.  "
        "Rank agreement: 1 = same order, 0 = unrelated.",
        fontsize=12,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {path}")


def plot_profiles(results, grouped, path: Path, count: int = 9) -> None:
    """Profile log likelihood over λ (best σ at each λ) for players spread across the current ranking."""

    ranked = sorted(grouped.get("peak_avg", []), key=lambda row: row["mean_log_lambda"])
    if not ranked:
        return
    chosen = [ranked[int(index)]["player_id"] for index in np.linspace(0, len(ranked) - 1, min(count, len(ranked)))]
    by_id = {int(result["player_id"]): result for result in results}
    cmap = plt.get_cmap("viridis")
    figure, axes = plt.subplots(1, len(MAIN_SCALINGS), figsize=(5.2 * len(MAIN_SCALINGS), 4.5), squeeze=False)
    for axis, name in zip(axes[0], MAIN_SCALINGS):
        for order, player_id in enumerate(chosen):
            result = by_id[player_id]
            profile = profile_log_likelihood(result[f"loglik_{name}"])
            axis.plot(np.exp(result[f"log_lambda_{name}"]), profile, color=cmap(order / max(len(chosen) - 1, 1)), linewidth=1.5, label=f"{player_id} ({int(result['num_situations'])} shots)")
        axis.set_xscale("log")
        axis.set_ylim(-25, 1)
        axis.set_xlabel("λ")
        axis.set_title(SHORT_LABELS[name].replace("\n", " "))
    axes[0, 0].set_ylabel("profile log likelihood (best σ), relative")
    axes[0, -1].legend(fontsize=7, title="player, ordered by current λ̂", loc="lower right")
    figure.suptitle("Where each player's likelihood peaks. Stacked peaks = the scaling cannot tell players apart", fontsize=12)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {path}")


def shot_information(output_dir: Path, grouped, names=("peak_avg", "restored"), step: float = 0.25) -> dict[str, dict[str, np.ndarray]]:
    """Each shot's observed information about log λ at its shooter's own (σ̂, λ̂).

    Under any scaling a shot at effective sharpness ``g = λ̂ · factor`` carries
    ``-d² log L / d(log g)²``, which equals its information about log λ. The
    curves are the stored ones at the reference σ nearest the player's σ̂.
    """

    estimates = {name: {row["player_id"]: row for row in grouped.get(name, [])} for name in names}
    collected = {name: {"information": [], "raw_max": []} for name in names}
    for path in sorted((output_dir / "players").glob("player_*.npz")):
        with np.load(path) as archive:
            player_id = int(archive["player_id"])
            sigma_grid = archive["sigma_grid"]
            reference_sigmas = archive["reference_sigmas"]
            curves = archive["reference_curves"].astype(float)
            log_g_grid = archive["log_g_grid"]
            blurred_gap = archive["blurred_gap"].astype(float)
            unblurred_gap = archive["raw_gap"]
            raw_max = archive["raw_max"]
        for name in names:
            row = estimates[name].get(player_id)
            if row is None:
                continue
            reference = int(np.argmin(np.abs(reference_sigmas - row["mean_sigma"])))
            sigma_index = int(np.argmin(np.abs(sigma_grid - reference_sigmas[reference])))
            factor = scaling_factor(SCALINGS[name], blurred_gap[:, sigma_index], unblurred_gap)
            center = row["mean_log_lambda"] + np.log(factor)
            offsets = np.array([-step, 0.0, step])
            values = interpolate_curves(curves[:, reference, :], log_g_grid, center[:, None] + offsets[None, :])
            information = -(values[:, 2] - 2.0 * values[:, 1] + values[:, 0]) / step**2
            collected[name]["information"].append(information)
            collected[name]["raw_max"].append(raw_max)
    return {
        name: {key: np.concatenate(parts) for key, parts in data.items()}
        for name, data in collected.items()
        if data["information"]
    }


def plot_shot_information(output_dir: Path, grouped, path: Path) -> None:
    data = shot_information(output_dir, grouped)
    if not data:
        return
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    bins = np.logspace(-3, 0, 13)
    centers = np.sqrt(bins[:-1] * bins[1:])
    lowest = 0.0
    notes = []
    for name, values in data.items():
        information, peaks = values["information"], values["raw_max"]
        which = np.digitize(peaks, bins) - 1
        means = [information[which == index].mean() if np.sum(which == index) >= 20 else np.nan for index in range(centers.size)]
        label = SHORT_LABELS[name].replace("\n", " ")
        axes[0].plot(centers, means, "o-", color=COLORS[name], label=label)
        order = np.argsort(peaks)
        share = np.cumsum(information[order]) / np.sum(information)
        lowest = min(lowest, float(share.min()))
        axes[1].plot(peaks[order], share, color=COLORS[name], linewidth=2, label=label)
        low = peaks < LOW_XG_PEAK
        notes.append(f"{label}: {np.sum(information[low]) / np.sum(information):.0%} of λ evidence")
    shot_share = np.arange(1, peaks.size + 1) / peaks.size
    axes[1].plot(np.sort(peaks), shot_share, color="black", linestyle=":", label="share of shots")
    notes.insert(0, f"Shots with xG peak < {LOW_XG_PEAK:g}: {np.mean(peaks < LOW_XG_PEAK):.0%} of shots")
    axes[1].axvline(LOW_XG_PEAK, color="gray", linewidth=0.8, linestyle="--")
    axes[1].text(0.02, 0.97, "\n".join(notes), transform=axes[1].transAxes, va="top", fontsize=8,
                 bbox={"facecolor": "white", "edgecolor": "#cccccc"})
    axes[0].set_xscale("log")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xlabel("raw xG peak of the shot (how good the best spot was)")
    axes[0].set_ylabel("how much one shot counts toward λ\n(Fisher information about log λ)")
    axes[0].set_title("Average weight of one shot, by how good the chance was")
    axes[0].legend(fontsize=8)
    axes[1].set_xscale("log")
    axes[1].set_ylim(min(lowest - 0.02, 0.0), 1.0)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xlabel("raw xG peak of the shot (how good the best spot was)")
    axes[1].set_ylabel("running share of the total")
    axes[1].set_title("Shots sorted worst chance → best: running share of λ evidence vs share of shots")
    axes[1].legend(fontsize=8, loc="center left")
    figure.suptitle(
        "How much does a shot count toward a player's λ estimate, depending on how good a chance it was?\n"
        "No normalization omitted (its λ has no upper limit); the 1–10 grid is identical to current.",
        fontsize=12,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {path}")


def plot_validation(grouped, pooled_path: Path, path: Path) -> None:
    if not pooled_path.exists():
        return
    with pooled_path.open(encoding="utf-8") as handle:
        pooled = {int(row["player_id"]): float(row["jeeds_mean_log_lambda"]) for row in csv.DictReader(handle)}
    pairs = [(pooled[row["player_id"]], row["mean_log_lambda"]) for row in grouped.get("peak_avg", []) if row["player_id"] in pooled]
    if not pairs:
        return
    x, y = (np.exp(np.array(values)) for values in zip(*pairs))
    figure, axis = plt.subplots(figsize=(4.8, 4.5))
    axis.scatter(x, y, s=10, color=COLORS["peak_avg"])
    limits = [min(x.min(), y.min()), max(x.max(), y.max())]
    axis.plot(limits, limits, color="black", linewidth=0.8)
    axis.set_xlabel("λ̂, pooled HJEEDS run (independent JEEDS)")
    axis.set_ylabel("λ̂, this study, current scaling")
    axis.set_title(f"Reproduces the pooled run\nmax |Δ log λ| = {np.max(np.abs(np.log(x) - np.log(y))):.3f}")
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {path}")


def make_plots(args: argparse.Namespace) -> int:
    output_dir = args.output_dir
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    results = load_player_results(output_dir)
    if not results:
        print(f"No finished players under {output_dir}.")
        return 1
    rows = estimate_rows(results)
    grouped = _rows_by_scaling(rows)
    summary = roster_summary(rows)
    baseline_rows = load_estimate_rows(args.baseline_estimates) if args.baseline_estimates.exists() else None
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "players": len(results),
                "scalings": summary,
                "peak_avg_vs_pooled_run": compare_with_pooled(rows, args.pooled_results),
                "peak_avg_vs_saved": peak_avg_checksum(rows, baseline_rows) if baseline_rows is not None else None,
                "div_max_vs_peak_avg": rank_agreement(rows, "div_max"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if not args.skip_surfaces:
        donor = load_donor_situations(args.donor)
        examples = pick_example_shots(donor.situations)
        plot_fed_surfaces(examples, args.sigma, figures_dir / "01_fed_surfaces.png")
        plot_fed_policies(examples, args.sigma, roster_lambdas(grouped), figures_dir / "02_fed_policies.png")
    plot_scale_vs_sigma(results, grouped, figures_dir / "03_scale_vs_sigma.png")
    plot_effective_sharpness(results, grouped, figures_dir / "04_effective_sharpness.png")
    plot_player_lambdas(grouped, summary, figures_dir / "05_player_lambdas.png")
    plot_profiles(results, grouped, figures_dir / "06_profile_likelihoods.png")
    plot_separation_summary(summary, figures_dir / "07_separation_summary.png")
    plot_lambda_vs_sigma(grouped, figures_dir / "08_lambda_vs_sigma.png")
    plot_scaling_agreement(grouped, figures_dir / "09_scaling_agreement.png")
    plot_validation(grouped, args.pooled_results, figures_dir / "10_validation_vs_pooled.png")
    plot_shot_information(output_dir, grouped, figures_dir / "11_shot_information.png")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pooled-results", type=Path, default=DEFAULT_POOLED_RESULTS)
    parser.add_argument("--baseline-estimates", type=Path, default=DEFAULT_BASELINE_ESTIMATES)
    parser.add_argument("--donor", type=int, default=DEFAULT_DONOR, help="Player whose shots illustrate the surfaces.")
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA, help="Execution skill used for the surface figures.")
    parser.add_argument("--skip-surfaces", action="store_true", help="Skip the donor surface figures, which reload shot maps.")
    return parser


def main(argv: list[str] | None = None) -> int:
    return make_plots(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
