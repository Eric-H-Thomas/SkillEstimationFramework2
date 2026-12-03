"""How the EV-surface scaling before the hockey softmax changes lambda.

The decision model scores each target cell with ``lambda * V``, where ``V`` is
the xG surface blurred at the execution-skill hypothesis. Production divides
that blurred surface by its peak-above-average, ``max(V) - mean(V)``. The
scalings compared here differ only by a per-shot, per-sigma factor on the
peak-above-average surface ``N``:

``raw``
    The blurred xG surface itself (``BH_EV_NORMALIZE=0``). Factor: blurred gap.
``peak_avg``
    Current production surface ``N``. Factor: 1.
``div_max``
    Blurred xG divided by its max. Factor: blurred gap over blurred max, so
    ``factor * N`` is ``U / max(U)``.
``restored``
    Blurred shape with the unblurred xG gap. Factor: ``max - mean`` of the
    raw xG grid, so blur no longer shrinks the scale but tall chances stay tall.

The softmax only sees the product ``lambda * factor * N``. One shot's log
likelihood under any scaling at any lambda is therefore that shot's curve on
``N`` evaluated at effective sharpness ``g = lambda * factor``. Each curve is
computed once on a log-``g`` grid and every scaling and lambda grid is read off
it by linear interpolation in ``log g``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from HJEEDS.hockey_adapter import HockeySituation, blur_utility


_LOG_TINY = math.log(np.finfo(float).tiny)
_MIN_GAP = 1e-12


@dataclass(frozen=True)
class Scaling:
    name: str
    label: str
    factor: str
    log10_lambda_bounds: tuple[float, float]
    num_lambda: int

    def log_lambda_grid(self) -> np.ndarray:
        low, high = self.log10_lambda_bounds
        return np.linspace(low * np.log(10.0), high * np.log(10.0), int(self.num_lambda))


SCALINGS: dict[str, Scaling] = {
    scaling.name: scaling
    for scaling in (
        Scaling("raw", "No normalization (blurred xG)", "blur_gap", (0.0, 7.0), 400),
        Scaling("peak_avg", "Peak-above-average (current)", "one", (-1.0, 3.0), 250),
        Scaling("peak_avg_1_10", "Current, λ grid narrowed to 1–10", "one", (0.0, 1.0), 250),
        Scaling("div_max", "Divide by blurred max", "gap_over_max", (-1.0, 3.0), 250),
        Scaling("restored", "Blur shape, raw xG amplitude", "raw_gap", (-1.0, 4.0), 300),
    )
}


def raw_gap(utility_grid: np.ndarray) -> float:
    """Peak-above-average of the unblurred xG grid."""

    values = np.asarray(utility_grid, dtype=float)
    return float(np.max(values) - np.mean(values))


def peak_avg_surface(blurred: np.ndarray, blurred_gap: float) -> np.ndarray:
    """Production surface: the blurred xG divided by its own peak-above-average."""

    flat = np.asarray(blurred, dtype=float).reshape(-1)
    if blurred_gap > _MIN_GAP:
        return flat / blurred_gap
    return flat


def scaling_factor(
    scaling: Scaling,
    blurred_gap: np.ndarray,
    unblurred_gap: np.ndarray,
    blurred_max: np.ndarray | None = None,
) -> np.ndarray:
    """Multiplier on the peak-above-average surface. Broadcasts over shots and sigma.

    ``gap_over_max`` needs the blurred peak in ``blurred_max``. The factor is the
    blurred gap divided by that peak, which turns ``N`` into blurred xG over its max.
    """

    blurred_gap = np.asarray(blurred_gap, dtype=float)
    if scaling.factor == "gap_over_max":
        if blurred_max is None:
            raise ValueError("gap_over_max requires blurred_max.")
        blurred_gap, blurred_max = np.broadcast_arrays(blurred_gap, np.asarray(blurred_max, dtype=float))
        usable = (blurred_gap > _MIN_GAP) & (blurred_max > _MIN_GAP)
        return np.where(usable, blurred_gap / blurred_max, 1.0)

    blurred_gap, unblurred_gap = np.broadcast_arrays(blurred_gap, np.asarray(unblurred_gap, dtype=float))
    normalized = blurred_gap > _MIN_GAP
    if scaling.factor == "one":
        return np.ones(blurred_gap.shape)
    if scaling.factor == "blur_gap":
        return np.where(normalized, blurred_gap, 1.0)
    if scaling.factor == "raw_gap":
        return np.where(normalized, unblurred_gap, 1.0)
    raise ValueError(f"Unknown scaling factor {scaling.factor!r}.")


def fed_surface(scaling: Scaling, utility_grid: np.ndarray, sigma: float, bin_size: float) -> np.ndarray:
    """The surface this scaling hands to ``softmax(lambda * V)``, flattened like the targets."""

    blurred = blur_utility(utility_grid, sigma, bin_size).reshape(-1)
    peak = float(np.max(blurred))
    gap = peak - float(np.mean(blurred))
    factor = float(
        scaling_factor(
            scaling,
            np.asarray(gap),
            np.asarray(raw_gap(utility_grid)),
            np.asarray(peak),
        )
    )
    return peak_avg_surface(blurred, gap) * factor


def softmax_policy(values: np.ndarray, lam: float) -> np.ndarray:
    scores = float(lam) * np.asarray(values, dtype=float)
    weights = np.exp(scores - np.max(scores))
    return weights / np.sum(weights)


def _log_kernel(distances: np.ndarray, sigma: float) -> np.ndarray:
    """Log of the production execution kernel, floored where production floors it."""

    log_coeff = math.log(1.0 / (2.0 * math.pi * sigma**2))
    return np.maximum(log_coeff - 0.5 * np.square(distances / sigma), _LOG_TINY)


_TAYLOR_REACH = 3.0
_TAYLOR_TERMS = 36
_TAYLOR_FACTORIALS = np.array([math.factorial(k) for k in range(_TAYLOR_TERMS)], dtype=float)
_TAIL_CUTOFF = 30.0


def _dense_log_mean(below_peak: np.ndarray, log_weights: np.ndarray, sharpness: np.ndarray) -> np.ndarray:
    """Every cell at every ``g``, in float32, with the numerator and denominator shifted by their own maxima."""

    g = np.asarray(sharpness, dtype=np.float32)
    scores = g[:, None] * below_peak.astype(np.float32)[None, :]
    denominator = np.exp(scores).sum(axis=1, dtype=np.float64)
    scores += log_weights.astype(np.float32)[None, :]
    shift = scores.max(axis=1, keepdims=True)
    numerator = np.exp(scores - shift).sum(axis=1, dtype=np.float64)
    return shift[:, 0].astype(np.float64) + np.log(numerator) - np.log(denominator)


def softmax_kernel_log_mean(values: np.ndarray, log_weights: np.ndarray, sharpness: np.ndarray) -> np.ndarray:
    """``log(sum softmax(g * values) * kernel)`` for every ``g``.

    With ``b = values - max(values)`` and ``span = -min(b)``:

    - ``g * span <= 3``: both sums are power series in ``g`` with moments of ``b``,
      truncated far below double precision.
    - ``g * span > 30``: a cell with ``g * b < -30`` is under ``e^-30`` of the
      peak cell in the denominator, and a cell that cannot reach within ``e^-30``
      of the largest numerator term is dropped from the numerator. Both kept sets
      are prefixes of the cells sorted by ``b``.
    - otherwise every cell is summed.
    """

    below_peak = np.asarray(values, dtype=float) - float(np.max(values))
    log_weights = np.asarray(log_weights, dtype=float)
    g = np.asarray(sharpness, dtype=float)
    result = np.empty(g.size)
    span = float(-np.min(below_peak))
    small = g * span <= _TAYLOR_REACH
    large = g * span > _TAIL_CUTOFF
    middle = ~(small | large)
    top_log_weight = float(np.max(log_weights))

    if small.any():
        relative_weights = np.exp(log_weights - top_log_weight)
        power = np.ones_like(below_peak)
        denominator_moments = np.empty(_TAYLOR_TERMS)
        numerator_moments = np.empty(_TAYLOR_TERMS)
        for order in range(_TAYLOR_TERMS):
            denominator_moments[order] = power.sum()
            numerator_moments[order] = relative_weights @ power
            power *= below_peak
        series = g[small, None] ** np.arange(_TAYLOR_TERMS)[None, :] / _TAYLOR_FACTORIALS[None, :]
        result[small] = top_log_weight + np.log(series @ numerator_moments) - np.log(series @ denominator_moments)

    if middle.any():
        result[middle] = _dense_log_mean(below_peak, log_weights, g[middle])

    if large.any():
        order = np.argsort(-below_peak, kind="stable")
        sorted_below = below_peak[order]
        sorted_log_weights = log_weights[order]
        depth = -sorted_below
        tail_g = g[large]
        top_terms = np.max(tail_g[:, None] * below_peak[None, :] + log_weights[None, :], axis=1)
        keep_denominator = np.searchsorted(depth, _TAIL_CUTOFF / tail_g, side="right")
        keep_numerator = np.searchsorted(depth, (top_log_weight + _TAIL_CUTOFF - top_terms) / tail_g, side="right")
        tail = np.empty(tail_g.size)
        for index, sharp in enumerate(tail_g):
            denominator = np.exp(sharp * sorted_below[: keep_denominator[index]]).sum()
            kept = keep_numerator[index]
            numerator = np.exp(sharp * sorted_below[:kept] + sorted_log_weights[:kept] - top_terms[index]).sum()
            tail[index] = top_terms[index] + math.log(numerator) - math.log(denominator)
        result[large] = tail
    return result


@dataclass
class ShotCurves:
    """Per-sigma effective-sharpness curves and scale diagnostics for one shot."""

    curves: np.ndarray
    blurred_gap: np.ndarray
    blurred_max: np.ndarray
    shot_gap: np.ndarray
    raw_gap: float
    raw_max: float


def shot_curves(situation: HockeySituation, sigma_grid: np.ndarray, log_g_grid: np.ndarray) -> ShotCurves:
    """Log likelihood of one observed shot on the ``(sigma, log g)`` grid of the peak-above-average surface.

    ``shot_gap`` is how far below the surface peak the nearest target cell to the
    observed shot sits, in peak-above-average units.
    """

    sigma_values = np.asarray(sigma_grid, dtype=float)
    sharpness = np.exp(np.asarray(log_g_grid, dtype=float))
    targets = np.asarray(situation.target_angles, dtype=float)
    executed = np.asarray(situation.executed_action, dtype=float)
    distances = np.hypot(targets[:, 0] - executed[0], targets[:, 1] - executed[1])
    nearest = int(np.argmin(distances))

    curves = np.full((sigma_values.size, sharpness.size), np.nan)
    blurred_gaps = np.full(sigma_values.size, np.nan)
    blurred_maxes = np.full(sigma_values.size, np.nan)
    shot_gaps = np.full(sigma_values.size, np.nan)
    for index, sigma in enumerate(sigma_values):
        sigma = float(sigma)
        if not np.isfinite(sigma) or sigma <= 0.0:
            continue
        blurred = blur_utility(situation.utility_grid, sigma, situation.bin_size).reshape(-1)
        if blurred.size != targets.shape[0] or not np.isfinite(blurred).all():
            continue
        peak = float(np.max(blurred))
        gap = peak - float(np.mean(blurred))
        surface = peak_avg_surface(blurred, gap)
        blurred_gaps[index] = gap
        blurred_maxes[index] = peak
        shot_gaps[index] = float(np.max(surface) - surface[nearest])
        curves[index] = softmax_kernel_log_mean(surface, _log_kernel(distances, sigma), sharpness)
    return ShotCurves(
        curves=curves,
        blurred_gap=blurred_gaps,
        blurred_max=blurred_maxes,
        shot_gap=shot_gaps,
        raw_gap=raw_gap(situation.utility_grid),
        raw_max=float(np.max(situation.utility_grid)),
    )


def interpolate_curves(curves: np.ndarray, log_g_grid: np.ndarray, log_g_query: np.ndarray) -> np.ndarray:
    """Catmull-Rom interpolation in ``log g`` on a uniform grid, clamped to the grid ends.

    ``curves`` has shape ``(..., n_g)``; ``log_g_query`` has shape ``(..., n_query)``
    with the same leading shape. Linear interpolation leaves a same-signed error
    on every shot that adds up over a season; the cubic does not.
    """

    grid = np.asarray(log_g_grid, dtype=float)
    count = grid.size
    step = (grid[-1] - grid[0]) / (count - 1)
    position = np.clip((np.asarray(log_g_query, dtype=float) - grid[0]) / step, 0.0, count - 1)
    lower = np.minimum(np.floor(position).astype(np.int64), count - 2)
    t = position - lower

    def at(offset: int) -> np.ndarray:
        return np.take_along_axis(curves, np.clip(lower + offset, 0, count - 1), axis=-1)

    p0, p1, p2, p3 = at(-1), at(0), at(1), at(2)
    return 0.5 * (
        2.0 * p1
        + (p2 - p0) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t**2
        + (3.0 * p1 - p0 - 3.0 * p2 + p3) * t**3
    )


def scaling_log_likelihood(
    curves: np.ndarray,
    log_g_grid: np.ndarray,
    log_factor: np.ndarray,
    log_lambda_grid: np.ndarray,
) -> np.ndarray:
    """Summed ``(n_sigma, n_lambda)`` log likelihood under one scaling.

    ``curves`` is ``(n_shots, n_sigma, n_g)`` and ``log_factor`` is
    ``(n_shots, n_sigma)``. As in the hockey adapter, a shot that is not finite at
    a cell is skipped there, and a cell no shot informs is ``-inf``.
    """

    log_lambda = np.asarray(log_lambda_grid, dtype=float)
    num_shots, num_sigma, _ = curves.shape
    grid = np.full((num_sigma, log_lambda.size), -np.inf)
    for sigma_index in range(num_sigma):
        query = log_lambda[None, :] + log_factor[:, sigma_index, None]
        values = interpolate_curves(curves[:, sigma_index, :], log_g_grid, np.where(np.isfinite(query), query, 0.0))
        valid = np.isfinite(values) & np.isfinite(query)
        counts = valid.sum(axis=0)
        totals = np.where(valid, values, 0.0).sum(axis=0)
        informed = counts > 0
        grid[sigma_index, informed] = totals[informed]
    return grid


def posterior_summary(
    log_likelihood: np.ndarray,
    sigma_grid: np.ndarray,
    log_lambda_grid: np.ndarray,
    *,
    edge_cells: int = 3,
) -> dict[str, float | str]:
    """Uniform-prior posterior on the grid: means, sds, 90% intervals, MAP, and λ-edge mass."""

    sigma_values = np.asarray(sigma_grid, dtype=float)
    log_lambda = np.asarray(log_lambda_grid, dtype=float)
    finite = np.isfinite(log_likelihood)
    if not finite.any():
        return {"status": "no_finite_likelihood"}
    weights = np.zeros_like(log_likelihood, dtype=float)
    weights[finite] = np.exp(log_likelihood[finite] - np.max(log_likelihood[finite]))
    posterior = weights / weights.sum()

    def spread(marginal: np.ndarray, grid: np.ndarray) -> tuple[float, float, float, float]:
        mean = float(marginal @ grid)
        sd = float(np.sqrt(max(float(marginal @ np.square(grid - mean)), 0.0)))
        edges = np.concatenate([grid[:1], 0.5 * (grid[:-1] + grid[1:]), grid[-1:]])
        cdf = np.concatenate([[0.0], np.cumsum(marginal)])
        q05, q95 = np.interp([0.05, 0.95], cdf, edges)
        return mean, sd, float(q05), float(q95)

    marginal_sigma = posterior.sum(axis=1)
    marginal_lambda = posterior.sum(axis=0)
    mean_sigma, sd_sigma, sigma_q05, sigma_q95 = spread(marginal_sigma, sigma_values)
    mean_log_lambda, sd_log_lambda, log_lambda_q05, log_lambda_q95 = spread(marginal_lambda, log_lambda)
    map_sigma_index, map_lambda_index = np.unravel_index(int(np.argmax(posterior)), posterior.shape)
    return {
        "status": "ok",
        "mean_sigma": mean_sigma,
        "sd_sigma": sd_sigma,
        "sigma_q05": sigma_q05,
        "sigma_q95": sigma_q95,
        "map_sigma": float(sigma_values[map_sigma_index]),
        "mean_log_lambda": mean_log_lambda,
        "sd_log_lambda": sd_log_lambda,
        "log_lambda_q05": log_lambda_q05,
        "log_lambda_q95": log_lambda_q95,
        "map_log_lambda": float(log_lambda[map_lambda_index]),
        "lambda_mass_low_edge": float(marginal_lambda[:edge_cells].sum()),
        "lambda_mass_high_edge": float(marginal_lambda[-edge_cells:].sum()),
        "sigma_mass_low_edge": float(marginal_sigma[:edge_cells].sum()),
        "sigma_mass_high_edge": float(marginal_sigma[-edge_cells:].sum()),
    }


def profile_log_likelihood(log_likelihood: np.ndarray) -> np.ndarray:
    """Best log likelihood over sigma at each lambda, shifted so its maximum is zero."""

    profile = np.max(np.where(np.isfinite(log_likelihood), log_likelihood, -np.inf), axis=0)
    return profile - np.max(profile[np.isfinite(profile)])


__all__ = [
    "SCALINGS",
    "Scaling",
    "ShotCurves",
    "fed_surface",
    "interpolate_curves",
    "peak_avg_surface",
    "posterior_summary",
    "profile_log_likelihood",
    "raw_gap",
    "scaling_factor",
    "scaling_log_likelihood",
    "shot_curves",
    "softmax_kernel_log_mean",
    "softmax_policy",
]
