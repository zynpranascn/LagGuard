"""Statistics for autocorrelated forecast errors (report 5.4, 8.8; gate G6).

Moving-block bootstrap: whole blocks of `block` consecutive values are resampled.
Diebold-Mariano: second check of a difference in accuracy between two policies."""

from __future__ import annotations

import numpy as np


def block_bootstrap_mean_ci(x, block: int, n_boot: int = 2000, seed: int = 0,
                            level: float = 0.95) -> tuple[float, float]:
    """95% CI of the mean of a (possibly autocorrelated) series."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < block:
        raise ValueError("series shorter than one block")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    idx = (starts[..., None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    means = x[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def diebold_mariano(loss_a, loss_b, h: int = 1) -> tuple[float, float]:
    """Diebold-Mariano test of equal predictive accuracy (report 8.8, [28]).

    `loss_a`, `loss_b`: per-forecast losses on the same origins (here absolute
    errors). d = loss_a - loss_b; its long-run variance uses the autocovariances up
    to lag h - 1 (h-step forecasts overlap), with the Harvey-Leybourne-Newbold
    small-sample correction and a t(n - 1) reference distribution.
    Returns (statistic, two-sided p-value); statistic > 0 means A has larger loss.
    """
    from scipy import stats

    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 2 * h + 2:
        return float("nan"), float("nan")
    dc = d - d.mean()
    gamma = [float(dc[k:] @ dc[:n - k]) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:                     # truncated HAC can be negative: fall back to lag 0
        var = gamma[0] / n
    if var <= 0:
        return float("nan"), float("nan")
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = float(d.mean() / np.sqrt(var) * hln)
    return stat, float(2 * stats.t.sf(abs(stat), n - 1))
