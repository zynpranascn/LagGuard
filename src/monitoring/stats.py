"""Moving-block bootstrap (report 5.4, Eq. 8; gate G6). Daily forecast errors are
autocorrelated, so whole blocks of `block` consecutive values are resampled."""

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
