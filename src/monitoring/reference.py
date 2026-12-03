"""Seasonally matched reference window (report 5.2).

For a current window W_cur = [t - w, t), the reference W_ref holds the days of the
SAME calendar period in each year that was used to train the current champion.
Comparing a summer window with an all-year reference would flag drift every summer.
"""

from __future__ import annotations

import pandas as pd


def current_window(t: pd.Timestamp, w_cur: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    return t - pd.Timedelta(days=w_cur), t                       # [start, end)


def seasonal_reference_mask(index: pd.DatetimeIndex, t: pd.Timestamp, w_cur: int,
                            train_start: pd.Timestamp, train_end: pd.Timestamp) -> pd.Series:
    """Rows of `index` in the same calendar period as [t - w_cur, t) in every year
    k years back whose shifted window lies fully inside [train_start, train_end]."""
    start, end = current_window(t, w_cur)
    mask = pd.Series(False, index=index)
    k = 1
    while True:
        s, e = start - pd.DateOffset(years=k), end - pd.DateOffset(years=k)
        if e <= train_start:
            break
        if s >= train_start and e <= train_end + pd.Timedelta(days=1):
            mask |= (index >= s) & (index < e)
        k += 1
    return mask
