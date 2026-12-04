"""Controlled drift injection (report 8.6, Table 24).

Each scenario changes a COPY of the processed daily data from a known start date
t0; the replay then runs on the copy exactly as on the real stream, so the
detection delay (days from t0 to the first RETRAIN / ESCALATE) is measurable.

  S0  none                                   reference run on the same window
  S1  +5 degC on one temperature station     virtual drift: may be flagged, no RETRAIN
  S2  inflow reported in thousand m3         data error the range checks miss
  S3  extra constant daily withdrawal        actual drift: fill ratio falls steadily
                                             (30,000 m3/day, about 0.2 fill ratio per year)
  S4  rainfall-inflow relation weakens       gradual actual drift over one year (-10%)
  S5  labels stop arriving after t0          label outage (applied in the replay)

S3 and S4 are mass-balance edits: the water that is withdrawn (S3) or that no
longer flows in (S4) is subtracted cumulatively from the stored volume and turned
into a fill-ratio change with the reservoir capacity (useful volume / fill ratio).
They ignore spill and operator reactions, so they are stylised, not physical,
scenarios; their purpose is a change with a known date and a known direction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S5")
S1_STATION = "temp_tepecik_c"
S1_OFFSET_C = 5.0
S2_FACTOR = 1 / 1000                  # m3 -> thousand m3
S3_WITHDRAWAL_M3D = 30_000            # extra intake, m3 per day
S4_FINAL_FACTOR = 0.9                 # inflow per unit of rain falls to 90% over one year


def capacity_hm3(d: pd.DataFrame) -> float:
    """Useful capacity implied by volume / fill ratio (median over valid days)."""
    ok = d["fill_ratio"] > 0.05
    return float((d.loc[ok, "useful_volume_hm3"] / d.loc[ok, "fill_ratio"]).median())


def inject(data: pd.DataFrame, scenario: str, start) -> pd.DataFrame:
    """Return a copy of `data` (columns as in data/processed) with the scenario applied."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    d = data.sort_values("date").reset_index(drop=True).copy()
    t0 = pd.Timestamp(start)
    dates = pd.to_datetime(d["date"])
    after = (dates >= t0).to_numpy()
    days = np.clip((dates - t0).dt.days.to_numpy(), 0, None)

    if scenario == "S1":
        d.loc[after, S1_STATION] = d.loc[after, S1_STATION] + S1_OFFSET_C
    elif scenario == "S2":
        d.loc[after, "inflow_m3d"] = d.loc[after, "inflow_m3d"] * S2_FACTOR
    elif scenario == "S3":
        cap = capacity_hm3(d)
        drop = np.where(after, (days + 1) * S3_WITHDRAWAL_M3D / 1e6 / cap, 0.0)
        d["fill_ratio"] = np.clip(d["fill_ratio"] - drop, 0.0, 1.0)
    elif scenario == "S4":
        cap = capacity_hm3(d)
        factor = np.where(after, 1 - (1 - S4_FINAL_FACTOR) * np.clip(days / 365, 0, 1), 1.0)
        inflow = d["inflow_m3d"].to_numpy(float)
        lost = np.nan_to_num(inflow * (1 - factor))
        d["inflow_m3d"] = inflow * factor
        d["fill_ratio"] = np.clip(d["fill_ratio"] - np.cumsum(lost) / 1e6 / cap, 0.0, 1.0)
    return d


def label_outage_start(scenario: str, start) -> pd.Timestamp | None:
    return pd.Timestamp(start) if scenario == "S5" else None
