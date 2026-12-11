"""Point-in-time feature validation (ADR-0019 E7).

A feature for origin o may use only data observed by the end of hour o. Test: build features
from the panel cut at time T and from the same panel extended past T; for every origin <= T the
two must be identical. A feature that reads anything after its origin changes when the panel is
extended. The check runs on the real panel, not only on synthetic data.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from metropulse.features import build_features
from metropulse.graph import weighted_features

KEYS = ["origin", "zone", "horizon"]
NOT_FEATURES = {
    "target",
    "target_time",
    "target_date",
    "target_hour",
    "target_dow",
    "target_holiday",
}
HISTORY = pd.Timedelta(weeks=6)  # covers every look-back (4 weeks + a day) with margin
COMPARE = pd.Timedelta(days=7)  # origins checked before each cut
EXTEND = pd.Timedelta(weeks=2)  # beyond the longest horizon (24 h)

Builder = Callable[[pd.DataFrame], pd.DataFrame]


def base_builder(zones: pd.DataFrame, horizons: tuple[int, ...]) -> Builder:
    return lambda panel: build_features(panel, zones, horizons)


def graph_builder(w: np.ndarray, prefix: str) -> Builder:
    """Graph features are per (origin, zone); a horizon column of 0 joins them to the keys."""
    return lambda panel: weighted_features(panel, w, prefix).assign(horizon=0)


def _before(d: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    return d[(d["origin"] > t - COMPARE) & (d["origin"] <= t)]


def validate(
    panel: pd.DataFrame, cuts: list[pd.Timestamp], builders: dict[str, Builder]
) -> pd.DataFrame:
    """One row per (cut, builder, feature): origins compared and mismatches (NaN equals NaN)."""
    rows = []
    for t in cuts:
        window = panel[(panel["hour"] > t - HISTORY) & (panel["hour"] <= t + EXTEND)]
        short = window[window["hour"] <= t]
        for name, build in builders.items():
            a, b = build(short), build(window)
            a, b = _before(a, t), _before(b, t)
            m = a.merge(b, on=KEYS, how="outer", suffixes=("_cut", "_full"), indicator=True)
            missing = int((m["_merge"] != "both").sum())
            feats = [c for c in a.columns if c not in KEYS and c not in NOT_FEATURES]
            for f in feats:
                x, y = m[f"{f}_cut"].to_numpy(float), m[f"{f}_full"].to_numpy(float)
                same = (np.isnan(x) & np.isnan(y)) | np.isclose(x, y, rtol=0, atol=0)
                rows.append({"cut": str(t), "builder": name, "feature": f, "origins": len(m),
                             "mismatches": int((~same).sum()) + missing})  # fmt: skip
    return pd.DataFrame(rows)
