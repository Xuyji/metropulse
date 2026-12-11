"""Point-in-time feature validation (ADR-0019 E7)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from metropulse import pit
from metropulse.features import build_features
from test_research import synthetic_panel

ZONES = pd.DataFrame({"LocationID": range(1, 7), "Borough": ["Manhattan", "Queens"] * 3})
CUTS = [pd.Timestamp("2023-03-20 10:00"), pd.Timestamp("2023-05-08 23:00")]


def test_real_features_pass_and_a_leaky_feature_is_caught() -> None:
    panel = synthetic_panel()
    rng = np.random.default_rng(0)
    w = rng.random((263, 263))
    w /= w.sum(axis=1, keepdims=True)
    ok = pit.validate(panel, CUTS, {"base": pit.base_builder(ZONES, (1, 6, 24)),
                                    "knn": pit.graph_builder(w, "knn")})  # fmt: skip
    assert ok["origins"].min() > 0 and ok["mismatches"].sum() == 0, ok[ok["mismatches"] > 0]
    assert {"y_roll168", "y_same_hour_4wk_median", "knn_y_roll24"} <= set(ok["feature"])

    def leaky(p: pd.DataFrame) -> pd.DataFrame:
        f = build_features(p, ZONES, (1,))
        nxt = f.groupby("zone")["y_origin"].shift(-1)  # the next hour: unknown at the origin
        return f.assign(y_next=nxt)

    bad = pit.validate(panel, CUTS, {"leaky": leaky}).groupby("feature")["mismatches"].sum()
    assert bad["y_next"] > 0 and bad.drop(index="y_next").sum() == 0
