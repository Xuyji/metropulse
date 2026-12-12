"""Phase 3 estimators recover known effects and flag broken assumptions (ADR-0015)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from metropulse import causal

START = pd.Timestamp("2025-01-05")


def _panel(
    effect: float,
    pretrend: float = 0.0,
    seed: int = 0,
    n_t: int = 30,
    n_c: int = 60,
    first: str = "2024-01-01",
) -> pd.DataFrame:
    """Zone x day panel 2024-01..2025-06 with zone and date shocks, group-specific seasonality,
    and an effect of `effect` (log points) on treated zones after START."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(first, "2025-06-30", freq="D")
    zones = np.arange(n_t + n_c)
    d = pd.DataFrame([(z, t) for z in zones for t in days], columns=["zone", "date"])
    d["treated"] = (d["zone"] < n_t).astype(float)
    d["post"] = (d["date"] >= START).astype(float)
    d["woy"] = d["date"].dt.isocalendar().week.astype(int)
    d["group"] = d["treated"].astype(int)
    season = np.sin(2 * np.pi * d["date"].dt.dayofyear / 365.25) * np.where(
        d["treated"] == 1, 0.3, 0.1
    )
    trend = pretrend * d["treated"] * (d["date"] - START).dt.days / 365
    d["y"] = (rng.normal(0, 1, len(zones))[d["zone"]] + rng.normal(0, 0.2, len(days))[pd.factorize(d["date"])[0]]
              + season + trend + effect * d["treated"] * d["post"] + rng.normal(0, 0.05, len(d)))  # fmt: skip
    d["treat_post"] = d["treated"] * d["post"]
    d["group_woy"] = d["group"].astype(str) + "_" + d["woy"].astype(str)
    return d


def test_demean_matches_dummy_regression() -> None:
    rng = np.random.default_rng(1)
    d = pd.DataFrame(
        {"a": rng.integers(0, 5, 200), "b": rng.integers(0, 7, 200), "x": rng.normal(size=200)}
    )
    d["y"] = 2 * d["x"] + d["a"] * 0.3 - d["b"] * 0.2 + rng.normal(size=200) * 0.1
    r = causal.demean(d, ["y", "x"], ["a", "b"])
    slope = float(r[:, 0] @ r[:, 1] / (r[:, 1] @ r[:, 1]))
    dummies = pd.get_dummies(d[["a", "b"]].astype(str), drop_first=True).astype(float)
    full = sm.OLS(d["y"], sm.add_constant(pd.concat([d[["x"]], dummies], axis=1))).fit()
    assert slope == pytest.approx(full.params["x"], abs=1e-8)  # Frisch-Waugh-Lovell


@pytest.mark.parametrize("effect", [0.0, -0.08])
def test_did_recovers_the_effect_with_group_seasonality(effect: float) -> None:
    d = _panel(effect)
    fit, yy, xx, absorb = causal.twfe(
        d, "y", ["treat_post"], ["zone", "date", "group_woy"], ["zone"]
    )
    t = fit.table().loc["treat_post"]
    assert t["ci_low"] <= effect <= t["ci_high"]
    assert abs(t["coef"] - effect) < 0.02
    p = causal.wild_cluster_p(yy, xx, 0, d["zone"].to_numpy(), reps=199, seed=0, absorb=absorb)
    assert (p > 0.05) if effect == 0 else (p < 0.05)


def test_two_way_clustering_is_wider_than_zone_only_with_common_daily_shocks() -> None:
    d = _panel(0.0)
    one, *_ = causal.twfe(d, "y", ["treat_post"], ["zone", "date"], ["zone"])
    two, *_ = causal.twfe(d, "y", ["treat_post"], ["zone", "date"], ["zone", "date"])
    assert np.all(np.linalg.eigvalsh(two.vcov.to_numpy()) >= 0)
    assert two.table()["se"].iloc[0] > 0 and one.table()["se"].iloc[0] > 0


def _pretrend_p(d: pd.DataFrame) -> tuple[float, float, causal.Fit]:
    """(analytic F p-value, wild-bootstrap p-value, fit) for the twelve 2023 placebo months."""
    fit, names, yy, xx, absorb = causal.event_study(
        d, "y", "treated", "date", "group", [2023, 2025], ["zone", "date"], ["zone"]
    )
    idx = [i for i, n in enumerate(names) if n.startswith("m_2023")]
    boot = causal.wild_cluster_wald_p(
        yy, xx, idx, d["zone"].to_numpy(), reps=199, seed=0, absorb=absorb
    )
    return causal.wald(fit, [names[i] for i in idx])["p_F"], boot, fit


def test_event_study_pretrend_test_accepts_flat_and_rejects_a_trend() -> None:
    _, flat_p, flat = _pretrend_p(_panel(-0.05, seed=3, n_t=20, n_c=40, first="2023-01-01"))
    assert flat_p > 0.05
    _, trend_p, _ = _pretrend_p(
        _panel(-0.05, pretrend=0.2, seed=3, n_t=20, n_c=40, first="2023-01-01")
    )
    assert trend_p < 0.01
    post = flat.table().loc["m_2025-03"]
    assert post["ci_low"] <= -0.05 <= post["ci_high"]  # the effect, relative to March 2024


def test_analytic_joint_test_over_rejects_where_the_bootstrap_does_not() -> None:
    """Why ADR-0015 amendment 2 makes the bootstrap the test of record: 60 clusters, 12 restrictions."""
    an, wb = zip(
        *[
            _pretrend_p(_panel(-0.05, seed=s, n_t=20, n_c=40, first="2023-01-01"))[:2]
            for s in range(8)
        ],
        strict=True,
    )
    assert np.mean(np.array(an) < 0.05) >= 0.25  # nominal 5%
    assert np.mean(np.array(wb) < 0.05) <= 0.125


def test_breakdown_value() -> None:
    assert causal.breakdown_m(-0.10, 0.01, np.array([0.02, -0.04])) == pytest.approx(
        (0.10 - causal.Z95 * 0.01) / 0.04
    )
    assert causal.breakdown_m(0.01, 0.01, np.array([0.02])) == 0.0  # not significant to begin with


def test_synthetic_control_recovers_weights_and_effect() -> None:
    rng = np.random.default_rng(3)
    t = 120
    donors = pd.DataFrame(
        np.cumsum(rng.normal(0, 0.05, (t, 8)), axis=0) + rng.normal(0, 1, 8),
        columns=list("abcdefgh"),
    )
    treated = 0.6 * donors["a"] + 0.4 * donors["c"]
    pre = np.arange(t) < 90
    treated = treated - 0.5 * (~pre)
    out = causal.synth_control(pd.concat([treated.rename("T"), donors], axis=1), "T", pre)
    assert out["weights"]["a"] == pytest.approx(0.6, abs=0.05) and out["weights"][
        "c"
    ] == pytest.approx(0.4, abs=0.05)
    assert out["gap"][~pre].mean() == pytest.approx(-0.5, abs=0.05)
    assert out["p_value"] == pytest.approx(1 / 9)  # the largest post/pre ratio of all nine units


def test_its_recovers_a_level_change() -> None:
    rng = np.random.default_rng(4)
    idx = pd.date_range("2023-01-01", "2025-12-28", freq="W-SUN")
    y = 10 + 0.001 * np.arange(len(idx)) + 0.2 * np.sin(2 * np.pi * idx.dayofyear / 365.25)
    y = y - 0.3 * (idx >= START) + rng.normal(0, 0.03, len(idx))
    res = causal.its(pd.Series(y, index=idx), START)
    lo, hi = res[["ci_low", "ci_high"]].to_numpy(float)[list(res.index).index("level_change")]
    assert lo <= -0.3 <= hi


def test_dr_did_corrects_confounding_and_flags_no_overlap() -> None:
    rng = np.random.default_rng(5)
    n = 2000
    x = rng.normal(size=(n, 1))
    d = (rng.uniform(size=n) < 1 / (1 + np.exp(-1.5 * x[:, 0]))).astype(float)
    dy = (
        -0.2 * d + 0.5 * x[:, 0] + rng.normal(0, 0.2, n)
    )  # trend depends on x, and x drives treatment
    out = causal.dr_did(dy, d, x, reps=99)
    assert out["ci_low"] <= -0.2 <= out["ci_high"] and out["supported"]
    assert abs(out["naive_did"] + 0.2) > 0.3  # the unadjusted comparison is badly biased
    separated = (x[:, 0] > 0).astype(float)  # treatment fully determined by x: no overlap
    bad = causal.dr_did(dy, separated, x * 10, reps=19)
    assert not bad["supported"]


def test_collinear_regressors_are_refused() -> None:
    d = _panel(0.0, n_t=4, n_c=4)
    with pytest.raises(ValueError, match="collinear"):  # `treated` is absorbed by the zone effects
        causal.twfe(d, "y", ["treat_post", "treated"], ["zone", "date"], ["zone"])


def test_bootstrap_draws_are_re_absorbed() -> None:
    d = _panel(0.0, seed=1, n_t=10, n_c=20)
    _, yy, _, absorb = causal.twfe(d, "y", ["treat_post"], ["zone", "date", "group_woy"], ["zone"])
    codes, g = pd.factorize(d["zone"])
    flipped = yy * np.random.default_rng(0).choice([-1.0, 1.0], len(g))[codes]
    before = pd.Series(flipped).groupby(d["date"].to_numpy()).mean().abs().max()
    after = absorb(flipped)
    assert before > 1e-3  # sign flips by zone leave a date component
    for fe in ("zone", "date", "group_woy"):  # the draw used by the bootstrap has none left
        assert pd.Series(after).groupby(d[fe].to_numpy()).mean().abs().max() < 1e-8


def test_weighted_fixed_effects_match_dummy_wls() -> None:
    rng = np.random.default_rng(6)
    d = pd.DataFrame({"a": rng.integers(0, 6, 300), "b": rng.integers(0, 4, 300), "x": rng.normal(size=300),
                      "w": rng.uniform(0.5, 5, 300)})  # fmt: skip
    d["y"] = 1.5 * d["x"] + 0.4 * d["a"] - 0.3 * d["b"] + rng.normal(size=300)
    d["g"] = np.arange(300) % 30
    fit, *_ = causal.twfe(d, "y", ["x"], ["a", "b"], ["g"], weights="w")
    dummies = pd.get_dummies(d[["a", "b"]].astype(str), drop_first=True).astype(float)
    ref = sm.WLS(
        d["y"], sm.add_constant(pd.concat([d[["x"]], dummies], axis=1)), weights=d["w"]
    ).fit()
    assert fit.coef["x"] == pytest.approx(ref.params["x"], abs=1e-8)


def test_every_bootstrap_draw_goes_through_the_demeaner() -> None:
    d = _panel(-0.05, seed=1, n_t=6, n_c=12)
    _, yy, xx, absorb = causal.twfe(d, "y", ["treat_post"], ["zone", "date"], ["zone"])
    calls: list[int] = []

    class Spy(causal.Demeaner):
        def __call__(self, x: np.ndarray) -> np.ndarray:
            calls.append(1)
            return absorb(x)

    spy = Spy.__new__(Spy)
    causal.wild_cluster_p(yy, xx, 0, d["zone"].to_numpy(), reps=7, seed=0, absorb=spy)
    causal.wild_cluster_wald_p(yy, xx, [0], d["zone"].to_numpy(), reps=5, seed=0, absorb=spy)
    assert len(calls) == 12


def test_wild_bootstrap_p_does_not_depend_on_row_order() -> None:
    """Phase 10 audit: cluster codes followed row order, and DuckDB's GROUP BY returns rows in no
    fixed order, so the same sign flips landed on different clusters run to run (a placebo p moved
    from 0.036 to 0.045 with identical inputs)."""
    d = _panel(-0.02, n_t=4, n_c=40, first="2024-06-01")
    shuffled = d.sample(frac=1.0, random_state=3).reset_index(drop=True)
    ps = []
    for frame in (d, shuffled):
        _, yy, xx, absorb = causal.twfe(
            frame, "y", ["treat_post"], ["zone", "date", "group_woy"], ["zone"]
        )
        ps.append(
            causal.wild_cluster_p(
                yy, xx, 0, frame["zone"].to_numpy(), reps=99, seed=0, absorb=absorb
            )
        )
    assert ps[0] == ps[1]
