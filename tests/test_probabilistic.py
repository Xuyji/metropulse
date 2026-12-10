"""Phase 4 interval methods on synthetic counts with a known distribution (ADR-0016)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from metropulse import probabilistic as pr
from metropulse.intervals import conformal_quantile


def _counts(n_zones: int = 40, hours: int = 1500, alpha: float = 0.1, seed: int = 0,
            shift_at: int | None = None, alpha_after: float = 0.5) -> pd.DataFrame:  # fmt: skip
    """Hourly NB2 counts per zone; the point forecast is the true mean (a perfect point model)."""
    rng = np.random.default_rng(seed)
    mu_z = np.exp(rng.uniform(np.log(0.5), np.log(150), n_zones))
    t = pd.date_range("2025-01-01", periods=hours, freq="h")
    d = pd.DataFrame([(z, ts) for z in range(n_zones) for ts in t], columns=["zone", "target_time"])
    hour = d["target_time"].dt.hour.to_numpy()
    mu = mu_z[d["zone"]] * (1 + 0.5 * np.sin(2 * np.pi * hour / 24))
    a = np.full(len(d), alpha)
    if shift_at is not None:
        a[d["target_time"].to_numpy() >= t[shift_at].to_datetime64()] = alpha_after
    n = 1 / a
    d["target"] = rng.negative_binomial(n, n / (n + mu)).astype(float)
    d["pred"] = mu
    d["horizon"] = 1
    d["segment"] = pd.cut(
        mu_z[d["zone"]], [0, 1, 10, 50, np.inf], labels=["u1", "1_10", "10_50", "o50"]
    ).astype(str)
    d["borough"] = np.where(d["zone"] % 2 == 0, "A", "B")
    d["regime"] = np.where(d["target_time"].dt.dayofweek >= 5, "weekend", "normal")
    return d


def _split(d: pd.DataFrame, frac: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame]:
    cut = d["target_time"].quantile(frac)
    return d[d["target_time"] < cut].reset_index(drop=True), d[d["target_time"] >= cut].reset_index(
        drop=True
    )


def test_dispersion_is_recovered() -> None:
    d = _counts(alpha=0.1)
    assert pr.nb_dispersion(d["pred"].to_numpy(), d["target"].to_numpy()) == pytest.approx(
        0.1, abs=0.01
    )


@pytest.mark.parametrize("name", ["static", "nb", "nb_conformal", "regime", "geo", "weighted"])
def test_methods_reach_nominal_coverage_on_exchangeable_data(name: str) -> None:
    hist, test = _split(_counts())
    q = pr.METHODS[name](hist, test)
    s = pr.summarise(pr.scores(test["target"].to_numpy(float), q))
    if name == "nb":  # quantiles of a count distribution over-cover by construction (discreteness)
        assert s["cov_80"] >= 0.79 and s["cov_95"] >= 0.945
    else:
        assert -0.015 <= s["cov_80"] - 0.8 <= 0.03 and -0.01 <= s["cov_95"] - 0.95 <= 0.02
    assert np.all(np.diff(q, axis=1) >= 0) and np.all(q >= 0)


def test_aci_recovers_coverage_after_a_shift_where_static_does_not() -> None:
    d = _counts(n_zones=20, hours=4000, shift_at=1500)
    hist = d[d["target_time"] < d["target_time"].min() + pd.Timedelta(hours=1000)]
    test = d[d["target_time"] >= d["target_time"].min() + pd.Timedelta(hours=1000)].reset_index(
        drop=True
    )
    late = (test["target_time"] >= test["target_time"].min() + pd.Timedelta(hours=1500)).to_numpy()
    y = test["target"].to_numpy(float)
    fixed = pr.scores(y, pr.nb_conformal(hist, test))["cov_80"][late].mean()
    adaptive = pr.scores(y, pr.ACI(gamma=0.01)(hist, test))["cov_80"][late].mean()
    assert fixed < 0.74  # the exchangeable method under-covers after dispersion jumps
    assert abs(adaptive - 0.8) < 0.03  # ACI's long-run average coverage holds


def test_aci_never_uses_a_target_before_it_is_observed() -> None:
    d = _counts(n_zones=3, hours=600)
    hist, test = _split(d, 0.3)
    test = test.copy()
    test["horizon"] = 6
    cut = test["target_time"].min() + pd.Timedelta(hours=100)
    a = pr.ACI(gamma=0.05)(hist, test)
    changed = test.copy()
    changed.loc[changed["target_time"] > cut, "target"] *= 10  # rewrite every later target
    b = pr.ACI(gamma=0.05)(hist, changed)
    known = (test["target_time"] <= cut + pd.Timedelta(hours=6)).to_numpy()  # issued by `cut`
    assert np.array_equal(a[known], b[known]) and not np.array_equal(a[~known], b[~known])


def test_weighted_quantile_equals_conformal_with_equal_weights() -> None:
    s = np.random.default_rng(1).exponential(size=998)  # (n+1) * level never an exact integer
    for level in (0.5, 0.8, 0.95):
        assert pr.weighted_quantile(s, np.ones_like(s), level) == pytest.approx(
            conformal_quantile(s, 1 - level)
        )
    assert pr.weighted_quantile(s[:5], np.ones(5), 0.95) == np.inf


def test_mondrian_falls_back_to_pooled_for_small_groups() -> None:
    hist, test = _split(_counts())
    hist = hist.copy()
    hist.loc[hist.index[:100], "regime"] = "storm"  # 100 < MIN_GROUP past scores
    test = test.copy()
    test["regime"] = "storm"
    pooled = test.assign(regime="__none__")
    assert np.allclose(
        pr.regime(hist, test), pr.regime(hist.assign(regime="x"), pooled.assign(regime="y"))
    )


def test_geo_shrinks_sparse_zones_to_the_borough() -> None:
    hist, test = _split(_counts(hours=400))
    q = pr.geo(hist, test)
    q_borough = pr.geo(
        hist.assign(zone=-1), test.assign(zone=-2)
    )  # zones unseen: borough level only
    width = (q[:, 5] - q[:, 1]) / (q_borough[:, 5] - q_borough[:, 1])
    assert np.nanmax(np.abs(width - 1)) < 0.5  # 200 rows per zone: weight 0.09 on the zone itself


def test_wis_matches_its_definition() -> None:
    q = np.array([[0.0, 2.0, 4.0, 5.0, 6.0, 8.0, 10.0]])
    y = np.array([9.0])
    # median term 0.5 * |9 - 5|; then alpha/2 * (width + 2/alpha * miss) for the 50%, 80%, 95% intervals
    manual = (0.5 * 4 + 0.25 * (2 + 4 * 3) + 0.1 * (6 + 10 * 1) + 0.025 * (10 + 0)) / 3.5
    assert pr.wis(y, q)[0] == pytest.approx(manual)


def test_pit_is_uniform_when_the_count_model_is_right() -> None:
    d = _counts(alpha=0.1)
    u = pr.randomized_pit(d["target"].to_numpy(float), d["pred"].to_numpy(float), np.full(len(d), 0.1),
                          np.random.default_rng(0))  # fmt: skip
    assert stats.kstest(u, "uniform").pvalue > 0.01


def test_cqr_widens_under_covering_quantiles() -> None:
    d = _counts()
    hist, test = _split(d)

    def too_narrow(f: pd.DataFrame) -> np.ndarray:  # half-width quantiles: badly under-covering
        q = pr.nb_conformal(hist, f)
        mid = f["pred"].to_numpy()[:, None]
        return np.asarray(mid + (q - mid) * 0.5)

    out = pr.cqr_from_quantiles(too_narrow(hist), hist["target"].to_numpy(float), too_narrow(test))
    cov = pr.summarise(pr.scores(test["target"].to_numpy(float), out))["cov_80"]
    assert abs(cov - 0.8) < 0.02


def test_anomaly_detection_false_alarms_and_power() -> None:
    hist, test = _split(_counts())
    p = pr.conformal_pvalues(hist, test)
    assert abs(np.mean(p < 0.01) - 0.01) < 0.004  # clean data: about the nominal 1%
    busy = (test["pred"] > 50).to_numpy()
    recall = {}
    for factor in (1.5, 2.0, 3.0):
        hit_test, hit, _ = pr.inject(test, 0.01, (factor,), seed=1)
        recall[factor] = np.mean(pr.conformal_pvalues(hist, hit_test)[hit & busy] < 0.01)
    # NB dispersion 0.1 makes a busy zone's sd ~32% of its mean: doubling is only ~3 sd
    # the realised count is multiplied, so tripling an unusually low draw can still look ordinary
    assert recall[1.5] < recall[2.0] < recall[3.0] and recall[3.0] > 0.8
    flags = pr.zone_day_flags(test, p)
    assert flags["flag"].mean() < 0.05


def test_benjamini_hochberg() -> None:
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    assert pr.benjamini_hochberg(p, 0.05).tolist() == [True, True] + [False] * 8


def test_order_statistic_matches_conformal_and_aci_is_fast() -> None:
    import time

    s = np.sort(np.random.default_rng(2).exponential(size=998))
    for level in (0.5, 0.8, 0.95):
        assert pr.order_statistic(s, level) == pytest.approx(conformal_quantile(s, 1 - level))
    assert pr.order_statistic(s, 0.0) == 0.0 and pr.order_statistic(s, 0.9995) == pytest.approx(
        2 * s[-1]
    )
    hist, test = _split(_counts(n_zones=40, hours=60_000 // 40 + 200), 0.97)  # ~58k history rows
    big = pd.concat(
        [hist] * 30, ignore_index=True
    )  # ~1.7M history rows: np.quantile per row took minutes
    t0 = time.perf_counter()
    pr.ACI(0.005)(big, test.head(5000))
    assert time.perf_counter() - t0 < 20
