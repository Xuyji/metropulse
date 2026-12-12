# Mathematical formulations

Each section states what the code computes, with the module that computes it. Notation: zone
$z \in \{1,\dots,263\}$, hour $t$, horizon $h \in \{1, 6, 24\}$, accepted pickups $y_{z,t}$.

## 1. Forecasting (`features.py`, `boosters.py`, `phase1.py`)

**Target and information set.** A forecast of $y_{z,t+h}$ is made at origin $t$ from
$\mathcal{F}_t$: the panel up to the end of hour $t$ and seasonal lags
$y_{z,t+h-168k}$, $k = 1..4$, all of which end at or before $t$. Fold masks select rows by target
date, so a training row's target is always before the test period.

**Model.** Gradient-boosted trees (LightGBM) minimising the Tweedie deviance with variance power
$p = 1.5$ (tuned on 2024 folds):

$$
\mathcal{L}(y, \mu) = -\,\frac{y\,\mu^{1-p}}{1-p} + \frac{\mu^{2-p}}{2-p}, \qquad \mu > 0 .
$$

The adopted recipe (`lgb_flow`) adds flow-weighted upstream demand
$u_{z,t} = \sum_{j} W_{jz}\, y_{j,t}$, with $W$ the share of trips from zone $j$ that end in $z$,
estimated on 2023-01 to 2023-03 only.

**Accuracy.** $\text{MAE} = \frac{1}{n}\sum |y - \hat y|$, $\text{WAPE} = \sum |y - \hat y| / \sum y$.

**Comparisons.** For model $m$ against reference $r$, the ratio of summed absolute errors
$R = \sum |e_m| / \sum |e_r|$; $R < 1$ means $m$ is better. Uncertainty: a circular moving-block
bootstrap over days (7-day blocks, drawn within each test fold), percentile intervals at level
$1 - 0.05/K$ for a family of $K$ comparisons (Bonferroni).

**Retraining cadence.** Static, quarterly, monthly and error-triggered refits (refit when the
trailing 14-day MAE exceeds the model's validation MAE by 15%), compared with the same ratio.

## 2. Prediction intervals (`probabilistic.py`, `phase4.py`)

**Scale.** A negative binomial standard deviation per row,
$\sigma = \sqrt{\max\{\hat\mu(1 + \alpha_s\hat\mu),\, 1\}}$, with dispersion $\alpha_s$ fitted per
volume segment $s$ on the calibration history.

**Normalised split conformal.** Scores $s_i = |y_i - \hat y_i| / \sigma_i$ on calibration rows.
For coverage level $1-a$, $\hat q$ is the $\lceil (n+1)(1-a) \rceil$-th smallest score, and the
interval is $[\max(0, \hat y - \hat q\sigma),\ \hat y + \hat q\sigma]$.

**Adopted method (`regime`, Mondrian).** $\hat q$ is computed separately within each cell of
regime $\times$ horizon, where the regime is known at the origin: *holiday* (near a federal
holiday or observance), else *severe forecast* (day-2 forecast precipitation $\ge 2.5$ mm
or any snowfall), else *normal*. Cells with fewer than 500 scores use the pooled
$\hat q$. Calibration rows are only those whose targets were observed before the month starts.

**Scoring.** Weighted interval score over the median and the 50/80/95% intervals
(Bracher et al. 2021),

$$
\text{WIS} = \frac{1}{K + 1/2}\Big(\tfrac12|y - m| + \sum_{k=1}^{K} \tfrac{a_k}{2}\,\text{IS}_{a_k}\Big),
\quad \text{IS}_a = (u - l) + \tfrac{2}{a}(l - y)_+ + \tfrac{2}{a}(y - u)_+ .
$$

**Anomaly p-value.** Conformal tail p-value $p_i = (1 + \#\{s_j \ge s_i\}) / (n + 1)$; a zone-hour
is flagged when $p < 0.01$.

## 3. Policy analysis (`causal.py`, `policy_analysis.py`)

**Difference-in-differences** on zone-days, with zone, date and group $\times$ week-of-year
fixed effects (seasonality may differ between treated and control groups):

$$
\log y_{z,d} = \alpha_z + \lambda_d + \gamma_{g(z),\,w(d)} + \beta\, T_z\, \text{Post}_d + \varepsilon_{z,d},
\qquad \text{effect} = 100\,(e^{\beta} - 1)\% .
$$

$T_z = 1$ for the 38 pickup zones in the congestion-relief zone; controls are outer-borough
zones with outer-borough trips only; $\text{Post}_d$ starts 2025-01-05. Fixed effects are
absorbed by alternating projections. Standard errors are clustered by zone; the headline p-value
is a restricted wild cluster bootstrap (Rademacher weights by zone, 9,999 draws; 999 for checks),
so its smallest possible value is $1/(B+1)$.

**Event study.** Treated $\times$ month indicators for 2023 and 2025 with 2024 as the baseline,
plus group $\times$ month-of-year seasonality. The 2023 coefficients test parallel trends jointly
(wild bootstrap Wald test).

**Sensitivity (relative magnitudes, Rambachan & Roth 2023, one post estimate).** The breakdown
value $M^\* = (|\hat\beta| - 1.96\,\text{se}) / \max_k |\hat\delta^{\text{pre}}_k|$: the interval
includes zero once a post-period violation of $M^\*$ times the largest pre-period deviation is
allowed.

**Synthetic control.** Weekly mean trips per treated zone, $Y_1$, against donor zones $Y_0$:
$w = \arg\min_{w \ge 0,\ \mathbf 1^\top w = 1} \lVert Y_1^{\text{pre}} - Y_0^{\text{pre}} w \rVert^2$
(non-negative least squares with a heavily weighted sum-to-one row). Inference: the rank of the
treated unit's post/pre RMSPE ratio among placebo runs on each donor.

**Doubly robust DiD** (Sant'Anna & Zhao 2020) on zone-level pre/post changes with propensity
scores from zone covariates, trimmed for overlap; flagged unsupported when overlap fails.

**Rule for causal language (ADR-0015).** "Causal estimate" only if parallel trends are not
rejected, anticipation is clean, both placebos are clean ($p \ge 0.05$) and weekends agree in
sign; otherwise "difference-in-differences association".

## 4. Fleet allocation (`allocation.py`, `phase5.py`) — SIMULATED

The single-period LP is in [optimization.md](optimization.md). Phase 5 extends it:

- **Rolling horizon.** Plan $H$ hours with vehicle conservation through the hour-of-day OD
  flows; apply only the first hour's moves, then re-plan.
- **Two-stage stochastic (SAA).** First-hour moves $r$ are shared across scenarios
  $s = 1..S$; recourse serves $q_s \le \min(D_s, k)$. Objective
  $\frac1S \sum_s \text{cost}_s(r, q_s)$.
- **Risk.** CVaR at level $\alpha$: $\min\ \eta + \frac{1}{(1-\alpha)S}\sum_s (\text{cost}_s - \eta)_+$
  (mean + $\lambda$ CVaR); minimax: $\min \max_s \text{cost}_s$.
- **Scenarios.** Empirical copula: probability-integral transforms of past errors from
  calibration hours with the same hour and day type, mapped through the current quantile
  forecasts, so cross-zone dependence is kept.
- **Comparison.** Paired daily cost differences against `lgb_point`, cluster bootstrap by
  window-week, sign-flip p-values; the cheapest eligible policy is adopted only if its interval is
  below zero and $p \le 0.05/K$ (ADR-0017 amendment 4).

## 5. Monitoring (`drift.py`, `phase6.py`)

- **Robust z.** $z = (x - \text{median}_{\text{cal}}) / \max(1.4826\,\text{MAD}_{\text{cal}}, \text{floor})$,
  falling back to the standard deviation when the MAD is zero.
- **Family threshold.** The family statistic is the maximum $z$ over components in a week. Its
  alert threshold is the $1 - 1/26$ quantile of a GEV fitted by L-moments to the 2024 weekly
  maxima (one false alert per 26 weeks per family), after Tukey's far-out fence caps outliers.
- **Concept drift (CUSUM).** $S_t = \max(0, S_{t-1} + z_t - k)$ with $k = 0.5$; alarm when
  $S_t > h$, with $h$ set by block bootstrap for an in-control average run length of 182 days.
  Change points: a permutation test on the cumulative sum of deviations.
- **Slices.** Benjamini–Hochberg at $q = 0.10$ across slices.

## 6. Out-of-time validation (`phase9.py`) — pre-registered, not yet run

- **Q1 skill:** $S = \text{MAE}_{\text{model}} / \text{MAE}_{\text{seasonal naive}}$; test
  $S_{2026} / S_{2025}$, each year bootstrapped independently.
- **Q2 adaptive vs frozen:** $R$ of the adopted cadence against the frozen static model.
- **Q3 calibration:** empirical 80% coverage with a block-bootstrap interval.
- **Q4 policy:** paired simulated cost against the no-forecast policy.
- Holm across the four questions at family-wise 5%.
