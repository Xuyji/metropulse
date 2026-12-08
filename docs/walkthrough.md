# MetroPulse in two minutes

*A script you can read aloud in about two minutes. Every number is in a committed result file.*

**The question.** A ride-hail operator has to put vehicles where demand will be, before it
arrives. So: how well can you forecast completed trips in each of New York City's 263 taxi
zones, one to 24 hours ahead, and would better forecasts change where vehicles should wait?

**The data.** The city publishes every Uber and Lyft trip: 715.6 million of them in 2023-2025,
17.6 GB. I built a DuckDB pipeline that turns the monthly files into an hourly panel of zones.
It checks every file, counts every rejected row by reason, and treats a missing hour as missing,
never as zero.

**The forecasting study.** The design matters more than the model:
- Hyperparameters were tuned on early-2024 folds, and models chosen on separate late-2024 folds.
- Calendar 2025 was scored exactly once, at the end.
- The baselines were a seasonal naive, a 4-week median, and Poisson and negative binomial GLMs.
- A tuned LightGBM reached 10.3% error at one hour ahead, two-thirds of the seasonal-naive
  error. The confidence interval comes from a bootstrap over days, so correlated errors aren't
  treated as independent, and it survives a multiple-comparison correction.
- Re-running the whole study from a clean commit reproduced every table exactly.

**What did not work.** I report the failures too:
- The count GLMs weren't significantly better than the simple median.
- In near-empty zones, error stays high. In a follow-up I tested six fixes on 2024 data only,
  with the adoption rule written down first: spatial pooling, a Poisson loss, a specialist
  model, hierarchical top-down allocation, a blend, and a GLM. None passed. Under a Poisson
  approximation, about 87% of that error is chance, so there's little left to win.
- For intervals, a Poisson-scaled band had the best average score, but holiday coverage dropped
  to 73%, so I kept the simpler band.

**The decision layer.** There's no data on vehicle supply, so allocation can only be simulated,
and I label it that way everywhere:
- Hourly linear programs reposition a hypothetical fleet.
- Across seven windows from fall 2024 to fall 2025, the forecast-driven policy served 1.2 to
  1.7 points more demand than a static allocation, except over the holidays, where its simple
  forecast breaks down.
- Modeling forecast uncertainty didn't help overall.

**The honest caveat.** The features assume an operator's live trip feed. The public files
arrive monthly. So this answers the operator's forecasting question on public history; it is
not something the public data alone could run in real time.

**Where to look.**
- The dashboard: `site/index.html`, no download needed.
- The research report: `docs/research_report.md`.
- The decision record on why 2025 is now a historical benchmark: ADR-0012.
