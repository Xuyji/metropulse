# MetroPulse in two minutes

*A recording, a script you can read aloud in about two minutes, and the commands to see it yourself.
Every number is in a committed result file.*

## The recording

<video controls width="100%" src="media/walkthrough.webm"></video>

[Watch the recording](https://xuyji.github.io/metropulse/docs/media/walkthrough.webm) (79 seconds, no
sound). A real browser session on the published dashboard on 2026-12-22. A script does the scrolling and
clicking and adds the captions: [record.mjs](media/record.mjs).

## The script

**The question.** A ride-hail operator has to put vehicles where demand will be, before it
arrives. How well can you forecast pickups in each of New York City's 263 taxi zones, one to 24
hours ahead, how sure can you be, and does a better forecast change where vehicles should wait?

**The data.** The city publishes every Uber and Lyft trip: 715.5 million in 2023–2025, 17.6 GB.
A DuckDB pipeline turns the monthly files into an hourly panel of zones. It checks every file's
hash, counts every rejected row by reason, and treats a feed outage as missing, never as zero.

**The forecast.** The design matters more than the model:
- Tuning on early-2024 folds, model choice on late-2024 folds, and 2025 scored once at the end.
- A tuned LightGBM reached 10.3% error one hour ahead, two-thirds of the seasonal-naive error.
  The interval comes from a bootstrap over days and survives a multiple-comparison correction.
- Re-running the study from a clean commit reproduced every table exactly.

**Follow-up research.** 2025 then became the selection year and 2026, published later, the
unseen test:
- Eleven alternatives were tested against the model, with Bonferroni intervals. Two beat it,
  both graph features; the adopted one, upstream demand along observed trip flows, is 0.8%
  better. XGBoost, CatBoost, ensembles and hierarchical reconciliation were not.
- Eight external data sources, from weather to flights to street permits: none helped. Even
  knowing the actual weather made the model worse.
- Conformal intervals calibrated by regime covered 80.3% of 2025 outcomes, and 79.2% near
  holidays, where the old band covered 72.6%.

**The policy question.** After Manhattan's congestion charge started in January 2025, ride-hail
pickups in the zone fell 14.3% relative to the outer boroughs. But a fake start date a year
earlier shows a 9.3% drop, and the pre-trends test fails. So the honest label is an association:
these data can't separate the charge from a decline that was already happening. Ten more months,
to October 2026, show the gap still widening at about the same pace.

**The decision layer.** There is no data on vehicle supply, so positioning can only be
simulated, and it is labelled that way everywhere. Forecast-driven plans served 1.2 to 1.7
points more demand than a static plan in five of seven periods, and lost over the year-end
holidays.

**The unseen test.** January to October 2026 was scored once, behind a frozen, hash-checked
configuration. Relative to the baseline the model kept its skill (0.993 of the 2025 ratio, interval
0.919–1.071) and the 80% intervals covered 79.4%. Raw error rose from 11.1% to 11.8%, mostly in January
and February. Two choices did not pay off: monthly retraining did not help, and with it the adopted
model was no better than the one it replaced.

## See it

- **Dashboard, no install:** <https://xuyji.github.io/metropulse/site/index.html>. It includes the
  [2026 test](https://xuyji.github.io/metropulse/site/index.html#holdout) and an explorer for all 263
  zones in two periods of 2025.
- **The full app** (needs the result files from the pipeline):

  ```bash
  uv sync --extra ml --extra opt --extra api --extra app --extra geo
  uv run uvicorn metropulse.api.main:app          # API, docs at http://127.0.0.1:8000/docs
  uv run streamlit run app/main.py                # app at http://127.0.0.1:8501
  ```

  ![Forecasting Lab](images/forecasting.png)

## Screens

Captured from the running app on 2026-12-12 with the committed results (headless Edge, 1440 × 900).

| | |
|---|---|
| ![Executive Overview](images/overview.png) Executive Overview | ![Geospatial Intelligence](images/geospatial.png) Geospatial Intelligence |
| ![Forecasting Lab](images/forecasting.png) Forecasting Lab: model comparison with bootstrap intervals | ![Policy Analysis](images/policy.png) Policy Analysis: the label comes before the number |
| ![Decision Optimizer](images/optimizer.png) Decision Optimizer (SIMULATED) | ![Reproducibility](images/reproducibility.png) Reproducibility & Limitations |

## Reproduce it

Python 3.12 and [uv](https://docs.astral.sh/uv/). The full study downloads about 18 GB and needs
32 GB of RAM; the `small` profile runs in minutes.

```bash
uv sync --extra ml --extra tracking --extra opt --extra boost --extra api --extra app --extra geo
uv run pytest -m "not network"                          # offline tests on synthetic data

uv run metropulse --profile small ingest                # smoke run: 1 month, 1% sample
uv run metropulse --profile small warehouse

uv run metropulse --profile study ingest                # 2023-2025, 36 files
uv run metropulse --profile study warehouse
uv run metropulse --profile study research              # Part I: tune, cv, final, report
uv run metropulse --profile study reproduce             # re-run and compare cell by cell
uv run metropulse --profile study fleet --windows       # SIMULATED positioning, 7 windows
uv run metropulse --profile study site                  # rebuild site/index.html

uv run metropulse --profile extended ingest             # adds 2026-01..10 (the unseen test)
uv run metropulse --profile extended warehouse --incremental
uv run metropulse --profile extended phase1 --stage features   # then hpo --family X, select, drift, report
uv run metropulse --profile extended phase2 --stage fetch      # then ablate, report
uv run metropulse --profile extended policy --stage aggregate  # then analyse, report
uv run metropulse --profile extended phase4 --stage predict    # then evaluate, bands, anomaly, tradeoff, report
uv run metropulse --profile extended phase5 --stage od         # then simulate --jobs 4, analyse
uv run metropulse --profile extended phase6 --stage monitor    # then lifecycle, gates, report
uv run metropulse --profile extended pit                # point-in-time feature check
uv run metropulse provenance                            # regenerate docs/provenance.md
```

The 2026 holdout (`phase9 --stage freeze`, then `phase1 --stage holdout`) was run once and is not
part of a routine reproduction.
