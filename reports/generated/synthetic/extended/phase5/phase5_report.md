# Phase 5: forecast-driven fleet allocation (SIMULATED)

> SIMULATED: assumed fleet, costs and capacities on historical completed-trip demand. Differences are model what-ifs, not observed business impact. Protocol: docs/adr/0017-phase5-forecast-driven-fleet-allocation.md. The two
> `oracle_hindsight*` rows know realised demand: hindsight benchmarks, never policies.

## Base case: 86 days in 7 windows
Means over every base day. Daily solve seconds are per planned hour, LP build included.
| policy | days | total_cost | unmet_rate | repositioning_cost | utilization | borough_disparity | low_volume_service_rate | min_service_violations | capacity_violations | non_optimal_solves | forecast_mae | solve_seconds_mean | solve_seconds_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle_hindsight_mp | 86 | 1,645,356 | 0.225 | 112,375 | 0.753 | 0.162 | 0.82 | 0.256 | 0 | 0 | 0 | 1.61 | 3.12 |
| oracle_hindsight | 86 | 1,679,811 | 0.232 | 104,489 | 0.747 | 0.201 | 0.81 | 0.244 | 0 | 0 | 0 | 0.0955 | 0.144 |
| lgb_point_mp | 86 | 1,744,079 | 0.241 | 112,047 | 0.738 | 0.155 | 0.738 | 0.256 | 0 | 0 | 10.8 | 1.59 | 3.03 |
| lgb_stochastic | 86 | 1,780,918 | 0.249 | 97,553 | 0.731 | 0.2 | 0.678 | 0.267 | 0 | 0 | 14.5 | 0.302 | 0.461 |
| lgb_point | 86 | 1,781,112 | 0.248 | 101,101 | 0.731 | 0.195 | 0.722 | 0.267 | 0 | 0 | 10.8 | 0.0917 | 0.133 |
| lgb_cvar | 86 | 1,804,029 | 0.251 | 109,422 | 0.729 | 0.2 | 0.678 | 0.267 | 0 | 0 | 14.5 | 0.706 | 1.18 |
| median_4wk | 86 | 1,835,242 | 0.257 | 100,336 | 0.724 | 0.198 | 0.697 | 0.267 | 0 | 0 | 17.8 | 0.0917 | 0.133 |
| lgb_robust_box | 86 | 1,849,062 | 0.26 | 91,528 | 0.72 | 0.199 | 0.79 | 0.244 | 0 | 0 | 20.4 | 0.0926 | 0.136 |
| seasonal_naive | 86 | 1,864,979 | 0.261 | 106,264 | 0.72 | 0.191 | 0.693 | 0.256 | 0 | 0 | 21.3 | 0.0917 | 0.13 |
| lgb_robust_minimax | 86 | 1,869,698 | 0.258 | 130,894 | 0.723 | 0.193 | 0.686 | 0.267 | 0 | 0 | 14.5 | 0.613 | 0.984 |
| static_historical | 86 | 1,943,024 | 0.268 | 134,419 | 0.712 | 0.159 | 0.649 | 60.5 | 0 | 0 | nan | 0.0901 | 0.176 |

## Stress days: every policy on the same 21 days
Simulated only on these days: lgb_stochastic_mp (ADR-0017 amendment 1). Compare
it with this table, never with the base table above.
| policy | days | total_cost | unmet_rate | repositioning_cost | utilization | borough_disparity | low_volume_service_rate | min_service_violations | capacity_violations | non_optimal_solves | forecast_mae | solve_seconds_mean | solve_seconds_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle_hindsight_mp | 21 | 1,321,531 | 0.185 | 119,835 | 0.743 | 0.152 | 0.843 | 0.19 | 0 | 0 | 0 | 1.33 | 2.67 |
| oracle_hindsight | 21 | 1,366,094 | 0.193 | 110,945 | 0.735 | 0.204 | 0.833 | 0.19 | 0 | 0 | 0 | 0.0892 | 0.127 |
| lgb_point_mp | 21 | 1,438,569 | 0.204 | 116,867 | 0.725 | 0.145 | 0.755 | 0.19 | 0 | 0 | 11.2 | 1.34 | 2.65 |
| lgb_stochastic_mp | 21 | 1,467,244 | 0.203 | 156,663 | 0.727 | 0.141 | 0.715 | 0.19 | 0 | 0 | 16.5 | 14.3 | 27.4 |
| lgb_point | 21 | 1,484,151 | 0.214 | 105,901 | 0.717 | 0.198 | 0.734 | 0.238 | 0 | 0 | 11.2 | 0.0913 | 0.127 |
| lgb_stochastic | 21 | 1,492,651 | 0.216 | 101,759 | 0.715 | 0.208 | 0.69 | 0.238 | 0 | 0 | 16 | 0.301 | 0.484 |
| lgb_cvar | 21 | 1,525,166 | 0.218 | 120,282 | 0.713 | 0.204 | 0.688 | 0.238 | 0 | 0 | 16 | 0.663 | 1.16 |
| lgb_robust_box | 21 | 1,567,609 | 0.229 | 94,426 | 0.703 | 0.201 | 0.807 | 0.19 | 0 | 0 | 22.2 | 0.0977 | 0.143 |
| median_4wk | 21 | 1,582,422 | 0.232 | 98,961 | 0.702 | 0.207 | 0.705 | 0.238 | 0 | 0 | 22.9 | 0.0949 | 0.13 |
| lgb_robust_minimax | 21 | 1,607,620 | 0.226 | 151,398 | 0.705 | 0.193 | 0.696 | 0.238 | 0 | 0 | 16 | 0.603 | 1.01 |
| seasonal_naive | 21 | 1,645,523 | 0.24 | 107,017 | 0.694 | 0.195 | 0.7 | 0.19 | 0 | 0 | 31.3 | 0.0933 | 0.128 |
| static_historical | 21 | 1,645,797 | 0.236 | 130,550 | 0.697 | 0.178 | 0.664 | 56.1 | 0 | 0 | nan | 0.0937 | 0.18 |

## Pre-registered hypotheses (daily total cost, a - b; Holm over H1-H7)
Cluster sign-flip p-values, exact when every sign pattern can be enumerated. `p_floor` = 2/2^clusters
is the smallest p the test can give: a hypothesis whose floor exceeds its level cannot be rejected
whatever the data show.
| id | a | b | diff | ci_low | ci_high | p | p_floor | p_holm | days | clusters |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 | lgb_point | median_4wk | -54,130 | -93,915 | -25,005 | 0.000244 | 0.000244 | 0.00171 | 86 | 13 |
| H2 | seasonal_naive | median_4wk | 29,737 | 14,966 | 47,524 | 0.00171 | 0.000244 | 0.00513 | 86 | 13 |
| H3 | lgb_stochastic | lgb_point | -194 | -5.07e+03 | 5.57e+03 | 0.947 | 0.000244 | 0.947 | 86 | 13 |
| H4 | lgb_robust_box | lgb_point | 67,949 | 60,966 | 75,417 | 0.000244 | 0.000244 | 0.00171 | 86 | 13 |
| H5 | lgb_cvar | lgb_stochastic | 23,111 | 18,740 | 27,836 | 0.000244 | 0.000244 | 0.00171 | 86 | 13 |
| H6 | lgb_point_mp | lgb_point | -37,034 | -43,051 | -32,670 | 0.000244 | 0.000244 | 0.00171 | 86 | 13 |
| H7 | lgb_stochastic_mp | lgb_stochastic | -25,407 | -48,314 | -11,973 | 0.25 | 0.25 | 0.5 | 21 | 3 |

## Does forecast accuracy carry over to operations?
| label | forecast_mae | total_cost | unmet_rate | cost_diff_vs_lgb_point | ci_low | ci_high |
|---|---|---|---|---|---|---|
| Seasonal naive | 21.3 | 1,864,979 | 0.261 | 83,867 | 52,111 | 119,980 |
| 4-week median | 17.8 | 1,835,242 | 0.257 | 54,130 | 24,509 | 93,503 |
| LightGBM | 10.8 | 1,781,112 | 0.248 | 0 | 0 | 0 |
| Realised demand (hindsight) | 0 | 1,679,811 | 0.232 | -101,301 | -113,525 | -92,382 |

Across days, the LightGBM-minus-median MAE difference and cost difference have Spearman
correlation 0.72 (95% interval 0.47 to 0.89,
86 days). LightGBM had the lower MAE on 100% of days and
the lower simulated cost on 90%.

![accuracy](accuracy_vs_cost.png)

## Paired differences against lgb_point (all metrics)
![paired](paired_cost.png)

| policy | metric | diff | ci_low | ci_high | p | days |
|---|---|---|---|---|---|---|
| lgb_cvar | total_cost | 22,917 | 13,967 | 33,057 | 0.000244 | 86 |
| lgb_cvar | unmet_rate | 0.00235 | 0.00139 | 0.00346 | 0.000488 | 86 |
| lgb_cvar | repositioning_cost | 8.32e+03 | 5.04e+03 | 12,107 | 0.000244 | 86 |
| lgb_cvar | utilization | -0.00214 | -0.00309 | -0.00129 | 0.000488 | 86 |
| lgb_cvar | borough_disparity | 0.00438 | 0.000998 | 0.00847 | 0.0366 | 86 |
| lgb_cvar | low_volume_service_rate | -0.0438 | -0.0481 | -0.0397 | 0.000244 | 86 |
| lgb_cvar | min_service_violations | 0 | 0 | 0 | 1 | 86 |
| lgb_cvar | capacity_violations | 0 | 0 | 0 | 1 | 86 |
| lgb_cvar | non_optimal_solves | 0 | 0 | 0 | 1 | 86 |
| lgb_cvar | forecast_mae | 3.71 | 2.41 | 5.17 | 0.000244 | 86 |
| lgb_cvar | solve_seconds_mean | 0.614 | 0.51 | 0.74 | 0.000244 | 86 |
| lgb_cvar | solve_seconds_max | 1.05 | 0.893 | 1.23 | 0.000244 | 86 |
| lgb_point_mp | total_cost | -37,034 | -43,051 | -32,670 | 0.000244 | 86 |
| lgb_point_mp | unmet_rate | -0.00743 | -0.00879 | -0.00653 | 0.000244 | 86 |
| lgb_point_mp | repositioning_cost | 10,946 | 10,045 | 12,040 | 0.000244 | 86 |
| lgb_point_mp | utilization | 0.0071 | 0.0065 | 0.00791 | 0.000244 | 86 |
| lgb_point_mp | borough_disparity | -0.0399 | -0.0502 | -0.0324 | 0.000244 | 86 |
| lgb_point_mp | low_volume_service_rate | 0.0162 | 0.013 | 0.0204 | 0.000244 | 86 |
| lgb_point_mp | min_service_violations | -0.0116 | -0.037 | 0 | 1 | 86 |
| lgb_point_mp | capacity_violations | 0 | 0 | 0 | 1 | 86 |
| lgb_point_mp | non_optimal_solves | 0 | 0 | 0 | 1 | 86 |
| lgb_point_mp | forecast_mae | 0 | 0 | 0 | 1 | 86 |
| lgb_point_mp | solve_seconds_mean | 1.49 | 1.27 | 1.78 | 0.000244 | 86 |
| lgb_point_mp | solve_seconds_max | 2.89 | 2.42 | 3.5 | 0.000244 | 86 |
| lgb_robust_box | total_cost | 67,949 | 60,966 | 75,417 | 0.000244 | 86 |
| lgb_robust_box | unmet_rate | 0.0121 | 0.0107 | 0.0137 | 0.000244 | 86 |
| lgb_robust_box | repositioning_cost | -9.57e+03 | -11,010 | -8.3e+03 | 0.000244 | 86 |
| lgb_robust_box | utilization | -0.0115 | -0.0126 | -0.0104 | 0.000244 | 86 |
| lgb_robust_box | borough_disparity | 0.00345 | -0.00192 | 0.00849 | 0.238 | 86 |
| lgb_robust_box | low_volume_service_rate | 0.0686 | 0.0625 | 0.0751 | 0.000244 | 86 |
| lgb_robust_box | min_service_violations | -0.0233 | -0.0549 | 0 | 0.5 | 86 |
| lgb_robust_box | capacity_violations | 0 | 0 | 0 | 1 | 86 |
| lgb_robust_box | non_optimal_solves | 0 | 0 | 0 | 1 | 86 |
| lgb_robust_box | forecast_mae | 9.61 | 8.86 | 10.4 | 0.000244 | 86 |
| lgb_robust_box | solve_seconds_mean | 0.000917 | -0.00358 | 0.00487 | 0.704 | 86 |
| lgb_robust_box | solve_seconds_max | 0.00228 | -0.00693 | 0.0105 | 0.639 | 86 |
| lgb_robust_minimax | total_cost | 88,586 | 69,681 | 110,050 | 0.000244 | 86 |
| lgb_robust_minimax | unmet_rate | 0.00928 | 0.00747 | 0.0113 | 0.000244 | 86 |
| lgb_robust_minimax | repositioning_cost | 29,793 | 20,828 | 40,074 | 0.000244 | 86 |
| lgb_robust_minimax | utilization | -0.00872 | -0.0104 | -0.00719 | 0.000244 | 86 |
| lgb_robust_minimax | borough_disparity | -0.00237 | -0.00632 | 0.00159 | 0.306 | 86 |
| lgb_robust_minimax | low_volume_service_rate | -0.0353 | -0.0397 | -0.0313 | 0.000244 | 86 |
| lgb_robust_minimax | min_service_violations | 0 | 0 | 0 | 1 | 86 |
| lgb_robust_minimax | capacity_violations | 0 | 0 | 0 | 1 | 86 |
| lgb_robust_minimax | non_optimal_solves | 0 | 0 | 0 | 1 | 86 |
| lgb_robust_minimax | forecast_mae | 3.71 | 2.41 | 5.17 | 0.000244 | 86 |
| lgb_robust_minimax | solve_seconds_mean | 0.521 | 0.432 | 0.628 | 0.000244 | 86 |
| lgb_robust_minimax | solve_seconds_max | 0.85 | 0.703 | 1.03 | 0.000244 | 86 |
| lgb_stochastic | total_cost | -194 | -5.07e+03 | 5.57e+03 | 0.947 | 86 |
| lgb_stochastic | unmet_rate | 0.000586 | -0.00027 | 0.00162 | 0.276 | 86 |
| lgb_stochastic | repositioning_cost | -3.55e+03 | -4.85e+03 | -2.25e+03 | 0.000732 | 86 |
| lgb_stochastic | utilization | -0.000463 | -0.00136 | 0.000309 | 0.317 | 86 |
| lgb_stochastic | borough_disparity | 0.00503 | 0.00181 | 0.00883 | 0.0115 | 86 |
| lgb_stochastic | low_volume_service_rate | -0.0439 | -0.0478 | -0.0401 | 0.000244 | 86 |
| lgb_stochastic | min_service_violations | 0 | 0 | 0 | 1 | 86 |
| lgb_stochastic | capacity_violations | 0 | 0 | 0 | 1 | 86 |
| lgb_stochastic | non_optimal_solves | 0 | 0 | 0 | 1 | 86 |
| lgb_stochastic | forecast_mae | 3.71 | 2.41 | 5.17 | 0.000244 | 86 |
| lgb_stochastic | solve_seconds_mean | 0.21 | 0.173 | 0.253 | 0.000244 | 86 |
| lgb_stochastic | solve_seconds_max | 0.328 | 0.267 | 0.395 | 0.000244 | 86 |
| lgb_stochastic_mp | total_cost | -16,907 | -29,620 | -2.64e+03 | 0.25 | 21 |
| lgb_stochastic_mp | unmet_rate | -0.0111 | -0.0136 | -0.00866 | 0.25 | 21 |
| lgb_stochastic_mp | repositioning_cost | 50,762 | 49,052 | 53,289 | 0.25 | 21 |
| lgb_stochastic_mp | utilization | 0.00991 | 0.00848 | 0.0107 | 0.25 | 21 |
| lgb_stochastic_mp | borough_disparity | -0.0576 | -0.0754 | -0.0479 | 0.25 | 21 |
| lgb_stochastic_mp | low_volume_service_rate | -0.0189 | -0.0366 | 0.00399 | 0.5 | 21 |
| lgb_stochastic_mp | min_service_violations | -0.0476 | -0.143 | 0 | 1 | 21 |
| lgb_stochastic_mp | capacity_violations | 0 | 0 | 0 | 1 | 21 |
| lgb_stochastic_mp | non_optimal_solves | 0 | 0 | 0 | 1 | 21 |
| lgb_stochastic_mp | forecast_mae | 5.31 | 1.99 | 8.61 | 0.25 | 21 |
| lgb_stochastic_mp | solve_seconds_mean | 14.2 | 12 | 15.6 | 0.25 | 21 |
| lgb_stochastic_mp | solve_seconds_max | 27.2 | 23.9 | 29.1 | 0.25 | 21 |
| median_4wk | total_cost | 54,130 | 25,005 | 93,915 | 0.000244 | 86 |
| median_4wk | unmet_rate | 0.00905 | 0.00385 | 0.0163 | 0.000244 | 86 |
| median_4wk | repositioning_cost | -764 | -3.88e+03 | 1.63e+03 | 0.651 | 86 |
| median_4wk | utilization | -0.00786 | -0.0135 | -0.00362 | 0.000244 | 86 |
| median_4wk | borough_disparity | 0.00237 | -0.00287 | 0.00869 | 0.447 | 86 |
| median_4wk | low_volume_service_rate | -0.0249 | -0.0302 | -0.0201 | 0.000244 | 86 |
| median_4wk | min_service_violations | 0 | 0 | 0 | 1 | 86 |
| median_4wk | capacity_violations | 0 | 0 | 0 | 1 | 86 |
| median_4wk | non_optimal_solves | 0 | 0 | 0 | 1 | 86 |
| median_4wk | forecast_mae | 7.03 | 3.69 | 11.4 | 0.000244 | 86 |
| median_4wk | solve_seconds_mean | 2.94e-05 | -0.00216 | 0.00274 | 0.983 | 86 |
| median_4wk | solve_seconds_max | -0.0004 | -0.00397 | 0.00295 | 0.83 | 86 |
| oracle_hindsight | total_cost | -101,301 | -113,340 | -92,479 | 0.000244 | 86 |
| oracle_hindsight | unmet_rate | -0.0164 | -0.0188 | -0.0146 | 0.000244 | 86 |
| oracle_hindsight | repositioning_cost | 3.39e+03 | 2.48e+03 | 4.23e+03 | 0.000977 | 86 |
| oracle_hindsight | utilization | 0.0155 | 0.0144 | 0.0169 | 0.000244 | 86 |
| oracle_hindsight | borough_disparity | 0.00569 | 0.00273 | 0.00839 | 0.00684 | 86 |
| oracle_hindsight | low_volume_service_rate | 0.088 | 0.0797 | 0.0967 | 0.000244 | 86 |
| oracle_hindsight | min_service_violations | -0.0233 | -0.0549 | 0 | 0.5 | 86 |
| oracle_hindsight | capacity_violations | 0 | 0 | 0 | 1 | 86 |
| oracle_hindsight | non_optimal_solves | 0 | 0 | 0 | 1 | 86 |
| oracle_hindsight | forecast_mae | -10.8 | -11.2 | -10.4 | 0.000244 | 86 |
| oracle_hindsight | solve_seconds_mean | 0.00379 | -0.00247 | 0.00959 | 0.258 | 86 |
| oracle_hindsight | solve_seconds_max | 0.0108 | -0.000896 | 0.0234 | 0.119 | 86 |
| oracle_hindsight_mp | total_cost | -135,756 | -155,448 | -121,990 | 0.000244 | 86 |
| oracle_hindsight_mp | unmet_rate | -0.023 | -0.027 | -0.0202 | 0.000244 | 86 |
| oracle_hindsight_mp | repositioning_cost | 11,274 | 9.52e+03 | 12,947 | 0.000244 | 86 |
| oracle_hindsight_mp | utilization | 0.0218 | 0.02 | 0.0241 | 0.000244 | 86 |
| oracle_hindsight_mp | borough_disparity | -0.0334 | -0.0425 | -0.0261 | 0.000244 | 86 |
| oracle_hindsight_mp | low_volume_service_rate | 0.0982 | 0.089 | 0.109 | 0.000244 | 86 |
| oracle_hindsight_mp | min_service_violations | -0.0116 | -0.037 | 0 | 1 | 86 |
| oracle_hindsight_mp | capacity_violations | 0 | 0 | 0 | 1 | 86 |
| oracle_hindsight_mp | non_optimal_solves | 0 | 0 | 0 | 1 | 86 |
| oracle_hindsight_mp | forecast_mae | -10.8 | -11.2 | -10.4 | 0.000244 | 86 |
| oracle_hindsight_mp | solve_seconds_mean | 1.52 | 1.25 | 1.86 | 0.000244 | 86 |
| oracle_hindsight_mp | solve_seconds_max | 2.99 | 2.47 | 3.67 | 0.000244 | 86 |
| seasonal_naive | total_cost | 83,867 | 52,270 | 121,259 | 0.000244 | 86 |
| seasonal_naive | unmet_rate | 0.0126 | 0.00699 | 0.0196 | 0.000244 | 86 |
| seasonal_naive | repositioning_cost | 5.16e+03 | 1.65e+03 | 7.92e+03 | 0.0142 | 86 |
| seasonal_naive | utilization | -0.0115 | -0.017 | -0.00675 | 0.000244 | 86 |
| seasonal_naive | borough_disparity | -0.00412 | -0.0136 | 0.00614 | 0.458 | 86 |
| seasonal_naive | low_volume_service_rate | -0.0289 | -0.0348 | -0.0228 | 0.000244 | 86 |
| seasonal_naive | min_service_violations | -0.0116 | -0.037 | 0 | 1 | 86 |
| seasonal_naive | capacity_violations | 0 | 0 | 0 | 1 | 86 |
| seasonal_naive | non_optimal_solves | 0 | 0 | 0 | 1 | 86 |
| seasonal_naive | forecast_mae | 10.5 | 6.76 | 15 | 0.000244 | 86 |
| seasonal_naive | solve_seconds_mean | 1.8e-05 | -0.00193 | 0.0026 | 0.988 | 86 |
| seasonal_naive | solve_seconds_max | -0.00344 | -0.00879 | 0.00171 | 0.248 | 86 |
| static_historical | total_cost | 161,911 | 152,713 | 172,759 | 0.000244 | 86 |
| static_historical | unmet_rate | 0.02 | 0.0179 | 0.0227 | 0.000244 | 86 |
| static_historical | repositioning_cost | 33,318 | 28,362 | 37,299 | 0.000244 | 86 |
| static_historical | utilization | -0.0191 | -0.0206 | -0.0177 | 0.000244 | 86 |
| static_historical | borough_disparity | -0.0365 | -0.0502 | -0.0215 | 0.00171 | 86 |
| static_historical | low_volume_service_rate | -0.0726 | -0.0819 | -0.0637 | 0.000244 | 86 |
| static_historical | min_service_violations | 60.2 | 55.3 | 64.6 | 0.000244 | 86 |
| static_historical | capacity_violations | 0 | 0 | 0 | 1 | 86 |
| static_historical | non_optimal_solves | 0 | 0 | 0 | 1 | 86 |
| static_historical | solve_seconds_mean | -0.00152 | -0.00454 | 0.00219 | 0.421 | 86 |
| static_historical | solve_seconds_max | 0.0431 | 0.0334 | 0.0541 | 0.000244 | 86 |

## By window, day type and demand tercile (total cost vs lgb_point)
| slice | value | policy | mean_total_cost | diff | ci_low | ci_high | days |
|---|---|---|---|---|---|---|---|
| window | fall_2025 | lgb_cvar | 2,099,127 | 13,711 | 13,603 | 13,818 | 14 |
| window | fall_2025 | lgb_point_mp | 2,052,476 | -32,939 | -35,993 | -29,886 | 14 |
| window | fall_2025 | lgb_robust_box | 2,138,612 | 53,196 | 52,547 | 53,846 | 14 |
| window | fall_2025 | lgb_robust_minimax | 2,145,792 | 60,377 | 57,995 | 62,758 | 14 |
| window | fall_2025 | lgb_stochastic | 2,078,980 | -6.44e+03 | -7.7e+03 | -5.17e+03 | 14 |
| window | fall_2025 | median_4wk | 2,101,079 | 15,663 | 15,480 | 15,847 | 14 |
| window | fall_2025 | oracle_hindsight | 1,991,669 | -93,746 | -93,756 | -93,737 | 14 |
| window | fall_2025 | oracle_hindsight_mp | 1,964,287 | -121,128 | -122,614 | -119,643 | 14 |
| window | fall_2025 | seasonal_naive | 2,123,652 | 38,237 | 34,354 | 42,120 | 14 |
| window | fall_2025 | static_historical | 2,248,430 | 163,014 | 158,210 | 167,818 | 14 |
| window | late_winter_2025 | lgb_cvar | 2,077,153 | 3.4e+03 | 2.08e+03 | 4.72e+03 | 14 |
| window | late_winter_2025 | lgb_point_mp | 2,037,019 | -36,733 | -38,917 | -34,550 | 14 |
| window | late_winter_2025 | lgb_robust_box | 2,131,121 | 57,369 | 53,337 | 61,400 | 14 |
| window | late_winter_2025 | lgb_robust_minimax | 2,126,097 | 52,345 | 51,062 | 53,628 | 14 |
| window | late_winter_2025 | lgb_stochastic | 2,061,990 | -11,762 | -12,623 | -10,902 | 14 |
| window | late_winter_2025 | median_4wk | 2,090,756 | 17,004 | 7.63e+03 | 26,377 | 14 |
| window | late_winter_2025 | oracle_hindsight | 1,977,791 | -95,961 | -98,599 | -93,324 | 14 |
| window | late_winter_2025 | oracle_hindsight_mp | 1,947,115 | -126,637 | -128,472 | -124,802 | 14 |
| window | late_winter_2025 | seasonal_naive | 2,118,982 | 45,230 | 33,199 | 57,260 | 14 |
| window | late_winter_2025 | static_historical | 2,231,927 | 158,175 | 149,234 | 167,115 | 14 |
| window | spring_2025 | lgb_cvar | 1,839,842 | 8e+03 | 5.49e+03 | 10,508 | 14 |
| window | spring_2025 | lgb_point_mp | 1,803,643 | -28,202 | -31,204 | -25,200 | 14 |
| window | spring_2025 | lgb_robust_box | 1,897,622 | 65,777 | 57,773 | 73,780 | 14 |
| window | spring_2025 | lgb_robust_minimax | 1,888,726 | 56,881 | 47,668 | 66,094 | 14 |
| window | spring_2025 | lgb_stochastic | 1,825,986 | -5.86e+03 | -6.17e+03 | -5.55e+03 | 14 |
| window | spring_2025 | median_4wk | 1,862,709 | 30,864 | 8.58e+03 | 53,150 | 14 |
| window | spring_2025 | oracle_hindsight | 1,740,476 | -91,369 | -99,098 | -83,640 | 14 |
| window | spring_2025 | oracle_hindsight_mp | 1,715,150 | -116,694 | -126,014 | -107,375 | 14 |
| window | spring_2025 | seasonal_naive | 1,891,160 | 59,315 | 40,600 | 78,030 | 14 |
| window | spring_2025 | static_historical | 1,990,485 | 158,640 | 156,416 | 160,864 | 14 |
| window | summer_2025 | lgb_cvar | 1,746,393 | 18,539 | 12,989 | 24,088 | 14 |
| window | summer_2025 | lgb_point_mp | 1,696,452 | -31,402 | -33,326 | -29,478 | 14 |
| window | summer_2025 | lgb_robust_box | 1,792,276 | 64,421 | 55,128 | 73,715 | 14 |
| window | summer_2025 | lgb_robust_minimax | 1,808,341 | 80,487 | 68,903 | 92,071 | 14 |
| window | summer_2025 | lgb_stochastic | 1,723,788 | -4.07e+03 | -5.61e+03 | -2.53e+03 | 14 |
| window | summer_2025 | lgb_stochastic_mp | 1,604,121 | -18,459 | -18,459 | -18,459 | 7 |
| window | summer_2025 | median_4wk | 1,752,068 | 24,214 | 16,635 | 31,792 | 14 |
| window | summer_2025 | oracle_hindsight | 1,638,678 | -89,176 | -97,365 | -80,988 | 14 |
| window | summer_2025 | oracle_hindsight_mp | 1,608,876 | -118,978 | -130,436 | -107,520 | 14 |
| window | summer_2025 | seasonal_naive | 1,796,625 | 68,771 | 31,044 | 106,498 | 14 |
| window | summer_2025 | static_historical | 1,874,992 | 147,138 | 145,151 | 149,126 | 14 |
| window | thanksgiving_2025 | lgb_cvar | 1,445,980 | 44,708 | 44,708 | 44,708 | 7 |
| window | thanksgiving_2025 | lgb_point_mp | 1,364,367 | -36,905 | -36,905 | -36,905 | 7 |
| window | thanksgiving_2025 | lgb_robust_box | 1,482,986 | 81,714 | 81,714 | 81,714 | 7 |
| window | thanksgiving_2025 | lgb_robust_minimax | 1,527,178 | 125,905 | 125,905 | 125,905 | 7 |
| window | thanksgiving_2025 | lgb_stochastic | 1,410,857 | 9.59e+03 | 9.59e+03 | 9.59e+03 | 7 |
| window | thanksgiving_2025 | median_4wk | 1,547,647 | 146,375 | 146,375 | 146,375 | 7 |
| window | thanksgiving_2025 | oracle_hindsight | 1,283,497 | -117,775 | -117,775 | -117,775 | 7 |
| window | thanksgiving_2025 | oracle_hindsight_mp | 1,246,709 | -154,563 | -154,563 | -154,563 | 7 |
| window | thanksgiving_2025 | seasonal_naive | 1,566,700 | 165,428 | 165,428 | 165,428 | 7 |
| window | thanksgiving_2025 | static_historical | 1,604,137 | 202,864 | 202,864 | 202,864 | 7 |
| window | winter_2025 | lgb_cvar | 1,959,320 | 42,117 | 38,330 | 45,905 | 14 |
| window | winter_2025 | lgb_point_mp | 1,879,159 | -38,043 | -40,143 | -35,943 | 14 |
| window | winter_2025 | lgb_robust_box | 1,996,641 | 79,439 | 72,599 | 86,278 | 14 |
| window | winter_2025 | lgb_robust_minimax | 2,058,298 | 141,096 | 139,510 | 142,682 | 14 |
| window | winter_2025 | lgb_stochastic | 1,927,013 | 9.81e+03 | 9.33e+03 | 10,289 | 14 |
| window | winter_2025 | lgb_stochastic_mp | 1,873,465 | -2.64e+03 | -2.64e+03 | -2.64e+03 | 7 |
| window | winter_2025 | median_4wk | 1,956,765 | 39,563 | 38,907 | 40,219 | 14 |
| window | winter_2025 | oracle_hindsight | 1,822,235 | -94,967 | -102,986 | -86,948 | 14 |
| window | winter_2025 | oracle_hindsight_mp | 1,789,591 | -127,611 | -136,700 | -118,522 | 14 |
| window | winter_2025 | seasonal_naive | 2,008,051 | 90,848 | 33,707 | 147,989 | 14 |
| window | winter_2025 | static_historical | 2,061,431 | 144,229 | 141,943 | 146,514 | 14 |
| window | year_end_2025 | lgb_cvar | 990,995 | 50,798 | 42,911 | 53,051 | 9 |
| window | year_end_2025 | lgb_point_mp | 875,300 | -64,897 | -70,564 | -63,277 | 9 |
| window | year_end_2025 | lgb_robust_box | 1,027,844 | 87,648 | 78,086 | 90,380 | 9 |
| window | year_end_2025 | lgb_robust_minimax | 1,080,249 | 140,052 | 135,655 | 155,440 | 9 |
| window | year_end_2025 | lgb_stochastic | 959,370 | 19,174 | 18,695 | 20,850 | 9 |
| window | year_end_2025 | lgb_stochastic_mp | 924,147 | -29,620 | -29,620 | -29,620 | 7 |
| window | year_end_2025 | median_4wk | 1,145,553 | 205,356 | 144,299 | 222,801 | 9 |
| window | year_end_2025 | oracle_hindsight | 787,487 | -152,710 | -153,819 | -148,829 | 9 |
| window | year_end_2025 | oracle_hindsight_mp | 713,707 | -226,490 | -246,670 | -220,725 | 9 |
| window | year_end_2025 | seasonal_naive | 1,142,526 | 202,329 | 106,780 | 229,629 | 9 |
| window | year_end_2025 | static_historical | 1,129,930 | 189,733 | 175,261 | 193,868 | 9 |
| day_type | holiday | lgb_cvar | 1,498,089 | 38,856 | 17,063 | 60,178 | 13 |
| day_type | holiday | lgb_point_mp | 1,401,748 | -57,486 | -78,227 | -40,725 | 13 |
| day_type | holiday | lgb_robust_box | 1,530,993 | 71,760 | 52,886 | 85,331 | 13 |
| day_type | holiday | lgb_robust_minimax | 1,561,762 | 102,529 | 53,652 | 136,600 | 13 |
| day_type | holiday | lgb_stochastic | 1,476,144 | 16,910 | 1.63e+03 | 33,187 | 13 |
| day_type | holiday | lgb_stochastic_mp | 898,353 | -60,739 | -60,739 | -60,739 | 3 |
| day_type | holiday | median_4wk | 1,596,325 | 137,091 | 33,341 | 213,609 | 13 |
| day_type | holiday | oracle_hindsight | 1,328,421 | -130,813 | -147,206 | -116,511 | 13 |
| day_type | holiday | oracle_hindsight_mp | 1,270,861 | -188,373 | -233,827 | -155,250 | 13 |
| day_type | holiday | seasonal_naive | 1,613,471 | 154,238 | 53,673 | 228,950 | 13 |
| day_type | holiday | static_historical | 1,615,530 | 156,296 | 112,194 | 180,586 | 13 |
| day_type | weekday | lgb_cvar | 1,786,036 | 18,433 | 8.93e+03 | 29,198 | 52 |
| day_type | weekday | lgb_point_mp | 1,737,519 | -30,083 | -35,646 | -25,951 | 52 |
| day_type | weekday | lgb_robust_box | 1,840,183 | 72,581 | 64,060 | 81,697 | 52 |
| day_type | weekday | lgb_robust_minimax | 1,865,006 | 97,404 | 71,287 | 127,107 | 52 |
| day_type | weekday | lgb_stochastic | 1,760,254 | -7.35e+03 | -12,079 | -1.97e+03 | 52 |
| day_type | weekday | lgb_stochastic_mp | 1,554,696 | -14,615 | -28,221 | -4.8e+03 | 12 |
| day_type | weekday | median_4wk | 1,802,729 | 35,127 | 18,948 | 55,180 | 52 |
| day_type | weekday | oracle_hindsight | 1,673,936 | -93,666 | -104,306 | -85,495 | 52 |
| day_type | weekday | oracle_hindsight_mp | 1,647,687 | -119,916 | -138,137 | -106,663 | 52 |
| day_type | weekday | seasonal_naive | 1,835,882 | 68,280 | 41,924 | 98,576 | 52 |
| day_type | weekday | static_historical | 1,935,906 | 168,304 | 159,834 | 178,251 | 52 |
| day_type | weekend | lgb_cvar | 2,037,976 | 24,152 | 15,875 | 34,810 | 21 |
| day_type | weekend | lgb_point_mp | 1,972,240 | -41,583 | -47,237 | -35,087 | 21 |
| day_type | weekend | lgb_robust_box | 2,067,947 | 54,123 | 49,019 | 59,289 | 21 |
| day_type | weekend | lgb_robust_minimax | 2,071,944 | 58,120 | 41,117 | 79,741 | 21 |
| day_type | weekend | lgb_stochastic | 2,020,754 | 6.93e+03 | 1.74e+03 | 12,568 | 21 |
| day_type | weekend | lgb_stochastic_mp | 1,576,787 | 425 | -17,129 | 15,662 | 6 |
| day_type | weekend | median_4wk | 2,063,650 | 49,826 | 20,876 | 91,682 | 21 |
| day_type | weekend | oracle_hindsight | 1,911,885 | -101,939 | -111,521 | -93,321 | 21 |
| day_type | weekend | oracle_hindsight_mp | 1,871,415 | -142,409 | -150,208 | -135,248 | 21 |
| day_type | weekend | seasonal_naive | 2,092,724 | 78,901 | 50,544 | 111,877 | 21 |
| day_type | weekend | static_historical | 2,163,383 | 149,560 | 135,345 | 162,913 | 21 |
| demand_regime | high | lgb_cvar | 2,491,838 | 13,119 | 7.07e+03 | 20,842 | 29 |
| demand_regime | high | lgb_point_mp | 2,445,882 | -32,837 | -36,525 | -28,937 | 29 |
| demand_regime | high | lgb_robust_box | 2,532,028 | 53,309 | 47,682 | 60,971 | 29 |
| demand_regime | high | lgb_robust_minimax | 2,543,054 | 64,335 | 49,982 | 83,440 | 29 |
| demand_regime | high | lgb_stochastic | 2,475,523 | -3.2e+03 | -6.89e+03 | 1.6e+03 | 29 |
| demand_regime | high | lgb_stochastic_mp | 2,316,201 | -3.97e+03 | -7.52e+03 | -1.59e+03 | 5 |
| demand_regime | high | median_4wk | 2,492,119 | 13,401 | 10,437 | 16,242 | 29 |
| demand_regime | high | oracle_hindsight | 2,400,661 | -78,058 | -82,649 | -72,938 | 29 |
| demand_regime | high | oracle_hindsight_mp | 2,372,772 | -105,947 | -113,080 | -97,763 | 29 |
| demand_regime | high | seasonal_naive | 2,527,214 | 48,496 | 30,227 | 84,068 | 29 |
| demand_regime | high | static_historical | 2,635,213 | 156,494 | 150,189 | 162,631 | 29 |
| demand_regime | low | lgb_cvar | 1,234,010 | 32,406 | 20,046 | 43,375 | 29 |
| demand_regime | low | lgb_point_mp | 1,160,089 | -41,514 | -51,533 | -32,440 | 29 |
| demand_regime | low | lgb_robust_box | 1,280,606 | 79,003 | 70,843 | 87,139 | 29 |
| demand_regime | low | lgb_robust_minimax | 1,320,600 | 118,997 | 90,691 | 148,355 | 29 |
| demand_regime | low | lgb_stochastic | 1,204,721 | 3.12e+03 | -4.61e+03 | 10,107 | 29 |
| demand_regime | low | lgb_stochastic_mp | 1,019,243 | -24,729 | -28,659 | -11,526 | 10 |
| demand_regime | low | median_4wk | 1,286,683 | 85,080 | 37,770 | 138,465 | 29 |
| demand_regime | low | oracle_hindsight | 1,078,928 | -122,675 | -136,171 | -108,585 | 29 |
| demand_regime | low | oracle_hindsight_mp | 1,036,245 | -165,359 | -190,436 | -140,193 | 29 |
| demand_regime | low | seasonal_naive | 1,307,092 | 105,488 | 56,923 | 155,343 | 29 |
| demand_regime | low | static_historical | 1,371,367 | 169,764 | 158,953 | 179,368 | 29 |
| demand_regime | mid | lgb_cvar | 1,682,033 | 23,237 | 10,555 | 35,413 | 28 |
| demand_regime | mid | lgb_point_mp | 1,622,057 | -36,740 | -42,969 | -31,162 | 28 |
| demand_regime | mid | lgb_robust_box | 1,730,461 | 71,664 | 61,978 | 82,887 | 28 |
| demand_regime | mid | lgb_robust_minimax | 1,741,003 | 82,206 | 60,497 | 103,215 | 28 |
| demand_regime | mid | lgb_stochastic | 1,658,280 | -516 | -8.21e+03 | 7.29e+03 | 28 |
| demand_regime | mid | lgb_stochastic_mp | 1,506,450 | -14,653 | -34,537 | 4.67e+03 | 6 |
| demand_regime | mid | median_4wk | 1,723,054 | 64,257 | 23,087 | 104,621 | 28 |
| demand_regime | mid | oracle_hindsight | 1,555,559 | -103,237 | -113,022 | -94,012 | 28 |
| demand_regime | mid | oracle_hindsight_mp | 1,522,825 | -135,971 | -152,347 | -122,507 | 28 |
| demand_regime | mid | seasonal_naive | 1,756,905 | 98,108 | 49,514 | 145,556 | 28 |
| demand_regime | mid | static_historical | 1,818,186 | 159,389 | 139,073 | 178,935 | 28 |

## Demand shocks unknown to the policies (first 7 days of 3 windows)
| experiment | policy | diff | ci_low | ci_high | days |
|---|---|---|---|---|---|
| shock=airports_up | lgb_cvar | 36,106 | 19,951 | 47,620 | 21 |
| shock=airports_up | lgb_point_mp | -42,488 | -66,028 | -28,137 | 21 |
| shock=airports_up | lgb_robust_box | 67,438 | 59,508 | 75,894 | 21 |
| shock=airports_up | lgb_stochastic | 2.64e+03 | -6.39e+03 | 13,352 | 21 |
| shock=airports_up | median_4wk | 95,280 | 31,194 | 217,136 | 21 |
| shock=airports_up | oracle_hindsight | -115,154 | -146,145 | -98,012 | 21 |
| shock=airports_up | static_historical | 159,067 | 145,369 | 183,796 | 21 |
| shock=city_down | lgb_cvar | 32,270 | 12,852 | 48,075 | 21 |
| shock=city_down | lgb_point_mp | -39,323 | -43,544 | -31,722 | 21 |
| shock=city_down | lgb_robust_box | 120,682 | 114,331 | 128,599 | 21 |
| shock=city_down | lgb_stochastic | -7.81e+03 | -21,253 | 8.08e+03 | 21 |
| shock=city_down | median_4wk | 81,571 | 11,147 | 191,601 | 21 |
| shock=city_down | oracle_hindsight | -186,483 | -202,479 | -159,441 | 21 |
| shock=city_down | static_historical | 82,251 | 55,012 | 124,915 | 21 |
| shock=city_up | lgb_cvar | 17,795 | 4.91e+03 | 26,512 | 21 |
| shock=city_up | lgb_point_mp | -58,404 | -91,304 | -39,560 | 21 |
| shock=city_up | lgb_robust_box | -22,406 | -33,788 | -9.62e+03 | 21 |
| shock=city_up | lgb_stochastic | -2.45e+03 | -5.02e+03 | 2.45e+03 | 21 |
| shock=city_up | median_4wk | 47,927 | 2.55e+03 | 119,402 | 21 |
| shock=city_up | oracle_hindsight | -136,170 | -197,175 | -104,494 | 21 |
| shock=city_up | static_historical | 118,478 | 110,797 | 128,870 | 21 |
| shock=manhattan_up | lgb_cvar | 34,542 | 17,107 | 44,726 | 21 |
| shock=manhattan_up | lgb_point_mp | -41,294 | -47,917 | -31,761 | 21 |
| shock=manhattan_up | lgb_robust_box | 53,878 | 45,210 | 63,572 | 21 |
| shock=manhattan_up | lgb_stochastic | 4.9e+03 | -2.97e+03 | 11,916 | 21 |
| shock=manhattan_up | median_4wk | 65,042 | 20,500 | 137,869 | 21 |
| shock=manhattan_up | oracle_hindsight | -119,711 | -163,441 | -96,625 | 21 |
| shock=manhattan_up | static_historical | 132,004 | 122,782 | 142,078 | 21 |

## Sensitivity (means on the stress days)
| experiment | policy | total_cost | unmet_rate | repositioning_cost | low_volume_service_rate | solve_seconds_mean |
|---|---|---|---|---|---|---|
| H=2 | lgb_point_mp | 1,446,134 | 0.205 | 120,016 | 0.747 | 0.288 |
| H=2 | oracle_hindsight_mp | 1,327,783 | 0.185 | 122,392 | 0.843 | 0.293 |
| H=6 | lgb_point_mp | 1,428,996 | 0.203 | 117,805 | 0.762 | 6.51 |
| H=6 | oracle_hindsight_mp | 1,311,757 | 0.183 | 119,301 | 0.856 | 6.36 |
| S=10 | lgb_cvar | 1,536,035 | 0.219 | 125,678 | 0.693 | 0.152 |
| S=10 | lgb_stochastic | 1,495,583 | 0.216 | 104,078 | 0.689 | 0.0796 |
| S=60 | lgb_cvar | 1,523,538 | 0.218 | 119,459 | 0.688 | 1.06 |
| S=60 | lgb_stochastic | 1,490,661 | 0.216 | 100,958 | 0.691 | 0.434 |
| cost=0.1 | lgb_cvar | 1,371,170 | 0.206 | 38,758 | 0.675 | 0.516 |
| cost=0.1 | lgb_point | 1,371,248 | 0.208 | 25,056 | 0.732 | 0.0561 |
| cost=0.1 | lgb_point_mp | 1,339,094 | 0.203 | 25,056 | 0.753 | 1.19 |
| cost=0.1 | lgb_robust_box | 1,476,847 | 0.226 | 21,865 | 0.818 | 0.0575 |
| cost=0.1 | lgb_stochastic | 1,346,547 | 0.203 | 34,203 | 0.675 | 0.234 |
| cost=0.1 | median_4wk | 1,490,335 | 0.229 | 23,568 | 0.703 | 0.0573 |
| cost=0.1 | oracle_hindsight | 1,239,118 | 0.186 | 26,657 | 0.836 | 0.0569 |
| cost=0.1 | static_historical | 1,543,350 | 0.236 | 27,458 | 0.66 | 0.0501 |
| cost=2.0 | lgb_cvar | 2,228,650 | 0.339 | 72,203 | 0.686 | 0.271 |
| cost=2.0 | lgb_point | 2,209,788 | 0.331 | 102,547 | 0.696 | 0.0375 |
| cost=2.0 | lgb_point_mp | 1,733,622 | 0.218 | 330,137 | 0.759 | 0.484 |
| cost=2.0 | lgb_robust_box | 2,209,361 | 0.332 | 98,834 | 0.749 | 0.0381 |
| cost=2.0 | lgb_stochastic | 2,233,763 | 0.341 | 66,152 | 0.688 | 0.107 |
| cost=2.0 | median_4wk | 2,225,927 | 0.335 | 97,935 | 0.678 | 0.0371 |
| cost=2.0 | oracle_hindsight | 2,173,991 | 0.324 | 108,201 | 0.754 | 0.0372 |
| cost=2.0 | static_historical | 2,176,809 | 0.321 | 134,048 | 0.635 | 0.0464 |
| fleet_mult=0.75 | lgb_cvar | 2,417,900 | 0.368 | 74,994 | 0.609 | 0.424 |
| fleet_mult=0.75 | lgb_point | 2,398,252 | 0.367 | 63,859 | 0.656 | 0.0549 |
| fleet_mult=0.75 | lgb_point_mp | 2,383,402 | 0.363 | 72,369 | 0.668 | 1.15 |
| fleet_mult=0.75 | lgb_robust_box | 2,451,295 | 0.376 | 60,610 | 0.711 | 0.0578 |
| fleet_mult=0.75 | lgb_stochastic | 2,398,676 | 0.367 | 64,491 | 0.603 | 0.183 |
| fleet_mult=0.75 | median_4wk | 2,468,821 | 0.38 | 60,943 | 0.633 | 0.0564 |
| fleet_mult=0.75 | oracle_hindsight | 2,335,095 | 0.356 | 67,599 | 0.718 | 0.0555 |
| fleet_mult=0.75 | static_historical | 2,524,126 | 0.381 | 105,052 | 0.539 | 0.0518 |
| fleet_mult=1.25 | lgb_cvar | 938,056 | 0.119 | 161,924 | 0.78 | 0.359 |
| fleet_mult=1.25 | lgb_point | 881,366 | 0.113 | 144,982 | 0.803 | 0.0446 |
| fleet_mult=1.25 | lgb_point_mp | 803,890 | 0.096 | 170,952 | 0.84 | 0.554 |
| fleet_mult=1.25 | lgb_robust_box | 924,592 | 0.12 | 140,783 | 0.884 | 0.0495 |
| fleet_mult=1.25 | lgb_stochastic | 912,335 | 0.12 | 131,655 | 0.789 | 0.141 |
| fleet_mult=1.25 | median_4wk | 967,096 | 0.127 | 144,121 | 0.777 | 0.0472 |
| fleet_mult=1.25 | oracle_hindsight | 723,030 | 0.0855 | 153,795 | 0.931 | 0.0446 |
| fleet_mult=1.25 | static_historical | 1,059,049 | 0.14 | 154,305 | 0.758 | 0.0496 |
| pareto_lam=0.0 | lgb_cvar | 1,492,651 | 0.216 | 101,759 | 0.69 | 0.328 |
| pareto_lam=0.5 | lgb_cvar | 1,510,797 | 0.217 | 112,439 | 0.687 | 0.464 |
| pareto_lam=2.0 | lgb_cvar | 1,540,519 | 0.219 | 128,102 | 0.688 | 0.486 |
| pareto_lam=4.0 | lgb_cvar | 1,553,053 | 0.22 | 133,907 | 0.687 | 0.479 |
| pareto_rho=0.25 | lgb_point | 1,484,041 | 0.214 | 105,855 | 0.717 | 0.0575 |
| pareto_rho=0.25 | lgb_stochastic | 1,492,541 | 0.216 | 101,733 | 0.666 | 0.188 |
| pareto_w=0.1 | lgb_point | 1,471,471 | 0.208 | 125,279 | 0.732 | 0.0699 |
| pareto_w=0.1 | lgb_point_mp | 1,439,318 | 0.203 | 125,280 | 0.753 | 1.46 |
| pareto_w=0.1 | lgb_stochastic | 1,483,359 | 0.203 | 171,015 | 0.675 | 0.286 |
| pareto_w=0.1 | median_4wk | 1,584,605 | 0.229 | 117,838 | 0.703 | 0.0712 |
| pareto_w=0.25 | lgb_point | 1,468,494 | 0.209 | 119,778 | 0.734 | 0.0681 |
| pareto_w=0.25 | lgb_point_mp | 1,439,430 | 0.204 | 121,311 | 0.755 | 1.27 |
| pareto_w=0.25 | lgb_stochastic | 1,465,126 | 0.206 | 133,288 | 0.68 | 0.24 |
| pareto_w=0.25 | median_4wk | 1,580,302 | 0.23 | 111,630 | 0.704 | 0.0696 |
| pareto_w=1.0 | lgb_point | 1,635,820 | 0.243 | 75,403 | 0.723 | 0.0511 |
| pareto_w=1.0 | lgb_point_mp | 1,439,680 | 0.206 | 107,742 | 0.755 | 0.772 |
| pareto_w=1.0 | lgb_stochastic | 1,690,039 | 0.254 | 62,767 | 0.697 | 0.161 |
| pareto_w=1.0 | median_4wk | 1,699,680 | 0.254 | 72,385 | 0.697 | 0.0515 |
| pareto_w=2.0 | lgb_point | 2,132,878 | 0.331 | 25,637 | 0.696 | 0.0451 |
| pareto_w=2.0 | lgb_point_mp | 1,486,019 | 0.218 | 82,534 | 0.759 | 0.569 |
| pareto_w=2.0 | lgb_stochastic | 2,184,149 | 0.341 | 16,538 | 0.688 | 0.125 |
| pareto_w=2.0 | median_4wk | 2,152,476 | 0.335 | 24,484 | 0.678 | 0.0455 |
| pareto_w=4.0 | lgb_point | 2,398,403 | 0.378 | 283 | 0.74 | 0.0406 |
| pareto_w=4.0 | lgb_point_mp | 1,812,628 | 0.279 | 35,358 | 0.753 | 0.409 |
| pareto_w=4.0 | lgb_stochastic | 2,399,794 | 0.379 | 211 | 0.729 | 0.116 |
| pareto_w=4.0 | median_4wk | 2,398,589 | 0.378 | 291 | 0.736 | 0.0404 |
| rho=0.0 | lgb_cvar | 1,525,058 | 0.218 | 120,266 | 0.653 | 0.422 |
| rho=0.0 | lgb_point | 1,484,056 | 0.214 | 105,847 | 0.715 | 0.053 |
| rho=0.0 | lgb_point_mp | 1,438,429 | 0.204 | 116,914 | 0.735 | 0.92 |
| rho=0.0 | lgb_robust_box | 1,567,469 | 0.229 | 94,358 | 0.786 | 0.0561 |
| rho=0.0 | lgb_stochastic | 1,492,520 | 0.216 | 101,732 | 0.661 | 0.177 |
| rho=0.0 | median_4wk | 1,582,317 | 0.232 | 98,907 | 0.684 | 0.0536 |
| rho=0.0 | oracle_hindsight | 1,365,608 | 0.193 | 110,930 | 0.811 | 0.0527 |
| rho=0.0 | static_historical | 1,645,797 | 0.236 | 130,550 | 0.664 | 0.0513 |
| rho=0.8 | lgb_cvar | 1,525,741 | 0.218 | 120,367 | 0.768 | 0.404 |
| rho=0.8 | lgb_point | 1,484,794 | 0.214 | 106,027 | 0.791 | 0.0525 |
| rho=0.8 | lgb_point_mp | 1,439,123 | 0.204 | 116,975 | 0.805 | 0.939 |
| rho=0.8 | lgb_robust_box | 1,568,205 | 0.229 | 94,578 | 0.864 | 0.0541 |
| rho=0.8 | lgb_stochastic | 1,493,295 | 0.216 | 101,850 | 0.769 | 0.17 |
| rho=0.8 | median_4wk | 1,583,008 | 0.232 | 99,117 | 0.761 | 0.0525 |
| rho=0.8 | oracle_hindsight | 1,367,365 | 0.194 | 111,027 | 0.889 | 0.0542 |
| rho=0.8 | static_historical | 1,645,797 | 0.236 | 130,550 | 0.664 | 0.0513 |
| shock=airports_up | lgb_cvar | 1,610,553 | 0.229 | 116,590 | 0.686 | 0.411 |
| shock=airports_up | lgb_point | 1,574,447 | 0.225 | 102,076 | 0.733 | 0.0511 |
| shock=airports_up | lgb_point_mp | 1,531,959 | 0.216 | 114,245 | 0.754 | 0.915 |
| shock=airports_up | lgb_robust_box | 1,641,885 | 0.238 | 90,117 | 0.805 | 0.0543 |
| shock=airports_up | lgb_stochastic | 1,577,086 | 0.226 | 97,679 | 0.687 | 0.173 |
| shock=airports_up | median_4wk | 1,669,727 | 0.243 | 95,028 | 0.704 | 0.054 |
| shock=airports_up | oracle_hindsight | 1,459,293 | 0.206 | 106,082 | 0.823 | 0.0512 |
| shock=airports_up | static_historical | 1,733,514 | 0.247 | 126,885 | 0.664 | 0.0521 |
| shock=city_down | lgb_cvar | 797,258 | 0.13 | 120,420 | 0.784 | 0.48 |
| shock=city_down | lgb_point | 764,989 | 0.126 | 104,979 | 0.835 | 0.0597 |
| shock=city_down | lgb_point_mp | 725,665 | 0.116 | 114,917 | 0.851 | 1.07 |
| shock=city_down | lgb_robust_box | 885,670 | 0.153 | 91,977 | 0.884 | 0.0645 |
| shock=city_down | lgb_stochastic | 757,174 | 0.126 | 101,029 | 0.788 | 0.198 |
| shock=city_down | median_4wk | 846,559 | 0.146 | 97,177 | 0.8 | 0.0625 |
| shock=city_down | oracle_hindsight | 578,505 | 0.0856 | 123,055 | 0.937 | 0.0556 |
| shock=city_down | static_historical | 847,239 | 0.14 | 123,444 | 0.758 | 0.0632 |
| shock=city_up | lgb_cvar | 2,540,113 | 0.316 | 118,240 | 0.606 | 0.662 |
| shock=city_up | lgb_point | 2,522,318 | 0.316 | 104,566 | 0.646 | 0.0844 |
| shock=city_up | lgb_point_mp | 2,463,914 | 0.305 | 119,732 | 0.668 | 1.49 |
| shock=city_up | lgb_robust_box | 2,499,912 | 0.314 | 94,650 | 0.727 | 0.0909 |
| shock=city_up | lgb_stochastic | 2,519,867 | 0.316 | 100,565 | 0.608 | 0.281 |
| shock=city_up | median_4wk | 2,570,245 | 0.323 | 99,818 | 0.621 | 0.0868 |
| shock=city_up | oracle_hindsight | 2,386,148 | 0.298 | 95,867 | 0.738 | 0.0883 |
| shock=city_up | static_historical | 2,640,796 | 0.327 | 136,482 | 0.584 | 0.0843 |
| shock=manhattan_up | lgb_cvar | 2,092,756 | 0.278 | 119,968 | 0.66 | 0.495 |
| shock=manhattan_up | lgb_point | 2,058,214 | 0.275 | 106,249 | 0.703 | 0.0638 |
| shock=manhattan_up | lgb_point_mp | 2,016,920 | 0.267 | 118,492 | 0.722 | 1.14 |
| shock=manhattan_up | lgb_robust_box | 2,112,092 | 0.284 | 96,870 | 0.78 | 0.0651 |
| shock=manhattan_up | lgb_stochastic | 2,063,118 | 0.276 | 102,327 | 0.663 | 0.209 |
| shock=manhattan_up | median_4wk | 2,123,256 | 0.286 | 101,881 | 0.675 | 0.0644 |
| shock=manhattan_up | oracle_hindsight | 1,938,503 | 0.256 | 109,749 | 0.803 | 0.0653 |
| shock=manhattan_up | static_historical | 2,190,218 | 0.29 | 135,690 | 0.636 | 0.0651 |

## Pareto frontiers
![pareto](pareto_repositioning.png)

| frontier | policy | value | unmet_rate | repositioning_cost | low_volume_unserved | hourly_unmet_mean | hourly_unmet_p95 | nondominated |
|---|---|---|---|---|---|---|---|---|
| plan_cost | lgb_point | 0.1 | 0.208 | 125,279 | 0.268 | 5.61e+03 | 18,127 | True |
| plan_cost | lgb_point | 0.25 | 0.209 | 119,778 | 0.266 | 5.62e+03 | 18,127 | True |
| plan_cost | lgb_point | 0.5 | 0.214 | 105,901 | 0.266 | 5.74e+03 | 18,108 | True |
| plan_cost | lgb_point | 1 | 0.243 | 75,403 | 0.277 | 6.5e+03 | 17,997 | True |
| plan_cost | lgb_point | 2 | 0.331 | 25,637 | 0.304 | 8.78e+03 | 21,984 | True |
| plan_cost | lgb_point | 4 | 0.378 | 283 | 0.26 | 9.99e+03 | 23,091 | True |
| plan_cost | lgb_point_mp | 0.1 | 0.203 | 125,280 | 0.247 | 5.48e+03 | 18,053 | True |
| plan_cost | lgb_point_mp | 0.25 | 0.204 | 121,311 | 0.245 | 5.49e+03 | 18,067 | True |
| plan_cost | lgb_point_mp | 0.5 | 0.204 | 116,867 | 0.245 | 5.51e+03 | 18,077 | True |
| plan_cost | lgb_point_mp | 1 | 0.206 | 107,742 | 0.245 | 5.55e+03 | 18,027 | True |
| plan_cost | lgb_point_mp | 2 | 0.218 | 82,534 | 0.241 | 5.85e+03 | 17,952 | True |
| plan_cost | lgb_point_mp | 4 | 0.279 | 35,358 | 0.247 | 7.41e+03 | 18,461 | True |
| plan_cost | lgb_stochastic | 0.1 | 0.203 | 171,015 | 0.325 | 5.47e+03 | 18,062 | True |
| plan_cost | lgb_stochastic | 0.25 | 0.206 | 133,288 | 0.32 | 5.55e+03 | 18,021 | True |
| plan_cost | lgb_stochastic | 0.5 | 0.216 | 101,759 | 0.31 | 5.8e+03 | 17,976 | True |
| plan_cost | lgb_stochastic | 1 | 0.254 | 62,767 | 0.303 | 6.78e+03 | 18,108 | True |
| plan_cost | lgb_stochastic | 2 | 0.341 | 16,538 | 0.312 | 9.03e+03 | 22,206 | True |
| plan_cost | lgb_stochastic | 4 | 0.379 | 211 | 0.271 | 1e+04 | 23,098 | True |
| plan_cost | median_4wk | 0.1 | 0.229 | 117,838 | 0.297 | 6.11e+03 | 18,096 | True |
| plan_cost | median_4wk | 0.25 | 0.23 | 111,630 | 0.296 | 6.12e+03 | 18,096 | True |
| plan_cost | median_4wk | 0.5 | 0.232 | 98,961 | 0.295 | 6.18e+03 | 18,090 | True |
| plan_cost | median_4wk | 1 | 0.254 | 72,385 | 0.303 | 6.78e+03 | 18,118 | True |
| plan_cost | median_4wk | 2 | 0.335 | 24,484 | 0.322 | 8.87e+03 | 21,974 | True |
| plan_cost | median_4wk | 4 | 0.378 | 291 | 0.264 | 9.99e+03 | 23,089 | True |
| lam | lgb_cvar | 0 | 0.216 | 101,759 | 0.31 | 5.8e+03 | 17,976 | True |
| lam | lgb_cvar | 0.5 | 0.217 | 112,439 | 0.313 | 5.83e+03 | 18,033 | False |
| lam | lgb_cvar | 1 | 0.218 | 120,282 | 0.312 | 5.85e+03 | 18,106 | False |
| lam | lgb_cvar | 2 | 0.219 | 128,102 | 0.312 | 5.89e+03 | 18,169 | False |
| lam | lgb_cvar | 4 | 0.22 | 133,907 | 0.313 | 5.91e+03 | 18,172 | False |
| rho | lgb_cvar | 0 | 0.218 | 120,266 | 0.347 | 5.85e+03 | 18,106 | True |
| rho | lgb_cvar | 0.5 | 0.218 | 120,282 | 0.312 | 5.85e+03 | 18,106 | True |
| rho | lgb_cvar | 0.8 | 0.218 | 120,367 | 0.232 | 5.86e+03 | 18,107 | True |
| rho | lgb_point | 0 | 0.214 | 105,847 | 0.285 | 5.74e+03 | 18,108 | False |
| rho | lgb_point | 0.25 | 0.214 | 105,855 | 0.283 | 5.74e+03 | 18,108 | True |
| rho | lgb_point | 0.5 | 0.214 | 105,901 | 0.266 | 5.74e+03 | 18,108 | True |
| rho | lgb_point | 0.8 | 0.214 | 106,027 | 0.209 | 5.74e+03 | 18,114 | True |
| rho | lgb_point_mp | 0 | 0.204 | 116,914 | 0.265 | 5.51e+03 | 18,077 | True |
| rho | lgb_point_mp | 0.5 | 0.204 | 116,867 | 0.245 | 5.51e+03 | 18,077 | True |
| rho | lgb_point_mp | 0.8 | 0.204 | 116,975 | 0.195 | 5.51e+03 | 18,079 | True |
| rho | lgb_robust_box | 0 | 0.229 | 94,358 | 0.214 | 6.14e+03 | 18,296 | True |
| rho | lgb_robust_box | 0.5 | 0.229 | 94,426 | 0.193 | 6.14e+03 | 18,299 | True |
| rho | lgb_robust_box | 0.8 | 0.229 | 94,578 | 0.136 | 6.14e+03 | 18,306 | True |
| rho | lgb_stochastic | 0 | 0.216 | 101,732 | 0.339 | 5.79e+03 | 17,976 | True |
| rho | lgb_stochastic | 0.25 | 0.216 | 101,733 | 0.334 | 5.8e+03 | 17,976 | True |
| rho | lgb_stochastic | 0.5 | 0.216 | 101,759 | 0.31 | 5.8e+03 | 17,976 | True |
| rho | lgb_stochastic | 0.8 | 0.216 | 101,850 | 0.231 | 5.8e+03 | 17,979 | True |
| rho | median_4wk | 0 | 0.232 | 98,907 | 0.316 | 6.18e+03 | 18,090 | True |
| rho | median_4wk | 0.5 | 0.232 | 98,961 | 0.295 | 6.18e+03 | 18,090 | True |
| rho | median_4wk | 0.8 | 0.232 | 99,117 | 0.239 | 6.18e+03 | 18,093 | True |
| rho | oracle_hindsight | 0 | 0.193 | 110,930 | 0.189 | 5.23e+03 | 17,978 | True |
| rho | oracle_hindsight | 0.5 | 0.193 | 110,945 | 0.167 | 5.23e+03 | 17,981 | True |
| rho | oracle_hindsight | 0.8 | 0.194 | 111,027 | 0.111 | 5.23e+03 | 17,991 | True |
| rho | static_historical | 0 | 0.236 | 130,550 | 0.336 | 6.31e+03 | 18,518 | True |
| rho | static_historical | 0.5 | 0.236 | 130,550 | 0.336 | 6.31e+03 | 18,518 | True |
| rho | static_historical | 0.8 | 0.236 | 130,550 | 0.336 | 6.31e+03 | 18,518 | True |

## Adoption rule
Adopted for the holdout extension: **lgb_point_mp** (lowest paired simulated cost vs lgb_point, interval below zero, p <= 0.005556).
Excluded as too slow (> 60 s per hour): none.

## What this does not show
- Real wait times, savings or revenue: supply, costs and capacities are assumptions; demand is
  completed trips, which hides demand lost to shortages.
- Fluid vehicles and a fixed OD flow; no matching, driver choice or traffic-dependent travel.
- Intervals treat window-weeks as independent; windows in one year share a model family.
