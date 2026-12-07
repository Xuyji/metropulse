# Fleet allocation simulation: profile `study`

> **SIMULATED.** Supply, costs and capacities are assumptions; demand is historical completed
> trips (a lower bound on true demand). These numbers are not real NYC wait times, savings, or
> causal effects. oracle_hindsight solves the same hourly LP with the realized demand: an unattainable hindsight benchmark for the simulation objective (unmet penalty + repositioning cost), not a policy and not a bound on every individual metric.

## Assumptions (config `optimization:`)
| assumption | value |
|---|---|
| od_months | ['2024-07', '2024-08', '2024-09'] |
| eval_start | 2024-10-07 |
| eval_days | 14 |
| sensitivity_days | 7 |
| calibration_weeks | 8 |
| scenarios | 30 |
| fleet_multiplier | 1.000 |
| fleet_multiplier_grid | [0.75, 1.0, 1.25] |
| reposition_cost_per_minute | 0.500 |
| reposition_cost_grid | [0.1, 0.5, 2.0] |
| unmet_penalty | 10.000 |
| max_reposition_minutes | 20.000 |
| min_pair_trips | 20 |
| min_service_ratio | 0.500 |
| min_service_grid | [0.0, 0.5, 0.8] |
| low_volume_threshold | 10.000 |
| zone_capacity_multiple | 3.000 |
| demand_shock_grid | [1.0, 1.2] |
| min_service_penalty | 100.000 |

## Derived from historical aggregates
| quantity | value |
|---|---|
| trips_per_vehicle_hour | 2.497 |
| base_fleet | 10412.861 |
| low_volume_zones | 28 |
| repositioning_arcs | 8088 |
| calibration_window | ['2024-08-12', '2024-10-06'] |
| eval_days | ['2024-10-07', '2024-10-08', '2024-10-09', '2024-10-10', '2024-10-11', '2024-10-12', '2024-10-13', '2024-10-14', '2024-10-15', '2024-10-16', '2024-10-17', '2024-10-18', '2024-10-19', '2024-10-20'] |

## Base case (14 simulated days): mean [95% bootstrap interval over days]
| policy | borough_disparity | low_volume_service_rate | min_service_violations | repositioning_cost | solver_seconds | unmet_rate | utilization |
|---|---|---|---|---|---|---|---|
| static_historical | 0.1425 [0.1254, 0.1561] | 0.6448 [0.625, 0.6662] | 57.93 [46.29, 70.71] | 1.321e+05 [1.25e+05, 1.389e+05] | 2.192 [2.006, 2.302] | 0.2889 [0.2615, 0.3138] | 0.7332 [0.7143, 0.7514] |
| proportional | 0.1727 [0.1473, 0.1969] | 0.6334 [0.6111, 0.657] | 25.93 [20.86, 31.21] | 1.866e+05 [1.795e+05, 1.943e+05] | 2.19 [2.001, 2.296] | 0.2655 [0.2356, 0.2926] | 0.757 [0.7391, 0.7746] |
| point_forecast_opt | 0.1833 [0.1581, 0.2051] | 0.7003 [0.6854, 0.7149] | 0 [0, 0] | 9.783e+04 [9.163e+04, 1.046e+05] | 3.635 [3.32, 3.825] | 0.2719 [0.2425, 0.2984] | 0.7504 [0.7341, 0.7657] |
| uncertainty_aware_opt | 0.19 [0.1655, 0.2114] | 0.6704 [0.6541, 0.6866] | 0 [0, 0] | 9.021e+04 [8.489e+04, 9.582e+04] | 17.88 [16.2, 19.35] | 0.2715 [0.2421, 0.2979] | 0.7508 [0.7347, 0.7658] |
| oracle_hindsight | 0.1928 [0.1693, 0.2135] | 0.8211 [0.7973, 0.8479] | 0 [0, 0] | 9.955e+04 [9.301e+04, 1.07e+05] | 3.402 [3, 3.705] | 0.2547 [0.2231, 0.2833] | 0.7678 [0.7525, 0.7828] |

### Paired difference vs point-forecast LP (same days, same demand)
| policy | borough_disparity | low_volume_service_rate | min_service_violations | repositioning_cost | solver_seconds | unmet_rate | utilization |
|---|---|---|---|---|---|---|---|
| static_historical | -0.04076 [-0.05511, -0.02709] | -0.05549 [-0.07201, -0.04077] | +57.93 [+46.29, +70.71] | +3.426e+04 [+2.774e+04, +4.056e+04] | -1.443 [-1.546, -1.303] | +0.01706 [+0.01279, +0.02171] | -0.01716 [-0.021, -0.0133] |
| proportional | -0.01052 [-0.03626, +0.01487] | -0.06693 [-0.07647, -0.05528] | +25.93 [+20.86, +31.21] | +8.875e+04 [+8.213e+04, +9.496e+04] | -1.445 [-1.549, -1.311] | -0.006351 [-0.009803, -0.003525] | +0.006636 [+0.003544, +0.01031] |
| point_forecast_opt | +0 [+0, +0] | +0 [+0, +0] | +0 [+0, +0] | +0 [+0, +0] | +0 [+0, +0] | +0 [+0, +0] | +0 [+0, +0] |
| uncertainty_aware_opt | +0.006727 [+0.001385, +0.01193] | -0.02995 [-0.03572, -0.02403] | +0 [+0, +0] | -7615 [-9291, -6074] | +14.24 [+12.75, +15.6] | -0.0004162 [-0.001119, +0.0002763] | +0.0004072 [-0.0003295, +0.001149] |
| oracle_hindsight | +0.009551 [+0.005638, +0.01329] | +0.1208 [+0.1028, +0.1385] | +0 [+0, +0] | +1721 [-68.47, +3703] | -0.2327 [-0.5403, -0.04599] | -0.01722 [-0.02014, -0.01451] | +0.01743 [+0.0153, +0.01962] |

### Service rate by borough
| policy | service_rate_bronx | service_rate_brooklyn | service_rate_manhattan | service_rate_queens | service_rate_staten_island |
|---|---|---|---|---|---|
| static_historical | 0.7382 [0.7068, 0.7705] | 0.7371 [0.7005, 0.7752] | 0.6689 [0.6422, 0.6994] | 0.7536 [0.7357, 0.771] | 0.648 [0.6119, 0.6902] |
| proportional | 0.7678 [0.7406, 0.7965] | 0.7451 [0.7116, 0.7799] | 0.7 [0.6702, 0.7328] | 0.7796 [0.7582, 0.8026] | 0.6157 [0.5794, 0.6565] |
| point_forecast_opt | 0.748 [0.7204, 0.7752] | 0.7464 [0.7099, 0.7841] | 0.6618 [0.6313, 0.697] | 0.8283 [0.8093, 0.8471] | 0.6738 [0.6432, 0.7093] |
| uncertainty_aware_opt | 0.7481 [0.7222, 0.7746] | 0.7454 [0.7106, 0.7812] | 0.6608 [0.6288, 0.698] | 0.8325 [0.8135, 0.8513] | 0.6837 [0.6508, 0.7219] |
| oracle_hindsight | 0.7621 [0.7303, 0.7962] | 0.7624 [0.7235, 0.8036] | 0.6755 [0.6437, 0.7119] | 0.8541 [0.8346, 0.8735] | 0.7067 [0.6699, 0.75] |

## Solver diagnostics
| experiment | policy | solves | optimal | mean_variables | mean_constraints | mean_iterations | mean_build_s | mean_solve_s | max_solve_s | hours_with_min_service_slack |
|---|---|---|---|---|---|---|---|---|---|---|
| base | oracle_hindsight | 336 | 336 | 8877.000 | 1070.333 | 161.074 | 0.109 | 0.033 | 0.057 | 0 |
| base | point_forecast_opt | 336 | 336 | 8877.000 | 1070.333 | 165.711 | 0.117 | 0.034 | 0.048 | 0 |
| base | proportional | 336 | 336 | 8351.000 | 526.000 | 304.807 | 0.065 | 0.026 | 0.045 | 0 |
| base | static_historical | 336 | 336 | 8351.000 | 526.000 | 247.812 | 0.067 | 0.024 | 0.037 | 0 |
| base | uncertainty_aware_opt | 336 | 336 | 16504.000 | 8697.333 | 6152.622 | 0.209 | 0.536 | 1.932 | 0 |
| cost=0.1 | oracle_hindsight | 168 | 168 | 8877.000 | 1070.345 | 184.238 | 0.090 | 0.029 | 0.056 | 0 |
| cost=0.1 | point_forecast_opt | 168 | 168 | 8877.000 | 1070.345 | 189.446 | 0.082 | 0.027 | 0.055 | 0 |
| cost=0.1 | proportional | 168 | 168 | 8351.000 | 526.000 | 355.780 | 0.046 | 0.022 | 0.063 | 0 |
| cost=0.1 | static_historical | 168 | 168 | 8351.000 | 526.000 | 286.244 | 0.048 | 0.020 | 0.041 | 0 |
| cost=0.1 | uncertainty_aware_opt | 168 | 168 | 16504.000 | 8697.345 | 5888.143 | 0.163 | 0.454 | 1.628 | 0 |
| cost=2.0 | oracle_hindsight | 168 | 168 | 8877.000 | 1070.345 | 81.845 | 0.071 | 0.023 | 0.042 | 0 |
| cost=2.0 | point_forecast_opt | 168 | 168 | 8877.000 | 1070.345 | 85.637 | 0.082 | 0.025 | 0.037 | 0 |
| cost=2.0 | proportional | 168 | 168 | 8351.000 | 526.000 | 92.589 | 0.044 | 0.013 | 0.021 | 0 |
| cost=2.0 | static_historical | 168 | 168 | 8351.000 | 526.000 | 81.244 | 0.046 | 0.013 | 0.030 | 0 |
| cost=2.0 | uncertainty_aware_opt | 168 | 168 | 16504.000 | 8697.345 | 5805.054 | 0.150 | 0.357 | 1.200 | 0 |
| fleet_mult=0.75 | oracle_hindsight | 168 | 168 | 8877.000 | 1070.345 | 105.292 | 0.057 | 0.020 | 0.028 | 0 |
| fleet_mult=0.75 | point_forecast_opt | 168 | 168 | 8877.000 | 1070.345 | 107.411 | 0.057 | 0.020 | 0.033 | 0 |
| fleet_mult=0.75 | proportional | 168 | 168 | 8351.000 | 526.000 | 289.060 | 0.031 | 0.015 | 0.019 | 0 |
| fleet_mult=0.75 | static_historical | 168 | 168 | 8351.000 | 526.000 | 234.923 | 0.032 | 0.014 | 0.027 | 0 |
| fleet_mult=0.75 | uncertainty_aware_opt | 168 | 168 | 16504.000 | 8697.345 | 4124.935 | 0.109 | 0.222 | 0.822 | 0 |
| fleet_mult=1.25 | oracle_hindsight | 168 | 168 | 8877.000 | 1070.345 | 213.119 | 0.101 | 0.031 | 0.050 | 0 |
| fleet_mult=1.25 | point_forecast_opt | 168 | 168 | 8877.000 | 1070.345 | 215.869 | 0.097 | 0.030 | 0.063 | 0 |
| fleet_mult=1.25 | proportional | 168 | 168 | 8351.000 | 526.000 | 322.905 | 0.054 | 0.023 | 0.034 | 0 |
| fleet_mult=1.25 | static_historical | 168 | 168 | 8351.000 | 526.000 | 264.917 | 0.057 | 0.021 | 0.031 | 0 |
| fleet_mult=1.25 | uncertainty_aware_opt | 168 | 168 | 16504.000 | 8697.345 | 8565.357 | 0.181 | 0.670 | 1.244 | 0 |
| rho=0.0 | oracle_hindsight | 168 | 168 | 8877.000 | 1052.000 | 130.905 | 0.110 | 0.030 | 0.043 | 0 |
| rho=0.0 | point_forecast_opt | 168 | 168 | 8877.000 | 1052.000 | 128.982 | 0.110 | 0.030 | 0.046 | 0 |
| rho=0.0 | proportional | 168 | 168 | 8351.000 | 526.000 | 303.929 | 0.057 | 0.023 | 0.071 | 0 |
| rho=0.0 | static_historical | 168 | 168 | 8351.000 | 526.000 | 248.714 | 0.057 | 0.021 | 0.033 | 0 |
| rho=0.0 | uncertainty_aware_opt | 168 | 168 | 16504.000 | 8679.000 | 6131.964 | 0.198 | 0.502 | 1.363 | 0 |
| rho=0.8 | oracle_hindsight | 168 | 168 | 8877.000 | 1070.345 | 163.107 | 0.101 | 0.030 | 0.047 | 0 |
| rho=0.8 | point_forecast_opt | 168 | 168 | 8877.000 | 1070.345 | 166.411 | 0.103 | 0.030 | 0.045 | 0 |
| rho=0.8 | proportional | 168 | 168 | 8351.000 | 526.000 | 303.929 | 0.058 | 0.023 | 0.035 | 0 |
| rho=0.8 | static_historical | 168 | 168 | 8351.000 | 526.000 | 248.714 | 0.059 | 0.021 | 0.033 | 0 |
| rho=0.8 | uncertainty_aware_opt | 168 | 168 | 16504.000 | 8697.345 | 6183.708 | 0.203 | 0.523 | 1.668 | 0 |
| shock=1.2 | oracle_hindsight | 168 | 168 | 8877.000 | 1070.345 | 121.762 | 0.120 | 0.035 | 0.048 | 0 |
| shock=1.2 | point_forecast_opt | 168 | 168 | 8877.000 | 1070.345 | 162.506 | 0.118 | 0.034 | 0.045 | 0 |
| shock=1.2 | proportional | 168 | 168 | 8351.000 | 526.000 | 294.851 | 0.067 | 0.026 | 0.038 | 0 |
| shock=1.2 | static_historical | 168 | 168 | 8351.000 | 526.000 | 239.179 | 0.069 | 0.025 | 0.036 | 0 |
| shock=1.2 | uncertainty_aware_opt | 168 | 168 | 16504.000 | 8697.345 | 6028.625 | 0.226 | 0.563 | 1.432 | 0 |

## Sensitivity (one factor at a time, first sensitivity_days days)
### base_sensitivity_days
| policy | borough_disparity | low_volume_service_rate | repositioning_cost | unmet_rate |
|---|---|---|---|---|
| static_historical | 0.1476 [0.1297, 0.1625] | 0.6483 [0.6297, 0.6667] | 1.32e+05 [1.226e+05, 1.418e+05] | 0.2897 [0.2579, 0.3221] |
| proportional | 0.1829 [0.1462, 0.2148] | 0.6415 [0.6162, 0.6665] | 1.863e+05 [1.774e+05, 1.964e+05] | 0.2639 [0.2262, 0.3003] |
| point_forecast_opt | 0.1946 [0.1681, 0.2164] | 0.7076 [0.692, 0.7236] | 9.856e+04 [9.054e+04, 1.084e+05] | 0.2705 [0.2341, 0.3059] |
| uncertainty_aware_opt | 0.2 [0.1753, 0.221] | 0.6774 [0.6624, 0.691] | 9.043e+04 [8.342e+04, 9.86e+04] | 0.2705 [0.2344, 0.3055] |
| oracle_hindsight | 0.2008 [0.1768, 0.2232] | 0.8198 [0.7927, 0.8472] | 1.019e+05 [9.294e+04, 1.116e+05] | 0.2538 [0.2145, 0.2912] |

### cost=0.1
| policy | borough_disparity | low_volume_service_rate | repositioning_cost | unmet_rate |
|---|---|---|---|---|
| static_historical | 0.1519 [0.1365, 0.1657] | 0.644 [0.6255, 0.6624] | 2.868e+04 [2.573e+04, 3.181e+04] | 0.2896 [0.258, 0.3218] |
| proportional | 0.2344 [0.2211, 0.2466] | 0.6164 [0.5958, 0.6358] | 4.11e+04 [3.864e+04, 4.42e+04] | 0.2633 [0.2259, 0.2993] |
| point_forecast_opt | 0.1747 [0.1415, 0.2023] | 0.705 [0.6882, 0.7223] | 2.453e+04 [2.064e+04, 2.905e+04] | 0.2668 [0.2292, 0.302] |
| uncertainty_aware_opt | 0.1548 [0.1182, 0.1795] | 0.6292 [0.6119, 0.6483] | 2.851e+04 [2.461e+04, 3.318e+04] | 0.2604 [0.2223, 0.296] |
| oracle_hindsight | 0.1709 [0.1345, 0.2022] | 0.8252 [0.7934, 0.8545] | 2.533e+04 [2.165e+04, 2.947e+04] | 0.249 [0.2085, 0.2879] |

### cost=2.0
| policy | borough_disparity | low_volume_service_rate | repositioning_cost | unmet_rate |
|---|---|---|---|---|
| static_historical | 0.1513 [0.1375, 0.1632] | 0.6392 [0.6192, 0.6581] | 1.217e+05 [1.132e+05, 1.315e+05] | 0.3532 [0.3123, 0.3947] |
| proportional | 0.162 [0.1493, 0.1737] | 0.6471 [0.6272, 0.6692] | 1.709e+05 [1.572e+05, 1.857e+05] | 0.3411 [0.2987, 0.384] |
| point_forecast_opt | 0.148 [0.138, 0.157] | 0.6903 [0.6772, 0.7045] | 9.81e+04 [9.092e+04, 1.062e+05] | 0.354 [0.3136, 0.3974] |
| uncertainty_aware_opt | 0.1348 [0.125, 0.1452] | 0.7028 [0.6867, 0.7209] | 5.731e+04 [5.142e+04, 6.373e+04] | 0.3654 [0.3256, 0.4074] |
| oracle_hindsight | 0.1533 [0.1413, 0.1645] | 0.7654 [0.7417, 0.7929] | 1.036e+05 [9.676e+04, 1.105e+05] | 0.347 [0.3056, 0.3918] |

### fleet_mult=0.75
| policy | borough_disparity | low_volume_service_rate | repositioning_cost | unmet_rate |
|---|---|---|---|---|
| static_historical | 0.128 [0.1105, 0.144] | 0.5272 [0.5066, 0.5468] | 1.044e+05 [9.736e+04, 1.117e+05] | 0.4349 [0.4032, 0.4652] |
| proportional | 0.1532 [0.1241, 0.1783] | 0.5188 [0.4991, 0.5385] | 1.456e+05 [1.381e+05, 1.543e+05] | 0.4218 [0.389, 0.4529] |
| point_forecast_opt | 0.1885 [0.1676, 0.208] | 0.6296 [0.6152, 0.6443] | 5.734e+04 [4.908e+04, 6.623e+04] | 0.4215 [0.3899, 0.4516] |
| uncertainty_aware_opt | 0.1952 [0.1756, 0.2123] | 0.584 [0.5713, 0.5987] | 5.556e+04 [4.98e+04, 6.177e+04] | 0.4203 [0.3883, 0.4509] |
| oracle_hindsight | 0.1943 [0.1747, 0.2114] | 0.7052 [0.681, 0.7322] | 6.015e+04 [5.135e+04, 6.963e+04] | 0.4134 [0.3809, 0.444] |

### fleet_mult=1.25
| policy | borough_disparity | low_volume_service_rate | repositioning_cost | unmet_rate |
|---|---|---|---|---|
| static_historical | 0.1445 [0.1229, 0.1626] | 0.7386 [0.7234, 0.7541] | 1.586e+05 [1.471e+05, 1.707e+05] | 0.183 [0.1576, 0.2089] |
| proportional | 0.1896 [0.1522, 0.223] | 0.7352 [0.7098, 0.7609] | 2.298e+05 [2.203e+05, 2.409e+05] | 0.1447 [0.1136, 0.177] |
| point_forecast_opt | 0.149 [0.12, 0.1772] | 0.7798 [0.7647, 0.7948] | 1.422e+05 [1.336e+05, 1.506e+05] | 0.1567 [0.1229, 0.1909] |
| uncertainty_aware_opt | 0.1763 [0.1494, 0.2001] | 0.772 [0.7536, 0.7891] | 1.257e+05 [1.172e+05, 1.353e+05] | 0.1616 [0.1285, 0.1951] |
| oracle_hindsight | 0.1624 [0.1305, 0.1943] | 0.9128 [0.8948, 0.9274] | 1.506e+05 [1.408e+05, 1.601e+05] | 0.1322 [0.09584, 0.1681] |

### rho=0.0
| policy | borough_disparity | low_volume_service_rate | repositioning_cost | unmet_rate |
|---|---|---|---|---|
| static_historical | 0.1476 [0.1297, 0.1625] | 0.6483 [0.6297, 0.6667] | 1.32e+05 [1.226e+05, 1.418e+05] | 0.2897 [0.2579, 0.3221] |
| proportional | 0.1829 [0.1462, 0.2148] | 0.6415 [0.6162, 0.6665] | 1.863e+05 [1.774e+05, 1.964e+05] | 0.2639 [0.2262, 0.3003] |
| point_forecast_opt | 0.1948 [0.1683, 0.2166] | 0.6903 [0.6727, 0.7072] | 9.852e+04 [9.05e+04, 1.083e+05] | 0.2705 [0.2341, 0.3059] |
| uncertainty_aware_opt | 0.2003 [0.1757, 0.2212] | 0.6582 [0.6436, 0.6701] | 9.04e+04 [8.338e+04, 9.859e+04] | 0.2705 [0.2343, 0.3054] |
| oracle_hindsight | 0.201 [0.1768, 0.2234] | 0.7987 [0.7706, 0.8261] | 1.019e+05 [9.293e+04, 1.117e+05] | 0.2537 [0.2144, 0.291] |

### rho=0.8
| policy | borough_disparity | low_volume_service_rate | repositioning_cost | unmet_rate |
|---|---|---|---|---|
| static_historical | 0.1476 [0.1297, 0.1625] | 0.6483 [0.6297, 0.6667] | 1.32e+05 [1.226e+05, 1.418e+05] | 0.2897 [0.2579, 0.3221] |
| proportional | 0.1829 [0.1462, 0.2148] | 0.6415 [0.6162, 0.6665] | 1.863e+05 [1.774e+05, 1.964e+05] | 0.2639 [0.2262, 0.3003] |
| point_forecast_opt | 0.1944 [0.1682, 0.2159] | 0.7659 [0.7506, 0.7827] | 9.875e+04 [9.069e+04, 1.086e+05] | 0.2706 [0.2342, 0.306] |
| uncertainty_aware_opt | 0.1999 [0.1753, 0.2207] | 0.7564 [0.7418, 0.772] | 9.055e+04 [8.356e+04, 9.868e+04] | 0.2706 [0.2344, 0.3056] |
| oracle_hindsight | 0.2006 [0.1765, 0.2231] | 0.8812 [0.8619, 0.9024] | 1.02e+05 [9.301e+04, 1.118e+05] | 0.254 [0.2146, 0.2914] |

### shock=1.2
| policy | borough_disparity | low_volume_service_rate | repositioning_cost | unmet_rate |
|---|---|---|---|---|
| static_historical | 0.138 [0.1194, 0.1545] | 0.5704 [0.5506, 0.5893] | 1.366e+05 [1.271e+05, 1.464e+05] | 0.383 [0.3498, 0.4148] |
| proportional | 0.1651 [0.1327, 0.193] | 0.5631 [0.5407, 0.5853] | 1.909e+05 [1.812e+05, 2.023e+05] | 0.3663 [0.3309, 0.3999] |
| point_forecast_opt | 0.1715 [0.15, 0.1904] | 0.6191 [0.6062, 0.6322] | 9.771e+04 [9.033e+04, 1.064e+05] | 0.3713 [0.3364, 0.404] |
| uncertainty_aware_opt | 0.1796 [0.1593, 0.1969] | 0.5959 [0.5804, 0.6108] | 9.015e+04 [8.373e+04, 9.733e+04] | 0.3701 [0.3355, 0.4029] |
| oracle_hindsight | 0.2066 [0.1845, 0.2255] | 0.7254 [0.7006, 0.7513] | 8.609e+04 [7.477e+04, 9.881e+04] | 0.3581 [0.3229, 0.391] |

## Figures
- figures/borough_service.png
- figures/sens_cost_repositioning_cost.png
- figures/sens_cost_unmet.png
- figures/sens_fleet_mult_unmet.png
- figures/sens_rho_low_volume_service.png
- figures/sens_rho_unmet.png
- figures/sens_shock_unmet.png
- figures/tradeoff_unmet_vs_cost.png
