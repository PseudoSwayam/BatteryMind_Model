# Explainability report

12 recorded SHAP model runs; successful: 12. 24 SHAP plot files are present.

SHAP attributes model output changes to features for the evaluated records. It does not prove electrochemical causation. The feature comparisons are descriptive; differences in target population, charging protocol, units, and available measurements limit direct ranking comparisons.

Individual SoH, RUL and early-life explanation CSVs are stored under `../reports/`; global summaries and plots are under `../plots/shap/`.

### matr_early_life_100_catboost_shap_importance

| feature                        |   mean_abs_shap |
|:-------------------------------|----------------:|
| q_at_2.2v_ah__std              |         59.4508 |
| q_at_3.0v_ah__last             |         57.0044 |
| q_at_2.4v_ah__last             |         19.8297 |
| q_at_2.8v_ah__last             |         18.9302 |
| discharge_voltage_std__slope   |         18.208  |
| charge_time_source_units__mean |         16.5293 |
| q_at_2.0v_ah__std              |         15.1478 |
| discharge_voltage_std__last    |         13.2568 |
| charge_time_source_units__last |         12.1628 |
| q_at_3.2v_ah__slope            |         10.4232 |
### matr_early_life_100_xgboost_shap_importance

| feature                        |   mean_abs_shap |
|:-------------------------------|----------------:|
| q_at_3.0v_ah__last             |        94.7598  |
| q_at_2.2v_ah__std              |        88.7911  |
| q_at_2.4v_ah__last             |        20.1318  |
| q_at_2.0v_ah__std              |        14.6216  |
| discharge_voltage_std__mean    |        12.8928  |
| discharge_voltage_std__slope   |        12.0105  |
| discharge_capacity_ah__std     |        11.9908  |
| charge_time_source_units__mean |        11.4575  |
| q_at_3.2v_ah__last             |         9.69423 |
| internal_resistance__slope     |         9.66383 |
### matr_early_life_150_catboost_shap_importance

| feature                       |   mean_abs_shap |
|:------------------------------|----------------:|
| q_at_2.0v_ah__std             |         63.9049 |
| q_at_3.0v_ah__last            |         31.7397 |
| discharge_voltage_min_v__mean |         31.4738 |
| q_at_2.2v_ah__std             |         26.8539 |
| q_at_2.0v_ah__slope           |         24.0456 |
| q_at_2.4v_ah__last            |         22.3409 |
| discharge_voltage_std__mean   |         17.6753 |
| q_at_3.0v_ah__slope           |         16.9644 |
| q_at_3.2v_ah__mean            |         14.3318 |
| discharge_capacity_ah__std    |         13.4325 |
### matr_early_life_150_xgboost_shap_importance

| feature                       |   mean_abs_shap |
|:------------------------------|----------------:|
| q_at_2.0v_ah__std             |        134.031  |
| q_at_3.0v_ah__last            |         29.048  |
| discharge_voltage_std__last   |         28.4906 |
| q_at_2.2v_ah__std             |         25.7477 |
| discharge_voltage_min_v__mean |         22.9502 |
| q_at_2.4v_ah__last            |         17.965  |
| q_at_2.0v_ah__slope           |         14.8633 |
| discharge_capacity_ah__std    |         13.33   |
| discharge_voltage_std__slope  |         11.9258 |
| internal_resistance__last     |         10.2146 |
### matr_early_life_50_catboost_shap_importance

| feature                        |   mean_abs_shap |
|:-------------------------------|----------------:|
| q_at_2.2v_ah__std              |         46.2636 |
| q_at_3.0v_ah__last             |         38.8669 |
| charge_time_source_units__mean |         27.9365 |
| charge_time_source_units__std  |         27.4726 |
| charge_time_source_units__last |         23.2164 |
| internal_resistance__mean      |         22.3878 |
| discharge_voltage_std__slope   |         20.1721 |
| discharge_voltage_std__last    |         17.4456 |
| q_at_2.0v_ah__slope            |         15.457  |
| q_at_2.2v_ah__mean             |         15.1134 |
### matr_early_life_50_xgboost_shap_importance

| feature                        |   mean_abs_shap |
|:-------------------------------|----------------:|
| q_at_2.2v_ah__std              |         95.2523 |
| charge_time_source_units__std  |         56.0132 |
| internal_resistance__mean      |         29.9008 |
| charge_time_source_units__mean |         29.4576 |
| q_at_3.0v_ah__last             |         26.045  |
| discharge_voltage_std__last    |         22.268  |
| charge_time_source_units__last |         16.3352 |
| discharge_voltage_std__mean    |         11.8899 |
| discharge_voltage_std__slope   |         11.1343 |
| discharge_capacity_ah__slope   |         11.001  |
### matr_rul_catboost_shap_importance

| feature                                |   mean_abs_shap |
|:---------------------------------------|----------------:|
| internal_resistance                    |        94.0302  |
| rolling_capacity_slope_10_ah_per_cycle |        69.5262  |
| discharge_voltage_std                  |        60.1722  |
| cycle_index                            |        59.8672  |
| discharge_capacity_ah                  |        44.8659  |
| charge_time_source_units               |        44.6303  |
| discharge_current_mean                 |        26.6921  |
| capacity_lag_1_ah                      |        25.7865  |
| capacity_lag_2_ah                      |        22.8011  |
| capacity_fade_rate_ah_per_cycle        |         8.34444 |
### matr_rul_xgboost_shap_importance

| feature                                |   mean_abs_shap |
|:---------------------------------------|----------------:|
| rolling_capacity_slope_10_ah_per_cycle |        109.984  |
| internal_resistance                    |         56.4741 |
| discharge_voltage_std                  |         49.7298 |
| discharge_capacity_ah                  |         48.7049 |
| charge_time_source_units               |         46.8824 |
| cycle_index                            |         45.9894 |
| discharge_current_mean                 |         28.9767 |
| capacity_lag_1_ah                      |         21.2107 |
| capacity_lag_2_ah                      |         14.4971 |
| discharge_voltage_mean                 |         13.5291 |
### matr_soh_catboost_shap_importance

| feature                    |   mean_abs_shap |
|:---------------------------|----------------:|
| cycle_index                |        1.44145  |
| discharge_current_mean     |        1.02409  |
| charge_time_source_units   |        0.890355 |
| discharge_voltage_std      |        0.856051 |
| internal_resistance        |        0.576768 |
| discharge_voltage_mean     |        0.41803  |
| charge_duration_time_units |        0.252605 |
| discharge_current_max      |        0.246554 |
| discharge_current_std      |        0.226388 |
| discharge_voltage_max_v    |        0.119429 |
### matr_soh_xgboost_shap_importance

| feature                    |   mean_abs_shap |
|:---------------------------|----------------:|
| cycle_index                |        1.53923  |
| charge_time_source_units   |        0.938849 |
| discharge_voltage_std      |        0.74426  |
| discharge_current_mean     |        0.695646 |
| discharge_voltage_mean     |        0.461461 |
| internal_resistance        |        0.455954 |
| discharge_current_std      |        0.223548 |
| charge_duration_time_units |        0.193054 |
| discharge_current_max      |        0.15366  |
| discharge_voltage_max_v    |        0.108076 |
### nasa_soh_catboost_shap_importance

| feature                    |   mean_abs_shap |
|:---------------------------|----------------:|
| cycle_index                |        3.8972   |
| voltage_mean               |        1.64022  |
| current_std                |        1.62963  |
| current_mean               |        1.48256  |
| charge_transfer_resistance |        0.543795 |
| impedance                  |        0.335723 |
| temperature_min            |        0.271175 |
| current_max                |        0.258146 |
| voltage_std                |        0.214119 |
| temperature_std            |        0.204643 |
### nasa_soh_xgboost_shap_importance

| feature                    |   mean_abs_shap |
|:---------------------------|----------------:|
| cycle_index                |        5.25545  |
| voltage_mean               |        2.27223  |
| current_mean               |        1.22045  |
| current_std                |        0.842015 |
| charge_transfer_resistance |        0.323647 |
| temperature_max            |        0.154957 |
| internal_resistance        |        0.134953 |
| current_max                |        0.123989 |
| impedance                  |        0.122071 |
| temperature_mean           |        0.120668 |