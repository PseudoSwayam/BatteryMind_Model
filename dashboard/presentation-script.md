# BatteryMind Dashboard — Short Presentation Script

## Opening

This is BatteryMind, a research prototype for battery health and lifetime prediction. The light hero pairs a sparse introduction with dark, continuously flowing particle ribbons inspired by charge movement. The animation is illustrative, not a measured battery trace. The rest of the showcase explains the models, saved evaluation results, and where more validation is still needed; it is not a live battery-monitoring service.

## 1. Showcase

The landing page keeps to one message, two paths into the product, and the study cohort in a small line. Use “Explore the models” to see how health, lifetime, and sensor trust are handled, or open the results page for measured comparisons. At cycle 100, a protocol-aware Ridge model had 12.2% lower average RUL error than the CatBoost baseline on the same 43 held-out cells. This is a promising result for that specific test, not proof that the model will perform the same on new batches.

## 2. Model approach

This page explains the main ideas in everyday terms. The CNN-LSTM and DeepSurv model learns patterns in battery curves and can use censored cells in survival analysis. The protocol-aware hybrid adds charging behavior and voltage-capacity curve information to early cycle measurements. The SensorTrust layer checks signal quality and can support actions such as verify or abstain. The familiar models, such as Random Forest and XGBoost, remain useful as baselines. Expand “Explore individual models” to see architecture diagrams and implementation details.

## 3. Results

Choose a task from the results menu, such as SoH, RUL, early-life lifetime, or synthetic anomaly detection. The chart and score table compare models only for the selected experiment, because datasets and target definitions differ. Expand “View all model scores” for the detailed numbers. Additional research evidence contains training traces, SHAP feature attributions, cross-dataset checks, and simulated sensor-fault results. The simulated faults are not real-world fault validation.

## 4. Research details

This page is for anyone who wants to check how the study was done. Expand a topic to see dataset counts, the workflow, target definitions, evaluation measures, or links to source evidence. The main limitations are that all observed MATR end-of-life events come from one batch, NASA-to-MATR transfer is weak, and anomaly labels are simulated. The project still needs broader external validation before its results can support real battery-management decisions.

## Closing

BatteryMind combines useful modeling ideas with careful comparisons, while showing where evidence is still limited. The dashboard is meant to help review the research and guide the next experiments—not to make decisions for a battery in the field.
