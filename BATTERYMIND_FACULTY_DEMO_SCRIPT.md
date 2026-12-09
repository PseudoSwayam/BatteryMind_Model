# BatteryMind — Faculty Presentation Script

This guide is written for a short, live presentation to an electrical engineering faculty member who may not work with AI or software. The quoted paragraphs can be read aloud. The **Click** notes are the actions to perform on the website.

The presentation should take about **6–8 minutes**, depending on how long you pause to discuss the results.

---

## Before the presentation

Open the BatteryMind website and confirm that the **Model Playground** can reach the backend. For the RUL example, select a cell marked **EOL observed** so the page can show a measured reference. A censored cell has no known end-of-life result to compare against.

The exact prediction can vary if you choose a different cell or cycle. The numeric examples below are from tested records in this project; use the values shown on screen if they differ during your presentation.

---

## 1. Opening: what problem does BatteryMind address?

**Click:** Open **Showcase**.

> “BatteryMind is a research project about understanding how a battery changes as it is used. In a battery test, we can measure things such as voltage, current, temperature, capacity, and how long charging or discharging takes. We can also see how those measurements change from one cycle to the next.
>
> The project uses those measurements to estimate battery health, estimate how many cycles may remain before an end-of-life point, and check whether sensor readings look unusual. The goal is to help a person review battery condition earlier and with more evidence. These are research estimates; they are not a replacement for a battery management system or a safety cutoff.”

**Point to the main page message and buttons.**

> “This first page is the overview. It introduces the project and provides routes to the models and the measured results. The rest of the site lets us see how the estimates are produced and how well they performed on the available test cells.”

---

## 2. Model approach: how to think about the models

**Click:** **Model approach** in the top navigation.

> “A simple way to think about a trained model is as a pattern reader. We show it examples of battery measurements and the outcomes recorded for those batteries. During training, it learns which measurement patterns tend to appear alongside higher or lower health, or a shorter or longer lifetime.
>
> Later, we give it measurements from a selected cell and ask it to estimate an outcome. It does not physically look inside the battery, and it does not replace electrochemical testing. It finds statistical relationships in the data it was trained on.”

**Point to the model groups or cards.**

> “The baseline models are the reference methods. They help us ask whether a newer approach adds value. The hybrid models add information such as charging history and protocol-related features alongside the battery measurements. The same cell-based evaluation approach is used to compare them, so cycles from one battery are kept together when cells are assigned to validation groups.”

**Optional performance claim, if the comparison is visible on screen:**

> “One measured comparison is the 100-cycle MATR RUL experiment. The physics/protocol Ridge model had a mean absolute error of 32.23 cycles, while standard CatBoost had an error of 36.73 cycles on the paired held-out cells. That is about 12.2% lower error for that particular comparison. It does not mean every hybrid model or every experiment performs better.”

---

## 3. Model Playground: run a prediction on a real record

**Click:** **Model Playground** in the top navigation.

> “This is the interactive part of the website. I choose what I want to estimate, select a dataset and a battery cell, choose which cycle to inspect, and then run the saved model. The inputs come from an actual record in the project dataset. This is useful because we can compare the model’s estimate with the recorded value when a measured reference is available.”

### 3A. Demonstrate State of Health

**In the selection area, choose:**

1. Model: **CatBoost · MATR SOH**.
2. Dataset: **MATR Severson** (the published 124-cell cohort).
3. Cell: **2017-05-12:row008**.
4. Cycle: **100**.
5. Click **Run prediction**.

> “For this first example, I selected a State of Health model and a real MATR cell at cycle 100. State of Health, or SoH, is a percentage-style indicator of the battery’s condition compared with its reference condition. A value closer to 100% generally indicates that the measured health is closer to that reference. It is an estimate based on the project’s defined label and measurements, not a direct measurement of every aspect of battery condition.”

**Point to Model output, Measured reference, and Absolute error.**

> “The model output is the estimate. The measured reference is the value recorded for this cell and cycle. The absolute error is the size of the gap between them, expressed here in percentage points. In the tested example, the model estimated 98.06% SoH, the measured reference was 99.61%, and the absolute error was 1.56 percentage points.”

**Point to the held-out comparison chart.**

> “Below the single prediction, the chart shows recorded out-of-fold predictions. You can think of this as a set of checks where a group of battery cells was kept out of the model’s training fold and then used for evaluation. That gives us a broader view than this one selected example.”

> “The page also explains an important limitation: the live model is a final fit for demonstrating inference, while the displayed validation metrics come from the cell-grouped evaluation. A live example is useful for showing the workflow, but the held-out results are the better evidence for comparing models.”

### 3B. Demonstrate Remaining Useful Life

**In the same selection area, choose:**

1. Model: **Physics/protocol Ridge · RUL at cycle 100**.
2. Dataset: **MATR Severson**.
3. Cell: **2017-06-30:row001** (shown as **EOL observed**).
4. Cycle: **100**.
5. Click **Run prediction**.

> “Now I’ve changed the question. RUL means Remaining Useful Life. At cycle 100, the model estimates how many more cycles the battery may have before reaching the dataset’s end-of-life criterion. This is a cycle estimate, not a calendar-time estimate, because the data is organized around test cycles.”

**Point to the model output and measured reference.**

> “For this tested example, the model estimated 214.58 remaining cycles. The recorded reference was 200 cycles, so the absolute difference was 14.58 cycles. The cell is marked EOL observed, which means the experiment recorded its end-of-life point and allows a reference comparison.”

> “If I select a censored cell instead, the model may still provide an estimate, but the page should not show a measured remaining-life answer as though it were known. That battery had not reached the recorded end-of-life point during observation.”

### 3C. Explain the dataset presets

**Click:** **Healthy**, **Degrading**, **Critical**, and **Sample** presets one at a time, if useful.

> “These buttons make it quicker to explore the records. They choose actual observed battery records based on their measured health at the selected cycle. They are not generated battery histories. We can use them to compare how different observed conditions look to the same model.”

**Optional: open “Review / edit exact model inputs.”**

> “The form can also show the exact input fields used by a selected model. Those fields are model-specific. For example, one model may use engineered summaries of a cycle, while another uses a sequence of measurements. The project uses the feature schema saved with the model so it does not send an arbitrary set of values.”

### 3D. Demonstrate SensorTrust and a controlled fault

**Click:** **Sensor fault**, then click **Run sensor check**. If setting the fault manually, choose **Temperature spike +15°C** and the temperature signal.

> “Battery predictions depend on trustworthy measurements. SensorTrust lets us check how a controlled fault affects a real measured cycle. Here the website adds a 15-degree temperature spike to a copy of the measurement window. It preserves the original record and compares the original signal with the modified one.”

**Point to the quality, severity, decision, and signal chart.**

> “For the tested example, the sensor-quality score changed from 86.7 to 84.1 out of 100. The result is marked high severity and FLAG. That tells the user to inspect the data before relying on a prediction.”

> “This is a simulated fault, deliberately introduced to demonstrate the checking path. It is not evidence that BatteryMind has been validated against real field sensor failures. Also, this example was already flagged before the injected fault, so the score change and the original status should both be considered.”

### 3E. Explain CNN-LSTM and DeepSurv outputs

**If time permits, select `CNN-LSTM curve autoencoder · anomaly score` and run it. Then select `DeepSurv · relative risk` and run it.**

> “The CNN-LSTM model checks whether the measured curve looks like patterns it learned during training. It reconstructs the input curve and reports a reconstruction error. A large error can indicate an unusual curve. Its output is an anomaly score; it is not a State of Health or Remaining Useful Life estimate.”

> “DeepSurv answers a different kind of question. It reports a relative risk score, which helps rank cells by their relative event risk in the studied group. It does not directly tell us ‘this battery has this many cycles left,’ and the website labels that distinction clearly.”

---

## 4. Results: how to read the comparisons

**Click:** **Results** in the top navigation.

> “This page collects results from the model evaluations. I can choose an evaluation slice, such as MATR SoH, MATR RUL at a particular observation window, early-life lifetime prediction, or NASA SoH. The chart updates to compare models for that selected task.”

**Point to the metric buttons and chart.**

> “MAE is the average size of the errors, in the units of the target. For SoH, that is percentage points; for RUL, it is cycles. Lower MAE means the estimates were closer on average. RMSE is another error measure that gives more weight to larger misses. R-squared describes how well predictions explain variation in the measured results; a value closer to one is generally better for this kind of comparison.”

> “The key is to compare models within the same dataset, prediction task, and evaluation setup. A SoH error and a RUL error have different units, so they should not be ranked against each other as if they were the same measurement.”

**Click:** **View all model scores**, if you want to show the detailed table.

> “The detailed view helps us inspect the actual scores for each model. These are offline evaluation results, rather than measurements from a live battery.”

---

## 5. Research details: data and limits

**Click:** **Research details** in the top navigation.

> “This page gives the context behind the results: which datasets were used, how the models were evaluated, and how to interpret the targets.”

**Point to datasets and study population.**

> “The MATR Severson cohort contains 124 LFP cells. In the project’s study population, 43 cells reached the recorded end-of-life point and 81 were right-censored. Right-censored means the test ended before that cell reached the defined end-of-life point. Those cells still provide information about how long they were observed, but their complete lifetime is unknown.”

**Point to limitations or sources.**

> “These are research datasets collected under particular test conditions. Results may change with different battery designs, operating conditions, sensors, or charging protocols. The anomaly examples use injected faults, and the current results should be treated as a research demonstration rather than field certification.”

---

## Closing summary

> “To summarize: BatteryMind takes measurements collected during battery cycling—such as voltage, current, temperature, capacity, and cycle history—and uses a trained model to estimate a specific outcome. Depending on the selected model, that outcome may be State of Health, Remaining Useful Life, an early-life lifetime estimate, a curve anomaly score, or a relative risk score.
>
> The website lets us inspect the input record, run the saved model, compare its output with a measured reference when one exists, and review validation results. It also demonstrates how a questionable sensor reading can be flagged. The main value is bringing those steps and their limitations together in a form that can be examined and discussed.”

---

## Quick click checklist

| Page | What to do | What it demonstrates |
| --- | --- | --- |
| Showcase | Introduce the project and its purpose | Battery measurements can support health and lifetime estimates |
| Model approach | Show baseline and hybrid model groups | New approaches are compared against reference models |
| Model Playground — SoH | CatBoost · MATR SOH → MATR → cell → cycle 100 → **Run prediction** | Estimated SoH, measured reference, error, and held-out trace |
| Model Playground — RUL | Physics/protocol Ridge · RUL at cycle 100 → MATR → EOL observed cell → cycle 100 → **Run prediction** | Estimated remaining cycles compared with observed reference |
| Model Playground — SensorTrust | **Sensor fault** → **Run sensor check** | Effect of a controlled fault and the FLAG decision |
| Results | Choose an evaluation slice and metric | Model comparison under the selected task and dataset |
| Research details | Show population and limitations | How to interpret censored cells and the scope of the evidence |

## Key terms in plain language

- **Cycle:** One recorded charge/discharge test cycle, as defined by the dataset.
- **SoH (State of Health):** A percentage-style estimate of condition relative to the project’s reference definition.
- **RUL (Remaining Useful Life):** Estimated additional cycles before the dataset’s end-of-life criterion is reached.
- **Measured reference:** The recorded value used to compare with the model estimate, when available.
- **Absolute error:** The size of the gap between estimate and measured reference, without regard to whether the estimate was high or low.
- **Censored cell:** A cell whose complete end-of-life point was not observed during the test.
- **Anomaly score:** A signal that a measurement pattern differs from patterns learned by the model; it is not automatically a confirmed fault.
