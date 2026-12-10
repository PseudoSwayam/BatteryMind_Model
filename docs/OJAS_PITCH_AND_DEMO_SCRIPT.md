# OJAS Pitch and Live Demonstration Script

## Before the presentation

1. Start the API from the repository root: `\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000`.
2. Start the website in another terminal: `cd dashboard; npm run dev -- --host 127.0.0.1`.
3. Open `http://127.0.0.1:5173/`. Confirm the top status in Model Playground says **API ready**. Swagger is at `http://127.0.0.1:8000/docs` if needed.
4. The app is a single scrolling research showcase. Use the visible nav labels **Showcase**, **Model approach**, **Model Playground**, **Results**, **Research details**.
5. Best live case: dataset **MATR published124**, cell **2017-06-30:row001**, CPDT landmark **Cycle 100**. The cell is an observed-EOL cell and has at least 100 cycles. Its measured actual remaining time at cycle 100 is **200 cycles**.

## Live demonstration (about 4–5 minutes)

| Time | Website action | What to say | What the audience should observe |
|---|---|---|---|
| 0:00–0:30 | Open the **Showcase** section at the top. Point to the OJAS logo and “The Vitality of a Battery.” | “OJAS studies how battery health changes over cycles. It estimates present health and possible remaining cycles, and also checks whether the evidence should be trusted. This is a research prototype, not a vehicle BMS.” | A concise project introduction and the research-prototype label. |
| 0:30–1:05 | Click **Model approach**. Briefly show the model overview cards; open **Explore individual models** if more detail is useful. | “We compare simple and advanced models. Tree models are the strongest point-RUL baselines in our current tests. We also study a trajectory model and survival analysis so incomplete lifetimes are not discarded.” | The actual model descriptions, architecture diagram and method cards. |
| 1:05–2:20 | Click **Model Playground**. Under **Trained model**, choose **CPDT-RUL · degradation trajectory**. Under **Dataset**, choose **MATR published124**. Under **Battery cell**, choose **2017-06-30:row001 · EOL observed**. Choose **Cycle 100** as **Measured cycle / prediction landmark**, then click **Run prediction**. | “This is a real cell from the June 2017 MATR batch. Cycle 100 is the information cutoff. The model estimates future capacity and the cycle where it crosses the 0.88 Ah threshold. Because this cell later crossed the threshold, we can compare the estimate with its recorded remaining life.” | The result card shows the saved CPDT model output, the 0.88 Ah line and predicted capacity trajectory. A live API snapshot returned about **177.9 predicted cycles** against **200 actual cycles**; dropout-based spread is uncalibrated. The page then loads the same cell's saved OOF comparison: actual **200**, OOF prediction **172.97**, absolute error **27.03 cycles**. Live final-fit inference and held-out OOF prediction are different evaluation contexts; explain this distinction. The decision can show **VERIFY**, for example due to sensor quality/distribution shift evidence. |
| 2:20–3:00 | Stay on **Model Playground** and scroll to **04 · SensorTrust**. Change **Controlled fault** to **Temperature spike +15°C**; keep **Signal to inspect: Temperature · °C**; click **Run sensor check**. | “SensorTrust compares the original measured trace and a modified copy. The source curve can already contain irregularities, so the important part is what was present before injection and what increased after it—not treating every flag as newly caused.” | Original and modified signal lines, quality score and severity, baseline findings, newly increased findings, and the decision. The tested cell already has baseline SensorTrust flags; in one run the injected copy added increased temperature outlier/stuck findings. Do not present this as a clean sensor becoming faulty or as real-fault validation. |
| 3:00–4:00 | Click **Results**. Point to **Matched RUL benchmark**, **Hybrid head-to-head**, and **Hybrid paired uncertainty**. If present, show **Survival metrics** and **RUL intervals**. | “The fairest summary is landmark-specific. At 100 cycles, Random Forest has 38.89-cycle MAE; CPDT has 59.18. At 400 cycles, CPDT is 14.11 versus ExtraTrees at 14.97, but that small edge is not statistically resolved. The hybrid Ridge result is promising at 100 cycles, although its paired interval includes no improvement.” | Matched OOF comparison with cell counts and errors. Survival ranking, point RUL and conformal interval coverage are separately labeled. The nominal 90% interval is broad and based on nine calibration events per landmark. |
| 4:00–4:35 | Click **Research details**. Show the cohort and methodology/limitations sections. | “There are 124 cells, 43 observed EOLs and 81 right-censored cells. All observed events are from one batch, so we cannot claim that the model generalises to an unseen batch. The next work is better early-life accuracy, reliable uncertainty and new-domain evidence.” | Cohort, event/censor definitions and limitations, including missing cross-batch event validation. |
| 4:35–4:50 | Return to **Showcase** or pause at the page's final research summary. | “OJAS's value today is a transparent workflow for comparing estimates and deciding when their evidence is insufficient—not a claim that the research problem is solved.” | A clear, defensible closing message. |

### Strongest demo choice

- **Cell:** `2017-06-30:row001` (actual EOL observed; actual MATR record).
- **Landmark:** 100 cycles (model-supported, well within this cell's 300 measured cycle records; actual remaining time is 200 cycles).
- **Model:** CPDT-RUL degradation trajectory, because it shows the threshold-crossing curve and exposes the difference between live and held-out prediction.
- **Result to show:** canonical matched benchmark at cycle 100: RandomForest 38.89 MAE, ExtraTrees 39.19, CatBoost 40.80, hybrid Ridge 32.88 (paired interval crosses zero), CPDT 59.18. This is more useful than calling a single live sample “accurate.”

### Backup if live inference or API fails

Click **Model approach**, expand **Explore individual models**, and use the built-in held-out OOF example card or architecture output for an actual saved record. Explain that it is an offline example rather than live inference. Then use the **Results** section's saved evaluation snapshot if available. Do not claim a request succeeded when the playground reports the API is unavailable.

### Small wording guide

- Say “model estimate” and “dataset-recorded value,” not “guaranteed life.”
- Say “statistical anomaly flag,” not “confirmed battery fault.”
- Say “uncalibrated spread,” not “90% confidence,” for live CPDT curves.
- DeepSurv shows relative survival risk, not remaining cycles.

## Spoken project pitch (about 3–4 minutes)

“Hello, I’m presenting OJAS, a battery health and lifetime research platform.

The problem is that a battery does not fail all at once in a way we can read from one number. Its usable capacity changes over many charge and discharge cycles. A battery management system can report current voltage, current, temperature and estimated state of charge, but estimating how quickly a particular battery will continue to age is harder. The answer depends on its history, operating conditions and how much trustworthy evidence we have.

OJAS works with measured research data. It estimates State of Health, which is the current capacity relative to a reference, and Remaining Useful Life, which is the expected number of cycles until a defined end-of-life threshold. It also tests early-life cycle-life prediction. We keep these targets separate because predicting total life from the first 100 cycles is not the same as predicting remaining life at cycle 100.

One data challenge is that not every battery test reaches the end-of-life threshold before the experiment ends. Those cells are right-censored: we know they lasted at least as long as the recorded test, but not their exact failure cycle. OJAS includes those partial records in its survival analysis rather than calling the last measured cycle the failure.

The platform compares standard models—Ridge, Random Forest, Extra Trees, CatBoost and XGBoost—with research approaches. CPDT-RUL estimates a smooth underlying degradation path and finds where it crosses the dataset's capacity threshold. A PhysicsProtocol hybrid adds charging-protocol and voltage-capacity curve features. A multi-view model combines temporal, curve and operating-condition information. We don't assume that a more complex model is better; each is compared on held-out cells.

The current measured results are mixed, and that matters. On the canonical 124-cell MATR cohort, the best tabular model has between about 41 cycles MAE at the 50-cycle landmark and 15 cycles at 400 cycles. CPDT is worse at the earlier landmarks. At 400 cycles its MAE is 14.11, compared with 14.97 for Extra Trees, but that small difference is uncertain. The PhysicsProtocol Ridge head gives a lower point MAE at 100 cycles than the Random Forest baseline, but its cell-paired statistical interval includes no improvement. So we present that as a promising experiment, not a proven gain.

OJAS also considers whether its inputs deserve trust. SensorTrust checks missingness, outliers and drift in the archived measured curves. An out-of-distribution screen checks whether a feature profile is unusual relative to its calibration set. The evidence gate may return predict, flag, verify, abstain or recommend a diagnostic. These are research decision states; they are not safety certifications, and the synthetic fault tests are not real-world fault validation.

The website connects these components through a local FastAPI service. In the Model Playground, I can choose an actual MATR cell and landmark, run the saved model, inspect the predicted capacity path, and compare with a stored held-out prediction for that same cell. We clearly distinguish a final-fit live estimate from an out-of-fold score.

OJAS is a research proof of concept, not a production battery management system. The main limitations are that all 43 observed MATR end-of-life events are from one batch, the point estimates are based on a small event cohort, and live RUL uncertainty is not calibrated. The next steps are better early-life predictions, stronger calibration and evidence on a genuinely separate domain. The project's contribution today is a transparent, censor-aware and evidence-aware workflow that shows both what models predict and when their evidence is not yet strong enough.”

## Evidence sources

`docs/OJAS_MODEL_BENCHMARK.md`, `docs/OJAS_CPDT_RUL_VALIDATION.md`, `docs/OJAS_SURVIVAL_EVALUATION.md`, `docs/OJAS_UNCERTAINTY_CALIBRATION.md`, `docs/OJAS_OOD_SENSORTRUST_VALIDATION.md`; website controls in `dashboard/src/App.tsx` and `dashboard/src/components/ModelPlayground.tsx`; API in `api/main.py`; actual selected cell and point predictions in `results/metrics/cpdt_rul/cpdt_rul_oof_predictions.csv`.
