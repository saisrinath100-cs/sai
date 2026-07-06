# ER Wait Time Predictor — Live Demo

Ready to run tonight, no retraining needed — `model_bundle.pkl` is already trained.

## To run (on your Mac):
```
cd dashboard
pip install -r requirements.txt
streamlit run app.py
```
This opens the dashboard in your browser (usually `http://localhost:8501`). Have this running and ready **before** you start recording, so you can switch to it at Slide 11 with no load delay — matching your video script.

## What's inside
- `app.py` — the Streamlit dashboard (patient intake form → prediction → recommendation → explainability chart)
- `model_bundle.pkl` — the trained model + feature importances, pre-computed so the demo loads instantly
- `train_model.py` — the script that produced `model_bundle.pkl`, kept for transparency/reproducibility (not needed to run the demo)
- `requirements.txt` — Python packages needed

## Model, trained on your actual cleaned dataset (114,876 visits)
Only features known at or before triage were used — no leakage from post-visit fields (IV, imaging, procedures, diagnoses, specialist-on-duty).

| Model | MAE | R² |
|---|---|---|
| Ridge (baseline) | 37.3 min | 0.030 |
| Tuned HistGradientBoosting | 31.8 min | 0.294 |

**Note:** these numbers come from your actual uploaded dataset, run just now — they differ from both your report (13,272-row 2022-only subset) and your video script (146K-row placeholder figures). Worth deciding which numbers to say out loud in the video so your report, script, and live demo all agree. Happy to help reconcile before you record.

## Demo tips (3 patient profiles to try, echoing your script)
1. **Elderly, high-risk**: Age 72, Urgent triage, 2+ chronic conditions, peak hour → should trigger the re-check recommendation.
2. **Young walk-in, minor injury**: Age 22, Semi-urgent, no chronic conditions, off-peak → should come back "normal range."
3. **Ambulance arrival, Immediate triage**: any age → typically short predicted wait, illustrating the model correctly prioritizing critical cases.
