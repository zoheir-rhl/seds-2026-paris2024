# Demo video script (target: 5–7 minutes)

The recorded submission video `demo/paris2024_demo.mp4` (3:14) has an English voiceover and walks through the app tabs and the ML interactive UI, then clicks the “Open W&B run” link in the ML Predictor tab and browses the live public W&B monitoring run (inference metrics and log tables), the project workspace (runs/charts) and the Artifacts tab. A silent version (3:14, no audio, no subtitles) is kept as `demo/paris2024_demo_silent.mp4`. The app walkthrough can be rebuilt with `demo/record_demo.py` (set `DEMO_VOICE=1` to add an English voiceover + burned subtitles). Use the script below for a longer live presentation or a 5–7 minute recording.

Record in English (interface is English). Voiceover can be French if preferred.
Before recording, open a terminal in the project root and run:

```bash
source .venv/bin/activate
export WANDB_PROJECT="seds-2026-paris2024"
# Optional for online W&B demo:
# export WANDB_API_KEY="..." && export WANDB_ENTITY="..."
python app.py
```

Open `http://127.0.0.1:7860` in a browser (or the temporary share URL printed by `GRADIO_SHARE=1 python app.py`). Keep a second tab ready with the online W&B project: <https://forge.coreweave.com/wandb/zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes/seds-2026-paris2024>.

## 0:00–0:35 — Introduction & data

- “This is our Paris 2024 Olympic Games analytics and machine learning project.”
- Show the repository briefly: `app.py`, `train.py`, `features.py`, `sweep.yaml`, `model/`, `data/`.
- Mention data quality choices: 11,113 athletes, 18.5% medal winners; height missing as 0; weight 97% missing so not used; no photos in dataset → initials avatar; venue coordinates geocoded from OSM/Wikipedia and labelled as such.

## 0:35–1:40 — Tabs 1 & 2: KPIs, maps, hierarchy

1. On **Tab 1**, point out the 5 KPI cards, Medal Distribution donut and Top 10 standings.
2. Change the **Country (NOC)** filter to `USA` and/or **Sport** to `Swimming`; show all charts updating.
3. Toggle a **Medal type** checkbox (e.g. Gold only) to show dynamic filtering.
4. Go to **Tab 2**: show the choropleth, sunburst hierarchy (Continent → Country → Sport → Medal) and the two side-by-side grouped bar charts. Mention the ISO-3 reference table and `Other` for AIN/EOR.

## 1:40–2:35 — Tab 3: athlete profiles & distributions

1. Go to **Tab 3**, search an athlete in the dropdown (e.g. a known medallist such as `LEON Marchand` or type `USA`).
2. Show the profile card: name, NOC, age, height, weight, coach, disciplines, events, medals.
3. Point out the initials avatar and the explicit “Photo unavailable in dataset” label; show “Not available” for missing height/weight/coach.
4. Show the age violin plot, age box plot and gender distribution; mention they react to global filters.

## 2:35–3:20 — Tab 4: schedule & venue map

1. Go to **Tab 4**: show the Gantt/timeline; explain aggregation by discipline/day when >300 sessions.
2. Select one sport in the global filter to show individual sessions.
3. Show the venue map; mention coordinates are not in the Kaggle dataset and come from OSM Nominatim / Wikipedia (source note).

## 3:20–4:45 — Tab 5: ML prediction, confidence & explanation

1. Explain the target and leakage-free features: gender, NOC, sport, age, height (+ missing flag), delegation size/sports. Weight is display-only.
2. Set inputs: e.g. Female, FRA, Judo, age 27, height 168 → click **Predict medal probability**.
3. Show predicted outcome, medal probability, **confidence score**, threshold.
4. Show the explanation chart (occlusion Δ probability vs training baseline) and the positive/negative factors text.
5. Toggle “Height unknown / missing” and predict again to show the missing-data flag effect.
6. Click 👍 feedback; show the monitoring panel: predictions logged, latency, rolling mean probability, **PSI drift indicator**, feedback counts. Mention logs go to W&B and `model/inference_log.jsonl`.

## 4:45–6:00 — Training & W&B MLOps

1. In the app **Tab 5 · ML Medal Predictor**, click the **“Open W&B run”** link in the monitoring panel (as in the recorded video) to open the live monitoring run in W&B. Show the inference charts (queries, rolling mean probability vs reference, predicted medals, latency, feedback, drift PSI) and the inference/feedback log tables.
2. Open the W&B project workspace (entity `zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes`, project `seds-2026-paris2024`): runs for comparison and the 6 sweep trials (sweep `7jsg3kdj`), validation PR-AUC/recall/precision/F1/log-loss charts, monitoring runs.
3. Open the **Artifacts** tab: dataset and model artifacts (publicly accessible). Mention the Model Registry `paris2024` link (the registry page itself requires a W&B login; the public artifacts tab is shown instead).
4. Switch to terminal. Show `sweep.yaml` briefly and `model/metrics.json`: Logistic Regression vs Random Forest vs HistGradientBoosting on precision/recall/F1/PR-AUC; final tuned Random Forest PR-AUC = 0.760 (F1 0.681 at threshold 0.459) vs 0.185 baseline.
4. Explain imbalance handling: class weights + threshold tuned on validation; stratified 70/15/15 split; no leakage.
5. Explain mode selection: no API key hardcoded; online credentials come from environment or local credentials, otherwise the same script runs offline with `wandb` local runs.

## 6:00–6:30 — Deployment & wrap-up

- Show `README.md`, `deploy_hf.py --dry-run` output and mention Hugging Face Spaces deployment with `HF_TOKEN` / `HF_SPACE_ID`; secrets for W&B.
- Close with limitations: noisy target, no historical rankings, sparse weight, external reference tables labelled.
