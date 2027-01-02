# Requirement checklist — SEDS 2026 Team Project

Status legend: ✅ done and verified locally · ⚠️ done locally, online action required from the team · ❌ not possible / not provided by dataset

## 1. Dataset & preparation

| Requirement | Status | Evidence / note |
|---|---|---|
| Kaggle dataset `piterfm/paris-2024-olympic-summer-games` in `data/` | ✅ | 14 CSV + `results/` inspected before coding |
| Inspect columns and missing values | ✅ | Documented in README §1 and final report |
| No invented data | ✅ | Missing photos/coordinates/height/weight explicitly labelled; external reference tables have a `source` column |
| Document missing data workaround | ✅ | Initials avatar; geocoded venues (`data/venue_coordinates.csv`); NOC→continent reference (`data/noc_reference.csv`); height missing flag; weight not used |

## 2. Machine learning (`train.py`)

| Requirement | Status | Evidence / note |
|---|---|---|
| Predict whether an athlete wins a medal | ✅ | `medal_winner` target, 2,054 / 11,113 positives (18.5%) |
| Compare at least 2 models | ✅ | Logistic Regression, Random Forest, HistGradientBoosting |
| Handle class imbalance | ✅ | `class_weight="balanced"` / `balanced_subsample` + F1-optimal threshold on validation |
| Avoid data leakage | ✅ | Pre-competition features only; medals/medallists only define target; stratified 70/15/15 split |
| Report precision, recall, F1, PR-AUC | ✅ | Logged in W&B and saved in `model/metrics.json` |
| Reproducible training script | ✅ | `python train.py`; shared feature code in `features.py` |

## 3. W&B MLOps

| Requirement | Status | Evidence / note |
|---|---|---|
| Runs / experiment tracking | ✅ online | Project `seds-2026-paris2024` on the configured W&B server; final run `mz3xxvac`, monitoring run example `wasczobo` |
| Hyperparameter sweep (`sweep.yaml`) | ✅ online | Real `wandb.sweep` + `wandb.agent`, 6 trials, sweep `7jsg3kdj`; best config Random Forest (`max_depth=24`, `n_estimators=200`) val PR-AUC 0.717 |
| Loss curves | ✅ | Learning curves (train/val log loss) logged to W&B for comparison and final runs |
| Dataset artifact | ✅ online + registry | `paris2024-olympic-dataset:v0` linked to registry collection `paris2024-olympic-dataset` |
| Final model artifact + Model Registry | ✅ online + registry | `paris2024-medal-predictor:v0` linked to registry collection `paris2024-medal-predictor` (aliases `latest`, `best`) |
| Public W&B project link | ✅ verified anonymously | <https://forge.coreweave.com/wandb/zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes/seds-2026-paris2024> (runs, charts, sweep and monitoring runs visible without login) |
| Public artifacts / monitoring links | ✅ verified anonymously | Artifacts tab: <https://forge.coreweave.com/wandb/zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes/seds-2026-paris2024/artifacts/dataset/paris2024-olympic-dataset/v0> · monitoring run: <https://forge.coreweave.com/wandb/zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes/seds-2026-paris2024/runs/zorn6xh3> |
| Model Registry link | ✅ (login required for anonymous visitors) | <https://forge.coreweave.com/wandb/zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes-org/registry/paris2024> — redirects anonymous visitors to CoreWeave login; artifacts remain publicly viewable in the project Artifacts tab |

## 4. Gradio app (`app.py`)

| Requirement | Status | Evidence / note |
|---|---|---|
| Global filters NOC / Sport / Medal type updating all tabs | ✅ | Top bar, `.change` triggers `update_all` for all analytical outputs |
| Tab 1 KPIs (Athletes, Countries, Sports, Medals, Events) | ✅ | `kpi_html` |
| Tab 1 Medal Distribution donut | ✅ | Plotly donut |
| Tab 1 Top 10 Medal Standings bar chart | ✅ | Plotly stacked bar |
| Tab 2 Choropleth map of medals by country | ✅ | Plotly choropleth with ISO-3 reference mapping |
| Tab 2 Medal hierarchy Continent → Country → Sport → Medal | ✅ | Plotly sunburst |
| Tab 2 side-by-side grouped bar charts | ✅ | Top 10 countries + continents in a row |
| Tab 3 athlete search / dropdown | ✅ | Searchable dropdown |
| Tab 3 profile card (name, NOC, height, weight, coach, disciplines, image) | ✅ | Initials avatar with explicit “Photo unavailable in dataset” label |
| Tab 3 age violin / box plots | ✅ | Violin by gender + box by top 15 sports |
| Tab 3 interactive gender distribution | ✅ | Donut updates with filters |
| Tab 4 Gantt / timeline of schedules | ✅ | Plotly timeline, aggregated by discipline/day if >300 sessions |
| Tab 4 interactive Paris venue map (scatter mapbox) | ✅ | `scatter_mapbox` if available, Plotly 7 MapLibre `scatter_map` fallback; source note |
| Tab 5 ML interactive inference UI | ✅ | Gender, NOC, sport, age, height (+ unknown flag), weight display-only |
| Confidence score | ✅ | Probability of predicted class + medal probability + threshold |
| Explanation of prediction | ✅ | Occlusion Δ-probability chart + positive/negative factors text |
| Monitoring: queries, predictions, latency, feedback, drift | ✅ | W&B run + local `model/inference_log.jsonl`; PSI drift indicator in UI |

## 5. Deliverables & deployment

| Requirement | Status | Evidence / note |
|---|---|---|
| `app.py`, `train.py`, `sweep.yaml`, `requirements.txt`, `README.md`, `.gitignore`, `data/`, `model/` | ✅ | All present |
| API keys not hardcoded | ✅ | Only environment variables (`WANDB_API_KEY`, `HF_TOKEN`, etc.) |
| README documentation | ✅ | `README.md` (English) |
| Hugging Face Spaces preparation | ✅ ready / ❌ upload blocked | `README_HF.md`, `deploy_hf.py --dry-run` staging OK; upload attempted with account `zoheir31` but Hugging Face returned **402 Payment Required** (Gradio/Docker Spaces on `cpu-basic` require a PRO subscription; only Static Spaces are free) |
| GitHub repository | ✅ | <https://github.com/zoheir-rhl/seds-2026-paris2024> (`main`) |
| Render deployment configuration | ✅ deployed | `render.yaml` Blueprint (free Python web service, `$PORT` support, health check `/healthz`, online W&B monitoring with non-secret `WANDB_*` vars in `render.yaml` and `WANDB_API_KEY` as dashboard secret, `PYTHONUNBUFFERED=1`, 1 BLAS/OMP thread); `app.py` wraps Gradio in FastAPI: tiny landing at `/` (instant), `/healthz` JSON (~5 ms), dashboard mounted at `/app/`; startup probe fix + compact serving model (`model/model_compact.joblib`, `ssr_mode=False`) → ~250 MB RSS after full load + prediction (limit 512 MB); deployed from `main` — status *Deploy succeeded*; public URL verified (`/` 200, `/healthz` OK, `/app/` 200, `/predict_medal` OK) |
| Live Gradio app public link | ✅ permanent | <https://paris2024-olympics-ml.onrender.com> (redirects to `/app/`); free instance sleeps after ~15 min inactivity, first request then takes ~60–80 s to wake up. Temporary fallback: `GRADIO_SHARE=1 python app.py` → `*.gradio.live` |
| Project video demo (voiceover) | ✅ generated | `demo/paris2024_demo.mp4` (3:14, English voiceover): walks through the app tabs and ML prediction/explanation/feedback/monitoring UI, then clicks the “Open W&B run” link in the ML Predictor tab and browses the public W&B monitoring run (inference metrics and log tables), project workspace (runs/charts) and Artifacts tab. Silent alternative: `demo/paris2024_demo_silent.mp4` (3:14); script in `DEMO_SCRIPT.md` |
| Presentation slides | ✅ ready / replace names | `presentation/SEDS_2026_Paris2024_Slides.pptx` + `.pdf` (16 slides, English, speaker notes, real app screenshots/metrics); replace `[Name 1..4]` placeholders with team members |
