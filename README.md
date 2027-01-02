# 🏅 Paris 2024 Olympic Games — Analytics & ML Dashboard

End-to-end project for the SEDS 2026 team assignment:

- **Descriptive analytics** in Gradio (KPIs, maps, athlete profiles, schedules, venues).
- **Machine learning** predicting whether an athlete wins a medal at Paris 2024.
- **MLOps** with Weights & Biases (runs, hyperparameter sweep, loss curves, dataset/model artifacts, Model Registry).
- **Live monitoring** of Gradio queries, predictions, latency, user feedback and prediction drift.

The interface and code are in English. All missing information in the dataset is explicitly labelled rather than invented.

### Submission deliverables

- **GitHub repository:** <https://github.com/zoheir-rhl/seds-2026-paris2024>
- **Live Gradio app:** <https://paris2024-olympics-ml.onrender.com> (opens `/app/`; free instance may take ~60–80 s to wake up)
- **Public W&B project:** <https://forge.coreweave.com/wandb/zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes/seds-2026-paris2024> (runs, sweep, loss curves, artifacts and live monitoring)
- **Demo video:** [`demo/paris2024_demo.mp4`](demo/paris2024_demo.mp4) (3:14, English voiceover: app tabs, ML UI, then clicks the “Open W&B run” link in the ML Predictor tab and walks through the public W&B monitoring run, project workspace and artifacts; silent alternative: [`demo/paris2024_demo_silent.mp4`](demo/paris2024_demo_silent.mp4), 3:14)

---

## 1. Dataset

Source: [Kaggle — Paris 2024 Olympic Summer Games](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games) (`piterfm/paris-2024-olympic-summer-games`).

Place the CSV files in `data/`. Main files used:

| File | Rows | Role |
|---|---:|---|
| `athletes.csv` | 11,113 | Athlete roster, demographics, physical data, profile fields |
| `medallists.csv` | 2,315 | Athletes who won at least one medal (target + profile medals) |
| `medals.csv` | 1,044 | One row per medal (country, sport, event, medal type) |
| `events.csv` | 329 | Event → sport mapping |
| `schedules.csv` | 3,895 | Session schedule with start/end timestamps and venues |
| `venues.csv` | 35 | Venue names, sports and dates |
| `nocs.csv` | 224 | NOC reference table |

### Data quality findings and explicit handling

| Missing / absent information | Finding | Visible solution |
|---|---|---|
| Height | 3 NaN + 6,032 zeros (0 means missing) → only 5,078 usable | Treated as missing, imputed in the model pipeline; `height_missing` flag feature; UI shows “Not available” |
| Weight | 5 NaN + 10,792 zeros → only 316 usable (~3%) | Shown in profile card as “Not available” when missing; **not used by the model** (stated in UI) |
| Coach | 2,891 missing (~26%) | Profile card shows “Not available (missing in dataset)” |
| Athlete photos | **No photo/image column in the dataset** | Initials avatar + explicit “Photo unavailable in dataset” label |
| Venue coordinates | **Not present in `venues.csv`** | Geocoded separately into `data/venue_coordinates.csv` with a `source` column (OpenStreetMap Nominatim ODbL for 33 venues, Wikipedia/Wikidata for 2); map note states coordinates are not from Kaggle |
| Continent | Not present in the dataset | Reference mapping `data/noc_reference.csv` (NOC → ISO-3 → continent) generated with `country_converter`; `AIN` and `EOR` mapped to `Other` |
| Malformed list values | 3 rows use unquoted brackets such as `[Athletics]` | `parse_list()` in `features.py` handles both normal lists and this malformed format |

> `data/venue_coordinates.csv` and `data/noc_reference.csv` are documented reference tables, not Kaggle data. `Le Bourget Sport Climbing Venue` is geocoded at the town centroid (approximation noted in the source table).

---

## 2. Project structure

```
.
├── app.py                  # Gradio analytics + ML + monitoring app
├── train.py                # Model comparison, sweep support, W&B logging, artifacts
├── compact_model.py        # Compact RF serving export (same predictions, low memory)
├── features.py             # Shared feature engineering (no target leakage)
├── monitoring.py           # Live inference monitoring (W&B + local JSONL fallback)
├── wandb_config.py         # Resolves W&B online/offline mode from env or ~/.netrc
├── sweep.yaml              # W&B hyperparameter sweep configuration
├── render.yaml             # Render Blueprint (free Python web service)
├── requirements.txt
├── README.md
├── README_HF.md            # Hugging Face Spaces README template (with YAML frontmatter)
├── deploy_hf.py            # Builds a Space staging folder and optionally uploads it
├── CHECKLIST.md            # Requirement checklist
├── DEMO_SCRIPT.md          # Demo video script (5–7 min live presentation)
├── demo/
│   ├── paris2024_demo.mp4         # Recorded 3:14 narrated demo (voiceover + W&B click-through walkthrough)
│   ├── paris2024_demo_silent.mp4  # Silent 2:20 alternative (no audio, no subtitles)
│   └── record_demo.py             # Script that rebuilds the app walkthrough with Playwright + ffmpeg
├── presentation/
│   ├── SEDS_2026_Paris2024_Slides.pptx  # 16-slide presentation with speaker notes (English)
│   ├── SEDS_2026_Paris2024_Slides.pdf   # PDF export
│   ├── build_slides.py     # Rebuilds the deck from project screenshots/metrics
│   └── assets/             # App screenshots used in the slides
├── .gitignore
├── data/                   # Kaggle CSVs + documented reference CSVs
└── model/
    ├── model.joblib        # Final trained scikit-learn pipeline (W&B artifact)
    ├── model_compact.joblib # Compact serving export loaded by app.py (~9 MB, no sklearn import)
    ├── metadata.json       # Features, defaults, threshold, reference drift distribution
    ├── metrics.json        # Final + comparison + sweep metrics
    ├── sweep_results.json  # Local sweep trials
    └── wandb_artifact_info.json
```

---

## 3. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 4. Machine learning task

**Target:** `medal_winner = 1` if the athlete's `code` appears in `medallists.csv`, else `0`.

- 11,113 athletes, **2,054 medal winners (18.48%)** → class imbalance.
- **No data leakage:** only pre-competition information is used:
  - categorical: `gender`, `country_code`, `sport` (primary discipline),
  - numeric: `age` at 26 July 2024, `height` (NaN if missing), `height_missing`,
    `delegation_size`, `delegation_num_sports` (computed from the entry roster only).
  - `medals.csv` / `medallists.csv` define the target only and are never features.
- **Split:** stratified 70% train / 15% validation / 15% test. The decision threshold is tuned on validation to maximize F1, then the selected model is refit on train+validation and evaluated once on the held-out test set.
- **Imbalance handling:** `class_weight="balanced"` (or `balanced_subsample` for Random Forest) + threshold tuning; metrics are precision, recall, F1 and **PR-AUC** (average precision), plus ROC-AUC, log loss and confusion matrix.
- **Models compared:** Logistic Regression, Random Forest, HistGradientBoosting.
- **Sweep:** `sweep.yaml` searches model type and hyperparameters (random search) optimizing validation PR-AUC.
- **Loss curves:** learning curves (train vs validation log loss) are logged to W&B for the comparison runs and the final run.

### Results (held-out test set, 1,667 athletes, 308 positives)

Model comparison (each model trained on the 70% train split, threshold tuned on validation):

| Model | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.376 | 0.672 | 0.483 | 0.388 |
| Random Forest | 0.547 | 0.662 | 0.599 | 0.650 |
| HistGradientBoosting | 0.525 | 0.578 | 0.550 | 0.603 |

Sweep best configuration (`random_forest`, `max_depth=24`, `n_estimators=200`, `min_samples_leaf=1`, validation PR-AUC **0.717**) refit on train+validation:

| Final model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Threshold |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest (final) | 0.680 | 0.682 | 0.681 | **0.760** | 0.893 | 0.459 |

For reference, predicting the majority class gives PR-AUC ≈ 0.185 (positive rate). At threshold 0.5 the final model reaches precision 0.732, recall 0.656 and F1 0.692.

> These metrics are from the online run saved in `model/metrics.json`. No result is fabricated.

### Run training

```bash
# Compare the 3 models, log runs, train final model and save artifacts
python train.py

# Hyperparameter sweep (6 trials) then final model with the best config
python train.py --sweep --trials 6

# Single model with custom hyperparameters
python train.py --model logistic --C 0.5
```

### Weights & Biases

Credentials are read **only from environment variables** (never hardcoded):

```bash
export WANDB_API_KEY="..."          # optional; if absent runs are offline
export WANDB_PROJECT="seds-2026-paris2024"
export WANDB_ENTITY="your-entity"   # optional
```

- W&B mode is resolved automatically: **online** when `WANDB_API_KEY` is set or credentials already exist locally (e.g. `~/.netrc` for the configured W&B server), otherwise **offline** (`WANDB_MODE` overrides this).
- In online mode, `python train.py --sweep` uses a real W&B Sweep (`wandb.sweep` + `wandb.agent`) with the search space from `sweep.yaml`; offline mode performs the same random search locally over the `sweep.yaml` space, logging every trial as an offline W&B run.
- Runs log config, validation/test metrics, confusion matrix, comparison table and loss-curve plots.
- The final run logs the **dataset artifact** (`paris2024-olympic-dataset`) and **model artifact** (`paris2024-medal-predictor`), creates/reuses the W&B Registry `paris2024`, and links both artifacts into the registry collections (`paris2024-olympic-dataset`, `paris2024-medal-predictor`).
- Online project used for this submission (**public**, verified anonymously without login):
  - Project (runs, charts, sweep trials, monitoring runs): <https://forge.coreweave.com/wandb/zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes/seds-2026-paris2024>
  - Dataset artifact: <https://forge.coreweave.com/wandb/zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes/seds-2026-paris2024/artifacts/dataset/paris2024-olympic-dataset/v0>
  - Model artifact: <https://forge.coreweave.com/wandb/zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes/seds-2026-paris2024/artifacts/model/paris2024-medal-predictor/v0>
  - Live monitoring run example (Gradio predictions logged from Render): <https://forge.coreweave.com/wandb/zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes/seds-2026-paris2024/runs/zorn6xh3>
  - Sweep: <https://forge.coreweave.com/wandb/zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes/seds-2026-paris2024/sweeps/7jsg3kdj>
  - Registry: <https://forge.coreweave.com/wandb/zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes-org/registry/paris2024> (requires a CoreWeave/W&B login for anonymous visitors; the linked artifacts are publicly viewable via the project Artifacts tab above)
  - Final run: `mz3xxvac` — monitoring run example: `wasczobo` / `zorn6xh3`
- Offline runs (if any) can be synced later with `wandb sync wandb/offline-run-*`.

---

## 5. Gradio application

```bash
python app.py
# open http://127.0.0.1:7860
```

### Global filters (top bar)

Multiselect **Country (NOC)**, multiselect **Sport**, and **Medal type** checkboxes (Gold/Silver/Bronze). Every change dynamically refreshes all analytical tabs and the athlete list.

### Tabs

1. **Overview & KPIs** — Total Athletes, Countries, Sports, Medals, Events; Medal Distribution donut; Top 10 Medal Standings bar chart.
2. **Global & Continental Analysis** — choropleth map of medals by country; sunburst hierarchy Continent → Country → Sport → Medal; side-by-side grouped bar charts for top 10 countries and continents.
3. **Athlete Performance & Profiles** — searchable athlete dropdown; profile card (full name, NOC, gender, age, height, weight, coach, disciplines, events, medals, initials avatar with explicit missing-photo label); age violin plot; age box plot by top 15 sports; gender distribution.
4. **Competition Arena & Schedule** — interactive Gantt/timeline of sessions (aggregated by discipline/day when >300 sessions, with a note); venue map (Plotly scatter map; uses `scatter_mapbox` when available, otherwise Plotly ≥7 MapLibre `scatter_map`) with coordinate-source note.
5. **ML Medal Predictor** — custom inputs (gender, NOC, sport, age, height + “height unknown”, weight display only); medal probability; predicted outcome; **confidence score**; occlusion-based explanation chart (Δ probability vs training baseline) and top positive/negative factors; thumbs up/down feedback; live monitoring panel.

### Explainability

The explanation is **model-agnostic occlusion**: each factor is replaced by the training baseline (mode/median) and the change in predicted probability is reported. Country includes delegation size/sports context. It explains the model's behavior, not causality.

---

## 6. Monitoring

Every prediction logs:

- query features, probability, predicted class, latency (ms),
- rolling mean probability vs reference training mean,
- **prediction drift** via PSI (Population Stability Index) between the last 50 predicted probabilities and the training score distribution stored in `model/metadata.json` (PSI < 0.1 stable, 0.1–0.2 moderate, ≥ 0.2 high),
- user feedback (👍 / 👎) with the query id.

Logs go to the W&B run created by the app (`job_type="inference-monitoring"`) and to a local fallback `model/inference_log.jsonl`. W&B mode follows the same automatic rule as training (env key or local credentials → online, otherwise offline). On Hugging Face Spaces, add `WANDB_API_KEY` as a Space secret to enable online monitoring. To create a temporary shareable Gradio URL locally, run `GRADIO_SHARE=1 python app.py`.

---

## 7. Deployment on Hugging Face Spaces

See `README_HF.md` for the Space frontmatter. Quick preparation:

```bash
# 1) Build a clean staging folder (no venv, no wandb offline runs)
python deploy_hf.py --dry-run

# 2) Upload to a Gradio Space (requires huggingface_hub and a token with write access)
pip install huggingface_hub
export HF_TOKEN="hf_..."
export HF_SPACE_ID="your-username/paris2024-olympics-ml"
python deploy_hf.py
```

Or manually create a Gradio Space and push the contents of `hf_space_build/` (generated by `--dry-run`), renaming `README_HF.md` to `README.md` (the script already does this in the staging folder). Add `WANDB_API_KEY`, `WANDB_PROJECT`, `WANDB_ENTITY` as Space secrets/variables for online tracking. The app loads the committed `data/` and `model/` files; `train.py` is not needed at runtime.

> **Note:** Hugging Face currently answers **402 Payment Required** when creating a Gradio Space on the free `cpu-basic` tier; a PRO subscription is required. Static Spaces cannot run this Python app. Render (below) is the free alternative.

### Render (free web service)

The repository includes `render.yaml` (Blueprint). It defines a free Python web service (`512 MB` RAM) that runs `python app.py`, listens on Render's `$PORT` (handled in `app.py`), uses `/healthz` as health check, and configures online W&B monitoring (`WANDB_MODE=online`, `WANDB_PROJECT`, `WANDB_ENTITY`, `WANDB_BASE_URL`). The secret `WANDB_API_KEY` is added only in the Render dashboard's Environment settings (never committed); if the key is missing, monitoring still logs locally to `model/inference_log.jsonl`.

`app.py` serves the app through a small **FastAPI wrapper**:

- `/` → tiny landing page (~1 KB) that immediately redirects the browser to `/app/`
- `/healthz` → instant JSON `{"status": "ok"}` used by Render's health check
- `/robots.txt` → 24-byte static response
- `/app/` → the full Gradio dashboard (mounted with `gr.mount_gradio_app`, same features and API under `/app/gradio_api/...`)

Render-specific fixes included:

- **Startup probe:** on Render/PaaS (`RENDER` or `PORT` set) `app.py` skips Gradio's localhost reachability probe, which could hang/fail on container networking; locally it probes `127.0.0.1` instead of `localhost` (IPv6 `::1` issue).
- **Memory:** the initial deployment exceeded Render's 512 MB limit when loading the full scikit-learn Random Forest pipeline (~345 MB RSS before the server even started, then OOM under load). `app.py` now loads `model/model_compact.joblib` (exported by `train.py` / `compact_model.py`, validated to reproduce `model.joblib` probabilities to ~1e-15) and disables Gradio SSR (`ssr_mode=False`). Measured locally in Render-like mode: **228 MB RSS at startup, ~250 MB after full dashboard load + ML prediction**, i.e. half the free-tier limit. `model/model.joblib` remains the training artifact and automatic fallback. `render.yaml` also pins BLAS/OpenMP threads to 1.
- **Health check / port scan timeout:** Render's HTTP probe times out after 5 s. Gradio 6 serves its index page as a single ~3 MB HTML document that takes ~0.8–1.2 s even on a fast local CPU (and >5 s on Render's free 0.1-CPU instance), so `/` both failed the health check and could not be detected quickly. With the wrapper, `/healthz` answers in ~5 ms locally (15 bytes), while Gradio remains at `/app/`.

1. Create an account on <https://render.com> and sign in with GitHub (`zoheir-rhl`).
2. **New → Blueprint** → select `zoheir-rhl/seds-2026-paris2024` → **Apply**.
3. Render installs `requirements.txt` and starts `python app.py`; the live public URL of this project is <https://paris2024-olympics-ml.onrender.com> (the dashboard is served at `/app/`; `/` redirects there automatically).
4. Free tier notes: the service sleeps after ~15 min of inactivity (first request after sleep can take ~60–80 s to wake up) and the filesystem is ephemeral, so the local monitoring log resets on redeploy/restart.
5. Online W&B monitoring on Render is configured in `render.yaml` (`WANDB_MODE=online`, `WANDB_PROJECT=seds-2026-paris2024`, `WANDB_ENTITY=zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes`, `WANDB_BASE_URL=https://api.forge.coreweave.com`). Add **`WANDB_API_KEY`** as a secret environment variable in the Render service's **Environment** settings so the deployed app can log predictions and feedback to W&B; without the key it falls back to the local JSONL log.

---

## 8. Limitations to mention in the presentation

- The model uses only pre-competition features available in the dataset; no historical results or world rankings are included.
- Weight is too sparse (~3% valid) to be a useful feature.
- PR-AUC/F1 are modest because many strong athletes lose in single-elimination formats and team events; the target is inherently noisy.
- The final Logistic/GB models were weaker than the tuned Random Forest; the sweep selected Random Forest (validation PR-AUC 0.717, test PR-AUC 0.760).
- Venue coordinates and continents come from documented external reference tables (not Kaggle), clearly labelled in the UI and repository.

---

## 9. Demo video

- Primary video matching the assignment brief: `demo/paris2024_demo.mp4` (3:14, 1280×720, H.264 + AAC, **English voiceover**, no burned subtitles). It walks through the app tabs and the ML prediction/explanation/monitoring UI, then clicks the **“Open W&B run” link in the ML Predictor tab** and walks through the live public **W&B monitoring run** (inference metrics and log tables), the **project workspace** (runs list and validation charts) and the **Artifacts** tab (dataset and model artifacts).
- Silent alternative (no audio track, no subtitles): `demo/paris2024_demo_silent.mp4` (3:14).
- To rebuild the app walkthrough (app must be running on port 7860):
  ```bash
  GRADIO_SHARE=1 python app.py &
  python demo/record_demo.py
  ```
  The script's default output is silent with no subtitles. Set `DEMO_VOICE=1` to also generate an English flite voiceover, burn subtitles and write `paris2024_demo.srt` (requires ffmpeg with flite + libass).
  Requires Playwright (`playwright install ffmpeg`) and Chrome at `/usr/bin/google-chrome` (override with `CHROME_PATH`). The published narrated video also includes real Playwright screen captures of the public W&B project/artifacts/monitoring pages.

### Presentation slides

- Deck: `presentation/SEDS_2026_Paris2024_Slides.pptx` (16 slides, English, speaker notes on every slide) and `presentation/SEDS_2026_Paris2024_Slides.pdf`.
- Covers: dataset & missing-data handling, architecture, the 5 app tabs (with real screenshots), ML task and results, W&B MLOps/sweep/registry, live monitoring & drift, Render deployment, limitations, links.
- Replace the `[Name 1] … [Name 4]` placeholders on the title and closing slides with the team members, then present using `DEMO_SCRIPT.md` as a run-through.
- Rebuild with `.venv/bin/python presentation/build_slides.py` (requires `python-pptx`) and export PDF with LibreOffice.

## 10. Status of online actions

- **W&B online:** done and verified anonymously without login — the public project page shows the runs list and charts (35 runs at the time of recording), the Artifacts tab exposes the dataset/model/history artifacts, and monitoring runs (including the one opened from the ML Predictor link in the demo video, run `qplo5qxx`) show inference charts and summary metrics. Model Registry links still require a W&B/CoreWeave login for anonymous visitors.
- **Hugging Face Spaces upload:** attempted with the team account `zoheir31` and the prepared `hf_space_build/` folder. The Hugging Face API returned **402 Payment Required**: Gradio and Docker Spaces on `cpu-basic` now require a Hugging Face PRO subscription (only Static Spaces remain free). The Space was therefore not created; `deploy_hf.py` is ready to publish it as soon as the account has PRO or another hosting option is chosen.
- **Render deployment:** ✅ **live** at <https://paris2024-olympics-ml.onrender.com> (redirects to `/app/`). Deployed from GitHub `main` (Blueprint, free plan) — status *Deploy succeeded*. `/` serves the tiny landing page (~1 KB, <1 s), `/healthz` returns `{"status":"ok"}` and the full Gradio dashboard is at `/app/`. Verified end-to-end from the public URL: page HTTP 200, Gradio API connected, `/predict_medal` returned a prediction, and online queries are logged to the public W&B monitoring run. Earlier failed attempts were caused by Render's startup localhost probe (fixed), the 512 MB memory limit (fixed with the compact serving model + SSR off) and the 5-second health check / port scan timing out on Gradio's ~3 MB `/` page (fixed by the FastAPI wrapper). Note: the free instance spins down after ~15 min of inactivity, so the first request can take ~60–80 s to wake it up.
- **Temporary public demo URL:** `GRADIO_SHARE=1 python app.py` prints a `*.gradio.live` URL valid for up to one week (best effort). It is not a permanent link.
