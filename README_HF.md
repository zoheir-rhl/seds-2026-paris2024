---
title: Paris 2024 Olympics Analytics & ML
emoji: 🏅
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: mit
---

# Paris 2024 Olympics — Analytics & ML Dashboard

Gradio app with descriptive analytics (KPIs, maps, athlete profiles, schedules, venues),
an explainable medal-winner classifier and W&B monitoring.

Dataset: Kaggle `piterfm/paris-2024-olympic-summer-games`.
Missing data (photos, venue coordinates, most height/weight values) is explicitly labelled.

Set these Space secrets/variables for online W&B logging:
`WANDB_API_KEY`, `WANDB_PROJECT` (default `seds-2026-paris2024`), optional `WANDB_ENTITY`.

See the full repository README for details.
