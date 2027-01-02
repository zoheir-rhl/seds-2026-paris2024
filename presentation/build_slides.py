#!/usr/bin/env python3
"""Build the SEDS 2026 Paris 2024 project presentation (PPTX).

Reads only committed project artifacts/screenshots; no fabricated numbers.
Run: .venv/bin/python presentation/build_slides.py
"""
from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "SEDS_2026_Paris2024_Slides.pptx"
ASSETS = ROOT / "assets"

NAVY = RGBColor(0x14, 0x21, 0x3D)
DARK = RGBColor(0x1F, 0x2A, 0x3A)
ORANGE = RGBColor(0xE8, 0x5D, 0x04)
ORANGE_SOFT = RGBColor(0xFF, 0xF1, 0xE6)
BLUE = RGBColor(0x1F, 0x3B, 0x73)
GRAY = RGBColor(0x5B, 0x67, 0x77)
LIGHT = RGBColor(0xF4, 0xF7, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xDD, 0xE4, 0xEE)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
RED = RGBColor(0xC6, 0x28, 0x28)

FONT = "Calibri"
W, H = 13.333, 7.5


def rgb_hex(c: RGBColor) -> str:
    return f"#{c}"


def add_text(slide, x, y, w, h, text, size=14, bold=False, color=DARK,
             align=PP_ALIGN.LEFT, italic=False, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    f = run.font
    f.name = FONT
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color
    return box


def add_bullets(slide, x, y, w, h, items, size=13, color=DARK, space=7,
                bullet_color=ORANGE, head_color=NAVY):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    first = True
    for item in items:
        if isinstance(item, tuple):
            head, rest = item
        else:
            head, rest = None, item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(space)
        p.line_spacing = 1.05
        r0 = p.add_run()
        r0.text = "▪  "
        r0.font.name = FONT
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = bullet_color
        if head:
            r1 = p.add_run()
            r1.text = head
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = head_color
        r2 = p.add_run()
        r2.text = rest
        r2.font.name = FONT
        r2.font.size = Pt(size)
        r2.font.color.rgb = color
    return box


def add_rect(slide, x, y, w, h, fill=WHITE, line=BORDER, radius=True,
             line_width=1.0):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius:
        try:
            shp.adjustments[0] = 0.06
        except Exception:
            pass
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_width)
    shp.shadow.inherit = False
    return shp


def add_chrome(slide, number, total, title, kicker="SEDS 2026 · Paris 2024 Olympics"):
    # top accent line
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(W), Inches(0.09))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ORANGE
    bar.line.fill.background()
    add_text(slide, 0.55, 0.28, 9.0, 0.28, kicker.upper(), size=10.5, bold=True, color=ORANGE)
    add_text(slide, 0.55, 0.55, 12.2, 0.62, title, size=27, bold=True, color=NAVY)
    # footer
    add_text(slide, 0.55, 7.12, 9.0, 0.24,
             "Paris 2024 Olympics — Analytics & ML Dashboard  ·  github.com/zoheir-rhl/seds-2026-paris2024",
             size=9, color=GRAY)
    add_text(slide, 11.9, 7.12, 0.9, 0.24, f"{number} / {total}", size=9, color=GRAY, align=PP_ALIGN.RIGHT)


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def add_image(slide, path, x, y, w, h):
    # white card with thin border behind image
    add_rect(slide, x - 0.06, y - 0.06, w + 0.12, h + 0.12, fill=WHITE, line=BORDER)
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))


def add_metric_card(slide, x, y, w, h, value, label, accent=ORANGE, sub=None):
    add_rect(slide, x, y, w, h, fill=WHITE, line=BORDER)
    add_text(slide, x + 0.18, y + 0.14, w - 0.36, 0.24, label.upper(), size=9.5, bold=True, color=GRAY)
    add_text(slide, x + 0.18, y + 0.38, w - 0.36, 0.5, value, size=24, bold=True, color=NAVY)
    if sub:
        add_text(slide, x + 0.18, y + 0.92, w - 0.36, 0.3, sub, size=9.5, color=GRAY)


def build():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    blank = prs.slide_layouts[6]
    total = 16

    # ---------- 1. Title ----------
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(W), Inches(H))
    bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
    accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.75), Inches(1.05), Inches(0.09), Inches(2.5))
    accent.fill.solid(); accent.fill.fore_color.rgb = ORANGE; accent.line.fill.background()
    add_text(s, 1.05, 1.0, 11.4, 0.4, "SEDS 2026 · TEAM PROJECT", size=13, bold=True, color=ORANGE)
    add_text(s, 1.05, 1.5, 11.4, 1.5, "Paris 2024 Olympics\nAnalytics & ML Dashboard", size=42, bold=True, color=WHITE)
    add_text(s, 1.05, 3.35, 11.4, 0.45,
             "Descriptive analytics  ·  Explainable medal-winner ML  ·  W&B MLOps  ·  Live monitoring",
             size=15.5, color=RGBColor(0xD7, 0xDF, 0xEC))
    add_text(s, 1.05, 4.35, 11.4, 0.32, "Team members", size=10.5, bold=True, color=ORANGE)
    add_text(s, 1.05, 4.68, 11.4, 0.45,
             "[Name 1]  ·  [Name 2]  ·  [Name 3]  ·  [Name 4]",
             size=16, bold=True, color=WHITE)
    add_text(s, 1.05, 5.3, 11.4, 0.3, "Replace the placeholders with the team names before presenting.",
             size=10.5, italic=True, color=RGBColor(0xA9, 0xB6, 0xCB))
    links = [
        "GitHub   github.com/zoheir-rhl/seds-2026-paris2024",
        "Live app   paris2024-olympics-ml.onrender.com",
        "Video   demo/paris2024_demo.mp4",
    ]
    y = 6.15
    for line in links:
        add_text(s, 1.05, y, 11.4, 0.28, line, size=11, color=RGBColor(0xD7, 0xDF, 0xEC))
        y += 0.3
    add_notes(s, "Introduction (30 s): We built an end-to-end analytics and machine learning project "
                 "on the Kaggle Paris 2024 Olympic dataset, with a Gradio dashboard, a leak-free "
                 "medal-winner classifier tracked in W&B, online monitoring, and a public deployment on Render.")

    # ---------- 2. What we built ----------
    s = prs.slides.add_slide(blank)
    add_chrome(s, 2, total, "What we built — one end-to-end project")
    cards = [
        ("01", "Analytics dashboard", "Global filters (NOC, sport, medal type) driving 5 tabs: KPIs, maps, athlete profiles, schedules and venues.", BLUE),
        ("02", "Explainable ML", "Random Forest predicts whether an athlete wins a medal, with confidence score and occlusion-based explanation.", ORANGE),
        ("03", "MLOps with W&B", "Experiment tracking, 6-trial hyperparameter sweep, loss curves, dataset/model artifacts and Model Registry.", RGBColor(0x6A, 0x4C, 0x93)),
        ("04", "Live monitoring & deployment", "Queries, predictions, latency, feedback and PSI drift logged to W&B; public app on Render (free tier).", GREEN),
    ]
    x = 0.55
    for num, title, body, color in cards:
        add_rect(s, x, 1.55, 2.98, 4.7, fill=WHITE, line=BORDER)
        add_rect(s, x, 1.55, 2.98, 0.1, fill=color, line=None, radius=False)
        add_text(s, x + 0.22, 1.85, 2.55, 0.5, num, size=26, bold=True, color=color)
        add_text(s, x + 0.22, 2.45, 2.55, 0.75, title, size=16, bold=True, color=NAVY)
        add_text(s, x + 0.22, 3.3, 2.55, 2.5, body, size=12, color=DARK)
        x += 3.1
    add_rect(s, 0.55, 6.48, 12.23, 0.46, fill=LIGHT, line=None)
    add_text(s, 0.75, 6.56, 11.8, 0.3,
             "Dataset: Kaggle piterfm/paris-2024-olympic-summer-games  ·  11,113 athletes  ·  45 sports  ·  206 NOCs  ·  11,113 → 2,054 medal winners (18.48%)",
             size=11, bold=True, color=NAVY)
    add_notes(s, "Overview (25 s): Four blocks — the Gradio dashboard, the ML model with explanations, "
                 "the W&B MLOps workflow, and live monitoring + deployment. All numbers in this deck come from the committed artifacts.")

    # ---------- 3. Dataset & data quality ----------
    s = prs.slides.add_slide(blank)
    add_chrome(s, 3, total, "Dataset & data quality — missing data handled honestly")
    stats = [("11,113", "athletes", None), ("2,054", "medal winners", "18.5% of athletes"), ("45", "sports", None), ("206", "NOCs", None), ("1,044", "medals", None), ("329", "events", None)]
    x = 0.55
    for val, lab, sub in stats:
        add_metric_card(s, x, 1.5, 1.9, 1.22, val, lab, sub=sub)
        x += 2.02
    add_text(s, 0.55, 2.98, 5.9, 0.3, "Missing / absent information", size=13, bold=True, color=NAVY)
    rows = [
        ("Height", "3 NaN + 6,032 zeros → only 5,078 usable", "Treated as missing; height_missing flag"),
        ("Weight", "5 NaN + 10,792 zeros → only 316 usable (3%)", "Shown as “Not available”; NOT used by model"),
        ("Coach", "2,891 missing (~26%)", "Profile shows “Not available (missing in dataset)”"),
        ("Athlete photos", "No photo column in the dataset", "Initials avatar + explicit “Photo unavailable” label"),
    ]
    y = 3.32
    for name, finding, solution in rows:
        add_rect(s, 0.55, y, 7.35, 0.68, fill=WHITE, line=BORDER)
        add_text(s, 0.7, y + 0.08, 1.45, 0.25, name, size=10.5, bold=True, color=ORANGE)
        add_text(s, 0.7, y + 0.34, 3.15, 0.25, finding, size=9.5, color=DARK)
        add_text(s, 4.0, y + 0.2, 3.75, 0.32, solution, size=9.5, color=NAVY)
        y += 0.75
    add_rect(s, 8.15, 2.98, 4.63, 3.75, fill=ORANGE_SOFT, line=RGBColor(0xF6, 0xC9, 0x9F))
    add_text(s, 8.38, 3.16, 4.2, 0.3, "Documented external references", size=12, bold=True, color=NAVY)
    add_bullets(s, 8.38, 3.55, 4.15, 2.95, [
        ("Venue coordinates: ", "OSM Nominatim (33 venues) + Wikipedia/Wikidata (2); not in Kaggle — source column in data/venue_coordinates.csv"),
        ("Continent mapping: ", "data/noc_reference.csv (NOC → ISO-3 → continent)"),
        ("AIN / EOR: ", "mapped to “Other”"),
        ("Malformed lists: ", "3 rows with [Sport] handled by parse_list()"),
    ], size=10.5, space=5)
    add_text(s, 0.55, 6.78, 11.5, 0.25,
             "No value is invented: missing fields are explicitly labelled in data, code and UI.",
             size=10.5, italic=True, color=GRAY)
    add_notes(s, "Data (35 s): 11,113 athletes, 18.5% medal winners. The dataset has many zeros that mean missing: "
                 "height only usable for 5,078 athletes and weight for 316, so weight is display-only. There are no photos, "
                 "and venue coordinates/continents are documented external references with a source column — never presented as Kaggle data.")

    # ---------- 4. Pipeline architecture ----------
    s = prs.slides.add_slide(blank)
    add_chrome(s, 4, total, "Architecture — from raw CSV to live monitored app")
    steps = [
        ("Data", "Kaggle CSVs + documented reference tables\n(data/, 14 CSV + results/)", BLUE),
        ("Features", "features.py — leak-free pre-competition features\nsplit 70/15/15", BLUE),
        ("Training", "train.py — LR / RF / HistGradientBoosting\nsweep.yaml (6 trials)", ORANGE),
        ("MLOps", "W&B runs, loss curves, dataset + model artifacts\nModel Registry (latest, best)", RGBColor(0x6A, 0x4C, 0x93)),
        ("Serving", "app.py — Gradio 5 tabs\nFastAPI wrapper + compact RF model", GREEN),
        ("Monitoring", "monitoring.py — queries, latency,\nfeedback, PSI drift → W&B + JSONL", GREEN),
    ]
    x = 0.55
    y = 2.05
    bw, bh = 1.86, 1.95
    for i, (title, body, color) in enumerate(steps):
        add_rect(s, x, y, bw, bh, fill=WHITE, line=BORDER)
        add_rect(s, x, y, bw, 0.09, fill=color, line=None, radius=False)
        add_text(s, x + 0.14, y + 0.22, bw - 0.28, 0.3, f"0{i+1}", size=13, bold=True, color=color)
        add_text(s, x + 0.14, y + 0.55, bw - 0.28, 0.32, title, size=14, bold=True, color=NAVY)
        add_text(s, x + 0.14, y + 0.95, bw - 0.28, 0.95, body, size=9.5, color=DARK)
        if i < len(steps) - 1:
            add_text(s, x + bw - 0.02, y + 0.72, 0.32, 0.35, "→", size=18, bold=True, color=ORANGE, align=PP_ALIGN.CENTER)
        x += 2.08
    add_rect(s, 0.55, 4.45, 12.23, 1.05, fill=LIGHT, line=None)
    add_text(s, 0.78, 4.58, 11.8, 0.3, "Deployment", size=12, bold=True, color=NAVY)
    add_text(s, 0.78, 4.93, 11.8, 0.42,
             "GitHub → Render free web service (512 MB)  ·  / → landing redirect to /app/  ·  /healthz → JSON probe  ·  "
             "compact serving model (~9 MB) with identical predictions to the sklearn pipeline",
             size=11, color=DARK)
    add_rect(s, 0.55, 5.75, 5.98, 0.95, fill=WHITE, line=BORDER)
    add_text(s, 0.75, 5.87, 5.6, 0.26, "Reproducible commands", size=11, bold=True, color=ORANGE)
    add_text(s, 0.75, 6.16, 5.6, 0.45,
             "python train.py --sweep --trials 6     ·     python app.py",
             size=11.5, color=NAVY)
    add_rect(s, 6.8, 5.75, 5.98, 0.95, fill=WHITE, line=BORDER)
    add_text(s, 7.0, 5.87, 5.6, 0.26, "Secrets", size=11, bold=True, color=ORANGE)
    add_text(s, 7.0, 6.16, 5.6, 0.45,
             "No key in code or Git — WANDB_API_KEY in Render env / ~/.netrc",
             size=11.5, color=NAVY)
    add_notes(s, "Architecture (30 s): Raw Kaggle data goes through shared leak-free feature engineering, "
                 "model comparison and sweep, W&B artifacts/registry, then the Gradio app wrapped in FastAPI on Render, "
                 "with monitoring logs sent back to W&B.")

    # ---------- 5. Tab 1 ----------
    s = prs.slides.add_slide(blank)
    add_chrome(s, 5, total, "Tab 1 — Overview & high-level KPIs")
    add_image(s, ASSETS / "tab1_overview.png", 0.55, 1.45, 8.85, 5.53)
    add_bullets(s, 9.65, 1.6, 3.15, 5.2, [
        ("Global filters: ", "Country (NOC), Sport, Medal type — every tab updates together"),
        ("5 KPI cards: ", "11,113 athletes · 206 countries · 45 sports · 1,044 medals · 329 events"),
        ("Medal distribution: ", "Plotly donut (Gold / Silver / Bronze)"),
        ("Top 10 standings: ", "stacked bar chart, updates with filters"),
        ("Verified behaviour: ", "USA filter → 619 athletes; Gold-only recomputes all KPIs and charts"),
    ], size=11.5, space=8)
    add_notes(s, "Tab 1 (25 s): Global filters at the top drive every tab. KPI cards, medal distribution donut and "
                 "Top 10 standings are all reactive — for example selecting USA restricts the roster to 619 athletes.")

    # ---------- 6. Tab 2 ----------
    s = prs.slides.add_slide(blank)
    add_chrome(s, 6, total, "Tab 2 — Global & continental analysis")
    add_image(s, ASSETS / "tab2_global.png", 0.55, 1.45, 8.85, 5.53)
    add_bullets(s, 9.65, 1.6, 3.15, 5.2, [
        ("Choropleth: ", "medals by country using ISO-3 mapping from data/noc_reference.csv"),
        ("Medal hierarchy: ", "sunburst Continent → Country → Sport → Medal"),
        ("Grouped bars: ", "side-by-side comparison of top 10 countries and continents"),
        ("Honest labelling: ", "AIN/EOR have no ISO-3 and are omitted from the map; source note displayed"),
    ], size=11.5, space=9)
    add_notes(s, "Tab 2 (25 s): The choropleth shows medals by country, the sunburst drills from continent to country, "
                 "sport and medal, and grouped bars compare leading nations and continents. The ISO-3 mapping comes from "
                 "our documented reference table, and AIN/EOR are explicitly omitted from the map.")

    # ---------- 7. Tab 3 ----------
    s = prs.slides.add_slide(blank)
    add_chrome(s, 7, total, "Tab 3 — Athlete performance & profiles")
    add_image(s, ASSETS / "tab3_athlete.png", 0.55, 1.45, 8.85, 5.53)
    add_bullets(s, 9.65, 1.6, 3.15, 5.2, [
        ("Searchable dropdown: ", "filter and pick any athlete"),
        ("Profile card: ", "full name, NOC, gender, age, height, weight, coach, disciplines, events, medals"),
        ("No photo in dataset: ", "initials avatar + explicit “Photo unavailable in dataset” label"),
        ("Missing values: ", "height, weight and coach show “Not available” — never fabricated"),
        ("Distributions: ", "age violin, box plot by top 15 sports, interactive gender donut"),
    ], size=11.5, space=8)
    add_notes(s, "Tab 3 (25 s): Athlete search and profile card, with explicit labels where the dataset has no photo or "
                 "no height/weight/coach. Age violin/box plots and the gender donut react to global filters.")

    # ---------- 8. Tab 4 ----------
    s = prs.slides.add_slide(blank)
    add_chrome(s, 8, total, "Tab 4 — Competition arena & schedule")
    add_image(s, ASSETS / "tab4_schedule.png", 0.55, 1.45, 8.85, 5.53)
    add_bullets(s, 9.65, 1.6, 3.15, 5.2, [
        ("Interactive timeline: ", "3,893 sessions; aggregated into 365 daily discipline blocks when >300 sessions, with a note"),
        ("Zoom by sport: ", "select a sport in the global filter to show individual sessions"),
        ("Paris venue map: ", "Plotly map of all venues with sport/date details"),
        ("Coordinates source: ", "not in Kaggle — OSM/Wikipedia reference table, source note in the UI"),
    ], size=11.5, space=9)
    add_notes(s, "Tab 4 (20 s): The schedule is a timeline of 3,893 sessions, aggregated by day/discipline for readability. "
                 "The venue map shows all Paris venues; coordinates were geocoded separately and documented as not coming from Kaggle.")

    # ---------- 9. ML task ----------
    s = prs.slides.add_slide(blank)
    add_chrome(s, 9, total, "Machine learning task — leak-free medal prediction")
    add_rect(s, 0.55, 1.5, 6.0, 5.1, fill=WHITE, line=BORDER)
    add_text(s, 0.8, 1.67, 5.5, 0.3, "Target & split", size=13, bold=True, color=ORANGE)
    add_bullets(s, 0.8, 2.02, 5.5, 4.3, [
        ("Target: ", "medal_winner = 1 if athlete code appears in medallists.csv → 2,054 / 11,113 positives (18.48%)"),
        ("No leakage: ", "features known before competition only — medals/results are used only to define the target"),
        ("Categorical: ", "gender, country_code, sport"),
        ("Numeric: ", "age at 26 July 2024, height (NaN if missing), height_missing, delegation_size, delegation_num_sports"),
        ("Split: ", "stratified 70% train / 15% validation / 15% test"),
        ("Decision threshold: ", "F1-optimal threshold tuned on validation, then final model evaluated once on the held-out test set"),
    ], size=11.5, space=7)
    add_rect(s, 6.8, 1.5, 5.98, 5.1, fill=WHITE, line=BORDER)
    add_text(s, 7.03, 1.67, 5.5, 0.3, "Imbalance & evaluation", size=13, bold=True, color=ORANGE)
    add_bullets(s, 7.03, 2.02, 5.5, 4.3, [
        ("Class weights: ", "class_weight=\"balanced\" / balanced_subsample"),
        ("Threshold tuning: ", "maximises F1 on validation, then refit on train + validation"),
        ("Metrics: ", "precision, recall, F1, PR-AUC (average precision) + ROC-AUC, log loss, confusion matrix"),
        ("Weight not used: ", "97% missing — kept display-only in the UI"),
        ("Models compared: ", "Logistic Regression, Random Forest, HistGradientBoosting"),
    ], size=11.5, space=7)
    add_notes(s, "ML task (35 s): The target is whether an athlete wins at least one medal — 18.5% positives, so we handle imbalance "
                 "with class weights and an F1-optimal threshold tuned on validation. Only pre-competition information is used, "
                 "which avoids leakage. Weight is excluded because 97% of values are missing.")

    # ---------- 10. Results ----------
    s = prs.slides.add_slide(blank)
    add_chrome(s, 10, total, "Results — model comparison, sweep & final metrics")
    add_text(s, 0.55, 1.4, 6.0, 0.3, "Model comparison on the held-out test set (1,667 athletes, 308 positives)",
             size=11.5, bold=True, color=NAVY)
    # table
    tbl_shape = s.shapes.add_table(5, 5, Inches(0.55), Inches(1.78), Inches(6.05), Inches(2.35))
    tbl = tbl_shape.table
    widths = [2.05, 1.0, 1.0, 1.0, 1.0]
    for i, w in enumerate(widths):
        tbl.columns[i].width = Inches(w)
    headers = ["Model", "Precision", "Recall", "F1", "PR-AUC"]
    data = [
        ["Logistic Regression", "0.376", "0.672", "0.483", "0.388"],
        ["Random Forest (baseline)", "0.547", "0.662", "0.599", "0.650"],
        ["HistGradientBoosting", "0.525", "0.578", "0.550", "0.603"],
        ["Random Forest (final, tuned)", "0.680", "0.682", "0.681", "0.760"],
    ]
    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.text = htxt
        cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
        for p in cell.text_frame.paragraphs:
            p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
            for r in p.runs:
                r.font.name = FONT; r.font.size = Pt(10.5); r.font.bold = True; r.font.color.rgb = WHITE
    for i, row in enumerate(data):
        for j, val in enumerate(row):
            cell = tbl.cell(i + 1, j)
            cell.text = val
            cell.fill.solid()
            last = i == len(data) - 1
            cell.fill.fore_color.rgb = ORANGE_SOFT if last else (WHITE if i % 2 == 0 else LIGHT)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
                for r in p.runs:
                    r.font.name = FONT; r.font.size = Pt(10.5)
                    r.font.bold = last
                    r.font.color.rgb = NAVY if last else DARK
    add_metric_card(s, 0.55, 4.35, 1.92, 1.35, "0.760", "Test PR-AUC", sub="vs 0.185 majority baseline")
    add_metric_card(s, 2.6, 4.35, 1.92, 1.35, "0.681", "Test F1", sub="precision 0.680 · recall 0.682")
    add_metric_card(s, 4.65, 4.35, 1.95, 1.35, "0.893", "ROC-AUC", sub="threshold 0.459")
    add_rect(s, 0.55, 5.95, 6.05, 0.65, fill=LIGHT, line=None)
    add_text(s, 0.72, 6.05, 5.75, 0.45,
             "At threshold 0.5: precision 0.732 · recall 0.656 · F1 0.692. All numbers read from model/metrics.json.",
             size=9.5, color=GRAY)
    # right column: sweep + W&B
    add_rect(s, 6.9, 1.4, 5.88, 5.2, fill=WHITE, line=BORDER)
    add_text(s, 7.15, 1.57, 5.4, 0.3, "W&B sweep & artifacts (online)", size=13, bold=True, color=ORANGE)
    add_bullets(s, 7.15, 1.95, 5.38, 4.5, [
        ("6-trial sweep: ", "wandb.sweep + wandb.agent, sweep 7jsg3kdj; best config Random Forest max_depth=24, n_estimators=200 (val PR-AUC 0.717)"),
        ("Loss curves: ", "train and validation log loss logged for comparison and final runs"),
        ("Dataset artifact: ", "paris2024-olympic-dataset:v0 in registry collection paris2024-olympic-dataset"),
        ("Model artifact: ", "paris2024-medal-predictor:v0 in registry paris2024 (aliases latest, best)"),
        ("Final run: ", "mz3xxvac — project has 20+ logged runs including online monitoring"),
    ], size=11.5, space=8)
    add_notes(s, "Results (40 s): Logistic Regression PR-AUC 0.388, baseline Random Forest 0.650, HistGradientBoosting 0.603. "
                 "The 6-trial W&B sweep selected Random Forest with max_depth 24 and 200 trees (validation PR-AUC 0.717). "
                 "Refit on train+validation, the final model reaches test PR-AUC 0.760, F1 0.681, ROC-AUC 0.893 at threshold 0.459 — "
                 "versus 0.185 for the majority baseline.")

    # ---------- 11. ML UI ----------
    s = prs.slides.add_slide(blank)
    add_chrome(s, 11, total, "Tab 5 — Interactive prediction, confidence & explanation")
    add_image(s, ASSETS / "tab5_ml.png", 0.55, 1.45, 8.85, 5.53)
    add_bullets(s, 9.65, 1.6, 3.15, 5.2, [
        ("Inputs: ", "gender, NOC, sport, age, height (+ “height unknown”), weight display-only"),
        ("Output: ", "medal probability, predicted outcome, confidence score, tuned threshold 0.459"),
        ("Explainability: ", "model-agnostic occlusion — replace each factor by training baseline and show Δ probability"),
        ("Readable factors: ", "positive/negative factors text; explains behaviour, not causality"),
        ("Fast inference: ", "compact NumPy Random Forest (no sklearn import at serving)"),
    ], size=11.5, space=8)
    add_notes(s, "ML UI (30 s): Users enter pre-competition attributes and get a probability, predicted outcome and confidence "
                 "with the tuned threshold. The bar chart explains the prediction by occlusion: each feature is replaced by its "
                 "training baseline and we show the change in probability. It explains model behaviour, not causality.")

    # ---------- 12. MLOps W&B ----------
    s = prs.slides.add_slide(blank)
    add_chrome(s, 12, total, "MLOps with Weights & Biases — tracking, sweep, registry")
    cards = [
        ("Experiment tracking", "Comparison runs, final run, loss curves, configs and metrics logged to the project seds-2026-paris2024.", BLUE),
        ("Hyperparameter sweep", "sweep.yaml + wandb.sweep / wandb.agent; 6 trials; best val PR-AUC 0.717 (Random Forest).", ORANGE),
        ("Artifacts & registry", "Dataset v0 and model v0 artifacts linked into registry collections with aliases latest and best.", RGBColor(0x6A, 0x4C, 0x93)),
    ]
    x = 0.55
    for title, body, color in cards:
        add_rect(s, x, 1.5, 3.95, 2.15, fill=WHITE, line=BORDER)
        add_rect(s, x, 1.5, 3.95, 0.09, fill=color, line=None, radius=False)
        add_text(s, x + 0.2, 1.72, 3.55, 0.35, title, size=14, bold=True, color=NAVY)
        add_text(s, x + 0.2, 2.15, 3.55, 1.35, body, size=11.5, color=DARK)
        x += 4.14
    add_rect(s, 0.55, 3.9, 12.23, 1.6, fill=LIGHT, line=None)
    add_text(s, 0.8, 4.05, 11.7, 0.3, "Public online links", size=12, bold=True, color=NAVY)
    links = [
        ("Project", "forge.coreweave.com/wandb/zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes/seds-2026-paris2024"),
        ("Sweep", ".../seds-2026-paris2024/sweeps/7jsg3kdj   ·   Registry: .../registry/paris2024"),
        ("Credentials", "resolved from environment or ~/.netrc — never hardcoded in the repository"),
    ]
    yy = 4.42
    for k, v in links:
        add_text(s, 0.8, yy, 1.25, 0.26, k, size=10.5, bold=True, color=ORANGE)
        add_text(s, 2.05, yy, 10.5, 0.26, v, size=10, color=DARK)
        yy += 0.31
    add_rect(s, 0.55, 5.75, 12.23, 1.0, fill=WHITE, line=BORDER)
    add_text(s, 0.8, 5.88, 11.7, 0.3, "Reproducible", size=11, bold=True, color=ORANGE)
    add_text(s, 0.8, 6.2, 11.7, 0.4,
             "python train.py --sweep --trials 6  →  comparison runs, sweep trials, final run, dataset & model artifacts, registry links. "
             "Works online when credentials exist, otherwise runs offline with wandb local runs.",
             size=10.5, color=DARK)
    add_notes(s, "MLOps (35 s): W&B tracks all comparison runs, the six-trial sweep and the final run with loss curves. "
                 "Dataset and model artifacts are logged and linked to the registry collections with latest/best aliases. "
                 "Credentials come only from the environment or ~/.netrc; nothing is hardcoded.")

    # ---------- 13. Monitoring ----------
    s = prs.slides.add_slide(blank)
    add_chrome(s, 13, total, "Live monitoring — queries, latency, feedback & drift")
    add_image(s, ASSETS / "monitoring_panel.png", 0.55, 1.55, 8.85, 2.62)
    add_text(s, 0.55, 4.3, 8.85, 0.26,
             "Screenshot from the local app with monitoring enabled; the Open W&B run link opens the live monitoring run shown in the demo video.",
             size=9.5, italic=True, color=GRAY)
    add_bullets(s, 0.55, 4.7, 8.85, 2.1, [
        ("Logged per prediction: ", "features, probability, predicted class, latency (ms), rolling mean probability vs reference training mean"),
        ("Prediction drift: ", "PSI over the rolling 50-prediction window vs training score bins stored in model/metadata.json (stable < 0.1, moderate 0.1–0.2, high ≥ 0.2)"),
        ("User feedback: ", "thumbs up / down linked to the query id, shown in the panel and logged"),
        ("Destinations: ", "W&B run job_type=inference-monitoring + local fallback model/inference_log.jsonl"),
    ], size=11, space=6)
    add_rect(s, 9.65, 1.55, 3.13, 4.85, fill=WHITE, line=BORDER)
    add_text(s, 9.85, 1.72, 2.75, 0.3, "Verified online", size=12.5, bold=True, color=ORANGE)
    add_bullets(s, 9.85, 2.12, 2.72, 4.0, [
        ("Render deploy: ", "WANDB_MODE=online with secret key in Render Environment"),
        ("Live run: ", "gradio-monitoring run (e.g. qplo5qxx) opened from the ML Predictor link"),
        ("Charts: ", "inference/total_queries, probability, latency, drift PSI, feedback"),
        ("Non-secret vars: ", "project, entity and base URL in render.yaml"),
    ], size=10.5, space=7)
    add_notes(s, "Monitoring (35 s): Every prediction logs features, probability, latency and user feedback to W&B and a local JSONL fallback. "
                 "We compute a PSI drift indicator comparing the rolling 50 predictions against the training score distribution. "
                 "On the deployed Render app, the monitoring panel now links to a live W&B inference-monitoring run.")

    # ---------- 14. Deployment ----------
    s = prs.slides.add_slide(blank)
    add_chrome(s, 14, total, "Deployment on Render — engineering the free-tier constraints")
    add_text(s, 0.55, 1.42, 7.6, 0.3, "Live public app: paris2024-olympics-ml.onrender.com", size=14, bold=True, color=ORANGE)
    add_bullets(s, 0.55, 1.9, 7.7, 4.9, [
        ("FastAPI wrapper: ", "/ → tiny landing page redirecting to /app/, /healthz → instant JSON probe (~5 ms), /app/ → full Gradio dashboard, /robots.txt static"),
        ("Why: ", "Gradio's index HTML is ~3 MB and took >5 s on Render's 0.1-CPU free instance, failing health check and port scan"),
        ("Memory fit: ", "compact serving model model_compact.joblib (~9 MB, validated identical to sklearn pipeline to ~1e-15) + SSR off → ~250 MB RSS vs 512 MB limit"),
        ("Startup probe fix: ", "skip Gradio localhost probe on Render/PaaS; pin BLAS/OpenMP threads to 1"),
        ("Hugging Face Spaces: ", "attempted, returned 402 Payment Required (Gradio/Docker Spaces need PRO) → Render chosen as free alternative"),
        ("Free-tier note: ", "instance sleeps after ~15 min inactivity; first request wakes it in ~60–80 s"),
    ], size=11.5, space=8)
    add_rect(s, 8.55, 1.5, 4.23, 4.9, fill=NAVY, line=None)
    add_text(s, 8.82, 1.72, 3.75, 0.3, "End-to-end verified", size=12.5, bold=True, color=ORANGE)
    add_bullets(s, 8.82, 2.2, 3.7, 3.9, [
        ("Deploy status: ", "Deploy succeeded (2m16s), commit bb0daf4"),
        ("Public checks: ", "/ 200, /healthz 200, /app/ 200, /predict_medal API OK"),
        ("Online monitoring: ", "live W&B run created from the public app"),
        ("Repository: ", "clean Git history, no secrets committed"),
    ], size=11, color=WHITE, space=9, bullet_color=ORANGE, head_color=WHITE)
    add_notes(s, "Deployment (35 s): The app is live on Render's free plan. We wrapped Gradio in FastAPI so health checks hit a tiny endpoint "
                 "instead of the 3 MB Gradio page, exported a compact serving model to stay around 250 MB RSS instead of the 512 MB limit, "
                 "and enabled online W&B monitoring with the API key stored only as a Render secret. Free instances sleep, so the first request "
                 "after a pause takes about a minute.")

    # ---------- 15. Limitations ----------
    s = prs.slides.add_slide(blank)
    add_chrome(s, 15, total, "Limitations & what we learned")
    add_rect(s, 0.55, 1.5, 5.98, 5.1, fill=WHITE, line=BORDER)
    add_text(s, 0.8, 1.67, 5.5, 0.3, "Honest limitations", size=13, bold=True, color=ORANGE)
    add_bullets(s, 0.8, 2.05, 5.45, 4.3, [
        ("Noisy target: ", "medals depend on brackets, team events and single-elimination outcomes"),
        ("No historical rankings: ", "only features available in this dataset — no world records or past results"),
        ("Sparse weight: ", "97% missing, not used by the model"),
        ("External references: ", "venue coordinates and continents are documented external tables, labelled as such"),
        ("Modest PR-AUC: ", "0.760 is useful above the 0.185 baseline but not a guarantee of real outcomes"),
    ], size=11.5, space=8)
    add_rect(s, 6.8, 1.5, 5.98, 5.1, fill=WHITE, line=BORDER)
    add_text(s, 7.03, 1.67, 5.5, 0.3, "What we learned", size=13, bold=True, color=ORANGE)
    add_bullets(s, 7.03, 2.05, 5.45, 4.3, [
        ("Leakage first: ", "define the target from medallists but never use post-competition data as features"),
        ("Imbalance matters: ", "class weights + validation threshold tuning changed F1 substantially"),
        ("Explainability: ", "occlusion explanations expose delegation-size effects clearly"),
        ("MLOps is end-to-end: ", "artifacts, registry, monitoring and deployment need explicit engineering on free tiers"),
        ("Reproducibility: ", "fixed seeds, committed metrics and honest missing-data handling"),
    ], size=11.5, space=8)
    add_notes(s, "Limitations (20 s): The target is noisy because medals depend on brackets and team events, we have no historical rankings, "
                 "weight is too sparse to use, and some reference data is external and labelled as such. PR-AUC 0.760 is well above "
                 "the 0.185 baseline but is not a guarantee of real outcomes.")

    # ---------- 16. Thank you ----------
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(W), Inches(H))
    bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
    accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.75), Inches(1.05), Inches(0.09), Inches(1.76))
    accent.fill.solid(); accent.fill.fore_color.rgb = ORANGE; accent.line.fill.background()
    add_text(s, 1.05, 1.0, 11.4, 0.35, "THANK YOU — QUESTIONS?", size=12.5, bold=True, color=ORANGE)
    add_text(s, 1.05, 1.45, 11.4, 0.8, "Paris 2024 Olympics — Analytics & ML Dashboard", size=32, bold=True, color=WHITE)
    add_text(s, 1.05, 2.3, 11.4, 0.5, "Team members: [Name 1]  ·  [Name 2]  ·  [Name 3]  ·  [Name 4]",
             size=14, color=RGBColor(0xD7, 0xDF, 0xEC))
    items = [
        ("GitHub", "github.com/zoheir-rhl/seds-2026-paris2024"),
        ("Live app", "https://paris2024-olympics-ml.onrender.com"),
        ("W&B project", "forge.coreweave.com/wandb/zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes/seds-2026-paris2024"),
        ("W&B registry", "forge.coreweave.com/wandb/zoheir-cole-sup-rieure-en-informatique-sidi-bel-abbes-org/registry/paris2024"),
        ("Demo video", "demo/paris2024_demo.mp4 (3:14, English voiceover, app + W&B click-through)"),
    ]
    y = 3.2
    for k, v in items:
        add_text(s, 1.05, y, 1.55, 0.3, k, size=11.5, bold=True, color=ORANGE)
        add_text(s, 2.65, y, 9.8, 0.3, v, size=11.5, color=WHITE)
        y += 0.48
    add_notes(s, "Closing (10 s): Thank the audience and open questions. All links are public and the demo video is in the repository.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print("saved", OUT, f"({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    build()
