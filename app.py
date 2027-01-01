"""Paris 2024 Olympic Games — Analytics & ML dashboard (Gradio).

Run locally:
    python app.py
Environment variables:
    WANDB_API_KEY / WANDB_PROJECT / WANDB_ENTITY / WANDB_MODE (optional)
"""
from __future__ import annotations

import html
import json
import os
import time
from functools import lru_cache
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    athlete_label,
    build_athlete_features,
    parse_list,
)
from monitoring import InferenceMonitor

# Gradio runs a localhost reachability probe (HEAD on its local URL) before
# finishing launch(). On PaaS containers such as Render this probe can hang
# (IPv6 localhost resolution / HEAD request) and raise a misleading "localhost
# is not accessible" ValueError even though the server is listening correctly.
# Render exposes the RENDER and PORT variables; skip the probe there. Locally,
# probe 127.0.0.1 instead of localhost for the same IPv6 reason.
try:
    import gradio.networking as _gradio_networking

    if os.getenv("RENDER") or os.getenv("PORT"):
        _gradio_networking.url_ok = lambda url: True
    else:
        _gradio_url_ok = _gradio_networking.url_ok

        def _url_ok_ipv4(url: str) -> bool:
            if "://localhost" in url:
                url = url.replace("://localhost", "://127.0.0.1", 1)
            return _gradio_url_ok(url)

        _gradio_networking.url_ok = _url_ok_ipv4
except Exception:  # pragma: no cover - keep working if Gradio internals change
    pass

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"

MEDAL_COLORS = {
    "Gold Medal": "#D4A017",
    "Silver Medal": "#9AA4B2",
    "Bronze Medal": "#B87333",
}
SPORT_ORDER = ["Gold Medal", "Silver Medal", "Bronze Medal"]


@lru_cache(maxsize=1)
def load_data():
    athletes = pd.read_csv(DATA_DIR / "athletes.csv")
    medallists = pd.read_csv(DATA_DIR / "medallists.csv")
    medals = pd.read_csv(DATA_DIR / "medals.csv")
    events = pd.read_csv(DATA_DIR / "events.csv")
    schedules = pd.read_csv(DATA_DIR / "schedules.csv")
    venues = pd.read_csv(DATA_DIR / "venues.csv")
    venue_coords = pd.read_csv(DATA_DIR / "venue_coordinates.csv")
    noc_ref = pd.read_csv(DATA_DIR / "noc_reference.csv")

    for col in ["discipline"]:
        if col in medals:
            medals[col] = medals[col].astype(str).str.strip()
    events["sport"] = events["sport"].astype(str).str.strip()
    schedules["discipline"] = schedules["discipline"].astype(str).str.strip()

    features = build_athlete_features(athletes, medallists)
    features["sport"] = features["sport"].astype(str).str.strip()
    features["country_code"] = features["country_code"].astype(str)

    venues["sports_list"] = venues["sports"].apply(
        lambda v: [s.strip() for s in parse_list(v)]
    )
    venues["sports_label"] = venues["sports_list"].apply(lambda v: ", ".join(v))
    venue_map = venue_coords.merge(
        venues[["venue", "sports_list", "sports_label", "date_start", "date_end", "tag"]],
        on="venue",
        how="left",
    )

    # Athlete medal summary for profile cards
    medallists["code_athlete"] = pd.to_numeric(
        medallists["code_athlete"], errors="coerce"
    )
    medal_summary = (
        medallists.dropna(subset=["code_athlete"])
        .groupby("code_athlete")
        .agg(
            medal_types=("medal_type", lambda s: sorted(set(s.dropna()))),
            medal_events=(
                "event",
                lambda s: sorted(set(s.dropna()))[:8],
            ),
        )
    )

    return {
        "athletes_raw": athletes,
        "athletes": features,
        "medallists": medallists,
        "medals": medals,
        "events": events,
        "schedules": schedules,
        "venues": venues,
        "venue_coords": venue_coords,
        "venue_map": venue_map,
        "noc_ref": noc_ref,
        "medal_summary": medal_summary,
    }


@lru_cache(maxsize=1)
def load_model():
    meta_path = MODEL_DIR / "metadata.json"
    model_path = MODEL_DIR / "model.joblib"
    compact_path = MODEL_DIR / "model_compact.joblib"
    if not meta_path.exists() or not (compact_path.exists() or model_path.exists()):
        return None, None
    metadata = json.loads(meta_path.read_text())
    # Prefer the compact serving export (~10 MB, no scikit-learn import needed)
    # so the app stays comfortably below small PaaS memory limits.
    if compact_path.exists():
        try:
            from compact_model import load_compact_model

            model = load_compact_model(compact_path)
            print(
                f"[model] loaded compact serving model ({compact_path.name})",
                flush=True,
            )
            return model, metadata
        except Exception as exc:
            print(
                f"[warn] compact model load failed ({exc}); falling back to full pipeline",
                flush=True,
            )
    model = joblib.load(model_path)
    print(f"[model] loaded full sklearn pipeline ({model_path.name})", flush=True)
    return model, metadata


DATA = load_data()
ATHLETES = DATA["athletes"]
MEDALLISTS = DATA["medallists"]
MEDALS = DATA["medals"]
EVENTS = DATA["events"]
SCHEDULES = DATA["schedules"]
VENUES = DATA["venues"]
VENUE_MAP = DATA["venue_map"]
NOC_REF = DATA["noc_ref"]
MEDAL_SUMMARY = DATA["medal_summary"]
ATHLETE_BY_CODE = ATHLETES.assign(_code_str=ATHLETES["code"].astype(str)).set_index("_code_str", drop=False)

NOC_NAMES = DATA["athletes_raw"][["country_code", "country"]].drop_duplicates().set_index("country_code")["country"].to_dict()
NOC_OPTIONS = sorted(
    [(f"{code} — {NOC_NAMES.get(code, code)}", code) for code in ATHLETES["country_code"].dropna().unique()],
    key=lambda x: x[1],
)
SPORT_OPTIONS = sorted(ATHLETES["sport"].dropna().astype(str).unique().tolist())
MEDAL_OPTIONS = ["Gold Medal", "Silver Medal", "Bronze Medal"]

MODEL, METADATA = load_model()
MONITOR = InferenceMonitor(METADATA) if METADATA is not None else None


def empty_figure(message: str, height: int = 360) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=15, color="#666"),
    )
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=45, b=20),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def filter_data(nocs, sports, medal_types):
    nocs = nocs or []
    sports = sports or []
    medal_types = medal_types or []

    af = ATHLETES
    if nocs:
        af = af[af["country_code"].isin(nocs)]
    if sports:
        af = af[af["sport"].isin(sports)]

    m = MEDALS
    if nocs:
        m = m[m["country_code"].isin(nocs)]
    if sports:
        m = m[m["discipline"].isin(sports)]
    if medal_types:
        m = m[m["medal_type"].isin(medal_types)]
    else:
        m = m.iloc[0:0]

    if sports:
        allowed_sports = set(sports)
    elif nocs:
        allowed_sports = set(af["sport"].dropna().unique())
    else:
        allowed_sports = set()

    ev = EVENTS
    if allowed_sports:
        ev = ev[ev["sport"].isin(allowed_sports)]

    sch = SCHEDULES
    if allowed_sports:
        sch = sch[sch["discipline"].isin(allowed_sports)]

    ven = VENUE_MAP
    if allowed_sports:
        ven = ven[
            ven["sports_list"].apply(
                lambda lst: bool(set(lst) & allowed_sports) if isinstance(lst, list) else False
            )
        ]
    return af, m, ev, sch, ven, allowed_sports


def kpi_html(af, m, ev) -> str:
    countries = af["country_code"].nunique() if len(af) else 0
    sports = af["sport"].nunique() if len(af) else 0
    cards = [
        ("Total Athletes", f"{len(af):,}", "filtered roster"),
        ("Countries", f"{countries:,}", "NOCs represented"),
        ("Sports", f"{sports:,}", "disciplines represented"),
        ("Medals", f"{len(m):,}", "filtered medal rows"),
        ("Events", f"{len(ev):,}", "events matching filters"),
    ]
    html_cards = "".join(
        f"""
        <div style="flex:1;min-width:150px;padding:14px;border-radius:10px;
                    background:linear-gradient(135deg,#ffffff,#f3f6fb);
                    border:1px solid #dde4ee;box-shadow:0 1px 3px rgba(0,0,0,.05)">
          <div style="font-size:12px;color:#5b6777;text-transform:uppercase;letter-spacing:.04em">{title}</div>
          <div style="font-size:28px;font-weight:800;color:#16233a;margin:4px 0">{value}</div>
          <div style="font-size:11px;color:#7a8798">{sub}</div>
        </div>
        """
        for title, value, sub in cards
    )
    return f'<div style="display:flex;flex-wrap:wrap;gap:12px;margin:6px 0 10px 0">{html_cards}</div>'


def donut_fig(m):
    if len(m) == 0:
        return empty_figure("No medals match the current filters")
    counts = m["medal_type"].value_counts().reindex(MEDAL_OPTIONS).dropna().reset_index()
    counts.columns = ["medal_type", "count"]
    fig = px.pie(
        counts,
        names="medal_type",
        values="count",
        hole=0.52,
        color="medal_type",
        color_discrete_map=MEDAL_COLORS,
        title="Medal Distribution",
    )
    fig.update_traces(textinfo="percent+label")
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=55, b=20), legend_title_text="")
    return fig


def top10_fig(m):
    if len(m) == 0:
        return empty_figure("No medals match the current filters")
    grp = (
        m.groupby(["country_code", "country", "medal_type"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    totals = grp.groupby("country_code")["count"].sum().sort_values(ascending=False)
    top_codes = totals.head(10).index.tolist()
    grp = grp[grp["country_code"].isin(top_codes)]
    order = [c for c in top_codes]
    fig = px.bar(
        grp,
        x="country_code",
        y="count",
        color="medal_type",
        category_orders={"country_code": order, "medal_type": SPORT_ORDER},
        color_discrete_map=MEDAL_COLORS,
        hover_name="country",
        title="Top 10 Medal Standings",
        labels={"country_code": "NOC", "count": "Medals", "medal_type": "Medal"},
    )
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=55, b=30), legend_title_text="")
    return fig


def choropleth_fig(m):
    if len(m) == 0:
        return empty_figure("No medals match the current filters")
    ref = NOC_REF[["code", "iso3", "continent"]].dropna(subset=["iso3"])
    joined = m.merge(ref, left_on="country_code", right_on="code", how="left")
    grp = (
        joined.dropna(subset=["iso3"])
        .groupby(["iso3", "country"], dropna=False)
        .size()
        .reset_index(name="medals")
    )
    if len(grp) == 0:
        return empty_figure("No geocodable countries match the current filters")
    fig = px.choropleth(
        grp,
        locations="iso3",
        color="medals",
        hover_name="country",
        color_continuous_scale="YlOrRd",
        title="Medals by Country (Choropleth)",
        labels={"medals": "Medals"},
    )
    fig.update_layout(
        height=480,
        margin=dict(l=10, r=10, t=55, b=10),
        geo=dict(showframe=False, showcoastlines=False, projection_type="natural earth"),
    )
    return fig


def hierarchy_fig(m):
    if len(m) == 0:
        return empty_figure("No medals match the current filters")
    ref = NOC_REF[["code", "continent"]]
    joined = m.merge(ref, left_on="country_code", right_on="code", how="left")
    joined["continent"] = joined["continent"].fillna("Other")
    joined["country_label"] = joined["country_code"].astype(str) + " — " + joined["country"].astype(str)
    grp = (
        joined.groupby(["continent", "country_label", "discipline", "medal_type"])
        .size()
        .reset_index(name="count")
    )
    fig = px.sunburst(
        grp,
        path=["continent", "country_label", "discipline", "medal_type"],
        values="count",
        color="count",
        color_continuous_scale="Teal",
        title="Medal Hierarchy: Continent → Country → Sport → Medal",
    )
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=55, b=10))
    return fig


def compare_countries_fig(m):
    if len(m) == 0:
        return empty_figure("No medals match the current filters")
    totals = m.groupby("country_code").size().sort_values(ascending=False).head(10)
    grp = (
        m[m["country_code"].isin(totals.index)]
        .groupby(["country_code", "medal_type"])
        .size()
        .reset_index(name="count")
    )
    fig = px.bar(
        grp,
        x="country_code",
        y="count",
        color="medal_type",
        barmode="group",
        category_orders={"country_code": totals.index.tolist(), "medal_type": SPORT_ORDER},
        color_discrete_map=MEDAL_COLORS,
        title="Top 10 Countries — Grouped by Medal Type",
        labels={"country_code": "NOC", "count": "Medals", "medal_type": "Medal"},
    )
    fig.update_layout(height=400, margin=dict(l=20, r=20, t=55, b=30), legend_title_text="")
    return fig


def compare_continents_fig(m):
    if len(m) == 0:
        return empty_figure("No medals match the current filters")
    ref = NOC_REF[["code", "continent"]]
    joined = m.merge(ref, left_on="country_code", right_on="code", how="left")
    joined["continent"] = joined["continent"].fillna("Other")
    grp = (
        joined.groupby(["continent", "medal_type"])
        .size()
        .reset_index(name="count")
    )
    fig = px.bar(
        grp,
        x="continent",
        y="count",
        color="medal_type",
        barmode="group",
        category_orders={"medal_type": SPORT_ORDER},
        color_discrete_map=MEDAL_COLORS,
        title="Medals by Continent — Grouped by Medal Type",
        labels={"count": "Medals", "medal_type": "Medal", "continent": "Continent"},
    )
    fig.update_layout(height=400, margin=dict(l=20, r=20, t=55, b=30), legend_title_text="")
    return fig


def age_violin_fig(af):
    data = af.dropna(subset=["age"])
    if len(data) == 0:
        return empty_figure("No athletes match the current filters")
    fig = px.violin(
        data,
        x="gender",
        y="age",
        color="gender",
        box=True,
        points="outliers",
        title="Athlete Age Distribution by Gender (violin + box)",
        labels={"gender": "Gender", "age": "Age at Paris 2024"},
    )
    fig.update_layout(height=400, margin=dict(l=20, r=20, t=55, b=30), showlegend=False)
    return fig


def age_box_fig(af):
    data = af.dropna(subset=["age"])
    if len(data) == 0:
        return empty_figure("No athletes match the current filters")
    top_sports = data["sport"].value_counts().head(15).index.tolist()
    data = data[data["sport"].isin(top_sports)]
    fig = px.box(
        data,
        x="sport",
        y="age",
        color="gender",
        title="Age Distribution by Sport (top 15 sports shown)",
        labels={"sport": "Sport", "age": "Age", "gender": "Gender"},
    )
    fig.update_layout(height=400, margin=dict(l=20, r=20, t=55, b=90), xaxis_tickangle=-40)
    return fig


def gender_fig(af):
    if len(af) == 0:
        return empty_figure("No athletes match the current filters")
    counts = af["gender"].value_counts().reset_index()
    counts.columns = ["gender", "count"]
    fig = px.pie(
        counts,
        names="gender",
        values="count",
        hole=0.45,
        title="Gender Distribution",
        color="gender",
        color_discrete_sequence=["#4C78A8", "#F58518"],
    )
    fig.update_traces(textinfo="percent+label")
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=55, b=20), legend_title_text="")
    return fig


def gantt_fig(sch):
    if len(sch) == 0:
        return empty_figure("No sessions match the current filters"), "No schedule sessions match the current filters."
    data = sch.copy()
    data["start_date"] = pd.to_datetime(data["start_date"], errors="coerce", utc=True)
    data["end_date"] = pd.to_datetime(data["end_date"], errors="coerce", utc=True)
    data = data.dropna(subset=["start_date", "end_date"])
    if len(data) == 0:
        return empty_figure("No valid schedule dates"), "No valid schedule dates."
    total = len(data)
    if total > 300:
        data["day"] = data["start_date"].dt.date
        grp = (
            data.groupby(["discipline", "day"])
            .agg(
                start=("start_date", "min"),
                end=("end_date", "max"),
                sessions=("event", "count"),
            )
            .reset_index()
        )
        fig = px.timeline(
            grp,
            x_start="start",
            x_end="end",
            y="discipline",
            color="discipline",
            hover_data=["day", "sessions"],
            title=f"Competition Schedule — daily timeline by discipline ({total:,} sessions aggregated)",
        )
        note = f"Showing {len(grp):,} daily discipline blocks aggregated from {total:,} schedule sessions. Select sports to zoom in."
    else:
        fig = px.timeline(
            data,
            x_start="start_date",
            x_end="end_date",
            y="discipline",
            color="discipline",
            hover_name="event",
            hover_data=["phase", "venue"],
            title=f"Competition Schedule — event timeline ({total:,} sessions)",
        )
        note = f"Showing {total:,} individual schedule sessions."
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=520, margin=dict(l=20, r=20, t=55, b=30), showlegend=False)
    return fig, note


def venue_map_fig(ven):
    data = ven.dropna(subset=["lat", "lon"]).copy()
    if len(data) == 0:
        return empty_figure("No venues match the current filters"), "No geocoded venues match the current filters."
    map_kwargs = dict(
        data_frame=data,
        lat="lat",
        lon="lon",
        hover_name="venue",
        hover_data={"sports_label": True, "source": True, "lat": False, "lon": False},
        color="sports_label",
        title="Paris 2024 Venues Map (coordinates from OSM / Wikipedia, not from Kaggle dataset)",
        zoom=4.6,
        center={"lat": 46.6, "lon": 2.4},
        height=560,
    )
    if hasattr(px, "scatter_mapbox"):
        fig = px.scatter_mapbox(**map_kwargs)
        fig.update_layout(mapbox_style="open-street-map")
    else:
        # Plotly >= 7 removed Mapbox traces in favour of MapLibre `scatter_map`.
        fig = px.scatter_map(map_style="open-street-map", **map_kwargs)
    fig.update_layout(
        margin=dict(l=10, r=10, t=55, b=10),
        legend_title_text="Sport(s)",
        legend=dict(orientation="h", y=-0.12),
    )
    note = (
        f"{len(data)} venues plotted. The Kaggle venues.csv has NO coordinates: "
        "they were geocoded separately (see data/venue_coordinates.csv, `source` column). "
        "Teahupo'o (Tahiti) is far outside the Paris frame; use the map zoom/pan controls."
    )
    return fig, note


def profile_card(code) -> str:
    if code is None or str(code) not in ATHLETE_BY_CODE.index.astype(str):
        return '<div style="padding:18px;border:1px dashed #bbb;border-radius:10px">Select an athlete to display their profile card.</div>'
    row = ATHLETE_BY_CODE.loc[str(code)]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[0]

    def val(v, fallback="Not available"):
        if v is None:
            return fallback
        if isinstance(v, float) and np.isnan(v):
            return fallback
        text = str(v).strip()
        if not text or text.lower() in {"nan", "none", "[]"}:
            return fallback
        return text

    name = val(row.get("name"), "Unknown athlete")
    initials = "".join([p[0].upper() for p in name.replace("-", " ").split()[:2] if p]) or "?"
    noc = val(row.get("country_code"))
    country = val(row.get("country"), NOC_NAMES.get(noc, noc))
    height = row.get("height")
    height_txt = f"{height:.0f} cm" if pd.notna(height) and height > 0 else "Not available (missing / 0 in dataset)"
    weight = row.get("weight_clean")
    weight_txt = f"{weight:.0f} kg" if pd.notna(weight) and weight > 0 else "Not available (missing / 0 in dataset)"
    coach = val(row.get("coach"), "Not available (missing in dataset)")
    disciplines = ", ".join(parse_list(row.get("disciplines"))) or "Not available"
    events = ", ".join(parse_list(row.get("events"))[:6]) or "Not available"
    birth = val(row.get("birth_date"))
    age = row.get("age")
    age_txt = f"{age:.1f}" if pd.notna(age) else "—"
    medals_txt = "No medal at Paris 2024"
    try:
        code_int = int(code)
        if code_int in MEDAL_SUMMARY.index:
            summary = MEDAL_SUMMARY.loc[code_int]
            types = ", ".join(summary["medal_types"])
            evs = "; ".join(summary["medal_events"])
            medals_txt = f"{types} — {evs}"
    except (ValueError, TypeError):
        pass

    fields = [
        ("Full name", name),
        ("NOC / Country", f"{noc} — {country}"),
        ("Gender", val(row.get("gender"))),
        ("Age at Paris 2024", f"{age_txt} (born {birth})"),
        ("Height", height_txt),
        ("Weight", weight_txt),
        ("Coach", coach),
        ("Disciplines", disciplines),
        ("Events", events),
        ("Paris 2024 medal(s)", medals_txt),
    ]
    rows_html = "".join(
        f'<tr><td style="padding:5px 10px;color:#667;white-space:nowrap;vertical-align:top">{html.escape(k)}</td>'
        f'<td style="padding:5px 10px;font-weight:600;color:#1d2b3a">{html.escape(str(v))}</td></tr>'
        for k, v in fields
    )
    return f"""
    <div style="display:flex;gap:18px;flex-wrap:wrap;padding:16px;border:1px solid #dde4ee;
                border-radius:12px;background:linear-gradient(135deg,#ffffff,#f7f9fc)">
      <div style="width:120px;text-align:center">
        <div style="width:96px;height:96px;border-radius:50%;margin:0 auto;display:flex;
                    align-items:center;justify-content:center;background:#1f3b73;color:#fff;
                    font-size:34px;font-weight:800">{html.escape(initials)}</div>
        <div style="font-size:11px;color:#777;margin-top:8px">Photo unavailable in dataset<br>(initials avatar)</div>
      </div>
      <div style="flex:1;min-width:320px">
        <h3 style="margin:0 0 8px 0;color:#16233a">{html.escape(name)}</h3>
        <table style="border-collapse:collapse;font-size:14px">{rows_html}</table>
      </div>
    </div>
    """


def athlete_choices(af):
    data = af.sort_values("name")
    return [
        (athlete_label(row), str(row["code"]))
        for _, row in data.iterrows()
    ]


def update_all(nocs, sports, medal_types):
    af, m, ev, sch, ven, _ = filter_data(nocs, sports, medal_types)
    kpi = kpi_html(af, m, ev)
    donut = donut_fig(m)
    top10 = top10_fig(m)
    choro = choropleth_fig(m)
    hierarchy = hierarchy_fig(m)
    comp_country = compare_countries_fig(m)
    comp_continent = compare_continents_fig(m)
    choropleth_note = (
        "Map uses ISO-3 codes from data/noc_reference.csv (reference mapping, not in Kaggle dataset). "
        "AIN and EOR have no ISO-3 country and are omitted from the map."
    )

    choices = athlete_choices(af)
    first_code = choices[0][1] if choices else None
    profile = profile_card(first_code)
    violin = age_violin_fig(af)
    box = age_box_fig(af)
    gender = gender_fig(af)

    gantt, sched_note = gantt_fig(sch)
    vmap, venue_note = venue_map_fig(ven)

    return (
        kpi,
        donut,
        top10,
        choro,
        hierarchy,
        comp_country,
        comp_continent,
        choropleth_note,
        gr.update(choices=choices, value=first_code),
        profile,
        violin,
        box,
        gender,
        gantt,
        sched_note,
        vmap,
        venue_note,
    )


def predict_row(row: dict) -> float:
    if MODEL is None:
        raise RuntimeError("Model not found. Run `python train.py` first.")
    frame = pd.DataFrame([{col: row[col] for col in FEATURE_COLUMNS}])
    return float(MODEL.predict_proba(frame)[0, 1])


def explain_prediction(row: dict, current_prob: float):
    modes = METADATA["modes"]
    medians = METADATA["medians"]
    baseline = {
        "gender": modes["gender"],
        "country_code": modes["country_code"],
        "sport": modes["sport"],
        "age": float(medians["age"]),
        "height": float(medians["height"]),
        "height_missing": 0,
        "delegation_size": float(medians["delegation_size"]),
        "delegation_num_sports": float(medians["delegation_num_sports"]),
    }
    factors = []
    # Country context includes delegation size/sports (all derived from the NOC).
    r = dict(row)
    r["country_code"] = baseline["country_code"]
    r["delegation_size"] = baseline["delegation_size"]
    r["delegation_num_sports"] = baseline["delegation_num_sports"]
    factors.append(("Country (NOC + delegation size)", current_prob - predict_row(r)))
    for label, keys in [
        ("Sport", ["sport"]),
        ("Gender", ["gender"]),
        ("Age", ["age"]),
        ("Height (incl. missing flag)", ["height", "height_missing"]),
    ]:
        r = dict(row)
        for k in keys:
            r[k] = baseline[k]
        factors.append((label, current_prob - predict_row(r)))
    factors.sort(key=lambda x: abs(x[1]), reverse=True)
    return factors


def prediction_html(proba: float, predicted: bool, confidence: float, factors: list[tuple[str, float]]) -> str:
    threshold = METADATA["threshold"]
    color = "#1f7a4d" if predicted else "#8a4b08"
    label = "MEDAL WINNER" if predicted else "NO MEDAL"
    pos = [f for f in factors if f[1] > 0][:2]
    neg = [f for f in factors if f[1] < 0][:2]
    pos_txt = ", ".join(f"{n} (+{v:.3f})" for n, v in pos) if pos else "none"
    neg_txt = ", ".join(f"{n} ({v:.3f})" for n, v in neg) if neg else "none"
    return f"""
    <div style="padding:16px;border:1px solid #dde4ee;border-radius:12px;background:#fbfcff">
      <div style="font-size:13px;color:#667">Predicted outcome (threshold = {threshold:.3f})</div>
      <div style="font-size:30px;font-weight:800;color:{color};margin:4px 0">{label}</div>
      <div style="font-size:15px;margin:4px 0">Probability of winning a medal: <b>{proba:.1%}</b></div>
      <div style="font-size:15px;margin:4px 0">Confidence score: <b>{confidence:.1%}</b>
        <span style="font-size:12px;color:#667">(probability of the predicted class)</span></div>
      <div style="height:10px;background:#e6ebf3;border-radius:6px;overflow:hidden;margin:8px 0">
        <div style="height:10px;width:{proba*100:.1f}%;background:{color}"></div>
      </div>
      <div style="font-size:13px;color:#334;margin-top:8px">
        <b>Explanation (occlusion vs training baseline):</b><br>
        Pushes toward medal: {html.escape(pos_txt)}<br>
        Pushes away from medal: {html.escape(neg_txt)}
      </div>
      <div style="font-size:11px;color:#777;margin-top:8px">
        Confidence is the model probability for the predicted class, not a guarantee of the real outcome.
        Weight is not used by the model (97% missing in the dataset).
      </div>
    </div>
    """


def predict_medal(gender, country_code, sport, age, height, height_unknown, weight, state):
    if MODEL is None or METADATA is None:
        return (
            "<div style='padding:16px;color:#a00'>Model not found. Run <code>python train.py</code> first.</div>",
            empty_figure("No model loaded"),
            MONITOR.stats_html() if MONITOR else "",
            state or {},
        )
    t0 = time.perf_counter()
    country_code = str(country_code)
    cstats = METADATA.get("country_stats", {}).get(
        country_code,
        {
            "delegation_size": int(METADATA["medians"]["delegation_size"]),
            "delegation_num_sports": int(METADATA["medians"]["delegation_num_sports"]),
        },
    )
    height_missing = 1 if height_unknown else 0
    height_value = np.nan if height_unknown else float(height)
    row = {
        "gender": str(gender),
        "country_code": country_code,
        "sport": str(sport),
        "age": float(age),
        "height": height_value,
        "height_missing": int(height_missing),
        "delegation_size": int(cstats["delegation_size"]),
        "delegation_num_sports": int(cstats["delegation_num_sports"]),
    }
    proba = predict_row(row)
    threshold = float(METADATA["threshold"])
    predicted = proba >= threshold
    confidence = max(proba, 1.0 - proba)
    factors = explain_prediction(row, proba)
    pred_html = prediction_html(proba, predicted, confidence, factors)

    exp_df = pd.DataFrame(factors, columns=["factor", "contribution"])
    exp_df = exp_df.sort_values("contribution", ascending=True)
    exp_fig = go.Figure(
        go.Bar(
            x=exp_df["contribution"],
            y=exp_df["factor"],
            orientation="h",
            marker_color=["#2e7d32" if v >= 0 else "#c62828" for v in exp_df["contribution"]],
            hovertemplate="%{y}<br>Δ probability = %{x:+.3f}<extra></extra>",
        )
    )
    exp_fig.update_layout(
        title="Feature contribution to this prediction (Δ probability vs baseline)",
        height=330,
        margin=dict(l=20, r=20, t=55, b=30),
        xaxis_title="Change in medal probability",
        yaxis_title="",
    )

    latency_ms = (time.perf_counter() - t0) * 1000.0
    log_features = {
        "gender": row["gender"],
        "country_code": row["country_code"],
        "sport": row["sport"],
        "age": row["age"],
        "height": None if height_unknown else row["height"],
        "height_missing": row["height_missing"],
        "delegation_size": row["delegation_size"],
        "delegation_num_sports": row["delegation_num_sports"],
        "weight_display_only": float(weight),
    }
    new_state = dict(state or {})
    if MONITOR is not None:
        event = MONITOR.log_prediction(
            log_features,
            proba,
            predicted,
            latency_ms,
            top_factors=[(name, round(float(val), 4)) for name, val in factors],
        )
        new_state["query_id"] = event["query_id"]
        new_state["probability"] = proba
        new_state["predicted"] = predicted
        monitor_html = MONITOR.stats_html()
    else:
        new_state["query_id"] = None
        monitor_html = ""
    return pred_html, exp_fig, monitor_html, new_state


def log_feedback(score, state):
    state = state or {}
    query_id = state.get("query_id")
    if MONITOR is None or not query_id:
        return "Run a prediction first, then send feedback.", ""
    msg = MONITOR.log_feedback(query_id, int(score))
    return msg, MONITOR.stats_html()


def initial_load(nocs, sports, medal_types):
    # Small client-hydration delay so Plotly components exist before the
    # first server response arrives (Gradio 6 initial-render workaround).
    time.sleep(2.5)
    return update_all(nocs, sports, medal_types)


# ----------------------------- UI ------------------------------------------
CSS = """
.gradio-container {max-width: 1500px !important;}
footer {display: none !important;}
"""

with gr.Blocks(title="Paris 2024 Olympics — Analytics & ML") as demo:
    gr.Markdown(
        "# 🏅 Paris 2024 Olympic Games — Analytics & ML Dashboard\n"
        "Descriptive analytics, athlete profiles, competition schedule, and an explainable medal-winner classifier. "
        "Dataset: Kaggle `piterfm/paris-2024-olympic-summer-games`. "
        "Missing data is explicitly labelled (photos, venue coordinates, height/weight)."
    )

    with gr.Row():
        noc_filter = gr.Dropdown(
            choices=NOC_OPTIONS,
            value=[],
            multiselect=True,
            label="Country (NOC)",
            info="Leave empty for all countries",
            scale=2,
        )
        sport_filter = gr.Dropdown(
            choices=SPORT_OPTIONS,
            value=[],
            multiselect=True,
            label="Sport",
            info="Leave empty for all sports",
            scale=2,
        )
        medal_filter = gr.CheckboxGroup(
            choices=MEDAL_OPTIONS,
            value=MEDAL_OPTIONS,
            label="Medal type",
            scale=1,
        )

    with gr.Tabs():
        with gr.Tab("1 · Overview & KPIs"):
            kpi_out = gr.HTML()
            with gr.Row():
                donut_out = gr.Plot()
                top10_out = gr.Plot()

        with gr.Tab("2 · Global & Continental Analysis"):
            choro_out = gr.Plot()
            choro_note = gr.Markdown()
            hierarchy_out = gr.Plot()
            with gr.Row():
                comp_country_out = gr.Plot()
                comp_continent_out = gr.Plot()

        with gr.Tab("3 · Athlete Performance & Profiles"):
            athlete_dropdown = gr.Dropdown(
                choices=[],
                value=None,
                label="Search athlete (type to filter)",
                filterable=True,
                scale=3,
            )
            profile_out = gr.HTML()
            with gr.Row():
                violin_out = gr.Plot()
                gender_out = gr.Plot()
            box_out = gr.Plot()

        with gr.Tab("4 · Competition Arena & Schedule"):
            with gr.Row():
                sched_note_out = gr.Markdown()
            gantt_out = gr.Plot()
            venue_map_out = gr.Plot()
            venue_note_out = gr.Markdown()

        with gr.Tab("5 · ML Medal Predictor"):
            gr.Markdown(
                "### Interactive medal-winner prediction\n"
                "Features used by the model are **known before the competition**: gender, NOC, sport, age, "
                "height (with missing flag) and country delegation size. "
                "**No medal/result data is used as input.** Weight is shown for context only because 97% of "
                "weight values are missing in the dataset."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    ml_gender = gr.Radio(["Male", "Female"], value=METADATA["modes"]["gender"] if METADATA else "Male", label="Gender")
                    ml_country = gr.Dropdown(
                        choices=NOC_OPTIONS,
                        value=METADATA["modes"]["country_code"] if METADATA else "USA",
                        label="Country (NOC)",
                        filterable=True,
                    )
                    ml_sport = gr.Dropdown(
                        choices=SPORT_OPTIONS,
                        value=METADATA["modes"]["sport"] if METADATA else "Athletics",
                        label="Sport",
                        filterable=True,
                    )
                    ml_age = gr.Slider(15, 50, value=int(round(METADATA["medians"]["age"])) if METADATA else 26, step=1, label="Age")
                    ml_height = gr.Slider(140, 220, value=int(round(METADATA["medians"]["height"])) if METADATA else 178, step=1, label="Height (cm)")
                    ml_height_unknown = gr.Checkbox(value=False, label="Height unknown / missing in dataset")
                    ml_weight = gr.Slider(40, 130, value=75, step=1, label="Weight (kg) — display only, not used by model")
                    ml_predict_btn = gr.Button("Predict medal probability", variant="primary")
                with gr.Column(scale=2):
                    ml_prediction_out = gr.HTML()
                    ml_explanation_out = gr.Plot()
                    with gr.Row():
                        ml_feedback_up = gr.Button("👍 Good prediction")
                        ml_feedback_down = gr.Button("👎 Bad prediction")
                    ml_feedback_status = gr.Markdown()
                    ml_monitor_out = gr.HTML(value=MONITOR.stats_html() if MONITOR else "")
            gr.Markdown(
                "**Monitoring:** every query, prediction, latency, feedback and the prediction-drift indicator "
                "(PSI of the rolling 50-prediction probability window vs the training score distribution) is logged "
                "to W&B and appended locally to `model/inference_log.jsonl`. "
                "PSI < 0.1 = stable, 0.1–0.2 = moderate drift, ≥ 0.2 = high drift."
            )

    # Initial render
    initial = update_all([], [], MEDAL_OPTIONS)
    outputs_all = [
        kpi_out,
        donut_out,
        top10_out,
        choro_out,
        hierarchy_out,
        comp_country_out,
        comp_continent_out,
        choro_note,
        athlete_dropdown,
        profile_out,
        violin_out,
        box_out,
        gender_out,
        gantt_out,
        sched_note_out,
        venue_map_out,
        venue_note_out,
    ]
    for comp, value in zip(outputs_all, initial):
        if isinstance(comp, gr.Plot):
            comp.value = value
        elif isinstance(comp, gr.HTML):
            comp.value = value
        elif isinstance(comp, gr.Markdown):
            comp.value = value
    athlete_initial = initial[8]
    if isinstance(athlete_initial, dict):
        athlete_dropdown.choices = athlete_initial.get("choices", [])
        athlete_dropdown.value = athlete_initial.get("value")
    else:
        athlete_dropdown.choices = getattr(athlete_initial, "choices", [])
        athlete_dropdown.value = getattr(athlete_initial, "value", None)

    for filt in [noc_filter, sport_filter, medal_filter]:
        filt.change(
            fn=update_all,
            inputs=[noc_filter, sport_filter, medal_filter],
            outputs=outputs_all,
        )

    demo.load(
        fn=initial_load,
        inputs=[noc_filter, sport_filter, medal_filter],
        outputs=outputs_all,
    )

    athlete_dropdown.change(fn=profile_card, inputs=[athlete_dropdown], outputs=[profile_out])

    ml_state = gr.State({})
    ml_predict_btn.click(
        fn=predict_medal,
        inputs=[ml_gender, ml_country, ml_sport, ml_age, ml_height, ml_height_unknown, ml_weight, ml_state],
        outputs=[ml_prediction_out, ml_explanation_out, ml_monitor_out, ml_state],
    )
    ml_feedback_up.click(
        fn=lambda state: log_feedback(1, state),
        inputs=[ml_state],
        outputs=[ml_feedback_status, ml_monitor_out],
    )
    ml_feedback_down.click(
        fn=lambda state: log_feedback(-1, state),
        inputs=[ml_state],
        outputs=[ml_feedback_status, ml_monitor_out],
    )


_LANDING_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Paris 2024 Olympics — Analytics &amp; ML</title>
  <meta http-equiv="refresh" content="0; url=/app/">
  <script>window.location.replace("/app/");</script>
  <style>
    body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; margin: 0;
           min-height: 100vh; display: flex; align-items: center; justify-content: center;
           background: #f4f7fb; color: #16233a; }
    .card { background: #fff; border: 1px solid #dde4ee; border-radius: 14px;
            padding: 28px 34px; box-shadow: 0 8px 24px rgba(20, 40, 80, .08); text-align: center; }
    a { color: #1f3b73; font-weight: 600; }
  </style>
</head>
<body>
  <div class="card">
    <h1 style="margin:0 0 8px 0;font-size:20px">Paris 2024 Olympics — Analytics &amp; ML</h1>
    <p style="margin:0 0 12px 0;color:#5b6777">Opening the dashboard…</p>
    <a href="/app/">Open the dashboard</a>
  </div>
</body>
</html>
"""


def build_server_app():
    """FastAPI wrapper: tiny root/health endpoints + Gradio mounted at /app.

    Gradio's own index page is ~3 MB and takes ~0.8 s even on a fast local CPU,
    which exceeds Render's 5-second health-check / port-detection timeout on
    its free 0.1-CPU instance. Serving a tiny landing page on "/" and a tiny
    JSON probe on "/healthz" makes Render's checks instant while the full
    Gradio app stays available at /app/.
    """
    from fastapi import FastAPI, Response
    from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

    fastapi_app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @fastapi_app.get("/healthz", include_in_schema=False)
    def healthz():
        return JSONResponse({"status": "ok"})

    @fastapi_app.get("/robots.txt", include_in_schema=False)
    def robots():
        return PlainTextResponse("User-agent: *\nAllow: /\n")

    @fastapi_app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    @fastapi_app.get("/", include_in_schema=False)
    def landing():
        return HTMLResponse(_LANDING_HTML)

    return gr.mount_gradio_app(
        fastapi_app,
        demo,
        path="/app",
        css=CSS,
        show_error=True,
        # Single Python process (no Node SSR worker) to save memory.
        ssr_mode=False,
    )


if __name__ == "__main__":
    share = os.getenv("GRADIO_SHARE", "false").lower() in {"1", "true", "yes"}
    # Render (and most PaaS providers) inject the listening port via $PORT.
    host = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")
    port = int(os.getenv("GRADIO_SERVER_PORT") or os.getenv("PORT", "7860"))
    if share:
        demo.launch(
            server_name=host,
            server_port=port,
            show_error=True,
            css=CSS,
            share=True,
            ssr_mode=False,
        )
    else:
        import uvicorn

        server_app = build_server_app()
        print(f"[server] Gradio dashboard at /app/ · health at /healthz on {host}:{port}", flush=True)
        uvicorn.run(
            server_app,
            host=host,
            port=port,
            log_level="info",
            proxy_headers=True,
            forwarded_allow_ips="*",
        )
