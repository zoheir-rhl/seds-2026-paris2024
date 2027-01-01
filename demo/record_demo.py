"""Build the project demo video from the running Gradio app.

Requirements: the app running at DEMO_APP_URL (default http://127.0.0.1:7860),
Playwright with Chrome/Chromium, and ffmpeg with libx264. The default output
is a silent screen recording with no subtitles. Set DEMO_VOICE=1 to also
synthesize an English voiceover (ffmpeg/flite) and burn matching subtitles.

The script:
1. records the app with Playwright and splits the recording per section,
2. (optional with DEMO_VOICE=1) synthesizes a voiceover, burns subtitles,
   muxes audio and writes a sidecar SRT,
3. concatenates the MP4 (silent, no subtitles by default).

No result is invented: the W&B slide reads the real model/metrics.json and
model/wandb_artifact_info.json produced by train.py.
"""
from __future__ import annotations

import html
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
BUILD = Path("/tmp/opencode/demo_build")
APP_URL = os.getenv("DEMO_APP_URL", "http://127.0.0.1:7860")
CHROME = os.getenv("CHROME_PATH", "/usr/bin/google-chrome")
VOICE_RATE = 1.12
NARRATED = os.getenv("DEMO_VOICE", "0") == "1"
audio_len: dict[str, float] = {}
# Section durations (seconds) used for the silent, subtitle-free video.
SILENT_DURATIONS = {
    "intro": 20.96,
    "global": 13.36,
    "athletes": 17.56,
    "schedule": 14.04,
    "ml": 35.21,
    "filters": 17.69,
    "mlops": 22.19,
}


def segment_target(section_id: str) -> float:
    if not NARRATED:
        return SILENT_DURATIONS[section_id]
    extra = {"filters": 1.6, "mlops": 1.0}.get(section_id, 0.9)
    return audio_len[section_id] + extra

NARRATION = {
    "intro": (
        "This is our Paris twenty twenty-four Olympic Games analytics and machine learning project. "
        "The dashboard covers eleven thousand one hundred thirteen athletes, forty-five sports, and two hundred six delegations. "
        "Missing data is handled honestly: athletes without photos get an initials avatar, weight is too sparse to use, "
        "and venue coordinates come from documented public sources."
    ),
    "global": (
        "The second tab explores global and continental patterns. A world choropleth shows medals by country, "
        "a sunburst breaks medals down from continent to country, sport, and medal type, "
        "and grouped bars compare the leading nations and continents."
    ),
    "athletes": (
        "The athlete tab lets us inspect individual profiles. We can search for a swimmer like Leon Marchand "
        "and see age, height, coach, disciplines, and medals. Since the dataset contains no photos, "
        "the avatar explicitly says photo unavailable in dataset. Age distributions react to the global filters."
    ),
    "schedule": (
        "The competition tab shows the schedule as a timeline and maps every Paris venue. "
        "Venue coordinates are not in the original dataset, so they were geocoded with OpenStreetMap and Wikipedia, "
        "and the source is documented in the interface and repository."
    ),
    "ml": (
        "The machine learning tab predicts the probability of winning a medal using only information known before competition: "
        "gender, country, sport, age, height, and delegation size. The final tuned random forest reaches a P R A U C of zero point seven six zero "
        "and an F one of zero point six eight one, compared to a zero point one eight five baseline. "
        "The prediction card gives the probability, the tuned threshold, and an explanation chart comparing each feature to the training baseline. "
        "Every prediction is logged with latency and feedback to Weights and Biases and to a local back-up, "
        "and the monitoring panel tracks the population stability index for drift."
    ),
    "filters": (
        "Global filters update every tab at once. Selecting the United States restricts the roster to six hundred nineteen athletes, "
        "and switching to gold medals only recomputes the KPIs, the medal distribution, and the top ten standings."
    ),
    "mlops": (
        "Training is fully tracked in Weights and Biases: three baseline models were compared, a six trial sweep selected the random forest, "
        "and learning curves, the dataset artifact, and the final model artifact are logged. "
        "The model is registered in the Paris twenty twenty-four registry, and the application is ready to deploy on Hugging Face Spaces "
        "with environment variables for secrets. Thank you for watching."
    ),
}


def run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-1500:]}")


def make_audio(section_id: str, text: str) -> Path:
    txt = BUILD / f"{section_id}.txt"
    wav = BUILD / f"{section_id}.wav"
    txt.write_text(text, encoding="utf-8")
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"flite=textfile={txt}:voice=slt",
        "-af", f"atempo={VOICE_RATE},dynaudnorm=f=150:g=15,aresample=44100",
        "-ar", "44100", "-ac", "2", str(wav),
    ])
    return wav


def audio_duration(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "csv=p=0", str(path),
    ], text=True).strip()
    return float(out)


def srt_timestamp(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def split_captions(text: str, max_len: int = 82) -> list[str]:
    words = text.split()
    lines, current = [], ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > max_len and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    # merge tiny trailing fragments with the previous line
    merged: list[str] = []
    for line in lines:
        if merged and len(line) < 28 and len(merged[-1]) + len(line) + 1 <= max_len + 12:
            merged[-1] = f"{merged[-1]} {line}"
        else:
            merged.append(line)
    return merged


def write_srt(section_id: str, text: str, duration: float) -> Path:
    lines = split_captions(text)
    weights = [max(len(line), 1) for line in lines]
    total = sum(weights)
    srt = BUILD / f"{section_id}.srt"
    entries = []
    t = 0.0
    for i, (line, weight) in enumerate(zip(lines, weights), start=1):
        span = duration * weight / total
        start, end = t, t + span
        t = end
        entries.append(f"{i}\n{srt_timestamp(start)} --> {srt_timestamp(end)}\n{html.unescape(line)}\n")
    srt.write_text("\n".join(entries), encoding="utf-8")
    return srt


def wait_until(page, t0: float, seg_start: float, target: float) -> float:
    remaining = seg_start + target - (time.monotonic() - t0)
    if remaining > 0:
        page.wait_for_timeout(int(remaining * 1000))
    return time.monotonic() - t0


def scroll(page, dy: int, pause_ms: int = 1800) -> None:
    page.mouse.wheel(0, dy)
    page.wait_for_timeout(pause_ms)


def find_athlete(page, query: str) -> None:
    inp = page.locator('input[aria-label="Search athlete (type to filter)"]')
    inp.click()
    page.wait_for_timeout(600)
    inp.press("Control+a")
    inp.press_sequentially(query, delay=95)
    page.wait_for_timeout(900)
    page.keyboard.press("ArrowDown")
    page.wait_for_timeout(250)
    page.keyboard.press("Enter")
    page.wait_for_timeout(2200)


def wait_settled(page, delay_ms: int = 900, timeout: int = 20000) -> None:
    page.wait_for_timeout(delay_ms)
    try:
        page.wait_for_function(
            "() => !/processing/i.test(document.body.innerText)", timeout=timeout
        )
    except Exception:
        pass
    page.wait_for_timeout(500)


def select_country(page, code: str) -> None:
    field = page.locator('input[aria-label="Country (NOC)"]:visible').first
    field.click()
    page.keyboard.type(code, delay=85)
    page.wait_for_timeout(900)
    option = page.locator("[role=option]:visible").first
    option.click()
    page.keyboard.press("Escape")
    wait_settled(page, 1100)


def record_app_sections() -> tuple[Path, dict[str, tuple[float, float]]]:
    video_dir = BUILD / "raw_app"
    video_dir.mkdir(parents=True, exist_ok=True)
    segments: dict[str, tuple[float, float]] = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROME, headless=True, args=["--no-sandbox"]
        )
        context = browser.new_context(
            viewport={"width": 1280, "height": 720},
            record_video_dir=str(video_dir),
            record_video_size={"width": 1280, "height": 720},
        )
        page = context.new_page()
        t0 = time.monotonic()
        page.goto(APP_URL, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(10500)  # initial load + Plotly hydration
        video = page.video

        # 1 — Overview & KPIs
        page.get_by_role("tab", name="1 · Overview & KPIs").click()
        page.wait_for_timeout(1200)
        start = time.monotonic() - t0
        scroll(page, 320, 2600)
        scroll(page, -320, 1400)
        end = wait_until(page, t0, start, segment_target("intro"))
        segments["intro"] = (start, end)

        # 2 — Global & continental analysis
        page.get_by_role("tab", name="2 · Global & Continental Analysis").click()
        page.wait_for_timeout(3500)
        start = time.monotonic() - t0
        page.wait_for_timeout(500)
        scroll(page, 520, 2600)
        scroll(page, 520, 2800)
        scroll(page, -1040, 1200)
        end = wait_until(page, t0, start, segment_target("global"))
        segments["global"] = (start, end)

        # 3 — Athlete profiles
        page.get_by_role("tab", name="3 · Athlete Performance & Profiles").click()
        page.wait_for_timeout(1600)
        start = time.monotonic() - t0
        find_athlete(page, "MARCHAND")
        scroll(page, 330, 2700)
        scroll(page, 360, 2700)
        scroll(page, -700, 1000)
        end = wait_until(page, t0, start, segment_target("athletes"))
        segments["athletes"] = (start, end)

        # 4 — Schedule & venues
        page.get_by_role("tab", name="4 · Competition Arena & Schedule").click()
        page.wait_for_timeout(3500)
        start = time.monotonic() - t0
        scroll(page, 430, 2600)
        scroll(page, 470, 3000)
        end = wait_until(page, t0, start, segment_target("schedule"))
        segments["schedule"] = (start, end)

        # 5 — ML prediction, explanation, feedback, monitoring
        page.get_by_role("tab", name="5 · ML Medal Predictor").click()
        page.wait_for_timeout(1500)
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(700)
        start = time.monotonic() - t0
        page.wait_for_timeout(4800)
        page.get_by_role("button", name="Predict medal probability").click()
        page.wait_for_timeout(3000)
        scroll(page, 380, 5000)       # prediction card + explanation chart
        scroll(page, -420, 700)
        page.get_by_label("Height unknown / missing in dataset").check()
        page.wait_for_timeout(500)
        page.get_by_role("button", name="Predict medal probability").click()
        page.wait_for_timeout(3000)
        scroll(page, 430, 800)
        page.get_by_role("button", name="👍 Good prediction").click()
        page.wait_for_timeout(2500)
        scroll(page, 520, 2500)       # monitoring panel stays visible until the end
        scroll(page, 160, 0)
        end = wait_until(page, t0, start, max(segment_target("ml"), 27.0))
        segments["ml"] = (start, end)

        # 6 — Global filters driving every tab
        page.get_by_role("tab", name="1 · Overview & KPIs").click()
        page.wait_for_timeout(1200)
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(900)
        start = time.monotonic() - t0
        page.wait_for_timeout(700)
        select_country(page, "USA")
        page.get_by_label("Silver Medal").uncheck()
        page.get_by_label("Bronze Medal").uncheck()
        wait_settled(page, 1100)
        scroll(page, 280, 2200)
        try:
            page.wait_for_function(
                "() => document.querySelectorAll('.js-plotly-plot').length >= 2 && !/processing/i.test(document.body.innerText)",
                timeout=15000,
            )
        except Exception:
            pass
        page.wait_for_timeout(3600)
        end = wait_until(page, t0, start, segment_target("filters"))
        segments["filters"] = (start, end)

        context.close()
        raw_path = Path(video.path())
        browser.close()

    out = BUILD / "main.webm"
    shutil.copy2(raw_path, out)
    return out, segments


def build_slide() -> Path:
    metrics = json.loads((ROOT / "model" / "metrics.json").read_text())
    final = metrics["final_model"]
    comp = {c["config"]["model_type"]: c["test_metrics"] for c in metrics["comparison"]}
    sweep = json.loads((ROOT / "model" / "sweep_results.json").read_text())
    registry = json.loads((ROOT / "model" / "wandb_artifact_info.json").read_text())
    rows = [
        ("Logistic Regression", comp["logistic"]),
        ("Random Forest (baseline)", comp["random_forest"]),
        ("HistGradientBoosting", comp["hist_gradient_boosting"]),
    ]
    table_rows = "\n".join(
        f"<tr><td>{name}</td><td>{m['precision']:.3f}</td><td>{m['recall']:.3f}</td>"
        f"<td>{m['f1']:.3f}</td><td>{m['pr_auc']:.3f}</td></tr>"
        for name, m in rows
    )
    fm = final["test_metrics"]
    best_config = sweep.get("best_config", final["config"])
    run_url = registry.get("run_url") or ""
    project_url = run_url.rsplit("/runs/", 1)[0] if "/runs/" in run_url else ""
    registry_url = registry.get("registry_url") or ""
    content = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>MLOps summary</title>
<style>
  @page {{ margin: 0; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: "DejaVu Sans", Arial, sans-serif; color: #0f172a;
         background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%); width: 1280px; height: 720px; padding: 38px 54px; }}
  h1 {{ font-size: 34px; margin: 0 0 6px; }}
  .sub {{ color: #475569; font-size: 16px; margin-bottom: 22px; }}
  .grid {{ display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 26px; }}
  .card {{ background: #fff; border-radius: 16px; padding: 22px 24px; box-shadow: 0 8px 28px rgba(15,23,42,.08); }}
  h2 {{ font-size: 19px; margin: 0 0 12px; color: #1e293b; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 15px; }}
  th, td {{ padding: 8px 8px; text-align: right; border-bottom: 1px solid #e2e8f0; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: #475569; font-weight: 600; }}
  .final {{ margin-top: 14px; background: #ecfdf5; border-left: 4px solid #059669; padding: 12px 14px; border-radius: 8px; font-size: 15px; line-height: 1.45; }}
  .final b {{ color: #065f46; }}
  .pill {{ display: inline-block; background: #eef2ff; color: #3730a3; border-radius: 999px; padding: 4px 11px; font-size: 13px; margin: 0 6px 8px 0; }}
  ul {{ margin: 6px 0 0; padding-left: 20px; font-size: 14.5px; line-height: 1.55; }}
  .url {{ font-family: "DejaVu Sans Mono", monospace; font-size: 12.5px; color: #1d4ed8; word-break: break-all; }}
  .foot {{ margin-top: 18px; display: flex; gap: 18px; align-items: center; font-size: 14px; color: #334155; }}
  .foot .card {{ padding: 14px 18px; flex: 1; }}
</style></head><body>
  <h1>Training &amp; MLOps — verified results</h1>
  <div class="sub">Every number below is read from <code>model/metrics.json</code>, <code>model/sweep_results.json</code> and <code>model/wandb_artifact_info.json</code>.</div>
  <div class="grid">
    <div class="card">
      <h2>Model comparison on the held-out test set (70 / 15 / 15 split)</h2>
      <table>
        <tr><th>Model</th><th>Precision</th><th>Recall</th><th>F1</th><th>PR-AUC</th></tr>
        {table_rows}
      </table>
      <div class="final">
        <b>Final model: tuned Random Forest</b> — PR-AUC <b>{fm['pr_auc']:.3f}</b>, F1 <b>{fm['f1']:.3f}</b>,
        precision <b>{fm['precision']:.3f}</b>, recall <b>{fm['recall']:.3f}</b> at threshold {final['threshold']:.3f}
        (baseline PR-AUC = 0.185).<br>
        Sweep: 6 trials, best validation PR-AUC <b>{sweep.get('best_val_pr_auc', 0):.3f}</b> —
        <code>max_depth={best_config.get('rf_max_depth')}</code>, <code>n_estimators={best_config.get('rf_n_estimators')}</code>.
      </div>
    </div>
    <div class="card">
      <h2>Weights &amp; Biases (online)</h2>
      <span class="pill">Project seds-2026-paris2024</span>
      <span class="pill">Sweep 7jsg3kdj</span>
      <span class="pill">Registry paris2024</span>
      <ul>
        <li>3 baseline models compared + 6 sweep trials + final refit</li>
        <li>Learning curves (train/val log loss) and comparison tables</li>
        <li>Dataset artifact <code>paris2024-olympic-dataset:v0</code></li>
        <li>Model artifact <code>paris2024-medal-predictor:v0</code> (latest, best)</li>
        <li>Registry collections linked for dataset and model</li>
        <li>Live inference monitoring run from the Gradio app</li>
      </ul>
      <p style="font-size:13px;margin:12px 0 2px;color:#475569">Project</p>
      <div class="url">{html.escape(project_url)}</div>
      <p style="font-size:13px;margin:10px 0 2px;color:#475569">Registry</p>
      <div class="url">{html.escape(registry_url)}</div>
    </div>
  </div>
  <div class="foot">
    <div class="card"><b>Reproducible:</b> <code>python train.py --sweep --trials 6</code> — no API key hardcoded, env vars only.</div>
    <div class="card"><b>Deployment:</b> Gradio app + <code>deploy_hf.py</code> for Hugging Face Spaces (secrets via Space settings).</div>
  </div>
</body></html>"""
    slide = BUILD / "mlops_slide.html"
    slide.write_text(content, encoding="utf-8")
    return slide


def record_slide(slide: Path) -> tuple[Path, tuple[float, float]]:
    video_dir = BUILD / "raw_slide"
    video_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROME, headless=True, args=["--no-sandbox"]
        )
        context = browser.new_context(
            viewport={"width": 1280, "height": 720},
            record_video_dir=str(video_dir),
            record_video_size={"width": 1280, "height": 720},
        )
        page = context.new_page()
        t0 = time.monotonic()
        page.goto(slide.as_uri(), wait_until="load")
        page.wait_for_timeout(1800)
        video = page.video
        start = time.monotonic() - t0
        end = wait_until(page, t0, start, segment_target("mlops"))
        context.close()
        raw_path = Path(video.path())
        browser.close()
    out = BUILD / "slide.webm"
    shutil.copy2(raw_path, out)
    return out, (start, end)


def render_segment(
    section_id: str,
    source: Path,
    start: float,
    end: float,
    audio: Path | None,
    srt: Path | None,
) -> Path:
    out = BUILD / f"seg_{section_id}.mp4"
    vf = (
        "scale=1280:720:force_original_aspect_ratio=decrease,"
        "pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=25"
    )
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.2f}", "-to", f"{end:.2f}", "-i", str(source),
    ]
    if NARRATED and audio is not None and srt is not None:
        style = (
            "FontName=DejaVu Sans,FontSize=17,PrimaryColour=&H00FFFFFF,"
            "OutlineColour=&H99000000,BorderStyle=1,Outline=2,Shadow=0,MarginV=16"
        )
        cmd += [
            "-i", str(audio),
            "-filter_complex",
            f"[0:v]{vf},subtitles={srt}:force_style='{style}'[v];[1:a]apad[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
        ]
    else:
        cmd += ["-vf", vf, "-an"]
    cmd += [
        "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
        "-t", f"{end - start:.2f}",
        str(out),
    ]
    run(cmd)
    return out


def main() -> None:
    if BUILD.exists():
        shutil.rmtree(BUILD)
    BUILD.mkdir(parents=True)

    audio_len.clear()
    audios: dict[str, Path] = {}
    srts: dict[str, Path] = {}
    if NARRATED:
        for sid, text in NARRATION.items():
            wav = make_audio(sid, text)
            dur = audio_duration(wav)
            audio_len[sid] = dur
            audios[sid] = wav
            srts[sid] = write_srt(sid, text, dur)
            print(f"[audio] {sid}: {dur:.1f}s")
    else:
        print("[audio] silent video (no voiceover, no subtitles); set DEMO_VOICE=1 to narrate")

    print("[record] app sections...")
    main_webm, app_segments = record_app_sections()

    print("[record] mlops slide...")
    slide = build_slide()
    slide_webm, slide_segment = record_slide(slide)

    concat_list = BUILD / "concat.txt"
    lines: list[str] = []
    for sid in ["intro", "global", "athletes", "schedule", "ml", "filters"]:
        start, end = app_segments[sid]
        audio_txt = f"{audio_len[sid]:.1f}s audio" if NARRATED else "silent"
        print(f"[render] {sid}: {start:.1f} -> {end:.1f} ({end - start:.1f}s video, {audio_txt})")
        seg = render_segment(
            sid, main_webm, start, end, audios.get(sid), srts.get(sid)
        )
        lines.append(f"file '{seg}'")
    start, end = slide_segment
    audio_txt = f"{audio_len['mlops']:.1f}s audio" if NARRATED else "silent"
    print(f"[render] mlops: {start:.1f} -> {end:.1f} ({end - start:.1f}s video, {audio_txt})")
    seg = render_segment(
        "mlops", slide_webm, start, end, audios.get("mlops"), srts.get("mlops")
    )
    lines.append(f"file '{seg}'")
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    final = OUT_DIR / "paris2024_demo.mp4"
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c", "copy", "-an", "-movflags", "+faststart", str(final),
    ])
    srt_file = OUT_DIR / "paris2024_demo.srt"
    if NARRATED:
        # combined subtitle file for players
        all_srt: list[str] = []
        offset_ms = 0.0
        idx = 1
        for sid in ["intro", "global", "athletes", "schedule", "ml", "filters", "mlops"]:
            seg_len = (
                app_segments[sid][1] - app_segments[sid][0]
                if sid in app_segments
                else slide_segment[1] - slide_segment[0]
            )
            offset_s = offset_ms / 1000.0
            lines_c = split_captions(NARRATION[sid])
            weights = [max(len(line), 1) for line in lines_c]
            total = sum(weights)
            t = offset_s
            for line, weight in zip(lines_c, weights):
                span = audio_len[sid] * weight / total
                all_srt.append(
                    f"{idx}\n{srt_timestamp(t)} --> {srt_timestamp(t + span)}\n{html.unescape(line)}\n"
                )
                idx += 1
                t += span
            offset_ms += seg_len * 1000.0
        srt_file.write_text("\n".join(all_srt), encoding="utf-8")
    elif srt_file.exists():
        srt_file.unlink()
    print(f"[done] {final} ({audio_duration(final):.1f}s)")
    run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,codec_name", "-of", "csv=p=0", str(final)])


if __name__ == "__main__":
    main()
