"""Live inference monitoring for the Gradio app (W&B + local JSONL fallback).

Logs queries, predictions, latency, user feedback and a prediction-drift
indicator (PSI against the training score distribution).
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from wandb_config import get_wandb_mode

ROOT = Path(__file__).resolve().parent
LOG_PATH = ROOT / "model" / "inference_log.jsonl"


def compute_psi(probs: list[float], inner_edges: list[float], ref_props: list[float]) -> float:
    """Population Stability Index of predicted probabilities vs reference bins."""
    edges = np.concatenate(([-np.inf], np.asarray(inner_edges, dtype=float), [np.inf]))
    counts, _ = np.histogram(np.asarray(probs, dtype=float), bins=edges)
    props = counts / max(len(probs), 1)
    ref = np.asarray(ref_props, dtype=float)
    eps = 1e-6
    p = np.clip(props, eps, None)
    q = np.clip(ref, eps, None)
    return float(np.sum((p - q) * np.log(p / q)))


class InferenceMonitor:
    def __init__(self, metadata: dict):
        self.metadata = metadata
        self.ref_edges = metadata.get("reference_bin_edges", [])
        self.ref_props = metadata.get("reference_bin_proportions", [])
        self.ref_mean = float(metadata.get("reference_mean_prob", 0.0))
        self.threshold = float(metadata.get("threshold", 0.5))
        self.lock = threading.RLock()
        self.probs: deque[float] = deque(maxlen=50)
        self.events: list[dict] = []
        self.feedback_events: list[dict] = []
        self.latencies: deque[float] = deque(maxlen=200)
        self.feedback_up = 0
        self.feedback_down = 0
        self.step = 0
        self.wandb_run = None
        self.wandb_mode = get_wandb_mode()
        self.wandb_error = None
        self._init_wandb()

    def _init_wandb(self):
        if self.wandb_mode == "disabled":
            return
        try:
            import wandb

            kwargs = {
                "project": os.getenv("WANDB_PROJECT", "seds-2026-paris2024"),
                "name": f"gradio-monitoring-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
                "job_type": "inference-monitoring",
                "mode": self.wandb_mode,
                "config": {
                    "model_type": self.metadata.get("model_type"),
                    "threshold": self.threshold,
                    "reference_mean_prob": self.ref_mean,
                },
                "reinit": True,
            }
            entity = os.getenv("WANDB_ENTITY")
            if entity:
                kwargs["entity"] = entity
            self.wandb_run = wandb.init(**kwargs)
            self.wandb_mode = self.wandb_run.settings.mode
        except Exception as exc:  # pragma: no cover
            self.wandb_error = str(exc)
            self.wandb_run = None

    def _append_jsonl(self, record: dict):
        try:
            LOG_PATH.parent.mkdir(exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except Exception:
            pass

    def _drift(self) -> tuple[float | None, str]:
        with self.lock:
            n = len(self.probs)
            if n == 0 or not self.ref_edges:
                return None, "No predictions yet"
            psi = compute_psi(list(self.probs), self.ref_edges, self.ref_props)
        if n < 10:
            return psi, f"Collecting window ({n}/10 predictions)"
        if psi < 0.1:
            return psi, "Stable (PSI < 0.1)"
        if psi < 0.2:
            return psi, "Moderate drift (0.1 ≤ PSI < 0.2)"
        return psi, "High drift (PSI ≥ 0.2)"

    def _wandb_log(self, data: dict):
        if self.wandb_run is None:
            return
        try:
            self.step += 1
            self.wandb_run.log(data, step=self.step)
        except Exception as exc:  # pragma: no cover
            self.wandb_error = str(exc)

    def log_prediction(
        self,
        features: dict,
        probability: float,
        predicted_medal: bool,
        latency_ms: float,
        top_factors: list[tuple[str, float]] | None = None,
    ) -> dict:
        query_id = uuid.uuid4().hex[:10]
        psi, drift_status = self._drift()  # before appending current point
        with self.lock:
            self.probs.append(float(probability))
            self.latencies.append(float(latency_ms))
            psi, drift_status = self._drift()
            event = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "query_id": query_id,
                "features": features,
                "probability": float(probability),
                "predicted_medal": bool(predicted_medal),
                "threshold": self.threshold,
                "latency_ms": float(latency_ms),
                "drift_psi": psi,
                "drift_status": drift_status,
                "top_factors": top_factors or [],
                "feedback": None,
            }
            self.events.append(event)
            rolling_mean = float(np.mean(self.probs))
            avg_latency = float(np.mean(self.latencies))
            p95_latency = float(np.percentile(self.latencies, 95))
            total = len(self.events)
            n_drift = len(self.probs)

        record = {**event, "type": "prediction"}
        self._append_jsonl(record)

        table = None
        try:
            import wandb

            rows = [
                [
                    e["timestamp"],
                    e["query_id"],
                    e["features"].get("gender"),
                    e["features"].get("country_code"),
                    e["features"].get("sport"),
                    e["features"].get("age"),
                    e["features"].get("height"),
                    e["features"].get("height_missing"),
                    e["probability"],
                    e["predicted_medal"],
                    e["latency_ms"],
                    e["drift_psi"],
                    e["drift_status"],
                ]
                for e in self.events[-200:]
            ]
            table = wandb.Table(
                columns=[
                    "timestamp",
                    "query_id",
                    "gender",
                    "country_code",
                    "sport",
                    "age",
                    "height",
                    "height_missing",
                    "probability",
                    "predicted_medal",
                    "latency_ms",
                    "drift_psi",
                    "drift_status",
                ],
                data=rows,
            )
        except Exception:
            table = None

        payload = {
            "inference/total_queries": total,
            "inference/latency_ms": float(latency_ms),
            "inference/avg_latency_ms": avg_latency,
            "inference/p95_latency_ms": p95_latency,
            "inference/probability": float(probability),
            "inference/predicted_medal": int(predicted_medal),
            "inference/rolling_mean_prob": rolling_mean,
            "inference/reference_mean_prob": self.ref_mean,
            "inference/mean_prob_shift": rolling_mean - self.ref_mean,
            "inference/feedback_up": self.feedback_up,
            "inference/feedback_down": self.feedback_down,
            "inference/drift_psi": float(psi) if psi is not None else 0.0,
            "inference/drift_samples": n_drift,
        }
        if table is not None:
            payload["inference/inference_log"] = table
        self._wandb_log(payload)
        return event

    def log_feedback(self, query_id: str, score: int, comment: str = "") -> str:
        with self.lock:
            if score > 0:
                self.feedback_up += 1
            else:
                self.feedback_down += 1
            for event in self.events:
                if event["query_id"] == query_id:
                    event["feedback"] = score
                    break
            record = {
                "type": "feedback",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "query_id": query_id,
                "score": int(score),
                "comment": comment,
            }
            self.feedback_events.append(record)
            feedback_table = None
            try:
                import wandb

                feedback_table = wandb.Table(
                    columns=["timestamp", "query_id", "score", "comment"],
                    data=[
                        [f["timestamp"], f["query_id"], f["score"], f["comment"]]
                        for f in self.feedback_events[-200:]
                    ],
                )
            except Exception:
                feedback_table = None
        self._append_jsonl(record)
        payload = {
            "inference/feedback_up": self.feedback_up,
            "inference/feedback_down": self.feedback_down,
            "inference/last_feedback_score": int(score),
            "inference/feedback_ratio": self.feedback_up
            / max(self.feedback_up + self.feedback_down, 1),
        }
        if feedback_table is not None:
            payload["inference/feedback_log"] = feedback_table
        self._wandb_log(payload)
        return "Thanks — your feedback was logged to W&B monitoring." if score > 0 else "Thanks — negative feedback was logged to W&B monitoring."

    def stats(self) -> dict:
        with self.lock:
            total = len(self.events)
            avg_lat = float(np.mean(self.latencies)) if self.latencies else 0.0
            p95_lat = float(np.percentile(self.latencies, 95)) if self.latencies else 0.0
            rolling = float(np.mean(self.probs)) if self.probs else None
            n_window = len(self.probs)
        psi, drift_status = self._drift()
        return {
            "total": total,
            "avg_latency_ms": avg_lat,
            "p95_latency_ms": p95_lat,
            "rolling_mean_prob": rolling,
            "reference_mean_prob": self.ref_mean,
            "n_window": n_window,
            "psi": psi,
            "drift_status": drift_status,
            "feedback_up": self.feedback_up,
            "feedback_down": self.feedback_down,
            "wandb_mode": self.wandb_mode,
            "wandb_run_id": getattr(self.wandb_run, "id", None),
            "wandb_url": getattr(self.wandb_run, "url", None),
            "wandb_error": self.wandb_error,
        }

    def stats_html(self) -> str:
        s = self.stats()
        psi_txt = (
            f"{s['psi']:.3f}"
            if s["psi"] is not None and s["n_window"] >= 10
            else "—"
        )
        roll = f"{s['rolling_mean_prob']:.3f}" if s["rolling_mean_prob"] is not None else "—"
        run_link = ""
        if s["wandb_url"]:
            run_link = f'<a href="{s["wandb_url"]}" target="_blank">Open W&B run</a>'
        elif s["wandb_run_id"]:
            run_link = f"W&B run `{s['wandb_run_id']}` ({s['wandb_mode']})"
        elif s["wandb_error"]:
            run_link = f"W&B unavailable: {s['wandb_error'][:80]}"
        else:
            run_link = "W&B disabled"
        return f"""
        <div style="display:flex;flex-wrap:wrap;gap:10px;margin-top:8px">
          <div style="flex:1;min-width:150px;padding:10px;border:1px solid #ddd;border-radius:8px">
            <div style="font-size:12px;color:#666">Predictions logged</div>
            <div style="font-size:22px;font-weight:700">{s['total']}</div>
          </div>
          <div style="flex:1;min-width:150px;padding:10px;border:1px solid #ddd;border-radius:8px">
            <div style="font-size:12px;color:#666">Avg / P95 latency</div>
            <div style="font-size:20px;font-weight:700">{s['avg_latency_ms']:.1f} / {s['p95_latency_ms']:.1f} ms</div>
          </div>
          <div style="flex:1;min-width:170px;padding:10px;border:1px solid #ddd;border-radius:8px">
            <div style="font-size:12px;color:#666">Rolling mean prob (n={s['n_window']})</div>
            <div style="font-size:20px;font-weight:700">{roll}</div>
            <div style="font-size:11px;color:#666">reference: {s['reference_mean_prob']:.3f}</div>
          </div>
          <div style="flex:1;min-width:190px;padding:10px;border:1px solid #ddd;border-radius:8px">
            <div style="font-size:12px;color:#666">Prediction drift (PSI)</div>
            <div style="font-size:20px;font-weight:700">{psi_txt}</div>
            <div style="font-size:12px">{s['drift_status']}</div>
          </div>
          <div style="flex:1;min-width:140px;padding:10px;border:1px solid #ddd;border-radius:8px">
            <div style="font-size:12px;color:#666">Feedback</div>
            <div style="font-size:20px;font-weight:700">👍 {s['feedback_up']} · 👎 {s['feedback_down']}</div>
          </div>
        </div>
        <div style="margin-top:6px;font-size:12px;color:#666">
          Logging: {run_link} · events are also appended to <code>model/inference_log.jsonl</code>.
        </div>
        """
