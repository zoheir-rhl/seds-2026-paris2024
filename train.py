"""Train, compare and track Paris 2024 medal-winner classifiers.

Usage:
    python train.py                 # compare 3 models, log to W&B, save best model
    python train.py --sweep         # hyperparameter sweep (W&B sweep if online, local random search offline)
    python train.py --model logistic --C 0.5

W&B is configured through environment variables only:
    WANDB_API_KEY   (if absent, runs are stored locally in offline mode)
    WANDB_PROJECT   (default: seds-2026-paris2024)
    WANDB_ENTITY    (optional)
    WANDB_MODE      (online / offline / disabled; default auto)
"""
from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import wandb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from compact_model import export_compact_model
from features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_athlete_features,
)
from wandb_config import get_wandb_mode

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)

DEFAULT_CONFIG = {
    "model_type": "logistic",
    "C": 1.0,
    "rf_max_depth": -1,
    "rf_n_estimators": 300,
    "rf_min_samples_leaf": 5,
    "hgb_learning_rate": 0.08,
    "hgb_max_iter": 200,
    "hgb_max_leaf_nodes": 31,
    "hgb_l2_regularization": 0.0,
    "seed": 42,
}

SWEEP_SPACE = {
    "model_type": ["logistic", "random_forest", "hist_gradient_boosting"],
    "C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
    "rf_max_depth": [-1, 8, 16, 24],
    "rf_n_estimators": [200, 400],
    "rf_min_samples_leaf": [1, 3, 5, 10],
    "hgb_learning_rate": [0.03, 0.05, 0.08, 0.12, 0.2],
    "hgb_max_iter": [100, 200, 300],
    "hgb_max_leaf_nodes": [15, 31, 63],
    "hgb_l2_regularization": [0.0, 0.1, 0.5, 1.0],
}

SWEEP_YAML_CONFIG = {
    "method": "random",
    "metric": {"name": "val_pr_auc", "goal": "maximize"},
    "parameters": {k: {"values": v} for k, v in SWEEP_SPACE.items()},
}


def wandb_mode() -> str:
    return get_wandb_mode()


def load_dataset() -> pd.DataFrame:
    athletes = pd.read_csv(DATA_DIR / "athletes.csv")
    medallists = pd.read_csv(DATA_DIR / "medallists.csv")
    df = build_athlete_features(athletes, medallists)
    return df


def make_splits(df: pd.DataFrame, seed: int = 42):
    y = df["medal_winner"].to_numpy()
    train_val, test = train_test_split(
        df, test_size=0.15, stratify=y, random_state=seed
    )
    train, val = train_test_split(
        train_val,
        test_size=0.15 / 0.85,
        stratify=train_val["medal_winner"],
        random_state=seed,
    )
    return train, val, test


def build_estimator(config: dict):
    mt = config["model_type"]
    if mt == "logistic":
        c_value = float(config.get("C", 1.0))
        lr_kwargs = dict(
            class_weight="balanced",
            max_iter=3000,
            solver="lbfgs",
        )
        # scikit-learn >= 1.10 renamed C to alpha (alpha = 1 / C).
        import inspect

        if "alpha" in inspect.signature(LogisticRegression).parameters:
            lr_kwargs["alpha"] = 1.0 / c_value
        else:
            lr_kwargs["C"] = c_value
        return LogisticRegression(**lr_kwargs)
    if mt == "random_forest":
        max_depth = int(config.get("rf_max_depth", -1))
        return RandomForestClassifier(
            n_estimators=int(config.get("rf_n_estimators", 300)),
            max_depth=None if max_depth <= 0 else max_depth,
            min_samples_leaf=int(config.get("rf_min_samples_leaf", 5)),
            class_weight="balanced_subsample",
            random_state=int(config.get("seed", 42)),
            n_jobs=-1,
        )
    if mt == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=int(config.get("hgb_max_iter", 200)),
            learning_rate=float(config.get("hgb_learning_rate", 0.08)),
            max_leaf_nodes=int(config.get("hgb_max_leaf_nodes", 31)),
            l2_regularization=float(config.get("hgb_l2_regularization", 0.0)),
            class_weight="balanced",
            random_state=int(config.get("seed", 42)),
            early_stopping=False,
        )
    raise ValueError(f"Unknown model_type: {mt}")


def build_pipeline(config: dict) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        [("prep", preprocessor), ("clf", build_estimator(config))]
    )


def binary_metrics(y_true, proba, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "log_loss": float(log_loss(y_true, np.clip(proba, 1e-6, 1 - 1e-6))),
        "accuracy": float(accuracy_score(y_true, pred)),
        "threshold": float(threshold),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "support_positive": int(y_true.sum()),
        "support_total": int(len(y_true)),
    }


def tune_threshold(y_true, proba) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    denom = precision + recall
    f1 = np.zeros_like(precision, dtype=float)
    np.divide(2 * precision * recall, denom, out=f1, where=denom > 0)
    if len(thresholds) == 0:
        return 0.5
    best_idx = int(np.argmax(f1[:-1]))
    return float(np.clip(thresholds[best_idx], 0.05, 0.95))


def compute_loss_curve(pipeline: Pipeline, X_train, y_train, seed: int = 42) -> dict:
    """Train/validation log-loss curve for the loss-curve requirement."""
    sizes, train_scores, val_scores = learning_curve(
        pipeline,
        X_train,
        y_train,
        train_sizes=np.array([0.25, 0.5, 0.75, 1.0]),
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed),
        scoring="neg_log_loss",
        n_jobs=1,
        shuffle=True,
        random_state=seed,
    )
    return {
        "train_size": [int(s) for s in sizes],
        "train_log_loss": [float(-s) for s in train_scores.mean(axis=1)],
        "val_log_loss": [float(-s) for s in val_scores.mean(axis=1)],
    }


def log_loss_curve(run, curve: dict, prefix: str = "loss_curve"):
    table = wandb.Table(
        columns=["train_size", "train_log_loss", "val_log_loss"],
        data=[
            [curve["train_size"][i], curve["train_log_loss"][i], curve["val_log_loss"][i]]
            for i in range(len(curve["train_size"]))
        ],
    )
    payload = {f"{prefix}_table": table}
    try:
        payload[f"{prefix}_plot"] = wandb.plot.line_series(
            xs=curve["train_size"],
            ys=[curve["train_log_loss"], curve["val_log_loss"]],
            keys=["train log loss", "validation log loss"],
            title="Learning curve — log loss",
            xname="training examples",
        )
    except Exception as exc:  # pragma: no cover - depends on wandb version
        print(f"[warn] line_series plot unavailable: {exc}")
    run.log(payload)


def init_wandb(name: str, config: dict, job_type: str, group: str | None = None):
    kwargs = {
        "project": os.getenv("WANDB_PROJECT", "seds-2026-paris2024"),
        "name": name,
        "config": config,
        "job_type": job_type,
        "mode": wandb_mode(),
        "reinit": True,
    }
    entity = os.getenv("WANDB_ENTITY")
    if entity:
        kwargs["entity"] = entity
    if group:
        kwargs["group"] = group
    return wandb.init(**kwargs)


def train_trial(
    config: dict,
    df: pd.DataFrame,
    run_name: str,
    job_type: str = "train",
    compute_curve: bool = True,
    group: str | None = None,
    existing_run=None,
) -> dict:
    config = {**DEFAULT_CONFIG, **config}
    seed = int(config.get("seed", 42))
    train, val, test = make_splits(df, seed=seed)
    X_train, y_train = train[FEATURE_COLUMNS], train["medal_winner"].to_numpy()
    X_val, y_val = val[FEATURE_COLUMNS], val["medal_winner"].to_numpy()
    X_test, y_test = test[FEATURE_COLUMNS], test["medal_winner"].to_numpy()

    run = existing_run or init_wandb(run_name, config, job_type=job_type, group=group)
    pipeline = build_pipeline(config)
    pipeline.fit(X_train, y_train)
    val_proba = pipeline.predict_proba(X_val)[:, 1]
    threshold = tune_threshold(y_val, val_proba)
    val_metrics = binary_metrics(y_val, val_proba, threshold)
    test_metrics_05 = binary_metrics(y_test, pipeline.predict_proba(X_test)[:, 1], 0.5)
    test_metrics_tuned = binary_metrics(y_test, pipeline.predict_proba(X_test)[:, 1], threshold)

    run.log(
        {
            "val_pr_auc": val_metrics["pr_auc"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_log_loss": val_metrics["log_loss"],
            "threshold": threshold,
            "test_pr_auc": test_metrics_tuned["pr_auc"],
            "test_precision": test_metrics_tuned["precision"],
            "test_recall": test_metrics_tuned["recall"],
            "test_f1": test_metrics_tuned["f1"],
            "test_roc_auc": test_metrics_tuned["roc_auc"],
            "test_log_loss": test_metrics_tuned["log_loss"],
            "test_accuracy": test_metrics_tuned["accuracy"],
            "test_f1_at_0.5": test_metrics_05["f1"],
            "test_recall_at_0.5": test_metrics_05["recall"],
            "test_precision_at_0.5": test_metrics_05["precision"],
            "n_train": len(train),
            "n_val": len(val),
            "n_test": len(test),
            "positive_rate_train": float(y_train.mean()),
        }
    )
    run.log(
        {
            "confusion_matrix": wandb.Table(
                columns=["", "pred_0", "pred_1"],
                data=[
                    ["actual_0", test_metrics_tuned["confusion_matrix"]["tn"], test_metrics_tuned["confusion_matrix"]["fp"]],
                    ["actual_1", test_metrics_tuned["confusion_matrix"]["fn"], test_metrics_tuned["confusion_matrix"]["tp"]],
                ],
            )
        }
    )

    loss_curve = None
    if compute_curve:
        loss_curve = compute_loss_curve(pipeline, X_train, y_train, seed=seed)
        log_loss_curve(run, loss_curve)

    result = {
        "config": config,
        "run_id": run.id,
        "run_name": run_name,
        "wandb_mode": wandb_mode(),
        "threshold": threshold,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics_tuned,
        "test_metrics_at_0_5": test_metrics_05,
        "loss_curve": loss_curve,
    }
    run.finish()
    return result


def psi_reference(probs: np.ndarray, n_bins: int = 10) -> dict:
    probs = np.asarray(probs, dtype=float)
    quantiles = np.quantile(probs, np.linspace(0, 1, n_bins + 1))
    inner = np.unique(quantiles[1:-1])
    edges = np.concatenate(([-np.inf], inner, [np.inf]))
    counts, _ = np.histogram(probs, bins=edges)
    props = counts / max(len(probs), 1)
    return {
        "reference_bin_edges": [float(x) for x in inner],
        "reference_bin_proportions": [float(x) for x in props],
        "reference_mean_prob": float(probs.mean()),
        "reference_std_prob": float(probs.std()),
        "reference_positive_rate": float((probs >= 0.5).mean()),
    }


def save_final_artifacts(
    df: pd.DataFrame,
    config: dict,
    comparison: list[dict] | None,
    sweep_trials: list[dict] | None = None,
) -> dict:
    config = {**DEFAULT_CONFIG, **config}
    seed = int(config.get("seed", 42))
    train, val, test = make_splits(df, seed=seed)
    train_val = pd.concat([train, val], axis=0)

    # Threshold is tuned on the validation split using a model fitted on train only.
    probe = build_pipeline(config)
    probe.fit(train[FEATURE_COLUMNS], train["medal_winner"].to_numpy())
    threshold = tune_threshold(
        val["medal_winner"].to_numpy(),
        probe.predict_proba(val[FEATURE_COLUMNS])[:, 1],
    )

    final_pipeline = build_pipeline(config)
    final_pipeline.fit(
        train_val[FEATURE_COLUMNS], train_val["medal_winner"].to_numpy()
    )
    test_proba = final_pipeline.predict_proba(test[FEATURE_COLUMNS])[:, 1]
    test_metrics = binary_metrics(
        test["medal_winner"].to_numpy(), test_proba, threshold
    )
    test_metrics_05 = binary_metrics(
        test["medal_winner"].to_numpy(), test_proba, 0.5
    )

    # Reference score distribution for drift monitoring.
    ref_probs = final_pipeline.predict_proba(train_val[FEATURE_COLUMNS])[:, 1]
    ref_info = psi_reference(ref_probs)

    # Metadata used by app.py for inference + explainability.
    medians = {
        col: float(pd.to_numeric(train_val[col], errors="coerce").median())
        for col in NUMERIC_FEATURES
    }
    modes = {
        col: str(train_val[col].astype(str).mode().iloc[0])
        for col in CATEGORICAL_FEATURES
    }
    country_stats = (
        train_val.groupby("country_code")
        .agg(
            delegation_size=("delegation_size", "first"),
            delegation_num_sports=("delegation_num_sports", "first"),
        )
        .to_dict(orient="index")
    )
    country_stats = {
        str(k): {"delegation_size": int(v["delegation_size"]), "delegation_num_sports": int(v["delegation_num_sports"])}
        for k, v in country_stats.items()
    }
    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": config["model_type"],
        "config": config,
        "threshold": threshold,
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "medians": medians,
        "modes": modes,
        "categories": {
            "gender": sorted(df["gender"].dropna().astype(str).unique().tolist()),
            "country_code": sorted(df["country_code"].dropna().astype(str).unique().tolist()),
            "sport": sorted(df["sport"].dropna().astype(str).unique().tolist()),
        },
        "country_stats": country_stats,
        "test_metrics": test_metrics,
        "test_metrics_at_0_5": test_metrics_05,
        "positive_rate": float(df["medal_winner"].mean()),
        "n_athletes": int(len(df)),
        **ref_info,
    }

    joblib.dump(final_pipeline, MODEL_DIR / "model.joblib", compress=3)
    # Compact serving export (same predictions, ~10 MB, no sklearn at runtime).
    compact_path = MODEL_DIR / "model_compact.joblib"
    try:
        compact_report = export_compact_model(
            final_pipeline,
            compact_path,
            sample_frame=train_val[FEATURE_COLUMNS].sample(
                n=min(1000, len(train_val)), random_state=seed
            ),
        )
        print(
            "Saved compact serving model to "
            f"{compact_path} (max prob diff {compact_report['max_abs_prob_diff']:.2e})"
        )
    except Exception as exc:
        print(f"[warn] compact model export skipped: {exc}")
        if compact_path.exists():
            compact_path.unlink()
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    metrics_payload = {
        "generated_at_utc": metadata["trained_at_utc"],
        "final_model": {
            "model_type": config["model_type"],
            "config": config,
            "threshold": threshold,
            "test_metrics": test_metrics,
            "test_metrics_at_0_5": test_metrics_05,
        },
        "comparison": comparison or [],
        "sweep_trials": sweep_trials or [],
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2))

    # Final W&B run with dataset/model artifacts + loss curve.
    run = init_wandb(f"final_{config['model_type']}", config, job_type="final-model")
    run.log(
        {
            "test_pr_auc": test_metrics["pr_auc"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_log_loss": test_metrics["log_loss"],
            "test_accuracy": test_metrics["accuracy"],
            "threshold": threshold,
            "reference_mean_prob": ref_info["reference_mean_prob"],
        }
    )
    curve = compute_loss_curve(final_pipeline, train_val[FEATURE_COLUMNS], train_val["medal_winner"].to_numpy(), seed=seed)
    log_loss_curve(run, curve)
    run.log(
        {
            "comparison_table": wandb.Table(
                columns=["model", "val_pr_auc", "test_pr_auc", "test_precision", "test_recall", "test_f1", "threshold"],
                data=[
                    [
                        c["config"]["model_type"],
                        c["val_metrics"]["pr_auc"],
                        c["test_metrics"]["pr_auc"],
                        c["test_metrics"]["precision"],
                        c["test_metrics"]["recall"],
                        c["test_metrics"]["f1"],
                        c["threshold"],
                    ]
                    for c in (comparison or [])
                ],
            )
        }
    )

    # Dataset artifact
    dataset_artifact = wandb.Artifact(
        name="paris2024-olympic-dataset",
        type="dataset",
        description="Paris 2024 Olympic Summer Games dataset (Kaggle piterfm) + documented reference tables",
        metadata={
            "source": "https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games",
            "n_athletes": int(len(df)),
            "positive_rate": float(df["medal_winner"].mean()),
        },
    )
    for fname in [
        "athletes.csv",
        "medallists.csv",
        "medals.csv",
        "events.csv",
        "schedules.csv",
        "venues.csv",
        "nocs.csv",
        "venue_coordinates.csv",
        "noc_reference.csv",
    ]:
        path = DATA_DIR / fname
        if path.exists():
            dataset_artifact.add_file(str(path))
    dataset_logged = run.log_artifact(dataset_artifact)
    try:
        if dataset_logged is not None and wandb_mode() == "online":
            dataset_logged.wait()
    except Exception as exc:
        print(f"[warn] dataset artifact wait skipped: {exc}")

    # Model artifact
    model_artifact = wandb.Artifact(
        name="paris2024-medal-predictor",
        type="model",
        description="Medal-winner classifier (pre-competition features only)",
        metadata={
            "model_type": config["model_type"],
            "threshold": threshold,
            "test_pr_auc": test_metrics["pr_auc"],
            "test_f1": test_metrics["f1"],
            "features": FEATURE_COLUMNS,
        },
    )
    for fname in ["model.joblib", "metadata.json", "metrics.json"]:
        model_artifact.add_file(str(MODEL_DIR / fname))
    model_logged = run.log_artifact(model_artifact)
    try:
        if model_logged is not None and wandb_mode() == "online":
            model_logged.wait()
    except Exception as exc:
        print(f"[warn] model artifact wait skipped: {exc}")

    registry_info = {
        "wandb_mode": wandb_mode(),
        "project": run.project,
        "entity": getattr(run, "entity", None),
        "run_id": run.id,
        "run_url": getattr(run, "url", None),
        "dataset_artifact": "paris2024-olympic-dataset:latest",
        "model_artifact": "paris2024-medal-predictor:latest",
        "model_registry_link": None,
        "dataset_registry_link": None,
    }
    if wandb_mode() == "online":
        try:
            api = wandb.Api()
            registry = None
            try:
                registry = api.registry(name="paris2024")
            except Exception:
                registry = api.create_registry(
                    name="paris2024",
                    visibility="organization",
                    description="Paris 2024 Olympic Games analytics & medal-winner model artifacts",
                    artifact_types=["model", "dataset"],
                )
            registry_info["registry_name"] = registry.name
            registry_info["registry_org_entity"] = registry.entity
            registry_info["registry_url"] = (
                f"https://forge.coreweave.com/wandb/{registry.entity}/registry/{registry.name}"
            )
            try:
                target = f"{registry.entity}/wandb-registry-{registry.name}/paris2024-medal-predictor"
                linked = model_logged.link(target, aliases=["latest", "best"])
                registry_info["model_registry_link"] = target
                registry_info["model_registry_linked_artifact"] = getattr(linked, "qualified_name", None)
            except Exception as exc:
                print(f"[warn] Model Registry link failed: {exc}")
                registry_info["model_registry_error"] = str(exc)
            try:
                target_ds = f"{registry.entity}/wandb-registry-{registry.name}/paris2024-olympic-dataset"
                linked_ds = dataset_logged.link(target_ds, aliases=["latest"])
                registry_info["dataset_registry_link"] = target_ds
                registry_info["dataset_registry_linked_artifact"] = getattr(linked_ds, "qualified_name", None)
            except Exception as exc:
                print(f"[warn] Dataset Registry link failed: {exc}")
                registry_info["dataset_registry_error"] = str(exc)
        except Exception as exc:
            print(f"[warn] Registry setup skipped/failed: {exc}")
            registry_info["model_registry_error"] = str(exc)
            registry_info["dataset_registry_error"] = str(exc)
    else:
        print("[warn] Offline mode: Model Registry linking skipped")
    (MODEL_DIR / "wandb_artifact_info.json").write_text(json.dumps(registry_info, indent=2))
    run.finish()
    return {"metadata": metadata, "metrics": test_metrics, "registry": registry_info}


def sample_random_config(rng: random.Random) -> dict:
    config = dict(DEFAULT_CONFIG)
    for key, values in SWEEP_SPACE.items():
        config[key] = rng.choice(values)
    return config


def run_sweep(df: pd.DataFrame, trials: int) -> dict:
    mode = wandb_mode()
    best_result = None
    sweep_trials: list[dict] = []

    if mode == "online":
        print("[sweep] Using W&B sweep/agent (online)")
        project = os.getenv("WANDB_PROJECT", "seds-2026-paris2024")
        entity = os.getenv("WANDB_ENTITY")
        sweep_id = wandb.sweep(SWEEP_YAML_CONFIG, project=project, entity=entity)

        def agent_fn():
            nonlocal best_result
            run = wandb.init(job_type="sweep-trial", group="sweep")
            config = {**DEFAULT_CONFIG, **dict(wandb.config)}
            trial_idx = len(sweep_trials) + 1
            res = train_trial(
                config,
                df,
                run_name=run.name or f"sweep_trial_{trial_idx}_{config['model_type']}",
                job_type="sweep-trial",
                compute_curve=False,
                group="sweep",
                existing_run=run,
            )
            sweep_trials.append(res)
            if best_result is None or res["val_metrics"]["pr_auc"] > best_result["val_metrics"]["pr_auc"]:
                best_result = res
                (MODEL_DIR / "best_sweep_config.json").write_text(json.dumps(res["config"], indent=2))

        wandb.agent(sweep_id, function=agent_fn, count=trials, project=project, entity=entity)
    else:
        print(f"[sweep] W&B mode={mode}: local random search over the same sweep.yaml space ({trials} trials)")
        rng = random.Random(42)
        for i in range(trials):
            config = sample_random_config(rng)
            res = train_trial(
                config,
                df,
                run_name=f"sweep_trial_{i + 1}_{config['model_type']}",
                job_type="sweep-trial",
                compute_curve=False,
                group="local-sweep",
            )
            sweep_trials.append(res)
            if best_result is None or res["val_metrics"]["pr_auc"] > best_result["val_metrics"]["pr_auc"]:
                best_result = res
                (MODEL_DIR / "best_sweep_config.json").write_text(json.dumps(res["config"], indent=2))
            print(
                f"  trial {i + 1}/{trials}: {config['model_type']} "
                f"val_pr_auc={res['val_metrics']['pr_auc']:.4f}"
            )

    best_config = best_result["config"] if best_result else DEFAULT_CONFIG
    print(f"[sweep] best config: {best_config}")
    print(f"[sweep] best val_pr_auc: {best_result['val_metrics']['pr_auc']:.4f}")
    (MODEL_DIR / "sweep_results.json").write_text(
        json.dumps(
            {
                "mode": mode,
                "trials": [
                    {
                        "config": t["config"],
                        "val_pr_auc": t["val_metrics"]["pr_auc"],
                        "val_f1": t["val_metrics"]["f1"],
                        "test_pr_auc": t["test_metrics"]["pr_auc"],
                        "test_f1": t["test_metrics"]["f1"],
                        "run_id": t["run_id"],
                    }
                    for t in sweep_trials
                ],
                "best_config": best_config,
                "best_val_pr_auc": best_result["val_metrics"]["pr_auc"],
            },
            indent=2,
        )
    )
    return {
        "best_config": best_config,
        "best_result": best_result,
        "trials": sweep_trials,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["logistic", "random_forest", "hist_gradient_boosting"], default=None)
    parser.add_argument("--C", type=float, default=None)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--skip-comparison", action="store_true")
    args = parser.parse_args()

    df = load_dataset()
    print(f"Dataset ready: {len(df)} athletes, positive rate={df['medal_winner'].mean():.4f}")

    comparison: list[dict] = []
    sweep_trials: list[dict] | None = None
    best_config = dict(DEFAULT_CONFIG)

    if args.model:
        best_config = {**DEFAULT_CONFIG, "model_type": args.model}
        if args.C is not None:
            best_config["C"] = args.C
    elif not args.skip_comparison:
        print("\n=== Comparing models ===")
        for mt in ["logistic", "random_forest", "hist_gradient_boosting"]:
            cfg = {**DEFAULT_CONFIG, "model_type": mt}
            print(f"Training {mt} ...")
            res = train_trial(cfg, df, run_name=f"compare_{mt}", job_type="model-comparison")
            comparison.append(res)
            m = res["test_metrics"]
            print(
                f"  {mt}: test precision={m['precision']:.3f} recall={m['recall']:.3f} "
                f"f1={m['f1']:.3f} pr_auc={m['pr_auc']:.3f} (val pr_auc={res['val_metrics']['pr_auc']:.3f})"
            )
        best = max(comparison, key=lambda r: r["val_metrics"]["pr_auc"])
        best_config = best["config"]
        print(f"Best model by validation PR-AUC: {best_config['model_type']}")

    if args.sweep:
        sweep_out = run_sweep(df, args.trials)
        sweep_trials = sweep_out["trials"]
        best_config = sweep_out["best_config"]

    print("\n=== Training final model and saving artifacts ===")
    saved = save_final_artifacts(df, best_config, comparison, sweep_trials)
    m = saved["metrics"]
    print(
        f"Final {best_config['model_type']}: test precision={m['precision']:.3f} "
        f"recall={m['recall']:.3f} f1={m['f1']:.3f} pr_auc={m['pr_auc']:.3f} "
        f"threshold={saved['metadata']['threshold']:.3f}"
    )
    print(f"Saved model to {MODEL_DIR / 'model.joblib'}")
    print(f"W&B mode: {saved['registry']['wandb_mode']} | run: {saved['registry']['run_id']}")


if __name__ == "__main__":
    main()
