"""Memory-efficient inference export of the trained Random Forest pipeline.

The full scikit-learn pipeline (`model/model.joblib`) stays the training
artifact. For serving on small containers (e.g. Render's free 512 MB tier),
this module exports the same fitted preprocessing + forest into compact
NumPy arrays (~10 MB) that are loaded without importing scikit-learn:

    export_compact_model(fitted_pipeline, "model/model_compact.joblib")

`CompactRandomForest.predict_proba(frame)` reproduces
`pipeline.predict_proba(frame)` exactly (validated at export time).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

class CompactRandomForest:
    """Lightweight serving wrapper around exported NumPy arrays."""

    def __init__(self, payload: dict):
        self.n_features = int(payload["n_features"])
        self.feature_columns = list(payload["feature_columns"])
        self.cat_features = list(payload["cat_features"])
        self.num_features = list(payload["num_features"])
        self.cat_maps = list(payload["cat_maps"])
        self.num_medians = np.asarray(payload["num_medians"], dtype=np.float64)
        self.num_mean = np.asarray(payload["num_mean"], dtype=np.float64)
        self.num_scale = np.asarray(payload["num_scale"], dtype=np.float64)
        self.num_start = int(payload["num_start"])
        self.offsets = np.asarray(payload["tree_offsets"], dtype=np.int64)
        self.children_left = np.asarray(payload["children_left"], dtype=np.int32)
        self.children_right = np.asarray(payload["children_right"], dtype=np.int32)
        self.feature = np.asarray(payload["feature"], dtype=np.int32)
        self.threshold = np.asarray(payload["threshold"], dtype=np.float64)
        self.leaf_prob = np.asarray(payload["leaf_prob"], dtype=np.float64)
        self.n_trees = int(payload["n_trees"])
        self.classes_ = np.array([0, 1])

    def _transform(self, frame: pd.DataFrame) -> np.ndarray:
        if isinstance(frame, dict):
            frame = pd.DataFrame([frame])
        n = len(frame)
        out = np.zeros((n, self.n_features), dtype=np.float64)
        for name, cmap in zip(self.cat_features, self.cat_maps):
            values = frame[name].astype(str).to_numpy()
            mapping = cmap["mapping"]
            infrequent = cmap["infrequent"]
            infreq_col = int(cmap["infrequent_column"])
            for row_idx, value in enumerate(values):
                col = mapping.get(value)
                if col is not None:
                    out[row_idx, col] = 1.0
                elif value in infrequent and infreq_col >= 0:
                    out[row_idx, infreq_col] = 1.0
        if self.num_features:
            numeric = np.column_stack(
                [
                    pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)
                    for name in self.num_features
                ]
            )
            bad = np.isnan(numeric)
            if bad.any():
                numeric = np.where(bad, self.num_medians[None, :], numeric)
            numeric = (numeric - self.num_mean[None, :]) / self.num_scale[None, :]
            out[:, self.num_start : self.num_start + len(self.num_features)] = numeric
        return out

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        X = self._transform(frame)
        # scikit-learn trees cast the input matrix to float32 before traversal;
        # doing the same keeps the routing identical at decision boundaries.
        X32 = X.astype(np.float32)
        n = X.shape[0]
        proba = np.zeros(n, dtype=np.float64)
        rows = np.arange(n)
        for tree_idx in range(self.n_trees):
            start = int(self.offsets[tree_idx])
            nodes = np.full(n, start, dtype=np.int64)
            while True:
                left = self.children_left[nodes]
                active = left != -1
                if not active.any():
                    break
                active_rows = rows[active]
                active_nodes = nodes[active]
                feat = self.feature[active_nodes]
                thr = self.threshold[active_nodes]
                go_left = X32[active_rows, feat] <= thr
                nodes[active] = np.where(
                    go_left,
                    self.children_left[active_nodes],
                    self.children_right[active_nodes],
                )
            proba += self.leaf_prob[nodes]
        proba /= max(self.n_trees, 1)
        return np.column_stack([1.0 - proba, proba])

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(frame)[:, 1] >= 0.5).astype(int)


def load_compact_model(path: str | Path) -> CompactRandomForest:
    import joblib

    payload = joblib.load(path)
    if not isinstance(payload, dict) or payload.get("format") != "compact_random_forest_v1":
        raise ValueError(f"Unsupported compact model file: {path}")
    return CompactRandomForest(payload)


def export_compact_model(
    pipeline,
    path: str | Path,
    sample_frame: pd.DataFrame | None = None,
) -> dict:
    """Export a fitted sklearn Pipeline (RF) to compact NumPy arrays.

    Returns a small report with the maximum absolute probability difference
    against the original pipeline on `sample_frame` (when provided).
    """
    # scikit-learn is imported lazily so serving the compact model never loads it.
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.pipeline import Pipeline
    except Exception as exc:  # pragma: no cover
        raise ImportError("scikit-learn is required to export a compact model") from exc
    if not isinstance(pipeline, Pipeline) and not hasattr(pipeline, "named_steps"):
        raise TypeError("A fitted scikit-learn Pipeline is required.")
    if set(pipeline.named_steps) < {"prep", "clf"}:
        raise ValueError("Expected pipeline steps named 'prep' and 'clf'.")
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    if RandomForestClassifier is None or not isinstance(clf, RandomForestClassifier):
        raise TypeError("Compact export currently supports RandomForestClassifier only.")

    cat_features = list(prep.transformers_[0][2])
    num_pipe = prep.transformers_[1][1]
    num_features = list(prep.transformers_[1][2])
    enc = prep.transformers_[0][1]
    imputer = num_pipe.named_steps["imputer"]
    scaler = num_pipe.named_steps["scaler"]

    cat_maps = []
    col = 0
    for idx, name in enumerate(cat_features):
        cats = [str(x) for x in enc.categories_[idx]]
        infreq = enc.infrequent_categories_[idx]
        infreq_list = [str(x) for x in infreq] if infreq is not None else []
        infreq_set = set(infreq_list)
        mapping = {}
        for cat in cats:
            if cat not in infreq_set:
                mapping[cat] = col
                col += 1
        infreq_col = -1
        if infreq_list:
            infreq_col = col
            col += 1
        cat_maps.append(
            {
                "feature": name,
                "mapping": mapping,
                "infrequent": infreq_list,
                "infrequent_column": infreq_col,
            }
        )
    num_start = col
    n_features = num_start + len(num_features)
    expected = len(prep.get_feature_names_out())
    if n_features != expected:
        raise ValueError(f"Feature width mismatch: {n_features} != {expected}")

    offsets = [0]
    left_parts, right_parts, feat_parts, thr_parts, prob_parts = [], [], [], [], []
    for tree in clf.estimators_:
        t = tree.tree_
        n_nodes = int(t.node_count)
        base = offsets[-1]
        # sklearn stores child indices local to each tree; make them global
        # so the compact predictor can traverse one concatenated node array.
        left = np.asarray(t.children_left, dtype=np.int32)
        right = np.asarray(t.children_right, dtype=np.int32)
        left = np.where(left >= 0, left + base, left).astype(np.int32)
        right = np.where(right >= 0, right + base, right).astype(np.int32)
        left_parts.append(left)
        right_parts.append(right)
        feat_parts.append(np.asarray(t.feature, dtype=np.int32))
        thr_parts.append(np.asarray(t.threshold, dtype=np.float64))
        values = np.asarray(t.value)
        if values.ndim == 3:
            counts = values[:, 0, :]
        else:
            counts = values.reshape(n_nodes, -1)
        if counts.shape[1] == 1:
            p1 = counts[:, 0].astype(np.float64)
        else:
            total = counts.sum(axis=1)
            total[total == 0] = 1.0
            p1 = counts[:, 1].astype(np.float64) / total
        prob_parts.append(p1)
        offsets.append(offsets[-1] + n_nodes)

    payload = {
        "format": "compact_random_forest_v1",
        "feature_columns": list(pipeline.feature_names_in_)
        if hasattr(pipeline, "feature_names_in_")
        else cat_features + num_features,
        "cat_features": cat_features,
        "num_features": num_features,
        "cat_maps": cat_maps,
        "num_start": num_start,
        "n_features": n_features,
        "num_medians": np.asarray(imputer.statistics_, dtype=np.float64),
        "num_mean": np.asarray(scaler.mean_, dtype=np.float64),
        "num_scale": np.asarray(scaler.scale_, dtype=np.float64),
        "tree_offsets": np.asarray(offsets, dtype=np.int64),
        "children_left": np.concatenate(left_parts),
        "children_right": np.concatenate(right_parts),
        "feature": np.concatenate(feat_parts),
        "threshold": np.concatenate(thr_parts),
        "leaf_prob": np.concatenate(prob_parts),
        "n_trees": len(clf.estimators_),
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    # Uncompressed: faster load and lower peak memory at serving time.
    joblib.dump(payload, path, compress=0)

    report = {"path": str(path), "size_mb": round(path.stat().st_size / 1e6, 2)}
    if sample_frame is not None and len(sample_frame):
        compact = CompactRandomForest(payload)
        original = pipeline.predict_proba(sample_frame)[:, 1]
        exported = compact.predict_proba(sample_frame)[:, 1]
        max_diff = float(np.max(np.abs(original - exported)))
        report["max_abs_prob_diff"] = max_diff
        report["validated_rows"] = int(len(sample_frame))
        if max_diff > 1e-8:
            raise AssertionError(
                f"Compact export diverges from pipeline: max abs diff {max_diff:.3e}"
            )
    return report
