import os
import platform
import sys
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata as importlib_metadata
from typing import Any

import numpy as np
import pandas as pd

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:
    plt = None
    MATPLOTLIB_IMPORT_ERROR = exc
else:
    MATPLOTLIB_IMPORT_ERROR = None

try:
    import sklearn
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_recall_curve,
        precision_score,
        recall_score,
    )
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC
except ImportError as exc:
    sklearn = None
    SKLEARN_IMPORT_ERROR = exc
else:
    SKLEARN_IMPORT_ERROR = None

try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError as exc:
    StratifiedGroupKFold = None
    STRATIFIED_GROUP_KFOLD_IMPORT_ERROR = exc
else:
    STRATIFIED_GROUP_KFOLD_IMPORT_ERROR = None


# =========================
# 配置区：只需要改这里
# =========================
# 必须与 extract_clip_embeddings.py 的 PROJECT_ROOT / OUTPUT_DIR 保持一致。
PROJECT_ROOT = r"D:\SelfProject\IdentifyChargingStation\newGetImages\pano_tiles_output"
# 新增 GanZhou hard negative 后的独立输出目录；必须与 extract_clip_embeddings.py 一致。
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs_ganzhou_hard_negative")

EMBEDDING_NPZ = os.path.join(OUTPUT_DIR, "clip_embeddings.npz")
METADATA_CSV = os.path.join(OUTPUT_DIR, "embedding_metadata.csv")

N_SPLITS = 5
RANDOM_STATE = 42
CLASS_WEIGHT = "balanced"
MAX_ITER = 20000

# 当前标注标准：
# - keep：明确充电设施，或疑似但值得人工复核，作为正类候选图
# - filter：明确没有充电设施，作为负类过滤图
# - invalid：图片损坏、严重模糊、视角异常，排除训练
# 旧标签 positive/negative/suspected 仍保留兼容，便于复用旧实验数据。
POSITIVE_LABELS = {"keep", "positive"}
NEGATIVE_LABELS = {"filter", "negative"}
EXCLUDE_LABELS = {"invalid"}
REVIEW_SCORE_LABELS = {"suspected"}
POSITIVE_OUTPUT_LABEL = "keep"
NEGATIVE_OUTPUT_LABEL = "filter"

FOLD_METRICS_CSV = os.path.join(OUTPUT_DIR, "cv_fold_metrics.csv")
OOF_PREDICTIONS_CSV = os.path.join(OUTPUT_DIR, "cv_oof_predictions.csv")
OOF_POINT_PREDICTIONS_CSV = os.path.join(OUTPUT_DIR, "cv_oof_point_predictions.csv")
THRESHOLD_RECALL_TABLE_CSV = os.path.join(OUTPUT_DIR, "threshold_recall_table.csv")
SCORE_BINS_ANALYSIS_CSV = os.path.join(OUTPUT_DIR, "score_bins_analysis.csv")
CV_SUMMARY_TXT = os.path.join(OUTPUT_DIR, "cv_summary.txt")
CONFUSION_MATRIX_PNG = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
PR_CURVE_PNG = os.path.join(OUTPUT_DIR, "pr_curve.png")
SCORE_DISTRIBUTION_PNG = os.path.join(OUTPUT_DIR, "score_distribution.png")
RUN_INFO_TXT = os.path.join(OUTPUT_DIR, "run_info_svm.txt")
SUSPECTED_SCORES_CSV = os.path.join(OUTPUT_DIR, "suspected_scores.csv")
REVIEW_SCORES_CSV = os.path.join(OUTPUT_DIR, "review_scores.csv")
RECALL_TARGETS = [0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00]
SCORE_BIN_EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


REQUIRED_METADATA_COLUMNS = [
    "image_id",
    "station_id",
    "road_id",
    "point_name",
    "angle",
    "image_path",
    "human_label",
]


@dataclass
class FoldModel:
    fold: int
    scaler: Any
    model: Any
    test_groups: set[str]


def package_version(package_name: str) -> str:
    try:
        return importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError:
        return "not installed"


def require_dependencies() -> None:
    if SKLEARN_IMPORT_ERROR is not None:
        raise RuntimeError(
            "scikit-learn is not installed or its core imports failed, so LinearSVC cannot run. "
            "Install scikit-learn in the current Python environment. "
            f"Original error: {SKLEARN_IMPORT_ERROR}"
        )
    if STRATIFIED_GROUP_KFOLD_IMPORT_ERROR is not None or StratifiedGroupKFold is None:
        raise RuntimeError(
            "This scikit-learn version does not provide StratifiedGroupKFold. "
            "Upgrade scikit-learn; do not replace it with ordinary KFold for this experiment. "
            f"Original error: {STRATIFIED_GROUP_KFOLD_IMPORT_ERROR}"
        )
    if MATPLOTLIB_IMPORT_ERROR is not None:
        raise RuntimeError(
            "matplotlib is not installed, so PNG metric plots cannot be created. "
            f"Original error: {MATPLOTLIB_IMPORT_ERROR}"
        )


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values.astype(float), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def load_embeddings() -> tuple[np.ndarray, pd.DataFrame]:
    if not os.path.exists(EMBEDDING_NPZ):
        raise FileNotFoundError(
            f"Embedding file not found: {EMBEDDING_NPZ}\n"
            "Run extract_clip_embeddings.py first."
        )
    if not os.path.exists(METADATA_CSV):
        raise FileNotFoundError(f"Embedding metadata not found: {METADATA_CSV}")

    try:
        with np.load(EMBEDDING_NPZ, allow_pickle=False) as data:
            if "image_ids" not in data or "embeddings" not in data:
                raise RuntimeError("npz must contain 'image_ids' and 'embeddings'.")
            image_ids = data["image_ids"].astype(str)
            embeddings = data["embeddings"].astype(np.float32)
    except Exception as exc:
        raise RuntimeError(f"Failed to read embedding npz: {EMBEDDING_NPZ}") from exc

    metadata = pd.read_csv(METADATA_CSV, encoding="utf-8-sig").fillna("")
    missing = [column for column in REQUIRED_METADATA_COLUMNS if column not in metadata.columns]
    if missing:
        raise ValueError(f"embedding_metadata.csv is missing required columns: {missing}")
    if len(metadata) != len(embeddings) or len(metadata) != len(image_ids):
        raise ValueError(
            "Embedding count and metadata rows do not match: "
            f"embeddings={len(embeddings)}, image_ids={len(image_ids)}, metadata={len(metadata)}"
        )
    if metadata["image_id"].astype(str).tolist() != image_ids.tolist():
        raise ValueError("embedding_metadata.csv image_id order does not match clip_embeddings.npz.")
    if metadata["image_id"].duplicated().any():
        duplicates = metadata.loc[metadata["image_id"].duplicated(), "image_id"].head(10).tolist()
        raise ValueError(f"Duplicate image_id values in metadata, examples: {duplicates}")

    return embeddings, metadata


def prepare_train_data(embeddings: np.ndarray, metadata: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    labels = metadata["human_label"].astype(str).str.strip()
    known_labels = POSITIVE_LABELS | NEGATIVE_LABELS | EXCLUDE_LABELS | REVIEW_SCORE_LABELS
    unexpected = sorted(set(labels) - known_labels)
    if unexpected:
        raise ValueError(
            f"Unexpected human_label values in embedding metadata: {unexpected}. "
            "Update POSITIVE_LABELS, NEGATIVE_LABELS, EXCLUDE_LABELS, or REVIEW_SCORE_LABELS."
        )

    train_mask = labels.isin(POSITIVE_LABELS | NEGATIVE_LABELS).to_numpy()
    train_meta = metadata.loc[train_mask].copy().reset_index(drop=True)
    x_train = embeddings[train_mask]
    y_train = train_meta["human_label"].astype(str).str.strip().map(
        lambda label: 1 if label in POSITIVE_LABELS else 0
    ).to_numpy(dtype=int)
    groups = train_meta["point_name"].astype(str).to_numpy()

    if len(train_meta) == 0:
        raise ValueError(
            "No trainable samples found in embedding metadata. "
            f"Positive labels={sorted(POSITIVE_LABELS)}, negative labels={sorted(NEGATIVE_LABELS)}."
        )
    if len(np.unique(y_train)) != 2:
        raise ValueError("Training data must contain both positive-class and negative-class samples.")
    if len(np.unique(groups)) < N_SPLITS:
        raise ValueError(
            f"Need at least {N_SPLITS} point_name groups for {N_SPLITS}-fold CV; found {len(np.unique(groups))}."
        )

    return x_train, train_meta, y_train, groups


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    metrics = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }

    if len(np.unique(y_true)) < 2 or int(np.sum(y_true == 1)) == 0:
        metrics["pr_auc"] = float("nan")
    else:
        metrics["pr_auc"] = float(average_precision_score(y_true, scores))
    return metrics


def confusion_values(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return int(tn), int(fp), int(fn), int(tp)


def train_cv(
    x_train: np.ndarray,
    train_meta: pd.DataFrame,
    y_train: np.ndarray,
    groups: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, list[FoldModel], dict[str, int]]:
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_metrics: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    fold_models: list[FoldModel] = []
    group_to_test_fold: dict[str, int] = {}

    for fold, (train_idx, test_idx) in enumerate(splitter.split(x_train, y_train, groups), start=1):
        x_fold_train = x_train[train_idx]
        x_fold_test = x_train[test_idx]
        y_fold_train = y_train[train_idx]
        y_fold_test = y_train[test_idx]
        test_groups = set(groups[test_idx].astype(str).tolist())

        scaler = StandardScaler()
        x_fold_train_scaled = scaler.fit_transform(x_fold_train)
        x_fold_test_scaled = scaler.transform(x_fold_test)

        model = LinearSVC(
            class_weight=CLASS_WEIGHT,
            random_state=RANDOM_STATE,
            max_iter=MAX_ITER,
        )
        model.fit(x_fold_train_scaled, y_fold_train)

        decision_scores = model.decision_function(x_fold_test_scaled)
        probabilities = sigmoid(decision_scores)
        predictions = model.predict(x_fold_test_scaled)
        metrics = compute_metrics(y_fold_test, predictions, decision_scores)
        tn, fp, fn, tp = confusion_values(y_fold_test, predictions)

        train_pos = int(np.sum(y_fold_train == 1))
        train_neg = int(np.sum(y_fold_train == 0))
        test_pos = int(np.sum(y_fold_test == 1))
        test_neg = int(np.sum(y_fold_test == 0))

        if np.isnan(metrics["pr_auc"]):
            print(f"WARNING: fold {fold} has insufficient class labels for PR-AUC.")

        print(
            f"Fold {fold}: train={len(train_idx)} (pos={train_pos}, neg={train_neg}), "
            f"test={len(test_idx)} (pos={test_pos}, neg={test_neg}), "
            f"Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}, "
            f"F1={metrics['f1']:.4f}, Accuracy={metrics['accuracy']:.4f}, "
            f"PR-AUC={metrics['pr_auc']:.4f}"
        )

        fold_metrics.append(
            {
                "fold": fold,
                "train_samples": len(train_idx),
                "test_samples": len(test_idx),
                "train_positive": train_pos,
                "train_negative": train_neg,
                "test_positive": test_pos,
                "test_negative": test_neg,
                **metrics,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )

        test_meta = train_meta.iloc[test_idx].reset_index(drop=True)
        for row_index, row in test_meta.iterrows():
            oof_rows.append(
                {
                    "image_id": row["image_id"],
                    "station_id": row["station_id"],
                    "road_id": row["road_id"],
                    "point_name": row["point_name"],
                    "angle": row["angle"],
                    "human_label": row["human_label"],
                    "true_label": int(y_fold_test[row_index]),
                    "fold": fold,
                    "decision_score": float(decision_scores[row_index]),
                    "score_probability": float(probabilities[row_index]),
                    "predicted_label": POSITIVE_OUTPUT_LABEL if int(predictions[row_index]) == 1 else NEGATIVE_OUTPUT_LABEL,
                }
            )

        for group in test_groups:
            group_to_test_fold[group] = fold
        fold_models.append(FoldModel(fold=fold, scaler=scaler, model=model, test_groups=test_groups))

    return pd.DataFrame(fold_metrics), pd.DataFrame(oof_rows), fold_models, group_to_test_fold


def train_final_model(x_train: np.ndarray, y_train: np.ndarray) -> tuple[Any, Any]:
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_train)
    model = LinearSVC(
        class_weight=CLASS_WEIGHT,
        random_state=RANDOM_STATE,
        max_iter=MAX_ITER,
    )
    model.fit(x_scaled, y_train)
    return scaler, model


def score_suspected(
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    fold_models: list[FoldModel],
    group_to_test_fold: dict[str, int],
    final_scaler: Any,
    final_model: Any,
) -> pd.DataFrame:
    output_columns = [
        "image_id",
        "station_id",
        "road_id",
        "point_name",
        "angle",
        "image_path",
        "human_label",
        "fold_used",
        "decision_score",
        "score_probability",
        "predicted_label",
    ]
    suspected_mask = metadata["human_label"].astype(str).str.strip().isin(REVIEW_SCORE_LABELS).to_numpy()
    suspected_meta = metadata.loc[suspected_mask].copy().reset_index(drop=True)
    suspected_x = embeddings[suspected_mask]

    fold_by_number = {fold_model.fold: fold_model for fold_model in fold_models}
    rows: list[dict[str, Any]] = []
    cv_count = 0
    fallback_count = 0

    for index, row in suspected_meta.iterrows():
        point_name = str(row["point_name"])
        fold_number = group_to_test_fold.get(point_name)
        vector = suspected_x[index : index + 1]

        if fold_number is None:
            scaler = final_scaler
            model = final_model
            fold_used = "final_model_fallback"
            fallback_count += 1
        else:
            fold_model = fold_by_number[fold_number]
            scaler = fold_model.scaler
            model = fold_model.model
            fold_used = str(fold_number)
            cv_count += 1

        score = float(model.decision_function(scaler.transform(vector))[0])
        probability = float(sigmoid(np.array([score]))[0])
        predicted_label = POSITIVE_OUTPUT_LABEL if score >= 0.0 else NEGATIVE_OUTPUT_LABEL

        rows.append(
            {
                "image_id": row["image_id"],
                "station_id": row["station_id"],
                "road_id": row["road_id"],
                "point_name": row["point_name"],
                "angle": row["angle"],
                "image_path": row["image_path"],
                "human_label": row["human_label"],
                "fold_used": fold_used,
                "decision_score": score,
                "score_probability": probability,
                "predicted_label": predicted_label,
            }
        )

    suspected_scores = pd.DataFrame(rows, columns=output_columns)
    if not suspected_scores.empty:
        suspected_scores = suspected_scores.sort_values("score_probability", ascending=False).reset_index(drop=True)

    print("\nReview-label scoring")
    print(f"- review labels configured: {sorted(REVIEW_SCORE_LABELS)}")
    print(f"- review-label total with embeddings: {len(suspected_meta)}")
    print(f"- successfully scored: {len(suspected_scores)}")
    print(f"- scored by CV fold model: {cv_count}")
    print(f"- scored by final_model_fallback: {fallback_count}")
    if not suspected_scores.empty:
        print("- top 20 review-label samples by score_probability:")
        print(
            suspected_scores[
                ["image_id", "point_name", "angle", "fold_used", "decision_score", "score_probability", "predicted_label"]
            ]
            .head(20)
            .to_string(index=False)
        )
        print(
            "- review-label score stats: "
            f"mean={suspected_scores['score_probability'].mean():.4f}, "
            f"median={suspected_scores['score_probability'].median():.4f}, "
            f"min={suspected_scores['score_probability'].min():.4f}, "
            f"max={suspected_scores['score_probability'].max():.4f}"
        )

    return suspected_scores


def save_confusion_matrix_plot(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    tn, fp, fn, tp = confusion_values(y_true, y_pred)
    matrix = np.array([[tn, fp], [fn, tp]])

    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks([0, 1], labels=[f"Pred {NEGATIVE_OUTPUT_LABEL}", f"Pred {POSITIVE_OUTPUT_LABEL}"])
    ax.set_yticks([0, 1], labels=[f"True {NEGATIVE_OUTPUT_LABEL}", f"True {POSITIVE_OUTPUT_LABEL}"])
    ax.set_title("OOF Confusion Matrix")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PNG, dpi=160)
    plt.close(fig)


def save_pr_curve_plot(y_true: np.ndarray, scores: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    if len(np.unique(y_true)) < 2 or int(np.sum(y_true == 1)) == 0:
        ax.text(0.5, 0.5, "PR curve unavailable: missing one class", ha="center", va="center")
        ax.set_axis_off()
    else:
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        ax.plot(recall, precision, label=f"OOF PR-AUC/AP={ap:.4f}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("OOF Precision-Recall Curve")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="lower left")
        ax.grid(True, linewidth=0.5, alpha=0.4)
    fig.tight_layout()
    fig.savefig(PR_CURVE_PNG, dpi=160)
    plt.close(fig)


def save_score_distribution_plot(oof: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    positive_scores = oof.loc[oof["true_label"] == 1, "decision_score"].astype(float)
    negative_scores = oof.loc[oof["true_label"] == 0, "decision_score"].astype(float)
    ax.hist(negative_scores, bins=20, alpha=0.65, label=NEGATIVE_OUTPUT_LABEL, color="#4c78a8")
    ax.hist(positive_scores, bins=20, alpha=0.65, label=POSITIVE_OUTPUT_LABEL, color="#f58518")
    ax.axvline(0.0, color="black", linewidth=1, linestyle="--", label="SVM threshold")
    ax.set_xlabel("Decision score")
    ax.set_ylabel("Image count")
    ax.set_title("OOF Score Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(SCORE_DISTRIBUTION_PNG, dpi=160)
    plt.close(fig)


def make_point_level_oof(oof: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for point_name, group in oof.groupby("point_name", sort=False):
        max_score_index = group["decision_score"].astype(float).idxmax()
        max_row = group.loc[max_score_index]
        true_label = int(group["true_label"].max())
        decision_score = float(max_row["decision_score"])
        score_probability = float(sigmoid(np.array([decision_score]))[0])
        predicted_binary = 1 if decision_score >= 0.0 else 0
        rows.append(
            {
                "point_name": point_name,
                "station_id": max_row["station_id"],
                "road_id": max_row["road_id"],
                "fold": max_row["fold"],
                "true_label": true_label,
                "true_label_name": POSITIVE_OUTPUT_LABEL if true_label == 1 else NEGATIVE_OUTPUT_LABEL,
                "decision_score": decision_score,
                "score_probability": score_probability,
                "predicted_label": POSITIVE_OUTPUT_LABEL if predicted_binary == 1 else NEGATIVE_OUTPUT_LABEL,
                "best_image_id": max_row["image_id"],
                "best_angle": max_row["angle"],
                "image_count": len(group),
                "positive_image_count": int(group["true_label"].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("score_probability", ascending=False).reset_index(drop=True)


def make_threshold_recall_table(oof: pd.DataFrame, point_oof: pd.DataFrame) -> pd.DataFrame:
    tables: list[pd.DataFrame] = []
    for level, df in [("image", oof), ("point", point_oof)]:
        y_true = df["true_label"].to_numpy(dtype=int)
        scores = df["decision_score"].to_numpy(dtype=float)
        thresholds = np.unique(np.r_[scores, 0.0])
        rows: list[dict[str, Any]] = []

        for target_recall in RECALL_TARGETS:
            best: dict[str, Any] | None = None
            for threshold in thresholds:
                y_pred = (scores >= threshold).astype(int)
                recall = float(recall_score(y_true, y_pred, zero_division=0))
                if recall < target_recall:
                    continue
                precision = float(precision_score(y_true, y_pred, zero_division=0))
                f1 = float(f1_score(y_true, y_pred, zero_division=0))
                accuracy = float(accuracy_score(y_true, y_pred))
                tn, fp, fn, tp = confusion_values(y_true, y_pred)
                candidate = {
                    "level": level,
                    "target_recall": target_recall,
                    "threshold": float(threshold),
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "accuracy": accuracy,
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                    "predicted_keep_count": int(y_pred.sum()),
                    "total_count": int(len(y_true)),
                    "true_keep_count": int(y_true.sum()),
                    "threshold_note": "score_probability is sigmoid(decision_score), but threshold is on decision_score.",
                }
                if (
                    best is None
                    or candidate["precision"] > best["precision"]
                    or (
                        candidate["precision"] == best["precision"]
                        and candidate["f1"] > best["f1"]
                    )
                ):
                    best = candidate
            if best is not None:
                rows.append(best)

        tables.append(pd.DataFrame(rows))

    return pd.concat(tables, ignore_index=True)


def make_score_bins_analysis(oof: pd.DataFrame, point_oof: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    bin_edges = np.array(SCORE_BIN_EDGES, dtype=float)
    if len(bin_edges) < 2 or np.any(np.diff(bin_edges) <= 0):
        raise ValueError("SCORE_BIN_EDGES must be an increasing list with at least two values.")

    for level, df in [("image", oof), ("point", point_oof)]:
        total_count = len(df)
        total_keep = int(df["true_label"].sum())

        for index in range(len(bin_edges) - 1):
            left = float(bin_edges[index])
            right = float(bin_edges[index + 1])
            if index == len(bin_edges) - 2:
                mask = df["score_probability"].between(left, right, inclusive="both")
                interval = f"[{left:.1f}, {right:.1f}]"
            else:
                mask = (df["score_probability"] >= left) & (df["score_probability"] < right)
                interval = f"[{left:.1f}, {right:.1f})"

            bucket = df.loc[mask]
            sample_count = int(len(bucket))
            true_keep_count = int(bucket["true_label"].sum()) if sample_count else 0
            true_filter_count = sample_count - true_keep_count
            keep_rate = true_keep_count / sample_count if sample_count else np.nan
            sample_fraction = sample_count / total_count if total_count else np.nan
            keep_coverage = true_keep_count / total_keep if total_keep else np.nan

            rows.append(
                {
                    "level": level,
                    "score_bin": interval,
                    "bin_left": left,
                    "bin_right": right,
                    "sample_count": sample_count,
                    "true_keep_count": true_keep_count,
                    "true_filter_count": true_filter_count,
                    "keep_rate_in_bin": keep_rate,
                    "sample_fraction": sample_fraction,
                    "keep_coverage": keep_coverage,
                    "total_count": total_count,
                    "true_keep_total": total_keep,
                    "score_note": "score_probability is sigmoid(decision_score), not a calibrated probability.",
                }
            )

    return pd.DataFrame(rows)


def summarize_metrics(fold_metrics: pd.DataFrame, oof: pd.DataFrame, point_oof: pd.DataFrame) -> str:
    y_true = oof["true_label"].to_numpy(dtype=int)
    y_pred = oof["predicted_label"].eq(POSITIVE_OUTPUT_LABEL).astype(int).to_numpy()
    scores = oof["decision_score"].to_numpy(dtype=float)
    overall = compute_metrics(y_true, y_pred, scores)
    tn, fp, fn, tp = confusion_values(y_true, y_pred)

    point_true = point_oof["true_label"].to_numpy(dtype=int)
    point_pred = point_oof["predicted_label"].eq(POSITIVE_OUTPUT_LABEL).astype(int).to_numpy()
    point_scores = point_oof["decision_score"].to_numpy(dtype=float)
    point_overall = compute_metrics(point_true, point_pred, point_scores)
    point_tn, point_fp, point_fn, point_tp = confusion_values(point_true, point_pred)

    metric_columns = ["precision", "recall", "f1", "accuracy", "pr_auc"]
    lines = [
        "CLIP embedding + LinearSVC grouped CV summary",
        f"run_time={datetime.now().isoformat(timespec='seconds')}",
        "",
        "Important note: score_probability is sigmoid(decision_score). "
        "It is useful for ranking and reading, but it is not a calibrated probability.",
        "",
        "Fold metric mean/std:",
    ]
    for column in metric_columns:
        mean_value = fold_metrics[column].mean(skipna=True)
        std_value = fold_metrics[column].std(skipna=True)
        lines.append(f"- {column}: mean={mean_value:.4f}, std={std_value:.4f}")

    lines.extend(
        [
            "",
            "Overall OOF metrics:",
            f"- precision={overall['precision']:.4f}",
            f"- recall={overall['recall']:.4f}",
            f"- f1={overall['f1']:.4f}",
            f"- accuracy={overall['accuracy']:.4f}",
            f"- pr_auc={overall['pr_auc']:.4f}",
            f"- confusion_matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}",
            "",
            "Overall point-level OOF metrics:",
            f"- precision={point_overall['precision']:.4f}",
            f"- recall={point_overall['recall']:.4f}",
            f"- f1={point_overall['f1']:.4f}",
            f"- accuracy={point_overall['accuracy']:.4f}",
            f"- pr_auc={point_overall['pr_auc']:.4f}",
            f"- confusion_matrix: TN={point_tn}, FP={point_fp}, FN={point_fn}, TP={point_tp}",
            "",
            "Recall is especially important for this coarse screening task; accuracy alone is not enough.",
        ]
    )
    return "\n".join(lines)


def write_run_info(metadata: pd.DataFrame, train_meta: pd.DataFrame) -> None:
    lines = [
        f"run_time={datetime.now().isoformat(timespec='seconds')}",
        f"python={sys.version.replace(os.linesep, ' ')}",
        f"platform={platform.platform()}",
        f"numpy={np.__version__}",
        f"pandas={pd.__version__}",
        f"sklearn={sklearn.__version__ if sklearn is not None else 'not installed'}",
        f"matplotlib={package_version('matplotlib')}",
        f"project_root={PROJECT_ROOT}",
        f"output_dir={OUTPUT_DIR}",
        f"embedding_npz={EMBEDDING_NPZ}",
        f"metadata_csv={METADATA_CSV}",
        f"metadata_rows={len(metadata)}",
        f"train_rows={len(train_meta)}",
        f"positive_labels={sorted(POSITIVE_LABELS)}",
        f"negative_labels={sorted(NEGATIVE_LABELS)}",
        f"exclude_labels={sorted(EXCLUDE_LABELS)}",
        f"review_score_labels={sorted(REVIEW_SCORE_LABELS)}",
        f"n_splits={N_SPLITS}",
        f"random_state={RANDOM_STATE}",
        f"class_weight={CLASS_WEIGHT}",
        f"max_iter={MAX_ITER}",
    ]
    with open(RUN_INFO_TXT, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def run_training() -> None:
    require_dependencies()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    embeddings, metadata = load_embeddings()
    x_train, train_meta, y_train, groups = prepare_train_data(embeddings, metadata)

    print("Training data")
    print(f"- training samples: {len(train_meta)}")
    print(f"- {POSITIVE_OUTPUT_LABEL}: {int(np.sum(y_train == 1))}")
    print(f"- {NEGATIVE_OUTPUT_LABEL}: {int(np.sum(y_train == 0))}")
    print(f"- point_name groups: {len(np.unique(groups))}")
    print("- score_probability = sigmoid(decision_score), not a calibrated probability.")

    fold_metrics, oof, fold_models, group_to_test_fold = train_cv(x_train, train_meta, y_train, groups)

    final_scaler, final_model = train_final_model(x_train, y_train)
    suspected_scores = score_suspected(
        embeddings=embeddings,
        metadata=metadata,
        fold_models=fold_models,
        group_to_test_fold=group_to_test_fold,
        final_scaler=final_scaler,
        final_model=final_model,
    )

    y_true = oof["true_label"].to_numpy(dtype=int)
    y_pred = oof["predicted_label"].eq(POSITIVE_OUTPUT_LABEL).astype(int).to_numpy()
    scores = oof["decision_score"].to_numpy(dtype=float)
    overall = compute_metrics(y_true, y_pred, scores)
    tn, fp, fn, tp = confusion_values(y_true, y_pred)
    point_oof = make_point_level_oof(oof)
    point_true = point_oof["true_label"].to_numpy(dtype=int)
    point_pred = point_oof["predicted_label"].eq(POSITIVE_OUTPUT_LABEL).astype(int).to_numpy()
    point_scores = point_oof["decision_score"].to_numpy(dtype=float)
    point_overall = compute_metrics(point_true, point_pred, point_scores)
    point_tn, point_fp, point_fn, point_tp = confusion_values(point_true, point_pred)
    threshold_table = make_threshold_recall_table(oof, point_oof)
    score_bins_analysis = make_score_bins_analysis(oof, point_oof)

    print("\n5-fold mean/std")
    for column in ["precision", "recall", "f1", "accuracy", "pr_auc"]:
        print(f"- {column}: mean={fold_metrics[column].mean(skipna=True):.4f}, std={fold_metrics[column].std(skipna=True):.4f}")

    print("\nOverall OOF metrics")
    print(
        f"- Precision={overall['precision']:.4f}, Recall={overall['recall']:.4f}, "
        f"F1={overall['f1']:.4f}, Accuracy={overall['accuracy']:.4f}, PR-AUC={overall['pr_auc']:.4f}"
    )
    print(f"- Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    print("\nOverall point-level OOF metrics")
    print(
        f"- Precision={point_overall['precision']:.4f}, Recall={point_overall['recall']:.4f}, "
        f"F1={point_overall['f1']:.4f}, Accuracy={point_overall['accuracy']:.4f}, PR-AUC={point_overall['pr_auc']:.4f}"
    )
    print(f"- Point-level confusion matrix: TN={point_tn}, FP={point_fp}, FN={point_fn}, TP={point_tp}")

    fold_metrics.to_csv(FOLD_METRICS_CSV, index=False, encoding="utf-8-sig")
    oof.to_csv(OOF_PREDICTIONS_CSV, index=False, encoding="utf-8-sig")
    point_oof.to_csv(OOF_POINT_PREDICTIONS_CSV, index=False, encoding="utf-8-sig")
    threshold_table.to_csv(THRESHOLD_RECALL_TABLE_CSV, index=False, encoding="utf-8-sig")
    score_bins_analysis.to_csv(SCORE_BINS_ANALYSIS_CSV, index=False, encoding="utf-8-sig")
    suspected_scores.to_csv(SUSPECTED_SCORES_CSV, index=False, encoding="utf-8-sig")
    suspected_scores.to_csv(REVIEW_SCORES_CSV, index=False, encoding="utf-8-sig")

    save_confusion_matrix_plot(y_true, y_pred)
    save_pr_curve_plot(y_true, scores)
    save_score_distribution_plot(oof)

    with open(CV_SUMMARY_TXT, "w", encoding="utf-8") as file:
        file.write(summarize_metrics(fold_metrics, oof, point_oof))
    write_run_info(metadata, train_meta)

    print(f"\nOutputs written to: {OUTPUT_DIR}")


def main() -> None:
    try:
        run_training()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
