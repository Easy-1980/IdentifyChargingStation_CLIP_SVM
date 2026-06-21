import json
import platform
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


# =========================
# 配置区：双击运行时只需要改这里
# =========================
PROJECT_ROOT = Path(r"D:\SelfProject\IdentifyChargingStation\newGetImages\pano_tiles_output")
ANNOTATION_CSV = PROJECT_ROOT / "annotation.csv"

FULL_BASELINE_DIR = PROJECT_ROOT / "outputs_ganzhou_hard_negative"
CROP_MIL_DIR = PROJECT_ROOT / "outputs_crop_mil_svm_ganzhou_hard_negative"
OUTPUT_DIR = Path(
    r"D:\SelfProject\IdentifyChargingStation\charging_pile_screening_project"
    r"\results\v2_507_samples_ganzhou_hard_negative\full_crop_fusion"
)

FULL_EMBEDDING_NPZ = FULL_BASELINE_DIR / "clip_embeddings.npz"
FULL_METADATA_CSV = FULL_BASELINE_DIR / "embedding_metadata.csv"
CROP_EMBEDDING_NPZ = CROP_MIL_DIR / "crop_embeddings.npz"
BASELINE_OOF_CSV = FULL_BASELINE_DIR / "cv_oof_predictions.csv"

RANDOM_STATE = 42
OUTER_FOLDS = 5
INNER_FOLDS = 5
CLASS_WEIGHT = "balanced"
MAX_ITER = 20000
FUSION_MAX_ITER = 5000
MIL_MAX_ITERATIONS = 3
DEFAULT_THRESHOLD = 0.0
GROUP_FIELD = "point_name"

VIEW_IDS = ["full", "r0_c0", "r0_c1", "r0_c2", "r1_c0", "r1_c1", "r1_c2"]
FEATURE_NAMES = [
    "full_score",
    "crop_max_score",
    "crop_mean_score",
    "crop_std_score",
    "crop_second_max_score",
    "crop_top2_mean_score",
    "full_minus_crop_max",
    "full_plus_crop_max",
    "best_view_is_full",
    "best_crop_score_only",
    "full_vs_best_crop_gap",
]

TARGET_RECALLS = [0.70, 0.80, 0.85, 0.90, 0.95, 1.00]

OOF_FUSION_PREDICTIONS_CSV = OUTPUT_DIR / "oof_fusion_predictions.csv"
METRICS_MODEL_COMPARISON_CSV = OUTPUT_DIR / "metrics_model_comparison.csv"
THRESHOLD_RECALL_TABLE_CSV = OUTPUT_DIR / "threshold_recall_table_fusion_linear_svc.csv"
PR_CURVE_PNG = OUTPUT_DIR / "pr_curve_fusion_linear_svc.png"
CONFUSION_MATRIX_PNG = OUTPUT_DIR / "confusion_matrix_fusion_linear_svc.png"
SCORE_BINS_ANALYSIS_CSV = OUTPUT_DIR / "score_bins_analysis_fusion_linear_svc.csv"
CV_SUMMARY_TXT = OUTPUT_DIR / "cv_summary.txt"
FUSION_FEATURE_COEFFICIENTS_CSV = OUTPUT_DIR / "fusion_feature_coefficients.csv"
MODEL_DISAGREEMENT_CSV = OUTPUT_DIR / "model_disagreement_analysis.csv"
HARD_NEGATIVE_SUBSET_CSV = OUTPUT_DIR / "hard_negative_subset_evaluation.csv"
EXPERIMENT_CONFIG_JSON = OUTPUT_DIR / "experiment_config.json"
RUN_INFO_TXT = OUTPUT_DIR / "run_info_full_crop_fusion.txt"
SCORE_BIN_EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


@dataclass
class LinearModelBundle:
    scaler: StandardScaler
    model: Any


@dataclass
class FirstLayerScores:
    full_score: np.ndarray
    crop_scores: np.ndarray


def package_version(package_name: str) -> str:
    try:
        return importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError:
        return "not installed"


def wait_for_enter() -> None:
    try:
        input("\n实验完成，按 Enter 键退出...")
    except EOFError:
        pass


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values.astype(float), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def load_full_embeddings() -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    if not FULL_EMBEDDING_NPZ.exists():
        raise FileNotFoundError(f"Missing full embedding cache: {FULL_EMBEDDING_NPZ}")
    if not FULL_METADATA_CSV.exists():
        raise FileNotFoundError(f"Missing full embedding metadata: {FULL_METADATA_CSV}")

    with np.load(FULL_EMBEDDING_NPZ, allow_pickle=False) as data:
        image_ids = data["image_ids"].astype(str).tolist()
        embeddings = data["embeddings"].astype(np.float32)

    metadata = pd.read_csv(FULL_METADATA_CSV, encoding="utf-8-sig").fillna("")
    if metadata["image_id"].astype(str).tolist() != image_ids:
        raise RuntimeError("Full embedding image_id order does not match metadata.")
    if "scene_type" not in metadata.columns:
        metadata["scene_type"] = ""

    return embeddings, metadata, image_ids


def load_crop_embeddings(expected_ids: list[str]) -> np.ndarray:
    if not CROP_EMBEDDING_NPZ.exists():
        raise FileNotFoundError(
            f"Missing crop embedding cache: {CROP_EMBEDDING_NPZ}. "
            "Run the crop-MIL GanZhou experiment first, or create this cache without changing old outputs."
        )

    with np.load(CROP_EMBEDDING_NPZ, allow_pickle=True) as data:
        crop_ids = data["image_ids"].astype(str).tolist()
        view_ids = data["view_ids"].astype(str).tolist()
        embeddings = data["embeddings"].astype(np.float32)

    if view_ids != VIEW_IDS:
        raise RuntimeError(f"Unexpected crop view ids: {view_ids}; expected {VIEW_IDS}")

    index_by_id = {image_id: index for index, image_id in enumerate(crop_ids)}
    missing = [image_id for image_id in expected_ids if image_id not in index_by_id]
    if missing:
        raise RuntimeError(
            "Crop embedding cache does not contain every valid full-embedding image. "
            f"Missing examples: {missing[:10]}"
        )
    order = [index_by_id[image_id] for image_id in expected_ids]
    return embeddings[order]


def load_data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, str]:
    full_embeddings, metadata, image_ids = load_full_embeddings()
    crop_embeddings = load_crop_embeddings(image_ids)

    df = metadata.copy()
    df["image_id"] = df["image_id"].astype(str)
    df["image_valid"] = df["image_valid"].astype(str).str.lower()
    df["human_label"] = df["human_label"].astype(str)
    valid = df[df["image_valid"].eq("yes") & df["human_label"].isin(["keep", "filter"])].copy()
    valid["label_binary"] = valid["human_label"].map({"filter": 0, "keep": 1}).astype(int)

    if len(valid) != len(df):
        valid_indices = valid.index.to_numpy()
        full_embeddings = full_embeddings[valid_indices]
        crop_embeddings = crop_embeddings[valid_indices]
        image_ids = valid["image_id"].astype(str).tolist()

    if BASELINE_OOF_CSV.exists():
        baseline_oof = pd.read_csv(BASELINE_OOF_CSV, encoding="utf-8-sig")
        if {"image_id", "fold"}.issubset(baseline_oof.columns):
            fold_map = baseline_oof[["image_id", "fold"]].copy()
            fold_map["image_id"] = fold_map["image_id"].astype(str)
            valid = valid.merge(fold_map, on="image_id", how="left")
            if valid["fold"].notna().all():
                valid["fold"] = valid["fold"].astype(int)
                validate_group_folds(valid)
                return valid.reset_index(drop=True), full_embeddings, crop_embeddings, str(BASELINE_OOF_CSV)

    splitter = StratifiedGroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    valid = valid.reset_index(drop=True)
    valid["fold"] = -1
    dummy_x = np.zeros((len(valid), 1), dtype=np.float32)
    y = valid["label_binary"].to_numpy(dtype=int)
    groups = valid[GROUP_FIELD].astype(str).to_numpy()
    for fold, (_, test_idx) in enumerate(splitter.split(dummy_x, y, groups), start=1):
        valid.loc[test_idx, "fold"] = fold
    validate_group_folds(valid)
    return valid, full_embeddings, crop_embeddings, "generated_by_stratified_group_kfold"


def validate_group_folds(df: pd.DataFrame) -> None:
    leakage = df.groupby(GROUP_FIELD)["fold"].nunique()
    bad = leakage[leakage > 1]
    if not bad.empty:
        raise RuntimeError(f"Group leakage detected across outer folds: {bad.head(10).to_dict()}")
    folds = sorted(df["fold"].astype(int).unique().tolist())
    if folds != list(range(1, OUTER_FOLDS + 1)):
        raise RuntimeError(f"Expected outer folds 1..{OUTER_FOLDS}, got {folds}")


def train_full_model(x: np.ndarray, y: np.ndarray) -> LinearModelBundle:
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    model = LinearSVC(class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE, max_iter=MAX_ITER)
    model.fit(x_scaled, y)
    return LinearModelBundle(scaler=scaler, model=model)


def score_full_model(bundle: LinearModelBundle, x: np.ndarray) -> np.ndarray:
    return bundle.model.decision_function(bundle.scaler.transform(x)).astype(float)


def train_crop_mil_model(crop_x: np.ndarray, y: np.ndarray) -> LinearModelBundle:
    scaler = StandardScaler()
    full_scaled = scaler.fit_transform(crop_x[:, 0, :])
    model = LinearSVC(class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE, max_iter=MAX_ITER)
    model.fit(full_scaled, y)

    previous_positive_selection: dict[int, int] | None = None
    for _ in range(MIL_MAX_ITERATIONS):
        flat_scores = model.decision_function(
            scaler.transform(crop_x.reshape(crop_x.shape[0] * crop_x.shape[1], crop_x.shape[2]))
        )
        view_scores = flat_scores.reshape(crop_x.shape[0], crop_x.shape[1])
        selected_views = view_scores.argmax(axis=1)
        positive_selection = {
            sample_index: int(view_index)
            for sample_index, view_index in enumerate(selected_views)
            if int(y[sample_index]) == 1
        }
        if previous_positive_selection is not None and positive_selection == previous_positive_selection:
            break
        previous_positive_selection = positive_selection

        selected_x = crop_x[np.arange(crop_x.shape[0]), selected_views, :]
        scaler = StandardScaler()
        selected_scaled = scaler.fit_transform(selected_x)
        model = LinearSVC(class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE, max_iter=MAX_ITER)
        model.fit(selected_scaled, y)

    return LinearModelBundle(scaler=scaler, model=model)


def score_crop_mil_model(bundle: LinearModelBundle, crop_x: np.ndarray) -> np.ndarray:
    flat = crop_x.reshape(crop_x.shape[0] * crop_x.shape[1], crop_x.shape[2])
    flat_scores = bundle.model.decision_function(bundle.scaler.transform(flat))
    return flat_scores.reshape(crop_x.shape[0], crop_x.shape[1]).astype(float)


def make_features(full_score: np.ndarray, crop_scores: np.ndarray) -> pd.DataFrame:
    sorted_scores = np.sort(crop_scores, axis=1)
    crop_max = sorted_scores[:, -1]
    crop_second_max = sorted_scores[:, -2]
    crop_top2_mean = sorted_scores[:, -2:].mean(axis=1)
    best_view_index = crop_scores.argmax(axis=1)
    best_crop_only = crop_scores[:, 1:].max(axis=1)

    features = pd.DataFrame(
        {
            "full_score": full_score,
            "crop_max_score": crop_max,
            "crop_mean_score": crop_scores.mean(axis=1),
            "crop_std_score": crop_scores.std(axis=1),
            "crop_second_max_score": crop_second_max,
            "crop_top2_mean_score": crop_top2_mean,
            "full_minus_crop_max": full_score - crop_max,
            "full_plus_crop_max": full_score + crop_max,
            "best_view_is_full": (best_view_index == 0).astype(int),
            "best_crop_score_only": best_crop_only,
            "full_vs_best_crop_gap": full_score - best_crop_only,
        },
        columns=FEATURE_NAMES,
    )
    return features


def inner_oof_features(
    outer_train_indices: np.ndarray,
    df: pd.DataFrame,
    full_embeddings: np.ndarray,
    crop_embeddings: np.ndarray,
    outer_fold: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    train_df = df.iloc[outer_train_indices].reset_index(drop=True)
    y_outer_train = train_df["label_binary"].to_numpy(dtype=int)
    groups = train_df[GROUP_FIELD].astype(str).to_numpy()
    inner_splits = min(INNER_FOLDS, len(np.unique(groups)))

    splitter = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=RANDOM_STATE)
    feature_rows: list[pd.DataFrame] = []
    feature_indices: list[np.ndarray] = []

    print(f"  outer fold {outer_fold}: building inner OOF fusion features with {inner_splits} inner folds")
    for inner_fold, (inner_train_pos, inner_valid_pos) in enumerate(
        splitter.split(np.zeros((len(train_df), 1)), y_outer_train, groups),
        start=1,
    ):
        global_train = outer_train_indices[inner_train_pos]
        global_valid = outer_train_indices[inner_valid_pos]
        y_inner = df.iloc[global_train]["label_binary"].to_numpy(dtype=int)

        full_model = train_full_model(full_embeddings[global_train], y_inner)
        crop_model = train_crop_mil_model(crop_embeddings[global_train], y_inner)
        full_score = score_full_model(full_model, full_embeddings[global_valid])
        crop_score = score_crop_mil_model(crop_model, crop_embeddings[global_valid])
        feature_rows.append(make_features(full_score, crop_score))
        feature_indices.append(global_valid)

        valid_df = df.iloc[global_valid]
        overlap = valid_df[GROUP_FIELD].isin(df.iloc[global_train][GROUP_FIELD]).any()
        if overlap:
            raise RuntimeError(f"Inner fold group leakage detected in outer fold {outer_fold}, inner fold {inner_fold}")
        print(f"    inner fold {inner_fold}: train={len(global_train)}, valid={len(global_valid)}")

    feature_df = pd.concat(feature_rows, ignore_index=True)
    global_indices = np.concatenate(feature_indices)
    order = np.argsort(global_indices)
    feature_df = feature_df.iloc[order].reset_index(drop=True)
    global_indices = global_indices[order]
    expected = np.sort(outer_train_indices)
    if not np.array_equal(global_indices, expected):
        raise RuntimeError("Inner OOF features do not cover outer_train exactly once.")

    y_for_features = df.iloc[global_indices]["label_binary"].to_numpy(dtype=int)
    return feature_df, y_for_features


def train_logistic_fusion(x: pd.DataFrame, y: np.ndarray) -> LinearModelBundle:
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x[FEATURE_NAMES].to_numpy(dtype=float))
    model = LogisticRegression(class_weight=CLASS_WEIGHT, max_iter=FUSION_MAX_ITER, random_state=RANDOM_STATE)
    model.fit(x_scaled, y)
    return LinearModelBundle(scaler=scaler, model=model)


def train_linearsvc_fusion(x: pd.DataFrame, y: np.ndarray) -> LinearModelBundle:
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x[FEATURE_NAMES].to_numpy(dtype=float))
    model = LinearSVC(class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE, max_iter=MAX_ITER)
    model.fit(x_scaled, y)
    return LinearModelBundle(scaler=scaler, model=model)


def score_fusion(bundle: LinearModelBundle, x: pd.DataFrame) -> np.ndarray:
    x_scaled = bundle.scaler.transform(x[FEATURE_NAMES].to_numpy(dtype=float))
    return bundle.model.decision_function(x_scaled).astype(float)


def run_outer_cv(df: pd.DataFrame, full_embeddings: np.ndarray, crop_embeddings: np.ndarray) -> tuple[pd.DataFrame, dict[str, LinearModelBundle]]:
    all_rows: list[pd.DataFrame] = []
    final_fusion_models: dict[str, LinearModelBundle] = {}

    for fold in range(1, OUTER_FOLDS + 1):
        outer_train = np.flatnonzero(df["fold"].to_numpy(dtype=int) != fold)
        outer_test = np.flatnonzero(df["fold"].to_numpy(dtype=int) == fold)
        y_outer = df.iloc[outer_train]["label_binary"].to_numpy(dtype=int)

        print(f"\nOuter fold {fold}: train={len(outer_train)}, test={len(outer_test)}")
        inner_features, inner_y = inner_oof_features(outer_train, df, full_embeddings, crop_embeddings, fold)
        logistic_fusion = train_logistic_fusion(inner_features, inner_y)
        linearsvc_fusion = train_linearsvc_fusion(inner_features, inner_y)

        full_model = train_full_model(full_embeddings[outer_train], y_outer)
        crop_model = train_crop_mil_model(crop_embeddings[outer_train], y_outer)

        full_test_score = score_full_model(full_model, full_embeddings[outer_test])
        crop_test_scores = score_crop_mil_model(crop_model, crop_embeddings[outer_test])
        test_features = make_features(full_test_score, crop_test_scores)
        logistic_score = score_fusion(logistic_fusion, test_features)
        linearsvc_score = score_fusion(linearsvc_fusion, test_features)

        fold_df = df.iloc[outer_test].reset_index(drop=True)[
            ["image_id", "station_id", "road_id", "point_name", "scene_type", "angle", "image_path", "human_label", "label_binary", "fold"]
        ].copy()
        fold_df = pd.concat([fold_df, test_features.reset_index(drop=True)], axis=1)
        fold_df["baseline_pred_default"] = np.where(fold_df["full_score"] >= DEFAULT_THRESHOLD, "keep", "filter")
        fold_df["crop_mil_pred_default"] = np.where(fold_df["crop_max_score"] >= DEFAULT_THRESHOLD, "keep", "filter")
        fold_df["fusion_logistic_score"] = logistic_score
        fold_df["fusion_logistic_pred_default"] = np.where(logistic_score >= DEFAULT_THRESHOLD, "keep", "filter")
        fold_df["fusion_linearsvc_score"] = linearsvc_score
        fold_df["fusion_linearsvc_pred_default"] = np.where(linearsvc_score >= DEFAULT_THRESHOLD, "keep", "filter")
        fold_df["full_score_sigmoid_for_visualization"] = sigmoid(fold_df["full_score"].to_numpy(dtype=float))
        fold_df["crop_max_score_sigmoid_for_visualization"] = sigmoid(fold_df["crop_max_score"].to_numpy(dtype=float))
        fold_df["fusion_logistic_score_sigmoid_for_visualization"] = sigmoid(logistic_score)
        fold_df["fusion_linearsvc_score_sigmoid_for_visualization"] = sigmoid(linearsvc_score)
        all_rows.append(fold_df)

        final_fusion_models["fusion_logistic_regression"] = logistic_fusion
        final_fusion_models["fusion_linear_svc"] = linearsvc_fusion

    oof = pd.concat(all_rows, ignore_index=True).sort_values(["fold", "image_id"]).reset_index(drop=True)
    return oof, final_fusion_models


def metric_row(method: str, y_true: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    y_pred = (scores >= DEFAULT_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "method": method,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "keep_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "keep_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "keep_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "retained_count_default_threshold": int(y_pred.sum()),
        "retained_ratio_default_threshold": float(y_pred.mean()),
    }


def model_score_map(oof: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "full_image_baseline": oof["full_score"].to_numpy(dtype=float),
        "crop_mil_max": oof["crop_max_score"].to_numpy(dtype=float),
        "fusion_logistic_regression": oof["fusion_logistic_score"].to_numpy(dtype=float),
        "fusion_linear_svc": oof["fusion_linearsvc_score"].to_numpy(dtype=float),
    }


def fusion_score_map(oof: pd.DataFrame) -> dict[str, np.ndarray]:
    return {"fusion_linear_svc": oof["fusion_linearsvc_score"].to_numpy(dtype=float)}


def make_metrics_table(oof: pd.DataFrame) -> pd.DataFrame:
    y_true = oof["label_binary"].to_numpy(dtype=int)
    rows = [metric_row(method, y_true, scores) for method, scores in fusion_score_map(oof).items()]
    return pd.DataFrame(rows)


def make_threshold_table(oof: pd.DataFrame) -> pd.DataFrame:
    y_true = oof["label_binary"].to_numpy(dtype=int)
    rows: list[dict[str, Any]] = []
    for method, scores in fusion_score_map(oof).items():
        thresholds = np.sort(np.unique(np.r_[scores, DEFAULT_THRESHOLD]))[::-1]
        for target_recall in TARGET_RECALLS:
            selected: dict[str, Any] | None = None
            for threshold in thresholds:
                y_pred = (scores >= threshold).astype(int)
                actual_recall = float(recall_score(y_true, y_pred, zero_division=0))
                if actual_recall >= target_recall:
                    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
                    selected = {
                        "method": method,
                        "target_recall": target_recall,
                        "selected_threshold": float(threshold),
                        "actual_recall": actual_recall,
                        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                        "tp": int(tp),
                        "fp": int(fp),
                        "fn": int(fn),
                        "tn": int(tn),
                        "retained_count": int(y_pred.sum()),
                        "retained_ratio": float(y_pred.mean()),
                        "note": "highest strict OOF decision_score threshold satisfying target recall",
                    }
                    break
            if selected is None:
                selected = {
                    "method": method,
                    "target_recall": target_recall,
                    "selected_threshold": np.nan,
                    "actual_recall": np.nan,
                    "precision": np.nan,
                    "f1": np.nan,
                    "tp": np.nan,
                    "fp": np.nan,
                    "fn": np.nan,
                    "tn": np.nan,
                    "retained_count": np.nan,
                    "retained_ratio": np.nan,
                    "note": "target recall not reachable",
                }
            rows.append(selected)
    return pd.DataFrame(rows)


def save_pr_curve(oof: pd.DataFrame) -> None:
    y_true = oof["label_binary"].to_numpy(dtype=int)
    fig, ax = plt.subplots(figsize=(7, 5))
    for method, scores in fusion_score_map(oof).items():
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        ax.plot(recall, precision, label=f"{method} AP={ap:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_title("Fusion LinearSVC OOF Precision-Recall Curve")
    ax.grid(True, linewidth=0.5, alpha=0.4)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(PR_CURVE_PNG, dpi=170)
    plt.close(fig)


def save_confusion_matrix_plot(oof: pd.DataFrame) -> None:
    y_true = oof["label_binary"].to_numpy(dtype=int)
    scores = oof["fusion_linearsvc_score"].to_numpy(dtype=float)
    y_pred = (scores >= DEFAULT_THRESHOLD).astype(int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_title("Fusion LinearSVC OOF Confusion Matrix")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["filter", "keep"])
    ax.set_yticklabels(["filter", "keep"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            ax.text(col_index, row_index, str(matrix[row_index, col_index]), ha="center", va="center")
    fig.colorbar(im, ax=ax, shrink=0.75)
    fig.savefig(CONFUSION_MATRIX_PNG, dpi=170)
    plt.close(fig)


def make_score_bins_analysis(oof: pd.DataFrame) -> pd.DataFrame:
    y_true = oof["label_binary"].to_numpy(dtype=int)
    total_count = len(oof)
    total_keep = int(y_true.sum())
    bin_edges = np.array(SCORE_BIN_EDGES, dtype=float)
    rows: list[dict[str, Any]] = []

    for method, scores in fusion_score_map(oof).items():
        score_probability = sigmoid(scores)
        for index in range(len(bin_edges) - 1):
            left = float(bin_edges[index])
            right = float(bin_edges[index + 1])
            if index == len(bin_edges) - 2:
                mask = (score_probability >= left) & (score_probability <= right)
                interval = f"[{left:.1f}, {right:.1f}]"
            else:
                mask = (score_probability >= left) & (score_probability < right)
                interval = f"[{left:.1f}, {right:.1f})"

            bucket_true = y_true[mask]
            sample_count = int(mask.sum())
            true_keep_count = int(bucket_true.sum()) if sample_count else 0
            true_filter_count = sample_count - true_keep_count
            rows.append(
                {
                    "method": method,
                    "level": "image",
                    "score_bin": interval,
                    "bin_left": left,
                    "bin_right": right,
                    "sample_count": sample_count,
                    "true_keep_count": true_keep_count,
                    "true_filter_count": true_filter_count,
                    "keep_rate_in_bin": true_keep_count / sample_count if sample_count else np.nan,
                    "sample_fraction": sample_count / total_count if total_count else np.nan,
                    "keep_coverage": true_keep_count / total_keep if total_keep else np.nan,
                    "total_count": total_count,
                    "true_keep_total": total_keep,
                    "score_note": "score_probability is sigmoid(decision_score), not a calibrated probability.",
                }
            )

    return pd.DataFrame(rows)


def write_cv_summary(metrics: pd.DataFrame, threshold_table: pd.DataFrame, hard_eval: pd.DataFrame, fold_source: str) -> None:
    lines = [
        "Full + crop fusion grouped CV summary",
        f"run_time={datetime.now().isoformat(timespec='seconds')}",
        "",
        "Important note: score_probability is sigmoid(decision_score). "
        "It is useful for ranking and reading, but it is not a calibrated probability.",
        "",
        f"output_dir={OUTPUT_DIR}",
        f"fold_source={fold_source}",
        "strict_nested_grouped_cv=true",
        "",
        "Default-threshold fusion metrics:",
    ]
    for _, row in metrics.iterrows():
        lines.extend(
            [
                f"- {row['method']}:",
                f"  precision={row['keep_precision']:.4f}",
                f"  recall={row['keep_recall']:.4f}",
                f"  f1={row['keep_f1']:.4f}",
                f"  accuracy={row['accuracy']:.4f}",
                f"  pr_auc={row['average_precision']:.4f}",
                f"  confusion_matrix: TN={int(row['tn'])}, FP={int(row['fp'])}, FN={int(row['fn'])}, TP={int(row['tp'])}",
            ]
        )

    lines.extend(["", "Recall target operating points:"])
    for _, row in threshold_table.iterrows():
        if row["target_recall"] in [0.80, 0.90]:
            lines.append(
                f"- {row['method']} @ recall {row['target_recall']:.2f}: "
                f"retained={int(row['retained_count']) if pd.notna(row['retained_count']) else 'NA'}, "
                f"precision={row['precision']:.4f}, threshold={row['selected_threshold']:.4f}"
            )

    lines.extend(["", "GanZhou hard negative false positives:"])
    for _, row in hard_eval.iterrows():
        if row["method"] == "fusion_linear_svc":
            lines.append(f"- {row['method']}: predicted_keep={int(row['predicted_keep_count'])}/{int(row['sample_count'])}")

    CV_SUMMARY_TXT.write_text("\n".join(lines), encoding="utf-8")


def make_coefficients(final_models: dict[str, LinearModelBundle]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for method, bundle in final_models.items():
        coef = np.asarray(bundle.model.coef_).reshape(-1)
        for feature_name, value in zip(FEATURE_NAMES, coef):
            rows.append({"method": method, "feature_name": feature_name, "coefficient": float(value)})
    df = pd.DataFrame(rows)
    df["absolute_coefficient_rank"] = (
        df.groupby("method")["coefficient"]
        .transform(lambda values: values.abs().rank(method="first", ascending=False))
        .astype(int)
    )
    return df.sort_values(["method", "absolute_coefficient_rank"]).reset_index(drop=True)


def make_disagreement(oof: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    base_filter = oof["baseline_pred_default"].eq("filter")
    base_keep = oof["baseline_pred_default"].eq("keep")
    crop_keep = oof["crop_mil_pred_default"].eq("keep")
    fusion_keep = oof["fusion_logistic_pred_default"].eq("keep")
    fusion_filter = oof["fusion_logistic_pred_default"].eq("filter")

    specs = [
        ("A_baseline_filter_crop_mil_keep", base_filter & crop_keep),
        ("B_baseline_filter_fusion_keep", base_filter & fusion_keep),
        ("C_crop_mil_keep_fusion_filter", crop_keep & fusion_filter),
        ("D_baseline_keep_fusion_filter", base_keep & fusion_filter),
    ]
    columns = [
        "image_id",
        "image_path",
        "point_name",
        "angle",
        "human_label",
        "scene_type",
        "full_score",
        "crop_max_score",
        "fusion_logistic_score",
        "fusion_linearsvc_score",
        "baseline_pred_default",
        "crop_mil_pred_default",
        "fusion_logistic_pred_default",
        "fusion_linearsvc_pred_default",
    ]
    for label, mask in specs:
        subset = oof.loc[mask, columns].copy()
        subset["disagreement_type"] = label
        rows.append(subset)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns + ["disagreement_type"])


def make_hard_negative_subset_eval(oof: pd.DataFrame) -> pd.DataFrame:
    hard_mask = oof["station_id"].astype(str).str.startswith("GanZhou") | oof["image_id"].astype(str).str.startswith("GanZhou")
    subset = oof.loc[hard_mask & oof["human_label"].eq("filter")].copy()
    rows: list[dict[str, Any]] = []
    pred_columns = {
        "full_image_baseline": "baseline_pred_default",
        "crop_mil_max": "crop_mil_pred_default",
        "fusion_logistic_regression": "fusion_logistic_pred_default",
        "fusion_linear_svc": "fusion_linearsvc_pred_default",
    }
    for method, column in pred_columns.items():
        sample_count = len(subset)
        predicted_keep_count = int(subset[column].eq("keep").sum()) if sample_count else 0
        predicted_filter_count = int(subset[column].eq("filter").sum()) if sample_count else 0
        rows.append(
            {
                "subset_name": "GanZhou_hard_negative_inferred_by_station_or_image_id_prefix",
                "method": method,
                "sample_count": sample_count,
                "true_filter_count": sample_count,
                "predicted_keep_count": predicted_keep_count,
                "predicted_filter_count": predicted_filter_count,
                "false_positive_rate": predicted_keep_count / sample_count if sample_count else np.nan,
                "true_negative_rate": predicted_filter_count / sample_count if sample_count else np.nan,
            }
        )
    return pd.DataFrame(rows)


def write_config(df: pd.DataFrame, fold_source: str, reused_crop: bool) -> None:
    config = {
        "experiment": "full_crop_fusion_nested_grouped_cv",
        "run_time": datetime.now().isoformat(timespec="seconds"),
        "annotation_csv": str(ANNOTATION_CSV),
        "full_embedding_source": str(FULL_EMBEDDING_NPZ),
        "full_metadata_source": str(FULL_METADATA_CSV),
        "crop_embedding_source": str(CROP_EMBEDDING_NPZ),
        "baseline_oof_source": str(BASELINE_OOF_CSV),
        "output_dir": str(OUTPUT_DIR),
        "crop_config": {"views": VIEW_IDS, "layout": "full + 3x2 crops", "overlap": 0.15},
        "outer_group_field": GROUP_FIELD,
        "inner_group_field": GROUP_FIELD,
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "fold_source": fold_source,
        "random_state": RANDOM_STATE,
        "class_weight": CLASS_WEIGHT,
        "full_model": "StandardScaler + LinearSVC",
        "crop_mil_model": "StandardScaler + LinearSVC, MIL selected one view per image",
        "fusion_models": ["StandardScaler + LogisticRegression", "StandardScaler + LinearSVC"],
        "reused_full_embedding": FULL_EMBEDDING_NPZ.exists(),
        "reused_crop_embedding": reused_crop,
        "hard_negative_rule": "station_id or image_id starts with GanZhou",
        "sample_count": int(len(df)),
        "keep_count": int(df["label_binary"].sum()),
        "filter_count": int((df["label_binary"] == 0).sum()),
        "point_name_count": int(df[GROUP_FIELD].nunique()),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": package_version("scikit-learn"),
    }
    EXPERIMENT_CONFIG_JSON.write_text(json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def print_summary(metrics: pd.DataFrame, threshold_table: pd.DataFrame, coefficients: pd.DataFrame, hard_eval: pd.DataFrame) -> None:
    print("\nDefault-threshold fusion metrics")
    for _, row in metrics.iterrows():
        print(
            f"- {row['method']}: Precision={row['keep_precision']:.4f}, "
            f"Recall={row['keep_recall']:.4f}, F1={row['keep_f1']:.4f}, AP={row['average_precision']:.4f}, "
            f"TN={int(row['tn'])}, FP={int(row['fp'])}, FN={int(row['fn'])}, TP={int(row['tp'])}"
        )

    print("\nRecall target operating points")
    for method in metrics["method"].tolist():
        subset = threshold_table[(threshold_table["method"] == method) & (threshold_table["target_recall"].isin([0.80, 0.90]))]
        for _, row in subset.iterrows():
            print(
                f"- {method} @ recall {row['target_recall']:.2f}: "
                f"retained={int(row['retained_count'])}, precision={row['precision']:.4f}, "
                f"threshold={row['selected_threshold']:.4f}"
            )

    print("\nGanZhou hard negative false positives")
    for _, row in hard_eval.iterrows():
        if row["method"] == "fusion_linear_svc":
            print(f"- {row['method']}: predicted_keep={int(row['predicted_keep_count'])}/{int(row['sample_count'])}")

    print("\nTop fusion_linear_svc coefficients")
    top = coefficients[coefficients["method"] == "fusion_linear_svc"].head(5)
    for _, row in top.iterrows():
        print(f"- {row['feature_name']}: {row['coefficient']:.4f}")


def run_experiment() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df, full_embeddings, crop_embeddings, fold_source = load_data()

    print("Full + crop fusion experiment")
    print(f"- valid samples: {len(df)}")
    print(f"- keep: {int(df['label_binary'].sum())}")
    print(f"- filter: {int((df['label_binary'] == 0).sum())}")
    print(f"- point_name count: {df[GROUP_FIELD].nunique()}")
    print(f"- fold source: {fold_source}")

    for fold in range(1, OUTER_FOLDS + 1):
        train = df[df["fold"] != fold]
        test = df[df["fold"] == fold]
        print(
            f"Outer fold {fold}: train={len(train)} "
            f"(keep={int(train['label_binary'].sum())}, filter={int((train['label_binary'] == 0).sum())}, "
            f"points={train[GROUP_FIELD].nunique()}), "
            f"test={len(test)} "
            f"(keep={int(test['label_binary'].sum())}, filter={int((test['label_binary'] == 0).sum())}, "
            f"points={test[GROUP_FIELD].nunique()})"
        )

    oof, final_models = run_outer_cv(df, full_embeddings, crop_embeddings)
    metrics = make_metrics_table(oof)
    threshold_table = make_threshold_table(oof)
    score_bins = make_score_bins_analysis(oof)
    coefficients = make_coefficients(final_models)
    hard_eval = make_hard_negative_subset_eval(oof)

    threshold_table.to_csv(THRESHOLD_RECALL_TABLE_CSV, index=False, encoding="utf-8-sig")
    score_bins.to_csv(SCORE_BINS_ANALYSIS_CSV, index=False, encoding="utf-8-sig")
    write_cv_summary(metrics, threshold_table, hard_eval, fold_source)
    save_confusion_matrix_plot(oof)
    save_pr_curve(oof)

    print_summary(metrics, threshold_table, coefficients, hard_eval)
    print(f"\nOutputs written to: {OUTPUT_DIR}")
    print(f"Summary: {CV_SUMMARY_TXT}")
    print(f"Score bins: {SCORE_BINS_ANALYSIS_CSV}")


def main() -> None:
    try:
        run_experiment()
    except Exception:
        print("\n实验发生异常，完整 traceback 如下：")
        traceback.print_exc()
    finally:
        wait_for_enter()


if __name__ == "__main__":
    main()
