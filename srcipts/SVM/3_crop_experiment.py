import csv
import json
import platform
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
# GanZhou hard negative 版本的 baseline 与 crop 实验均写入独立目录，避免覆盖旧实验。
BASELINE_OUTPUT_DIR = PROJECT_ROOT / "outputs_ganzhou_hard_negative"
OUTPUT_DIR = PROJECT_ROOT / "outputs_crop_mil_svm_ganzhou_hard_negative"

# 当前项目 baseline 已经跑通的是 HuggingFace transformers CLIP，本实验复用同一模型与本地缓存。
HF_MODEL_NAME = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
LOCAL_FILES_ONLY = True
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

RANDOM_STATE = 42
N_SPLITS = 5
CLASS_WEIGHT = "balanced"
MAX_ITER = 20000
MIL_MAX_ITERATIONS = 3
DEFAULT_THRESHOLD = 0.0

CROP_COLS = 3
CROP_ROWS = 2
CROP_OVERLAP = 0.15
VIEW_IDS = ["full", "r0_c0", "r0_c1", "r0_c2", "r1_c0", "r1_c1", "r1_c2"]

POSITIVE_LABEL = "keep"
NEGATIVE_LABEL = "filter"
TARGET_RECALLS = [0.70, 0.80, 0.85, 0.90, 0.95, 1.00]
SCORE_BIN_EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
LOW_SCORE_SIGMOID_THRESHOLD = 0.30

CROP_EMBEDDINGS_NPZ = OUTPUT_DIR / "crop_embeddings.npz"
EXPERIMENT_CONFIG_JSON = OUTPUT_DIR / "experiment_config.json"
IMAGE_READ_FAILURES_CSV = OUTPUT_DIR / "image_read_failures.csv"
OOF_PREDICTIONS_CSV = OUTPUT_DIR / "oof_crop_mil_predictions.csv"
METRICS_IMAGE_LEVEL_CSV = OUTPUT_DIR / "metrics_image_level.csv"
CONFUSION_MATRIX_PNG = OUTPUT_DIR / "confusion_matrix_image_level.png"
PR_CURVE_PNG = OUTPUT_DIR / "pr_curve_image_level.png"
THRESHOLD_RECALL_TABLE_CSV = OUTPUT_DIR / "threshold_recall_table_image_level.csv"
SCORE_BINS_ANALYSIS_CSV = OUTPUT_DIR / "score_bins_analysis_image_level.csv"
BEST_VIEW_DISTRIBUTION_CSV = OUTPUT_DIR / "best_view_distribution.csv"
SELECTED_POSITIVE_CROPS_CSV = OUTPUT_DIR / "selected_positive_crops_by_fold.csv"
ERROR_ANALYSIS_LOW_SCORE_KEEP_CSV = OUTPUT_DIR / "error_analysis_low_score_keep.csv"
BASELINE_COMPARISON_CSV = OUTPUT_DIR / "baseline_vs_crop_mil_comparison.csv"
RUN_INFO_TXT = OUTPUT_DIR / "run_info_crop_mil_svm.txt"


REQUIRED_COLUMNS = [
    "image_id",
    "station_id",
    "road_id",
    "point_name",
    "source",
    "angle",
    "image_path",
    "image_valid",
    "human_label",
]


@dataclass
class FoldModel:
    fold: int
    scaler: StandardScaler
    model: LinearSVC
    selected_positive_rows: list[dict[str, Any]]
    iterations_run: int


def package_version(package_name: str) -> str:
    try:
        return importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError:
        return "not installed"


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values.astype(float), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def wait_for_enter() -> None:
    try:
        input("\n实验完成，按 Enter 键退出...")
    except EOFError:
        # 在非双击环境（例如自动检查）中 stdin 可能不可用；此时直接退出。
        pass


def make_experiment_config(image_df: pd.DataFrame) -> dict[str, Any]:
    return {
        "experiment": "crop_mil_linear_svc",
        "project_root": str(PROJECT_ROOT),
        "annotation_csv": str(ANNOTATION_CSV),
        "model_backend": "transformers",
        "hf_model_name": HF_MODEL_NAME,
        "local_files_only": LOCAL_FILES_ONLY,
        "device": DEVICE,
        "batch_size": BATCH_SIZE,
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "class_weight": CLASS_WEIGHT,
        "max_iter": MAX_ITER,
        "mil_max_iterations": MIL_MAX_ITERATIONS,
        "default_threshold": DEFAULT_THRESHOLD,
        "crop_cols": CROP_COLS,
        "crop_rows": CROP_ROWS,
        "crop_overlap": CROP_OVERLAP,
        "view_ids": VIEW_IDS,
        "positive_label": POSITIVE_LABEL,
        "negative_label": NEGATIVE_LABEL,
        "image_ids": image_df["image_id"].astype(str).tolist(),
        "image_paths": image_df["image_path"].astype(str).tolist(),
    }


class ClipEmbedder:
    def __init__(self) -> None:
        try:
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise RuntimeError("transformers is required because the baseline uses HuggingFace CLIP.") from exc

        try:
            self.processor = CLIPProcessor.from_pretrained(
                HF_MODEL_NAME,
                local_files_only=LOCAL_FILES_ONLY,
            )
            self.model = CLIPModel.from_pretrained(
                HF_MODEL_NAME,
                local_files_only=LOCAL_FILES_ONLY,
                use_safetensors=True,
            ).to(DEVICE)
        except OSError as exc:
            raise RuntimeError(
                "CLIP model is not available in the local HuggingFace cache. "
                f"Model={HF_MODEL_NAME}. This script will not download models automatically."
            ) from exc

        self.model.eval()

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        with torch.no_grad():
            inputs = self.processor(images=images, return_tensors="pt").to(DEVICE)
            features = self.model.get_image_features(**inputs)
            features = extract_feature_tensor(features)
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            return features.detach().cpu().numpy().astype(np.float32)


def extract_feature_tensor(features: Any) -> torch.Tensor:
    if isinstance(features, torch.Tensor):
        return features

    for attribute in ("image_embeds", "pooler_output", "last_hidden_state"):
        value = getattr(features, attribute, None)
        if value is None:
            continue
        if attribute == "last_hidden_state":
            return value[:, 0]
        if isinstance(value, torch.Tensor):
            return value

    if isinstance(features, (tuple, list)) and features and isinstance(features[0], torch.Tensor):
        return features[0]

    raise TypeError(f"Unsupported CLIP output type: {type(features).__name__}")


def read_annotation() -> pd.DataFrame:
    if not ANNOTATION_CSV.exists():
        raise FileNotFoundError(f"annotation.csv not found: {ANNOTATION_CSV}")

    df = pd.read_csv(ANNOTATION_CSV, encoding="utf-8-sig").fillna("")
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"annotation.csv missing required columns: {missing}")
    if "scene_type" not in df.columns:
        df["scene_type"] = ""

    for column in REQUIRED_COLUMNS + ["scene_type"]:
        df[column] = df[column].astype(str).str.strip()

    valid = df[
        df["image_valid"].str.lower().eq("yes")
        & df["human_label"].isin([POSITIVE_LABEL, NEGATIVE_LABEL])
    ].copy()
    valid["label_binary"] = valid["human_label"].map({NEGATIVE_LABEL: 0, POSITIVE_LABEL: 1}).astype(int)
    valid["full_image_path"] = valid["image_path"].map(lambda value: str(PROJECT_ROOT / value))

    if valid.empty:
        raise ValueError("No valid keep/filter rows found.")
    if valid["image_id"].duplicated().any():
        duplicated = valid.loc[valid["image_id"].duplicated(), "image_id"].head(10).tolist()
        raise ValueError(f"Duplicated image_id in valid data, examples: {duplicated}")

    return valid.reset_index(drop=True)


def assign_folds(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    baseline_oof = BASELINE_OUTPUT_DIR / "cv_oof_predictions.csv"
    if baseline_oof.exists():
        baseline = pd.read_csv(baseline_oof, encoding="utf-8-sig")
        if {"image_id", "fold"}.issubset(baseline.columns):
            fold_map = baseline[["image_id", "fold"]].copy()
            fold_map["image_id"] = fold_map["image_id"].astype(str)
            merged = df.merge(fold_map, on="image_id", how="left")
            if merged["fold"].notna().all():
                merged["fold"] = merged["fold"].astype(int)
                validate_group_folds(merged)
                return merged, str(baseline_oof)

    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    df = df.copy()
    df["fold"] = -1
    x_dummy = np.zeros((len(df), 1), dtype=np.float32)
    y = df["label_binary"].to_numpy(dtype=int)
    groups = df["point_name"].astype(str).to_numpy()
    for fold, (_, test_idx) in enumerate(splitter.split(x_dummy, y, groups), start=1):
        df.loc[test_idx, "fold"] = fold
    validate_group_folds(df)
    return df, "generated_by_stratified_group_kfold"


def validate_group_folds(df: pd.DataFrame) -> None:
    fold_counts = df.groupby("point_name")["fold"].nunique()
    bad_groups = fold_counts[fold_counts > 1]
    if not bad_groups.empty:
        raise RuntimeError(
            "Fold leakage detected: some point_name groups appear in multiple folds. "
            f"Examples: {bad_groups.head(10).to_dict()}"
        )
    if sorted(df["fold"].unique().tolist()) != list(range(1, N_SPLITS + 1)):
        raise RuntimeError(f"Expected folds 1..{N_SPLITS}, got {sorted(df['fold'].unique().tolist())}")


def fixed_grid_boxes(width: int, height: int) -> list[tuple[str, tuple[int, int, int, int]]]:
    boxes: list[tuple[str, tuple[int, int, int, int]]] = []

    crop_w = int(np.ceil(width / (CROP_COLS - (CROP_COLS - 1) * CROP_OVERLAP)))
    crop_h = int(np.ceil(height / (CROP_ROWS - (CROP_ROWS - 1) * CROP_OVERLAP)))
    step_x = (width - crop_w) / max(CROP_COLS - 1, 1)
    step_y = (height - crop_h) / max(CROP_ROWS - 1, 1)

    for row in range(CROP_ROWS):
        for col in range(CROP_COLS):
            left = int(round(col * step_x))
            top = int(round(row * step_y))
            if col == CROP_COLS - 1:
                left = width - crop_w
            if row == CROP_ROWS - 1:
                top = height - crop_h
            left = max(0, min(left, width - crop_w))
            top = max(0, min(top, height - crop_h))
            right = min(width, left + crop_w)
            bottom = min(height, top + crop_h)
            boxes.append((f"r{row}_c{col}", (left, top, right, bottom)))

    return boxes


def make_views(image: Image.Image) -> list[Image.Image]:
    rgb = image.convert("RGB")
    views = [rgb.copy()]
    for _, box in fixed_grid_boxes(*rgb.size):
        views.append(rgb.crop(box))
    if len(views) != len(VIEW_IDS):
        raise RuntimeError(f"Expected {len(VIEW_IDS)} views, got {len(views)}")
    return views


def cache_matches(config: dict[str, Any]) -> bool:
    if not CROP_EMBEDDINGS_NPZ.exists():
        return False
    try:
        with np.load(CROP_EMBEDDINGS_NPZ, allow_pickle=False) as data:
            if not {"image_ids", "view_ids", "embeddings", "cache_config_json"}.issubset(data.files):
                return False
            cached_config = json.loads(str(data["cache_config_json"].item()))
            if cached_config != config:
                return False
            embeddings = data["embeddings"]
            return embeddings.shape[0] == len(config["image_ids"]) and embeddings.shape[1] == len(VIEW_IDS)
    except Exception:
        return False


def load_crop_embeddings(config: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    with np.load(CROP_EMBEDDINGS_NPZ, allow_pickle=False) as data:
        embeddings = data["embeddings"].astype(np.float32)
        image_ids = data["image_ids"].astype(str).tolist()
    if image_ids != config["image_ids"]:
        raise RuntimeError("Cached crop embedding image_id order mismatch.")
    return embeddings, image_ids


def extract_or_load_crop_embeddings(df: pd.DataFrame, config: dict[str, Any]) -> tuple[np.ndarray, pd.DataFrame]:
    if cache_matches(config):
        print(f"Reusing crop embedding cache: {CROP_EMBEDDINGS_NPZ}")
        embeddings, _ = load_crop_embeddings(config)
        return embeddings, df

    print("Extracting CLIP embeddings for full images and crops...")
    embedder = ClipEmbedder()
    success_rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    batch_images: list[Image.Image] = []
    flat_embeddings: list[np.ndarray] = []

    def flush_batch() -> None:
        if not batch_images:
            return
        vectors = embedder.encode_images(batch_images)
        flat_embeddings.extend([vectors[index] for index in range(vectors.shape[0])])
        batch_images.clear()

    for _, row in df.iterrows():
        image_path = Path(str(row["full_image_path"]))
        try:
            with Image.open(image_path) as image:
                views = make_views(image)
        except Exception as exc:
            print(f"WARNING: failed to read image {row['image_id']}: {image_path} ({exc})")
            failures.append(
                {
                    "image_id": row["image_id"],
                    "image_path": row["image_path"],
                    "full_image_path": str(image_path),
                    "reason": str(exc),
                }
            )
            continue

        success_rows.append(row.to_dict())
        for view in views:
            batch_images.append(view)
            if len(batch_images) >= BATCH_SIZE:
                flush_batch()

    flush_batch()

    pd.DataFrame(failures, columns=["image_id", "image_path", "full_image_path", "reason"]).to_csv(
        IMAGE_READ_FAILURES_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    if not success_rows:
        raise RuntimeError("No images could be read successfully.")

    success_df = pd.DataFrame(success_rows).reset_index(drop=True)
    expected_vectors = len(success_df) * len(VIEW_IDS)
    if len(flat_embeddings) != expected_vectors:
        raise RuntimeError(f"Expected {expected_vectors} embeddings, got {len(flat_embeddings)}")

    flat = np.vstack(flat_embeddings).astype(np.float32)
    embeddings = flat.reshape(len(success_df), len(VIEW_IDS), flat.shape[1])

    cache_config = make_experiment_config(success_df)
    np.savez_compressed(
        CROP_EMBEDDINGS_NPZ,
        image_ids=success_df["image_id"].astype(str).to_numpy(),
        view_ids=np.array(VIEW_IDS, dtype=str),
        embeddings=embeddings,
        cache_config_json=np.array(json.dumps(cache_config, ensure_ascii=False, sort_keys=True), dtype=str),
    )

    return embeddings, success_df


def train_one_fold(
    fold: int,
    embeddings: np.ndarray,
    df: pd.DataFrame,
) -> tuple[FoldModel, pd.DataFrame]:
    train_mask = df["fold"].to_numpy(dtype=int) != fold
    test_mask = df["fold"].to_numpy(dtype=int) == fold
    train_indices = np.flatnonzero(train_mask)
    test_indices = np.flatnonzero(test_mask)
    y_train = df.loc[train_mask, "label_binary"].to_numpy(dtype=int)

    initial_scaler = StandardScaler()
    x_full_train = embeddings[train_indices, 0, :]
    x_full_train_scaled = initial_scaler.fit_transform(x_full_train)
    model = LinearSVC(class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE, max_iter=MAX_ITER)
    model.fit(x_full_train_scaled, y_train)
    scaler = initial_scaler

    previous_positive_selection: dict[str, str] | None = None
    selected_rows: list[dict[str, Any]] = []
    iterations_run = 0

    # MIL-inspired selection:
    # keep 图通常只有局部区域含有充电桩，不能把所有 crop 都标成正类；
    # 每张 keep 图只选择当前模型分数最高的一个视图作为正实例。
    # filter 图也只选最高分视图作为 hard negative，避免同一张图产生过多重复背景负样本。
    for iteration in range(1, MIL_MAX_ITERATIONS + 1):
        scores = model.decision_function(
            scaler.transform(embeddings[train_indices].reshape(len(train_indices) * len(VIEW_IDS), -1))
        ).reshape(len(train_indices), len(VIEW_IDS))

        selected_view_positions = scores.argmax(axis=1)
        positive_selection = {
            str(df.iloc[image_index]["image_id"]): VIEW_IDS[int(view_pos)]
            for image_index, view_pos in zip(train_indices, selected_view_positions)
            if int(df.iloc[image_index]["label_binary"]) == 1
        }

        for local_position, image_index in enumerate(train_indices):
            row = df.iloc[image_index]
            if int(row["label_binary"]) != 1:
                continue
            view_pos = int(selected_view_positions[local_position])
            selected_rows.append(
                {
                    "fold": fold,
                    "iteration": iteration,
                    "image_id": row["image_id"],
                    "point_name": row["point_name"],
                    "human_label": row["human_label"],
                    "selected_view_id": VIEW_IDS[view_pos],
                    "selected_score": float(scores[local_position, view_pos]),
                }
            )

        if previous_positive_selection is not None and positive_selection == previous_positive_selection:
            iterations_run = iteration
            break
        previous_positive_selection = positive_selection
        iterations_run = iteration

        selected_x = embeddings[train_indices, selected_view_positions, :]
        selected_y = y_train
        scaler = StandardScaler()
        selected_x_scaled = scaler.fit_transform(selected_x)
        model = LinearSVC(class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE, max_iter=MAX_ITER)
        model.fit(selected_x_scaled, selected_y)

    fold_model = FoldModel(
        fold=fold,
        scaler=scaler,
        model=model,
        selected_positive_rows=selected_rows,
        iterations_run=iterations_run,
    )

    # 测试阶段取 full+crop 的 max score：如果小目标只出现在局部 crop，中最高分视图应代表整图候选强度。
    test_scores = model.decision_function(
        scaler.transform(embeddings[test_indices].reshape(len(test_indices) * len(VIEW_IDS), -1))
    ).reshape(len(test_indices), len(VIEW_IDS))

    rows: list[dict[str, Any]] = []
    for local_position, image_index in enumerate(test_indices):
        row = df.iloc[image_index]
        score_values = test_scores[local_position]
        best_pos = int(score_values.argmax())
        final_score = float(score_values[best_pos])
        output = {
            "image_id": row["image_id"],
            "station_id": row["station_id"],
            "road_id": row["road_id"],
            "point_name": row["point_name"],
            "scene_type": row["scene_type"],
            "angle": row["angle"],
            "image_path": row["image_path"],
            "human_label": row["human_label"],
            "label_binary": int(row["label_binary"]),
            "fold": fold,
            "full_score": float(score_values[0]),
            "best_view_id": VIEW_IDS[best_pos],
            "best_view_score": final_score,
            "final_decision_score": final_score,
            "score_sigmoid": float(sigmoid(np.array([final_score]))[0]),
            "pred_default_threshold": POSITIVE_LABEL if final_score >= DEFAULT_THRESHOLD else NEGATIVE_LABEL,
        }
        for view_index, view_id in enumerate(VIEW_IDS[1:], start=1):
            output[f"crop_{view_id}_score"] = float(score_values[view_index])
        rows.append(output)

    return fold_model, pd.DataFrame(rows)


def compute_metric_row(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "keep_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "keep_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "keep_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks([0, 1], labels=[f"Pred {NEGATIVE_LABEL}", f"Pred {POSITIVE_LABEL}"])
    ax.set_yticks([0, 1], labels=[f"True {NEGATIVE_LABEL}", f"True {POSITIVE_LABEL}"])
    ax.set_title("Crop-MIL OOF Confusion Matrix")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(CONFUSION_MATRIX_PNG, dpi=160)
    plt.close(fig)


def save_pr_curve(y_true: np.ndarray, scores: np.ndarray) -> None:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ap = average_precision_score(y_true, scores)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(recall, precision, label=f"OOF AP={ap:.4f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Crop-MIL OOF Precision-Recall Curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.grid(True, linewidth=0.5, alpha=0.4)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(PR_CURVE_PNG, dpi=160)
    plt.close(fig)


def make_threshold_recall_table(y_true: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    thresholds = np.unique(np.r_[scores, DEFAULT_THRESHOLD])
    thresholds = np.sort(thresholds)[::-1]

    for target_recall in TARGET_RECALLS:
        selected: dict[str, Any] | None = None
        for threshold in thresholds:
            y_pred = (scores >= threshold).astype(int)
            actual_recall = float(recall_score(y_true, y_pred, zero_division=0))
            if actual_recall >= target_recall:
                tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
                selected = {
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
                    "note": "selected highest final_decision_score threshold satisfying target recall",
                }
                break
        if selected is None:
            selected = {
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


def make_score_bins(oof: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    edges = np.array(SCORE_BIN_EDGES, dtype=float)
    for index in range(len(edges) - 1):
        left = float(edges[index])
        right = float(edges[index + 1])
        if index == len(edges) - 2:
            mask = oof["score_sigmoid"].between(left, right, inclusive="both")
            score_bin = f"[{left:.1f},{right:.1f}]"
        else:
            mask = (oof["score_sigmoid"] >= left) & (oof["score_sigmoid"] < right)
            score_bin = f"[{left:.1f},{right:.1f})"
        bucket = oof.loc[mask]
        sample_count = len(bucket)
        true_keep_count = int(bucket["label_binary"].sum()) if sample_count else 0
        true_filter_count = sample_count - true_keep_count
        rows.append(
            {
                "score_bin": score_bin,
                "sample_count": sample_count,
                "true_keep_count": true_keep_count,
                "true_filter_count": true_filter_count,
                "keep_ratio": true_keep_count / sample_count if sample_count else np.nan,
                "mean_decision_score": float(bucket["final_decision_score"].mean()) if sample_count else np.nan,
            }
        )
    return pd.DataFrame(rows)


def make_best_view_distribution(oof: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for view_id, group in oof.groupby("best_view_id", sort=False):
        sample_count = len(group)
        keep_count = int(group["label_binary"].sum())
        filter_count = sample_count - keep_count
        rows.append(
            {
                "best_view_id": view_id,
                "sample_count": sample_count,
                "keep_count": keep_count,
                "filter_count": filter_count,
                "keep_ratio": keep_count / sample_count if sample_count else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values(["best_view_id"]).reset_index(drop=True)


def make_error_analysis(oof: pd.DataFrame) -> pd.DataFrame:
    mask = (oof["human_label"] == POSITIVE_LABEL) & (
        (oof["final_decision_score"] < DEFAULT_THRESHOLD)
        | (oof["score_sigmoid"] < LOW_SCORE_SIGMOID_THRESHOLD)
    )
    columns = [
        "image_id",
        "image_path",
        "point_name",
        "angle",
        "scene_type",
        "full_score",
        "best_view_id",
        "best_view_score",
        "final_decision_score",
        "score_sigmoid",
        "pred_default_threshold",
    ]
    return oof.loc[mask, columns].sort_values("final_decision_score").reset_index(drop=True)


def load_baseline_metrics(oof_crop: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    baseline_oof_path = BASELINE_OUTPUT_DIR / "cv_oof_predictions.csv"
    crop_y = oof_crop["label_binary"].to_numpy(dtype=int)
    crop_scores = oof_crop["final_decision_score"].to_numpy(dtype=float)
    crop_pred = (crop_scores >= DEFAULT_THRESHOLD).astype(int)
    crop_metrics = compute_metric_row(crop_y, crop_pred, crop_scores)

    rows: list[dict[str, Any]] = []
    comparison_counts = {
        "baseline_missed_keep_crop_correct": np.nan,
        "baseline_correct_filter_crop_false_keep": np.nan,
    }

    if baseline_oof_path.exists():
        baseline = pd.read_csv(baseline_oof_path, encoding="utf-8-sig")
        required = {"image_id", "true_label", "predicted_label", "decision_score"}
        if required.issubset(baseline.columns):
            baseline = baseline.copy()
            baseline["true_label"] = baseline["true_label"].astype(int)
            baseline_scores = baseline["decision_score"].astype(float).to_numpy()
            baseline_pred = baseline["predicted_label"].astype(str).eq(POSITIVE_LABEL).astype(int).to_numpy()
            baseline_metrics = compute_metric_row(
                baseline["true_label"].to_numpy(dtype=int),
                baseline_pred,
                baseline_scores,
            )
            rows.append(
                {
                    "method": "baseline_full_image_linear_svc",
                    "cv_group": "point_name",
                    "cv_folds": N_SPLITS,
                    "keep_precision_default_threshold": baseline_metrics["keep_precision"],
                    "keep_recall_default_threshold": baseline_metrics["keep_recall"],
                    "keep_f1_default_threshold": baseline_metrics["keep_f1"],
                    "average_precision": baseline_metrics["average_precision"],
                    "tp": baseline_metrics["tp"],
                    "fp": baseline_metrics["fp"],
                    "fn": baseline_metrics["fn"],
                    "tn": baseline_metrics["tn"],
                    "notes": f"read from {baseline_oof_path}",
                }
            )

            crop_small = oof_crop[["image_id", "label_binary", "pred_default_threshold"]].copy()
            merged = baseline.merge(crop_small, on="image_id", how="inner", suffixes=("_baseline", "_crop"))
            baseline_missed = (merged["true_label"].astype(int) == 1) & (
                merged["predicted_label"].astype(str) != POSITIVE_LABEL
            )
            crop_correct = merged["pred_default_threshold"].astype(str).eq(POSITIVE_LABEL)
            baseline_correct_filter = (merged["true_label"].astype(int) == 0) & (
                merged["predicted_label"].astype(str) == NEGATIVE_LABEL
            )
            crop_false_keep = merged["pred_default_threshold"].astype(str).eq(POSITIVE_LABEL)
            comparison_counts = {
                "baseline_missed_keep_crop_correct": int((baseline_missed & crop_correct).sum()),
                "baseline_correct_filter_crop_false_keep": int((baseline_correct_filter & crop_false_keep).sum()),
            }
        else:
            rows.append(
                {
                    "method": "baseline_full_image_linear_svc",
                    "cv_group": "point_name",
                    "cv_folds": N_SPLITS,
                    "keep_precision_default_threshold": np.nan,
                    "keep_recall_default_threshold": np.nan,
                    "keep_f1_default_threshold": np.nan,
                    "average_precision": np.nan,
                    "tp": np.nan,
                    "fp": np.nan,
                    "fn": np.nan,
                    "tn": np.nan,
                    "notes": "baseline file exists but required fields differ; map manually from existing outputs",
                }
            )
    else:
        rows.append(
            {
                "method": "baseline_full_image_linear_svc",
                "cv_group": "point_name",
                "cv_folds": N_SPLITS,
                "keep_precision_default_threshold": np.nan,
                "keep_recall_default_threshold": np.nan,
                "keep_f1_default_threshold": np.nan,
                "average_precision": np.nan,
                "tp": np.nan,
                "fp": np.nan,
                "fn": np.nan,
                "tn": np.nan,
                "notes": "baseline metrics need manual lookup from existing outputs",
            }
        )

    rows.append(
        {
            "method": "crop_mil_linear_svc",
            "cv_group": "point_name",
            "cv_folds": N_SPLITS,
            "keep_precision_default_threshold": crop_metrics["keep_precision"],
            "keep_recall_default_threshold": crop_metrics["keep_recall"],
            "keep_f1_default_threshold": crop_metrics["keep_f1"],
            "average_precision": crop_metrics["average_precision"],
            "tp": crop_metrics["tp"],
            "fp": crop_metrics["fp"],
            "fn": crop_metrics["fn"],
            "tn": crop_metrics["tn"],
            "notes": "full + 3x2 crops, MIL-inspired one selected instance per image, test score=max view score",
        }
    )

    return pd.DataFrame(rows), comparison_counts


def write_run_info(fold_source: str, metrics: dict[str, Any]) -> None:
    lines = [
        f"run_time={datetime.now().isoformat(timespec='seconds')}",
        f"python={sys.version.replace(chr(10), ' ')}",
        f"platform={platform.platform()}",
        f"torch={torch.__version__}",
        f"numpy={np.__version__}",
        f"pandas={pd.__version__}",
        f"sklearn={package_version('scikit-learn')}",
        f"matplotlib={package_version('matplotlib')}",
        f"pillow={package_version('Pillow')}",
        f"transformers={package_version('transformers')}",
        f"fold_source={fold_source}",
        f"metrics={json.dumps(metrics, ensure_ascii=False, sort_keys=True)}",
    ]
    RUN_INFO_TXT.write_text("\n".join(lines), encoding="utf-8")


def run_experiment() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = read_annotation()
    df, fold_source = assign_folds(df)
    embedding_cache_config = make_experiment_config(df)
    experiment_config = dict(embedding_cache_config)
    experiment_config["fold_source"] = fold_source
    EXPERIMENT_CONFIG_JSON.write_text(
        json.dumps(experiment_config, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print("Crop-MIL SVM experiment")
    print(f"- valid samples: {len(df)}")
    print(f"- keep: {int(df['label_binary'].sum())}")
    print(f"- filter: {int((df['label_binary'] == 0).sum())}")
    print(f"- point_name groups: {df['point_name'].nunique()}")
    print(f"- fold source: {fold_source}")
    print(f"- crop config: {CROP_COLS}x{CROP_ROWS}, overlap={CROP_OVERLAP}, views={VIEW_IDS}")

    for fold in range(1, N_SPLITS + 1):
        train = df[df["fold"] != fold]
        test = df[df["fold"] == fold]
        print(
            f"Fold {fold}: train={len(train)} "
            f"(keep={int(train['label_binary'].sum())}, filter={int((train['label_binary'] == 0).sum())}), "
            f"test={len(test)} "
            f"(keep={int(test['label_binary'].sum())}, filter={int((test['label_binary'] == 0).sum())})"
        )

    embeddings, df = extract_or_load_crop_embeddings(df, embedding_cache_config)
    if len(df) != embeddings.shape[0]:
        embedding_cache_config = make_experiment_config(df)
        experiment_config = dict(embedding_cache_config)
        experiment_config["fold_source"] = fold_source
        EXPERIMENT_CONFIG_JSON.write_text(
            json.dumps(experiment_config, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    all_oof: list[pd.DataFrame] = []
    all_selected_rows: list[dict[str, Any]] = []
    for fold in range(1, N_SPLITS + 1):
        fold_model, fold_oof = train_one_fold(fold, embeddings, df)
        all_oof.append(fold_oof)
        all_selected_rows.extend(fold_model.selected_positive_rows)
        print(f"Fold {fold}: MIL iterations run={fold_model.iterations_run}")

    oof = pd.concat(all_oof, ignore_index=True).sort_values(["fold", "image_id"]).reset_index(drop=True)
    oof_columns = [
        "image_id",
        "station_id",
        "road_id",
        "point_name",
        "scene_type",
        "angle",
        "image_path",
        "human_label",
        "label_binary",
        "fold",
        "full_score",
        "crop_r0_c0_score",
        "crop_r0_c1_score",
        "crop_r0_c2_score",
        "crop_r1_c0_score",
        "crop_r1_c1_score",
        "crop_r1_c2_score",
        "best_view_id",
        "best_view_score",
        "final_decision_score",
        "score_sigmoid",
        "pred_default_threshold",
    ]
    oof = oof[oof_columns]
    selected_positive = pd.DataFrame(
        all_selected_rows,
        columns=["fold", "iteration", "image_id", "point_name", "human_label", "selected_view_id", "selected_score"],
    )

    y_true = oof["label_binary"].to_numpy(dtype=int)
    scores = oof["final_decision_score"].to_numpy(dtype=float)
    y_pred = (scores >= DEFAULT_THRESHOLD).astype(int)
    metrics = compute_metric_row(y_true, y_pred, scores)

    threshold_table = make_threshold_recall_table(y_true, scores)
    score_bins = make_score_bins(oof)
    best_view_distribution = make_best_view_distribution(oof)
    error_analysis = make_error_analysis(oof)
    baseline_comparison, comparison_counts = load_baseline_metrics(oof)

    oof.to_csv(OOF_PREDICTIONS_CSV, index=False, encoding="utf-8-sig")
    pd.DataFrame([metrics]).to_csv(METRICS_IMAGE_LEVEL_CSV, index=False, encoding="utf-8-sig")
    threshold_table.to_csv(THRESHOLD_RECALL_TABLE_CSV, index=False, encoding="utf-8-sig")
    score_bins.to_csv(SCORE_BINS_ANALYSIS_CSV, index=False, encoding="utf-8-sig")
    best_view_distribution.to_csv(BEST_VIEW_DISTRIBUTION_CSV, index=False, encoding="utf-8-sig")
    selected_positive.to_csv(SELECTED_POSITIVE_CROPS_CSV, index=False, encoding="utf-8-sig")
    error_analysis.to_csv(ERROR_ANALYSIS_LOW_SCORE_KEEP_CSV, index=False, encoding="utf-8-sig")
    baseline_comparison.to_csv(BASELINE_COMPARISON_CSV, index=False, encoding="utf-8-sig")
    save_confusion_matrix(y_true, y_pred)
    save_pr_curve(y_true, scores)
    write_run_info(fold_source, metrics)

    print("\nCrop-MIL image-level OOF metrics")
    print(
        f"- Precision={metrics['keep_precision']:.4f}, Recall={metrics['keep_recall']:.4f}, "
        f"F1={metrics['keep_f1']:.4f}, AP/PR-AUC={metrics['average_precision']:.4f}"
    )
    print(f"- TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}, TP={metrics['tp']}")

    baseline_row = baseline_comparison[baseline_comparison["method"] == "baseline_full_image_linear_svc"].iloc[0]
    print("\nBaseline comparison")
    print(
        f"- baseline recall={baseline_row['keep_recall_default_threshold']}, "
        f"AP={baseline_row['average_precision']}, FN={baseline_row['fn']}"
    )
    print(
        f"- crop-MIL recall={metrics['keep_recall']:.4f}, "
        f"AP={metrics['average_precision']:.4f}, FN={metrics['fn']}"
    )
    print(
        "- baseline missed keep -> crop-MIL correct keep: "
        f"{comparison_counts['baseline_missed_keep_crop_correct']}"
    )
    print(
        "- baseline correct filter -> crop-MIL false keep: "
        f"{comparison_counts['baseline_correct_filter_crop_false_keep']}"
    )

    print("\nOutputs")
    print(f"- all results: {OUTPUT_DIR}")
    print(f"- main OOF predictions: {OOF_PREDICTIONS_CSV}")
    print(f"- best file for manual review: {ERROR_ANALYSIS_LOW_SCORE_KEEP_CSV}")
    print(f"- baseline comparison: {BASELINE_COMPARISON_CSV}")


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
