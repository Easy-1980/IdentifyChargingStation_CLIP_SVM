import csv
import os
import platform
import sys
from datetime import datetime
from importlib import metadata as importlib_metadata
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image


# =========================
# 配置区：只需要改这里
# =========================
# 当前仓库根目录没有 annotation.csv；实际检测到的标注文件在
# D:\SelfProject\IdentifyChargingStation\newGetImages\pano_tiles_output\annotation.csv。
# 如果你以后把 annotation.csv 和 annotation 图片目录移到仓库根目录，
# 把 PROJECT_ROOT 改成 r"D:\SelfProject\IdentifyChargingStation" 即可。
PROJECT_ROOT = r"D:\SelfProject\IdentifyChargingStation\newGetImages\pano_tiles_output"
ANNOTATION_CSV = os.path.join(PROJECT_ROOT, "annotation.csv")
# 新增 GanZhou hard negative 后的独立输出目录；不覆盖原 baseline 的 outputs/。
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs_ganzhou_hard_negative")

# CLIP 模型配置
# 默认复用本项目 CLIP/run_clip_filter.py 里的 HuggingFace transformers 加载方式。
# 不会自动下载模型：LOCAL_FILES_ONLY=True 要求模型已经在本机 HuggingFace 缓存中。
CLIP_BACKEND = "transformers"  # 可选："transformers" 或 "open_clip"
HF_MODEL_NAME = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
LOCAL_FILES_ONLY = True
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 如果使用 open_clip 后端，为避免误触发下载，默认只允许 PRETRAINED 指向本地权重文件。
# 如确实确认 open_clip 已有缓存并愿意交给 open_clip 自行解析，可改为 True。
OPEN_CLIP_ALLOW_NONLOCAL_PRETRAINED = False

EMBEDDING_NPZ = os.path.join(OUTPUT_DIR, "clip_embeddings.npz")
METADATA_CSV = os.path.join(OUTPUT_DIR, "embedding_metadata.csv")
FAILURES_CSV = os.path.join(OUTPUT_DIR, "embedding_failures.csv")
RUN_INFO_TXT = os.path.join(OUTPUT_DIR, "run_info_embedding.txt")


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
ALLOWED_LABELS = {"keep", "filter", "invalid", "positive", "suspected", "negative"}
REQUIRED_METADATA_COLUMNS = [
    "image_id",
    "image_path",
    "human_label",
    "point_name",
    "station_id",
    "road_id",
    "angle",
    "source",
    "image_valid",
]
METADATA_COLUMNS = [
    "image_id",
    "image_path",
    "human_label",
    "point_name",
    "station_id",
    "road_id",
    "angle",
    "scene_type",
    "source",
    "image_valid",
]


class ClipEmbedder:
    def __init__(self) -> None:
        self.backend = CLIP_BACKEND.lower().strip()
        self.model: Any = None
        self.processor: Any = None
        self.preprocess: Any = None
        self._load_model()

    def _load_model(self) -> None:
        if self.backend == "transformers":
            self._load_transformers_model()
            return
        if self.backend == "open_clip":
            self._load_open_clip_model()
            return
        raise ValueError('CLIP_BACKEND must be "transformers" or "open_clip".')

    def _load_transformers_model(self) -> None:
        try:
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise RuntimeError(
                "transformers is not installed. Install project requirements or switch CLIP_BACKEND."
            ) from exc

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
                "Failed to load CLIP with transformers. Because LOCAL_FILES_ONLY=True, "
                f"the model must already exist in the local HuggingFace cache: {HF_MODEL_NAME}. "
                "Check HF_MODEL_NAME or set it to a local model directory."
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"Failed to load CLIP model with transformers: {exc}") from exc

        self.model.eval()

    def _load_open_clip_model(self) -> None:
        try:
            import open_clip
        except ImportError as exc:
            raise RuntimeError(
                "open_clip is not installed. The current project appears to use transformers; "
                'set CLIP_BACKEND="transformers" or install open_clip_torch.'
            ) from exc

        pretrained_is_local = os.path.exists(PRETRAINED)
        if not pretrained_is_local and not OPEN_CLIP_ALLOW_NONLOCAL_PRETRAINED:
            raise RuntimeError(
                "open_clip may download weights when PRETRAINED is a named preset. "
                "To keep this script strictly offline, set PRETRAINED to a local checkpoint path, "
                "or use CLIP_BACKEND='transformers' with LOCAL_FILES_ONLY=True."
            )

        try:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                MODEL_NAME,
                pretrained=PRETRAINED,
                device=DEVICE,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load CLIP with open_clip. Check MODEL_NAME, PRETRAINED, "
                "and whether the requested weights are available locally."
            ) from exc

        self.model.eval()

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        with torch.no_grad():
            if self.backend == "transformers":
                inputs = self.processor(images=images, return_tensors="pt").to(DEVICE)
                features = self.model.get_image_features(**inputs)
            else:
                tensors = torch.stack([self.preprocess(image) for image in images]).to(DEVICE)
                features = self.model.encode_image(tensors)

            features = extract_feature_tensor(features)
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            return features.detach().cpu().numpy().astype(np.float32)


def extract_feature_tensor(features: Any) -> torch.Tensor:
    """Handle CLIP output differences across transformers/open_clip versions."""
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

    raise TypeError(
        "CLIP image encoder returned an unsupported output type: "
        f"{type(features).__name__}. Expected a Tensor or an object with image_embeds/pooler_output."
    )


def package_version(package_name: str) -> str:
    try:
        return importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError:
        return "not installed"


def read_annotation() -> pd.DataFrame:
    if not os.path.exists(ANNOTATION_CSV):
        raise FileNotFoundError(
            f"annotation.csv not found: {ANNOTATION_CSV}\n"
            "Update PROJECT_ROOT or ANNOTATION_CSV in the configuration section."
        )

    df = pd.read_csv(ANNOTATION_CSV, encoding="utf-8-sig")
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"annotation.csv is missing required columns: {missing}")

    if df["image_id"].isna().any():
        raise ValueError("annotation.csv contains empty image_id values.")
    if df["image_id"].duplicated().any():
        duplicates = df.loc[df["image_id"].duplicated(), "image_id"].head(10).tolist()
        raise ValueError(f"annotation.csv contains duplicated image_id values, examples: {duplicates}")

    labels = set(df["human_label"].dropna().astype(str).str.strip())
    unexpected = sorted(labels - ALLOWED_LABELS)
    if unexpected:
        raise ValueError(f"annotation.csv contains unexpected human_label values: {unexpected}")
    if df["human_label"].isna().any():
        raise ValueError("annotation.csv contains empty human_label values.")

    df = df.copy()
    for column in REQUIRED_COLUMNS:
        df[column] = df[column].astype(str).str.strip()
    return df


def print_annotation_check(df: pd.DataFrame) -> None:
    point_sizes = df.groupby("point_name").size()
    image_paths = df["image_path"].astype(str)
    absolute_paths = sum(os.path.isabs(path) for path in image_paths)

    print("annotation.csv check")
    print(f"- CSV rows: {len(df)}")
    print(f"- Columns: {list(df.columns)}")
    print(f"- human_label counts: {df['human_label'].value_counts(dropna=False).to_dict()}")
    print(f"- point_name count: {df['point_name'].nunique()}")
    print(f"- Every point_name has 4 images: {bool((point_sizes == 4).all())}")
    print(f"- point_name size counts: {point_sizes.value_counts().sort_index().to_dict()}")
    print(f"- image_path relative paths: {len(image_paths) - absolute_paths}/{len(image_paths)}")


def load_existing_embeddings() -> tuple[dict[str, np.ndarray], dict[str, dict[str, str]]]:
    if not os.path.exists(EMBEDDING_NPZ):
        if os.path.exists(METADATA_CSV):
            raise RuntimeError(
                f"{METADATA_CSV} exists but {EMBEDDING_NPZ} is missing. "
                "Remove the stale metadata file or restore the npz file."
            )
        return {}, {}

    if not os.path.exists(METADATA_CSV):
        raise RuntimeError(
            f"{EMBEDDING_NPZ} exists but {METADATA_CSV} is missing. "
            "Both files are required for a safe resume."
        )

    try:
        with np.load(EMBEDDING_NPZ, allow_pickle=False) as data:
            if "image_ids" not in data or "embeddings" not in data:
                raise RuntimeError("npz must contain 'image_ids' and 'embeddings'.")
            image_ids = data["image_ids"].astype(str)
            embeddings = data["embeddings"].astype(np.float32)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to read existing embedding file: {EMBEDDING_NPZ}. "
            "The file may be corrupted; move it aside if you want to rebuild."
        ) from exc

    metadata_df = pd.read_csv(METADATA_CSV, encoding="utf-8-sig").fillna("")
    missing = [column for column in REQUIRED_METADATA_COLUMNS if column not in metadata_df.columns]
    if missing:
        raise RuntimeError(f"Existing metadata is missing required columns: {missing}")
    for column in METADATA_COLUMNS:
        if column not in metadata_df.columns:
            metadata_df[column] = ""
    if len(metadata_df) != len(image_ids) or len(image_ids) != len(embeddings):
        raise RuntimeError(
            "Existing embeddings and metadata row counts do not match: "
            f"npz image_ids={len(image_ids)}, embeddings={len(embeddings)}, metadata={len(metadata_df)}"
        )
    if metadata_df["image_id"].astype(str).tolist() != image_ids.tolist():
        raise RuntimeError("Existing npz image_ids and metadata image_id order do not match.")
    if len(set(image_ids.tolist())) != len(image_ids):
        raise RuntimeError("Existing embedding file contains duplicated image_ids.")

    embedding_map = {image_id: embeddings[index] for index, image_id in enumerate(image_ids)}
    metadata_map = {
        str(row["image_id"]): {column: str(row.get(column, "")) for column in METADATA_COLUMNS}
        for _, row in metadata_df.iterrows()
    }
    return embedding_map, metadata_map


def row_to_metadata(row: pd.Series) -> dict[str, str]:
    return {column: str(row.get(column, "")) for column in METADATA_COLUMNS}


def load_image(full_image_path: str) -> Image.Image:
    with Image.open(full_image_path) as image:
        return image.convert("RGB")


def write_failures(failures: list[dict[str, str]]) -> None:
    with open(FAILURES_CSV, "w", encoding="utf-8-sig", newline="") as file:
        fieldnames = ["image_id", "image_path", "full_image_path", "reason"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(failures)


def save_embeddings(embedding_map: dict[str, np.ndarray], metadata_map: dict[str, dict[str, str]]) -> None:
    image_ids = list(metadata_map.keys())
    if set(image_ids) != set(embedding_map.keys()):
        missing_embeddings = sorted(set(image_ids) - set(embedding_map.keys()))[:10]
        missing_metadata = sorted(set(embedding_map.keys()) - set(image_ids))[:10]
        raise RuntimeError(
            "Cannot save because embedding IDs and metadata IDs differ. "
            f"Missing embeddings examples: {missing_embeddings}; "
            f"missing metadata examples: {missing_metadata}"
        )

    embeddings = np.vstack([embedding_map[image_id] for image_id in image_ids]).astype(np.float32)
    np.savez_compressed(
        EMBEDDING_NPZ,
        image_ids=np.array(image_ids, dtype=str),
        embeddings=embeddings,
    )
    pd.DataFrame([metadata_map[image_id] for image_id in image_ids], columns=METADATA_COLUMNS).to_csv(
        METADATA_CSV,
        index=False,
        encoding="utf-8-sig",
    )


def write_run_info(
    df: pd.DataFrame,
    embedding_count: int,
    new_count: int,
    skipped_count: int,
    failure_count: int,
    embedding_dim: int | None,
) -> None:
    lines = [
        f"run_time={datetime.now().isoformat(timespec='seconds')}",
        f"python={sys.version.replace(os.linesep, ' ')}",
        f"platform={platform.platform()}",
        f"torch={torch.__version__}",
        f"pandas={pd.__version__}",
        f"numpy={np.__version__}",
        f"pillow={package_version('Pillow')}",
        f"transformers={package_version('transformers')}",
        f"open_clip_torch={package_version('open_clip_torch')}",
        f"clip_backend={CLIP_BACKEND}",
        f"hf_model_name={HF_MODEL_NAME}",
        f"model_name={MODEL_NAME}",
        f"pretrained={PRETRAINED}",
        f"local_files_only={LOCAL_FILES_ONLY}",
        f"device={DEVICE}",
        f"batch_size={BATCH_SIZE}",
        f"project_root={PROJECT_ROOT}",
        f"annotation_csv={ANNOTATION_CSV}",
        f"annotation_rows={len(df)}",
        f"embedding_count={embedding_count}",
        f"new_embeddings_this_run={new_count}",
        f"skipped_cached_this_run={skipped_count}",
        f"failures_this_run={failure_count}",
        f"embedding_dim={embedding_dim}",
        "",
        "Note: this script extracts image embeddings only. It does not use text prompts.",
    ]
    with open(RUN_INFO_TXT, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def extract_embeddings() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = read_annotation()
    print_annotation_check(df)

    embedding_map, metadata_map = load_existing_embeddings()
    existing_ids = set(embedding_map.keys())
    annotation_by_id = {str(row["image_id"]): row for _, row in df.iterrows()}

    # Keep old embeddings, but refresh metadata for IDs still present in the current annotation.csv.
    for image_id in list(metadata_map.keys()):
        if image_id in annotation_by_id:
            metadata_map[image_id] = row_to_metadata(annotation_by_id[image_id])

    pending_rows = [row for _, row in df.iterrows() if str(row["image_id"]) not in existing_ids]
    skipped_count = len(df) - len(pending_rows)
    failures: list[dict[str, str]] = []
    new_count = 0

    embedder = ClipEmbedder() if pending_rows else None

    batch_images: list[Image.Image] = []
    batch_rows: list[pd.Series] = []

    def flush_batch() -> None:
        nonlocal new_count
        if not batch_images:
            return
        assert embedder is not None
        vectors = embedder.encode_images(batch_images)
        for row, vector in zip(batch_rows, vectors):
            image_id = str(row["image_id"])
            embedding_map[image_id] = vector
            metadata_map[image_id] = row_to_metadata(row)
            new_count += 1
        batch_images.clear()
        batch_rows.clear()

    for row in pending_rows:
        image_id = str(row["image_id"])
        full_image_path = os.path.normpath(os.path.join(PROJECT_ROOT, str(row["image_path"])))

        if not os.path.exists(full_image_path):
            reason = "image file does not exist"
            print(f"WARNING: {image_id}: {reason}: {full_image_path}")
            failures.append(
                {
                    "image_id": image_id,
                    "image_path": str(row["image_path"]),
                    "full_image_path": full_image_path,
                    "reason": reason,
                }
            )
            continue

        try:
            image = load_image(full_image_path)
        except Exception as exc:
            reason = f"failed to read image: {exc}"
            print(f"WARNING: {image_id}: {reason}: {full_image_path}")
            failures.append(
                {
                    "image_id": image_id,
                    "image_path": str(row["image_path"]),
                    "full_image_path": full_image_path,
                    "reason": reason,
                }
            )
            continue

        batch_images.append(image)
        batch_rows.append(row)
        if len(batch_images) >= BATCH_SIZE:
            flush_batch()

    flush_batch()
    write_failures(failures)

    if embedding_map:
        save_embeddings(embedding_map, metadata_map)

    embedding_dim = None
    if embedding_map:
        first_vector = next(iter(embedding_map.values()))
        embedding_dim = int(first_vector.shape[0])

    successful_metadata = pd.DataFrame(metadata_map.values())
    label_counts = (
        successful_metadata["human_label"].value_counts(dropna=False).to_dict()
        if not successful_metadata.empty
        else {}
    )

    print("\nEmbedding extraction finished")
    print(f"- annotation.csv rows: {len(df)}")
    print(f"- images with embeddings: {len(embedding_map)}")
    print(f"- new embeddings this run: {new_count}")
    print(f"- skipped cached images this run: {skipped_count}")
    print(f"- failed images this run: {len(failures)}")
    print(f"- embedding dimension: {embedding_dim}")
    print(f"- successful embeddings by human_label: {label_counts}")
    print(f"- outputs: {OUTPUT_DIR}")

    write_run_info(
        df=df,
        embedding_count=len(embedding_map),
        new_count=new_count,
        skipped_count=skipped_count,
        failure_count=len(failures),
        embedding_dim=embedding_dim,
    )


def main() -> None:
    try:
        extract_embeddings()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
