import os
import csv
import math
import re
import time
from io import BytesIO
from typing import Dict, Tuple, Optional

import requests
from PIL import Image

OUT_DIR = r"D:\SelfProject\IdentifyChargingStation\newGetImages\pano_tiles_output"
MANIFEST_PATH = os.path.join(OUT_DIR, "manifest.csv")

MAX_ROW = 4
MAX_COL = 8

SLEEP_SECONDS = 0.08

DEBUG = True

PERSPECTIVE_HEADINGS = [0, 90, 180, 270]
PERSPECTIVE_WIDTH = 1024
PERSPECTIVE_HEIGHT = 768
PERSPECTIVE_FOV_DEGREES = 90
PERSPECTIVE_PITCH_DEGREES = 0

PERSPECTIVE_YAW_OFFSET_DEGREES = 0



def extract_sid(url: str) -> str:
    """从 URL 中提取 sid。"""
    match = re.search(r"[?&]sid=([^&]+)", url)
    if not match:
        raise ValueError("URL 中没有找到 sid 参数")
    return match.group(1)


def extract_pos(url: str) -> Optional[str]:
    """从 URL 中提取 pos。"""
    match = re.search(r"[?&]pos=([^&]+)", url)
    if not match:
        return None
    return match.group(1)


def replace_pos(url: str, pos: str) -> str:
    if "pos=" not in url:
        raise ValueError("URL 中没有 pos 参数")
    return re.sub(r"pos=[^&]+", f"pos={pos}", url)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def safe_path_component(value: str) -> str:
    """
    清理 station_id / point_name，避免意外的路径分隔符进入文件路径。
    """
    value = value.strip()
    value = re.sub(r'[<>:"/\\|?*]+', "_", value)
    value = re.sub(r"\s+", "_", value)
    return value


def is_probably_image(content: bytes) -> bool:
    if len(content) < 12:
        return False

    if content[:2] == b"\xff\xd8":
        return True

    if content[:8] == b"\x89PNG\r\n\x1a\n":
        return True

    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return True

    return False


def safe_get_image(url: str, timeout: int = 12, debug: bool = False) -> Optional[Image.Image]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Referer": "https://map.baidu.com/",
        "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
        "Connection": "keep-alive",
    }

    try:
        response = requests.get(url, headers=headers, timeout=timeout)

        content_type = response.headers.get("Content-Type", "")
        content_length = len(response.content)
        first_bytes = response.content[:20]

        if debug:
            print("URL:", url)
            print("status:", response.status_code)
            print("content-type:", content_type)
            print("content-length:", content_length)
            print("first-bytes:", first_bytes)
            print("-" * 80)

        if response.status_code != 200:
            return None

        if not response.content:
            return None

        if not is_probably_image(response.content):
            return None

        try:
            image = Image.open(BytesIO(response.content)).convert("RGB")
            return image
        except Exception as e:
            if debug:
                print("PIL 打开图片失败:", e)
            return None

    except requests.RequestException as e:
        if debug:
            print("请求异常:", e)
        return None


def test_original_url(base_url: str, out_dir: str, point_name: str) -> bool:
    """
    先测试你复制来的原始 URL 是否能下载。
    如果这个都不行，就不要继续枚举。
    """
    ensure_dir(out_dir)

    sid = extract_sid(base_url)
    original_pos = extract_pos(base_url)

    print("=" * 80)
    print("测试原始 URL")
    print("sid:", sid)
    print("原始 pos:", original_pos)
    print("=" * 80)

    image = safe_get_image(base_url, debug=True)

    if image is None:
        print("原始 URL 下载失败。")
        print("优先检查：")
        print("1. BASE_URL 是否复制完整，尤其是 auth 和 seckey")
        print("2. URL 在浏览器新标签页里是否能直接打开图片")
        print("3. Network 里这个请求是否已经过期")
        return False

    save_path = os.path.join(out_dir, f"{point_name}_original_pos_{original_pos}.jpg")
    image.save(save_path, quality=95)

    print("原始 URL 下载成功:", image.size)
    print("已保存:", save_path)
    return True


def crawl_tiles(
    base_url: str,
    out_dir: str,
    point_name: str,
    max_row: int = 8,
    max_col: int = 16,
    sleep_seconds: float = 0.1,
    debug_each: bool = False,
) -> Tuple[str, Dict[Tuple[int, int], Image.Image]]:
    ensure_dir(out_dir)

    sid = extract_sid(base_url)
    print("=" * 80)
    print("开始枚举瓦片")
    print("sid =", sid)
    print(f"扫描范围: row=0~{max_row - 1}, col=0~{max_col - 1}")
    print("=" * 80)

    tiles: Dict[Tuple[int, int], Image.Image] = {}

    for row in range(max_row):
        for col in range(max_col):
            pos = f"{row}_{col}"
            url = replace_pos(base_url, pos)

            image = safe_get_image(url, debug=debug_each)

            if image is None:
                if DEBUG:
                    print(f"无效瓦片: pos={pos}")
                continue

            tiles[(row, col)] = image

            tile_path = os.path.join(out_dir, f"{point_name}_tile_r{row:02d}_c{col:02d}.jpg")
            image.save(tile_path, quality=95)

            print(f"下载成功: pos={pos}, size={image.size}, path={tile_path}")

            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

    print("=" * 80)
    print(f"枚举完成，有效瓦片数量: {len(tiles)}")
    print("=" * 80)

    return sid, tiles


def stitch_tiles(
    point_name: str,
    tiles: Dict[Tuple[int, int], Image.Image],
    out_dir: str,
) -> Optional[str]:
    if not tiles:
        print("没有可拼接的瓦片")
        return None

    rows = [row for row, _ in tiles.keys()]
    cols = [col for _, col in tiles.keys()]

    min_row, max_row = min(rows), max(rows)
    min_col, max_col = min(cols), max(cols)

    tile_w, tile_h = next(iter(tiles.values())).size

    pano_w = (max_col - min_col + 1) * tile_w
    pano_h = (max_row - min_row + 1) * tile_h

    print("=" * 80)
    print("开始拼接")
    print(f"row 范围: {min_row} ~ {max_row}")
    print(f"col 范围: {min_col} ~ {max_col}")
    print(f"单瓦片尺寸: {tile_w} x {tile_h}")
    print(f"拼接后尺寸: {pano_w} x {pano_h}")
    print("=" * 80)

    pano = Image.new("RGB", (pano_w, pano_h), (0, 0, 0))

    for (row, col), image in tiles.items():
        x = (col - min_col) * tile_w
        y = (row - min_row) * tile_h
        pano.paste(image, (x, y))

    pano_path = os.path.join(out_dir, f"{point_name}_pano.jpg")
    pano.save(pano_path, quality=95)

    print("拼接完成:", pano_path)
    return pano_path


def sample_equirectangular(
    source_pixels,
    source_w: int,
    source_h: int,
    x: float,
    y: float,
) -> Tuple[int, int, int]:
    x = x % source_w
    y = max(0.0, min(source_h - 1.0, y))

    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = (x0 + 1) % source_w
    y1 = min(y0 + 1, source_h - 1)

    dx = x - x0
    dy = y - y0

    p00 = source_pixels[x0, y0]
    p10 = source_pixels[x1, y0]
    p01 = source_pixels[x0, y1]
    p11 = source_pixels[x1, y1]

    rgb = []
    for channel in range(3):
        top = p00[channel] * (1 - dx) + p10[channel] * dx
        bottom = p01[channel] * (1 - dx) + p11[channel] * dx
        rgb.append(int(round(top * (1 - dy) + bottom * dy)))

    return tuple(rgb)


def equirectangular_to_perspective(
    pano: Image.Image,
    heading_degrees: float,
    pitch_degrees: float,
    fov_degrees: float,
    output_size: Tuple[int, int],
) -> Image.Image:
    source = pano.convert("RGB")
    source_w, source_h = source.size
    source_pixels = source.load()

    output_w, output_h = output_size
    output = Image.new("RGB", output_size)
    output_pixels = output.load()

    heading = math.radians(heading_degrees)
    pitch_center = math.radians(pitch_degrees)
    horizontal_fov = math.radians(fov_degrees)
    vertical_fov = 2 * math.atan(math.tan(horizontal_fov / 2) * output_h / output_w)

    tan_half_h = math.tan(horizontal_fov / 2)
    tan_half_v = math.tan(vertical_fov / 2)

    for py in range(output_h):
        v = (0.5 - (py + 0.5) / output_h) * 2 * tan_half_v

        for px in range(output_w):
            u = ((px + 0.5) / output_w - 0.5) * 2 * tan_half_h

            yaw_offset = math.atan2(u, 1.0)
            pitch_offset = math.atan2(v, math.sqrt(1.0 + u * u))

            yaw = heading + yaw_offset
            pitch = max(-math.pi / 2, min(math.pi / 2, pitch_center + pitch_offset))

            source_x = (yaw / (2 * math.pi)) * source_w
            source_y = (0.5 - pitch / math.pi) * source_h

            output_pixels[px, py] = sample_equirectangular(
                source_pixels,
                source_w,
                source_h,
                source_x,
                source_y,
            )

    return output


def create_perspective_views(stitched_path: str, out_dir: str, point_name: str) -> None:
    ensure_dir(out_dir)

    pano = Image.open(stitched_path).convert("RGB")

    for heading in PERSPECTIVE_HEADINGS:
        view_heading = heading + PERSPECTIVE_YAW_OFFSET_DEGREES
        view = equirectangular_to_perspective(
            pano=pano,
            heading_degrees=view_heading,
            pitch_degrees=PERSPECTIVE_PITCH_DEGREES,
            fov_degrees=PERSPECTIVE_FOV_DEGREES,
            output_size=(PERSPECTIVE_WIDTH, PERSPECTIVE_HEIGHT),
        )
        view_path = os.path.join(out_dir, f"{point_name}_yaw{heading:03d}.jpg")
        view.save(view_path, quality=95)

        print(
            "透视视角图完成:",
            f"heading={heading}",
            f"actual_yaw={view_heading}",
            f"path={view_path}",
            f"size={view.size}",
        )


def read_manifest(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"处理表不存在: {path}")

    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required_fields = {"station_id", "point_name", "URL"}
        missing_fields = required_fields - set(reader.fieldnames or [])
        if missing_fields:
            raise ValueError(f"处理表缺少字段: {', '.join(sorted(missing_fields))}")

        return list(reader)


def process_manifest_row(row: Dict[str, str], row_number: int) -> bool:
    station_id = safe_path_component(row["station_id"])
    point_name = safe_path_component(row["point_name"])
    base_url = (row.get("URL") or "").strip()

    if not station_id or not point_name or not base_url:
        print(f"第 {row_number} 行缺少 station_id / point_name / URL，跳过。")
        return False

    sid = extract_sid(base_url)
    station_dir = os.path.join(OUT_DIR, station_id)
    origin_dir = os.path.join(station_dir, "origin", point_name)
    processed_dir = os.path.join(station_dir, "processed")
    pano_dir = os.path.join(processed_dir, "pano")

    ensure_dir(origin_dir)
    ensure_dir(processed_dir)
    ensure_dir(pano_dir)

    print("=" * 80)
    print(f"开始处理第 {row_number} 行")
    print("station_id:", station_id)
    print("point_name:", point_name)
    print("sid:", sid)
    print("origin_dir:", origin_dir)
    print("processed_dir:", processed_dir)
    print("pano_dir:", pano_dir)
    print("=" * 80)

    ok = test_original_url(base_url, origin_dir, point_name)

    if not ok:
        print(f"第 {row_number} 行原始 URL 无法下载，跳过。")
        return False

    _, tiles = crawl_tiles(
        base_url=base_url,
        out_dir=origin_dir,
        point_name=point_name,
        max_row=MAX_ROW,
        max_col=MAX_COL,
        sleep_seconds=SLEEP_SECONDS,
        debug_each=False,
    )

    stitched_path = stitch_tiles(point_name, tiles, pano_dir)

    if stitched_path is None:
        print(f"第 {row_number} 行没有生成全景展开图。")
        return False

    create_perspective_views(stitched_path, processed_dir, point_name)
    return True


def main():
    ensure_dir(OUT_DIR)

    rows = read_manifest(MANIFEST_PATH)
    print(f"读取处理表: {MANIFEST_PATH}")
    print(f"待处理数量: {len(rows)}")

    success_count = 0
    for row_number, row in enumerate(rows, start=2):
        try:
            success = process_manifest_row(row, row_number)
        except Exception as e:
            print(f"第 {row_number} 行处理异常，跳过: {e}")
            success = False

        if success:
            success_count += 1

    print("=" * 80)
    print(f"批量处理完成: 成功 {success_count} / 总计 {len(rows)}")
    print("=" * 80)


if __name__ == "__main__":
    main()
