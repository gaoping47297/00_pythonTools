"""
递归统计 YOLO 数据集在指定长边分辨率下，目标框尺寸 size=sqrt(w*h) 的平均值。

分辨率定义与「自定义分辨率下统计短边box的分布.py」一致：
  scale = target_long_edge / max(W, H)
  w_px = w_norm * W * scale
  h_px = h_norm * H * scale
  size = sqrt(w_px * h_px)

支持：
  - 递归扫描数据集根目录下所有子目录
  - 按 train / val / test 子集过滤，并分别统计
  - 按类别 id 过滤
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image


IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]
SKIP_TXT = {"classes.txt", "notes.txt", "readme.txt"}


def infer_split_from_path(file_path):
    """根据路径推断 train/val/test；找不到则返回 None。"""
    parts = [p.lower() for p in Path(file_path).parts]
    if "train" in parts:
        return "train"
    if "val" in parts or "valid" in parts:
        return "val"
    if "test" in parts:
        return "test"
    return None


def _normalize_target_splits(target_splits):
    if target_splits is None:
        return None
    if isinstance(target_splits, str):
        return {target_splits.lower()}
    return {s.lower() for s in target_splits}


def _normalize_target_class_ids(target_class_id):
    if target_class_id is None or (isinstance(target_class_id, str) and target_class_id.strip() == ""):
        return None
    if isinstance(target_class_id, (list, tuple)):
        class_ids = {str(c).strip() for c in target_class_id if str(c).strip() != ""}
        return class_ids or None
    return {str(target_class_id).strip()}


def find_image_for_label(txt_path: Path) -> Path | None:
    """优先同目录同名图；再尝试 ../images/同名图。"""
    for ext in IMG_EXTS:
        cand = txt_path.with_suffix(ext)
        if cand.is_file():
            return cand

    images_dir = txt_path.parent.parent / "images"
    if images_dir.is_dir():
        for ext in IMG_EXTS:
            cand = images_dir / f"{txt_path.stem}{ext}"
            if cand.is_file():
                return cand
    return None


def analyze_yolo_box_sqrt_wh(
    dataset_dir,
    target_long_edge,
    target_splits=None,
    target_class_id=None,
):
    """
    递归统计指定长边分辨率下 box 尺寸 size=sqrt(w*h)。

    :param dataset_dir: 数据集根目录（会 rglob 递归）
    :param target_long_edge: 目标长边像素，如 960 / 1280
    :param target_splits: None=全量；或 'train'/'val'/'test'；或 ['train','val']
    :param target_class_id: None=全部类别；或单个/多个类别 id
    """
    dataset_dir = Path(dataset_dir)
    target_splits_set = _normalize_target_splits(target_splits)
    target_class_id_set = _normalize_target_class_ids(target_class_id)

    sizes_all = []
    sizes_by_split = {}

    print(f"正在扫描目录: {dataset_dir}")
    if target_splits_set:
        print(f"仅统计子集: {sorted(target_splits_set)}")
    else:
        print("统计模式: 全量（不区分 train/val/test）")
    if target_class_id_set is None:
        print("统计类别: 全部类别")
    else:
        print(f"仅统计类别 id: {sorted(target_class_id_set, key=lambda x: int(x) if x.isdigit() else x)}")
    print(f"目标长边: {target_long_edge}")
    print(f"尺寸定义: size = sqrt(w_px * h_px)\n")

    txt_files = list(dataset_dir.rglob("*.txt"))
    print(f"共找到 {len(txt_files)} 个 .txt，开始解析...\n")

    matched = 0
    missing_image = 0
    skipped_split = 0
    skipped_class = 0

    for txt_file in txt_files:
        if txt_file.name.lower() in SKIP_TXT:
            continue

        split = infer_split_from_path(txt_file)
        if target_splits_set is not None:
            if split is None or split not in target_splits_set:
                skipped_split += 1
                continue

        img_path = find_image_for_label(txt_file)
        if img_path is None:
            missing_image += 1
            continue

        try:
            with Image.open(img_path) as img:
                orig_w, orig_h = img.size
        except Exception as e:
            print(f"无法读取图片 {img_path}: {e}")
            continue

        matched += 1
        long_edge = max(orig_w, orig_h)
        scale = target_long_edge / long_edge if long_edge > 0 else 1.0
        scaled_w = orig_w * scale
        scaled_h = orig_h * scale

        for line in txt_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            class_id = parts[0].strip()
            if target_class_id_set is not None and class_id not in target_class_id_set:
                skipped_class += 1
                continue
            try:
                w_norm = float(parts[3])
                h_norm = float(parts[4])
            except ValueError:
                continue

            w_px = w_norm * scaled_w
            h_px = h_norm * scaled_h
            if w_px <= 0 or h_px <= 0:
                continue

            size = math.sqrt(w_px * h_px)
            sizes_all.append(size)
            key = split if split is not None else "unknown"
            sizes_by_split.setdefault(key, []).append(size)

    print(f"成功匹配图片的标签数: {matched}")
    print(f"缺图跳过: {missing_image}")
    if target_splits_set is not None:
        print(f"按子集筛选跳过的标签数: {skipped_split}")
    if target_class_id_set is not None:
        print(f"按类别筛选跳过的 Box 数: {skipped_class}")

    if not sizes_all:
        print("\n未收集到任何有效 Box，结束。")
        return None

    sizes_all = np.array(sizes_all, dtype=np.float64)

    print("\n" + "=" * 60)
    print("📊 Box 尺寸 size=sqrt(w*h) 统计")
    print("=" * 60)
    print(f"合计 box 数:       {len(sizes_all)}")
    print(f"平均值 (Mean):     {sizes_all.mean():.2f} 像素")
    print(f"中位数 (Median):   {np.median(sizes_all):.2f} 像素")
    print(f"最小值 (Min):      {sizes_all.min():.2f} 像素")
    print(f"最大值 (Max):      {sizes_all.max():.2f} 像素")
    print(f"标准差 (Std):      {sizes_all.std():.2f} 像素")
    print(f"10% 分位数:        {np.percentile(sizes_all, 10):.2f}")
    print(f"25% 分位数:        {np.percentile(sizes_all, 25):.2f}")
    print(f"75% 分位数:        {np.percentile(sizes_all, 75):.2f}")
    print(f"90% 分位数:        {np.percentile(sizes_all, 90):.2f}")

    if sizes_by_split:
        print("\n---- 分子集统计 ----")
        for split_name in sorted(sizes_by_split.keys()):
            arr = np.array(sizes_by_split[split_name], dtype=np.float64)
            print(
                f"[{split_name}] box={len(arr)}, "
                f"mean={arr.mean():.2f}, median={np.median(arr):.2f}, "
                f"min={arr.min():.2f}, max={arr.max():.2f}"
            )

    return {
        "all": sizes_all,
        "by_split": {k: np.array(v, dtype=np.float64) for k, v in sizes_by_split.items()},
        "mean": float(sizes_all.mean()),
    }


'''
python Analyze_datasets/自定义分辨率下统计box平均尺寸_sqrt_wh.py
'''


def main():
    # ---- 路径：递归扫描该根目录 ----
    DATASET_DIR = (
        r"/home/gaoping/0workspace/01project/CSY2681(2526二期)/"
        r"project-balloon/datasets_balloonV3/"
    )

    # 指定长边分辨率（等比例缩放后再算 size）
    TARGET_LONG_EDGE = 960

    # None=全量；或 'train'；或 ['train', 'val']
    TARGET_SPLITS = ["train", "val"]

    # None=全部类别；或 0；或 [0, 1]
    TARGET_CLASS_ID = None

    analyze_yolo_box_sqrt_wh(
        DATASET_DIR,
        TARGET_LONG_EDGE,
        TARGET_SPLITS,
        TARGET_CLASS_ID,
    )


if __name__ == "__main__":
    main()
