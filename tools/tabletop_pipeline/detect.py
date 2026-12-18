"""YOLOv8 桌面物体检测 / 分割（本地权重，无需联网）。

用法：
    detections = detect_objects("top.jpg", model_path="models/yolov8n-seg.pt", conf=0.25)
返回的每个检测包含：
    {"class_name","semantic","confidence","bbox":[x1,y1,x2,y2],"mask_polygon":[[x,y],...]|None}

未识别到的物体（如纸巾盒、耳机）走 `annotate.py objects` 交互补标，两者在流水线里合并。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# COCO 类别 -> 组内 objects_spec.json 里使用的语义 label
SEMANTIC_MAP: dict[str, str] = {
    "cell phone": "phone",
    "cup": "mug",
    "wine glass": "cup",
    "book": "book",
    "laptop": "laptop",
    "mouse": "mouse",
    "earphone_case": "earphone_case",
    "earphones": "earphone_case",
    "earbud_case": "earphone_case",
    "keyboard": "keyboard",
    "bottle": "bottle",
    "bowl": "bowl",
    "apple": "apple",
    "orange": "orange",
    "banana": "banana",
    "remote": "remote",
    "clock": "clock",
    "vase": "vase",
    "potted plant": "plant",
    "scissors": "scissors",
    "teddy bear": "toy",
    "toothbrush": "toothbrush",
    "hair drier": "hair_drier",
    "backpack": "bag",
    "handbag": "bag",
    "suitcase": "case",
    "tv": "monitor",
}

# 这些 COCO 类与"桌面摆件"无关，直接过滤掉
IGNORE_CLASSES = {"dining table", "chair", "person", "couch", "bed", "toilet", "car", "dog", "cat"}


def resolve_model_path(model_path: str | Path | None, models_dir: str | Path | None,
                       prefer_seg: bool = True) -> Path | None:
    """优先使用本地权重；不会触发 ultralytics 联网下载。"""
    candidates: list[Path] = []
    if model_path:
        candidates.append(Path(model_path))
    if models_dir:
        md = Path(models_dir)
        if prefer_seg:
            candidates.append(md / "yolov8n-seg.pt")
        candidates.append(md / "yolov8n.pt")
        if not prefer_seg:
            candidates.append(md / "yolov8n-seg.pt")
    for c in candidates:
        if c.exists():
            return c
    return None


def _polygon_from_mask(mask_xy: np.ndarray) -> list[list[float]] | None:
    arr = np.asarray(mask_xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3:
        return None
    return [[float(x), float(y)] for x, y in arr]


def detect_objects(image_path: str | Path, model_path: str | Path,
                   conf: float = 0.25, iou: float = 0.5,
                   device: str | None = None,
                   imgsz: int | None = 1280) -> list[dict[str, Any]]:
    """运行 YOLOv8 检测/分割。需要已安装 ultralytics 且权重文件存在。

    imgsz 默认 1280（而非 ultralytics 默认 640）：高分辨率俯拍照片（如 2848×1600）
    缩到 640 后显示器/键盘等细节易漏检；实测 1280 可在保持 CPU 推理 <0.5s 的同时
    稳定召回 tv(显示器) 与 keyboard。传 None 使用 ultralytics 默认值。
    """
    from ultralytics import YOLO

    mp = Path(model_path)
    if not mp.exists():
        raise FileNotFoundError(
            f"YOLO 权重不存在: {mp}。请先将 yolov8n.pt / yolov8n-seg.pt 放到 models/ 目录。")
    model = YOLO(str(mp))  # 传本地路径，避免自动下载
    kwargs: dict[str, Any] = dict(source=str(image_path), conf=conf, iou=iou,
                                  verbose=False, save=False)
    if imgsz:
        kwargs["imgsz"] = int(imgsz)
    if device:
        kwargs["device"] = device
    results = model.predict(**kwargs)
    if not results:
        return []

    dets: list[dict[str, Any]] = []
    for res in results:
        names = res.names
        if res.boxes is None or len(res.boxes) == 0:
            continue
        boxes = res.boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        masks_poly: list[np.ndarray | None] = [None] * len(xyxy)
        if res.masks is not None and getattr(res.masks, "xy", None) is not None:
            polys = res.masks.xy
            if len(polys) == len(xyxy):
                masks_poly = list(polys)
        for i in range(len(xyxy)):
            cls_name = str(names.get(int(clss[i]), int(clss[i])))
            if cls_name in IGNORE_CLASSES:
                continue
            semantic = SEMANTIC_MAP.get(cls_name, cls_name.replace(" ", "_"))
            x1, y1, x2, y2 = [float(v) for v in xyxy[i]]
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            dets.append({
                "class_name": cls_name,
                "semantic": semantic,
                "confidence": float(confs[i]),
                "bbox": [x1, y1, x2, y2],
                "mask_polygon": _polygon_from_mask(masks_poly[i]) if masks_poly[i] is not None else None,
                "source": "yolo",
            })
    dets.sort(key=lambda d: -d["confidence"])
    return dets


def detection_to_dict_brief(d: dict[str, Any]) -> dict[str, Any]:
    """去掉 mask 大数组后的摘要（写日志用）。"""
    return {k: v for k, v in d.items() if k != "mask_polygon"} | {
        "has_mask": d.get("mask_polygon") is not None}