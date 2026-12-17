"""通用 I/O 小工具。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def ensure_dir(path: str | os.PathLike) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(path: str | os.PathLike, data: Any) -> None:
    p = ensure_dir(Path(path).parent) / Path(path).name
    with open(p, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(data), f, ensure_ascii=False, indent=2)


def load_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_json_if_exists(path: str | os.PathLike) -> Any | None:
    p = Path(path)
    if p.exists():
        return load_json(p)
    return None


def imread_unicode(path: str | os.PathLike, flags: int = -1) -> np.ndarray:
    """支持中文路径的图像读取（cv2.imread 在 Windows 中文路径下会失败）。"""
    import cv2
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    return img


def imwrite_unicode(path: str | os.PathLike, img: np.ndarray, quality: int | None = None) -> None:
    """支持中文路径的图像保存；按扩展名自动编码。"""
    import cv2
    p = ensure_dir(Path(path).parent) / Path(path).name
    ext = p.suffix.lower()
    params: list[int] = []
    if ext in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, int(quality or 92)]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"图像编码失败: {path}")
    buf.tofile(str(p))