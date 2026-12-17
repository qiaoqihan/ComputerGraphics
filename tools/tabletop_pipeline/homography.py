"""桌面四角单应性：俯拍/斜拍图像像素 <-> 桌面平面世界坐标 (X, Z)（cm）。"""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import OrientedFootprint, norm_angle_90, wrap_angle_deg


def table_world_corners_cm(table_cm: list[float] | tuple[float, ...]) -> np.ndarray:
    """桌面四角在平面坐标 (X, Z) 中的位置（cm），顺序：后左、后右、前右、前左。

    依次对应俯拍图像中桌面左上、右上、右下、左下（或斜拍中"远左、远右、近右、近左"）。
    """
    W, D = float(table_cm[0]), float(table_cm[1])
    hw, hd = W / 2.0, D / 2.0
    return np.array([[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]], dtype=np.float64)


def homography_image_to_table(image_corners: np.ndarray | list, table_cm: list[float] | tuple[float, ...]) -> np.ndarray:
    """由图像中桌面四角（像素）求单应矩阵 H：像素 -> 桌面世界 (X, Z) cm。"""
    src = np.asarray(image_corners, dtype=np.float64).reshape(4, 2)
    dst = table_world_corners_cm(table_cm)
    H, status = cv2.findHomography(src, dst, method=0)
    if H is None:
        raise ValueError("findHomography 失败：请检查桌面四角顺序（左上、右上、右下、左下）")
    return H / H[2, 2]


def apply_homography(H: np.ndarray, pts: np.ndarray | list) -> np.ndarray:
    """对 Nx2 点集施加单应变换。退化为 w≈0 的灭点时抛 ValueError（不静默产生 inf/NaN）。"""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    ones = np.ones((p.shape[0], 1), dtype=np.float64)
    q = (np.asarray(H, dtype=np.float64) @ np.hstack([p, ones]).T).T
    w = q[:, 2]
    if np.any(np.abs(w) < 1e-9):
        raise ValueError("单应变换出现 w≈0 的退化点（桌面四角/标注点共线或标注退化）")
    return q[:, :2] / w[:, None]


def rectified_pixel_size(table_cm: list[float] | tuple[float, ...], px_per_cm: float = 8.0) -> tuple[int, int]:
    """校正俯视图的像素尺寸 (width_px, height_px)。"""
    W, D = float(table_cm[0]), float(table_cm[1])
    return int(round(W * px_per_cm)), int(round(D * px_per_cm))


def table_plane_to_rectified_pixel(world_xz_cm: np.ndarray | list,
                                   table_cm: list[float] | tuple[float, ...],
                                   px_per_cm: float) -> np.ndarray:
    """桌面平面世界 (X,Z) cm -> 校正俯视图像素。"""
    W, D = float(table_cm[0]), float(table_cm[1])
    p = np.asarray(world_xz_cm, dtype=np.float64).reshape(-1, 2)
    u = (p[:, 0] + W / 2.0) * px_per_cm
    v = (p[:, 1] + D / 2.0) * px_per_cm
    return np.stack([u, v], axis=1)


def rectified_pixel_to_table_plane(px: np.ndarray | list,
                                   table_cm: list[float] | tuple[float, ...],
                                   px_per_cm: float) -> np.ndarray:
    """校正俯视图像素 -> 桌面平面世界 (X,Z) cm。"""
    W, D = float(table_cm[0]), float(table_cm[1])
    p = np.asarray(px, dtype=np.float64).reshape(-1, 2)
    x = p[:, 0] / px_per_cm - W / 2.0
    z = p[:, 1] / px_per_cm - D / 2.0
    return np.stack([x, z], axis=1)


def rectify_top_image_with_H(image_bgr: np.ndarray, H_img_to_world: np.ndarray,
                             table_cm: list[float] | tuple[float, ...],
                             px_per_cm: float = 8.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按给定像素->桌面世界单应矩阵把俯拍照片拉正（矩形/圆形桌面共用）。"""
    H = np.asarray(H_img_to_world, dtype=np.float64)
    W, D = float(table_cm[0]), float(table_cm[1])
    out_w, out_h = rectified_pixel_size(table_cm, px_per_cm)
    S = np.array([
        [px_per_cm, 0.0, W / 2.0 * px_per_cm],
        [0.0, px_per_cm, D / 2.0 * px_per_cm],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    M = S @ H
    rect = cv2.warpPerspective(image_bgr, M, (out_w, out_h),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(255, 255, 255))
    return rect, H, M


def rectify_top_image(image_bgr: np.ndarray, image_corners: np.ndarray | list,
                      table_cm: list[float] | tuple[float, ...],
                      px_per_cm: float = 8.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把俯拍照片按桌面四角拉正。

    返回 (rectified_bgr, H_img_to_world, M_img_to_rect)。
    """
    H = homography_image_to_table(image_corners, table_cm)
    return rectify_top_image_with_H(image_bgr, H, table_cm, px_per_cm)


def oriented_rect_from_world_points(points_world: np.ndarray,
                                    prefer_long_axis: bool = True) -> tuple[float, float, float, float, float]:
    """在世界平面点集上求最小面积外接矩形。

    返回 (cx, cz, width_cm, depth_cm, yaw_deg)。
    - 局部 X 轴取长边（width >= depth；若 prefer_long_axis=False 则沿用 minAreaRect 第一条边）。
    - yaw 约定：局部 +X 在 (X,Z) 平面方向为 (cosθ, -sinθ)，即 θ = atan2(-dz, dx)。
    """
    pts = np.asarray(points_world, dtype=np.float32).reshape(-1, 2)
    rect = cv2.minAreaRect(pts)
    (cx, cz), (w, h), _ = rect
    box = cv2.boxPoints(rect).astype(np.float64)  # 4x2，沿矩形边界顺序
    edge0 = box[1] - box[0]
    edge1 = box[2] - box[1]
    len0 = float(np.linalg.norm(edge0))
    len1 = float(np.linalg.norm(edge1))
    if prefer_long_axis and len1 > len0:
        # 让 edge0 为长边
        edge0 = box[2] - box[1]
        len0, len1 = len1, len0
    if len0 < 1e-9:
        return float(cx), float(cz), 0.0, 0.0, 0.0
    dx, dz = edge0[0], edge0[1]
    yaw = math_deg_atan2(-dz, dx)
    yaw = norm_angle_90(yaw)
    width, depth = len0, len1
    return float(cx), float(cz), float(width), float(depth), float(yaw)


def math_deg_atan2(y: float, x: float) -> float:
    import math
    return math.degrees(math.atan2(y, x))


def bbox_to_world_footprint(bbox_xyxy: list[float] | np.ndarray, H_img_to_world: np.ndarray) -> OrientedFootprint:
    """把俯拍图像中的轴对齐检测框映射到桌面平面，得到有向矩形足迹。"""
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    # 检测框四角按逆时针（图像坐标：左上、右上、右下、左下），映射后求最小外接矩形
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)
    world = apply_homography(H_img_to_world, corners)
    cx, cz, w, d, yaw = oriented_rect_from_world_points(world)
    return OrientedFootprint(cx=cx, cz=cz, width=w, depth=d, yaw_deg=yaw, source="bbox", raw_quad_world=world)


def polygon_to_world_footprint(polygon_px: np.ndarray, H_img_to_world: np.ndarray) -> OrientedFootprint:
    """把俯拍图像中的分割轮廓（Nx2 像素）映射到桌面平面，得到有向矩形足迹。"""
    world = apply_homography(H_img_to_world, np.asarray(polygon_px, dtype=np.float64).reshape(-1, 2))
    cx, cz, w, d, yaw = oriented_rect_from_world_points(world)
    return OrientedFootprint(cx=cx, cz=cz, width=w, depth=d, yaw_deg=yaw, source="mask", raw_quad_world=world)


def rectified_point_to_image(H_img_to_world: np.ndarray, world_xz: np.ndarray | list) -> np.ndarray:
    """桌面世界 (X,Z) cm -> 原始俯拍图像像素。"""
    H_inv = np.linalg.inv(H_img_to_world)
    return apply_homography(H_inv, world_xz)