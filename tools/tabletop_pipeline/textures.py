"""纹理提取：俯拍桌面校正、俯视纹理裁切、斜视照片四边形裁图。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .geometry import OrientedFootprint, footprint_corners_world
from .homography import (
    homography_image_to_table,
    rectified_pixel_size,
    rectify_top_image,
    table_plane_to_rectified_pixel,
)
from .io_utils import ensure_dir, imread_unicode, imwrite_unicode


def rectify_top_and_save(top_path: str | Path, corners_px: np.ndarray | list,
                         table_cm: list[float], px_per_cm: float,
                         out_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取俯拍照片 -> 按桌面四角拉正 -> 保存。返回 (rect_bgr, H_img_to_world, M_img_to_rect)。"""
    img = imread_unicode(top_path)
    rect, H, M = rectify_top_image(img, corners_px, table_cm, px_per_cm)
    imwrite_unicode(out_path, rect)
    return rect, H, M


def crop_oriented_top_texture(rect_bgr: np.ndarray, footprint: OrientedFootprint,
                              table_cm: list[float], px_per_cm: float,
                              out_size: tuple[int, int] = (512, 512),
                              inset_ratio: float = 0.03,
                              out_path: str | Path | None = None,
                              mask_polygon_world: np.ndarray | list | None = None,
                              mask_inpaint: bool = True) -> np.ndarray:
    """从校正后的俯视图裁出物体的顶面纹理（按 footprint 的朝向旋转）。

    局部矩形角点顺序 (-x,-z),(-x,+z),(+x,+z),(+x,-z) 分别对应纹理图像的
    左上、左下、右下、右上；inset_ratio 向内收缩以避免带入边缘背景。

    mask_polygon_world: 可选，检测/分割实例在桌面世界系 (X,Z) cm 中的轮廓。
    参考 TabletopGen 的"实例 mask 提取物体图像 + 遮挡修复"思路：先在 rectified
    空间栅格化 mask，再 warp 到纹理输出空间，对 mask 之外的背景区域用 Telea
    算法沿物体边界向内修补（inpaint），避免校正后框角上的桌面/杂物被贴到物体
    顶面；对不规则物体（鼠标、香蕉、盆栽等）尤其明显。
    """
    scale = max(0.5, 1.0 - 2.0 * float(inset_ratio))
    fp_in = OrientedFootprint(cx=footprint.cx, cz=footprint.cz,
                              width=footprint.width * scale, depth=footprint.depth * scale,
                              yaw_deg=footprint.yaw_deg)
    world = fp_in.corners()  # TL(-x,-z), BL(-x,+z), BR(+x,+z), TR(+x,-z)
    src = table_plane_to_rectified_pixel(world, table_cm, px_per_cm).astype(np.float32)
    w, h = int(out_size[0]), int(out_size[1])
    dst = np.array([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(rect_bgr, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    if mask_polygon_world is not None and len(mask_polygon_world) >= 3:
        mw = np.asarray(mask_polygon_world, dtype=np.float64).reshape(-1, 2)
        rect_mask = np.zeros(rect_bgr.shape[:2], dtype=np.uint8)
        poly_px = table_plane_to_rectified_pixel(mw, table_cm, px_per_cm)
        cv2.fillPoly(rect_mask, [np.round(poly_px).astype(np.int32)], 255)
        mask_out = cv2.warpPerspective(rect_mask, M, (w, h), flags=cv2.INTER_NEAREST,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        cover = float((mask_out > 127).mean())
        if 0.03 <= cover <= 0.995:
            # 1) 先用较深的核心区估计物体主色（避开边缘混入的背景/手指）
            k_core = max(5, int(round(0.10 * min(w, h))) | 1)
            core = cv2.erode(mask_out, np.ones((k_core, k_core), np.uint8), iterations=1)
            if int((core > 127).sum()) >= 16:
                core_pixels = out[core > 127].astype(np.float32)
                core_rgb = core_pixels.mean(axis=0)
                core_dist = np.linalg.norm(out.astype(np.float32) - core_rgb[None, None, :], axis=2)
                # 2) mask 边缘带内，颜色明显偏离核心主色的像素视为混入的背景/手部
                #    （例如 YOLO mask 把鼠标下方浅色桌面/手指圈进来的白边），一并挖掉
                mask_dist = cv2.distanceTransform(mask_out, cv2.DIST_L2, 5)
                band = (mask_out > 127) & (mask_dist < 0.14 * min(w, h))
                if int((core > 127).sum()) > 0:
                    thr = max(65.0, float(np.percentile(core_dist[core > 127], 90)) * 1.6)
                else:
                    thr = 65.0
                clean = mask_out.copy()
                clean[band & (core_dist > thr)] = 0
            else:
                core_rgb = out[mask_out > 127].mean(axis=0).astype(np.float32)
                clean = mask_out
            # 轻微腐蚀 1~2 px，去掉抗锯齿边界
            clean = cv2.erode(clean, np.ones((3, 3), np.uint8), iterations=1)
            if int((clean > 127).sum()) >= 32:
                if mask_inpaint:
                    inpainted = cv2.inpaint(out, cv2.bitwise_not(clean), 5, cv2.INPAINT_TELEA)
                    # 远离物体边界的大块空白（框角/背景）逐渐收敛到物体核心均值色，
                    # 避免 Telea 从边界少数杂色像素（如手指/阴影）向外拖出脏色带。
                    dist_out = cv2.distanceTransform(255 - clean, cv2.DIST_L2, 5)
                    far = np.clip(dist_out / max(8.0, 0.06 * min(w, h)), 0.0, 1.0)[..., None]
                    inpainted = np.clip(inpainted.astype(np.float32) * (1.0 - far)
                                        + core_rgb[None, None, :] * far, 0, 255).astype(np.uint8)
                    soft = cv2.GaussianBlur(clean, (0, 0), 1.5).astype(np.float32) / 255.0
                    soft = np.clip(soft, 0.0, 1.0)[..., None]
                    out = np.clip(out.astype(np.float32) * soft
                                  + inpainted.astype(np.float32) * (1.0 - soft),
                                  0, 255).astype(np.uint8)
                else:
                    out = cv2.bitwise_and(out, out, mask=clean)

    if out_path is not None:
        imwrite_unicode(out_path, out)
    return out


def crop_quad_texture(src_bgr: np.ndarray, quad_px: np.ndarray | list,
                      out_size: tuple[int, int] = (512, 512),
                      out_path: str | Path | None = None,
                      inset: float = 0.0) -> np.ndarray:
    """把照片中任意四边形（顺序：左上、右上、右下、左下）透视裁成矩形纹理。"""
    q = np.asarray(quad_px, dtype=np.float64).reshape(4, 2)
    if inset > 0:
        c = q.mean(axis=0)
        q = c + (q - c) * (1.0 - 2.0 * inset)
    w, h = int(out_size[0]), int(out_size[1])
    src = q.astype(np.float32)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(src_bgr, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    if out_path is not None:
        imwrite_unicode(out_path, out)
    return out


def crop_texture_from_file(image_path: str | Path, quad_px: np.ndarray | list,
                           out_size: tuple[int, int] = (512, 512),
                           out_path: str | Path | None = None,
                           inset: float = 0.0) -> np.ndarray:
    img = imread_unicode(image_path)
    return crop_quad_texture(img, quad_px, out_size=out_size, out_path=out_path, inset=inset)


def mean_rgb_bgr01(img_bgr: np.ndarray) -> tuple[float, float, float]:
    """BGR uint8 -> RGB [0,1] 均值。"""
    px = img_bgr.reshape(-1, 3).astype(np.float32) / 255.0 if img_bgr.ndim == 3 else None
    if px is None or px.size == 0:
        return (0.6, 0.6, 0.6)
    b, g, r = px.mean(axis=0)
    return float(r), float(g), float(b)


def resize_max(img: np.ndarray, max_side: int = 1024) -> np.ndarray:
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img
    s = max_side / float(m)
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)


def make_solid_color_strip(rgb01: tuple[float, float, float], size: tuple[int, int] = (128, 512),
                           shade: float = 1.0) -> np.ndarray:
    """生成一块纯色 BGR 图像（RGB 输入 [0,1]）。"""
    w, h = size
    r, g, b = [int(max(0, min(255, round(255 * c * shade)))) for c in rgb01]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (b, g, r)
    return img


def make_default_texture(label: str, size: tuple[int, int] = (512, 512)) -> np.ndarray:
    """程序化默认纹理（没有实拍裁图时使用，带轻微纹理避免纯色塑料感）。"""
    w, h = size
    rng = np.random.default_rng(abs(hash(label)) % (2 ** 32))
    base_colors = {
        "laptop": (0.16, 0.17, 0.19),
        "book": (0.62, 0.28, 0.22),
        "phone": (0.10, 0.11, 0.14),
        "tissue_box": (0.86, 0.86, 0.84),
        "desk": (0.55, 0.40, 0.28),
        "mug": (0.78, 0.78, 0.80),
        "mouse": (0.22, 0.22, 0.25),
        "default": (0.65, 0.65, 0.68),
    }
    r, g, b = base_colors.get(label, base_colors["default"])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # 轻微细纹 + 渐变
    noise = rng.normal(0.0, 0.025, size=(h, w)).astype(np.float32)
    grad = 0.04 * (xx / max(w - 1, 1) - 0.5) + 0.03 * (yy / max(h - 1, 1) - 0.5)
    stripe = 0.02 * np.sin(yy / max(h, 1) * np.pi * 24.0) if label == "book" else 0.0
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[..., 0] = np.clip(r + noise + grad + stripe, 0, 1)
    img[..., 1] = np.clip(g + noise + grad + stripe, 0, 1)
    img[..., 2] = np.clip(b + noise + grad + stripe, 0, 1)
    return cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)