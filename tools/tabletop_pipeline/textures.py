"""纹理提取：俯拍桌面校正、俯视纹理裁切、斜视照片四边形裁图。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .geometry import OrientedFootprint, footprint_corners_world
from .homography import (
    apply_homography,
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


def _fill_outside_mask(img_bgr: np.ndarray, clean_mask: np.ndarray,
                       core_rgb: np.ndarray | tuple[float, ...],
                       inpaint_radius: int = 5, feather: float = 1.5) -> np.ndarray:
    """对 clean_mask 之外的区域：Telea inpaint 补全，远处收敛到物体核心色，再羽化融合。"""
    h, w = img_bgr.shape[:2]
    inpainted = cv2.inpaint(img_bgr, cv2.bitwise_not(clean_mask), inpaint_radius, cv2.INPAINT_TELEA)
    dist_out = cv2.distanceTransform(255 - clean_mask, cv2.DIST_L2, 5)
    far = np.clip(dist_out / max(8.0, 0.06 * min(w, h)), 0.0, 1.0)[..., None]
    core_arr = np.asarray(core_rgb, dtype=np.float32)[None, None, :]
    inpainted = np.clip(inpainted.astype(np.float32) * (1.0 - far) + core_arr * far,
                        0, 255).astype(np.uint8)
    soft = cv2.GaussianBlur(clean_mask, (0, 0), feather).astype(np.float32) / 255.0
    soft = np.clip(soft, 0.0, 1.0)[..., None]
    return np.clip(img_bgr.astype(np.float32) * soft + inpainted.astype(np.float32) * (1.0 - soft),
                   0, 255).astype(np.uint8)


def clean_uniform_border_background(img_bgr: np.ndarray, border_frac: float = 0.06,
                                    uniform_tol: float = 22.0, center_min_diff: float = 38.0
                                    ) -> tuple[np.ndarray, bool]:
    """无实例 mask 时的保守背景清理（用于人工补标裁剪）。

    只有当图像外圈颜色足够均匀（纯色桌面），且中心区域与该边框色差异明显时，
    才把与边界连通的同色像素视为背景并用 inpaint 替换为物体主色；对满幅纹理
    （如合成场景正好铺满 footprint 的物体顶面）会自动跳过，不会误伤。
    """
    h, w = img_bgr.shape[:2]
    if h < 16 or w < 16:
        return img_bgr, False
    bw = max(2, int(round(min(h, w) * border_frac)))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bw, :] = True
    border_mask[-bw:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True
    bp = img_bgr[border_mask].astype(np.float32)
    med = np.median(bp, axis=0)
    bdist = np.linalg.norm(bp - med[None, :], axis=1)
    if float(np.percentile(bdist, 75)) > uniform_tol:
        return img_bgr, False
    q = max(1, min(h, w) // 4)
    center = img_bgr[q:h - q, q:w - q].astype(np.float32).reshape(-1, 3)
    if center.size == 0 or float(np.median(np.linalg.norm(center - med[None, :], axis=1))) < center_min_diff:
        return img_bgr, False
    dist_all = np.linalg.norm(img_bgr.astype(np.float32) - med[None, None, :], axis=2)
    bg_thr = max(30.0, float(np.percentile(bdist, 95)) + 16.0)
    bg = (dist_all < bg_thr).astype(np.uint8) * 255
    num, labels = cv2.connectedComponents(bg, connectivity=4)
    edge = np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
    edge_labels = [int(v) for v in np.unique(edge) if int(v) != 0]
    if not edge_labels:
        return img_bgr, False
    border_bg = np.isin(labels, edge_labels)
    fg = ~border_bg
    coverage = float(fg.mean())
    if coverage < 0.06 or coverage > 0.97:
        return img_bgr, False
    clean = fg.astype(np.uint8) * 255
    clean = cv2.erode(clean, np.ones((3, 3), np.uint8), iterations=1)
    if int((clean > 127).sum()) < 32:
        return img_bgr, False
    k_core = max(5, int(round(0.08 * min(w, h))) | 1)
    core = cv2.erode(clean, np.ones((k_core, k_core), np.uint8), iterations=1)
    ref = core if int((core > 127).sum()) >= 16 else clean
    core_rgb = img_bgr[ref > 127].mean(axis=0).astype(np.float32)
    return _fill_outside_mask(img_bgr, clean, core_rgb, feather=1.5), True


def estimate_table_background_lab(rect_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """用 k-means 找到校正俯视图中占比最大的主色（桌面木色），返回 Lab 中心与容差。"""
    h, w = rect_bgr.shape[:2]
    sw = 160
    sh = max(1, int(round(sw * h / max(1, w))))
    small = cv2.resize(rect_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
    k = min(3, max(1, len(lab)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(0)
    _, labels, centers = cv2.kmeans(lab, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    counts = [int((labels == i).sum()) for i in range(k)]
    idx = int(np.argmax(counts))
    center = centers[idx].astype(np.float32)
    d = np.linalg.norm(lab[labels == idx] - center[None, :], axis=1)
    tol = float(np.clip(np.percentile(d, 90) * 1.6, 22.0, 36.0))
    return center, tol


def clean_table_background(img_bgr: np.ndarray, bg_lab: np.ndarray, tol: float,
                           min_coverage: float = 0.20, max_coverage: float = 0.94
                           ) -> tuple[np.ndarray, bool]:
    """按整张俯视图的桌面背景色，清理人工补标裁剪里与裁剪边界连通的桌面像素。

    与实例 mask 清理不同，这里不需要 YOLO mask：只要像素颜色接近桌面主色且与
    裁剪边界连通就判为背景；物体内部颜色接近桌面的区域（不连通）会被保留。
    """
    h, w = img_bgr.shape[:2]
    if h < 16 or w < 16:
        return img_bgr, False
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    de = np.linalg.norm(img_lab - bg_lab[None, None, :], axis=2)
    cand = (de < tol).astype(np.uint8) * 255
    num, labels = cv2.connectedComponents(cand, connectivity=4)
    edge = np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
    edge_labels = [int(v) for v in np.unique(edge) if int(v) != 0]
    if not edge_labels:
        return img_bgr, False
    border_bg = np.isin(labels, edge_labels)
    fg = ~border_bg
    coverage = float(fg.mean())
    if coverage < min_coverage or coverage > max_coverage:
        return img_bgr, False
    clean = fg.astype(np.uint8) * 255
    clean = cv2.erode(clean, np.ones((3, 3), np.uint8), iterations=1)
    if int((clean > 127).sum()) < 64:
        return img_bgr, False
    k_core = max(5, int(round(0.08 * min(w, h))) | 1)
    core = cv2.erode(clean, np.ones((k_core, k_core), np.uint8), iterations=1)
    ref = core if int((core > 127).sum()) >= 16 else clean
    core_rgb = img_bgr[ref > 127].mean(axis=0).astype(np.float32)
    return _fill_outside_mask(img_bgr, clean, core_rgb, feather=1.5), True


def crop_oriented_top_texture(rect_bgr: np.ndarray, footprint: OrientedFootprint,
                              table_cm: list[float], px_per_cm: float,
                              out_size: tuple[int, int] = (512, 512),
                              inset_ratio: float = 0.03,
                              out_path: str | Path | None = None,
                              mask_polygon_world: np.ndarray | list | None = None,
                              mask_inpaint: bool = True,
                              clean_table_bg: bool = True) -> np.ndarray:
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
                    out = _fill_outside_mask(out, clean, core_rgb, inpaint_radius=5, feather=1.5)
                else:
                    out = cv2.bitwise_and(out, out, mask=clean)

    # 人工补标/无 mask 裁剪：用整张俯视图的桌面主色清理边界连通的桌面像素
    if clean_table_bg:
        bg_lab, bg_tol = estimate_table_background_lab(rect_bgr)
        out, table_cleaned = clean_table_background(out, bg_lab, bg_tol)
        if not table_cleaned:
            # 兜底：若外圈本身就是均匀纯色背景则保守清理
            out, _border_cleaned = clean_uniform_border_background(out)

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


def _largest_clean_rectangle(clean: np.ndarray) -> tuple[int, int, int, int]:
    """直方图法求二值图中最大全 1 矩形，返回 (x, y, w, h)。"""
    H, W = clean.shape[:2]
    heights = np.zeros(W, dtype=np.int32)
    best_area, best = 0, (0, 0, 0, 0)
    for y in range(H):
        heights = np.where(clean[y] > 0, heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for x in range(W + 1):
            h = int(heights[x]) if x < W else 0
            start = x
            while stack and stack[-1][1] > h:
                sx, sh = stack.pop()
                area = sh * (x - sx)
                if area > best_area:
                    best_area = area
                    best = (sx, y - sh + 1, x - sx, sh)
                start = sx
            if h > 0 and (not stack or stack[-1][1] < h):
                stack.append((start, h))
    return best


def build_tabletop_cleanup_mask(rect_bgr: np.ndarray, layout: dict | None,
                                annotations: dict | None, detections: list[dict] | None,
                                H_img_to_world: np.ndarray | None, table_cm: list[float],
                                px_per_cm: float) -> np.ndarray:
    """生成俯视校正图上"需要从桌面纹理中抹掉的物体区域"掩膜。

    参考 TabletopGen 的遮挡/物体移除思路：把照片上的 YOLO mask、人工框、顶面四边形
    和布局足迹统一投影到校正图坐标，再用颜色补充（高饱和/暗色像素）兜住透视视差和
    框选不完整造成的残留，最终返回 uint8 掩膜（255 表示物体/阴影，需重铺木纹）。
    """
    H, Wp = rect_bgr.shape[:2]
    W, D = float(table_cm[0]), float(table_cm[1])
    mask = np.zeros((H, Wp), dtype=np.uint8)
    if H_img_to_world is None:
        return mask
    Hmat = np.asarray(H_img_to_world, dtype=np.float64)

    def photo_to_rect(pts) -> np.ndarray:
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        wpts = apply_homography(Hmat, p)
        return np.stack([(wpts[:, 0] + W / 2.0) * px_per_cm,
                         (wpts[:, 1] + D / 2.0) * px_per_cm], axis=1)

    def fill(pts) -> None:
        if pts is None or len(pts) < 3:
            return
        cv2.fillPoly(mask, [np.round(np.asarray(pts)).astype(np.int32)], 255)

    for d in detections or []:
        poly = d.get("mask_polygon")
        if poly is not None and len(poly) >= 3:
            fill(photo_to_rect(poly))
    ann = annotations or {}
    for mb in ann.get("manual_boxes", []) or []:
        bbox = mb.get("bbox")
        if bbox and len(bbox) == 4:
            x0, y0, x1, y1 = bbox
            fill(photo_to_rect([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
    for mp in ann.get("manual_polygons", []) or []:
        pts = mp.get("points") or mp.get("polygon")
        if pts is not None and len(pts) >= 3:
            fill(photo_to_rect(pts))
    for q in (ann.get("texture_quads") or {}).values():
        if isinstance(q, dict) and q.get("quad"):
            fill(photo_to_rect(q["quad"]))
    for e in (layout or {}).get("objects", []) or []:
        poly = e.get("mask_polygon_world")
        if poly is not None and len(poly) >= 3:
            pa = np.asarray(poly, dtype=np.float64)
            fill(np.stack([(pa[:, 0] + W / 2.0) * px_per_cm,
                           (pa[:, 1] + D / 2.0) * px_per_cm], axis=1))
        cx, cz = e.get("center_xz_cm", [0.0, 0.0])
        corners = footprint_corners_world(cx, cz, float(e.get("width_cm", 0.0)),
                                          float(e.get("depth_cm", 0.0)),
                                          float(e.get("yaw_deg", 0.0)))
        fill(np.stack([(corners[:, 0] + W / 2.0) * px_per_cm,
                       (corners[:, 1] + D / 2.0) * px_per_cm], axis=1))

    # 颜色补充：与桌面底色差异明显的高饱和/暗色物体像素（补漏框选、视差）。
    # 只在桌面本身是低饱和浅色（实拍浅木/白桌）时使用；深色高饱和木纹（如合成场景）
    # 会把整张桌面判成前景，此时只依赖检测/人工框/布局足迹的几何掩膜。
    hsv = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1], hsv[..., 2]
    sat_med = float(np.median(sat))
    val_med = float(np.median(val))
    if sat_med <= 90.0:
        sat_thr = float(np.clip(sat_med + 45.0, 65.0, 120.0))
        val_thr = float(np.clip(val_med - 95.0, 50.0, 130.0))
        color_fg = ((sat > sat_thr) | (val < val_thr)).astype(np.uint8) * 255
        min_area = max(30, int(round(80.0 * (px_per_cm / 8.0) ** 2)))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(color_fg, 8)
        clean_fg = np.zeros_like(color_fg)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                clean_fg[labels == i] = 255
        mask = np.maximum(mask, clean_fg)

    k_close = max(3, int(round(2.4 * px_per_cm)) | 1)
    k_dil = max(3, int(round(1.6 * px_per_cm)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
    mask = cv2.dilate(mask, np.ones((k_dil, k_dil), np.uint8), iterations=1)
    return mask


def synthesize_clean_tabletop(rect_bgr: np.ndarray, layout: dict | None,
                              annotations: dict | None, detections: list[dict] | None,
                              H_img_to_world: np.ndarray | None, table_cm: list[float],
                              px_per_cm: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """清除桌面纹理中的物体/阴影残影，重铺干净木纹（保留原木色照明渐变）。

    TabletopGen 会先把物体从桌面图像里 inpaint 掉再作为桌纹理；这里针对俯拍校正图做
    同样目的的处理：以检测/人工框/布局足迹生成物体掩膜，从最大干净木面样本提取高频
    木纹并镜像平铺，低频照明用稳健多项式曲面拟合，避免大块 Telea 修补的塑料感。
    返回 (cleaned_bgr, mask_u8, info)。
    """
    H, Wp = rect_bgr.shape[:2]
    mask = build_tabletop_cleanup_mask(rect_bgr, layout, annotations, detections,
                                       H_img_to_world, table_cm, px_per_cm)
    info: dict = {"used": False, "mask_coverage": float((mask > 0).mean()) if mask.size else 0.0}
    if not mask.any():
        return rect_bgr, mask, info

    clean = (mask == 0).astype(np.uint8)
    edge = max(2, int(round(0.5 * px_per_cm)))
    clean[:edge, :] = 0
    clean[-edge:, :] = 0
    clean[:, :edge] = 0
    clean[:, -edge:] = 0
    bx, by, bw, bh = _largest_clean_rectangle(clean)
    min_w = max(24, int(round(8.0 * px_per_cm)))
    min_h = max(16, int(round(6.0 * px_per_cm)))
    if info["mask_coverage"] > 0.85 or bw < min_w or bh < min_h:
        info["reason"] = "clean_wood_area_too_small"
        return rect_bgr, mask, info

    # ---- 1. 干净木面样本：取最大干净矩形中心，保留高频木纹 ----
    margin = max(3, int(round(0.75 * px_per_cm)))
    bw2, bh2 = max(8, bw - 2 * margin), max(8, bh - 2 * margin)
    tw = min(bw2, max(min_w, int(round(37.5 * px_per_cm))))
    th = min(bh2, max(min_h, int(round(18.75 * px_per_cm))))
    x0 = bx + margin + (bw2 - tw) // 2
    y0 = by + margin + (bh2 - th) // 2
    patch = rect_bgr[y0:y0 + th, x0:x0 + tw].astype(np.float32)
    patch_low = cv2.GaussianBlur(patch, (0, 0), max(8.0, 2.75 * px_per_cm))
    grain = patch - patch_low
    grain -= grain.mean(axis=(0, 1), keepdims=True)
    tile = np.concatenate([grain, grain[:, ::-1]], axis=1)
    tile = np.concatenate([tile, tile[::-1]], axis=0)
    rep_y = H // tile.shape[0] + 2
    rep_x = Wp // tile.shape[1] + 2
    tiled = np.tile(tile, (rep_y, rep_x, 1))[:H, :Wp]

    # ---- 2. 低频木色/照明：稳健多项式曲面（Huber 迭代重加权） ----
    imgf = rect_bgr.astype(np.float32)
    blur_sigma = 4.4 * px_per_cm
    guide = cv2.GaussianBlur(imgf, (0, 0), blur_sigma)
    valid = mask == 0
    ys, xs = np.nonzero(valid)
    stride = max(1, len(xs) // 60000)
    ys_s, xs_s = ys[::stride], xs[::stride]
    u = (xs_s / Wp) * 2.0 - 1.0
    v = (ys_s / H) * 2.0 - 1.0

    def design(a: np.ndarray, b: np.ndarray, deg: int = 4) -> np.ndarray:
        cols = []
        for d in range(deg + 1):
            for i in range(d + 1):
                cols.append((a ** i) * (b ** (d - i)))
        return np.stack(cols, axis=1)

    A = design(u, v)
    Y = guide[ys_s, xs_s].astype(np.float64)
    weights = np.ones(len(A), dtype=np.float64)
    coef = None
    for _ in range(3):
        Aw = A * weights[:, None]
        coef, *_ = np.linalg.lstsq(Aw, Y * weights[:, None], rcond=None)
        resid = np.sqrt(((A @ coef - Y) ** 2).mean(axis=1))
        scale = max(5.0, float(np.median(resid)))
        weights = 1.0 / (1.0 + (resid / (2.0 * scale)) ** 2)
    uu = (np.arange(Wp) / Wp) * 2.0 - 1.0
    vv = (np.arange(H) / H) * 2.0 - 1.0
    U = np.broadcast_to(uu[None, :], (H, Wp))
    V = np.broadcast_to(vv[:, None], (H, Wp))
    Af = design(U.reshape(-1), V.reshape(-1)).reshape(H, Wp, -1)
    low = np.einsum("hwk,kc->hwc", Af, coef).astype(np.float32)
    cleaned = np.clip(low + tiled, 0, 255).astype(np.uint8)

    info.update({
        "used": True,
        "sample_rect_px": [int(x0), int(y0), int(tw), int(th)],
        "largest_clean_rect_px": [int(bx), int(by), int(bw), int(bh)],
        "mask_coverage": float((mask > 0).mean()),
    })
    return cleaned, mask, info