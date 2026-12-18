"""规则物体程序化带 UV 的 OBJ/MTL/PNG 生成（cm 坐标系，底面中心在原点，y=0 为底面）。

支持形状：
- box / book / phone / tissue_box : 倒角盒体 + 单张纹理图集（顶面用实拍裁图，侧面用纸页/金属/渐变纹理）
- desk   : 倒角桌面板 + 4 条桌腿（顶面为校正后的桌面纹理）
- laptop : 倒角底座 + 倾斜屏幕面板 + 转轴（键盘纹理 + 屏幕纹理，单图集）
- mouse  : 超椭圆平面轮廓 + 圆顶 + 独立滚轮
- monitor: 底座 + 支架立柱 + 倾斜屏幕面板（边框/背板/屏幕贴图）
- keyboard: 倒角底座 + 与纹理网格对齐的 3D 键帽
- plant  : 圆台花盆 + 盆土 + 15 片双面拱形叶片（外层舒展 + 内层直立）
- banana : 月牙形弯曲管道网格（沿长度方向截面渐变）
- mug    : 带内腔/杯口厚度/圆弧把手的马克杯
- vase   : 旋转体花瓶/瓶子（收颈、翻口、内腔与釉面纹理）
- cylinder / ellipsoid : 平滑着色，纯材质（用于程序化兜底的杯子/花瓶等）

所有 UV 以图像约定（u 向右，v 向下）记录在 ProcMesh.uvs 中，写 OBJ 时统一翻转 v。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .textures import (
    extract_palette_bgr01,
    make_default_texture,
    mean_rgb_bgr01,
)


@dataclass
class ProcMesh:
    verts: list[tuple[float, float, float]] = field(default_factory=list)  # cm
    uvs: list[tuple[float, float]] = field(default_factory=list)          # 图像约定 (u, v_down)
    faces: list[tuple[int, int, int]] = field(default_factory=list)

    def add_vertex(self, p, uv=(0.0, 0.0)) -> int:
        self.verts.append((float(p[0]), float(p[1]), float(p[2])))
        self.uvs.append((float(uv[0]), float(uv[1])))
        return len(self.verts) - 1

    def add_tri_unshared(self, pts, uvs) -> None:
        idx = [self.add_vertex(p, uv) for p, uv in zip(pts, uvs)]
        self.faces.append((idx[0], idx[1], idx[2]))

    def add_quad_unshared(self, pts, uvs) -> None:
        """pts: 4 个 CCW（从外面看）的角点；uvs 与 pts 一一对应。"""
        idx = [self.add_vertex(p, uv) for p, uv in zip(pts, uvs)]
        self.faces.append((idx[0], idx[1], idx[2]))
        self.faces.append((idx[0], idx[2], idx[3]))

    def add_quad_outward(self, pts, uvs, center) -> None:
        """按给定四面体中心自动校正朝向：让法线背离 center。"""
        pts = [np.asarray(p, dtype=np.float64) for p in pts]
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        c = sum(pts) / 4.0
        if float(np.dot(n, c - np.asarray(center, dtype=np.float64))) < 0:
            pts = [pts[0], pts[3], pts[2], pts[1]]
            uvs = [uvs[0], uvs[3], uvs[2], uvs[1]]
        self.add_quad_unshared(pts, uvs)

    @property
    def num_faces(self) -> int:
        return len(self.faces)

    @property
    def num_vertices(self) -> int:
        return len(self.verts)


class Atlas:
    """简单纹理图集：把若干图片/纯色块拼到一张 BGR 图上，返回归一化 UV 矩形。"""

    def __init__(self, width: int = 1024, height: int = 512,
                 bg_bgr: tuple[int, int, int] = (128, 128, 128)):
        self.width = int(width)
        self.height = int(height)
        self.img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.img[:, :] = bg_bgr

    def place(self, img_bgr: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
        """把图片缩放到像素框 (x0,y0,x1,y1)，返回 UV 矩形 (u0,v0,u1,v1)。"""
        x0, y0, x1, y1 = [int(v) for v in box]
        w, h = max(2, x1 - x0), max(2, y1 - y0)
        if img_bgr.ndim == 2:
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
        if img_bgr.dtype.kind == "f":
            img_bgr = (np.clip(img_bgr[..., :3], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        elif img_bgr.dtype != np.uint8:
            img_bgr = np.clip(img_bgr[..., :3], 0, 255).astype(np.uint8)
        resized = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA)
        self.img[y0:y1, x0:x1] = resized
        return (x0 / self.width, y0 / self.height, x1 / self.width, y1 / self.height)

    def solid(self, rgb01: tuple[float, float, float], box: tuple[int, int, int, int],
              shade: float = 1.0) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = [int(v) for v in box]
        r, g, b = [int(max(0, min(255, round(255 * c * shade)))) for c in rgb01]
        self.img[y0:y1, x0:x1] = (b, g, r)
        return (x0 / self.width, y0 / self.height, x1 / self.width, y1 / self.height)


def _uv_top(rect: tuple[float, float, float, float]) -> list[tuple[float, float]]:
    """顶面 [TL, BL, BR, TR] 角点的 UV。"""
    u0, v0, u1, v1 = rect
    return [(u0, v0), (u0, v1), (u1, v1), (u1, v0)]


def _uv_side(rect: tuple[float, float, float, float]) -> list[tuple[float, float]]:
    """侧面 [BL, BR, TR, TL] 角点的 UV。"""
    u0, v0, u1, v1 = rect
    return [(u0, v1), (u1, v1), (u1, v0), (u0, v0)]


KEYBOARD_COLS = 15
KEYBOARD_ROWS = 5


def keyboard_key_cells(cols: int = KEYBOARD_COLS, rows: int = KEYBOARD_ROWS) -> list[tuple[int, int, int]]:
    """完整桌面键盘的键帽网格（行, 起始列, 跨列数）。最后一行含长空格键。"""
    cells: list[tuple[int, int, int]] = []
    for r in range(rows - 1):
        for c in range(cols):
            cells.append((r, c, 1))
    # 最后一行：左 3 键 + 空格（跨 9 列）+ 右 3 键
    for c in (0, 1, 2):
        cells.append((rows - 1, c, 1))
    cells.append((rows - 1, 3, max(1, cols - 6)))
    for c in range(cols - 3, cols):
        cells.append((rows - 1, c, 1))
    return cells


def make_keyboard_texture(size: tuple[int, int] = (512, 512), full: bool = False) -> np.ndarray:
    """键盘顶面纹理。

    full=False：笔记本键盘（深灰底座 + 14×5 键帽 + 下方触控板，沿用旧逻辑）；
    full=True ：完整桌面键盘（15×5 键帽 + 底部空格键，与 `add_keyboard_keys` 几何对齐）。
    """
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (52, 50, 48) if not full else (34, 33, 34)
    if not full:
        cols, rows = 14, 5
        mx, my = int(w * 0.06), int(h * 0.08)
        cw = (w - 2 * mx) / cols
        rh = (h - 2 * my) / rows
        for r in range(rows):
            for c in range(cols):
                x0 = int(mx + c * cw + cw * 0.08)
                x1 = int(mx + (c + 1) * cw - cw * 0.08)
                y0 = int(my + r * rh + rh * 0.12)
                y1 = int(my + (r + 1) * rh - rh * 0.12)
                cv2.rectangle(img, (x0, y0), (x1, y1), (78, 76, 74), -1)
                cv2.rectangle(img, (x0, y0), (x1, y1), (38, 38, 38), 1)
        # 触控板
        cv2.rectangle(img, (int(w * 0.34), int(h * 0.70)), (int(w * 0.66), int(h * 0.93)), (64, 62, 60), -1)
        cv2.rectangle(img, (int(w * 0.34), int(h * 0.70)), (int(w * 0.66), int(h * 0.93)), (40, 40, 40), 1)
        return img
    # 完整键盘：与几何键帽共用的分数网格
    mx, my = 0.045 * w, 0.075 * h
    usable_w, usable_h = w - 2 * mx, h - 2 * my
    cw = usable_w / KEYBOARD_COLS
    ch = usable_h / KEYBOARD_ROWS
    for r, c, span in keyboard_key_cells():
        cell_x0 = mx + c * cw
        cell_x1 = cell_x0 + span * cw
        cell_y0 = my + r * ch
        cell_y1 = cell_y0 + ch
        gx, gy = 0.10 * cw, 0.14 * ch
        x0, x1 = int(cell_x0 + gx), int(cell_x1 - gx)
        y0, y1 = int(cell_y0 + gy), int(cell_y1 - gy)
        cv2.rectangle(img, (x0, y0), (x1, y1), (70, 69, 68), -1)
        cv2.rectangle(img, (x0, y0), (x1, y1), (24, 24, 25), 1)
        # 键帽上沿高光 + 简单字符横线纹理
        if y1 - y0 > 12:
            cv2.line(img, (x0 + 3, y0 + 3), (x1 - 3, y0 + 3), (104, 102, 100), 1)
            cy = (y0 + y1) // 2
            if span == 1:
                cv2.line(img, (x0 + 5, cy), (x1 - 5, cy), (46, 46, 47), 1)
            else:
                cv2.line(img, ((x0 + x1) // 2 - 28, cy), ((x0 + x1) // 2 + 28, cy), (46, 46, 47), 1)
    return img


def make_default_screen_texture(size: tuple[int, int] = (512, 512)) -> np.ndarray:
    """默认屏幕纹理（深蓝渐变壁纸 + 顶部状态栏 + 柔光高光 + 简化应用窗口/任务栏）。"""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / max(w - 1, 1)
    ny = yy / max(h - 1, 1)
    t = np.clip(0.65 * nx + 0.35 * ny, 0.0, 1.0)
    r = 16.0 + 42.0 * t ** 1.2
    g = 26.0 + 34.0 * (1.0 - 0.5 * t) + 22.0 * np.sin(math.pi * t)
    b = 52.0 + 68.0 * (1.0 - 0.45 * t)
    img = np.stack([b, g, r], axis=-1).astype(np.float32)
    # 左上柔和壁纸光晕 + 斜向屏幕反光带
    glow = np.exp(-(((nx - 0.25) ** 2) / (2 * 0.25 ** 2) + ((ny - 0.30) ** 2) / (2 * 0.23 ** 2)))
    img += glow[..., None] * np.array([44.0, 58.0, 46.0], dtype=np.float32)
    streak = np.exp(-((0.72 * nx + 0.68 * ny - 0.78) ** 2) / (2 * 0.022 ** 2)) * 0.09
    img += streak[..., None] * 255.0
    img = np.clip(img, 0, 255).astype(np.uint8)
    # 顶部状态栏（半透明深色）
    bar = img.copy()
    cv2.rectangle(bar, (0, 0), (w, max(2, int(h * 0.052))), (24, 22, 20), -1)
    img = cv2.addWeighted(bar, 0.55, img, 0.45, 0)
    # 简化应用窗口：阴影 + 圆角白底 + 标题栏 + 侧栏 + 文本行
    wx0, wy0, wx1, wy1 = int(w * 0.12), int(h * 0.16), int(w * 0.72), int(h * 0.72)
    cv2.rectangle(img, (wx0 + 8, wy0 + 8), (wx1 + 8, wy1 + 8), (12, 14, 20), -1)
    cv2.rectangle(img, (wx0, wy0), (wx1, wy1), (238, 240, 244), -1)
    cv2.rectangle(img, (wx0, wy0), (wx1, wy0 + max(4, int(h * 0.052))), (212, 216, 224), -1)
    for i, col in enumerate([(88, 88, 230), (98, 190, 238), (112, 190, 112)]):  # BGR 三色圆点
        cv2.circle(img, (wx0 + int(w * 0.022) + i * int(w * 0.028), wy0 + int(h * 0.026)),
                   max(2, int(w * 0.007)), col, -1, cv2.LINE_AA)
    side_x1 = wx0 + int((wx1 - wx0) * 0.26)
    cv2.rectangle(img, (wx0, wy0 + int(h * 0.052)), (side_x1, wy1), (222, 226, 234), -1)
    for i in range(6):
        yy0 = wy0 + int(h * 0.085) + i * int(h * 0.048)
        col = (168, 178, 194) if i else (116, 130, 148)
        cv2.rectangle(img, (wx0 + int(w * 0.022), yy0), (side_x1 - int(w * 0.02), yy0 + max(2, int(h * 0.014))),
                      col, -1)
    # 主内容区：小图表卡片 + 文本行
    cv2.rectangle(img, (side_x1 + int(w * 0.03), wy0 + int(h * 0.09)),
                  (wx1 - int(w * 0.035), wy0 + int(h * 0.34)), (166, 142, 110), -1)
    cv2.rectangle(img, (side_x1 + int(w * 0.055), wy0 + int(h * 0.20)),
                  (side_x1 + int(w * 0.16), wy0 + int(h * 0.315)), (96, 168, 224), -1)
    cv2.rectangle(img, (side_x1 + int(w * 0.18), wy0 + int(h * 0.25)),
                  (side_x1 + int(w * 0.27), wy0 + int(h * 0.315)), (126, 190, 136), -1)
    for i in range(5):
        y = wy0 + int(h * 0.39) + i * int(h * 0.052)
        x1 = wx1 - int(w * (0.045 + 0.11 * (i % 3)))
        cv2.line(img, (side_x1 + int(w * 0.035), y), (x1, y), (150, 156, 168), max(1, int(h * 0.010)), cv2.LINE_AA)
    # 底部任务栏 + 居中图标
    tb_y = int(h * 0.91)
    bar = img.copy()
    cv2.rectangle(bar, (0, tb_y), (w, h), (24, 25, 30), -1)
    img = cv2.addWeighted(bar, 0.72, img, 0.28, 0)
    icon_n = 6
    step = int(w * 0.062)
    x_start = (w - step * (icon_n - 1)) // 2
    for i in range(icon_n):
        cx = x_start + i * step
        cy = (tb_y + h) // 2
        s = max(3, int(min(w, h) * 0.017))
        col = [(122, 172, 232), (108, 190, 122), (96, 104, 232), (198, 198, 206),
               (86, 166, 224), (168, 124, 212)][i % 6]
        cv2.rectangle(img, (cx - s, cy - s), (cx + s, cy + s), col, -1)
    return img


def add_box(mesh: ProcMesh, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float,
            uv_top: tuple[float, float, float, float] | None = None,
            uv_side: tuple[float, float, float, float] | None = None,
            uv_bottom: tuple[float, float, float, float] | None = None) -> None:
    """向 mesh 添加一个轴对齐盒体（6 面独立顶点，保证硬边）。"""
    A = (x0, y0, z0); B = (x1, y0, z0); C = (x1, y0, z1); D = (x0, y0, z1)
    E = (x0, y1, z0); F = (x1, y1, z0); G = (x1, y1, z1); H = (x0, y1, z1)
    rt = uv_top or (0.0, 0.0, 0.0, 0.0)
    rs = uv_side or rt
    rb = uv_bottom or rs
    mesh.add_quad_unshared([E, H, G, F], _uv_top(rt))          # 顶面 +Y
    mesh.add_quad_unshared([A, B, C, D], _uv_side(rb))        # 底面 -Y
    mesh.add_quad_unshared([D, C, G, H], _uv_side(rs))        # 前面 +Z
    mesh.add_quad_unshared([B, A, E, F], _uv_side(rs))        # 后面 -Z
    mesh.add_quad_unshared([C, B, F, G], _uv_side(rs))        # 右面 +X
    mesh.add_quad_unshared([A, D, H, E], _uv_side(rs))        # 左面 -X


def make_brushed_metal_texture(size: tuple[int, int] = (128, 512)) -> np.ndarray:
    """拉丝镀铬金属侧壁纹理（BGR，[0,1]）：沿腿长方向的圆柱反射亮带 + 细拉丝纹。"""
    h, w = int(size[1]), int(size[0])
    rng = np.random.default_rng(20260718)
    x = np.linspace(0.0, 1.0, w, dtype=np.float64)
    # 方管四周近似圆柱反射：主亮带 + 副高光 + 两侧压暗，避免出现平淡灰塑料感
    profile = (0.58 + 0.34 * np.exp(-((x - 0.32) / 0.18) ** 2)
               + 0.18 * np.exp(-((x - 0.76) / 0.10) ** 2)
               - 0.20 * np.exp(-(x / 0.035) ** 2)
               - 0.20 * np.exp(-((x - 1.0) / 0.035) ** 2))
    col = np.clip(profile + 0.030 * rng.standard_normal(w), 0.10, 1.0)
    y = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None]
    shade = 0.94 + 0.06 * np.cos((y - 0.5) * math.pi)
    lum = np.clip(col[None, :] * shade + 0.010 * rng.standard_normal((h, w)), 0.0, 1.0)
    b = lum * 0.96
    g = lum * 0.93
    r = lum * 0.90
    return np.stack([b, g, r], axis=-1).astype(np.float32)


def add_square_tube_leg(mesh: ProcMesh, top_center: tuple[float, float, float],
                        foot_center: tuple[float, float, float], side_cm: float,
                        uv_rect: tuple[float, float, float, float]) -> None:
    """添加一根方形截面金属管桌腿；截面边方向取腿中心在 XZ 平面的径向/切向。"""
    tx, ty, tz = [float(v) for v in top_center]
    bx, by, bz = [float(v) for v in foot_center]
    side = max(0.2, float(side_cm))
    q = 0.5 * side
    mx, mz = 0.5 * (tx + bx), 0.5 * (tz + bz)
    rr = math.hypot(mx, mz)
    if rr > 1e-6:
        ca, sa = mx / rr, mz / rr
    else:
        ca, sa = 1.0, 0.0
    offsets = [(-q, -q), (q, -q), (q, q), (-q, q)]

    def pt(c: tuple[float, float, float], dr: float, dt: float) -> tuple[float, float, float]:
        return (c[0] + dr * ca - dt * sa, c[1], c[2] + dr * sa + dt * ca)

    top = (tx, ty, tz)
    foot = (bx, by, bz)
    center = (mx, 0.5 * (ty + by), mz)
    u0, v0, u1, v1 = uv_rect
    for i in range(4):
        j = (i + 1) % 4
        pts = [pt(foot, *offsets[i]), pt(foot, *offsets[j]), pt(top, *offsets[j]), pt(top, *offsets[i])]
        uvs = [(u0, v1), (u1, v1), (u1, v0), (u0, v0)]
        mesh.add_quad_outward(pts, uvs, center)
    # 底盖朝下、顶盖朝上（顶盖嵌入桌板底面内，避免共面闪烁）
    cap_uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    mesh.add_quad_outward([pt(foot, *o) for o in offsets], cap_uvs,
                          (mx, ty + 1.0, mz))
    mesh.add_quad_outward([pt(top, *o) for o in offsets], cap_uvs,
                          (mx, by - 1.0, mz))


def _solid_bgr(rgb01: tuple[float, float, float], shade: float = 1.0) -> tuple[int, int, int]:
    r, g, b = [int(max(0, min(255, round(255 * c * shade)))) for c in rgb01]
    return b, g, r


def _luminance(rgb01) -> float:
    return float(0.2126 * rgb01[0] + 0.7152 * rgb01[1] + 0.0722 * rgb01[2])


def _auto_color_from_photo(top_img: np.ndarray | None, default_rgb, *,
                           lum_range: tuple[float, float] = (0.04, 0.92), k: int = 4,
                           fallback_to_default: bool = False) -> tuple[float, float, float]:
    """从实拍裁图色板中选择符合亮度区间的代表色。

    使用 Lab 空间 k-means 主色板并按像素占比排序；例如深色电子设备可跳过
    白色桌面/高光簇，亮色眼镜盒可跳过阴影簇。没有可用裁图或提取失败时返回默认色。
    """
    if top_img is None:
        return tuple(float(c) for c in default_rgb)
    try:
        pal = extract_palette_bgr01(top_img, k=k)
    except Exception:
        pal = []
    if not pal:
        return tuple(float(c) for c in default_rgb)
    lo, hi = float(lum_range[0]), float(lum_range[1])
    for rgb, _w in pal:
        if lo <= _luminance(rgb) <= hi:
            return tuple(float(c) for c in rgb)
    if fallback_to_default:
        return tuple(float(c) for c in default_rgb)
    # 所有簇都落在亮度区间外：选最接近的簇并把亮度夹回区间
    best = min(pal, key=lambda it: min(abs(_luminance(it[0]) - lo),
                                       abs(_luminance(it[0]) - hi)))[0]
    lum = _luminance(best)
    target = lo if lum < lo else hi
    scale = target / max(lum, 1e-4)
    return tuple(float(min(1.0, max(0.0, c * scale))) for c in best)


def make_gradient_side(rgb01: tuple[float, float, float], size: tuple[int, int] = (256, 512),
                       top_shade: float = 1.08, bottom_shade: float = 0.72,
                       noise: float = 1.5) -> np.ndarray:
    """侧面渐变纹理（上亮下暗，避免纯色块的塑料感）。"""
    w, h = size
    yy = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]  # 顶部为 1，底部为 0
    shade = bottom_shade + (top_shade - bottom_shade) * yy
    base = np.array(_solid_bgr(rgb01), dtype=np.float32)
    img = np.clip(base[None, None, :] * shade[:, :, None], 0, 255).astype(np.uint8)
    img = np.broadcast_to(img, (h, w, 3)).copy()
    if noise > 0:
        rng = np.random.default_rng(12345)
        n = rng.normal(0.0, noise, size=(h, w, 1)).astype(np.float32)
        img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    return img


def make_laptop_closed_top_texture(rgb01: tuple[float, float, float] = (0.17, 0.18, 0.20),
                                   size: tuple[int, int] = (768, 512)) -> np.ndarray:
    """合盖笔记本顶盖默认纹理：拉丝金属渐变 + 内压边 + 中置 Y 形徽标 + 后缘铰链/角标。"""
    w, h = size
    rng = np.random.default_rng(20261218)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # 拉丝：沿水平方向拉伸的细纹 + 缓慢明暗
    grain = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    grain = cv2.blur(grain, (25, 1))
    grain = grain / max(float(grain.std()), 1e-4) * 0.022
    grad = 0.06 * (1.0 - yy / max(h - 1, 1)) - 0.03 + 0.03 * (xx / max(w - 1, 1) - 0.5)
    base = np.array(_solid_bgr(rgb01), dtype=np.float32)
    shade = 1.0 + grain + grad
    img = np.clip(base[None, None, :] * shade[:, :, None], 0, 255).astype(np.uint8)
    # 顶盖外缘压边线（比盖面略暗）
    pad_x, pad_y = int(w * 0.035), int(h * 0.045)
    cv2.rectangle(img, (pad_x, pad_y), (w - 1 - pad_x, h - 1 - pad_y),
                  _solid_bgr(rgb01, 0.74), 3, cv2.LINE_AA)
    # 中置 Y 形徽标（三片爪形微亮金属条）
    cx, cy = int(w * 0.52), int(h * 0.56)
    arm = int(min(w, h) * 0.115)
    thick = max(4, int(min(w, h) * 0.020))
    emblem_hi = _solid_bgr((0.46, 0.48, 0.52), 1.0)
    emblem_lo = _solid_bgr(rgb01, 0.52)
    arms = [((cx, cy), (cx - int(arm * 0.92), cy - int(arm * 1.15))),
            ((cx, cy), (cx + int(arm * 0.92), cy - int(arm * 1.15))),
            ((cx, cy), (cx, cy + int(arm * 1.55)))]
    for p0, p1 in arms:
        cv2.line(img, (p0[0] + 2, p0[1] + 2), (p1[0] + 2, p1[1] + 2), emblem_lo, thick + 3, cv2.LINE_AA)
        cv2.line(img, p0, p1, emblem_hi, thick, cv2.LINE_AA)
        cv2.line(img, (p0[0] - 1, p0[1] - 1), (p1[0] - 1, p1[1] - 1),
                 _solid_bgr((0.62, 0.64, 0.68), 1.0), max(1, thick // 3), cv2.LINE_AA)
    # 后缘两处转轴盖
    hinge_w, hinge_h = int(w * 0.085), int(h * 0.035)
    hinge_col = (24, 24, 26)
    for fx in (0.22, 0.77):
        hx = int(w * fx)
        cv2.rectangle(img, (hx - hinge_w // 2, pad_y - hinge_h // 2),
                      (hx + hinge_w // 2, pad_y + hinge_h // 2), hinge_col, -1)
        cv2.rectangle(img, (hx - hinge_w // 2, pad_y - hinge_h // 2),
                      (hx + hinge_w // 2, pad_y + hinge_h // 2), _solid_bgr(rgb01, 0.55), 1, cv2.LINE_AA)
    # 左上角竖向 Lenovo 贴标
    tag_w, tag_h = int(w * 0.028), int(h * 0.165)
    tx, ty = int(w * 0.045), int(h * 0.09)
    cv2.rectangle(img, (tx, ty), (tx + tag_w, ty + tag_h), (232, 232, 230), -1)
    tag = np.full((tag_h, tag_w, 3), (232, 232, 230), dtype=np.uint8)
    cv2.putText(tag, "Lenovo", (2, int(tag_w * 0.86)), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                (40, 40, 44), 1, cv2.LINE_AA)
    tag = cv2.rotate(tag, cv2.ROTATE_90_CLOCKWISE)
    hh = min(tag.shape[0], h - ty)
    ww = min(tag.shape[1], w - tx)
    img[ty:ty + hh, tx:tx + ww] = tag[:hh, :ww]
    return img


def make_case_side_texture(rgb01: tuple[float, float, float], seam_frac: float = 0.46,
                           size: tuple[int, int] = (256, 512)) -> np.ndarray:
    """胶囊眼镜盒侧壁纹理：塑料渐变 + 水平合缝线 + 细颗粒（seam_frac 为距底部高度比例）。"""
    w, h = size
    img = make_gradient_side(rgb01, size=(w, h), top_shade=1.05, bottom_shade=0.80, noise=1.8)
    sf = max(0.05, min(0.95, float(seam_frac)))
    y = int(round((1.0 - sf) * (h - 1)))
    cv2.line(img, (0, y - 2), (w - 1, y - 2), _solid_bgr(rgb01, 0.58), 2, cv2.LINE_AA)
    cv2.line(img, (0, y + 1), (w - 1, y + 1), _solid_bgr(rgb01, 0.42), 3, cv2.LINE_AA)
    cv2.line(img, (0, y + 4), (w - 1, y + 4), _solid_bgr(rgb01, 1.08), 2, cv2.LINE_AA)
    return img


def _ellipse_mask_top_texture(img_bgr01: np.ndarray, fill_rgb: tuple[float, float, float],
                              size: int = 512, rx: float = 0.47, ry: float = 0.42,
                              cy: float = 0.48) -> np.ndarray:
    """把俯拍裁图四角的桌面背景替换为物体主色：羽化椭圆内保留照片，角部填主色。

    鼠标等圆润物体的轴对齐裁图必然把四角桌面拍进去，而圆顶的平面投影 UV 会把
    裁图角点映射到肩部，若不处理会让浅色桌面染白外壳边缘。
    """
    src = np.asarray(img_bgr01)
    if src.ndim == 2:
        src = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
    if src.shape[2] == 4:
        src = src[:, :, :3]
    src = src.astype(np.float32)
    if img_bgr01.dtype != np.float32 and np.nanmax(src) > 1.5:
        src = src / 255.0
    src = cv2.resize(np.clip(src, 0.0, 1.0), (size, size), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xx / max(size - 1, 1) - 0.5) / max(rx, 1e-3)
    ny = (yy / max(size - 1, 1) - cy) / max(ry, 1e-3)
    dist = np.sqrt(nx * nx + ny * ny)
    # 椭圆内 alpha=1，边缘 0.12 宽度羽化过渡到主色
    alpha = np.clip((1.0 - dist) / 0.12, 0.0, 1.0)[..., None]
    fill_bgr = np.array([fill_rgb[2], fill_rgb[1], fill_rgb[0]], dtype=np.float32)[None, None, :]
    fill_bgr = np.broadcast_to(fill_bgr * 0.85, src.shape)
    return np.clip(src * alpha + fill_bgr * (1.0 - alpha), 0.0, 1.0).astype(np.float32)


def make_pen_texture(rgb01: tuple[float, float, float],
                     size: tuple[int, int] = (768, 512)) -> np.ndarray:
    """笔杆纹理（u 沿笔长，v 按俯视平面投影）：细颗粒 + 握持段压暗 + 笔夹滑槽与中缝线。"""
    w, h = size
    img = make_gradient_side(rgb01, size=(w, h), top_shade=0.98, bottom_shade=0.94, noise=1.6)
    x_lo, x_hi = int(w * 0.08), int(w * 0.235)
    img[:, x_lo:x_hi] = np.clip(img[:, x_lo:x_hi].astype(np.float32) * 0.86, 0, 255).astype(np.uint8)
    cv2.line(img, (x_lo, 0), (x_lo, h - 1), _solid_bgr(rgb01, 0.55), 2, cv2.LINE_AA)
    cv2.line(img, (x_hi, 0), (x_hi, h - 1), _solid_bgr(rgb01, 0.55), 2, cv2.LINE_AA)
    cv2.line(img, (int(w * 0.47), 0), (int(w * 0.47), h - 1), _solid_bgr(rgb01, 0.62), 2, cv2.LINE_AA)
    # 笔夹滑槽位于俯视可见的顶部中线（v≈0.5）
    cv2.line(img, (int(w * 0.16), int(h * 0.50)), (int(w * 0.44), int(h * 0.50)),
             _solid_bgr(rgb01, 0.70), max(2, h // 80), cv2.LINE_AA)
    return img


def make_page_edge_texture(size: tuple[int, int] = (256, 512)) -> np.ndarray:
    """精装书书页切口纹理：只有米白纸页与细密页层，封面由独立几何板件表现。

    参考精装书建模的常见结构：封面比书芯略大形成悬挑（overhang），书芯内缩，
    因此侧面纹理不应再重复画上下封面色带。
    """
    w, h = size
    img = make_gradient_side((0.94, 0.93, 0.89), size=(w, h), top_shade=1.03,
                             bottom_shade=0.88, noise=1.6)
    # 细密页层线：靠近上下封面处略密，模拟纸页压合
    rng = np.random.default_rng(77)
    y = 0.0
    while y < h - 1:
        yy = int(round(y))
        depth_shade = 0.80 + 0.15 * math.sin(math.pi * yy / max(h - 1, 1))
        cv2.line(img, (0, yy), (w, yy), (int(205 * depth_shade), int(200 * depth_shade),
                                          int(186 * depth_shade)), 1, cv2.LINE_AA)
        y += float(rng.uniform(5.0, 11.0))
    # 书芯靠近封面的上下两端略暗（环境遮蔽）
    edge = max(4, int(h * 0.06))
    for k in range(edge):
        f = 1.0 - 0.16 * (1.0 - k / float(edge))
        img[k, :] = np.clip(img[k, :].astype(np.float32) * f, 0, 255).astype(np.uint8)
        img[h - 1 - k, :] = np.clip(img[h - 1 - k, :].astype(np.float32) * f, 0, 255).astype(np.uint8)
    return img


def make_book_spine_texture(cover_rgb01: tuple[float, float, float],
                            size: tuple[int, int] = (512, 256)) -> np.ndarray:
    """精装书圆弧书脊纹理：中部受光较亮、上下包边压暗，带布面细颗粒。"""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = yy / max(h - 1, 1)  # 0 底部 -> 1 顶部（绕书脊圆弧）
    # 圆柱弧面明暗：两端暗，中间亮，并略偏上受光
    shade = 0.72 + 0.46 * np.clip(np.sin(np.pi * np.clip(t, 0.0, 1.0)), 0.0, 1.0) ** 0.85
    shade *= 0.98 + 0.04 * (xx / max(w - 1, 1))
    rng = np.random.default_rng(2025)
    shade += rng.normal(0.0, 0.015, size=(h, w)).astype(np.float32)
    base = np.array(_solid_bgr(tuple(c * 0.84 for c in cover_rgb01)), dtype=np.float32)
    img = np.clip(base[None, None, :] * shade[:, :, None], 0, 255).astype(np.uint8)
    # 上下封面与书芯交界处的压痕线
    for y in (int(h * 0.085), int(h * 0.915)):
        cv2.line(img, (0, y), (w, y), _solid_bgr(cover_rgb01, 0.52), 2, cv2.LINE_AA)
    return img


def make_drawer_side_texture(layer_colors: list[tuple[float, float, float]], drawers: int,
                             size: tuple[int, int] = (256, 512)) -> np.ndarray:
    """抽屉盒侧面/背面纹理：按层填充各层塑料色，并在层间绘制闭合阴影缝。"""
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    drawers = max(1, int(drawers))
    for i in range(drawers):
        rgb = layer_colors[min(i, len(layer_colors) - 1)]
        y0 = int(round(h * i / drawers))
        y1 = int(round(h * (i + 1) / drawers))
        band_h = max(1, y1 - y0)
        yy = np.linspace(0.0, 1.0, band_h, dtype=np.float32)[:, None]  # 0 顶 -> 1 底
        shade = 1.08 - 0.24 * yy
        base = np.array(_solid_bgr(rgb), dtype=np.float32)
        band = np.clip(base[None, None, :] * shade[:, :, None], 0, 255).astype(np.float32)
        band = np.broadcast_to(band, (band_h, w, 3)).copy()
        # 细颗粒噪声
        rng = np.random.default_rng(900 + i)
        band += rng.normal(0.0, 1.6, size=(band_h, w, 1)).astype(np.float32)
        img[y0:y1, :] = np.clip(band, 0, 255).astype(np.uint8)
        # 层间缝隙（每层底部压暗）
        gap = max(2, int(round(band_h * 0.055)))
        img[max(y0, y1 - gap):y1, :] = np.clip(
            img[max(y0, y1 - gap):y1, :].astype(np.float32) * 0.62, 0, 255).astype(np.uint8)
    return img


def make_drawer_front_texture(rgb01: tuple[float, float, float],
                              size: tuple[int, int] = (256, 512)) -> np.ndarray:
    """抽屉面板纹理：塑料渐变 + 四周内缩暗边 + 顶部高光，配合几何抽屉缝使用。"""
    w, h = size
    img = make_gradient_side(rgb01, size=(w, h), top_shade=1.16, bottom_shade=0.74, noise=2.0)
    # 圆角内缩阴影/高光边框，让平板面板有注塑件层次
    pad_x, pad_y = max(3, int(w * 0.045)), max(4, int(h * 0.045))
    cv2.rectangle(img, (pad_x, pad_y), (w - 1 - pad_x, h - 1 - pad_y),
                  _solid_bgr(rgb01, 1.22), 2, cv2.LINE_AA)
    cv2.rectangle(img, (pad_x + 2, pad_y + 2), (w - 3 - pad_x, h - 3 - pad_y),
                  _solid_bgr(rgb01, 0.62), 2, cv2.LINE_AA)
    # 顶部一条柔和反光带
    hl = np.zeros((h, w), dtype=np.float32)
    y0, y1 = int(h * 0.07), int(h * 0.18)
    hl[y0:y1, :] = np.linspace(22.0, 0.0, y1 - y0, dtype=np.float32)[:, None]
    img = np.clip(img.astype(np.float32) + hl[:, :, None], 0, 255).astype(np.uint8)
    return img


def make_drawer_top_texture(rgb01: tuple[float, float, float] = (0.88, 0.81, 0.66),
                            size: tuple[int, int] = (768, 512)) -> np.ndarray:
    """抽屉柜默认顶面纹理：浅色塑料面板 + 内缩压边线 + 轻微拉丝质感。"""
    w, h = size
    img = make_gradient_side(rgb01, size=(w, h), top_shade=1.05, bottom_shade=0.94, noise=2.2)
    mx, my = int(w * 0.065), int(h * 0.085)
    cv2.rectangle(img, (mx, my), (w - 1 - mx, h - 1 - my),
                  _solid_bgr(rgb01, 0.72), 3, cv2.LINE_AA)
    cv2.rectangle(img, (mx + 3, my + 3), (w - 4 - mx, h - 4 - my),
                  _solid_bgr(rgb01, 1.13), 2, cv2.LINE_AA)
    return img


def make_phone_side_texture(rgb01: tuple[float, float, float],
                            size: tuple[int, int] = (256, 512)) -> np.ndarray:
    """手机侧边金属中框纹理：渐变 + 侧键凸起。"""
    w, h = size
    img = make_gradient_side(rgb01, size=(w, h), top_shade=1.55, bottom_shade=0.70, noise=1.0)
    # 侧键高光条
    for y0, y1 in ((int(h * 0.16), int(h * 0.27)), (int(h * 0.31), int(h * 0.42))):
        cv2.rectangle(img, (int(w * 0.18), y0), (int(w * 0.82), y1), (150, 150, 155), -1)
        cv2.rectangle(img, (int(w * 0.18), y0), (int(w * 0.82), y0 + 4), (205, 205, 210), -1)
    return img


def make_earphone_case_texture(rgb01: tuple[float, float, float], size: tuple[int, int] = (512, 512)) -> np.ndarray:
    """默认无线耳机充电盒顶面纹理：光滑深色烤漆渐变 + 中缝线 + 中心微亮品牌位。"""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(w - 1, 1) - 0.5) * 2.0
    ny = (yy / max(h - 1, 1) - 0.5) * 2.0
    base = np.array(_solid_bgr(rgb01), dtype=np.float32)
    # 圆顶受光：左上略亮、右下略暗，平滑无噪声
    shade = 1.10 - 0.16 * (nx * 0.4 + ny * 0.6) - 0.10 * np.clip(nx * nx + ny * ny, 0.0, 1.0)
    img = np.clip(base[None, None, :] * shade[:, :, None], 0, 255).astype(np.float32)
    # 充电盒上下壳压合缝（椭圆弧，偏下方）
    seam = (((nx) / 0.86) ** 2 + ((ny - 0.18) / 0.92) ** 2 - 1.0)
    seam_line = np.exp(-(seam / 0.025) ** 2).astype(np.float32)
    img *= (1.0 - 0.32 * seam_line[..., None])
    return np.clip(img, 0, 255).astype(np.uint8)


def make_mouse_texture(size: tuple[int, int] = (512, 512)) -> np.ndarray:
    """默认鼠标顶面纹理（俯视）：磨砂灰外壳 + 左右键分缝 + 滚轮槽 + 掌心高光。"""
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.5
    # 径向明暗：中心略亮，边缘略暗
    r = np.sqrt(((xx - cx) / (w * 0.5)) ** 2 + ((yy - cy) / (h * 0.5)) ** 2)
    shade = np.clip(1.08 - 0.22 * r, 0.78, 1.12)
    base = np.array(_solid_bgr((0.22, 0.22, 0.25)), dtype=np.float32)
    img[:] = np.clip(shade[:, :, None] * base[None, None, :], 0, 255).astype(np.uint8)
    # 按键分缝（前部，图像上方为前端 +Z -> v=0? crop_oriented_top_texture 中 TL=(-x,-z) 为后方；
    # 本默认纹理约定图像上方为鼠标前端，与主体平铺方向一致）
    seam_x = int(w * 0.5)
    cv2.line(img, (seam_x, int(h * 0.10)), (seam_x, int(h * 0.44)), (16, 16, 18), 3)
    cv2.line(img, (int(w * 0.10), int(h * 0.44)), (int(w * 0.90), int(h * 0.44)), (16, 16, 18), 3)
    # 滚轮槽与滚轮
    cv2.ellipse(img, (seam_x, int(h * 0.24)), (int(w * 0.035), int(h * 0.085)), 0, 0, 360,
                (12, 12, 14), -1)
    cv2.ellipse(img, (seam_x, int(h * 0.24)), (int(w * 0.022), int(h * 0.060)), 0, 0, 360,
                (78, 78, 82), -1)
    # 后部掌心高光
    cv2.ellipse(img, (seam_x, int(h * 0.70)), (int(w * 0.22), int(h * 0.16)), 0, 0, 360,
                (56, 56, 60), 2, cv2.LINE_AA)
    return img


def make_leaf_texture(rgb01: tuple[float, float, float], size: tuple[int, int] = (256, 512)) -> np.ndarray:
    """植物叶片纹理：中央叶脉提亮、两侧渐暗、轻微斑驳。u 横跨叶宽，v 沿叶片长度。"""
    w, h = size
    rng = np.random.default_rng(2024)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = np.abs(xx / max(w - 1, 1) - 0.5) * 2.0  # 0 中脉 -> 1 叶缘
    base = np.array(_solid_bgr(rgb01), dtype=np.float32)
    shade = (1.14 - 0.34 * sx) * (0.92 + 0.12 * (yy / max(h - 1, 1)))
    img = np.clip(base[None, None, :] * shade[:, :, None], 0, 255).astype(np.float32)
    # 中央主脉（略偏黄绿高光）与两侧斜向侧脉
    vein = np.array(_solid_bgr((min(1.0, rgb01[0] * 1.25 + 0.08),
                                min(1.0, rgb01[1] * 1.20 + 0.08),
                                min(1.0, rgb01[2] * 1.10 + 0.04))), dtype=np.float32)
    mid = np.exp(-((xx - w * 0.5) ** 2) / (2.0 * (max(1.5, w * 0.022)) ** 2))
    img = img * (1.0 - 0.55 * mid[:, :, None]) + vein[None, None, :] * (0.55 * mid[:, :, None])
    vein_color = tuple(int(round(float(c))) for c in vein)
    for k in range(1, 8):
        yk = h * k / 8.0
        # 从主脉向两侧斜下方的细叶脉
        cv2.line(img, (int(w * 0.5), int(yk)), (int(w * 0.94), int(yk + h * 0.035)), vein_color, 1, cv2.LINE_AA)
        cv2.line(img, (int(w * 0.5), int(yk)), (int(w * 0.06), int(yk + h * 0.035)), vein_color, 1, cv2.LINE_AA)
    img += rng.normal(0.0, 2.2, size=(h, w, 1)).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_banana_texture(rgb01: tuple[float, float, float], size: tuple[int, int] = (768, 512)) -> np.ndarray:
    """香蕉果皮纹理：沿长度方向（u）两端褐/青、中间明黄，纵向棱线（v）。"""
    w, h = size
    rng = np.random.default_rng(88)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / max(w - 1, 1)
    v = yy / max(h - 1, 1)
    base = np.array(_solid_bgr(rgb01), dtype=np.float32)
    # 周向明暗：顶部受光略亮，底部略暗
    shade = 0.86 + 0.20 * np.cos(v * 2.0 * np.pi - 0.7)
    img = np.broadcast_to(base[None, None, :] * shade[:, :, None], (h, w, 3)).astype(np.float32).copy()
    # 纵向果棱（沿长度方向的暗线）
    for off in (0.20, 0.38, 0.62, 0.80):
        band = np.exp(-((v - off) ** 2) / (2.0 * 0.018 ** 2))
        img *= (1.0 - 0.18 * band[:, :, None])
    # 高光条
    hl = np.exp(-((v - 0.27) ** 2) / (2.0 * 0.055 ** 2))
    img += hl[:, :, None] * np.array([18.0, 20.0, 16.0], dtype=np.float32)
    # 两端：青绿->褐色果柄/花萼
    tip = np.clip((u - 0.88) / 0.10, 0.0, 1.0) + np.clip((0.10 - u) / 0.10, 0.0, 1.0)
    tip = np.clip(tip, 0.0, 1.0)[..., None]
    tip_col = np.array(_solid_bgr((0.36, 0.30, 0.16)), dtype=np.float32)
    img = img * (1.0 - tip) + tip_col[None, None, :] * tip
    img += rng.normal(0.0, 2.0, size=(h, w, 1)).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_ceramic_texture(rgb01: tuple[float, float, float], size: tuple[int, int] = (256, 512)) -> np.ndarray:
    """陶瓷杯壁纹理：竖向釉色渐变 + 中部柔和高光带。"""
    w, h = size
    img = make_gradient_side(rgb01, size=(w, h), top_shade=1.05, bottom_shade=0.80, noise=1.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    hl = np.exp(-((xx / max(w - 1, 1) - 0.32) ** 2) / (2.0 * 0.11 ** 2)) * (0.55 + 0.45 * np.exp(-((yy / max(h - 1, 1) - 0.35) ** 2) / 0.08))
    img = np.clip(img.astype(np.float32) + hl[:, :, None] * 30.0, 0, 255).astype(np.uint8)
    return img


def make_vase_texture(rgb01: tuple[float, float, float], size: tuple[int, int] = (256, 512)) -> np.ndarray:
    """花瓶釉面纹理：陶瓷渐变 + 口沿/底足压暗 + 两道细釉线。"""
    w, h = size
    img = make_ceramic_texture(rgb01, size=(w, h))
    img[:max(2, int(h * 0.035))] = np.clip(img[:max(2, int(h * 0.035))] * 0.82, 0, 255).astype(np.uint8)
    img[-max(2, int(h * 0.04)):] = np.clip(img[-max(2, int(h * 0.04)):] * 0.80, 0, 255).astype(np.uint8)
    for frac in (0.24, 0.66):
        y = int(h * frac)
        cv2.line(img, (0, y), (w, y), tuple(int(c * 0.78) for c in _solid_bgr(rgb01)), 2, cv2.LINE_AA)
        cv2.line(img, (0, y + 3), (w, y + 3), tuple(min(255, int(c * 1.12)) for c in _solid_bgr(rgb01)), 1, cv2.LINE_AA)
    return img


def make_pot_texture(size: tuple[int, int] = (256, 512)) -> np.ndarray:
    """陶土花盆纹理：赤陶渐变 + 横向拉坯纹。"""
    w, h = size
    img = make_gradient_side((0.62, 0.38, 0.27), size=(w, h), top_shade=1.10, bottom_shade=0.76, noise=2.0)
    for i in range(1, 7):
        y = int(h * i / 7)
        cv2.line(img, (0, y), (w, y), (84, 52, 38), 1, cv2.LINE_AA)
        cv2.line(img, (0, y + 2), (w, y + 2), (178, 122, 92), 1, cv2.LINE_AA)
    return img


def make_soil_texture(size: tuple[int, int] = (256, 512)) -> np.ndarray:
    """盆土纹理：深褐色 + 颗粒噪点。"""
    w, h = size
    rng = np.random.default_rng(7)
    img = np.zeros((h, w, 3), dtype=np.float32)
    img[:, :] = np.array([36, 48, 68], dtype=np.float32)
    img += rng.normal(0.0, 12.0, size=(h, w, 1)).astype(np.float32)
    for _ in range(90):
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.circle(img, (cx, cy), int(rng.integers(1, 4)), (46, 62, 86), -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def add_tri_outward(mesh: ProcMesh, pts, uvs, center) -> None:
    """按四面体中心自动校正三角形朝向：让法线背离 center。"""
    pts = [np.asarray(p, dtype=np.float64) for p in pts]
    n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    c = (pts[0] + pts[1] + pts[2]) / 3.0
    if float(np.dot(n, c - np.asarray(center, dtype=np.float64))) < 0:
        pts = [pts[0], pts[2], pts[1]]
        uvs = [uvs[0], uvs[2], uvs[1]]
    mesh.add_tri_unshared(pts, uvs)


def add_beveled_box(mesh: ProcMesh, x0: float, x1: float, y0: float, y1: float,
                    z0: float, z1: float, bevel: float,
                    uv_top: tuple[float, float, float, float] | None = None,
                    uv_side: tuple[float, float, float, float] | None = None,
                    uv_bottom: tuple[float, float, float, float] | None = None,
                    uv_chamfer: tuple[float, float, float, float] | None = None) -> None:
    """倒角盒体（6 个内缩主面 + 12 条棱倒角 + 8 个角三角），让边缘产生真实高光。

    倒角宽度 bevel 会被自动限制在最短边的 45% 以内；bevel<=0 时退化为普通 add_box。
    """
    b = float(bevel)
    b = min(b, 0.45 * min(x1 - x0, y1 - y0, z1 - z0))
    if b <= 1e-5:
        add_box(mesh, x0, x1, y0, y1, z0, z1, uv_top=uv_top, uv_side=uv_side, uv_bottom=uv_bottom)
        return
    rt = uv_top or (0.0, 0.0, 0.0, 0.0)
    rs = uv_side or rt
    rb = uv_bottom or rs
    rc = uv_chamfer or rs
    center = ((x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0)
    # 6 个主面（在原始外表面上向内缩进 b）
    mesh.add_quad_unshared([(x0 + b, y1, z0 + b), (x0 + b, y1, z1 - b),
                            (x1 - b, y1, z1 - b), (x1 - b, y1, z0 + b)], _uv_top(rt))
    mesh.add_quad_unshared([(x0 + b, y0, z0 + b), (x1 - b, y0, z0 + b),
                            (x1 - b, y0, z1 - b), (x0 + b, y0, z1 - b)], _uv_side(rb))
    mesh.add_quad_unshared([(x0 + b, y0 + b, z1), (x1 - b, y0 + b, z1),
                            (x1 - b, y1 - b, z1), (x0 + b, y1 - b, z1)], _uv_side(rs))
    mesh.add_quad_unshared([(x1 - b, y0 + b, z0), (x0 + b, y0 + b, z0),
                            (x0 + b, y1 - b, z0), (x1 - b, y1 - b, z0)], _uv_side(rs))
    mesh.add_quad_unshared([(x1, y0 + b, z1 - b), (x1, y0 + b, z0 + b),
                            (x1, y1 - b, z0 + b), (x1, y1 - b, z1 - b)], _uv_side(rs))
    mesh.add_quad_unshared([(x0, y0 + b, z0 + b), (x0, y0 + b, z1 - b),
                            (x0, y1 - b, z1 - b), (x0, y1 - b, z0 + b)], _uv_side(rs))
    # 沿 X 的 4 条棱
    for cy in (y0, y1):
        dy = b if cy == y0 else -b
        for cz in (z0, z1):
            dz = b if cz == z0 else -b
            pts = [(x0 + b, cy, cz + dz), (x1 - b, cy, cz + dz),
                   (x1 - b, cy + dy, cz), (x0 + b, cy + dy, cz)]
            mesh.add_quad_outward(pts, _uv_side(rc), center)
    # 沿 Y 的 4 条棱
    for cx in (x0, x1):
        dx = b if cx == x0 else -b
        for cz in (z0, z1):
            dz = b if cz == z0 else -b
            pts = [(cx + dx, y0 + b, cz), (cx + dx, y1 - b, cz),
                   (cx, y1 - b, cz + dz), (cx, y0 + b, cz + dz)]
            mesh.add_quad_outward(pts, _uv_side(rc), center)
    # 沿 Z 的 4 条棱
    for cx in (x0, x1):
        dx = b if cx == x0 else -b
        for cy in (y0, y1):
            dy = b if cy == y0 else -b
            pts = [(cx, cy + dy, z0 + b), (cx, cy + dy, z1 - b),
                   (cx + dx, cy, z1 - b), (cx + dx, cy, z0 + b)]
            mesh.add_quad_outward(pts, _uv_side(rc), center)
    # 8 个角三角
    tri_uvs = [(rc[0], rc[1]), (rc[2], rc[1]), (rc[2], rc[3])]
    for cx in (x0, x1):
        dx = b if cx == x0 else -b
        for cy in (y0, y1):
            dy = b if cy == y0 else -b
            for cz in (z0, z1):
                dz = b if cz == z0 else -b
                pts = [(cx, cy + dy, cz + dz), (cx + dx, cy, cz + dz), (cx + dx, cy + dy, cz)]
                add_tri_outward(mesh, pts, tri_uvs, center)


def add_rounded_rect_slab(mesh: ProcMesh, half_w: float, half_d: float, y0: float, y1: float,
                          corner_radius: float,
                          uv_top: tuple[float, float, float, float] | None = None,
                          uv_side: tuple[float, float, float, float] | None = None,
                          uv_bottom: tuple[float, float, float, float] | None = None,
                          segments_per_corner: int = 10) -> None:
    """圆角矩形桌板：平面 UV 顶面 + 圆角侧壁 + 底面（y1 为顶面，y0 为底面）。"""
    hw, hd = float(half_w), float(half_d)
    r = max(0.0, min(float(corner_radius), hw, hd))
    rt = uv_top or (0.0, 0.0, 1.0, 1.0)
    rs = uv_side or rt
    rb = uv_bottom or rs
    u0, v0, u1, v1 = rt

    def _top_uv(x: float, z: float) -> tuple[float, float]:
        return (u0 + (x + hw) / max(2.0 * hw, 1e-9) * (u1 - u0),
                v0 + (z + hd) / max(2.0 * hd, 1e-9) * (v1 - v0))

    seg = max(4, int(segments_per_corner))
    outline: list[tuple[float, float]] = []
    corners = [
        (hw - r, -hd + r, -0.5 * math.pi),
        (hw - r, hd - r, 0.0),
        (-hw + r, hd - r, 0.5 * math.pi),
        (-hw + r, -hd + r, math.pi),
    ]
    for cx, cz, a0 in corners:
        for k in range(seg + 1):
            a = a0 + (0.5 * math.pi) * k / float(seg)
            outline.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    n = len(outline)
    center = np.array([0.0, 0.5 * (y0 + y1), 0.0], dtype=np.float64)
    # 顶面 / 底面扇形三角化（重复顶点以保持平面法线硬边）
    ct = np.array([0.0, y1, 0.0], dtype=np.float64)
    cb = np.array([0.0, y0, 0.0], dtype=np.float64)
    for i in range(n):
        j = (i + 1) % n
        xi, zi = outline[i]
        xj, zj = outline[j]
        pts_t = [ct, np.array([xi, y1, zi]), np.array([xj, y1, zj])]
        uvs_t = [_top_uv(0.0, 0.0), _top_uv(xi, zi), _top_uv(xj, zj)]
        add_tri_outward(mesh, pts_t, uvs_t, center)
        pts_b = [cb, np.array([xi, y0, zi]), np.array([xj, y0, zj])]
        bu0, bv0, bu1, bv1 = rb
        uvs_b = [((bu0 + bu1) * 0.5, (bv0 + bv1) * 0.5),
                 (bu0, bv0), (bu1, bv0)]
        add_tri_outward(mesh, pts_b, uvs_b, center)
    # 侧壁：按周长分配 u，v 与顶/底对齐
    su0, sv0, su1, sv1 = rs
    perim = 0.0
    seg_len = []
    for i in range(n):
        xi, zi = outline[i]
        xj, zj = outline[(i + 1) % n]
        L = math.hypot(xj - xi, zj - zi)
        seg_len.append(L)
        perim += L
    perim = max(perim, 1e-9)
    acc = 0.0
    for i in range(n):
        j = (i + 1) % n
        xi, zi = outline[i]
        xj, zj = outline[j]
        ua = su0 + (su1 - su0) * (acc / perim)
        acc += seg_len[i]
        ub = su0 + (su1 - su0) * (acc / perim)
        pts = [np.array([xi, y0, zi]), np.array([xj, y0, zj]),
               np.array([xj, y1, zj]), np.array([xi, y1, zi])]
        uvs = [(ua, sv1), (ub, sv1), (ub, sv0), (ua, sv0)]
        mesh.add_quad_outward(pts, uvs, center)


def add_hardcover_book(mesh: ProcMesh, width: float, depth: float, height: float,
                       uv_top: tuple[float, float, float, float],
                       uv_page: tuple[float, float, float, float],
                       uv_cover: tuple[float, float, float, float],
                       uv_spine: tuple[float, float, float, float],
                       spine_segments: int = 14) -> None:
    """精装硬壳书（平放）：上下封面悬挑 + 内缩书芯 + 圆弧书脊。

    参考常见精装书 / 程序化 book 资产的几何拆法（封面厚度、书芯内缩、圆脊），
    而不是用一个倒角盒体把封皮和纸页混在一起：
    - 上下两块硬封面（略大于书芯），保留整幅封面贴图在最上层；
    - 中间书芯在 X 与 +Z 三个自由边内缩 page_inset，形成真实装订悬挑阴影；
    - -Z 侧为半椭圆弧面书脊，沿 X 拉伸，法线由共享顶点平滑过渡；
    - 书脊最外端严格落在 z=-depth/2，不扩大布局碰撞足迹。
    """
    w, d, h = float(width), float(depth), float(height)
    cover_t = min(0.28, max(0.12, 0.09 * h))
    cover_t = min(cover_t, 0.32 * h)
    spine_bulge = min(0.11 * d, 0.42 * h)
    page_inset = min(0.42, max(0.12, 0.035 * min(w, d)))
    x0, x1 = -w / 2.0, w / 2.0
    z0, z1 = -d / 2.0 + spine_bulge, d / 2.0
    # 上下硬封面（小倒角）
    b = min(0.075, 0.42 * cover_t)
    add_beveled_box(mesh, x0, x1, h - cover_t, h, z0, z1, bevel=b,
                    uv_top=uv_top, uv_side=uv_cover, uv_bottom=uv_cover, uv_chamfer=uv_cover)
    add_beveled_box(mesh, x0, x1, 0.0, cover_t, z0, z1, bevel=b,
                    uv_top=uv_cover, uv_side=uv_cover, uv_bottom=uv_cover, uv_chamfer=uv_cover)
    # 书芯（纸页块）：三个自由边内缩；上下略插入封面内避免接缝
    px0, px1 = x0 + page_inset, x1 - page_inset
    pz0, pz1 = z0 + 0.02, z1 - page_inset
    py0, py1 = cover_t - 0.03, h - cover_t + 0.03
    add_box(mesh, px0, px1, py0, py1, pz0, pz1,
            uv_top=uv_page, uv_side=uv_page, uv_bottom=uv_page)

    # 圆弧书脊：以 (y=h/2, z=z0) 为中心、z 向半轴 spine_bulge、y 向半轴 h/2 的半椭圆
    u0, v0, u1, v1 = uv_spine
    center = np.array([0.0, h / 2.0, z0], dtype=np.float64)
    seg = max(6, int(spine_segments))
    xs = (x0, x1)
    arcs: list[list[tuple[float, float, float]]] = []
    for phi in np.linspace(-math.pi / 2.0, math.pi / 2.0, seg + 1):
        y = h / 2.0 + 0.5 * h * math.sin(float(phi))
        z = z0 - spine_bulge * math.cos(float(phi))
        arcs.append([(x0, y, z), (x1, y, z)])
    # 共享顶点以保证书脊平滑法线（每端一圈）
    xv0: list[int] = []
    xv1: list[int] = []
    for k, pair in enumerate(arcs):
        vv = v1 - (v1 - v0) * (k / float(seg))
        xv0.append(mesh.add_vertex(pair[0], (u0, vv)))
        xv1.append(mesh.add_vertex(pair[1], (u1, vv)))
    for k in range(seg):
        a, b_, c, d_ = xv0[k], xv0[k + 1], xv1[k + 1], xv1[k]
        mesh.faces.append((a, b_, c))
        mesh.faces.append((a, c, d_))
    # 书脊两端封口（独立顶点，硬边）
    cap_uvs = [(u0, v0), (u1, v0), (u1, v1)]
    for x_end, k_order in ((x0, range(seg + 1)), (x1, range(seg + 1))):
        for k in range(seg):
            p_a = np.array([x_end, arcs[k][0][1], arcs[k][0][2]], dtype=np.float64)
            p_b = np.array([x_end, arcs[k + 1][0][1], arcs[k + 1][0][2]], dtype=np.float64)
            add_tri_outward(mesh, [np.array([x_end, h / 2.0, z0]), p_a, p_b], cap_uvs, center)


def add_cylinder_between(mesh: ProcMesh, p0, p1, radius: float, segments: int = 20,
                         uv_rect: tuple[float, float, float, float] = (0, 0, 0, 0)) -> None:
    """任意两点 p0->p1 之间的圆柱（带盖），用于笔记本转轴、鼠标滚轮等小部件。"""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-9:
        return
    n = axis / length
    ref = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    u0, v0, u1, v1 = uv_rect
    ring_b: list[int] = []
    ring_t: list[int] = []
    for i in range(segments + 1):
        th = 2.0 * math.pi * i / segments
        dirv = math.cos(th) * u + math.sin(th) * v
        s = i / segments
        us = u0 + (u1 - u0) * s
        ring_b.append(mesh.add_vertex(p0 + radius * dirv, (us, v1)))
        ring_t.append(mesh.add_vertex(p1 + radius * dirv, (us, v0)))
    mid = (p0 + p1) / 2.0
    for i in range(segments):
        quad = [p0 + radius * (math.cos(2 * math.pi * i / segments) * u + math.sin(2 * math.pi * i / segments) * v),
                p1 + radius * (math.cos(2 * math.pi * i / segments) * u + math.sin(2 * math.pi * i / segments) * v),
                p1 + radius * (math.cos(2 * math.pi * (i + 1) / segments) * u + math.sin(2 * math.pi * (i + 1) / segments) * v),
                p0 + radius * (math.cos(2 * math.pi * (i + 1) / segments) * u + math.sin(2 * math.pi * (i + 1) / segments) * v)]
        mesh.add_quad_outward(quad, _uv_side(uv_rect), mid)
    # 端盖（顶点独立，硬边）
    mid_uv = ((u0 + u1) / 2.0, (v0 + v1) / 2.0)
    ct = mesh.add_vertex(p1, mid_uv)
    cb = mesh.add_vertex(p0, mid_uv)
    top_ring = []
    bot_ring = []
    for i in range(segments):
        th = 2.0 * math.pi * i / segments
        dirv = math.cos(th) * u + math.sin(th) * v
        top_ring.append(mesh.add_vertex(p1 + radius * dirv, mid_uv))
        bot_ring.append(mesh.add_vertex(p0 + radius * dirv, mid_uv))
    for i in range(segments):
        j = (i + 1) % segments
        mesh.faces.append((ct, top_ring[i], top_ring[j]))
        mesh.faces.append((cb, bot_ring[j], bot_ring[i]))


def add_mouse(mesh: ProcMesh, width: float, depth: float, height: float,
              segments: int = 40, rings: int = 12,
              uv_rect: tuple[float, float, float, float] | None = None,
              wheel: bool = True) -> None:
    """鼠标外形：超椭圆平面轮廓 + 前低后高的圆顶 + 可选独立滚轮。

    底面 y=0，长轴沿 Z（+Z 为前端），高 3.5cm 左右；顶点共享以得到平滑着色，
    顶面 UV 用平面投影与俯拍裁图对齐（TL=(-x,-z)）。wheel=False 时生成无滚轮的
    整壳鹅卵石造型（如无滚轮的无线便携鼠标）。
    """
    a = float(width) / 2.0
    b = float(depth) / 2.0
    h = float(height)
    n_exp = 2.6

    def uv_of(x: float, z: float) -> tuple[float, float]:
        if uv_rect is None:
            return (0.0, 0.0)
        u0, v0, u1, v1 = uv_rect
        return (u0 + (x + a) / (2.0 * a) * (u1 - u0),
                v0 + (z + b) / (2.0 * b) * (v1 - v0))

    def boundary(th: float) -> tuple[float, float]:
        c, s = math.cos(th), math.sin(th)
        bx = a * math.copysign(abs(c) ** (2.0 / n_exp), c)
        bz = b * math.copysign(abs(s) ** (2.0 / n_exp), s)
        return bx, bz

    def surf_y(r: float, z_norm: float) -> float:
        prof = max(0.0, 1.0 - r * r) ** 0.60
        return h * prof * (1.0 - 0.12 * z_norm)

    # 顶面中心顶点
    top_center = mesh.add_vertex((0.0, h, 0.0), uv_of(0.0, 0.0))
    prev_ring: list[int] | None = None
    for ri in range(1, rings + 1):
        r = ri / float(rings)
        row: list[int] = []
        for si in range(segments):
            th = 2.0 * math.pi * si / segments
            bx, bz = boundary(th)
            x, z = r * bx, r * bz
            y = surf_y(r, z / b)
            row.append(mesh.add_vertex((x, y, z), uv_of(x, z)))
        if prev_ring is None:
            for si in range(segments):
                j = (si + 1) % segments
                mesh.faces.append((top_center, row[j], row[si]))
        else:
            for si in range(segments):
                j = (si + 1) % segments
                # 顶面朝外：外圈方向 × 周向（θ 增大）方向 -> +Y
                p0, p1 = prev_ring[si], prev_ring[j]
                p2, p3 = row[j], row[si]
                mesh.faces.append((p0, p1, p2))
                mesh.faces.append((p0, p2, p3))
        prev_ring = row

    # 底面（独立顶点，平面 y=0，法线 -Y）
    bot_center = mesh.add_vertex((0.0, 0.0, 0.0), uv_of(0.0, 0.0))
    bot_ring: list[int] = []
    for si in range(segments):
        th = 2.0 * math.pi * si / segments
        bx, bz = boundary(th)
        bot_ring.append(mesh.add_vertex((bx, 0.0, bz), uv_of(bx, bz)))
    for si in range(segments):
        j = (si + 1) % segments
        mesh.faces.append((bot_center, bot_ring[si], bot_ring[j]))

    # 滚轮：放在前部中线上，略微露出顶面
    if wheel:
        wheel_r = max(0.28, min(0.55, 0.12 * depth))
        wheel_len = max(0.7, min(1.3, 0.10 * width))
        zw = 0.30 * depth
        rw = min(0.95, abs(zw) / max(b, 1e-6))
        y_surf = surf_y(rw, zw / b)
        y_w = y_surf - 0.15 * wheel_r
        wheel_uv = (0.75, 0.5, 0.75, 0.5)
        add_cylinder_between(mesh, (-wheel_len / 2.0, y_w, zw), (wheel_len / 2.0, y_w, zw),
                             radius=wheel_r, segments=18, uv_rect=wheel_uv)


def add_earphone_case(mesh: ProcMesh, width: float, depth: float, height: float,
                      segments: int = 48, rings: int = 14,
                      uv_rect: tuple[float, float, float, float] | None = None,
                      exponent: float = 2.25) -> None:
    """无线耳机充电盒（鹅卵石造型）：对称超椭圆平面轮廓 + 扁圆顶，无滚轮/按键凸起。

    底部 y=0，长轴沿 X；顶面 UV 与俯拍裁图对齐（TL=(-x,-z)），与 mouse 的 UV 约定一致。
    与鼠标的关键区别：前后对称（没有前低后高的掌托斜坡），轮廓更接近椭圆（指数 2.25），
    整体为亮面烤漆外壳，配合高 Ns/高 Ks 材质产生真实镜面高光。
    """
    a = float(width) / 2.0
    b = float(depth) / 2.0
    h = float(height)
    n_exp = float(exponent)

    def uv_of(x: float, z: float) -> tuple[float, float]:
        if uv_rect is None:
            return (0.0, 0.0)
        u0, v0, u1, v1 = uv_rect
        return (u0 + (x + a) / (2.0 * a) * (u1 - u0),
                v0 + (z + b) / (2.0 * b) * (v1 - v0))

    def boundary(th: float) -> tuple[float, float]:
        c, s = math.cos(th), math.sin(th)
        bx = a * math.copysign(abs(c) ** (2.0 / n_exp), c)
        bz = b * math.copysign(abs(s) ** (2.0 / n_exp), s)
        return bx, bz

    def surf_y(r: float) -> float:
        # 略饱满的圆顶（指数 0.55 比抛物线更接近注塑外壳的椭圆截面）
        return h * max(0.0, 1.0 - r * r) ** 0.55

    top_center = mesh.add_vertex((0.0, h, 0.0), uv_of(0.0, 0.0))
    prev_ring: list[int] | None = None
    for ri in range(1, rings + 1):
        r = ri / float(rings)
        row: list[int] = []
        for si in range(segments):
            th = 2.0 * math.pi * si / segments
            bx, bz = boundary(th)
            x, z = r * bx, r * bz
            row.append(mesh.add_vertex((x, surf_y(r), z), uv_of(x, z)))
        if prev_ring is None:
            for si in range(segments):
                j = (si + 1) % segments
                mesh.faces.append((top_center, row[j], row[si]))
        else:
            for si in range(segments):
                j = (si + 1) % segments
                p0, p1 = prev_ring[si], prev_ring[j]
                p2, p3 = row[j], row[si]
                mesh.faces.append((p0, p1, p2))
                mesh.faces.append((p0, p2, p3))
        prev_ring = row

    # 底面（独立顶点，平面 y=0，法线 -Y）；侧壁由最近一圈顶面顶点与底面缝合
    bot_center = mesh.add_vertex((0.0, 0.0, 0.0), uv_of(0.0, 0.0))
    bot_ring: list[int] = []
    for si in range(segments):
        th = 2.0 * math.pi * si / segments
        bx, bz = boundary(th)
        bot_ring.append(mesh.add_vertex((bx, 0.0, bz), uv_of(bx, bz)))
    for si in range(segments):
        j = (si + 1) % segments
        mesh.faces.append((bot_center, bot_ring[si], bot_ring[j]))
    if prev_ring is not None:
        for si in range(segments):
            j = (si + 1) % segments
            # 外法向：最外圈顶面点 -> 底面点 的侧带，绕序保持与顶面一致
            mesh.faces.append((prev_ring[si], bot_ring[si], bot_ring[j]))
            mesh.faces.append((prev_ring[si], bot_ring[j], prev_ring[j]))


def _rounded_rect_outline(half_w: float, half_d: float, corner_radius: float,
                          segments_per_corner: int = 8) -> list[tuple[float, float]]:
    """圆角矩形平面轮廓点列（逆时针，从 +X,-Z 角开始）。"""
    hw, hd = float(half_w), float(half_d)
    r = max(0.0, min(float(corner_radius), hw, hd))
    seg = max(2, int(segments_per_corner))
    pts: list[tuple[float, float]] = []
    corners = [
        (hw - r, -hd + r, -0.5 * math.pi),
        (hw - r, hd - r, 0.0),
        (-hw + r, hd - r, 0.5 * math.pi),
        (-hw + r, -hd + r, math.pi),
    ]
    for cx, cz, a0 in corners:
        for k in range(seg + 1):
            a = a0 + 0.5 * math.pi * k / float(seg)
            pts.append((cx + r * math.cos(a), cz + r * math.sin(a)))
    return pts


def _stadium_outline(half_w: float, half_d: float, seg: int = 22) -> list[tuple[float, float]]:
    """胶囊（跑道/体育场）平面轮廓：两段半圆 + 两段直边。"""
    hw, hd = max(float(half_w), 1e-3), max(float(half_d), 1e-3)
    r = min(hw, hd)
    a = max(0.0, hw - r)
    seg = max(6, int(seg))
    pts: list[tuple[float, float]] = []
    # 右半圆：-pi/2 -> pi/2
    for k in range(seg + 1):
        ang = -0.5 * math.pi + math.pi * k / float(seg)
        pts.append((a + r * math.cos(ang), r * math.sin(ang)))
    # 上直边：(a, r) -> (-a, r)
    n_straight = max(2, seg // 3)
    for k in range(1, n_straight):
        t = k / float(n_straight)
        pts.append((a - 2.0 * a * t, r))
    # 左半圆：pi/2 -> 3pi/2
    for k in range(seg + 1):
        ang = 0.5 * math.pi + math.pi * k / float(seg)
        pts.append((-a + r * math.cos(ang), r * math.sin(ang)))
    # 下直边：(-a, -r) -> (a, -r)
    for k in range(1, n_straight):
        t = k / float(n_straight)
        pts.append((-a + 2.0 * a * t, -r))
    return pts


def _outline_loft(mesh: ProcMesh, outline: list[tuple[float, float]],
                  profile: list[tuple[float, float]],
                  uv_top: tuple[float, float, float, float],
                  uv_side: tuple[float, float, float, float],
                  uv_bottom: tuple[float, float, float, float]) -> None:
    """把平面闭合轮廓按 (y, 缩放系数) 剖面自下而上放样，并封闭顶/底盖。

    侧壁共享环顶点（倒角高光平滑），顶/底盖用独立顶点（平面硬边）；顶/底盖 UV
    按各自缩放后的平面包围盒铺满对应矩形，便于把俯拍裁图直接对齐到顶面。
    """
    if len(outline) < 3 or len(profile) < 2:
        return
    n = len(outline)
    ys = [float(p[0]) for p in profile]
    scales = [float(p[1]) for p in profile]
    if ys[0] > ys[-1]:
        ys, scales = ys[::-1], scales[::-1]
    y_bot, y_top = float(ys[0]), float(ys[-1])
    y_span = max(y_top - y_bot, 1e-9)
    acc_len = [0.0]
    for i in range(n):
        x0, z0 = outline[i]
        x1, z1 = outline[(i + 1) % n]
        acc_len.append(acc_len[-1] + math.hypot(x1 - x0, z1 - z0))
    perim = max(acc_len[-1], 1e-9)
    su0, sv0, su1, sv1 = uv_side
    rings: list[list[int]] = []
    ring_u: list[list[float]] = []
    ring_v: list[float] = []
    for y, s in zip(ys, scales):
        t = (y - y_bot) / y_span
        v = sv1 - (sv1 - sv0) * t
        ru = [su0 + (su1 - su0) * (acc_len[i] / perim) for i in range(n)]
        ring = [mesh.add_vertex((outline[i][0] * s, y, outline[i][1] * s), (ru[i], v))
                for i in range(n)]
        rings.append(ring)
        ring_u.append(ru)
        ring_v.append(v)
    body_center = np.array([0.0, 0.5 * (y_bot + y_top), 0.0], dtype=np.float64)
    for k in range(len(ys) - 1):
        s0, s1 = scales[k], scales[k + 1]
        yk0, yk1 = ys[k], ys[k + 1]
        for i in range(n):
            j = (i + 1) % n
            xi, zi = outline[i]
            xj, zj = outline[j]
            pts = [(xi * s0, yk0, zi * s0), (xj * s0, yk0, zj * s0),
                   (xj * s1, yk1, zj * s1), (xi * s1, yk1, zi * s1)]
            uvs = [(ring_u[k][i], ring_v[k]), (ring_u[k][j], ring_v[k]),
                   (ring_u[k + 1][j], ring_v[k + 1]), (ring_u[k + 1][i], ring_v[k + 1])]
            mesh.add_quad_outward(pts, uvs, body_center)
    # 顶/底盖：按各自缩放后的平面包围盒铺满 UV 矩形
    for is_top in (False, True):
        k = -1 if is_top else 0
        y, s = ys[k], scales[k]
        u0, v0, u1, v1 = uv_top if is_top else uv_bottom
        rxm = max(abs(x) for x, _z in outline) * max(abs(s), 1e-6)
        rzm = max(abs(z) for _x, z in outline) * max(abs(s), 1e-6)
        rxm, rzm = max(rxm, 1e-6), max(rzm, 1e-6)

        def cap_uv(px: float, pz: float) -> tuple[float, float]:
            return (u0 + (px / rxm * 0.5 + 0.5) * (u1 - u0),
                    v0 + (pz / rzm * 0.5 + 0.5) * (v1 - v0))

        cap_c = (u0 + 0.5 * (u1 - u0), v0 + 0.5 * (v1 - v0))
        orient_center = np.array([0.0, y - 1.0 if is_top else y + 1.0, 0.0], dtype=np.float64)
        for i in range(n):
            j = (i + 1) % n
            xi, zi = outline[i]
            xj, zj = outline[j]
            pts = [(0.0, y, 0.0), (xi * s, y, zi * s), (xj * s, y, zj * s)]
            uvs = [cap_c, cap_uv(xi * s, zi * s), cap_uv(xj * s, zj * s)]
            add_tri_outward(mesh, pts, uvs, orient_center)


def add_rounded_rect_loft(mesh: ProcMesh, half_w: float, half_d: float, corner_radius: float,
                          profile: list[tuple[float, float]],
                          uv_top: tuple[float, float, float, float],
                          uv_side: tuple[float, float, float, float],
                          uv_bottom: tuple[float, float, float, float],
                          segments_per_corner: int = 8) -> None:
    """圆角矩形轮廓放样（合盖笔记本底壳/上盖等薄板）：profile 为自下而上 (y, 缩放)。"""
    outline = _rounded_rect_outline(half_w, half_d, corner_radius, segments_per_corner)
    _outline_loft(mesh, outline, profile, uv_top, uv_side, uv_bottom)


def add_capsule_case(mesh: ProcMesh, width: float, depth: float, height: float,
                     uv_top: tuple[float, float, float, float],
                     uv_side: tuple[float, float, float, float],
                     uv_bottom: tuple[float, float, float, float],
                     segments: int = 22, profile_subdiv: int = 3) -> None:
    """胶囊/跑道形眼镜盒：圆角平面 + 鼓腹圆顶 + 平底，合盖缝由侧壁纹理表现。"""
    w = float(width)
    d = float(depth)
    h = float(height)
    hw = max(w, d) * 0.5
    hd = min(w, d) * 0.5
    prof = smooth_profile([
        (0.82, 0.0), (0.93, 0.035 * h), (0.985, 0.12 * h), (1.0, 0.28 * h),
        (1.0, 0.64 * h), (0.99, 0.80 * h), (0.955, 0.90 * h), (0.89, 0.96 * h),
        (0.78, 1.0 * h),
    ], subdiv=max(1, int(profile_subdiv)))
    # smooth_profile 输入/输出为 (半径, y)，放样剖面需要 (y, 缩放系数)
    prof_y_s = [(float(y), float(s)) for s, y in prof]
    outline = _stadium_outline(hw, hd, seg=max(6, int(segments)))
    _outline_loft(mesh, outline, prof_y_s, uv_top, uv_side, uv_bottom)


def add_pen(mesh: ProcMesh, length: float, radius: float,
            uv_body: tuple[float, float, float, float],
            uv_clip: tuple[float, float, float, float],
            uv_band: tuple[float, float, float, float],
            segments: int = 28, add_details: bool = True) -> None:
    """卧放的中性笔/签字笔：沿 X 轴，笔尖在 -X、按压端在 +X，底面贴 y=0。

    笔杆 UV 的 v 按俯视平面投影（v=0.5+0.5*sinθ）分配，使俯拍裁图可以直接
    铺到笔杆朝上的半圈表面（与鼠标顶面平面投影同一思路）；add_details 控制是否
    追加银色装饰环与顶部笔夹几何（已有俯拍贴图时这些细节由贴图表达）。
    """
    L = float(length)
    r = max(0.05, float(radius))
    seg = max(8, int(segments))
    # 沿笔长的半径系数剖面：(半径系数, x 占比)，0=笔尖，1=按压端
    prof = smooth_profile([
        (0.08, 0.0), (0.30, 0.012), (0.72, 0.030), (0.96, 0.060), (1.00, 0.105),
        (1.00, 0.275), (1.00, 0.455), (0.99, 0.600), (0.975, 0.790), (0.94, 0.900),
        (0.82, 0.955), (0.56, 0.975), (0.30, 0.990), (0.12, 0.997), (0.04, 1.0),
    ], subdiv=2)
    bu0, bv0, bu1, bv1 = uv_body
    rings: list[list[int]] = []
    ring_x: list[float] = []
    ring_su: list[float] = []
    for f, xf in prof:
        xf_c = max(0.0, min(1.0, float(xf)))
        x = -L * 0.5 + xf_c * L
        rf = max(0.02, float(f)) * r
        ring_x.append(x)
        ring_su.append(bu0 + (bu1 - bu0) * xf_c)
        row: list[int] = []
        for i in range(seg + 1):
            th = 2.0 * math.pi * i / float(seg)
            y = r + rf * math.cos(th)
            z = rf * math.sin(th)
            # 俯视平面投影：z ∈ [-rf, rf] 对应图像 v ∈ [0, 1]，俯拍裁图直接贴合上半圈
            v = bv0 + (bv1 - bv0) * (0.5 + 0.5 * math.sin(th))
            row.append(mesh.add_vertex((x, y, z), (ring_su[-1], v)))
        rings.append(row)
    for k in range(len(rings) - 1):
        center = np.array([0.5 * (ring_x[k] + ring_x[k + 1]), r, 0.0], dtype=np.float64)
        for i in range(seg):
            j = i + 1
            pts = [np.array(mesh.verts[rings[k][i]]), np.array(mesh.verts[rings[k][j]]),
                   np.array(mesh.verts[rings[k + 1][j]]), np.array(mesh.verts[rings[k + 1][i]])]
            uvs = [mesh.uvs[rings[k][i]], mesh.uvs[rings[k][j]],
                   mesh.uvs[rings[k + 1][j]], mesh.uvs[rings[k + 1][i]]]
            mesh.add_quad_outward(pts, uvs, center)
    # 首尾端盖（独立顶点，硬边）
    for k in (0, len(rings) - 1):
        x = ring_x[k]
        orient = np.array([x + (0.5 if k == 0 else -0.5), r, 0.0], dtype=np.float64)
        for i in range(seg):
            j = i + 1
            pts = [np.array([x, r, 0.0]), np.array(mesh.verts[rings[k][i]]),
                   np.array(mesh.verts[rings[k][j]])]
            uvs = [(ring_su[k], 0.5 * (bv0 + bv1)), mesh.uvs[rings[k][i]], mesh.uvs[rings[k][j]]]
            add_tri_outward(mesh, pts, uvs, orient)
    if add_details:
        # 金属装饰环（笔尖后方）
        add_cylinder_between(mesh, (-0.37 * L, r, 0.0), (-0.30 * L, r, 0.0),
                             radius=1.015 * r, segments=max(12, seg // 2), uv_rect=uv_band)
        # 笔夹（顶部细长条，略嵌进笔杆避免超出高度包围盒）
        add_beveled_box(mesh, 0.12 * L, 0.42 * L, r * 1.55, r * 1.99, -0.22 * r, 0.22 * r,
                        bevel=min(0.05, 0.25 * r), uv_top=uv_clip, uv_side=uv_clip,
                        uv_bottom=uv_clip, uv_chamfer=uv_clip)


def add_tissue_sheet(mesh: ProcMesh, y_top: float, slot_w: float, slot_d: float,
                     sheet_h: float, uv_rect: tuple[float, float, float, float],
                     cols: int = 8, rows: int = 6, phase: float = 0.0) -> None:
    """从纸巾盒开口抽出的褶皱纸巾（双面渲染，避免背面剔除导致消失）。"""
    grid: list[list[tuple[float, float, float]]] = []
    for r in range(rows + 1):
        t = r / float(rows)
        row: list[tuple[float, float, float]] = []
        widen = 0.72 + 0.55 * t
        for c in range(cols + 1):
            s = c / float(cols)
            sn = s - 0.5
            x = sn * slot_w * widen + 0.55 * t * t * math.sin(3.0 * math.pi * s + phase)
            y = y_top - 0.35 + t * (sheet_h + 0.35)
            z = (0.9 * math.sin(math.pi * t) * math.sin(math.pi * s + 0.6 * phase)
                 + 0.6 * t * math.sin(2.4 * math.pi * s + 1.2 * phase + 2.0 * t))
            row.append((x, y, z))
        grid.append(row)
    u0, v0, u1, v1 = uv_rect

    def uv(c: int, r: int) -> tuple[float, float]:
        u = u0 + (c / float(cols)) * (u1 - u0)
        v = v1 - (r / float(rows)) * (v1 - v0)
        return u, v

    for r in range(rows):
        for c in range(cols):
            a = grid[r][c]
            b = grid[r][c + 1]
            d = grid[r + 1][c]
            e = grid[r + 1][c + 1]
            uva, uvb, uvd, uve = uv(c, r), uv(c + 1, r), uv(c, r + 1), uv(c + 1, r + 1)
            # 正面
            mesh.add_tri_unshared([a, b, e], [uva, uvb, uve])
            mesh.add_tri_unshared([a, e, d], [uva, uve, uvd])
            # 反面
            mesh.add_tri_unshared([a, e, b], [uva, uve, uvb])
            mesh.add_tri_unshared([a, d, e], [uva, uvd, uve])


def add_cylinder(mesh: ProcMesh, cx: float, y0: float, cz: float, radius: float, height: float,
                 segments: int = 40, uv_rect: tuple[float, float, float, float] = (0, 0, 0, 0)) -> None:
    """平滑圆柱（侧面共享顶点，上下盖单独顶点）。底面中心 (cx, y0, cz)。"""
    r = float(radius)
    h = float(height)
    y1 = y0 + h
    u0, v0, u1, v1 = uv_rect
    ring_b: list[int] = []
    ring_t: list[int] = []
    for i in range(segments + 1):
        th = 2.0 * math.pi * i / segments
        x = cx + r * math.cos(th)
        z = cz + r * math.sin(th)
        # UV 必须限制在 uv_rect 内；否则会横向采样整张图集，把相邻纹理贴到圆柱上
        us = u0 + (u1 - u0) * (i / segments)
        ring_b.append(mesh.add_vertex((x, y0, z), (us, v1)))
        ring_t.append(mesh.add_vertex((x, y1, z), (us, v0)))
    for i in range(segments):
        i0, i1 = i, i + 1
        # 侧面四边形：底_i, 顶_i, 顶_{i+1}, 底_{i+1} -> 外法线
        mesh.faces.append((ring_b[i0], ring_t[i0], ring_t[i1]))
        mesh.faces.append((ring_b[i0], ring_t[i1], ring_b[i1]))
    u_c = 0.5 * (u0 + u1)
    v_c = 0.5 * (v0 + v1)
    cb = mesh.add_vertex((cx, y0, cz), (u_c, v_c))
    ct = mesh.add_vertex((cx, y1, cz), (u_c, v_c))
    # 顶盖：center, top_{i+1}, top_i -> +Y
    top_ring: list[int] = []
    for i in range(segments):
        th = 2.0 * math.pi * i / segments
        top_ring.append(mesh.add_vertex((cx + r * math.cos(th), y1, cz + r * math.sin(th)),
                                        (u_c, v_c)))
    bot_ring: list[int] = []
    for i in range(segments):
        th = 2.0 * math.pi * i / segments
        bot_ring.append(mesh.add_vertex((cx + r * math.cos(th), y0, cz + r * math.sin(th)),
                                        (u_c, v_c)))
    for i in range(segments):
        i0, i1 = i, (i + 1) % segments
        mesh.faces.append((ct, top_ring[i1], top_ring[i0]))
        mesh.faces.append((cb, bot_ring[i0], bot_ring[i1]))


def add_frustum(mesh: ProcMesh, cx: float, y0: float, cz: float,
                r_bottom: float, r_top: float, height: float,
                segments: int = 32, uv_rect: tuple[float, float, float, float] = (0, 0, 0, 0),
                cap_top: bool = True, cap_bottom: bool = True) -> None:
    """圆台（花盆等）：底面半径 r_bottom，顶面半径 r_top，底面中心 (cx,y0,cz)。"""
    y1 = y0 + height
    u0, v0, u1, v1 = uv_rect
    ring_b: list[int] = []
    ring_t: list[int] = []
    for i in range(segments + 1):
        th = 2.0 * math.pi * i / segments
        s = i / segments
        us = u0 + (u1 - u0) * s
        ring_b.append(mesh.add_vertex((cx + r_bottom * math.cos(th), y0, cz + r_bottom * math.sin(th)),
                                      (us, v1)))
        ring_t.append(mesh.add_vertex((cx + r_top * math.cos(th), y1, cz + r_top * math.sin(th)),
                                      (us, v0)))
    for i in range(segments):
        mesh.faces.append((ring_b[i], ring_t[i], ring_t[i + 1]))
        mesh.faces.append((ring_b[i], ring_t[i + 1], ring_b[i + 1]))
    if cap_top:
        ct = mesh.add_vertex((cx, y1, cz), ((u0 + u1) * 0.5, (v0 + v1) * 0.5))
        ring = [mesh.add_vertex((cx + r_top * math.cos(2 * math.pi * i / segments), y1,
                                 cz + r_top * math.sin(2 * math.pi * i / segments)),
                                ((u0 + u1) * 0.5, (v0 + v1) * 0.5)) for i in range(segments)]
        for i in range(segments):
            mesh.faces.append((ct, ring[(i + 1) % segments], ring[i]))
    if cap_bottom:
        cb = mesh.add_vertex((cx, y0, cz), ((u0 + u1) * 0.5, (v0 + v1) * 0.5))
        ring = [mesh.add_vertex((cx + r_bottom * math.cos(2 * math.pi * i / segments), y0,
                                 cz + r_bottom * math.sin(2 * math.pi * i / segments)),
                                ((u0 + u1) * 0.5, (v0 + v1) * 0.5)) for i in range(segments)]
        for i in range(segments):
            mesh.faces.append((cb, ring[i], ring[(i + 1) % segments]))


def smooth_profile(profile: list[tuple[float, float]], subdiv: int = 3) -> list[tuple[float, float]]:
    """Catmull-Rom 细分旋转体轮廓 (r, y)，消除花瓶/瓶身节点间的折线感。"""
    if len(profile) < 2 or subdiv <= 1:
        return list(profile)
    pts = np.asarray(profile, dtype=np.float64)
    n = len(pts)
    out: list[tuple[float, float]] = []
    for i in range(n - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(n - 1, i + 2)]
        for s in range(subdiv):
            t = s / float(subdiv)
            t2, t3 = t * t, t * t * t
            q = 0.5 * ((2.0 * p1) + (-p0 + p2) * t +
                       (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 +
                       (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
            r = max(float(q[0]), 0.05 * max(float(p1[0]), float(p2[0])))
            y = float(q[1])
            lo, hi = min(float(p1[1]), float(p2[1])), max(float(p1[1]), float(p2[1]))
            y = min(max(y, lo), hi)
            out.append((r, y))
    out.append((float(pts[-1, 0]), float(pts[-1, 1])))
    return out


def add_lathe(mesh: ProcMesh, cx: float, cz: float, profile: list[tuple[float, float]],
              segments: int = 36, uv_rect: tuple[float, float, float, float] = (0, 0, 0, 0),
              flip: bool = False) -> None:
    """旋转体（花瓶/瓶子等）：profile 为自下而上的 (半径, y) 列表，共享环顶点平滑着色。"""
    if len(profile) < 2:
        return
    u0, v0, u1, v1 = uv_rect
    arc = [0.0]
    for k in range(1, len(profile)):
        dr = profile[k][0] - profile[k - 1][0]
        dy = profile[k][1] - profile[k - 1][1]
        arc.append(arc[-1] + math.hypot(dr, dy))
    total = max(arc[-1], 1e-6)
    rings: list[list[int]] = []
    for k, (r, y) in enumerate(profile):
        vk = v1 - (v1 - v0) * (arc[k] / total)  # 底部贴纹理下方，顶部贴上方
        ring: list[int] = []
        for i in range(segments + 1):
            th = 2.0 * math.pi * i / segments
            u = u0 + (u1 - u0) * (i / segments)
            ring.append(mesh.add_vertex((cx + r * math.cos(th), y, cz + r * math.sin(th)), (u, vk)))
        rings.append(ring)
    for k in range(len(profile) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(segments):
            a, b, c, d = r0[i], r0[i + 1], r1[i + 1], r1[i]
            if not flip:  # 外表面：底_i, 顶_i, 顶_{i+1} / 底_i, 顶_{i+1}, 底_{i+1}
                mesh.faces.append((a, d, c))
                mesh.faces.append((a, c, b))
            else:         # 内表面（法线朝轴心）
                mesh.faces.append((a, c, d))
                mesh.faces.append((a, b, c))


def add_disk(mesh: ProcMesh, cx: float, cz: float, radius: float, y: float,
             segments: int = 36, uv_center: tuple[float, float] = (0.5, 0.5),
             up: bool = True) -> None:
    """水平圆盘封口（up=True 朝 +Y，up=False 朝 -Y）。"""
    c = mesh.add_vertex((cx, y, cz), uv_center)
    ring: list[int] = []
    for i in range(segments):
        th = 2.0 * math.pi * i / segments
        ring.append(mesh.add_vertex((cx + radius * math.cos(th), y, cz + radius * math.sin(th)), uv_center))
    for i in range(segments):
        i0, i1 = i, (i + 1) % segments
        if up:
            mesh.faces.append((c, ring[i1], ring[i0]))
        else:
            mesh.faces.append((c, ring[i0], ring[i1]))


def add_textured_disk_top(mesh: ProcMesh, cx: float, cz: float, radius: float, y: float,
                          uv_rect: tuple[float, float, float, float], full_radius: float,
                          segments: int = 96) -> None:
    """圆桌顶面纹理圆盘：按俯拍世界平面投影铺 UV（u 沿 +X，v 沿 +Z），法线 +Y。"""
    u0, v0, u1, v1 = uv_rect
    fr = max(float(full_radius), 1e-6)

    def plan_uv(px: float, pz: float) -> tuple[float, float]:
        return (u0 + (px + fr) / (2.0 * fr) * (u1 - u0),
                v0 + (pz + fr) / (2.0 * fr) * (v1 - v0))

    c_uv = plan_uv(cx, cz)
    c_idx = mesh.add_vertex((cx, y, cz), c_uv)
    ring: list[int] = []
    for i in range(segments):
        th = 2.0 * math.pi * i / segments
        px = cx + radius * math.cos(th)
        pz = cz + radius * math.sin(th)
        ring.append(mesh.add_vertex((px, y, pz), plan_uv(px, pz)))
    for i in range(segments):
        i0, i1 = i, (i + 1) % segments
        mesh.faces.append((c_idx, ring[i1], ring[i0]))  # 从 +Y 看逆时针 -> 法线 +Y


def _add_round_desk(shape_style: dict[str, Any], dims: dict[str, Any], top_img: np.ndarray,
                    mesh_kd: tuple[float, float, float]) -> dict[str, Any]:
    """圆形桌面：倒角圆盘桌面 + 近桌沿四根方形镀铬金属腿（或中柱圆盘底座）+ 俯拍贴图圆面。"""
    D = float(dims["width"])
    R = D / 2.0
    T = float(dims.get("thickness", 3.0))
    H = float(dims.get("height", 75.0))
    bevel = min(float(shape_style.get("bevel_cm", 0.5)), 0.35 * T, 0.05 * R)
    bevel = max(0.05, bevel)
    seg = max(48, int(shape_style.get("desk_segments", 96)))
    leg_style = str(shape_style.get("leg_style", shape_style.get("table_leg_style", "pedestal"))).lower()
    metal_legs = leg_style in ("legs", "four_legs", "4legs", "square_legs", "chrome_legs")
    top_h = 1024
    top_w = 1024
    # 图集布局：[顶面俯拍贴图 | 桌面侧壁纯色 | 金属腿拉丝高光条]
    atlas = Atlas(top_w + (384 if metal_legs else 256), top_h)
    top_rect = atlas.place(top_img, (0, 0, top_w, top_h))
    side_rect = atlas.solid(mesh_kd, (top_w, 0, top_w + 256, top_h))
    metal_rect = (atlas.place(make_brushed_metal_texture(), (top_w + 256, 0, top_w + 384, top_h))
                  if metal_legs else side_rect)
    mesh = ProcMesh()
    # 顶面圆盘：内缩 bevel，外沿圆角倒角与柱面共享环顶点 -> 轮廓平滑高光
    add_textured_disk_top(mesh, 0.0, 0.0, R - bevel, 0.0, top_rect, full_radius=R, segments=seg)
    profile = [
        (R - bevel, -T),
        (R - 0.18 * bevel, -T + 0.30 * bevel),
        (R, -T + 0.75 * bevel),
        (R, -0.75 * bevel),
        (R - 0.18 * bevel, -0.30 * bevel),
        (R - bevel, 0.0),
    ]
    add_lathe(mesh, 0.0, 0.0, profile, segments=seg, uv_rect=side_rect)
    # 底面圆盘（朝 -Y，硬边封口）
    uvc = ((side_rect[0] + side_rect[2]) * 0.5, (side_rect[1] + side_rect[3]) * 0.5)
    add_disk(mesh, 0.0, 0.0, R - bevel, -T, segments=seg, uv_center=uvc, up=False)

    if metal_legs:
        # 方形镀铬管腿贴近桌沿布置：俯视斜拍时能从桌沿下方露出，与实拍金属方管一致。
        # 截面按径向/切向对齐，控制中心半径使外角不超出桌沿半径 R。
        s_raw = shape_style.get("leg_size_cm")
        if s_raw is None:
            leg_side = max(2.2, min(4.0, 0.0375 * D))
        else:
            leg_side = float(s_raw)
        leg_side = max(1.2, min(leg_side, 0.24 * R))
        half = 0.5 * leg_side
        # 外角半径 sqrt((r + half)^2 + half^2) <= R - margin  =>  中心半径上限
        max_center = math.sqrt(max((R - 0.05) ** 2 - half * half, 1.0)) - half
        max_center = max(0.05 * R, max_center)
        ring_raw = shape_style.get("leg_ring_frac")
        ring_frac = 0.96 if ring_raw is None else max(0.30, min(1.0, float(ring_raw)))
        foot_ring_raw = shape_style.get("leg_foot_ring_frac")
        foot_ring_frac = ring_frac if foot_ring_raw is None else max(0.30, min(1.0, float(foot_ring_raw)))
        top_ring = min(max_center, max(0.05 * R, ring_frac * R))
        foot_ring = min(max_center, max(0.05 * R, foot_ring_frac * R))
        az_raw = shape_style.get("leg_azimuth_deg")
        az = math.radians(45.0 if az_raw is None else float(az_raw))
        foot_az_off_raw = shape_style.get("leg_foot_azimuth_offset_deg")
        foot_az_off = math.radians(0.0 if foot_az_off_raw is None else float(foot_az_off_raw))
        if H > T + 0.5:
            leg_top_y = -T + min(0.35, 0.40 * T)  # 腿顶略嵌入桌板，避免顶盖共面闪烁
            for k in range(4):
                ang = az + k * math.pi * 0.5
                foot_ang = ang + foot_az_off
                tx, tz = top_ring * math.cos(ang), top_ring * math.sin(ang)
                fcx, fcz = foot_ring * math.cos(foot_ang), foot_ring * math.sin(foot_ang)
                add_square_tube_leg(mesh, (tx, leg_top_y, tz), (fcx, -H, fcz), leg_side, metal_rect)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": shape_style.get("color", (0.55, 0.42, 0.30)),
                "ks": float(shape_style.get("ks", 0.20)), "ns": float(shape_style.get("ns", 40.0))}

    # 单柱中脚 + 圆盘底座（常见圆形餐桌/会议桌结构）
    col_r = max(2.8, min(0.16 * R, 0.055 * D))
    foot_t = min(3.2, max(1.8, 0.35 * max(H - T, 1.0)))
    foot_r = min(0.56 * R, max(10.0, 0.30 * D))
    add_cylinder(mesh, 0.0, -H, 0.0, foot_r, foot_t, segments=max(48, seg // 2), uv_rect=side_rect)
    col_h = max(1.0, H - T - foot_t)
    add_cylinder(mesh, 0.0, -T - col_h, 0.0, col_r, col_h, segments=32, uv_rect=side_rect)
    # 柱顶/柱脚小圆环过渡（细圆台），让桌面下方有真实承托
    add_cylinder(mesh, 0.0, -T - 2.2, 0.0, col_r * 1.65, 2.2, segments=32, uv_rect=side_rect)
    add_cylinder(mesh, 0.0, -H + foot_t, 0.0, col_r * 1.45, 1.6, segments=32, uv_rect=side_rect)
    return {"mesh": mesh, "atlas": atlas.img,
            "kd": shape_style.get("color", (0.55, 0.42, 0.30)),
            "ks": float(shape_style.get("ks", 0.06)), "ns": float(shape_style.get("ns", 12.0))}


def add_leaf(mesh: ProcMesh, origin: tuple[float, float, float], dir_x: float, dir_z: float,
             reach_x: float, reach_z: float, peak_y: float, width: float,
             uv_rect: tuple[float, float, float, float], rows: int = 7, cols: int = 3,
             cup: float = 0.45) -> None:
    """一片拱起并下弯的叶片（双面），起点 origin，沿 (dir_x,dir_z) 水平伸展到可达 x/z 半径。"""
    ox, oy, oz = origin
    perp_x, perp_z = -dir_z, dir_x
    u0, v0, u1, v1 = uv_rect
    grid: list[list[tuple[float, float, float]]] = []
    for r in range(rows + 1):
        t = r / float(rows)
        radial = t ** 0.86
        x = ox + dir_x * reach_x * radial
        z = oz + dir_z * reach_z * radial
        y = oy + (peak_y - oy) * math.sin(math.pi * 0.60 * t)
        prof = math.sin(math.pi * t) ** 0.55 if 0.0 < t < 1.0 else 0.0
        halfw = width * 0.5 * max(0.10, prof)
        row: list[tuple[float, float, float]] = []
        for c in range(cols + 1):
            s = (c / float(cols)) * 2.0 - 1.0
            px = x + perp_x * halfw * s
            pz = z + perp_z * halfw * s
            py = y - cup * halfw * (s * s) - 0.12 * halfw * prof * abs(s)
            row.append((px, py, pz))
        grid.append(row)

    def uv(c: int, r: int) -> tuple[float, float]:
        return (u0 + (c / float(cols)) * (u1 - u0),
                v1 - (r / float(rows)) * (v1 - v0))

    for r in range(rows):
        for c in range(cols):
            a, b = grid[r][c], grid[r][c + 1]
            d, e = grid[r + 1][c], grid[r + 1][c + 1]
            uva, uvb, uvd, uve = uv(c, r), uv(c + 1, r), uv(c, r + 1), uv(c + 1, r + 1)
            mesh.add_tri_unshared([a, b, e], [uva, uvb, uve])
            mesh.add_tri_unshared([a, e, d], [uva, uve, uvd])
            mesh.add_tri_unshared([a, e, b], [uva, uve, uvb])
            mesh.add_tri_unshared([a, d, e], [uva, uvd, uve])


def add_banana(mesh: ProcMesh, width: float, depth: float, height: float,
               segments_len: int = 28, segments_around: int = 18,
               uv_rect: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
               offset_x: float = 0.0, offset_z: float = 0.0, yaw_deg: float = 0.0) -> None:
    """月牙形香蕉：沿 X 轴长度 width、在 XZ 平面弯曲 depth、竖直截面高 height（底面 y=0）。"""
    w, d, h = float(width), float(depth), float(height)
    u0, v0, u1, v1 = uv_rect
    yaw = math.radians(float(yaw_deg))
    cy, sy = math.cos(yaw), math.sin(yaw)

    def xf(p: np.ndarray) -> np.ndarray:
        x, z = float(p[0]), float(p[2])
        return np.array([x * cy + z * sy + offset_x, p[1], -x * sy + z * cy + offset_z],
                        dtype=np.float64)

    def center(t: float) -> np.ndarray:
        x = (t - 0.5) * 0.94 * w
        z = 0.44 * d * ((2.0 * t - 1.0) ** 2 - 0.5)
        return np.array([x, 0.0, z], dtype=np.float64)

    def tangent(t: float) -> np.ndarray:
        e = 1e-3
        tv = center(min(1.0, t + e)) - center(max(0.0, t - e))
        n = float(np.linalg.norm(tv))
        if n < 1e-9:
            return np.array([1.0, 0.0, 0.0])
        return tv / n

    rings: list[list[int]] = []
    centers3: list[np.ndarray] = []
    for i in range(segments_len + 1):
        t = i / float(segments_len)
        c = center(t)
        tan = tangent(t)
        side = np.array([tan[2], 0.0, -tan[0]], dtype=np.float64)
        side /= max(float(np.linalg.norm(side)), 1e-9)
        prof = math.sin(math.pi * t) ** 0.42 if 0.0 < t < 1.0 else 0.0
        prof = max(0.08, prof)
        ry = 0.5 * h * prof * (0.78 + 0.22 * math.sin(math.pi * t))
        rs = 0.21 * d * prof * (0.80 + 0.20 * math.sin(math.pi * t))
        c3 = c + np.array([0.0, ry, 0.0])
        centers3.append(xf(c3))
        row: list[int] = []
        for j in range(segments_around + 1):
            phi = 2.0 * math.pi * j / segments_around
            p = c3 + np.array([0.0, ry * math.cos(phi), 0.0]) + side * (rs * math.sin(phi))
            p[1] = max(0.0, p[1])
            s = j / float(segments_around)
            row.append(mesh.add_vertex(xf(p), (u0 + (u1 - u0) * t, v0 + (v1 - v0) * s)))
        rings.append(row)
    for i in range(segments_len):
        for j in range(segments_around):
            a, b = rings[i][j], rings[i][j + 1]
            d1, e1 = rings[i + 1][j], rings[i + 1][j + 1]
            mesh.faces.append((a, d1, e1))
            mesh.faces.append((a, e1, b))
    # 两端封口（很小的锥面）
    for idx, rev in ((0, True), (segments_len, False)):
        c_idx = mesh.add_vertex(tuple(centers3[idx]), ((u0 + u1) * 0.5, (v0 + v1) * 0.5))
        row = rings[idx]
        for j in range(segments_around):
            a, b = row[j], row[j + 1]
            mesh.faces.append((c_idx, b, a) if rev else (c_idx, a, b))


def add_keyboard_keys(mesh: ProcMesh, width: float, depth: float, base_top: float, top_y: float,
                      uv_top_rect: tuple[float, float, float, float],
                      uv_key_side: tuple[float, float, float, float]) -> None:
    """在键盘底座顶面生成 3D 键帽（与 make_keyboard_texture(full=True) 的分数网格对齐）。"""
    w, d = float(width), float(depth)
    mx, my = 0.045 * w, 0.075 * d
    usable_w, usable_d = w - 2 * mx, d - 2 * my
    cw = usable_w / KEYBOARD_COLS
    ch = usable_d / KEYBOARD_ROWS
    u0, v0, u1, v1 = uv_top_rect
    suv = _uv_side(uv_key_side)
    for r, c, span in keyboard_key_cells():
        cell_x0 = -w / 2.0 + mx + c * cw
        cell_x1 = cell_x0 + span * cw
        cell_z0 = -d / 2.0 + my + r * ch
        cell_z1 = cell_z0 + ch
        gx, gz = 0.10 * cw, 0.14 * ch
        x0, x1 = cell_x0 + gx, cell_x1 - gx
        z0, z1 = cell_z0 + gz, cell_z1 - gz
        if x1 - x0 < 0.12 or z1 - z0 < 0.12:
            continue
        yb, yt = base_top, top_y
        # 纹理像素分数范围（图像上方 = 后方 -Z）
        fx0 = (x0 + w / 2.0) / w
        fx1 = (x1 + w / 2.0) / w
        fy0 = (z0 + d / 2.0) / d
        fy1 = (z1 + d / 2.0) / d
        tu0, tu1 = u0 + fx0 * (u1 - u0), u0 + fx1 * (u1 - u0)
        tv0, tv1 = v0 + fy0 * (v1 - v0), v0 + fy1 * (v1 - v0)
        A = (x0, yb, z0); B = (x1, yb, z0); C = (x1, yb, z1); D = (x0, yb, z1)
        E = (x0, yt, z0); F = (x1, yt, z0); G = (x1, yt, z1); H = (x0, yt, z1)
        # 顶面：TL(-x,-z) -> (tu0,tv0)
        mesh.add_quad_unshared([E, H, G, F], [(tu0, tv0), (tu0, tv1), (tu1, tv1), (tu1, tv0)])
        mesh.add_quad_unshared([D, C, G, H], suv)  # +Z
        mesh.add_quad_unshared([B, A, E, F], suv)  # -Z
        mesh.add_quad_unshared([C, B, F, G], suv)  # +X
        mesh.add_quad_unshared([A, D, H, E], suv)  # -X


def add_torus_arc(mesh: ProcMesh, cx: float, cy: float, cz: float, radius: float, tube_r: float,
                  theta0: float, theta1: float, steps: int = 10, tube_seg: int = 8,
                  uv_rect: tuple[float, float, float, float] = (0, 0, 0, 0)) -> None:
    """X-Y 平面内的圆弧把手（圆管截面），用于马克杯手柄。"""
    u0, v0, u1, v1 = uv_rect
    centers: list[np.ndarray] = []
    for i in range(steps + 1):
        th = theta0 + (theta1 - theta0) * i / steps
        centers.append(np.array([cx + radius * math.cos(th), cy + radius * math.sin(th), cz]))
    for i in range(steps):
        th0 = theta0 + (theta1 - theta0) * i / steps
        th1 = theta0 + (theta1 - theta0) * (i + 1) / steps
        for j in range(tube_seg):
            ph0 = 2.0 * math.pi * j / tube_seg
            ph1 = 2.0 * math.pi * (j + 1) / tube_seg

            def ring_pt(idx: int, ph: float) -> np.ndarray:
                th = th0 if idx == 0 else th1
                tan = np.array([-math.sin(th), math.cos(th), 0.0])
                e1 = np.array([0.0, 0.0, 1.0])
                e2 = np.cross(tan, e1)
                e2 /= max(float(np.linalg.norm(e2)), 1e-9)
                c = centers[i if idx == 0 else i + 1]
                return c + tube_r * (math.cos(ph) * e1 + math.sin(ph) * e2)

            p00, p01 = ring_pt(0, ph0), ring_pt(0, ph1)
            p10, p11 = ring_pt(1, ph0), ring_pt(1, ph1)
            mid = (centers[i] + centers[i + 1]) * 0.5
            ua = u0 + (u1 - u0) * (i / steps)
            ub = u0 + (u1 - u0) * ((i + 1) / steps)
            va = v0 + (v1 - v0) * (j / tube_seg)
            vb = v0 + (v1 - v0) * ((j + 1) / tube_seg)
            mesh.add_quad_outward([p00, p10, p11, p01],
                                  [(ua, va), (ub, va), (ub, vb), (ua, vb)], mid)


def add_mug(mesh: ProcMesh, radius: float, height: float, segments: int = 48,
            uv_wall: tuple[float, float, float, float] = (0, 0, 0, 0),
            uv_inner: tuple[float, float, float, float] = (0, 0, 0, 0)) -> None:
    """带内腔、杯口厚度与把手的马克杯（底面中心原点，底面 y=0）。"""
    r, h = float(radius), float(height)
    ri = r * 0.86
    # 外壁（共享顶点、平滑着色）
    ring_b: list[int] = []
    ring_t: list[int] = []
    for i in range(segments + 1):
        th = 2.0 * math.pi * i / segments
        s = i / segments
        u = uv_wall[0] + (uv_wall[2] - uv_wall[0]) * s
        ring_b.append(mesh.add_vertex((r * math.cos(th), 0.0, r * math.sin(th)), (u, uv_wall[3])))
        ring_t.append(mesh.add_vertex((r * math.cos(th), h, r * math.sin(th)), (u, uv_wall[1])))
    for i in range(segments):
        mesh.faces.append((ring_b[i], ring_t[i], ring_t[i + 1]))
        mesh.faces.append((ring_b[i], ring_t[i + 1], ring_b[i + 1]))
    # 外底盖 (-Y)
    cb = mesh.add_vertex((0.0, 0.0, 0.0), ((uv_wall[0] + uv_wall[2]) * 0.5, (uv_wall[1] + uv_wall[3]) * 0.5))
    base_ring = [mesh.add_vertex((r * math.cos(2 * math.pi * i / segments), 0.0,
                                  r * math.sin(2 * math.pi * i / segments)),
                                 ((uv_wall[0] + uv_wall[2]) * 0.5, (uv_wall[1] + uv_wall[3]) * 0.5))
                 for i in range(segments)]
    for i in range(segments):
        mesh.faces.append((cb, base_ring[i], base_ring[(i + 1) % segments]))
    # 杯口圆环（+Y，外半径 r 与内半径 ri 之间）
    for i in range(segments):
        th0 = 2.0 * math.pi * i / segments
        th1 = 2.0 * math.pi * (i + 1) / segments
        p0 = (r * math.cos(th0), h, r * math.sin(th0))
        p1 = (r * math.cos(th1), h, r * math.sin(th1))
        q0 = (ri * math.cos(th0), h, ri * math.sin(th0))
        q1 = (ri * math.cos(th1), h, ri * math.sin(th1))
        s0, s1 = i / float(segments), (i + 1) / float(segments)
        uva = (uv_wall[0] + (uv_wall[2] - uv_wall[0]) * s0, uv_wall[1])
        uvb = (uv_wall[0] + (uv_wall[2] - uv_wall[0]) * s1, uv_wall[1])
        uvq0 = (uv_wall[0] + (uv_wall[2] - uv_wall[0]) * s0, uv_wall[1] + 0.015)
        uvq1 = (uv_wall[0] + (uv_wall[2] - uv_wall[0]) * s1, uv_wall[1] + 0.015)
        mesh.add_quad_outward([q0, q1, p1, p0], [uvq0, uvq1, uvb, uva], (0.0, h - 1.0, 0.0))
    # 内壁（法线朝轴心）
    y_in = min(0.8, h * 0.15)
    ib: list[int] = []
    it: list[int] = []
    for i in range(segments + 1):
        th = 2.0 * math.pi * i / segments
        s = i / segments
        u = uv_inner[0] + (uv_inner[2] - uv_inner[0]) * s
        ib.append(mesh.add_vertex((ri * math.cos(th), y_in, ri * math.sin(th)), (u, uv_inner[3])))
        it.append(mesh.add_vertex((ri * math.cos(th), h - 0.02, ri * math.sin(th)), (u, uv_inner[1])))
    for i in range(segments):
        # 与圆柱相反的绕序 -> 法线指向内
        mesh.faces.append((ib[i], ib[i + 1], it[i + 1]))
        mesh.faces.append((ib[i], it[i + 1], it[i]))
    # 内底（+Y）
    ci = mesh.add_vertex((0.0, y_in, 0.0), ((uv_inner[0] + uv_inner[2]) * 0.5, (uv_inner[1] + uv_inner[3]) * 0.5))
    in_ring = [mesh.add_vertex((ri * math.cos(2 * math.pi * i / segments), y_in,
                                ri * math.sin(2 * math.pi * i / segments)),
                               ((uv_inner[0] + uv_inner[2]) * 0.5, (uv_inner[1] + uv_inner[3]) * 0.5))
               for i in range(segments)]
    for i in range(segments):
        mesh.faces.append((ci, in_ring[(i + 1) % segments], in_ring[i]))
    # 手柄：位于 +X 侧（含在 footprint 直径内）
    tube_r = max(0.24, min(0.55, 0.13 * r))
    R = max(0.35 * r, r * 0.45 - max(0.0, tube_r - 0.13 * r))
    add_torus_arc(mesh, cx=r * 0.42, cy=0.52 * h, cz=0.0, radius=R, tube_r=tube_r,
                  theta0=-math.pi * 0.5, theta1=math.pi * 0.5, steps=16, tube_seg=10,
                  uv_rect=uv_wall)


def add_ellipsoid(mesh: ProcMesh, cx: float, y0: float, cz: float,
                  rx: float, ry: float, rz: float,
                  segments: int = 32, rings: int = 14) -> None:
    """平滑椭球，底面位于 y=y0（球心 y=y0+ry）。"""
    cy = y0 + ry
    # 中间纬度环：lat 从 -pi/2 + step 到 pi/2 - step
    ring_ids: list[list[int]] = []
    lats: list[float] = []
    for r_i in range(1, rings):
        lat = -math.pi / 2.0 + math.pi * r_i / rings
        lats.append(lat)
        row: list[int] = []
        for s_i in range(segments + 1):
            lon = 2.0 * math.pi * s_i / segments
            x = cx + rx * math.cos(lat) * math.cos(lon)
            y = cy + ry * math.sin(lat)
            z = cz + rz * math.cos(lat) * math.sin(lon)
            u = s_i / segments
            v = 1.0 - (lat + math.pi / 2.0) / math.pi
            row.append(mesh.add_vertex((x, y, z), (u, v)))
        ring_ids.append(row)
    bottom = mesh.add_vertex((cx, y0, cz), (0.5, 1.0))
    top = mesh.add_vertex((cx, y0 + 2.0 * ry, cz), (0.5, 0.0))
    # 底极三角扇：pole, ring_j, ring_{j+1}
    for j in range(segments):
        mesh.faces.append((bottom, ring_ids[0][j], ring_ids[0][j + 1]))
    # 中间四边形：P(i,j), P(i+1,j), P(i+1,j+1), P(i,j+1)
    for i in range(len(ring_ids) - 1):
        for j in range(segments):
            a = ring_ids[i][j]; b = ring_ids[i + 1][j]
            c = ring_ids[i + 1][j + 1]; d = ring_ids[i][j + 1]
            mesh.faces.append((a, b, c))
            mesh.faces.append((a, c, d))
    # 顶极：pole, ring_{j+1}, ring_j
    last = ring_ids[-1]
    for j in range(segments):
        mesh.faces.append((top, last[j + 1], last[j]))


def _draw_tissue_slit(img_bgr: np.ndarray) -> np.ndarray:
    out = img_bgr.copy()
    h, w = out.shape[:2]
    # 深色椭圆开口 + 一点白色纸巾
    cv2.ellipse(out, (w // 2, h // 2), (int(w * 0.16), int(h * 0.055)), 0, 0, 360, (70, 70, 72), -1)
    cv2.ellipse(out, (w // 2, h // 2), (int(w * 0.11), int(h * 0.032)), 0, 0, 360, (235, 235, 235), -1)
    return out


def build_object(shape: str, dims: dict[str, float], textures: dict[str, np.ndarray] | None = None,
                 style: dict[str, Any] | None = None, label: str | None = None) -> dict[str, Any]:
    """程序化生成一个物体。

    参数：
        shape: 'box' | 'tissue_box' | 'desk' | 'laptop' | 'laptop_closed' | 'cylinder'
               | 'ellipsoid' | 'book' | 'phone' | 'mouse' | 'monitor' | 'keyboard'
               | 'plant' | 'banana' | 'mug' | 'vase' | 'glasses_case' | 'pen'
        dims:  cm 尺寸，见各分支
        textures: {'top': BGR数组, 'screen': BGR数组, ...}（可选，缺失则用程序化默认纹理）
        style: {'color': (r,g,b), 'ks': float, 'ns': float, 'screen_tilt_deg': float, ...}
    返回：{'mesh': ProcMesh, 'atlas': np.ndarray|None, 'kd': (r,g,b), 'ks': float, 'ns': float}
    """
    textures = textures or {}
    style = dict(style or {})
    label = label or shape
    shape = shape.lower()
    # 尺寸防御：非有限/过小的宽深高与半径统一夹到合理下限，避免负半径导致绕序反转或退化
    dims = dict(dims)
    for dkey, lo in (("width", 0.2), ("depth", 0.2), ("height", 0.5), ("thickness", 0.2),
                     ("radius", 0.2), ("r_bottom", 0.2), ("r_top", 0.2)):
        if dkey in dims and dims[dkey] is not None:
            try:
                dv = float(dims[dkey])
            except (TypeError, ValueError):
                dv = lo
            dims[dkey] = max(lo, dv) if math.isfinite(dv) else lo

    # ---------------- box / book / phone / tissue_box ----------------
    if shape in ("box", "tissue_box", "book", "phone"):
        w = float(dims["width"]); d = float(dims["depth"]); h = float(dims["height"])
        top_img = textures.get("top")
        if top_img is None:
            top_img = make_default_texture(label if label in ("book", "phone", "tissue_box") else "default")
        if shape == "tissue_box":
            top_img = _draw_tissue_slit(top_img)
        mean_rgb = mean_rgb_bgr01(top_img)
        if shape == "book":
            # 精装厚书：上下封面悬挑 + 内缩书芯 + 圆弧书脊，而不是封皮/纸页不分的单个倒角盒
            cover_rgb = tuple(c * 0.86 for c in mean_rgb)
            atlas = Atlas(1536, 512, bg_bgr=(128, 128, 128))
            top_rect = atlas.place(top_img, (0, 0, 768, 512))
            page_rect = atlas.place(make_page_edge_texture(), (768, 0, 1024, 512))
            cover_rect = atlas.solid(cover_rgb, (1024, 0, 1280, 512), shade=0.96)
            spine_rect = atlas.place(make_book_spine_texture(cover_rgb), (1280, 0, 1536, 512))
            mesh = ProcMesh()
            add_hardcover_book(mesh, w, d, h, top_rect, page_rect, cover_rect, spine_rect)
            return {"mesh": mesh, "atlas": atlas.img,
                    "kd": style.get("color", mean_rgb),
                    "ks": float(style.get("ks", 0.18)), "ns": float(style.get("ns", 30.0))}
        cover_rgb = tuple(c * 0.92 for c in mean_rgb)
        atlas = Atlas(1536, 512, bg_bgr=(128, 128, 128))
        top_rect = atlas.place(top_img, (0, 0, 768, 512))
        if shape == "phone":
            side_rect = atlas.place(make_phone_side_texture(mean_rgb), (768, 0, 1024, 512))
            chamfer_rect = atlas.solid(mean_rgb, (1024, 0, 1280, 512), shade=0.80)
            bevel = float(style.get("bevel_cm", min(0.20, 0.40 * h)))
        elif shape == "tissue_box":
            side_rgb = tuple(c * 0.94 for c in mean_rgb)
            side_rect = atlas.place(make_gradient_side(side_rgb, top_shade=1.04, bottom_shade=0.82),
                                    (768, 0, 1024, 512))
            chamfer_rect = atlas.solid(mean_rgb, (1024, 0, 1280, 512), shade=0.94)
            white_rect = atlas.solid((0.96, 0.96, 0.95), (1280, 0, 1536, 512), shade=1.0)
            bevel = float(style.get("bevel_cm", 0.30))
        else:
            side_rgb = tuple(c * 0.82 for c in mean_rgb)
            side_rect = atlas.place(make_gradient_side(side_rgb, top_shade=1.05, bottom_shade=0.76),
                                    (768, 0, 1024, 512))
            chamfer_rect = atlas.solid(side_rgb, (1024, 0, 1280, 512), shade=0.90)
            bevel = float(style.get("bevel_cm", min(0.35, 0.35 * h)))
        mesh = ProcMesh()
        add_beveled_box(mesh, -w / 2, w / 2, 0.0, h, -d / 2, d / 2, bevel=bevel,
                        uv_top=top_rect, uv_side=side_rect, uv_bottom=side_rect,
                        uv_chamfer=chamfer_rect)
        if shape == "tissue_box":
            slot_w = 0.34 * w
            slot_d = 0.10 * d
            sheet_h = float(style.get("tissue_height_cm", min(4.8, max(2.2, 0.45 * h))))
            add_tissue_sheet(mesh, h, slot_w, slot_d, sheet_h, white_rect,
                             cols=10, rows=8, phase=0.0)
            add_tissue_sheet(mesh, h, slot_w * 0.86, slot_d * 0.8, sheet_h * 0.72, white_rect,
                             cols=8, rows=7, phase=1.4)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", mean_rgb),
                "ks": float(style.get("ks", 0.16)), "ns": float(style.get("ns", 26.0))}

    # ---------------- drawer_box ----------------
    if shape == "drawer_box":
        w = float(dims["width"]); d = float(dims["depth"]); h = float(dims["height"])
        drawers = max(1, min(6, int(style.get("drawer_count", dims.get("drawer_count", 3)))))
        body_rgb = tuple(float(c) for c in style.get("color", DEFAULT_COLORS_RGB.get("drawer_box", (0.74, 0.34, 0.17))))
        top_img = textures.get("top")
        if top_img is None:
            top_img = make_drawer_top_texture()
        # 按实拍三层收纳盒配色：上层浅奶油黄/金，中下层橙红；支持 style.layer_colors 覆盖
        top_mean = mean_rgb_bgr01(top_img)
        top_layer = tuple(float(np.clip(0.30 * top_mean[c] + 0.70 * (0.74, 0.57, 0.30)[c], 0.0, 1.0))
                          for c in range(3))
        layer_colors = [top_layer]
        for i in range(1, drawers):
            f = 1.04 if drawers <= 2 else (1.02 - 0.12 * (i - 1) / float(max(drawers - 2, 1)))
            layer_colors.append(tuple(float(np.clip(body_rgb[c] * f, 0.0, 1.0)) for c in range(3)))
        if isinstance(style.get("layer_colors"), (list, tuple)) and len(style["layer_colors"]) >= drawers:
            layer_colors = [tuple(float(c) for c in style["layer_colors"][i]) for i in range(drawers)]
        atlas = Atlas(1024 + 256 * drawers + 256, 512, bg_bgr=(128, 128, 128))
        top_rect = atlas.place(top_img, (0, 0, 768, 512))
        side_rect = atlas.place(make_drawer_side_texture(layer_colors, drawers),
                                (768, 0, 1024, 512))
        front_rects = [atlas.place(make_drawer_front_texture(layer_colors[i]),
                                   (1024 + 256 * i, 0, 1280 + 256 * i, 512))
                       for i in range(drawers)]
        knob_x0 = 1024 + 256 * drawers
        knob_rect = atlas.solid((0.94, 0.93, 0.89), (knob_x0, 0, knob_x0 + 256, 512), shade=1.0)
        mesh = ProcMesh()
        bevel = float(style.get("bevel_cm", min(0.30, max(0.12, 0.025 * h))))
        add_beveled_box(mesh, -w / 2, w / 2, 0.0, h, -d / 2, d / 2, bevel=bevel,
                        uv_top=top_rect, uv_side=side_rect, uv_bottom=side_rect,
                        uv_chamfer=side_rect)
        # 按实拍重塑三层收纳盒：近平面板（小幅凸出）+ 每层顶部居中的白色方形小标签/拉手。
        # 不再使用夸张的横向长把手——实拍是三个扁平叠放的塑料抽屉盒，小方块才是辨识特征。
        frame = max(0.16, min(0.34, 0.021 * h))
        gap = max(0.10, min(0.22, 0.014 * h))
        margin_x = max(0.15, min(0.36, 0.013 * w))
        usable_h = max(1.0, h - 2.0 * frame - (drawers - 1) * gap)
        panel_h = usable_h / drawers
        panel_depth = max(0.22, min(0.32, 0.022 * d))
        z_front = d / 2.0
        for i in range(drawers):
            y_top = h - frame - i * (panel_h + gap)
            y_bot = y_top - panel_h
            front_rect = front_rects[i]
            add_beveled_box(mesh, -w / 2 + margin_x, w / 2 - margin_x, y_bot, y_top,
                            z_front - 0.02, z_front + panel_depth,
                            bevel=min(0.26, 0.28 * panel_h),
                            uv_top=front_rect, uv_side=front_rect,
                            uv_bottom=front_rect, uv_chamfer=front_rect)
            # 小方形白色标签/拉手：高约为面板 1/3，贴近面板上沿居中
            kw = max(1.2, min(2.2, 0.085 * w))
            kh = max(0.65, min(1.25, 0.32 * panel_h))
            kc_y = y_top - max(0.36 * panel_h, 0.5 * kh + 0.18)
            kd = max(0.10, min(0.18, 0.014 * d))
            add_beveled_box(mesh, -kw / 2.0, kw / 2.0, kc_y - kh / 2.0, kc_y + kh / 2.0,
                            z_front + panel_depth - 0.01, z_front + panel_depth + kd,
                            bevel=min(0.08, 0.28 * kh, 0.35 * kd),
                            uv_top=knob_rect, uv_side=knob_rect,
                            uv_bottom=knob_rect, uv_chamfer=knob_rect)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", body_rgb),
                "ks": float(style.get("ks", 0.22)), "ns": float(style.get("ns", 34.0))}

    # ---------------- desk ----------------
    if shape == "desk":
        W = float(dims["width"]); D = float(dims["depth"])
        T = float(dims.get("thickness", 3.0)); H = float(dims.get("height", 75.0))
        top_img = textures.get("top")
        if top_img is None:
            top_img = make_default_texture("desk", (1024, 512))
        mean_rgb = mean_rgb_bgr01(top_img)
        wood_rgb = tuple(c * 0.70 for c in mean_rgb)
        shape_tag = str(dims.get("table_shape", style.get("table_shape", ""))).strip().lower()
        if shape_tag in ("circle", "round", "circular", "disk", "disc"):
            D = W  # 圆形桌面统一用直径（W=D）
            round_style = dict(style)
            round_style.setdefault("color", mean_rgb)
            return _add_round_desk(round_style, dims, top_img, wood_rgb)
        top_h = 1024
        top_w = int(round(top_h * (W / max(D, 1e-6))))
        atlas = Atlas(top_w + 256, top_h)
        top_rect = atlas.place(top_img, (0, 0, top_w, top_h))
        side_rect = atlas.solid(wood_rgb, (top_w, 0, top_w + 256, top_h))
        mesh = ProcMesh()
        hw, hd = W / 2.0, D / 2.0
        # 桌面板：顶面 y=0，向下 T（圆角桌面用圆角板，直角桌面带倒角）
        corner_r = float(dims.get("corner_radius", style.get("table_corner_radius_cm", 0.0)) or 0.0)
        if corner_r > 0.05:
            add_rounded_rect_slab(
                mesh, hw, hd, -T, 0.0, corner_r,
                uv_top=top_rect, uv_side=side_rect, uv_bottom=side_rect,
                segments_per_corner=int(style.get("corner_segments", 10)))
        else:
            add_beveled_box(mesh, -hw, hw, -T, 0.0, -hd, hd, bevel=float(style.get("bevel_cm", 0.5)),
                            uv_top=top_rect, uv_side=side_rect, uv_bottom=side_rect,
                            uv_chamfer=side_rect)
        # 桌腿
        leg = float(style.get("leg_size_cm", min(6.0, max(3.0, 0.05 * min(W, D)))))
        inset = float(style.get("leg_inset_cm", min(8.0, 0.08 * min(W, D))))
        for sx in (-1, 1):
            for sz in (-1, 1):
                lcx = sx * (hw - inset - leg / 2.0)
                lcz = sz * (hd - inset - leg / 2.0)
                add_box(mesh, lcx - leg / 2, lcx + leg / 2, -H, -T,
                        lcz - leg / 2, lcz + leg / 2,
                        uv_top=side_rect, uv_side=side_rect, uv_bottom=side_rect)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", mean_rgb),
                "ks": float(style.get("ks", 0.06)), "ns": float(style.get("ns", 12.0))}

    # ---------------- laptop_closed ----------------
    if shape == "laptop_closed":
        w = float(dims["width"]); d = float(dims["depth"]); h = float(dims["height"])
        top_img = textures.get("top")
        forced_rgb = style.get("color")
        default_rgb = tuple(float(c) for c in DEFAULT_COLORS_RGB["laptop_closed"])
        if forced_rgb is not None:
            shell_rgb = tuple(float(c) for c in forced_rgb)
        else:
            # 深色金属机身：跳过实拍裁图里的白色桌面/强高光簇
            shell_rgb = _auto_color_from_photo(top_img, default_rgb, lum_range=(0.04, 0.34), k=4)
        if top_img is None:
            top_img = make_laptop_closed_top_texture(shell_rgb)
        side_rgb = tuple(c * 0.88 for c in shell_rgb)
        dark_rgb = tuple(c * 0.55 for c in shell_rgb)
        atlas = Atlas(1536, 512, bg_bgr=(96, 96, 96))
        top_rect = atlas.place(top_img, (0, 0, 1024, 512))
        side_rect = atlas.place(make_gradient_side(side_rgb, (256, 512), top_shade=1.12,
                                                   bottom_shade=0.66, noise=1.2),
                                (1024, 0, 1280, 512))
        dark_rect = atlas.solid(dark_rgb, (1280, 0, 1536, 512), shade=1.0)
        bt = float(dims.get("base_thickness", 0.56 * h))
        bt = max(0.35, min(h * 0.72, bt))
        gap = min(0.08, 0.05 * h)
        lid_y0 = bt + gap
        lid_y1 = h
        if lid_y1 - lid_y0 < 0.2:
            lid_y1 = lid_y0 + 0.2
        lid_h = lid_y1 - lid_y0
        mesh = ProcMesh()
        cr = float(style.get("corner_radius_cm", min(1.3, 0.085 * min(w, d))))
        base_inset = min(0.22, 0.015 * min(w, d))
        # 底壳略内缩，和上盖之间留出合盖缝隙
        add_rounded_rect_loft(
            mesh, w * 0.5 - base_inset, d * 0.5 - base_inset, max(0.2, cr - 0.1),
            [(0.0, 0.985), (min(0.35, 0.30 * bt), 1.0), (bt, 1.0)],
            uv_top=dark_rect, uv_side=side_rect, uv_bottom=dark_rect)
        # 上盖：圆角边 + 顶部窄倒角
        bevel = min(0.28, 0.28 * lid_h, 0.02 * min(w, d))
        s_top = max(0.90, 1.0 - bevel / max(0.5 * min(w, d), 1e-6))
        add_rounded_rect_loft(
            mesh, w * 0.5, d * 0.5, cr,
            [(lid_y0, 0.985), (lid_y0 + min(0.25, 0.30 * lid_h), 1.0),
             (lid_y1 - bevel, 1.0), (lid_y1, s_top)],
            uv_top=top_rect, uv_side=side_rect, uv_bottom=dark_rect)
        # 背部转轴盖（位于后缘）
        hw_hinge = max(1.2, 0.085 * w)
        hd_hinge = max(0.35, min(0.9, 0.035 * d))
        for sx in (-1.0, 1.0):
            cx = sx * w * 0.27
            add_beveled_box(mesh, cx - hw_hinge * 0.5, cx + hw_hinge * 0.5,
                            bt * 0.45, h * 0.78,
                            -d * 0.5 - 0.10, -d * 0.5 + hd_hinge,
                            bevel=min(0.12, 0.30 * hd_hinge), uv_top=dark_rect,
                            uv_side=dark_rect, uv_bottom=dark_rect, uv_chamfer=dark_rect)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", shell_rgb),
                "ks": float(style.get("ks", 0.34)), "ns": float(style.get("ns", 52.0))}

    # ---------------- laptop ----------------
    if shape == "laptop":
        w = float(dims["width"]); d = float(dims["depth"])
        bt = float(dims.get("base_thickness", 1.8))
        sh = float(dims.get("screen_height", 0.58 * w))
        tilt_deg = float(dims.get("screen_tilt_deg", style.get("screen_tilt_deg", 15.0)))
        kb_img = textures.get("top")
        if kb_img is None:
            kb_img = make_keyboard_texture()
        scr_img = textures.get("screen")
        if scr_img is None:
            scr_img = make_default_screen_texture()
        atlas = Atlas(1536, 512)
        kb_rect = atlas.place(kb_img, (0, 0, 512, 512))
        scr_rect = atlas.place(scr_img, (512, 0, 1024, 512))
        plain_rect = atlas.solid((0.20, 0.21, 0.23), (1024, 0, 1536, 512))
        mesh = ProcMesh()
        add_beveled_box(mesh, -w / 2, w / 2, 0.0, bt, -d / 2, d / 2,
                        bevel=float(style.get("bevel_cm", min(0.22, 0.35 * bt))),
                        uv_top=kb_rect, uv_side=plain_rect, uv_bottom=plain_rect,
                        uv_chamfer=plain_rect)
        # 屏幕面板：外框 + 四周深色边框 + 中间实拍屏幕纹理
        sw = w * 0.92
        tilt = math.radians(tilt_deg)
        up = np.array([0.0, math.cos(tilt), -math.sin(tilt)])
        normal = np.array([0.0, math.sin(tilt), math.cos(tilt)])  # 朝向观察者(+Z)略向上
        z_h = -d / 2.0 + 0.4
        LB = np.array([-sw / 2, bt, z_h])
        RB = np.array([sw / 2, bt, z_h])
        RT = RB + up * sh
        LT = LB + up * sh
        front = [LB, RB, RT, LT]
        back = [p - normal * 0.25 for p in front]
        center_panel = (LB + RB + RT + LT) / 4.0 - normal * 0.125
        fx0, fx1, fy0, fy1 = 0.035, 0.965, 0.060, 0.965

        def _panel_pt(fx: float, fy: float) -> np.ndarray:
            bottom = LB + (RB - LB) * fx
            top = LT + (RT - LT) * fx
            return bottom * (1.0 - fy) + top * fy

        BL_i, BR_i = _panel_pt(fx0, fy0), _panel_pt(fx1, fy0)
        TR_i, TL_i = _panel_pt(fx1, fy1), _panel_pt(fx0, fy1)
        mesh.add_quad_unshared([BL_i, BR_i, TR_i, TL_i], _uv_side(scr_rect))
        bezel_uv = _uv_side(plain_rect)
        # 4 条边框（与屏幕同平面、不重叠，避免 z-fight）
        mesh.add_quad_outward([LB, RB, BR_i, BL_i], bezel_uv, center_panel)
        mesh.add_quad_outward([TL_i, TR_i, RT, LT], bezel_uv, center_panel)
        mesh.add_quad_outward([LB, BL_i, TL_i, LT], bezel_uv, center_panel)
        mesh.add_quad_outward([BR_i, RB, RT, TR_i], bezel_uv, center_panel)
        # 背面
        uvs_back = _uv_side(plain_rect)
        mesh.add_quad_unshared([back[3], back[2], back[1], back[0]],
                               [uvs_back[3], uvs_back[2], uvs_back[1], uvs_back[0]])
        # 四周薄边，用面板中心自动校朝向
        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        for i, j in edges:
            quad = [front[i], front[j], back[j], back[i]]
            mesh.add_quad_outward(quad, _uv_side(plain_rect), center_panel)
        # 转轴（略高于底座、位于屏幕根部）
        hinge_y = bt * 0.92
        add_cylinder_between(mesh, (-sw * 0.46, hinge_y, z_h - 0.15),
                             (sw * 0.46, hinge_y, z_h - 0.15),
                             radius=min(0.42, 0.35 * bt), segments=18, uv_rect=plain_rect)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", (0.26, 0.27, 0.29)),
                "ks": float(style.get("ks", 0.30)), "ns": float(style.get("ns", 45.0))}

    # ---------------- monitor ----------------
    if shape == "monitor":
        w = float(dims["width"]); d = float(dims["depth"]); h = float(dims["height"])
        scr_img = textures.get("screen")
        if scr_img is None:
            scr_img = make_default_screen_texture((768, 432))
        top_img = textures.get("top")
        if top_img is not None:
            # 用俯拍裁剪的亮度估计深色外壳色，避免把桌面木色误当显示器颜色
            mr, mg, mb = mean_rgb_bgr01(top_img)
            lum = 0.2126 * mr + 0.7152 * mg + 0.0722 * mb
            shade = min(0.30, max(0.10, lum * 0.48))
            shell_rgb = (shade, shade, shade * 1.06)
        else:
            shell_rgb = (0.14, 0.14, 0.16)
        atlas = Atlas(1536, 512, bg_bgr=(64, 64, 64))
        scr_rect = atlas.place(scr_img, (0, 0, 768, 432))
        bezel_rect = atlas.solid(shell_rgb, (768, 0, 1024, 512), shade=0.82)
        back_rect = atlas.solid(shell_rgb, (1024, 0, 1280, 512), shade=0.94)
        stand_rect = atlas.place(make_gradient_side(shell_rgb), (1280, 0, 1536, 512))
        mesh = ProcMesh()
        base_h = min(1.5, max(0.7, 0.06 * h))
        tilt_deg = float(style.get("screen_tilt_deg", dims.get("screen_tilt_deg", 6.0)))
        tilt = math.radians(tilt_deg)
        up = np.array([0.0, math.cos(tilt), -math.sin(tilt)])
        normal = np.array([0.0, math.sin(tilt), math.cos(tilt)])
        z_p = -d * 0.10
        panel_bottom = base_h + max(1.2, 0.12 * h)
        panel_h = max(1.0, (h - panel_bottom) / max(math.cos(tilt), 0.2))
        # 俯视足迹通常只覆盖显示器底座（屏幕近乎竖直，顶视投影很窄）；
        # 屏幕宽度应优先由 screen_width_cm 指定，否则按高度与画幅比例（默认 16:9）推导。
        # 参考 TabletopGen 的尺寸轴/尺度一致性思路：支撑足迹与视觉尺寸分开建模。
        aspect = float(dims.get("screen_aspect", style.get("screen_aspect", 16.0 / 9.0)))
        if dims.get("screen_width_cm") is not None:
            sw = float(dims["screen_width_cm"])
        elif style.get("screen_width_cm") is not None:
            sw = float(style["screen_width_cm"])
        else:
            sw = max(0.55 * panel_h, min(2.8 * panel_h, panel_h * aspect))
        # 底座尺寸由足迹决定，但不允许超过屏幕宽度的合理比例（兼容把屏幕框当作足迹的标注）
        base_w = max(2.0, min(w * 0.90, 0.56 * sw))
        base_d = max(2.0, min(d * 0.88, 0.46 * sw))
        add_beveled_box(mesh, -base_w / 2, base_w / 2, 0.0, base_h, -base_d / 2, base_d / 2,
                        bevel=min(0.22, 0.35 * base_h), uv_top=stand_rect, uv_side=stand_rect,
                        uv_bottom=stand_rect, uv_chamfer=stand_rect)
        panel_thick = 0.9
        LB = np.array([-sw / 2, panel_bottom, z_p])
        RB = np.array([sw / 2, panel_bottom, z_p])
        RT = RB + up * panel_h
        LT = LB + up * panel_h
        front = [LB, RB, RT, LT]
        back = [p - normal * panel_thick for p in front]
        center_panel = (LB + RB + RT + LT) / 4.0 - normal * (panel_thick * 0.5)
        fx0, fx1, fy0, fy1 = 0.035, 0.965, 0.065, 0.955

        def _mon_pt(fx: float, fy: float) -> np.ndarray:
            bottom = LB + (RB - LB) * fx
            top = LT + (RT - LT) * fx
            return bottom * (1.0 - fy) + top * fy

        BL_i, BR_i = _mon_pt(fx0, fy0), _mon_pt(fx1, fy0)
        TR_i, TL_i = _mon_pt(fx1, fy1), _mon_pt(fx0, fy1)
        mesh.add_quad_unshared([BL_i, BR_i, TR_i, TL_i], _uv_side(scr_rect))
        bezel_uv = _uv_side(bezel_rect)
        mesh.add_quad_outward([LB, RB, BR_i, BL_i], bezel_uv, center_panel)
        mesh.add_quad_outward([TL_i, TR_i, RT, LT], bezel_uv, center_panel)
        mesh.add_quad_outward([LB, BL_i, TL_i, LT], bezel_uv, center_panel)
        mesh.add_quad_outward([BR_i, RB, RT, TR_i], bezel_uv, center_panel)
        uvs_back = _uv_side(back_rect)
        mesh.add_quad_unshared([back[3], back[2], back[1], back[0]],
                               [uvs_back[3], uvs_back[2], uvs_back[1], uvs_back[0]])
        for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)):
            mesh.add_quad_outward([front[i], front[j], back[j], back[i]], bezel_uv, center_panel)
        # 支架立柱：位于屏幕背面中央，连接底座与屏幕中上部
        neck_w = max(1.6, min(6.0, 0.14 * sw))
        neck_d = max(1.2, min(3.2, 0.16 * base_d))
        neck_z = z_p - panel_thick - 0.55 * neck_d
        neck_top = panel_bottom + 0.38 * panel_h * math.cos(tilt)
        add_beveled_box(mesh, -neck_w / 2, neck_w / 2, base_h * 0.80, neck_top,
                        neck_z - neck_d / 2, neck_z + neck_d / 2,
                        bevel=min(0.18, 0.22 * neck_w), uv_top=stand_rect, uv_side=stand_rect,
                        uv_bottom=stand_rect, uv_chamfer=stand_rect)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", shell_rgb),
                "ks": float(style.get("ks", 0.28)), "ns": float(style.get("ns", 42.0))}

    # ---------------- keyboard ----------------
    if shape == "keyboard":
        w = float(dims["width"]); d = float(dims["depth"]); h = float(dims["height"])
        top_img = textures.get("top")
        if top_img is None:
            top_img = make_keyboard_texture((768, 512), full=True)
        mean_rgb = mean_rgb_bgr01(top_img)
        # 俯拍裁剪若偏亮，键帽仍取偏深的灰黑
        deck_rgb = tuple(min(0.45, max(0.06, c * 0.58)) for c in mean_rgb)
        atlas = Atlas(1536, 512, bg_bgr=(128, 128, 128))
        top_rect = atlas.place(top_img, (0, 0, 768, 512))
        side_rect = atlas.place(make_gradient_side(tuple(c * 0.78 for c in deck_rgb),
                                                   top_shade=1.04, bottom_shade=0.80),
                                (768, 0, 1024, 512))
        key_side_rect = atlas.solid(tuple(min(1.0, c * 0.80 + 0.02) for c in deck_rgb),
                                    (1024, 0, 1280, 512), shade=0.92)
        chamfer_rect = atlas.solid(tuple(c * 0.88 for c in deck_rgb), (1280, 0, 1536, 512))
        base_h = h * 0.70
        mesh = ProcMesh()
        add_beveled_box(mesh, -w / 2, w / 2, 0.0, base_h, -d / 2, d / 2,
                        bevel=min(0.20, 0.35 * base_h), uv_top=top_rect, uv_side=side_rect,
                        uv_bottom=side_rect, uv_chamfer=chamfer_rect)
        add_keyboard_keys(mesh, w, d, base_h, h, top_rect, key_side_rect)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", deck_rgb),
                "ks": float(style.get("ks", 0.18)), "ns": float(style.get("ns", 28.0))}

    # ---------------- plant ----------------
    if shape == "plant":
        w = float(dims["width"]); d = float(dims["depth"]); h = float(dims["height"])
        top_img = textures.get("top")
        leaf_rgb = DEFAULT_COLORS_RGB["plant"]
        if top_img is not None:
            px = top_img.reshape(-1, 3).astype(np.float32) / 255.0  # BGR
            b, g, r = px[:, 0], px[:, 1], px[:, 2]
            sel = (g > r * 1.04) & (g > b * 1.06) & (g > 0.16)
            if float(sel.mean()) > 0.02:
                mr, mg, mb = px[sel].mean(axis=0)[::-1]
                leaf_rgb = (float(np.clip(mr * 0.95, 0.08, 0.85)),
                            float(np.clip(mg * 1.08, 0.18, 0.90)),
                            float(np.clip(mb * 0.90, 0.05, 0.70)))
        atlas = Atlas(768, 512)
        leaf_rect = atlas.place(make_leaf_texture(leaf_rgb, (256, 512)), (0, 0, 256, 512))
        pot_rect = atlas.place(make_pot_texture((256, 512)), (256, 0, 512, 512))
        soil_rect = atlas.place(make_soil_texture((256, 512)), (512, 0, 768, 512))
        mesh = ProcMesh()
        pot_r = min(w, d) * 0.28
        pot_h = max(1.6, h * 0.36)
        rim_h = max(0.45, 0.11 * pot_h)
        body_h = max(0.8, pot_h - rim_h)
        add_frustum(mesh, 0.0, 0.0, 0.0, pot_r * 0.80, pot_r, body_h,
                    segments=40, uv_rect=pot_rect, cap_top=False, cap_bottom=True)
        add_cylinder(mesh, 0.0, body_h - 0.02, 0.0, pot_r * 1.045, rim_h + 0.02,
                     segments=40, uv_rect=pot_rect)
        add_cylinder(mesh, 0.0, pot_h - 0.28, 0.0, pot_r * 0.90, 0.42,
                     segments=32, uv_rect=soil_rect)
        origin = (0.0, pot_h, 0.0)
        # 外层 9 片舒展大叶 + 内层 6 片较小的近直立叶，形成蓬松的盆栽轮廓
        n_outer = 9
        for i in range(n_outer):
            ang = 2.0 * math.pi * i / n_outer + 0.22 * math.sin(i * 2.3)
            dx, dz = math.cos(ang), math.sin(ang)
            scale_len = 0.78 + 0.22 * ((i * 5) % 7) / 6.0
            reach_x = w * 0.47 * scale_len
            reach_z = d * 0.47 * scale_len
            leaf_w = min(w, d) * 0.145 * (0.88 + 0.24 * ((i * 3) % 4) / 3.0)
            add_leaf(mesh, origin, dx, dz, reach_x, reach_z, peak_y=h, width=leaf_w,
                     uv_rect=leaf_rect, rows=10, cols=5, cup=0.55)
        n_inner = 6
        for i in range(n_inner):
            ang = 2.0 * math.pi * (i + 0.5) / n_inner + 0.18 * math.cos(i * 1.9)
            dx, dz = math.cos(ang), math.sin(ang)
            scale_len = 0.42 + 0.20 * ((i * 3) % 5) / 4.0
            reach_x = w * 0.47 * scale_len
            reach_z = d * 0.47 * scale_len
            leaf_w = min(w, d) * 0.105 * (0.90 + 0.20 * ((i * 2) % 3) / 2.0)
            add_leaf(mesh, (0.0, pot_h + 0.15, 0.0), dx, dz, reach_x, reach_z,
                     peak_y=h * 0.94, width=leaf_w, uv_rect=leaf_rect, rows=8, cols=5, cup=0.68)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", leaf_rgb),
                "ks": float(style.get("ks", 0.12)), "ns": float(style.get("ns", 18.0))}

    # ---------------- banana ----------------
    if shape == "banana":
        w = float(dims["width"]); d = float(dims["depth"]); h = float(dims["height"])
        top_img = textures.get("top")
        skin_rgb = DEFAULT_COLORS_RGB["banana"]
        if top_img is not None:
            px = top_img.reshape(-1, 3).astype(np.float32) / 255.0
            b, g, r = px[:, 0], px[:, 1], px[:, 2]
            sel = (r > 0.42) & (g > 0.30) & (r > b * 1.25) & (g > b * 1.05)
            if float(sel.mean()) > 0.02:
                mr, mg, mb = px[sel].mean(axis=0)[::-1]
                # 与默认香蕉黄混合，避免裁到偏暗区域时变成褐色
                skin_rgb = (float(np.clip(0.35 * mr + 0.65 * skin_rgb[0], 0.55, 0.98)),
                            float(np.clip(0.35 * mg + 0.65 * skin_rgb[1], 0.45, 0.92)),
                            float(np.clip(0.35 * mb + 0.65 * skin_rgb[2], 0.10, 0.48)))
        atlas = Atlas(768, 512)
        skin_rect = atlas.place(make_banana_texture(skin_rgb, (768, 512)), (0, 0, 768, 512))
        mesh = ProcMesh()
        try:
            n_bananas = int(dims.get("banana_count", style.get("banana_count", 2)))
        except Exception:
            n_bananas = 2
        n_bananas = max(1, min(4, n_bananas))
        try:
            seg_len = max(8, int(style.get("segments_len", 28)))
            seg_around = max(8, int(style.get("segments_around", 18)))
        except Exception:
            seg_len, seg_around = 28, 18
        if n_bananas == 1:
            add_banana(mesh, w, d, h, segments_len=seg_len,
                       segments_around=seg_around, uv_rect=skin_rect)
        else:
            # 一串 2~3 根香蕉：错位+小角度旋转摆放，再按整体包围盒归一化回目标足迹/
            # 高度，既保留成串轮廓，也保证与检测框/碰撞足迹一致。
            tmp = ProcMesh()
            layouts = [(-0.07, -0.18, -7.0, 0.98, 0.90, 1.0),
                       (0.05, 0.16, 13.0, 0.93, 0.84, 0.94),
                       (-0.02, 0.02, 3.0, 0.86, 0.78, 0.88)]
            for dx, dz, yaw, sw, sd, sh in layouts[:n_bananas]:
                add_banana(tmp, w * sw, d * sd, h * sh,
                           segments_len=seg_len,
                           segments_around=seg_around,
                           uv_rect=skin_rect, offset_x=dx * w, offset_z=dz * d, yaw_deg=yaw)
            tv = np.array(tmp.verts, dtype=np.float64)
            vmin, vmax = tv.min(axis=0), tv.max(axis=0)
            span_x = max(vmax[0] - vmin[0], 1e-6)
            span_z = max(vmax[2] - vmin[2], 1e-6)
            span_y = max(vmax[1] - vmin[1], 1e-6)
            sx = (w * 0.96) / span_x
            sz = (d * 0.96) / span_z
            sy = h / span_y
            cx = 0.5 * (vmin[0] + vmax[0])
            cz = 0.5 * (vmin[2] + vmax[2])
            base_idx = len(mesh.verts)
            for v in tv:
                mesh.add_vertex(((v[0] - cx) * sx, (v[1] - vmin[1]) * sy, (v[2] - cz) * sz),
                                (0.0, 0.0))
            mesh.uvs[base_idx:] = list(tmp.uvs)
            for f in tmp.faces:
                mesh.faces.append(tuple(i + base_idx for i in f))
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", skin_rgb),
                "ks": float(style.get("ks", 0.22)), "ns": float(style.get("ns", 32.0))}

    # ---------------- mug ----------------
    if shape == "mug":
        r = float(dims["radius"]); h = float(dims["height"])
        top_img = textures.get("top")
        base_rgb = DEFAULT_COLORS_RGB["mug"]
        if top_img is not None:
            mean_rgb = mean_rgb_bgr01(top_img)
            lum = 0.2126 * mean_rgb[0] + 0.7152 * mean_rgb[1] + 0.0722 * mean_rgb[2]
            if 0.12 < lum < 0.95:
                base_rgb = tuple(0.55 * c + 0.45 * base_rgb[i] for i, c in enumerate(mean_rgb))
        atlas = Atlas(512, 512, bg_bgr=(128, 128, 128))
        wall_rect = atlas.place(make_ceramic_texture(base_rgb, (256, 512)), (0, 0, 256, 512))
        inner_rgb = tuple(c * 0.45 for c in base_rgb)
        inner_rect = atlas.solid(inner_rgb, (256, 0, 512, 512), shade=0.90)
        mesh = ProcMesh()
        add_mug(mesh, r, h, segments=int(style.get("segments", 48)),
                uv_wall=wall_rect, uv_inner=inner_rect)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", base_rgb),
                "ks": float(style.get("ks", 0.38)), "ns": float(style.get("ns", 60.0))}

    # ---------------- earphone_case ----------------
    if shape in ("earphone_case", "earphones", "earbud_case"):
        w = float(dims["width"]); d = float(dims["depth"]); h = float(dims["height"])
        top_img = textures.get("top")
        photo_top = top_img is not None
        forced_rgb = style.get("color")
        default_rgb = tuple(float(c) for c in DEFAULT_COLORS_RGB["earphone_case"])
        if forced_rgb is not None:
            shell_rgb = tuple(float(c) for c in forced_rgb)
        else:
            # 亮面深色充电盒裁图：跳过白色桌面/高光簇，仅取深色外壳色
            shell_rgb = _auto_color_from_photo(top_img, default_rgb, lum_range=(0.04, 0.35), k=4)
        if photo_top:
            tool_tex = _ellipse_mask_top_texture(top_img, shell_rgb)
        else:
            tool_tex = make_earphone_case_texture(shell_rgb)
        side_rgb = tuple(c * 0.66 for c in shell_rgb)
        atlas = Atlas(1024, 512, bg_bgr=(128, 128, 128))
        top_rect = atlas.place(tool_tex, (0, 0, 512, 512))
        atlas.solid(side_rgb, (512, 0, 1024, 512))
        mesh = ProcMesh()
        add_earphone_case(mesh, w, d, h, segments=int(style.get("segments", 48)),
                          rings=int(style.get("rings", 14)), uv_rect=top_rect)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", shell_rgb),
                "ks": float(style.get("ks", 0.52)), "ns": float(style.get("ns", 120.0))}

    # ---------------- mouse ----------------
    if shape == "mouse":
        w = float(dims["width"]); d = float(dims["depth"]); h = float(dims["height"])
        top_img = textures.get("top")
        photo_top = top_img is not None
        if top_img is None:
            top_img = make_mouse_texture()
        forced_rgb = style.get("color")
        default_rgb = tuple(float(c) for c in DEFAULT_COLORS_RGB["mouse"])
        if forced_rgb is not None:
            mouse_rgb = tuple(float(c) for c in forced_rgb)
        else:
            # 亮面鼠标实拍裁图常含白色高光/桌面：只取深色外壳簇
            mouse_rgb = _auto_color_from_photo(top_img, default_rgb, lum_range=(0.02, 0.28), k=4)
        if photo_top:
            # 裁图四角是桌面/阴影：羽化椭圆外用外壳主色覆盖，避免圆顶肩部被染白
            top_img = _ellipse_mask_top_texture(top_img, mouse_rgb)
        side_rgb = tuple(c * 0.55 for c in mouse_rgb)
        atlas = Atlas(1024, 512, bg_bgr=(128, 128, 128))
        top_rect = atlas.place(top_img, (0, 0, 512, 512))
        atlas.solid(side_rgb, (512, 0, 1024, 512))
        mesh = ProcMesh()
        wheel_raw = style.get("wheel", dims.get("wheel", True))
        if isinstance(wheel_raw, str):
            wheel = wheel_raw.strip().lower() not in ("0", "false", "no", "off")
        else:
            wheel = bool(float(wheel_raw)) if isinstance(wheel_raw, (int, float)) else bool(wheel_raw)
        add_mouse(mesh, w, d, h, segments=int(style.get("segments", 48)),
                  rings=int(style.get("rings", 16)), uv_rect=top_rect, wheel=wheel)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", mouse_rgb),
                "ks": float(style.get("ks", 0.32)), "ns": float(style.get("ns", 50.0))}

    # ---------------- glasses_case ----------------
    if shape in ("glasses_case", "case", "pencil_case"):
        w = float(dims["width"]); d = float(dims["depth"]); h = float(dims["height"])
        if w < d:
            w, d = d, w
        top_img = textures.get("top")
        forced_rgb = style.get("color")
        default_rgb = tuple(float(c) for c in DEFAULT_COLORS_RGB["glasses_case"])
        if forced_rgb is not None:
            shell_rgb = tuple(float(c) for c in forced_rgb)
        else:
            # 浅色磨砂/亮面壳：跳过深阴影簇，取亮色主体
            shell_rgb = _auto_color_from_photo(top_img, default_rgb, lum_range=(0.30, 0.94), k=4)
        if top_img is None:
            top_img = make_gradient_side(shell_rgb, size=(512, 512), top_shade=1.04,
                                         bottom_shade=0.95, noise=2.2)
        atlas = Atlas(1280, 512, bg_bgr=(128, 128, 128))
        top_rect = atlas.place(top_img, (0, 0, 768, 512))
        side_rect = atlas.place(make_case_side_texture(shell_rgb, seam_frac=0.46, size=(256, 512)),
                                (768, 0, 1024, 512))
        bot_rect = atlas.solid(tuple(c * 0.80 for c in shell_rgb), (1024, 0, 1280, 512))
        mesh = ProcMesh()
        add_capsule_case(mesh, w, d, h, uv_top=top_rect, uv_side=side_rect, uv_bottom=bot_rect,
                         segments=int(style.get("segments", 22)))
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", shell_rgb),
                "ks": float(style.get("ks", 0.30)), "ns": float(style.get("ns", 48.0))}

    # ---------------- pen ----------------
    if shape == "pen":
        length = float(dims["width"])
        radius = 0.5 * min(float(dims["depth"]), float(dims["height"]))
        photo_top = textures.get("top")
        forced_rgb = style.get("color")
        default_rgb = tuple(float(c) for c in DEFAULT_COLORS_RGB["pen"])
        if forced_rgb is not None:
            barrel_rgb = tuple(float(c) for c in forced_rgb)
        else:
            barrel_rgb = _auto_color_from_photo(photo_top, default_rgb, lum_range=(0.05, 0.82), k=4)
        clip_rgb = tuple(float(c) for c in style.get("clip_color", (0.72, 0.74, 0.78)))
        band_rgb = tuple(float(c) for c in style.get("band_color", clip_rgb))
        atlas = Atlas(1024, 512, bg_bgr=(128, 128, 128))
        if photo_top is not None:
            # 俯拍裁图直接平铺到笔杆上半圈（保留笔杆配色、笔夹、标签等真实细节）
            body_rect = atlas.place(photo_top, (0, 0, 768, 512))
        else:
            body_rect = atlas.place(make_pen_texture(barrel_rgb, (768, 512)), (0, 0, 768, 512))
        clip_rect = atlas.solid(clip_rgb, (768, 0, 896, 512), shade=1.0)
        band_rect = atlas.solid(band_rgb, (896, 0, 1024, 512), shade=0.96)
        mesh = ProcMesh()
        add_pen(mesh, length, radius, body_rect, clip_rect, band_rect,
                segments=int(style.get("segments", 28)), add_details=photo_top is None)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", barrel_rgb),
                "ks": float(style.get("ks", 0.36)), "ns": float(style.get("ns", 64.0))}

    # ---------------- vase ----------------
    if shape == "vase":
        r = float(dims.get("radius", float(dims.get("width", 10.0)) * 0.5))
        h = float(dims["height"])
        # 2D 框/视差常把瓶身量得偏宽；限制最大半径保持花瓶细高比例，避免出现扁平巨盆
        r = min(r, 0.58 * h)
        top_img = textures.get("top")
        base_rgb = DEFAULT_COLORS_RGB["vase"]
        if top_img is not None:
            mean_rgb = mean_rgb_bgr01(top_img)
            lum = 0.2126 * mean_rgb[0] + 0.7152 * mean_rgb[1] + 0.0722 * mean_rgb[2]
            if 0.06 < lum < 0.90:
                base_rgb = tuple(0.65 * c + 0.35 * base_rgb[i] for i, c in enumerate(mean_rgb))
        atlas = Atlas(512, 512, bg_bgr=(128, 128, 128))
        wall_rect = atlas.place(make_vase_texture(base_rgb, (256, 512)), (0, 0, 256, 512))
        inner_rgb = tuple(c * 0.34 for c in base_rgb)
        inner_rect = atlas.solid(inner_rgb, (256, 0, 512, 512), shade=0.82)
        scene_mesh = ProcMesh()
        seg = int(style.get("segments", 48)) if isinstance(style, dict) else 48
        # 外轮廓：圈足 -> 鼓腹 -> 收肩 -> 颈部 -> 翻口（半径按 r 归一化）；
        # Catmull-Rom 细分消除节点折线，使瓶身轮廓与边缘更圆顺
        outer = smooth_profile([
            (0.56 * r, 0.00 * h), (0.68 * r, 0.04 * h), (0.90 * r, 0.16 * h),
            (1.00 * r, 0.34 * h), (0.97 * r, 0.50 * h), (0.84 * r, 0.66 * h),
            (0.63 * r, 0.78 * h), (0.49 * r, 0.87 * h), (0.50 * r, 0.94 * h),
            (0.55 * r, 1.00 * h),
        ], subdiv=3)
        add_lathe(scene_mesh, 0.0, 0.0, outer, segments=seg, uv_rect=wall_rect, flip=False)
        add_disk(scene_mesh, 0.0, 0.0, outer[0][0] * 0.98, 0.0, segments=seg,
                 uv_center=((wall_rect[0] + wall_rect[2]) * 0.5, wall_rect[3] * 0.98), up=False)
        # 内腔：从内底到口沿，flip=True 使法线朝轴心
        inner = smooth_profile([
            (0.30 * r, 0.46 * h), (0.40 * r, 0.58 * h), (0.48 * r, 0.76 * h),
            (0.50 * r, 0.90 * h), (0.47 * r, 0.985 * h),
        ], subdiv=3)
        add_lathe(scene_mesh, 0.0, 0.0, inner, segments=seg, uv_rect=inner_rect, flip=True)
        add_disk(scene_mesh, 0.0, 0.0, inner[0][0], inner[0][1], segments=seg,
                 uv_center=((inner_rect[0] + inner_rect[2]) * 0.5, (inner_rect[1] + inner_rect[3]) * 0.5),
                 up=True)
        # 口沿环面：连接外口沿与内口沿
        r_out, y_out = outer[-1]
        r_in, y_in = inner[-1]
        rim_outer: list[int] = []
        rim_inner: list[int] = []
        u0, v0, u1, v1 = wall_rect
        for i in range(seg + 1):
            th = 2.0 * math.pi * i / seg
            u = u0 + (u1 - u0) * (i / seg)
            rim_outer.append(scene_mesh.add_vertex(
                (r_out * math.cos(th), y_out, r_out * math.sin(th)), (u, v0 + (v1 - v0) * 0.02)))
            rim_inner.append(scene_mesh.add_vertex(
                (r_in * math.cos(th), y_in, r_in * math.sin(th)), (u, v0 + (v1 - v0) * 0.05)))
        for i in range(seg):
            a, b = rim_outer[i], rim_outer[i + 1]
            c, d = rim_inner[i + 1], rim_inner[i]
            scene_mesh.faces.append((a, d, c))
            scene_mesh.faces.append((a, c, b))
        return {"mesh": scene_mesh, "atlas": atlas.img,
                "kd": style.get("color", base_rgb),
                "ks": float(style.get("ks", 0.42)), "ns": float(style.get("ns", 72.0))}

    # ---------------- cylinder ----------------
    if shape == "cylinder":
        r = float(dims["radius"]); h = float(dims["height"])
        top_img = textures.get("top")
        base_rgb = DEFAULT_COLORS_RGB.get("cup", (0.80, 0.80, 0.82))
        if top_img is not None:
            mean_rgb = mean_rgb_bgr01(top_img)
            lum = 0.2126 * mean_rgb[0] + 0.7152 * mean_rgb[1] + 0.0722 * mean_rgb[2]
            if 0.06 < lum < 0.92:
                base_rgb = tuple(0.6 * c + 0.4 * base_rgb[i] for i, c in enumerate(mean_rgb))
        atlas = Atlas(512, 512, bg_bgr=(128, 128, 128))
        wall_rect = atlas.place(make_ceramic_texture(base_rgb, (256, 512)), (0, 0, 256, 512))
        mesh = ProcMesh()
        add_cylinder(mesh, 0.0, 0.0, 0.0, r, h, segments=int(style.get("segments", 40)), uv_rect=wall_rect)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", base_rgb),
                "ks": float(style.get("ks", 0.35)), "ns": float(style.get("ns", 60.0))}

    # ---------------- ellipsoid ----------------
    if shape == "ellipsoid":
        rx = float(dims["rx"]); ry = float(dims["ry"]); rz = float(dims["rz"])
        mesh = ProcMesh()
        add_ellipsoid(mesh, 0.0, 0.0, 0.0, rx, ry, rz,
                      segments=int(style.get("segments", 32)), rings=int(style.get("rings", 14)))
        return {"mesh": mesh, "atlas": None,
                "kd": style.get("color", (0.24, 0.24, 0.27)),
                "ks": float(style.get("ks", 0.25)), "ns": float(style.get("ns", 40.0))}

    raise ValueError(f"未知的程序化形状: {shape}")


# 默认尺寸/材质参数表（当 objects_spec.json / 检测都没有给出时使用）
DEFAULT_HEIGHTS_CM: dict[str, float] = {
    "laptop": 2.0, "laptop_closed": 2.4, "book": 2.0, "phone": 0.8, "tissue_box": 9.0,
    "drawer_box": 13.0,
    "mug": 9.5, "cup": 9.5, "mouse": 3.5, "earphone_case": 2.6, "keyboard": 1.8, "monitor": 32.0,
    "bottle": 22.0, "bowl": 5.0, "apple": 7.5, "orange": 7.5, "banana": 3.5,
    "clock": 12.0, "vase": 16.0, "plant": 18.0, "toy": 10.0,
    "glasses_case": 4.0, "pen": 1.1,
    "remote": 2.0, "scissors": 1.0, "default": 5.0,
}

DEFAULT_COLORS_RGB: dict[str, tuple[float, float, float]] = {
    "laptop": (0.26, 0.27, 0.29), "laptop_closed": (0.17, 0.18, 0.20),
    "book": (0.62, 0.28, 0.22), "phone": (0.10, 0.11, 0.14),
    "tissue_box": (0.86, 0.86, 0.84), "drawer_box": (0.74, 0.34, 0.17), "mug": (0.80, 0.80, 0.82), "cup": (0.80, 0.80, 0.82),
    "mouse": (0.24, 0.24, 0.27), "earphone_case": (0.17, 0.19, 0.23), "keyboard": (0.22, 0.22, 0.24), "monitor": (0.14, 0.14, 0.16),
    "bottle": (0.55, 0.70, 0.82),
    "bowl": (0.85, 0.85, 0.88), "apple": (0.78, 0.18, 0.16), "orange": (0.90, 0.52, 0.12),
    "banana": (0.92, 0.84, 0.25), "clock": (0.30, 0.30, 0.33), "vase": (0.55, 0.62, 0.72),
    "plant": (0.25, 0.55, 0.28), "toy": (0.85, 0.55, 0.30), "remote": (0.15, 0.15, 0.17),
    "glasses_case": (0.88, 0.87, 0.83), "pen": (0.20, 0.21, 0.25),
    "default": (0.65, 0.65, 0.68),
}


def infer_shape(label: str, explicit_shape: str | None = None) -> str:
    if explicit_shape:
        return explicit_shape.lower()
    lb = (label or "").lower()
    if lb in ("laptop_closed", "closed_laptop", "laptop closed", "closed laptop", "合盖笔记本") \
            or "合盖" in lb:
        return "laptop_closed"
    if lb in ("laptop", "notebook_pc"):
        return "laptop"
    if (lb in ("glasses_case", "glasses case", "pencil_case", "pencil case", "pen_case",
               "eyeglass case", "眼镜盒", "眼镜包", "笔袋", "眼镜盒/笔袋")
            or "glasses" in lb or "eyeglass" in lb or "眼镜盒" in lb or "笔袋" in lb):
        return "glasses_case"
    if lb in ("pen", "钢笔", "签字笔", "圆珠笔", "中性笔") \
            or lb.startswith("pen_") or lb.endswith("_pen"):
        return "pen"
    if "monitor" in lb or "display" in lb or "显示器" in lb or "屏幕" in lb or lb == "tv":
        return "monitor"
    if "keyboard" in lb or "键盘" in lb:
        return "keyboard"
    if "plant" in lb or "绿植" in lb or "盆栽" in lb or "花" in lb:
        return "plant"
    if "banana" in lb or "香蕉" in lb:
        return "banana"
    if "tissue" in lb or "纸巾" in lb:
        return "tissue_box"
    if "drawer" in lb or "storage_box" in lb or "收纳" in lb or "抽屉" in lb:
        return "drawer_box"
    if "book" in lb or "书" in lb:
        return "book"
    if "earphone" in lb or "earbud" in lb or "耳机" in lb or "充电盒" in lb:
        return "earphone_case"
    if "phone" in lb or "手机" in lb:
        return "phone"
    if "mug" in lb or "cup" in lb or "杯" in lb:
        return "mug"
    if "mouse" in lb or "鼠标" in lb:
        return "mouse"
    if "bottle" in lb or "vase" in lb or "jar" in lb:
        return "vase"
    if "apple" in lb or "orange" in lb or "fruit" in lb:
        return "ellipsoid"
    return "box"