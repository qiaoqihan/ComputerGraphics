"""规则物体程序化带 UV 的 OBJ/MTL/PNG 生成（cm 坐标系，底面中心在原点，y=0 为底面）。

支持形状：
- box / book / phone / tissue_box : 长方体 + 单张纹理图集（顶面用实拍裁图，侧面用平均色）
- desk   : 桌面板 + 4 条桌腿（顶面为校正后的桌面纹理）
- laptop : 底座 + 倾斜屏幕面板（键盘纹理 + 屏幕纹理，单图集）
- cylinder / ellipsoid : 平滑着色，纯材质（用于程序化兜底的杯子/鼠标等）

所有 UV 以图像约定（u 向右，v 向下）记录在 ProcMesh.uvs 中，写 OBJ 时统一翻转 v。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .textures import make_default_texture, mean_rgb_bgr01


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


def make_keyboard_texture(size: tuple[int, int] = (512, 512)) -> np.ndarray:
    """默认笔记本键盘纹理（深灰底座 + 键帽网格）。"""
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (52, 50, 48)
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


def make_default_screen_texture(size: tuple[int, int] = (512, 512)) -> np.ndarray:
    """默认屏幕纹理（深色桌面渐变 + 简化窗口/图标）。"""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = yy / max(h - 1, 1)
    r = (24 + 26 * t).astype(np.int32)
    g = (32 + 30 * t).astype(np.int32)
    b = (52 + 38 * t).astype(np.int32)
    img = np.stack([b, g, r], axis=-1).astype(np.uint8)
    # 顶部状态栏
    cv2.rectangle(img, (0, 0), (w, int(h * 0.055)), (38, 34, 30), -1)
    # 两个简化窗口
    cv2.rectangle(img, (int(w * 0.10), int(h * 0.18)), (int(w * 0.55), int(h * 0.60)), (70, 68, 64), -1)
    cv2.rectangle(img, (int(w * 0.10), int(h * 0.18)), (int(w * 0.55), int(h * 0.24)), (96, 92, 88), -1)
    cv2.rectangle(img, (int(w * 0.58), int(h * 0.28)), (int(w * 0.90), int(h * 0.78)), (58, 72, 92), -1)
    for i in range(5):
        y = int(h * (0.30 + 0.035 * i))
        cv2.line(img, (int(w * 0.14), y), (int(w * 0.50 - 0.06 * w * (i % 3)), y), (120, 118, 112), 2)
    # 底部 dock
    cv2.rectangle(img, (int(w * 0.28), int(h * 0.88)), (int(w * 0.72), int(h * 0.95)), (60, 58, 54), -1)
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


def _solid_bgr(rgb01: tuple[float, float, float], shade: float = 1.0) -> tuple[int, int, int]:
    r, g, b = [int(max(0, min(255, round(255 * c * shade)))) for c in rgb01]
    return b, g, r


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


def make_book_edge_texture(cover_rgb01: tuple[float, float, float],
                           size: tuple[int, int] = (256, 512)) -> np.ndarray:
    """平放书本的侧面（书页切口）纹理：中间米白纸页 + 上下封面薄边。"""
    w, h = size
    img = make_gradient_side((0.93, 0.92, 0.87), size=(w, h), top_shade=1.02,
                             bottom_shade=0.86, noise=2.0)
    # 纸页细层线
    for i in range(1, 12):
        y = int(h * i / 12)
        cv2.line(img, (0, y), (w, y), (196, 192, 180), 1)
    # 上下封面薄边（侧面厚度方向：图像顶部=书的顶面）
    band = max(6, int(h * 0.085))
    cover = np.array(_solid_bgr(cover_rgb01, 0.95), dtype=np.uint8)
    img[:band, :] = cover
    img[h - band:, :] = np.array(_solid_bgr(cover_rgb01, 0.72), dtype=np.uint8)
    # 封面边缘高光线
    cv2.line(img, (0, band), (w, band), _solid_bgr(cover_rgb01, 1.15), 1)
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
                            (x1 - b, y1, z1 - b), (x1 - b, y1, z0 - b)], _uv_top(rt))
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
              uv_rect: tuple[float, float, float, float] | None = None) -> None:
    """鼠标外形：超椭圆平面轮廓 + 前低后高的圆顶 + 独立滚轮。

    底面 y=0，长轴沿 Z（+Z 为前端），高 3.5cm 左右；顶点共享以得到平滑着色，
    顶面 UV 用平面投影与俯拍裁图对齐（TL=(-x,-z)）。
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
    wheel_r = max(0.28, min(0.55, 0.12 * depth))
    wheel_len = max(0.7, min(1.3, 0.10 * width))
    zw = 0.30 * depth
    rw = min(0.95, abs(zw) / max(b, 1e-6))
    y_surf = surf_y(rw, zw / b)
    y_w = y_surf - 0.15 * wheel_r
    wheel_uv = (0.75, 0.5, 0.75, 0.5)
    add_cylinder_between(mesh, (-wheel_len / 2.0, y_w, zw), (wheel_len / 2.0, y_w, zw),
                         radius=wheel_r, segments=18, uv_rect=wheel_uv)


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
    ring_b: list[int] = []
    ring_t: list[int] = []
    for i in range(segments + 1):
        th = 2.0 * math.pi * i / segments
        x = cx + r * math.cos(th)
        z = cz + r * math.sin(th)
        u = i / segments
        ring_b.append(mesh.add_vertex((x, y0, z), (u, 1.0)))
        ring_t.append(mesh.add_vertex((x, y1, z), (u, 0.0)))
    for i in range(segments):
        i0, i1 = i, i + 1
        # 侧面四边形：底_i, 顶_i, 顶_{i+1}, 底_{i+1} -> 外法线
        mesh.faces.append((ring_b[i0], ring_t[i0], ring_t[i1]))
        mesh.faces.append((ring_b[i0], ring_t[i1], ring_b[i1]))
    cb = mesh.add_vertex((cx, y0, cz), (0.5, 0.5))
    ct = mesh.add_vertex((cx, y1, cz), (0.5, 0.5))
    # 顶盖：center, top_{i+1}, top_i -> +Y
    base_idx_t = len(mesh.verts)
    top_ring: list[int] = []
    for i in range(segments):
        th = 2.0 * math.pi * i / segments
        top_ring.append(mesh.add_vertex((cx + r * math.cos(th), y1, cz + r * math.sin(th))))
    base_idx_b = len(mesh.verts)
    bot_ring: list[int] = []
    for i in range(segments):
        th = 2.0 * math.pi * i / segments
        bot_ring.append(mesh.add_vertex((cx + r * math.cos(th), y0, cz + r * math.sin(th))))
    for i in range(segments):
        i0, i1 = i, (i + 1) % segments
        mesh.faces.append((ct, top_ring[i1], top_ring[i0]))
        mesh.faces.append((cb, bot_ring[i0], bot_ring[i1]))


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
        shape: 'box' | 'tissue_box' | 'desk' | 'laptop' | 'cylinder' | 'ellipsoid'
        dims:  cm 尺寸，见各分支
        textures: {'top': BGR数组, 'screen': BGR数组, ...}（可选，缺失则用程序化默认纹理）
        style: {'color': (r,g,b), 'ks': float, 'ns': float, 'screen_tilt_deg': float, ...}
    返回：{'mesh': ProcMesh, 'atlas': np.ndarray|None, 'kd': (r,g,b), 'ks': float, 'ns': float}
    """
    textures = textures or {}
    style = dict(style or {})
    label = label or shape
    shape = shape.lower()

    # ---------------- box / book / phone / tissue_box ----------------
    if shape in ("box", "tissue_box", "book", "phone"):
        w = float(dims["width"]); d = float(dims["depth"]); h = float(dims["height"])
        top_img = textures.get("top")
        if top_img is None:
            top_img = make_default_texture(label if label in ("book", "phone", "tissue_box") else "default")
        if shape == "tissue_box":
            top_img = _draw_tissue_slit(top_img)
        mean_rgb = mean_rgb_bgr01(top_img)
        cover_rgb = tuple(c * 0.92 for c in mean_rgb)
        atlas = Atlas(1536, 512, bg_bgr=(128, 128, 128))
        top_rect = atlas.place(top_img, (0, 0, 768, 512))
        if shape == "book":
            side_rect = atlas.place(make_book_edge_texture(cover_rgb), (768, 0, 1024, 512))
            chamfer_rect = atlas.solid(cover_rgb, (1024, 0, 1280, 512), shade=0.95)
            bevel = float(style.get("bevel_cm", 0.14))
        elif shape == "phone":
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
                             cols=8, rows=6, phase=0.0)
            add_tissue_sheet(mesh, h, slot_w * 0.86, slot_d * 0.8, sheet_h * 0.72, white_rect,
                             cols=7, rows=5, phase=1.4)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", mean_rgb),
                "ks": float(style.get("ks", 0.16)), "ns": float(style.get("ns", 26.0))}

    # ---------------- desk ----------------
    if shape == "desk":
        W = float(dims["width"]); D = float(dims["depth"])
        T = float(dims.get("thickness", 3.0)); H = float(dims.get("height", 75.0))
        top_img = textures.get("top")
        if top_img is None:
            top_img = make_default_texture("desk", (1024, 512))
        mean_rgb = mean_rgb_bgr01(top_img)
        wood_rgb = tuple(c * 0.70 for c in mean_rgb)
        top_h = 1024
        top_w = int(round(top_h * (W / max(D, 1e-6))))
        atlas = Atlas(top_w + 256, top_h)
        top_rect = atlas.place(top_img, (0, 0, top_w, top_h))
        side_rect = atlas.solid(wood_rgb, (top_w, 0, top_w + 256, top_h))
        mesh = ProcMesh()
        hw, hd = W / 2.0, D / 2.0
        # 桌面板：顶面 y=0，向下 T（带倒角边缘）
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

    # ---------------- mouse ----------------
    if shape == "mouse":
        w = float(dims["width"]); d = float(dims["depth"]); h = float(dims["height"])
        top_img = textures.get("top")
        if top_img is None:
            top_img = make_mouse_texture()
        mean_rgb = mean_rgb_bgr01(top_img)
        atlas = Atlas(1024, 512, bg_bgr=(128, 128, 128))
        top_rect = atlas.place(top_img, (0, 0, 512, 512))
        atlas.solid((0.10, 0.10, 0.11), (512, 0, 1024, 512))
        mesh = ProcMesh()
        add_mouse(mesh, w, d, h, segments=int(style.get("segments", 40)),
                  rings=int(style.get("rings", 12)), uv_rect=top_rect)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", mean_rgb),
                "ks": float(style.get("ks", 0.32)), "ns": float(style.get("ns", 50.0))}

    # ---------------- cylinder ----------------
    if shape == "cylinder":
        r = float(dims["radius"]); h = float(dims["height"])
        mesh = ProcMesh()
        add_cylinder(mesh, 0.0, 0.0, 0.0, r, h, segments=int(style.get("segments", 40)))
        return {"mesh": mesh, "atlas": None,
                "kd": style.get("color", (0.80, 0.80, 0.82)),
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
    "laptop": 2.0, "book": 2.0, "phone": 0.8, "tissue_box": 9.0,
    "mug": 9.5, "cup": 9.5, "mouse": 3.5, "keyboard": 1.5,
    "bottle": 22.0, "bowl": 5.0, "apple": 7.5, "orange": 7.5, "banana": 3.5,
    "clock": 12.0, "vase": 16.0, "plant": 18.0, "toy": 10.0,
    "remote": 2.0, "scissors": 1.0, "default": 5.0,
}

DEFAULT_COLORS_RGB: dict[str, tuple[float, float, float]] = {
    "laptop": (0.26, 0.27, 0.29), "book": (0.62, 0.28, 0.22), "phone": (0.10, 0.11, 0.14),
    "tissue_box": (0.86, 0.86, 0.84), "mug": (0.80, 0.80, 0.82), "cup": (0.80, 0.80, 0.82),
    "mouse": (0.24, 0.24, 0.27), "keyboard": (0.22, 0.22, 0.24), "bottle": (0.55, 0.70, 0.82),
    "bowl": (0.85, 0.85, 0.88), "apple": (0.78, 0.18, 0.16), "orange": (0.90, 0.52, 0.12),
    "banana": (0.92, 0.84, 0.25), "clock": (0.30, 0.30, 0.33), "vase": (0.55, 0.62, 0.72),
    "plant": (0.25, 0.55, 0.28), "toy": (0.85, 0.55, 0.30), "remote": (0.15, 0.15, 0.17),
    "default": (0.65, 0.65, 0.68),
}


def infer_shape(label: str, explicit_shape: str | None = None) -> str:
    if explicit_shape:
        return explicit_shape.lower()
    lb = (label or "").lower()
    if lb in ("laptop", "notebook_pc"):
        return "laptop"
    if "tissue" in lb or "纸巾" in lb:
        return "tissue_box"
    if "book" in lb or "书" in lb:
        return "book"
    if "phone" in lb or "手机" in lb:
        return "phone"
    if "mug" in lb or "cup" in lb or "杯" in lb:
        return "cylinder"
    if "mouse" in lb or "鼠标" in lb:
        return "mouse"
    if "bottle" in lb or "bottle" in lb:
        return "cylinder"
    if "apple" in lb or "orange" in lb or "fruit" in lb:
        return "ellipsoid"
    return "box"