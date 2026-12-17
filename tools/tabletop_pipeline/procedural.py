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

    # ---------------- box / tissue_box ----------------
    if shape in ("box", "tissue_box", "book", "phone"):
        w = float(dims["width"]); d = float(dims["depth"]); h = float(dims["height"])
        top_img = textures.get("top")
        if top_img is None:
            top_img = make_default_texture(label if label in ("book", "phone", "tissue_box") else "default")
        if shape == "tissue_box":
            top_img = _draw_tissue_slit(top_img)
        mean_rgb = mean_rgb_bgr01(top_img)
        side_rgb = tuple(c * 0.82 for c in mean_rgb)
        atlas = Atlas(1024, 512, bg_bgr=(128, 128, 128))
        top_rect = atlas.place(top_img, (0, 0, 768, 512))
        side_rect = atlas.solid(side_rgb, (768, 0, 1024, 512))
        mesh = ProcMesh()
        add_box(mesh, -w / 2, w / 2, 0.0, h, -d / 2, d / 2,
                uv_top=top_rect, uv_side=side_rect, uv_bottom=side_rect)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", mean_rgb),
                "ks": float(style.get("ks", 0.10)), "ns": float(style.get("ns", 20.0))}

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
        # 桌面板：顶面 y=0，向下 T
        add_box(mesh, -hw, hw, -T, 0.0, -hd, hd,
                uv_top=top_rect, uv_side=side_rect, uv_bottom=side_rect)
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
        add_box(mesh, -w / 2, w / 2, 0.0, bt, -d / 2, d / 2,
                uv_top=kb_rect, uv_side=plain_rect, uv_bottom=plain_rect)
        # 屏幕面板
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
        uvs_front = _uv_side(scr_rect)   # [BL, BR, TR, TL]
        mesh.add_quad_unshared(front, uvs_front)
        uvs_back = _uv_side(plain_rect)
        # 背面顺序反过来（TL, TR, BR, BL）
        mesh.add_quad_unshared([back[3], back[2], back[1], back[0]],
                               [uvs_back[3], uvs_back[2], uvs_back[1], uvs_back[0]])
        # 四周薄边，用面板中心自动校朝向
        center_panel = (LB + RB + RT + LT) / 4.0 - normal * 0.125
        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        for i, j in edges:
            quad = [front[i], front[j], back[j], back[i]]
            mesh.add_quad_outward(quad, _uv_side(plain_rect), center_panel)
        return {"mesh": mesh, "atlas": atlas.img,
                "kd": style.get("color", (0.26, 0.27, 0.29)),
                "ks": float(style.get("ks", 0.30)), "ns": float(style.get("ns", 45.0))}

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
        return "ellipsoid"
    if "bottle" in lb or "bottle" in lb:
        return "cylinder"
    if "apple" in lb or "orange" in lb or "fruit" in lb:
        return "ellipsoid"
    return "box"