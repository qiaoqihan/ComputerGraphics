"""生成合成自测数据（两张场景：main_desk / generalize_desk），用于在 C 的实拍照片到位前
端到端验证整条管线（俯拍单应性、YOLO/补标融合、布局约束、solvePnP、程序化/外部资产导出、校验）。

生成内容（默认写到 TabletopHW/demo/）：
  demo/01_采集与原始资产/<scene>/top.jpg, view1.jpg, objects_spec.json
  demo/01_采集与原始资产/annotations/<scene>.json
  demo/01_采集与原始资产/assets_raw/mug/mug.obj/.mtl/mug_tex.png   （模拟 Tripo 导出的带贴图杯子）

运行：
  & D:\\PythonSource\\py312\\python.exe tools\\tabletop_pipeline\\tests\\make_synth_scene.py --out D:\\Documents\\ComputerGraphics\\TabletopHW\\demo
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

# 允许直接从 tools/tabletop_pipeline/tests 运行
THIS = Path(__file__).resolve()
PKG_PARENT = THIS.parents[2]  # tools/
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from tabletop_pipeline.geometry import footprint_corners_world  # noqa: E402
from tabletop_pipeline.io_utils import ensure_dir, imread_unicode, imwrite_unicode, save_json  # noqa: E402
from tabletop_pipeline.obj_writer import write_mtl, write_obj  # noqa: E402
from tabletop_pipeline.procedural import (  # noqa: E402
    ProcMesh, add_cylinder, make_default_screen_texture, make_keyboard_texture,
)

TABLE_W, TABLE_D, TABLE_T = 120.0, 60.0, 3.0
TABLE_H = 75.0
IMG_W, IMG_H = 1600, 1200

# ---------------- 顶视相机（近似垂直俯拍） ----------------
TOP_H = 200.0
TOP_F = 2400.0
TOP_CX, TOP_CY = IMG_W / 2.0, IMG_H / 2.0


def top_proj(p) -> np.ndarray:
    x, y, z = [float(v) for v in p]
    denom = TOP_H - y
    return np.array([TOP_CX + TOP_F * x / denom, TOP_CY + TOP_F * z / denom], dtype=np.float64)


# ---------------- view1 主视角相机 ----------------
VIEW_C = np.array([66.0, 84.0, 126.0], dtype=np.float64)
VIEW_T = np.array([0.0, 1.0, 0.0], dtype=np.float64)
VIEW_F = 1250.0  # px
VIEW_CX, VIEW_CY = IMG_W / 2.0, IMG_H / 2.0
_fwd = VIEW_T - VIEW_C
VIEW_FWD = _fwd / np.linalg.norm(_fwd)
_right = np.cross(VIEW_FWD, np.array([0.0, 1.0, 0.0]))
VIEW_RIGHT = _right / np.linalg.norm(_right)
VIEW_UP = np.cross(VIEW_RIGHT, VIEW_FWD)


def view1_proj(p) -> np.ndarray:
    d = np.asarray(p, dtype=np.float64) - VIEW_C
    xc = float(d @ VIEW_RIGHT)
    yc = -float(d @ VIEW_UP)
    zc = float(d @ VIEW_FWD)
    zc = max(zc, 1e-6)
    return np.array([VIEW_CX + VIEW_F * xc / zc, VIEW_CY + VIEW_F * yc / zc], dtype=np.float64)


def rot_y(yaw_deg: float, p) -> np.ndarray:
    t = math.radians(yaw_deg)
    c, s = math.cos(t), math.sin(t)
    x, y, z = [float(v) for v in p]
    return np.array([x * c + z * s, y, -x * s + z * c], dtype=np.float64)


def solid(rgb, size=(256, 256)) -> np.ndarray:
    w, h = size
    r, g, b = [int(max(0, min(255, round(255 * c)))) for c in rgb]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (b, g, r)
    return img


# ---------------- 纹理生成 ----------------
def make_wood_texture(w: int = 1024, h: int = 512) -> np.ndarray:
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grain = 0.045 * np.sin(yy / 3.2 + 2.2 * np.sin(xx / 110.0) + 0.7 * np.sin(xx / 37.0))
    grain += rng.normal(0.0, 0.012, size=(h, w)).astype(np.float32)
    wave = 0.03 * np.sin(xx / 180.0 + yy / 90.0)
    r = 0.66 + grain + wave
    g = 0.47 + grain * 0.85 + wave * 0.9
    b = 0.29 + grain * 0.65 + wave * 0.8
    # 木板拼缝
    for y in range(0, h, h // 4):
        r[max(0, y - 1):y + 2, :] *= 0.72
        g[max(0, y - 1):y + 2, :] *= 0.70
        b[max(0, y - 1):y + 2, :] *= 0.68
    img = np.stack([b, g, r], axis=-1)
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return img


def make_book_cover(rgb, w=512, h=360) -> np.ndarray:
    img = solid(rgb, (w, h))
    overlay = img.copy()
    cv2.rectangle(overlay, (int(w * 0.06), int(h * 0.08)), (int(w * 0.94), int(h * 0.92)), (255, 255, 255), 4)
    cv2.rectangle(overlay, (int(w * 0.12), int(h * 0.12)), (int(w * 0.88), int(h * 0.30)), (245, 240, 230), -1)
    for i in range(3):
        cv2.line(overlay, (int(w * 0.16), int(h * (0.48 + 0.12 * i))),
                 (int(w * 0.70 - 0.1 * w * (i % 2)), int(h * (0.48 + 0.12 * i))), (240, 235, 225), 5)
    img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
    return img


def make_phone_tex(w=512, h=256) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = yy / max(h - 1, 1)
    r = (18 + 18 * t).astype(np.uint8)
    g = (20 + 22 * t).astype(np.uint8)
    b = (34 + 36 * t).astype(np.uint8)
    img = np.stack([b, g, r], axis=-1)
    cv2.rectangle(img, (int(w * 0.35), int(h * 0.10)), (int(w * 0.65), int(h * 0.34)), (70, 82, 110), -1)
    cv2.rectangle(img, (0, int(h * 0.85)), (w, h), (16, 16, 20), -1)
    return img


def make_tissue_top(w=512, h=300) -> np.ndarray:
    img = solid((0.90, 0.90, 0.88), (w, h))
    cv2.rectangle(img, (int(w * 0.08), int(h * 0.12)), (int(w * 0.92), int(h * 0.88)), (210, 205, 195), 3)
    cv2.ellipse(img, (w // 2, h // 2), (int(w * 0.17), int(h * 0.06)), 0, 0, 360, (95, 95, 100), -1)
    cv2.ellipse(img, (w // 2, h // 2), (int(w * 0.12), int(h * 0.035)), 0, 0, 360, (245, 245, 245), -1)
    return img


def make_mouse_tex(w=384, h=224) -> np.ndarray:
    img = solid((0.25, 0.25, 0.28), (w, h))
    cv2.ellipse(img, (w // 2, h // 2), (w // 2 - 4, h // 2 - 4), 0, 0, 360, (48, 48, 52), 4)
    cv2.line(img, (w // 2, int(h * 0.12)), (w // 2, int(h * 0.48)), (18, 18, 20), 6)
    cv2.rectangle(img, (w // 2 - 10, int(h * 0.30)), (w // 2 + 10, int(h * 0.42)), (140, 140, 145), -1)
    return img


def make_mug_texture(w=512, h=512) -> np.ndarray:
    img = solid((0.80, 0.80, 0.83), (w, h))
    cv2.rectangle(img, (0, int(h * 0.20)), (w, int(h * 0.34)), (58, 84, 180), -1)   # RGB-ish 色带（BGR 存储）
    cv2.rectangle(img, (0, int(h * 0.66)), (w, int(h * 0.78)), (58, 84, 180), -1)
    cv2.line(img, (0, int(h * 0.06)), (w, int(h * 0.06)), (90, 90, 95), 10)
    return img


def make_mock_mug_asset(out_dir: Path) -> Path:
    """模拟 Tripo 导出的带贴图 OBJ：半径 4.25cm、高 9.5cm 的圆柱杯。"""
    out_dir = ensure_dir(out_dir)
    mesh = ProcMesh()
    add_cylinder(mesh, 0.0, 0.0, 0.0, 4.25, 9.5, segments=48)
    obj_file = out_dir / "mug.obj"
    mtl_file = out_dir / "mug.mtl"
    tex_file = out_dir / "mug_tex.png"
    tex = make_mug_texture()
    imwrite_unicode(tex_file, tex)
    write_obj(obj_file, "mug", mesh.verts, mesh.uvs, mesh.faces,
              mtllib="mug.mtl", mat_name="mug_mat", scale_to_units=1.0)
    write_mtl(mtl_file, "mug_mat", kd=(0.78, 0.78, 0.82), ks=0.4, ns=80.0, map_kd="mug_tex.png")
    return obj_file


# ---------------- 场景定义（真值） ----------------
def make_scene_objects(scene: str) -> list[dict]:
    if scene == "main_desk":
        layout = [
            # id, kind, cx, cz, w, d, yaw, base_y, extra
            ("laptop", "laptop", -32.0, -4.0, 35.0, 24.0, 8.0, 0.0, {"base_t": 1.8, "screen_h": 20.3, "tilt": 15.0}),
            ("book1", "book", 20.0, -14.0, 21.0, 14.8, -10.0, 0.0, {"h": 2.0, "rgb": (0.16, 0.42, 0.46)}),
            ("book2", "book", 20.0, -14.2, 21.0, 14.8, -5.0, 2.0, {"h": 2.2, "rgb": (0.62, 0.24, 0.20)}),
            ("phone", "box", 28.0, 13.0, 15.0, 7.2, 20.0, 0.0, {"h": 0.8, "rgb": (0.10, 0.11, 0.14)}),
            ("tissue_box", "box", -3.0, -21.0, 21.0, 11.5, 0.0, 0.0, {"h": 8.5, "rgb": (0.90, 0.90, 0.88)}),
            ("mug", "cylinder", 45.0, -3.0, 8.5, 8.5, 0.0, 0.0, {"r": 4.25, "h": 9.5, "rgb": (0.80, 0.80, 0.83)}),
            ("mouse", "ellipsoid", 15.0, 1.0, 11.0, 6.2, 20.0, 0.0, {"h": 3.5, "rgb": (0.25, 0.25, 0.28)}),
        ]
    elif scene == "generalize_desk":
        layout = [
            ("laptop", "laptop", 22.0, -8.0, 35.0, 24.0, -14.0, 0.0, {"base_t": 1.8, "screen_h": 20.3, "tilt": 15.0}),
            ("book1", "book", -30.0, 8.0, 21.0, 14.8, 30.0, 0.0, {"h": 2.0, "rgb": (0.16, 0.42, 0.46)}),
            ("book2", "book", -30.2, 8.2, 21.0, 14.8, 25.0, 2.0, {"h": 2.2, "rgb": (0.62, 0.24, 0.20)}),
            ("phone", "box", -8.0, 17.0, 15.0, 7.2, -8.0, 0.0, {"h": 0.8, "rgb": (0.10, 0.11, 0.14)}),
            ("tissue_box", "box", -6.0, -23.5, 21.0, 11.5, 0.0, 0.0, {"h": 8.5, "rgb": (0.90, 0.90, 0.88)}),
            ("mug", "cylinder", -48.0, -16.0, 8.5, 8.5, 0.0, 0.0, {"r": 4.25, "h": 9.5, "rgb": (0.80, 0.80, 0.83)}),
            ("mouse", "ellipsoid", -10.0, -4.0, 11.0, 6.2, -25.0, 0.0, {"h": 3.5, "rgb": (0.25, 0.25, 0.28)}),
        ]
    else:
        raise ValueError(scene)

    objs = []
    for oid, kind, cx, cz, w, d, yaw, base_y, extra in layout:
        o = {"id": oid, "kind": kind, "cx": cx, "cz": cz, "w": w, "d": d, "yaw": yaw,
             "base_y": base_y, "extra": dict(extra)}
        if kind == "laptop":
            o["height"] = extra["base_t"] + extra["screen_h"] * math.cos(math.radians(extra["tilt"]))
        elif kind == "ellipsoid":
            o["height"] = extra["h"]
        else:
            o["height"] = extra["h"]
        o["top_y"] = base_y + o["height"]
        objs.append(o)
    return objs


def object_textures(o: dict) -> dict[str, np.ndarray]:
    kind, oid = o["kind"], o["id"]
    if kind == "laptop":
        return {"top": make_keyboard_texture((512, 352)), "screen": make_default_screen_texture((512, 512))}
    if oid == "phone":
        return {"top": make_phone_tex()}
    if oid == "tissue_box":
        return {"top": make_tissue_top()}
    if oid == "mouse":
        return {"top": make_mouse_tex()}
    if oid == "mug":
        return {"top": solid(o["extra"]["rgb"], (256, 256))}
    return {"top": make_book_cover(o["extra"]["rgb"])}


# ---------------- 渲染辅助 ----------------
def _warp_quad(img: np.ndarray, tex: np.ndarray, dst_quad: np.ndarray) -> np.ndarray:
    """把纹理图 warp 到图像上的 dst_quad（顺序 TL, TR, BR, BL）并返回带 mask 的合成结果。"""
    h, w = tex.shape[:2]
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    dst = np.asarray(dst_quad, dtype=np.float32).reshape(4, 2)
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(tex, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(dst).astype(np.int32), 255)
    return warped, mask


def _paste(img: np.ndarray, warped: np.ndarray, mask: np.ndarray) -> None:
    m = mask.astype(np.float32)[..., None] / 255.0
    img[:] = (img.astype(np.float32) * (1 - m) + warped.astype(np.float32) * m).astype(np.uint8)


def _shade(rgb, factor: float) -> tuple[int, int, int]:
    r, g, b = [int(max(0, min(255, round(255 * c * factor)))) for c in rgb]
    return (b, g, r)


def draw_cuboid(img: np.ndarray, proj_fn, o: dict, tex_top: np.ndarray) -> None:
    cx, cz, yaw = o["cx"], o["cz"], o["yaw"]
    w, d = o["w"], o["d"]
    y0 = o["base_y"]
    if o["kind"] == "laptop":
        y1 = y0 + o["extra"]["base_t"]  # 笔记本底座只有 base_t 厚，屏幕面板单独画
    else:
        y1 = o["top_y"]
    rgb = o["extra"].get("rgb", (0.5, 0.5, 0.5))
    hw, hd = w / 2.0, d / 2.0

    def to_world(lx, ly, lz):
        p = rot_y(yaw, (lx, ly, lz))
        return np.array([cx + p[0], ly, cz + p[2]], dtype=np.float64)

    # 面的定义：局部法线、四个角（局部坐标）以及是否使用顶面纹理
    faces = [
        ((0, 1, 0), [(-hw, y1, -hd), (hw, y1, -hd), (hw, y1, hd), (-hw, y1, hd)], "top"),
        ((0, 0, 1), [(-hw, y0, hd), (hw, y0, hd), (hw, y1, hd), (-hw, y1, hd)], "side"),
        ((0, 0, -1), [(hw, y0, -hd), (-hw, y0, -hd), (-hw, y1, -hd), (hw, y1, -hd)], "side"),
        ((1, 0, 0), [(hw, y0, hd), (hw, y0, -hd), (hw, y1, -hd), (hw, y1, hd)], "side"),
        ((-1, 0, 0), [(-hw, y0, -hd), (-hw, y0, hd), (-hw, y1, hd), (-hw, y1, -hd)], "side"),
    ]
    cam = VIEW_C
    for n_local, corners_local, tag in faces:
        n_w = rot_y(yaw, n_local)
        center = np.mean([to_world(*c) for c in corners_local], axis=0)
        if float(np.dot(n_w, cam - center)) <= 0:
            continue
        pts_w = [to_world(*c) for c in corners_local]
        pts_px = np.array([proj_fn(p) for p in pts_w], dtype=np.float32)
        if tag == "top" and proj_fn is view1_proj:
            # 顶面纹理：TL=(-x,-z), TR=(+x,-z), BR=(+x,+z), BL=(-x,+z)
            tl = to_world(-hw, y1, -hd); tr = to_world(hw, y1, -hd)
            br = to_world(hw, y1, hd); bl = to_world(-hw, y1, hd)
            quad = np.array([proj_fn(p) for p in (tl, tr, br, bl)], dtype=np.float32)
            warped, mask = _warp_quad(img, tex_top, quad)
            _paste(img, warped, mask)
        elif tag == "top":
            tl = to_world(-hw, y1, -hd); tr = to_world(hw, y1, -hd)
            br = to_world(hw, y1, hd); bl = to_world(-hw, y1, hd)
            quad = np.array([proj_fn(p) for p in (tl, tr, br, bl)], dtype=np.float32)
            warped, mask = _warp_quad(img, tex_top, quad)
            _paste(img, warped, mask)
        else:
            light = np.array([-0.35, 0.80, 0.48]); light = light / np.linalg.norm(light)
            lam = 0.62 + 0.38 * max(0.0, float(np.dot(n_w, light)))
            cv2.fillConvexPoly(img, np.round(pts_px).astype(np.int32), _shade(rgb, lam))


def draw_laptop_screen(img: np.ndarray, o: dict, screen_tex: np.ndarray) -> None:
    cx, cz, yaw = o["cx"], o["cz"], o["yaw"]
    w, d = o["w"], o["d"]
    bt = o["extra"]["base_t"]; sh = o["extra"]["screen_h"]; tilt = math.radians(o["extra"]["tilt"])
    sw = w * 0.92
    up = np.array([0.0, math.cos(tilt), -math.sin(tilt)])
    z_h = -d / 2.0 + 0.4
    LB = np.array([-sw / 2, bt, z_h]); RB = np.array([sw / 2, bt, z_h])
    RT = RB + up * sh; LT = LB + up * sh

    def tw(p):
        q = rot_y(yaw, p)
        return np.array([cx + q[0], p[1], cz + q[2]])

    quad_w = [tw(LT), tw(RT), tw(RB), tw(LB)]  # TL, TR, BR, BL
    quad_px = np.array([view1_proj(p) for p in quad_w], dtype=np.float32)
    warped, mask = _warp_quad(img, screen_tex, quad_px)
    _paste(img, warped, mask)
    # 屏幕边框
    cv2.polylines(img, [np.round(quad_px).astype(np.int32)], True, (30, 30, 34), 3)


def draw_cylinder(img: np.ndarray, proj_fn, o: dict) -> None:
    cx, cz, y0, y1 = o["cx"], o["cz"], o["base_y"], o["top_y"]
    r = o["extra"]["r"]
    rgb = o["extra"]["rgb"]
    n = 40
    bot = [np.array([cx + r * math.cos(2 * math.pi * i / n), y0, cz + r * math.sin(2 * math.pi * i / n)]) for i in range(n)]
    top = [np.array([cx + r * math.cos(2 * math.pi * i / n), y1, cz + r * math.sin(2 * math.pi * i / n)]) for i in range(n)]
    pts_all = np.array([proj_fn(p) for p in bot + top], dtype=np.float32)
    hull = cv2.convexHull(pts_all.astype(np.int32))
    cv2.fillConvexPoly(img, hull.astype(np.int32), _shade(rgb, 0.86))
    top_px = np.array([proj_fn(p) for p in top], dtype=np.float32)
    cv2.fillConvexPoly(img, np.round(top_px).astype(np.int32), _shade(rgb, 1.0))
    inner = np.array([proj_fn(np.array([cx + r * 0.72 * math.cos(2 * math.pi * i / n), y1,
                                        cz + r * 0.72 * math.sin(2 * math.pi * i / n)])) for i in range(n)], dtype=np.float32)
    cv2.fillConvexPoly(img, np.round(inner).astype(np.int32), _shade((0.32, 0.24, 0.18), 1.0))


def draw_ellipsoid(img: np.ndarray, proj_fn, o: dict) -> None:
    cx, cz, yaw = o["cx"], o["cz"], o["yaw"]
    rx, rz = o["w"] / 2.0, o["d"] / 2.0
    ry = o["height"] / 2.0
    cy = o["base_y"] + ry
    rgb = o["extra"]["rgb"]
    pts = []
    for i in range(20):
        lat = -math.pi / 2 + math.pi * (i + 0.5) / 20
        for j in range(28):
            lon = 2 * math.pi * j / 28
            lp = (rx * math.cos(lat) * math.cos(lon), ry * math.sin(lat), rz * math.cos(lat) * math.sin(lon))
            rp = rot_y(yaw, lp)
            pts.append(proj_fn(np.array([cx + rp[0], cy + rp[1], cz + rp[2]])))
    hull = cv2.convexHull(np.array(pts, dtype=np.float32).astype(np.int32))
    cv2.fillConvexPoly(img, hull.astype(np.int32), _shade(rgb, 0.9))
    # 顶部高光
    top_pts = []
    for j in range(28):
        lon = 2 * math.pi * j / 28
        lp = (rx * 0.55 * math.cos(lon), ry * 0.92, rz * 0.55 * math.sin(lon))
        rp = rot_y(yaw, lp)
        top_pts.append(proj_fn(np.array([cx + rp[0], cy + rp[1], cz + rp[2]])))
    cv2.fillConvexPoly(img, np.round(np.array(top_pts, dtype=np.float32)).astype(np.int32), _shade(rgb, 1.12))


def render_top(objects: list[dict], textures: dict[str, dict], out_path: Path) -> list[list[float]]:
    rng = np.random.default_rng(3)
    img = np.full((IMG_H, IMG_W, 3), (206, 200, 188), dtype=np.uint8)
    # 轻微背景渐变
    grad = np.linspace(0.94, 1.04, IMG_H, dtype=np.float32)[:, None, None]
    img = np.clip(img.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    # 桌面木纹
    wood = make_wood_texture()
    tw = np.array([[-TABLE_W / 2, -TABLE_D / 2], [TABLE_W / 2, -TABLE_D / 2],
                   [TABLE_W / 2, TABLE_D / 2], [-TABLE_W / 2, TABLE_D / 2]])
    corners = np.array([top_proj([x, 0.0, z]) for x, z in tw], dtype=np.float32)
    warped, mask = _warp_quad(img, wood, corners)
    _paste(img, warped, mask)

    # 桌面四角标记线（略微内缩的阴影线）
    cv2.polylines(img, [np.round(corners).astype(np.int32)], True, (110, 88, 60), 3)

    # 物体按高度从低到高绘制（叠放物体后画）
    def _draw_h(o):
        if o["kind"] == "laptop":
            return o["base_y"] + o["extra"]["base_t"]
        return o["top_y"]

    for o in sorted(objects, key=_draw_h):
        k = o["kind"]
        if k == "cylinder":
            draw_cylinder(img, top_proj, o)
        elif k == "ellipsoid":
            draw_ellipsoid(img, top_proj, o)
        else:
            # 盒子/笔记本：画投影后的顶面纹理
            top_y = _draw_h(o)
            fp = footprint_corners_world(o["cx"], o["cz"], o["w"], o["d"], o["yaw"])
            top_w = [np.array([p[0], top_y, p[1]]) for p in fp]  # TL, BL, BR, TR
            tl, bl, br, tr = top_w
            quad = np.array([top_proj(p) for p in (tl, tr, br, bl)], dtype=np.float32)
            warped2, mask2 = _warp_quad(img, textures[o["id"]]["top"], quad)
            _paste(img, warped2, mask2)
            if k == "laptop":
                # 屏幕顶边（俯视下屏幕向后倾斜，露出上边缘一条深色细边）
                bt = o["extra"]["base_t"]; sh = o["extra"]["screen_h"]
                tilt = math.radians(o["extra"]["tilt"])
                sw = o["w"] * 0.92
                up = np.array([0.0, math.cos(tilt), -math.sin(tilt)])
                zh = -o["d"] / 2.0 + 0.4
                lb = np.array([-sw / 2, bt, zh]); rb = np.array([sw / 2, bt, zh])
                lt = lb + up * sh; rt = rb + up * sh
                quad_edge = []
                for p in (lt, rt):
                    q = rot_y(o["yaw"], p)
                    quad_edge.append(top_proj([o["cx"] + q[0], p[1], o["cz"] + q[2]]))
                cv2.line(img, tuple(np.round(quad_edge[0]).astype(int)), tuple(np.round(quad_edge[1]).astype(int)),
                         (38, 38, 44), 5)
        # 俯视图轻微轮廓
        if k in ("box", "laptop"):
            fp0 = footprint_corners_world(o["cx"], o["cz"], o["w"], o["d"], o["yaw"])
            pts0 = np.array([top_proj([p[0], 0.0, p[1]]) for p in fp0], dtype=np.float32)
            cv2.polylines(img, [np.round(pts0).astype(np.int32)], True, (70, 60, 50), 1)
    # 给图像加一点噪声，接近照片
    noise = rng.normal(0, 2.2, size=img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    imwrite_unicode(out_path, img, quality=92)
    return corners.tolist()


def render_view1(objects: list[dict], textures: dict[str, dict], out_path: Path) -> list[list[float]]:
    rng = np.random.default_rng(11)
    # 背景：墙面 + 地面渐变
    img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    for y in range(IMG_H):
        t = y / IMG_H
        r = int(196 - 40 * t); g = int(194 - 44 * t); b = int(188 - 48 * t)
        img[y, :] = (b, g, r)

    # 桌面木纹
    wood = make_wood_texture()
    tw = np.array([[-TABLE_W / 2, 0.0, -TABLE_D / 2], [TABLE_W / 2, 0.0, -TABLE_D / 2],
                   [TABLE_W / 2, 0.0, TABLE_D / 2], [-TABLE_W / 2, 0.0, TABLE_D / 2]])
    corners = np.array([view1_proj(p) for p in tw], dtype=np.float32)
    warped, mask = _warp_quad(img, wood, corners)
    _paste(img, warped, mask)
    cv2.polylines(img, [np.round(corners).astype(np.int32)], True, (105, 82, 55), 3)

    # 简单桌面厚度（前侧立面）
    front_bottom = np.array([view1_proj(p) for p in [
        [-TABLE_W / 2, -TABLE_T, TABLE_D / 2], [TABLE_W / 2, -TABLE_T, TABLE_D / 2],
        [TABLE_W / 2, 0.0, TABLE_D / 2], [-TABLE_W / 2, 0.0, TABLE_D / 2]]], dtype=np.float32)
    cv2.fillConvexPoly(img, np.round(front_bottom).astype(np.int32), (78, 92, 118))

    # 物体按相机距离远->近绘制
    prims: list[tuple[float, str, dict]] = []
    for o in objects:
        center = np.array([o["cx"], o["base_y"] + o["height"] / 2.0, o["cz"]])
        dist = float(np.linalg.norm(center - VIEW_C))
        if o["kind"] == "laptop":
            # 屏幕中心更靠后，距离略大；先画屏幕再画底座
            bt = o["extra"]["base_t"]; tilt = math.radians(o["extra"]["tilt"]); sh = o["extra"]["screen_h"]
            sc = np.array([o["cx"], bt + 0.5 * sh * math.cos(tilt), o["cz"] - o["d"] / 2.0 - 0.5 * sh * math.sin(tilt)])
            prims.append((float(np.linalg.norm(sc - VIEW_C)), "screen", o))
        prims.append((dist, o["kind"], o))
    prims.sort(key=lambda t: -t[0])

    for _d, kind, o in prims:
        if kind == "screen":
            draw_laptop_screen(img, o, textures[o["id"]]["screen"])
        elif kind == "cylinder":
            draw_cylinder(img, view1_proj, o)
        elif kind == "ellipsoid":
            draw_ellipsoid(img, view1_proj, o)
        else:
            draw_cuboid(img, view1_proj, o, textures[o["id"]]["top"])

    noise = rng.normal(0, 2.0, size=img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    imwrite_unicode(out_path, img, quality=92)
    return corners.tolist()


def build_scene(root: Path, scene: str) -> None:
    objects = make_scene_objects(scene)
    textures = {o["id"]: object_textures(o) for o in objects}
    sdir = ensure_dir(root / "01_采集与原始资产" / scene)

    top_corners = render_top(objects, textures, sdir / "top.jpg")
    view1_corners = render_view1(objects, textures, sdir / "view1.jpg")
    # view2 仅占位（流程不使用，正式拍摄也需要）
    imwrite_unicode(sdir / "view2.jpg", imread_unicode(sdir / "view1.jpg"), quality=85)

    # ---- annotations ----
    manual_boxes = []
    yaw_map = {}
    for o in objects:
        fp = footprint_corners_world(o["cx"], o["cz"], o["w"], o["d"], o["yaw"])
        # 俯拍"基准面投影"框（相当于检测器框住物体底部投影；模拟真实标注）
        pts = np.array([top_proj([p[0], 0.0, p[1]]) for p in fp], dtype=np.float64)
        x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        manual_boxes.append({"id": o["id"], "label": o["id"],
                             "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                             "source": "manual"})
        yaw_map[o["id"]] = float(o["yaw"])

    # 相机内参：view1 渲染所用 fx=1250 -> 35mm 等效焦距
    diag_px = math.hypot(IMG_W, IMG_H)
    f35 = VIEW_F * math.hypot(36.0, 24.0) / diag_px

    # 验证点：桌面平面上 4 个物体的中心（独立于桌面四角）
    eval_ids = ["book1", "phone", "tissue_box", "mug"]
    eval_points = []
    for oid in eval_ids:
        o = next(x for x in objects if x["id"] == oid)
        xy = view1_proj(np.array([o["cx"], 0.0, o["cz"]]))
        eval_points.append({"name": f"{oid}_center", "xy": [round(float(xy[0]), 2), round(float(xy[1]), 2)],
                            "world_xz_cm": [o["cx"], o["cz"]], "y_cm": 0.0})

    # 笔记本屏幕纹理四边形（view1 中按 TL, TR, BR, BL 点击）
    lap = next(o for o in objects if o["id"] == "laptop")
    w, d, bt = lap["w"], lap["d"], lap["extra"]["base_t"]
    sh, tilt = lap["extra"]["screen_h"], math.radians(lap["extra"]["tilt"])
    sw = w * 0.92
    up = np.array([0.0, math.cos(tilt), -math.sin(tilt)])
    z_h = -d / 2.0 + 0.4
    LB = np.array([-sw / 2, bt, z_h]); RB = np.array([sw / 2, bt, z_h])
    RT = RB + up * sh; LT = LB + up * sh

    def tw(p):
        q = rot_y(lap["yaw"], p)
        return np.array([lap["cx"] + q[0], p[1], lap["cz"] + q[2]])

    quad_px = [view1_proj(tw(p)) for p in (LT, RT, RB, LB)]
    annotations = {
        "scene": scene,
        "top_corners": [[round(float(x), 2), round(float(y), 2)] for x, y in top_corners],
        "view1_corners": [[round(float(x), 2), round(float(y), 2)] for x, y in view1_corners],
        "manual_boxes": manual_boxes,
        "object_yaw_deg": yaw_map,
        "object_size_cm": {},
        "object_position_cm": {},
        "texture_quads": {
            "laptop_screen": {"src": "view1.jpg",
                              "quad": [[round(float(x), 2), round(float(y), 2)] for x, y in quad_px],
                              "inset": 0.02},
        },
        "eval_points": eval_points,
    }
    ann_path = ensure_dir(root / "01_采集与原始资产" / "annotations") / f"{scene}.json"
    save_json(ann_path, annotations)

    # ---- objects_spec.json ----
    spec_objects = [
        {"id": "laptop", "label": "laptop", "source": "procedural", "shape": "laptop",
         "thickness_cm": 1.8, "screen_height_cm": 20.3, "screen_tilt_deg": 15.0,
         "textures": {"top": "auto", "screen": "quad:laptop_screen"},
         "scale_basis": "程序化规则物体：2D 框单应性映射长边 35cm，键盘纹理取自俯拍，屏幕纹理取自 view1 四边形"},
        {"id": "book1", "label": "book", "source": "procedural", "shape": "book",
         "thickness_cm": 2.0, "textures": {"top": "auto"},
         "scale_basis": "程序化规则物体：2D 框 + yaw 反解底面尺寸（21×14.8cm），书封纹理取自俯拍"},
        {"id": "book2", "label": "book", "source": "procedural", "shape": "book",
         "thickness_cm": 2.2, "on_top_of": "book1", "textures": {"top": "auto"},
         "scale_basis": "叠放在 book1 上（base_y = book1 顶面高度），尺寸同 book1"},
        {"id": "phone", "label": "phone", "source": "procedural", "shape": "phone",
         "thickness_cm": 0.8, "textures": {"top": "auto"},
         "scale_basis": "程序化规则物体：15×7.2cm，厚度 0.8cm"},
        {"id": "tissue_box", "label": "tissue_box", "source": "procedural", "shape": "tissue_box",
         "height_cm": 8.5, "textures": {"top": "auto"},
         "scale_basis": "YOLO 未覆盖类别 -> 人工补标；21×11.5×8.5cm，顶面纹理取自俯拍"},
        {"id": "mug", "label": "mug", "source": "tripo3d", "model_file": "assets_raw/mug/mug.obj",
         "scale_basis": "外部异形资产（模拟 Tripo 带贴图 OBJ）：按俯拍 2D 框长边 8.5cm 等比缩放，高度由资产自身比例得出"},
        {"id": "mouse", "label": "mouse", "source": "procedural", "shape": "mouse",
         "height_cm": 3.5, "textures": {"top": "auto"},
         "scale_basis": "程序化鼠标外形（超椭圆轮廓+圆顶+滚轮）：11×6.2×3.5cm，顶面纹理取自俯拍"},
    ]
    spec = {
        "scene": scene,
        "table_cm": [TABLE_W, TABLE_D, TABLE_T],
        "table_height_cm": TABLE_H,
        "scale_reference": "合成自测：桌面长宽已知 120×60cm；真实采集时改为卷尺实测或 A4 纸（21.0×29.7cm）标定",
        "camera": {"focal_mm_35": round(f35, 3)},
        "lights": None,
        "objects": spec_objects,
    }
    save_json(sdir / "objects_spec.json", spec)
    print(f"[synth] {scene}: top.jpg / view1.jpg / objects_spec.json / annotations 已生成 -> {sdir}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(THIS.parents[2].parent / "demo"),
                    help="输出根目录（默认 TabletopHW/demo）")
    args = ap.parse_args()
    root = Path(args.out)
    ensure_dir(root)
    # mock 外部资产
    mug_obj = make_mock_mug_asset(root / "01_采集与原始资产" / "assets_raw" / "mug")
    print(f"[synth] mock 外部资产: {mug_obj}")
    for scene in ("main_desk", "generalize_desk"):
        build_scene(root, scene)
    print(f"[synth] 完成：{root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())