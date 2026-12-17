"""轻量软件光栅预览（带贴图 + 深度缓冲 + Blinn-Phong 着色）。

用途：Dandelion 预编译版不解析 MTL 的 map_Kd，无法直观检查 B 部分导出的贴图效果；
本模块直接读取场景目录的 metadata.json + OBJ/MTL/PNG，从场景相机渲染一张
带贴图预览图（08_textured_preview.png），同时可用于核对 UV 朝向与模型外观。

为提升物体边界/轮廓与材质的观感，预览器采用：
- SSAA 超采样抗锯齿（默认 2×2 渲染后用 INTER_AREA 下采样）；
- 共享顶点法线插值的平滑着色（硬边重复顶点仍保持锐利棱线）；
- 透视校正的双线性纹理采样；
- 读取 MTL 的 Ks/Ns 做 Blinn-Phong 高光（主光 + 辅光 + 环境项），使陶瓷、塑料、
  金属等不同材质的预览更接近 Dandelion 的 Phong 渲染效果。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .io_utils import imread_unicode, imwrite_unicode, load_json


def _quat_to_mat(q: list[float] | np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _load_obj_uv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """读取本管线写出的 OBJ（v / vt / f i/i ...），返回 V, UV, F, FUV。"""
    V: list[list[float]] = []
    UV: list[list[float]] = []
    F: list[list[int]] = []
    FUV: list[list[int]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("v "):
            V.append([float(x) for x in s.split()[1:4]])
        elif s.startswith("vt "):
            UV.append([float(x) for x in s.split()[1:3]])
        elif s.startswith("f "):
            vids, tids = [], []
            for tok in s.split()[1:]:
                p = tok.split("/")
                vids.append(int(p[0]) - 1)
                tids.append(int(p[1]) - 1 if len(p) > 1 and p[1] else -1)
            for i in range(1, len(vids) - 1):
                F.append([vids[0], vids[i], vids[i + 1]])
                FUV.append([tids[0], tids[i], tids[i + 1]])
    return (np.asarray(V, np.float64).reshape(-1, 3), np.asarray(UV, np.float64).reshape(-1, 2),
            np.asarray(F, np.int64).reshape(-1, 3), np.asarray(FUV, np.int64).reshape(-1, 3))


def _load_material(scene_dir: Path, obj_path: Path) -> tuple[np.ndarray, np.ndarray | None,
                                                              np.ndarray, float]:
    """读取 MTL：返回 (Kd, map_Kd 图像或 None, Ks, Ns 高光指数)。"""
    kd = np.array([0.7, 0.7, 0.7], dtype=np.float64)
    ks = np.array([0.12, 0.12, 0.12], dtype=np.float64)
    ns = 24.0
    map_kd = None
    mtl_file = None
    for line in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("mtllib "):
            mtl_file = s.split(None, 1)[1].strip()
            break
    if not mtl_file:
        return kd, map_kd, ks, ns
    mtl_path = scene_dir / mtl_file
    if not mtl_path.exists():
        return kd, map_kd, ks, ns
    for line in mtl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "Kd" and len(parts) >= 4:
            kd = np.array([float(v) for v in parts[1:4]], dtype=np.float64)
        elif parts[0] == "Ks" and len(parts) >= 4:
            ks = np.array([float(v) for v in parts[1:4]], dtype=np.float64)
        elif parts[0] == "Ns" and len(parts) >= 2:
            ns = max(1.0, float(parts[1]))
        elif parts[0] == "map_Kd" and len(parts) >= 2:
            tp = scene_dir / parts[-1]
            if tp.exists():
                map_kd = imread_unicode(tp)
    return kd, map_kd, ks, ns


def _vertex_normals(Vw: np.ndarray, F: np.ndarray) -> np.ndarray:
    """按面积加权计算共享顶点法线：共享顶点网格做平滑着色，重复顶点保持硬边。"""
    N = np.zeros_like(Vw)
    tri = Vw[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    return N / np.where(ln < 1e-12, 1.0, ln)


def render_scene_preview(scene_dir: str | Path, out_path: str | Path,
                         width: int = 1200, height: int = 800,
                         supersample: int = 2) -> bool:
    """从场景 metadata 相机渲染带贴图预览图；成功返回 True。

    参考常见实时预览器的 SSAA（超采样抗锯齿）做法：先按 `supersample` 倍分辨率
    光栅化（2×2 超采样覆盖物体的锯齿边界），完成后用 INTER_AREA 盒式下采样；
    同时使用顶点法线插值的平滑着色与双线性纹理采样，避免曲面物体出现折面硬边。
    """
    sd = Path(scene_dir)
    meta_path = sd / "metadata.json"
    if not meta_path.exists():
        return False
    meta: dict[str, Any] = load_json(meta_path)
    cam = meta.get("main_camera") or meta.get("camera")
    if not isinstance(cam, dict):
        return False
    W, H = int(width), int(height)
    ss = max(1, min(4, int(supersample)))
    Wr, Hr = W * ss, H * ss
    pos = np.asarray(cam["position"], dtype=np.float64)
    target = np.asarray(cam["target"], dtype=np.float64)
    fov = math.radians(float(cam.get("fov_y_degrees", 55.0)))
    fwd = target - pos
    n = float(np.linalg.norm(fwd))
    if n < 1e-9:
        return False
    fwd /= n
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    Rwc = np.stack([right, up, -fwd], axis=1)
    fy = (Hr / 2.0) / math.tan(fov / 2.0)
    fx = fy
    light_dir = np.array([0.35, 1.0, 0.55], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)
    fill_dir = np.array([-0.55, 0.65, -0.35], dtype=np.float64)
    fill_dir /= np.linalg.norm(fill_dir)

    color_buf = np.full((Hr, Wr, 3), 242, dtype=np.uint8)
    zbuf = np.full((Hr, Wr), -np.inf, dtype=np.float64)

    for g in meta.get("groups", []):
        fname = g.get("filename")
        if not fname or not (sd / fname).exists():
            continue
        obj_path = sd / fname
        V, UV, F, FUV = _load_obj_uv(obj_path)
        if len(V) == 0 or len(F) == 0:
            continue
        kd, tex, ks, ns = _load_material(sd, obj_path)
        th, tw = (tex.shape[:2] if tex is not None else (0, 0))
        objects_info = (g.get("metadata") or {}).get("objects_info") or {}
        for oinfo in objects_info.values():
            R = _quat_to_mat(oinfo.get("rotation", [0, 0, 0, 1]))
            S = np.asarray(oinfo.get("scaling", [1, 1, 1]), dtype=np.float64)
            C = np.asarray(oinfo.get("center", [0, 0, 0]), dtype=np.float64)
            Vw = (V * S) @ R.T + C
            Nw = _vertex_normals(Vw, F)
            Vc = (Vw - pos) @ Rwc
            z = Vc[:, 2]
            xs = fx * Vc[:, 0] / (-z) + Wr / 2.0
            ys = -fy * Vc[:, 1] / (-z) + Hr / 2.0
            for ti, tri in enumerate(F):
                zt = z[tri]
                if np.any(zt >= -1e-6):
                    continue
                px = np.stack([xs[tri], ys[tri]], axis=1)
                x0 = max(int(math.floor(float(px[:, 0].min()))), 0)
                x1 = min(int(math.ceil(float(px[:, 0].max()))), Wr - 1)
                y0 = max(int(math.floor(float(px[:, 1].min()))), 0)
                y1 = min(int(math.ceil(float(px[:, 1].max()))), Hr - 1)
                if x1 < x0 or y1 < y0:
                    continue
                a, b, c = px[0], px[1], px[2]
                den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
                if abs(den) < 1e-9:
                    continue
                gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
                w0 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / den
                w1 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / den
                w2 = 1.0 - w0 - w1
                mask = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
                if not mask.any():
                    continue
                iz = w0 / zt[0] + w1 / zt[1] + w2 / zt[2]
                depth = 1.0 / iz
                sub_z = zbuf[y0:y1 + 1, x0:x1 + 1]
                m2 = mask & (depth > sub_z)
                if not m2.any():
                    continue
                nrm = np.cross(Vw[tri[1]] - Vw[tri[0]], Vw[tri[2]] - Vw[tri[0]])
                nl = float(np.linalg.norm(nrm))
                if nl < 1e-12:
                    continue
                nrm /= nl
                orient = 1.0
                if float(np.dot(nrm, pos - Vw[tri].mean(axis=0))) < 0:
                    orient = -1.0
                n0 = Nw[tri[0]] * orient
                n1 = Nw[tri[1]] * orient
                n2 = Nw[tri[2]] * orient
                w0s = w0[m2]
                w1s = w1[m2]
                w2s = w2[m2]
                nvec = w0s[:, None] * n0 + w1s[:, None] * n1 + w2s[:, None] * n2
                nlen = np.linalg.norm(nvec, axis=1, keepdims=True)
                nvec = nvec / np.where(nlen < 1e-12, 1.0, nlen)
                # 透视校正插值世界坐标 -> 视线方向，用于 Blinn-Phong 高光
                iz_m = iz[m2]
                w0m = w0s / zt[0]
                w1m = w1s / zt[1]
                w2m = w2s / zt[2]
                wpos = (w0m[:, None] * Vw[tri[0]] + w1m[:, None] * Vw[tri[1]] +
                        w2m[:, None] * Vw[tri[2]]) / iz_m[:, None]
                vdir = pos[None, :] - wpos
                vlen = np.linalg.norm(vdir, axis=1, keepdims=True)
                vdir = vdir / np.where(vlen < 1e-12, 1.0, vlen)
                ndl = np.clip(nvec @ light_dir, 0.0, 1.0)
                ndl_fill = np.clip(nvec @ fill_dir, 0.0, 1.0)
                diffuse = 0.30 + 0.56 * ndl + 0.14 * ndl_fill
                hvec = light_dir[None, :] + vdir
                hlen = np.linalg.norm(hvec, axis=1, keepdims=True)
                hvec = hvec / np.where(hlen < 1e-12, 1.0, hlen)
                ndh = np.clip(np.sum(nvec * hvec, axis=1), 0.0, 1.0)
                spec_strength = np.where(ndl > 0.02, 1.0, 0.0) * 0.85
                spec = ks[None, :] * (ndh[:, None] ** ns) * spec_strength[:, None] * 255.0
                if tex is not None and FUV[ti, 0] >= 0 and len(UV) > int(FUV[ti].max()):
                    fuv = UV[FUV[ti]]
                    u = (w0m * fuv[0, 0] + w1m * fuv[1, 0] + w2m * fuv[2, 0]) / iz_m
                    v = (w0m * fuv[0, 1] + w1m * fuv[1, 1] + w2m * fuv[2, 1]) / iz_m
                    # OBJ 写出时 v 已翻转为向上；图像采样需再翻回向下；双线性采样避免贴图像素锯齿
                    tx = np.clip(u * tw - 0.5, 0.0, tw - 1.001)
                    ty = np.clip((1.0 - v) * th - 0.5, 0.0, th - 1.001)
                    ix0 = tx.astype(np.int64)
                    iy0 = ty.astype(np.int64)
                    ix1 = np.minimum(ix0 + 1, tw - 1)
                    iy1 = np.minimum(iy0 + 1, th - 1)
                    fxw = (tx - ix0)[:, None].astype(np.float32)
                    fyw = (ty - iy0)[:, None].astype(np.float32)
                    c00 = tex[iy0, ix0].astype(np.float32)
                    c10 = tex[iy0, ix1].astype(np.float32)
                    c01 = tex[iy1, ix0].astype(np.float32)
                    c11 = tex[iy1, ix1].astype(np.float32)
                    colors = (c00 * (1.0 - fxw) * (1.0 - fyw) + c10 * fxw * (1.0 - fyw) +
                              c01 * (1.0 - fxw) * fyw + c11 * fxw * fyw)
                    colors = colors * diffuse[:, None].astype(np.float32) + spec.astype(np.float32)
                else:
                    base = (kd * 255.0).astype(np.float32)[None, :]
                    colors = base * diffuse[:, None].astype(np.float32) + spec.astype(np.float32)
                ys_idx, xs_idx = np.where(m2)
                color_buf[y0 + ys_idx, x0 + xs_idx] = np.clip(colors, 0, 255).astype(np.uint8)
                sub_z[m2] = depth[m2]

    if ss > 1:
        color_buf = cv2.resize(color_buf, (W, H), interpolation=cv2.INTER_AREA)
    imwrite_unicode(out_path, color_buf)
    return True