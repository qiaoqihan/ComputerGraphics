"""TabletopGen 风格的正交俯视渲染-对比位姿估计（纯 numpy/cv2 实现）。

对应 TabletopGen ``modules/estimate_rotation_single_obj.py`` 的核心思想：
把物体 mesh 渲染成候选旋转角度下的轮廓/彩色图，与实拍实例的轮廓、边缘
和外观做匹配，从而估计平面内 yaw（以及少量平移/尺度）。原实现依赖
PyTorch3D 可微渲染 + LPIPS/DINO；本管线没有这些依赖，因此：

1. 用桌面世界平面上的正交俯视软件光栅器渲染候选 yaw 下的 mask 与带贴图
   彩色图（z-buffer 取最高 y 的像素，Lambert 顶光近似）；
2. 轮廓损失 = 1 - IoU + 边缘 Chamfer 距离（像素距离变换得到）；
3. 外观损失 = 重叠区逐通道归一化后的 RGB L1（抵消曝光/白平衡差异，保留
   图案/朝向差异，是 LPIPS/DINO 的轻量替代）；
4. 先用轮廓做 360° 粗扫筛出若干候选，再对候选做带贴图外观评估，最后局部
   精修 yaw 与尺度/中心。

该模块主要用于**外部 3D 资产**（Tripo / 混元导出）在已有实例掩膜时的
朝向细化；也提供离线 API 供测试或其它脚本调用。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .asset_norm import (
    UP_AXIS_MATRICES,
    _extract_texture,
    _material_color,
    _rotate_y,
    auto_align_mesh_axes,
    load_mesh_any,
)
from .geometry import norm_angle_90, wrap_angle_deg
from .homography import table_plane_to_rectified_pixel
from .silhouette_fit import _RasterGrid


@dataclass
class RenderMesh:
    """供俯视光栅化使用的规范化网格（局部长边 = 1，XZ 居中，底面 y=0）。"""

    verts: np.ndarray                                   # (N,3) 局部归一化 cm
    faces: np.ndarray                                   # (F,3)
    uv: np.ndarray | None = None                        # (N,2) 每顶点 UV（图像约定可选 v 翻转）
    texture_bgr: np.ndarray | None = None               # 纹理图（BGR uint8）
    kd: tuple[float, float, float] = (0.72, 0.72, 0.74)
    aspect_depth: float = 1.0                           # 短边/长边
    aspect_height: float = 0.5                          # 高/长边
    # 纹理 v 轴方向：None=未定（先尝试两种方向中外观更优者）; True/False=直接/翻转
    texture_flip_v: bool | None = None


@dataclass
class RenderObservation:
    """校正俯视网格中的实拍观测（mask + 彩色图 + 网格到世界映射）。"""

    mask: np.ndarray            # uint8 0/255
    color_bgr: np.ndarray | None  # HxWx3 uint8
    ox: float
    oz: float
    px_per_cm: float
    edge_dt: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        edges = cv2.Canny(self.mask, 50, 150)
        if int((edges > 0).sum()) < 8:
            edges = cv2.morphologyEx(self.mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        self.edge_dt = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)

    @property
    def h(self) -> int:
        return int(self.mask.shape[0])

    @property
    def w(self) -> int:
        return int(self.mask.shape[1])


def prepare_render_mesh(verts: np.ndarray | list, faces: np.ndarray | list,
                         uv: np.ndarray | None = None,
                         texture_bgr: np.ndarray | None = None,
                         kd: tuple[float, float, float] = (0.72, 0.72, 0.74),
                         long_axis_x: bool = True) -> RenderMesh:
    """把任意 cm 尺度的网格规范化为局部长边 = 1 的俯视渲染网格。

    long_axis_x=True 时若 XZ 平面长边在 Z 轴，会自动绕 Y 轴旋转 90° 使长边落在 X。
    """
    V = np.asarray(verts, dtype=np.float64).reshape(-1, 3).copy()
    F = np.asarray(faces, dtype=np.int64)
    if V.ndim != 2 or V.shape[0] < 3 or F.ndim != 2 or len(F) == 0:
        raise ValueError("网格为空，无法准备渲染")
    ext = V.max(axis=0) - V.min(axis=0)
    if long_axis_x and ext[2] > ext[0] * 1.001:
        # 绕 Y 轴旋转 90° 让 Z 长边转到 X（保持右手系）
        V = V @ np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64).T
        ext = V.max(axis=0) - V.min(axis=0)
    long_raw = float(max(ext[0], ext[2], 1e-9))
    min_v = V.min(axis=0)
    max_v = V.max(axis=0)
    cx, cz = (min_v[0] + max_v[0]) / 2.0, (min_v[2] + max_v[2]) / 2.0
    V = V - np.array([cx, min_v[1], cz], dtype=np.float64)
    V = V / long_raw
    UV = None
    if uv is not None:
        arr = np.asarray(uv, dtype=np.float64)
        if arr.shape == (len(V), 2):
            UV = arr.copy()
    return RenderMesh(
        verts=V, faces=F, uv=UV, texture_bgr=texture_bgr,
        kd=tuple(float(c) for c in kd[:3]),
        aspect_depth=float(ext[2] / long_raw), aspect_height=float(ext[1] / long_raw),
    )


def prepare_render_mesh_from_path(src_path: str | Path, up_axis: str = "Y",
                                  yaw_offset_deg: float = 0.0,
                                  max_faces: int = 3000,
                                  target_extents_cm: tuple[float, float, float] | None = None) -> RenderMesh:
    """读取外部资产并转换为俯视渲染网格（复用 asset_norm 的轴向/贴图解析）。"""
    import trimesh

    mesh = load_mesh_any(src_path)
    V = np.asarray(mesh.vertices, dtype=np.float64).copy()
    F = np.asarray(mesh.faces, dtype=np.int64).copy()
    UV = getattr(mesh.visual, "uv", None)
    UV = None if UV is None else np.asarray(UV, dtype=np.float64).copy()
    tex_bgr, has_uv = _extract_texture(mesh)
    key = (up_axis or "Y").upper()
    if key == "AUTO":
        V, _ = auto_align_mesh_axes(V, target_extents_cm)
    else:
        M_up = UP_AXIS_MATRICES.get(key, np.eye(3))
        V = V @ M_up.T
    V = _rotate_y(V, yaw_offset_deg)

    if UV is not None and len(F) > max_faces:
        try:
            tmp = trimesh.Trimesh(vertices=V, faces=F, process=False)
            tmp.visual = trimesh.visual.TextureVisuals(uv=UV)
            dec = tmp.simplify_quadric_decimation(face_count=int(max_faces))
            V2 = np.asarray(dec.vertices, dtype=np.float64)
            F2 = np.asarray(dec.faces, dtype=np.int64)
            UV2 = getattr(dec.visual, "uv", None)
            if UV2 is not None and len(UV2) == len(V2):
                V, F, UV = V2, F2, np.asarray(UV2, dtype=np.float64)
        except Exception:
            pass

    kd = _material_color(mesh, tex_bgr if has_uv else None)
    return prepare_render_mesh(V, F, UV if has_uv else None,
                               tex_bgr if has_uv else None, kd=kd)


def make_render_observation(polygon_world: np.ndarray | list,
                            rect_top_bgr: np.ndarray, table_cm: list[float],
                            rect_px_per_cm: float, max_dim: int = 180,
                            max_px_per_cm: float = 6.0) -> RenderObservation:
    """由桌面世界轮廓与校正俯视原图构造观测网格（供渲染-对比使用）。"""
    poly = np.asarray(polygon_world, dtype=np.float64).reshape(-1, 2)
    grid = _RasterGrid(poly, max_dim=max_dim, max_px_per_cm=max_px_per_cm)
    ys, xs = np.mgrid[0:grid.h, 0:grid.w]
    X = grid.ox + (xs.astype(np.float64) + 0.5) / max(grid.px_per_cm, 1e-6)
    Z = grid.oz + (ys.astype(np.float64) + 0.5) / max(grid.px_per_cm, 1e-6)
    rect_pts = table_plane_to_rectified_pixel(
        np.stack([X.ravel(), Z.ravel()], axis=1), table_cm, float(rect_px_per_cm))
    map_x = (rect_pts[:, 0] - 0.5).reshape(grid.h, grid.w).astype(np.float32)
    map_y = (rect_pts[:, 1] - 0.5).reshape(grid.h, grid.w).astype(np.float32)
    obs_color = cv2.remap(rect_top_bgr, map_x, map_y, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    return RenderObservation(mask=grid.target.copy(), color_bgr=obs_color,
                             ox=float(grid.ox), oz=float(grid.oz),
                             px_per_cm=float(grid.px_per_cm))


def _project_pixels(mesh: RenderMesh, cx: float, cz: float, yaw_deg: float,
                    width: float, obs: RenderObservation) -> tuple[np.ndarray, np.ndarray]:
    """返回候选摆放下各顶点的 (像素坐标 Nx2, 世界高度 y N)。"""
    V = mesh.verts * float(width)
    th = math.radians(float(yaw_deg))
    c, s = math.cos(th), math.sin(th)
    X = cx + V[:, 0] * c + V[:, 2] * s
    Z = cz - V[:, 0] * s + V[:, 2] * c
    px = np.stack([(X - obs.ox) * obs.px_per_cm, (Z - obs.oz) * obs.px_per_cm], axis=1)
    return px, V[:, 1].copy()


def render_mask_top(mesh: RenderMesh, cx: float, cz: float, yaw_deg: float,
                    width: float, obs: RenderObservation) -> np.ndarray:
    """快速轮廓渲染：把全部三角面投影后取并集（4-bit 定点亚像素填充）。"""
    px, _ = _project_pixels(mesh, cx, cz, yaw_deg, width, obs)
    out = np.zeros((obs.h, obs.w), dtype=np.uint8)
    for tri in mesh.faces:
        pts = np.round(px[tri] * 16.0).astype(np.int32)
        cv2.fillPoly(out, [pts], 255, shift=4)
    return out


def render_color_top(mesh: RenderMesh, cx: float, cz: float, yaw_deg: float,
                     width: float, obs: RenderObservation,
                     flip_v: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
    """正交俯视彩色光栅化（z-buffer 取最高 y + 顶点 UV 贴图 + 顶光 Lambert）。

    返回 (mask uint8, color_bgr uint8)。未带贴图时使用材质 kd 纯色。
    """
    px, vy = _project_pixels(mesh, cx, cz, yaw_deg, width, obs)
    H, W = obs.h, obs.w
    color = np.zeros((H, W, 3), dtype=np.float64)
    zbuf = np.full((H, W), -np.inf, dtype=np.float64)
    mask = np.zeros((H, W), dtype=np.uint8)
    V = mesh.verts
    has_tex = bool(mesh.texture_bgr is not None and mesh.uv is not None
                   and len(mesh.uv) == len(V))
    if has_tex:
        tex = mesh.texture_bgr
        th, tw = tex.shape[:2]
        texf = tex.astype(np.float64)
        use_flip = bool(mesh.texture_flip_v) if flip_v is None and mesh.texture_flip_v is not None \
            else bool(flip_v)
        UV = mesh.uv
    else:
        kd_bgr = np.array([mesh.kd[2], mesh.kd[1], mesh.kd[0]], dtype=np.float64) * 255.0

    # 世界坐标顶点（用于面法线顶光着色）
    th_rot = math.radians(float(yaw_deg))
    c, s = math.cos(th_rot), math.sin(th_rot)
    Vw = np.empty_like(V * float(width))
    Vs = V * float(width)
    Vw[:, 0] = cx + Vs[:, 0] * c + Vs[:, 2] * s
    Vw[:, 1] = Vs[:, 1]
    Vw[:, 2] = cz - Vs[:, 0] * s + Vs[:, 2] * c

    for fi, tri in enumerate(mesh.faces):
        p = px[tri]
        x0 = max(int(math.floor(float(p[:, 0].min()))), 0)
        x1 = min(int(math.ceil(float(p[:, 0].max()))), W - 1)
        y0 = max(int(math.floor(float(p[:, 1].min()))), 0)
        y1 = min(int(math.ceil(float(p[:, 1].max()))), H - 1)
        if x1 < x0 or y1 < y0:
            continue
        a, b, cc = p[0], p[1], p[2]
        den = (b[1] - cc[1]) * (a[0] - cc[0]) + (cc[0] - b[0]) * (a[1] - cc[1])
        if abs(den) < 1e-9:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((b[1] - cc[1]) * (gx - cc[0]) + (cc[0] - b[0]) * (gy - cc[1])) / den
        w1 = ((cc[1] - a[1]) * (gx - cc[0]) + (a[0] - cc[0]) * (gy - cc[1])) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not inside.any():
            continue
        depth = w0 * vy[tri[0]] + w1 * vy[tri[1]] + w2 * vy[tri[2]]
        sub_z = zbuf[y0:y1 + 1, x0:x1 + 1]
        m2 = inside & (depth >= sub_z - 1e-9)
        if not m2.any():
            continue
        # 面法线顶光因子（俯视正交视角）
        n = np.cross(Vw[tri[1]] - Vw[tri[0]], Vw[tri[2]] - Vw[tri[0]])
        nn = float(np.linalg.norm(n))
        ny = abs(float(n[1])) / nn if nn > 1e-12 else 1.0
        shade = 0.72 + 0.28 * min(1.0, ny)
        sub_mask = mask[y0:y1 + 1, x0:x1 + 1]
        sub_color = color[y0:y1 + 1, x0:x1 + 1]
        if has_tex:
            u = w0 * UV[tri[0], 0] + w1 * UV[tri[1], 0] + w2 * UV[tri[2], 0]
            v = w0 * UV[tri[0], 1] + w1 * UV[tri[1], 1] + w2 * UV[tri[2], 1]
            if use_flip:
                v = 1.0 - v
            ui = np.clip(np.round(u * (tw - 1)).astype(np.int32), 0, tw - 1)
            vi = np.clip(np.round(v * (th - 1)).astype(np.int32), 0, th - 1)
            sampled = texf[vi, ui] * shade
        else:
            sampled = np.broadcast_to(kd_bgr * shade, (y1 - y0 + 1, x1 - x0 + 1, 3))
        zbuf[y0:y1 + 1, x0:x1 + 1][m2] = depth[m2]
        sub_mask[m2] = 255
        sub_color[m2] = sampled[m2]
    return mask, np.clip(color, 0, 255).astype(np.uint8)


def _mask_iou_edge(cand_mask: np.ndarray, obs: RenderObservation) -> tuple[float, float]:
    """候选 mask 与观测 mask 的 IoU 及双向边界 Chamfer 距离（cm）。"""
    inter = int(cv2.countNonZero(cv2.bitwise_and(cand_mask, obs.mask)))
    union = int(cv2.countNonZero(cv2.bitwise_or(cand_mask, obs.mask)))
    iou = float(inter) / float(union) if union > 0 else 0.0
    c_edges = cv2.Canny(cand_mask, 50, 150)
    if int((c_edges > 0).sum()) < 8:
        c_edges = cv2.morphologyEx(cand_mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    c_dt = cv2.distanceTransform(255 - c_edges, cv2.DIST_L2, 3)
    # 反向：观测边界像素到候选边界距离
    d1 = float(obs.edge_dt[c_edges > 0].mean()) if int((c_edges > 0).sum()) > 0 else 0.0
    o_edges = cv2.Canny(obs.mask, 50, 150)
    if int((o_edges > 0).sum()) < 8:
        o_edges = cv2.morphologyEx(obs.mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    d2 = float(c_dt[o_edges > 0].mean()) if int((o_edges > 0).sum()) > 0 else 0.0
    edge_cm = 0.5 * (d1 + d2) / max(obs.px_per_cm, 1e-6)
    return iou, edge_cm


def _appearance_loss(cand_mask: np.ndarray, cand_bgr: np.ndarray,
                     obs: RenderObservation) -> float:
    """重叠区逐通道归一化后的外观 L1（0 最好），抵消曝光/白平衡差异。"""
    if obs.color_bgr is None:
        return 0.0
    overlap = (cand_mask > 0) & (obs.mask > 0)
    if int(overlap.sum()) < 16:
        return 1.0
    a = cand_bgr[overlap].astype(np.float64)
    b = obs.color_bgr[overlap].astype(np.float64)
    a_n = (a - a.mean(axis=0, keepdims=True)) / (a.std(axis=0, keepdims=True) + 8.0)
    b_n = (b - b.mean(axis=0, keepdims=True)) / (b.std(axis=0, keepdims=True) + 8.0)
    return float(np.abs(a_n - b_n).mean())


@dataclass
class RenderFitResult:
    cx: float
    cz: float
    yaw_deg: float
    width: float
    depth: float
    metrics: dict[str, Any]


def fit_pose_render_compare(mesh: RenderMesh, obs: RenderObservation,
                            cx: float, cz: float, width: float, yaw_deg: float,
                            edge_weight: float = 0.015,
                            appearance_weight: float = 0.35,
                            min_score_gain: float = 0.012) -> RenderFitResult:
    """渲染-对比估计平面位姿：先轮廓 360° 粗扫，再对候选做外观评估与局部精修。

    仅当综合分相对初始位姿提升超过 ``min_score_gain`` 时 considered applied，
    调用方可据 metrics['applied'] 决定是否采纳。
    """
    baseline_cx, baseline_cz, baseline_w, baseline_yaw = float(cx), float(cz), float(width), float(yaw_deg)
    max_shift = max(1.5, 0.10 * max(width, 1.0))
    w_min, w_max = 0.88 * baseline_w, 1.12 * baseline_w

    # 纹理 v 轴方向先验：若未指定，在最终候选上评估两种方向
    def eval_silhouette(c_x: float, c_z: float, w: float, yaw: float) -> dict[str, Any]:
        cand = render_mask_top(mesh, c_x, c_z, yaw, w, obs)
        iou, edge_cm = _mask_iou_edge(cand, obs)
        return {"cx": c_x, "cz": c_z, "w": w, "yaw": yaw,
                "iou": iou, "edge_cm": edge_cm,
                "sil_score": iou - edge_weight * edge_cm}

    def eval_full(cand: dict[str, Any], flip_v: bool | None = None) -> dict[str, Any]:
        render_m, render_c = render_color_top(
            mesh, cand["cx"], cand["cz"], cand["yaw"], cand["w"], obs, flip_v=flip_v)
        iou, edge_cm = _mask_iou_edge(render_m, obs)
        app = _appearance_loss(render_m, render_c, obs) if mesh.texture_bgr is not None and mesh.uv is not None else 0.0
        score = iou - edge_weight * edge_cm - appearance_weight * app
        out = dict(cand)
        out.update({"iou": iou, "edge_cm": edge_cm, "appearance": app,
                    "score": score, "sil_score": iou - edge_weight * edge_cm})
        return out

    # 1) 轮廓 360° 粗扫（15° 步长）
    coarse: list[dict[str, Any]] = []
    for ang in np.arange(-180.0, 180.0, 15.0):
        coarse.append(eval_silhouette(baseline_cx, baseline_cz, baseline_w, float(ang)))
    base = eval_silhouette(baseline_cx, baseline_cz, baseline_w, baseline_yaw)
    coarse.sort(key=lambda d: -d["sil_score"])
    # 非极大值抑制：保留彼此 yaw 间隔 >= 25° 的若干候选（最多 8 个，覆盖 360°）+ 初始 yaw
    cands: list[dict[str, Any]] = []
    for c in coarse:
        if all(abs(wrap_angle_deg(c["yaw"] - q["yaw"])) >= 25.0 for q in cands):
            cands.append(c)
        if len(cands) >= 8:
            break
    if all(abs(wrap_angle_deg(base["yaw"] - q["yaw"])) >= 25.0 for q in cands):
        cands.append(base)

    has_appearance = bool(mesh.texture_bgr is not None and mesh.uv is not None)
    use_color = has_appearance and obs.color_bgr is not None
    flip_choice: bool | None = None
    best: dict[str, Any]
    if use_color:
        if mesh.texture_flip_v is None:
            # 纹理 v 轴方向未知：在前几个轮廓候选上同时试两种 v 方向，取综合分更高者
            best_false = max((eval_full(c, flip_v=False) for c in cands[:4]),
                             key=lambda d: d["score"])
            best_true = max((eval_full(c, flip_v=True) for c in cands[:4]),
                            key=lambda d: d["score"])
            flip_choice = bool(best_true["score"] > best_false["score"])
        else:
            flip_choice = bool(mesh.texture_flip_v)
        base_full = eval_full(base, flip_v=flip_choice)
        scored = [base_full] + [eval_full(c, flip_v=flip_choice) for c in cands]
        best = max(scored, key=lambda d: d["score"])
    else:
        base_full = dict(base)
        base_full["score"] = base["sil_score"]
        base_full["appearance"] = 0.0
        best = max(cands + [base], key=lambda d: d["sil_score"])
        best = dict(best)
        best.setdefault("score", best["sil_score"])
        best.setdefault("appearance", 0.0)

    # 2) 局部 yaw 精修（带外观；无贴图则用轮廓）
    for yaw_step in (5.0, 2.5, 1.0):
        cur = dict(best)
        for off in (-yaw_step, -0.5 * yaw_step, 0.5 * yaw_step, yaw_step):
            trial = dict(cur)
            trial["yaw"] = cur["yaw"] + off
            cand = eval_full(trial, flip_v=flip_choice) if use_color else eval_silhouette(
                trial["cx"], trial["cz"], trial["w"], trial["yaw"])
            cand_key = cand["score"] if use_color else cand["sil_score"]
            best_key = best["score"] if use_color else best["sil_score"]
            if cand_key > best_key + 1e-6:
                best = cand

    # 3) 尺度与中心精修（快速轮廓评估；有贴图时仅在轮廓提升后确认完整分）
    def consider_geometry(cand: dict[str, Any]) -> None:
        nonlocal best
        improved = cand["sil_score"] > float(best.get("sil_score", -1e9)) + 1e-6
        if not improved:
            return
        if use_color:
            full = eval_full(cand, flip_v=flip_choice)
            if full["score"] > best["score"] + 1e-6:
                best = full
        else:
            best = cand

    for scale_step, shift_step in ((0.04, 0.5), (0.02, 0.25)):
        cur = dict(best)
        for f in (1.0 - scale_step, 1.0 + scale_step):
            w = float(np.clip(cur["w"] * f, w_min, w_max))
            consider_geometry(eval_silhouette(cur["cx"], cur["cz"], w, cur["yaw"]))
        cur = dict(best)
        for dx, dz in ((-shift_step, 0.0), (shift_step, 0.0), (0.0, -shift_step), (0.0, shift_step)):
            nx = float(np.clip(cur["cx"] + dx, baseline_cx - max_shift, baseline_cx + max_shift))
            nz = float(np.clip(cur["cz"] + dz, baseline_cz - max_shift, baseline_cz + max_shift))
            consider_geometry(eval_silhouette(nx, nz, cur["w"], cur["yaw"]))

    # 最终指标（保证含完整 score/appearance）
    final = eval_full(best, flip_v=flip_choice) if use_color else best
    final_score = float(final.get("score", final.get("sil_score", -1.0)))
    base_iou = float(base["iou"])
    applied = bool(final_score >= float(base_full["score"]) + min_score_gain
                   and final.get("iou", 0.0) >= base_iou - 0.02)
    yaw_out = wrap_angle_deg(float(final["yaw"]))
    w_out = float(final["w"])
    d_out = float(mesh.aspect_depth * w_out)
    if d_out > w_out:
        w_out, d_out = d_out, w_out
        yaw_out = wrap_angle_deg(yaw_out - 90.0)  # 局部 X 换成原 Z 轴，与 silhouette_fit 约定一致
    metrics = {
        "method": "render_compare",
        "applied": applied,
        "texture_used": bool(use_color),
        "texture_flip_v": flip_choice,
        "score_before": round(float(base_full["score"]), 4),
        "score_after": round(final_score, 4),
        "iou_before": round(base_iou, 4),
        "iou_after": round(float(final["iou"]), 4),
        "edge_cm_before": round(float(base["edge_cm"]), 3),
        "edge_cm_after": round(float(final["edge_cm"]), 3),
        "appearance_after": round(float(final.get("appearance", 0.0)), 4),
        "yaw_before": round(baseline_yaw, 3),
        "yaw_after": round(yaw_out, 3),
        "width_before": round(baseline_w, 3),
        "width_after": round(w_out, 3),
        "center_before": [round(baseline_cx, 3), round(baseline_cz, 3)],
        "center_after": [round(float(final["cx"]), 3), round(float(final["cz"]), 3)],
        "candidates_tried": int(len(cands)),
    }
    return RenderFitResult(
        cx=float(final["cx"]) if applied else baseline_cx,
        cz=float(final["cz"]) if applied else baseline_cz,
        yaw_deg=float(yaw_out) if applied else wrap_angle_deg(baseline_yaw),
        width=float(w_out) if applied else baseline_w,
        depth=float(d_out) if applied else float(mesh.aspect_depth * baseline_w),
        metrics=metrics,
    )