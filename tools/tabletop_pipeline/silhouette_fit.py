"""实例掩膜轮廓拟合（参考 TabletopGen DRO 的渲染轮廓/边缘匹配思路）。

TabletopGen 在旋转估计阶段用可微渲染得到物体轮廓，再与实例掩膜计算
silhouette IoU 与边缘 Chamfer 距离来优化 yaw。本管线没有可微渲染器，
但程序化物体的顶视轮廓可以解析生成，或直接把**实际程序化网格**沿 +Y
正交投影提取俯视轮廓（与 TabletopGen 渲染实际 mesh 轮廓等价），然后在
桌面世界平面上对轮廓模板做由粗到细的位姿/尺寸搜索：

    score = IoU(模板, 掩膜) - edge_weight * mean_boundary_distance_cm

支持鼠标（超椭圆）与椭圆体等轴对称外形，也支持任意程序化形状（如双根
香蕉）的网格投影轮廓。相比 cv2.minAreaRect 直接由掩膜点集求外接矩形，
轮廓模板匹配能抵抗掩膜局部遮挡/缺口造成的朝向与尺寸偏移；结果仍归一化
为 width >= depth、yaw 属于 (-180, 180]。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .geometry import OrientedFootprint, norm_angle_90, wrap_angle_deg

SUPPORTED_SHAPES = ("mouse", "earphone_case", "ellipse", "ellipsoid")


def superellipse_polygon(width: float, depth: float, exponent: float = 2.6, n: int = 72) -> np.ndarray:
    """局部坐标系下的超椭圆轮廓（局部 X 为长轴，Z 为短轴）。"""
    a = max(0.25, float(width) / 2.0)
    b = max(0.25, float(depth) / 2.0)
    pts = []
    for i in range(n):
        th = 2.0 * math.pi * i / n
        c, s = math.cos(th), math.sin(th)
        x = a * math.copysign(abs(c) ** (2.0 / exponent), c)
        z = b * math.copysign(abs(s) ** (2.0 / exponent), s)
        pts.append((x, z))
    return np.asarray(pts, dtype=np.float64)


def ellipse_polygon(width: float, depth: float, n: int = 72) -> np.ndarray:
    return superellipse_polygon(width, depth, exponent=2.0, n=n)


def template_polygon(shape: str, width: float, depth: float) -> np.ndarray | None:
    """返回程序化形状在局部 XZ 平面的俯视轮廓；不支持则返回 None。"""
    if shape == "mouse":
        return superellipse_polygon(width, depth, exponent=2.6)
    if shape == "earphone_case":
        return superellipse_polygon(width, depth, exponent=2.25)
    if shape in ("ellipse", "ellipsoid"):
        return ellipse_polygon(width, depth)
    return None


def mesh_silhouette_contours(mesh: Any, res: int = 180, max_contours: int = 4,
                             supersample: int = 2) -> list[np.ndarray]:
    """把程序化/外部三角网格沿 +Y 正交投影并提取俯视轮廓（TabletopGen 渲染轮廓的解析替代）。

    返回局部归一化轮廓列表：坐标范围约 [-0.5, 0.5]，x 对应模板宽度，z 对应模板深度。
    实际摆放时乘 (width, depth) 即可得到世界坐标轮廓。支持多连通分支（如多根香蕉）。

    精度改进：内部以 ``supersample`` 倍分辨率、4-bit 定点（fillPoly shift=4）亚像素
    栅格化，再从高分辨率外轮廓提取并映射回归一化坐标，避免旧版整像素取整造成的
    轮廓阶梯与多根香蕉相邻处 1px 缝隙。
    """
    V = np.asarray(mesh.verts if hasattr(mesh, "verts") else mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    if V.ndim != 2 or V.shape[1] < 3 or F.ndim != 2 or len(F) == 0:
        return []
    xmin, xmax = float(V[:, 0].min()), float(V[:, 0].max())
    zmin, zmax = float(V[:, 2].min()), float(V[:, 2].max())
    if xmax - xmin < 1e-6 or zmax - zmin < 1e-6:
        return []
    res = int(max(64, res))
    ss = int(max(1, min(4, supersample)))
    S = res * ss
    px = np.stack([(V[:, 0] - xmin) / (xmax - xmin) * (S - 1),
                   (V[:, 2] - zmin) / (zmax - zmin) * (S - 1)], axis=1)
    canvas = np.zeros((S, S), dtype=np.uint8)
    for tri in F:
        pts = np.round(px[tri] * 16.0).astype(np.int32)
        cv2.fillPoly(canvas, [pts], 255, shift=4)
    # 轻微闭运算填掉共享边栅格化产生的 1px 缝隙
    kernel = np.ones((3, 3), np.uint8)
    canvas = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, kernel)
    cnts, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(4.0, 0.006 * S * S)
    kept = [c for c in cnts if cv2.contourArea(c) >= min_area]
    kept.sort(key=cv2.contourArea, reverse=True)
    out: list[np.ndarray] = []
    eps = max(0.6, S / 300.0)  # 高分辨率下更小的几何逼近容差 -> 更光滑轮廓
    for c in kept[:max_contours]:
        c2 = cv2.approxPolyDP(c.astype(np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2)
        if len(c2) < 3:
            continue
        lc = np.stack([c2[:, 0] / (S - 1) - 0.5, c2[:, 1] / (S - 1) - 0.5], axis=1)
        out.append(lc.astype(np.float64))
    return out


def _world_polygon(local_poly: np.ndarray, cx: float, cz: float, yaw_deg: float) -> np.ndarray:
    """局部 (x,z) -> 世界 (X,Z) 的向量化刚体变换（避免逐点 Python 循环）。"""
    lp = np.asarray(local_poly, dtype=np.float64).reshape(-1, 2)
    th = math.radians(float(yaw_deg))
    c, s = math.cos(th), math.sin(th)
    lx, lz = lp[:, 0], lp[:, 1]
    return np.stack([cx + lx * c + lz * s, cz - lx * s + lz * c], axis=1)


class _RasterGrid:
    """把桌面世界平面 (X,Z) 栅格化为一个用于 IoU / 边缘距离评估的局部网格。

    采用 2× 超采样覆盖率（soft coverage）代替硬二值填充：对候选轮廓在高分辨率
    画布上以 4-bit 定点亚像素栅格化，再 INTER_AREA 下采样为 0~1 覆盖率，并用
    **软 IoU**（Σmin / Σmax）评分；边缘距离在距离场上做双线性采样。这样损失函数
    随亚像素位姿连续变化，避免整像素边界量化导致的最优解锯齿/平台。
    """

    def __init__(self, target_world: np.ndarray, margin_scale: float = 0.35,
                 min_margin_cm: float = 3.0, max_dim: int = 360, max_px_per_cm: float = 4.0,
                 supersample: int = 2):
        p = np.asarray(target_world, dtype=np.float64).reshape(-1, 2)
        self.min_x = float(p[:, 0].min())
        self.max_x = float(p[:, 0].max())
        self.min_z = float(p[:, 1].min())
        self.max_z = float(p[:, 1].max())
        span = max(self.max_x - self.min_x, self.max_z - self.min_z, 2.0)
        margin = max(min_margin_cm, margin_scale * span)
        self.ox = self.min_x - margin
        self.oz = self.min_z - margin
        ex = (self.max_x + margin) - self.ox
        ez = (self.max_z + margin) - self.oz
        self.px_per_cm = float(np.clip(max_dim / max(ex, ez, 1.0), 1.5, max_px_per_cm))
        self.w = int(math.ceil(ex * self.px_per_cm)) + 1
        self.h = int(math.ceil(ez * self.px_per_cm)) + 1
        self.ss = int(max(1, min(4, supersample)))
        self.target_soft = self._soft_fill([p])
        self.target = (self.target_soft >= 0.5).astype(np.uint8) * 255
        edges = cv2.Canny(self.target, 50, 150)
        if int((edges > 0).sum()) < 16:
            edges = cv2.morphologyEx(self.target, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        # 到目标掩膜边界的距离变换（单位：像素），用于边缘 Chamfer 项
        self.edge_dt = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)

    def to_px(self, world_poly: np.ndarray, as_int: bool = True) -> np.ndarray:
        q = np.asarray(world_poly, dtype=np.float64).reshape(-1, 2)
        out = np.stack([(q[:, 0] - self.ox) * self.px_per_cm,
                        (q[:, 1] - self.oz) * self.px_per_cm], axis=1)
        return np.round(out).astype(np.int32) if as_int else out

    def _soft_fill(self, polys: list[np.ndarray]) -> np.ndarray:
        """亚像素栅格化 + 超采样下采样，返回 [0,1] float32 覆盖率图。"""
        ss = self.ss
        hi = np.zeros((self.h * ss, self.w * ss), dtype=np.uint8)
        for poly in polys:
            pts = self.to_px(poly, as_int=False) * ss
            if len(pts) >= 3:
                pts16 = np.round(pts * 16.0).astype(np.int32)
                cv2.fillPoly(hi, [pts16], 255, shift=4)
        if ss == 1:
            return hi.astype(np.float32) / 255.0
        soft = cv2.resize(hi, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return soft.astype(np.float32) / 255.0

    def _fill(self, polys: list[np.ndarray]) -> np.ndarray:
        canvas = np.zeros((self.h, self.w), dtype=np.uint8)
        for poly in polys:
            pts = self.to_px(poly, as_int=True)
            if len(pts) >= 3:
                cv2.fillPoly(canvas, [pts], 255)
        return canvas

    def score_world_polygons(self, world_polys: list[np.ndarray],
                             edge_weight: float) -> tuple[float, float, float]:
        """对单个或多个连通分量的世界轮廓计算软 IoU 与边界 Chamfer 综合分。"""
        polys = [np.asarray(p, dtype=np.float64).reshape(-1, 2) for p in world_polys]
        polys = [p for p in polys if len(p) >= 3]
        if not polys:
            return -1.0, 0.0, 1e6
        cand = self._soft_fill(polys)
        inter = float(np.minimum(self.target_soft, cand).sum())
        union = float(np.maximum(self.target_soft, cand).sum())
        iou = inter / union if union > 1e-6 else 0.0
        # 模板轮廓顶点与相邻边中点，在目标边界距离场上做双线性采样；距离越小越贴合
        samples_list = []
        for p in polys:
            pts = self.to_px(p, as_int=False)
            mids = 0.5 * (pts + np.roll(pts, -1, axis=0))
            samples_list.append(np.vstack([pts, mids]))
        samples = np.vstack(samples_list)
        sx = np.clip(samples[:, 0], 0.0, self.w - 1.001)
        sy = np.clip(samples[:, 1], 0.0, self.h - 1.001)
        ix0 = np.floor(sx).astype(np.int32)
        iy0 = np.floor(sy).astype(np.int32)
        ix1 = np.minimum(ix0 + 1, self.w - 1)
        iy1 = np.minimum(iy0 + 1, self.h - 1)
        fx = sx - ix0
        fy = sy - iy0
        dt = (self.edge_dt[iy0, ix0] * (1.0 - fx) * (1.0 - fy) +
              self.edge_dt[iy0, ix1] * fx * (1.0 - fy) +
              self.edge_dt[iy1, ix0] * (1.0 - fx) * fy +
              self.edge_dt[iy1, ix1] * fx * fy)
        edge_cm = float(dt.mean()) / max(self.px_per_cm, 1e-6)
        return iou - float(edge_weight) * edge_cm, iou, edge_cm

    def score_world_polygon(self, world_poly: np.ndarray, edge_weight: float) -> tuple[float, float, float]:
        return self.score_world_polygons([world_poly], edge_weight)

    def pca_yaw_deg(self) -> float | None:
        """由掩膜二阶矩估计长轴方向（对局部遮挡较稳健，用作 yaw 搜索初值之一）。"""
        m = cv2.moments(self.target, binaryImage=True)
        if abs(float(m.get("m00", 0.0))) < 1e-6:
            return None
        mu20 = float(m["mu20"]) / float(m["m00"])
        mu02 = float(m["mu02"]) / float(m["m00"])
        mu11 = float(m["mu11"]) / float(m["m00"])
        if abs(mu20 - mu02) < 1e-9 and abs(mu11) < 1e-9:
            return None
        theta = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)  # 网格坐标 (x, z) 下的长轴角
        # 局部 +X 在世界 (X,Z) 的方向为 (cos yaw, -sin yaw)，故 yaw = -theta
        return norm_angle_90(-math.degrees(theta))


@dataclass
class SilhouetteFitResult:
    footprint: OrientedFootprint
    metrics: dict[str, Any]


def refine_mask_footprint(fp: OrientedFootprint, polygon_world: np.ndarray | list,
                          shape: str, edge_weight: float = 0.02,
                          min_iou_gain: float = 0.004,
                          mesh_contours: list[np.ndarray] | None = None,
                          mesh_max_scale: float = 1.15) -> SilhouetteFitResult | None:
    """用轮廓模板细化掩膜物体的 (cx, cz, width, depth, yaw)。

    模板来源二选一：
    - ``mesh_contours``：由实际程序化网格正交投影得到的归一化轮廓（TabletopGen
      渲染实际 mesh 轮廓的轻量替代），支持任意形状与多连通分量；
    - 内置解析模板（mouse / ellipse / ellipsoid）。

    返回 None 表示该形状不支持轮廓模板或掩膜无效；否则返回可能被更新后的
    OrientedFootprint 以及记录 before/after 指标的 dict。
    """
    use_mesh = bool(mesh_contours)
    if not use_mesh and shape not in SUPPORTED_SHAPES:
        return None
    poly = np.asarray(polygon_world, dtype=np.float64).reshape(-1, 2)
    if len(poly) < 3:
        return None
    grid = _RasterGrid(poly)

    cx0, cz0 = float(fp.cx), float(fp.cz)
    w0, d0 = max(0.5, float(fp.width)), max(0.5, float(fp.depth))
    yaw0 = float(fp.yaw_deg)
    if use_mesh:
        max_factor, min_factor = float(mesh_max_scale), 0.80
    else:
        max_factor, min_factor = 1.35, 0.72
    max_w, max_d = max_factor * w0, max_factor * d0
    min_w, min_d = max(0.5, min_factor * w0), max(0.5, min_factor * d0)
    max_shift = max(1.5, 0.12 * max(w0, d0))

    def clamp_params(cx: float, cz: float, w: float, d: float, yaw: float):
        cx = float(np.clip(cx, cx0 - max_shift, cx0 + max_shift))
        cz = float(np.clip(cz, cz0 - max_shift, cz0 + max_shift))
        w = float(np.clip(w, min_w, max_w))
        d = float(np.clip(d, min_d, max_d))
        return cx, cz, w, d, float(yaw)

    def evaluate(cx: float, cz: float, w: float, d: float, yaw: float) -> dict[str, Any]:
        cx, cz, w, d, yaw = clamp_params(cx, cz, w, d, yaw)
        if use_mesh:
            assert mesh_contours is not None
            local_polys = [np.stack([lc[:, 0] * w, lc[:, 1] * d], axis=1)
                           for lc in mesh_contours if len(lc) >= 3]
        else:
            local = template_polygon(shape, w, d)
            assert local is not None
            local_polys = [local]
        world_polys = [_world_polygon(lp, cx, cz, yaw) for lp in local_polys]
        score, iou, edge_cm = grid.score_world_polygons(world_polys, edge_weight)
        return {"cx": cx, "cz": cz, "w": w, "d": d, "yaw": yaw,
                "score": score, "iou": iou, "edge_cm": edge_cm}

    base = evaluate(cx0, cz0, w0, d0, yaw0)
    best = dict(base)

    def consider(cand: dict[str, Any]) -> None:
        nonlocal best
        if cand["score"] > best["score"] + 1e-6:
            best = cand

    # 1) 粗搜 yaw：
    #    - 网格轮廓带有明确朝向语义（如双根香蕉的弯曲方向），先做全 360° 粗扫；
    #    - 解析模板轴对对称，只需以外接矩形朝向与掩膜 PCA 长轴为初值局部搜索。
    if use_mesh:
        for yaw_try in np.arange(-180.0, 180.0, 8.0):
            consider(evaluate(cx0, cz0, w0, d0, float(yaw_try)))
    else:
        yaw_centers = [yaw0]
        pca_yaw = grid.pca_yaw_deg()
        if pca_yaw is not None and abs(wrap_angle_deg(pca_yaw - yaw0)) > 1.0:
            yaw_centers.append(pca_yaw)
        for yc in yaw_centers:
            for off in np.arange(-24.0, 24.1, 4.0):
                consider(evaluate(best["cx"], best["cz"], best["w"], best["d"], yc + float(off)))

    # 2) 粗搜宽高缩放（模板与掩膜轮廓形状匹配）
    for sw in (0.86, 0.93, 1.0, 1.075, 1.15):
        for sd in (0.86, 0.93, 1.0, 1.075, 1.15):
            consider(evaluate(best["cx"], best["cz"], w0 * sw, d0 * sd, best["yaw"]))

    # 3) 粗搜中心平移
    for dx in (-1.2, -0.6, 0.0, 0.6, 1.2):
        for dz in (-1.2, -0.6, 0.0, 0.6, 1.2):
            if dx == 0.0 and dz == 0.0:
                continue
            consider(evaluate(best["cx"] + dx, best["cz"] + dz, best["w"], best["d"], best["yaw"]))

    # 4) 由粗到细的坐标下降：yaw -> 宽/深 -> 中心，多轮收紧
    for yaw_step, scale_step, shift_step in ((6.0, 0.05, 0.6), (3.0, 0.025, 0.3),
                                             (1.5, 0.0125, 0.15), (0.75, 0.006, 0.08)):
        for _ in range(2):
            cur = dict(best)
            for off in (-yaw_step, -0.5 * yaw_step, 0.5 * yaw_step, yaw_step):
                consider(evaluate(cur["cx"], cur["cz"], cur["w"], cur["d"], cur["yaw"] + off))
            cur = dict(best)
            for f in (1.0 - scale_step, 1.0 + scale_step):
                consider(evaluate(cur["cx"], cur["cz"], cur["w"] * f, cur["d"], cur["yaw"]))
                consider(evaluate(cur["cx"], cur["cz"], cur["w"], cur["d"] * f, cur["yaw"]))
            cur = dict(best)
            for dx, dz in ((-shift_step, 0.0), (shift_step, 0.0), (0.0, -shift_step), (0.0, shift_step)):
                consider(evaluate(cur["cx"] + dx, cur["cz"] + dz, cur["w"], cur["d"], cur["yaw"]))

    # 5) 连续位姿精修：Nelder-Mead 单纯形法在软 IoU 曲面上联合优化 5 个自由度
    #    （中心 cx/cz、宽深 w/d、yaw）。坐标下降每步只动一个变量且步长离散，
    #    在最优解附近容易停在斜向山谷；单纯形法允许沿斜方向同时调整，可得到
    #    亚像素/亚角度级的连续最优位姿。越界参数加惩罚而不是静默截断，避免优化器
    #    停在边界平台。
    try:
        from scipy.optimize import minimize
        penalty_w = 50.0

        def objective(x: np.ndarray) -> float:
            cx, cz, w, d, yaw = (float(v) for v in x)
            ccx, ccz, cw, cd, _ = clamp_params(cx, cz, w, d, yaw)
            bound_pen = (abs(cx - ccx) + abs(cz - ccz) + abs(w - cw) + abs(d - cd))
            if bound_pen > 1e-9:
                return 1e6 + penalty_w * bound_pen
            return -evaluate(cx, cz, w, d, yaw)["score"]

        x0 = np.array([best["cx"], best["cz"], best["w"], best["d"], best["yaw"]], dtype=np.float64)
        simplex = np.vstack([
            x0,
            x0 + np.array([0.12, 0.0, 0.0, 0.0, 0.0]),
            x0 + np.array([0.0, 0.12, 0.0, 0.0, 0.0]),
            x0 + np.array([0.0, 0.0, 0.20, 0.0, 0.0]),
            x0 + np.array([0.0, 0.0, 0.0, 0.20, 0.0]),
            x0 + np.array([0.0, 0.0, 0.0, 0.0, 1.20]),
        ])
        opt = minimize(objective, x0, method="Nelder-Mead",
                       options={"initial_simplex": simplex, "maxiter": 140,
                                "xatol": 0.03, "fatol": 1e-4})
        if np.all(np.isfinite(opt.x)):
            consider(evaluate(float(opt.x[0]), float(opt.x[1]), float(opt.x[2]),
                              float(opt.x[3]), float(opt.x[4])))
        optimizer = "coarse_cd+nelder_mead"
    except Exception:
        optimizer = "coarse_cd"

    # 归一化：局部 X 必须为长边
    cx, cz, w, d, yaw = best["cx"], best["cz"], best["w"], best["d"], best["yaw"]
    if d > w:
        w, d = d, w
        yaw = norm_angle_90(yaw - 90.0)
    yaw = wrap_angle_deg(yaw)

    applied = bool(best["iou"] >= base["iou"] + min_iou_gain and best["score"] > base["score"])
    out_fp = OrientedFootprint(cx=float(cx), cz=float(cz), width=float(w), depth=float(d),
                               yaw_deg=float(yaw), source=fp.source) if applied else fp
    metrics = {
        "shape": shape,
        "template": "mesh" if use_mesh else "analytic",
        "optimizer": optimizer,
        "applied": applied,
        "iou_before": round(float(base["iou"]), 4),
        "iou_after": round(float(best["iou"]), 4),
        "edge_cm_before": round(float(base["edge_cm"]), 3),
        "edge_cm_after": round(float(best["edge_cm"]), 3),
        "yaw_before": round(yaw0, 3),
        "yaw_after": round(float(yaw), 3),
        "width_before": round(w0, 3),
        "width_after": round(float(w), 3),
        "depth_before": round(d0, 3),
        "depth_after": round(float(d), 3),
        "center_before": [round(cx0, 3), round(cz0, 3)],
        "center_after": [round(float(cx), 3), round(float(cz), 3)],
    }
    return SilhouetteFitResult(footprint=out_fp, metrics=metrics)