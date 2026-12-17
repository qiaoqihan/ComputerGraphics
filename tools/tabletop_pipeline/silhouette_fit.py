"""实例掩膜轮廓拟合（参考 TabletopGen DRO 的轮廓/边缘匹配思路）。

TabletopGen 在旋转估计阶段用可微渲染得到物体轮廓，再与实例掩膜计算
silhouette IoU 与边缘 Chamfer 距离来优化 yaw。本管线没有可微渲染器，
但程序化物体的顶视轮廓可以解析生成，因此在桌面世界平面上对轮廓模板
做由粗到细的位姿/尺寸搜索：

    score = IoU(模板, 掩膜) - edge_weight * mean_boundary_distance_cm

支持鼠标（超椭圆）与椭圆体等轴对称外形。相比 cv2.minAreaRect 直接由
掩膜点集求外接矩形，轮廓模板匹配能抵抗掩膜局部遮挡/缺口造成的朝向与
尺寸偏移；结果仍归一化为 width >= depth、yaw 属于 (-180, 180]。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .geometry import OrientedFootprint, local_to_world_xz, norm_angle_90, wrap_angle_deg

SUPPORTED_SHAPES = ("mouse", "ellipse", "ellipsoid")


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
    if shape in ("ellipse", "ellipsoid"):
        return ellipse_polygon(width, depth)
    return None


def _world_polygon(local_poly: np.ndarray, cx: float, cz: float, yaw_deg: float) -> np.ndarray:
    return np.asarray([local_to_world_xz(cx, cz, yaw_deg, float(x), float(z))
                       for x, z in local_poly], dtype=np.float64)


class _RasterGrid:
    """把桌面世界平面 (X,Z) 栅格化为一个用于 IoU / 边缘距离评估的局部网格。"""

    def __init__(self, target_world: np.ndarray, margin_scale: float = 0.35,
                 min_margin_cm: float = 3.0, max_dim: int = 360, max_px_per_cm: float = 4.0):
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
        self.target = self._fill([p])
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

    def _fill(self, polys: list[np.ndarray]) -> np.ndarray:
        canvas = np.zeros((self.h, self.w), dtype=np.uint8)
        for poly in polys:
            pts = self.to_px(poly, as_int=True)
            if len(pts) >= 3:
                cv2.fillPoly(canvas, [pts], 255)
        return canvas

    def score_world_polygon(self, world_poly: np.ndarray, edge_weight: float) -> tuple[float, float, float]:
        cand = self._fill([world_poly])
        inter = cv2.countNonZero(cv2.bitwise_and(self.target, cand))
        union = cv2.countNonZero(cv2.bitwise_or(self.target, cand))
        iou = float(inter) / float(union) if union > 0 else 0.0
        # 取模板轮廓顶点与相邻边中点，在目标边界距离场上采样；距离越小越贴合
        pts = self.to_px(world_poly, as_int=False)
        mids = 0.5 * (pts + np.roll(pts, -1, axis=0))
        samples = np.vstack([pts, mids])
        xi = np.clip(np.round(samples[:, 0]).astype(np.int32), 0, self.w - 1)
        yi = np.clip(np.round(samples[:, 1]).astype(np.int32), 0, self.h - 1)
        edge_cm = float(self.edge_dt[yi, xi].mean()) / max(self.px_per_cm, 1e-6)
        return iou - float(edge_weight) * edge_cm, iou, edge_cm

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
                          min_iou_gain: float = 0.004) -> SilhouetteFitResult | None:
    """用程序化轮廓模板细化掩膜物体的 (cx, cz, width, depth, yaw)。

    返回 None 表示该形状不支持轮廓模板或掩膜无效；否则返回可能被更新后的
    OrientedFootprint 以及记录 before/after 指标的 dict。
    """
    if shape not in SUPPORTED_SHAPES:
        return None
    poly = np.asarray(polygon_world, dtype=np.float64).reshape(-1, 2)
    if len(poly) < 3:
        return None
    grid = _RasterGrid(poly)

    cx0, cz0 = float(fp.cx), float(fp.cz)
    w0, d0 = max(0.5, float(fp.width)), max(0.5, float(fp.depth))
    yaw0 = float(fp.yaw_deg)
    max_w, max_d = 1.35 * w0, 1.35 * d0
    min_w, min_d = max(0.5, 0.72 * w0), max(0.5, 0.72 * d0)
    max_shift = max(1.5, 0.12 * max(w0, d0))

    def clamp_params(cx: float, cz: float, w: float, d: float, yaw: float):
        cx = float(np.clip(cx, cx0 - max_shift, cx0 + max_shift))
        cz = float(np.clip(cz, cz0 - max_shift, cz0 + max_shift))
        w = float(np.clip(w, min_w, max_w))
        d = float(np.clip(d, min_d, max_d))
        return cx, cz, w, d, float(yaw)

    def evaluate(cx: float, cz: float, w: float, d: float, yaw: float) -> dict[str, Any]:
        cx, cz, w, d, yaw = clamp_params(cx, cz, w, d, yaw)
        local = template_polygon(shape, w, d)
        assert local is not None
        world = _world_polygon(local, cx, cz, yaw)
        score, iou, edge_cm = grid.score_world_polygon(world, edge_weight)
        return {"cx": cx, "cz": cz, "w": w, "d": d, "yaw": yaw,
                "score": score, "iou": iou, "edge_cm": edge_cm}

    base = evaluate(cx0, cz0, w0, d0, yaw0)
    best = dict(base)

    def consider(cand: dict[str, Any]) -> None:
        nonlocal best
        if cand["score"] > best["score"] + 1e-6:
            best = cand

    # 1) 粗搜 yaw：以外接矩形朝向与掩膜 PCA 长轴为两个初值，覆盖局部遮挡导致的偏差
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