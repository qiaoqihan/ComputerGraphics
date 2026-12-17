"""平面几何 / 3D 旋转 / 坐标系约定。

本管线内部所有长度均用 **cm**；只在写 Dandelion 场景时统一除以 10 转为
Dandelion 单位（1 单位 = 10 cm）。

坐标约定（与 Dandelion 一致）：
- 世界坐标：+X 向右，+Y 向上，+Z 指向主视角观察者（view1 相机在 +Z 一侧）。
- 桌面平面为 y = 0，桌面中心在 (0, 0, 0)，桌面范围 X∈[-W/2, W/2]，Z∈[-D/2, D/2]。
- 物体局部坐标：底面中心在原点，y=0 为底面，+Z 为物体"正面"（如笔记本屏幕朝向观察者）。
- 绕 +Y 的 yaw 角 θ（右手系）：局部 +X 轴在 (X,Z) 平面内的方向为 (cosθ, -sinθ)，
  对应 Dandelion 中 R = Rx·Ry·Rz 的 Ry(θ) 与四元数 [0, sin(θ/2), 0, cos(θ/2)]。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


def wrap_angle_deg(a: float) -> float:
    """把角度归一化到 (-180, 180]。"""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def norm_angle_90(a: float) -> float:
    """归一化到 (-90, 90]。矩形长轴无方向性，yaw 取 mod 180 即可。"""
    a = (a + 90.0) % 180.0 - 90.0
    return 90.0 if a == -90.0 else a


def local_to_world_xz(cx: float, cz: float, yaw_deg: float, lx: float, lz: float) -> tuple[float, float]:
    """物体局部 (lx, lz) -> 桌面世界 (X, Z)（cm）。"""
    t = math.radians(yaw_deg)
    c, s = math.cos(t), math.sin(t)
    # R_y(t): x' = x*c + z*s ; z' = -x*s + z*c
    return cx + lx * c + lz * s, cz - lx * s + lz * c


def footprint_corners_world(cx: float, cz: float, width: float, depth: float,
                            yaw_deg: float) -> np.ndarray:
    """返回物体底面矩形 4 个角点（世界 XZ，cm），顺序：(-x,-z), (-x,+z), (+x,+z), (+x,-z)。
    即局部坐标依次为 (-w/2,-d/2), (-w/2,+d/2), (+w/2,+d/2), (+w/2,-d/2)。
    """
    hw, hd = width / 2.0, depth / 2.0
    local = [(-hw, -hd), (-hw, hd), (hw, hd), (hw, -hd)]
    return np.array([local_to_world_xz(cx, cz, yaw_deg, x, z) for x, z in local], dtype=np.float64)


def footprint_aabb(cx: float, cz: float, width: float, depth: float,
                   yaw_deg: float) -> tuple[float, float, float, float]:
    """旋转矩形的世界轴对齐包围盒 (min_x, min_z, max_x, max_z)。"""
    pts = footprint_corners_world(cx, cz, width, depth, yaw_deg)
    return (float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max()))


@dataclass
class OrientedFootprint:
    """桌面平面上的有向矩形：局部 X 为长边（width >= depth）。"""
    cx: float
    cz: float
    width: float
    depth: float
    yaw_deg: float = 0.0
    source: str = ""
    raw_quad_world: np.ndarray | None = field(default=None, repr=False)

    def corners(self) -> np.ndarray:
        return footprint_corners_world(self.cx, self.cz, self.width, self.depth, self.yaw_deg)

    def to_dict(self) -> dict:
        return {
            "center_xz_cm": [round(self.cx, 3), round(self.cz, 3)],
            "width_cm": round(self.width, 3),
            "depth_cm": round(self.depth, 3),
            "yaw_deg": round(self.yaw_deg, 3),
            "source": self.source,
        }


def yaw_to_quaternion(yaw_deg: float) -> list[float]:
    """yaw（绕 +Y）-> Eigen 顺序四元数 [x, y, z, w]。"""
    half = math.radians(yaw_deg) / 2.0
    return [0.0, math.sin(half), 0.0, math.cos(half)]


def yaw_rotation_matrix(yaw_deg: float) -> np.ndarray:
    """标准右手绕 +Y 旋转矩阵（与 Dandelion Ray(θ) 一致）。"""
    t = math.radians(yaw_deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rotation_matrix_to_euler_zyx(R: np.ndarray) -> tuple[float, float, float]:
    """按 Dandelion 的 Rx·Ry·Rz 分解旋转矩阵，返回 (rx, ry, rz) 弧度（仅用于校验）。"""
    sy = -R[2, 0]
    sy = float(np.clip(sy, -1.0, 1.0))
    ry = math.asin(sy)
    if abs(abs(sy) - 1.0) < 1e-6:
        rx = math.atan2(R[0, 1], R[1, 1]) if sy > 0 else math.atan2(-R[0, 1], R[1, 1])
        rz = 0.0
    else:
        rx = math.atan2(R[2, 1], R[2, 2])
        rz = math.atan2(R[1, 0], R[0, 0])
    return rx, ry, rz


def mean_rgb_of_image(img_bgr: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float, float]:
    """OpenCV BGR uint8 -> RGB [0,1] 均值。"""
    if mask is not None and mask.any():
        px = img_bgr[mask].astype(np.float32)
    else:
        px = img_bgr.reshape(-1, 3).astype(np.float32)
    b, g, r = px.mean(axis=0) / 255.0
    return float(r), float(g), float(b)


def _world_points(cx: float, cz: float, width: float, depth: float, yaw_deg: float,
                  offsets: np.ndarray | None = None) -> np.ndarray:
    """底面世界坐标点集：默认矩形 4 角；给定 offsets（已含朝向、相对中心的 (dx,dz) 偏移）
    则直接平移（用于圆盘采样点 / 网格凸包碰撞体等非矩形足迹）。"""
    if offsets is None:
        return footprint_corners_world(cx, cz, width, depth, yaw_deg)
    off = np.asarray(offsets, dtype=np.float64).reshape(-1, 2)
    return off + np.array([float(cx), float(cz)], dtype=np.float64)[None, :]


def footprint_inside_rect_table(cx: float, cz: float, width: float, depth: float, yaw_deg: float,
                                table_w: float, table_d: float, margin: float = 0.0,
                                offsets: np.ndarray | None = None) -> bool:
    """底面（矩形 4 角或 offsets 点集）是否全部位于矩形桌面内（考虑 margin）。"""
    hx = float(table_w) / 2.0 - float(margin)
    hz = float(table_d) / 2.0 - float(margin)
    if hx <= 0.0 or hz <= 0.0:
        return False
    pts = _world_points(cx, cz, width, depth, yaw_deg, offsets)
    return bool(np.all((np.abs(pts[:, 0]) <= hx + 1e-6) & (np.abs(pts[:, 1]) <= hz + 1e-6)))


def clamp_inside_table(cx: float, cz: float, width: float, depth: float, yaw_deg: float,
                       table_w: float, table_d: float, margin: float = 0.0,
                       offsets: np.ndarray | None = None) -> tuple[float, float, float, float]:
    """把 AABB 夹到矩形桌面范围（考虑 margin），返回 (cx, cz, dx, dz) 调整量。"""
    pts = _world_points(cx, cz, width, depth, yaw_deg, offsets)
    min_x, max_x = float(pts[:, 0].min()), float(pts[:, 0].max())
    min_z, max_z = float(pts[:, 1].min()), float(pts[:, 1].max())
    hx_lim = table_w / 2.0 - margin
    hz_lim = table_d / 2.0 - margin
    dx = dz = 0.0
    if max_x - min_x <= 2 * hx_lim:
        if min_x < -hx_lim:
            dx = -hx_lim - min_x
        elif max_x > hx_lim:
            dx = hx_lim - max_x
    if max_z - min_z <= 2 * hz_lim:
        if min_z < -hz_lim:
            dz = -hz_lim - min_z
        elif max_z > hz_lim:
            dz = hz_lim - max_z
    return cx + dx, cz + dz, dx, dz


def rounded_rect_sdf(x, z, half_w, half_d, radius):
    """点到圆角矩形（半宽 half_w、半深 half_d、圆角半径 radius）的有符号距离（外正内负）。

    同时支持标量与 NumPy 数组输入。
    """
    half_w, half_d = float(half_w), float(half_d)
    r = max(0.0, min(float(radius), half_w, half_d))
    qx = np.abs(x) - (half_w - r)
    qz = np.abs(z) - (half_d - r)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qz, 0.0))
    inside = np.minimum(np.maximum(qx, qz), 0.0)
    return outside + inside - r


def _project_to_rounded_rect(x: float, z: float, half_w: float, half_d: float,
                             radius: float) -> tuple[float, float]:
    """把圆角矩形外一点投影到其边界（最近点，保持象限）。"""
    r = max(0.0, min(float(radius), float(half_w), float(half_d)))
    sx = 1.0 if x >= 0.0 else -1.0
    sz = 1.0 if z >= 0.0 else -1.0
    px, pz = abs(float(x)), abs(float(z))
    ix, iz = max(0.0, half_w - r), max(0.0, half_d - r)
    if px > ix and pz > iz:
        # 角部圆弧：沿圆心到点的方向投影到半径 r 的圆
        vx, vz = px - ix, pz - iz
        n = math.hypot(vx, vz)
        if n < 1e-12:
            return sx * ix, sz * (iz + r)
        return sx * (ix + r * vx / n), sz * (iz + r * vz / n)
    if px > half_w:
        return sx * half_w, sz * min(pz, iz)
    if pz > half_d:
        return sx * min(px, ix), sz * half_d
    # 已落在矩形内（含圆角内部），无需移动
    return float(x), float(z)


def footprint_inside_rounded_table(cx: float, cz: float, width: float, depth: float, yaw_deg: float,
                                   table_w: float, table_d: float, corner_radius: float,
                                   margin: float = 0.0,
                                   offsets: np.ndarray | None = None) -> bool:
    """底面（矩形 4 角或 offsets 点集）是否全部位于圆角矩形桌面内（考虑 margin）。"""
    hx = float(table_w) / 2.0 - float(margin)
    hz = float(table_d) / 2.0 - float(margin)
    r_eff = max(0.0, float(corner_radius) - float(margin))
    if hx <= 0.0 or hz <= 0.0:
        return False
    pts = _world_points(cx, cz, width, depth, yaw_deg, offsets)
    return bool(np.all([rounded_rect_sdf(float(px), float(pz), hx, hz, r_eff) <= 1e-6
                        for px, pz in pts]))


def clamp_inside_rounded_table(cx: float, cz: float, width: float, depth: float, yaw_deg: float,
                               table_w: float, table_d: float, corner_radius: float,
                               margin: float = 0.0,
                               offsets: np.ndarray | None = None) -> tuple[float, float, float, float]:
    """把凸底面（矩形 4 角或 offsets 点集）夹入圆角矩形桌面（考虑 margin），返回 (cx, cz, dx, dz)。

    圆角矩形是凸集，约束“每个底面角点在圆角矩形内”同样是凸集投影问题；对每个
    越界角点沿最近点方向平移物体中心（POCS），迭代至全部角点满足约束。若物体
    宽/深已超过可用桌面边界（任何位置都放不下），则跳过返回零调整。
    """
    hx = float(table_w) / 2.0 - float(margin)
    hz = float(table_d) / 2.0 - float(margin)
    r_eff = max(0.0, float(corner_radius) - float(margin))
    if hx <= 0.0 or hz <= 0.0:
        return cx, cz, 0.0, 0.0
    pts_all = _world_points(cx, cz, width, depth, yaw_deg, offsets)
    aabb_w = float(pts_all[:, 0].max() - pts_all[:, 0].min())
    aabb_d = float(pts_all[:, 1].max() - pts_all[:, 1].min())
    if aabb_w > 2.0 * hx + 1e-6 or aabb_d > 2.0 * hz + 1e-6:
        return cx, cz, 0.0, 0.0
    if offsets is None:
        offs = footprint_corners_world(0.0, 0.0, width, depth, yaw_deg)
    else:
        offs = np.asarray(offsets, dtype=np.float64).reshape(-1, 2)
    x, z = float(cx), float(cz)
    for _ in range(160):
        moved = False
        for ox, oz in offs:
            qx, qz = x + float(ox), z + float(oz)
            if rounded_rect_sdf(qx, qz, hx, hz, r_eff) > 1e-9:
                tx, tz = _project_to_rounded_rect(qx, qz, hx, hz, r_eff)
                x += tx - qx
                z += tz - qz
                moved = True
        if not moved:
            break
    return x, z, x - cx, z - cz


def _footprint_offsets(width: float, depth: float, yaw_deg: float,
                       offsets: np.ndarray | None) -> np.ndarray:
    if offsets is None:
        return footprint_corners_world(0.0, 0.0, width, depth, yaw_deg)
    return np.asarray(offsets, dtype=np.float64).reshape(-1, 2)


def footprint_inside_circle(cx: float, cz: float, width: float, depth: float, yaw_deg: float,
                            table_diameter: float, margin: float = 0.0,
                            offsets: np.ndarray | None = None) -> bool:
    """底面（矩形 4 角或 offsets 点集）是否全部位于圆形桌面内（考虑 margin）。"""
    r_eff = float(table_diameter) / 2.0 - float(margin)
    if r_eff <= 0.0:
        return False
    pts = _world_points(cx, cz, width, depth, yaw_deg, offsets)
    return bool(np.all(np.hypot(pts[:, 0], pts[:, 1]) <= r_eff + 1e-6))


def clamp_inside_circular_table(cx: float, cz: float, width: float, depth: float, yaw_deg: float,
                                table_diameter: float, margin: float = 0.0,
                                offsets: np.ndarray | None = None) -> tuple[float, float, float, float]:
    """把凸底面（矩形 4 角或 offsets 点集）夹入圆形桌面（考虑 margin），返回 (cx, cz, dx, dz)。

    约束为每个底面角点满足 ||c + o_i|| <= R_eff，是凸集投影问题；采用循环投影
    （POCS）逐角点把中心向桌内推，迭代收敛后所有角点全部在圆内。若物体外接圆
    超过桌面可用半径（任何位置都放不下），则跳过并返回零调整，由调用方处理。
    """
    r_eff = max(0.0, float(table_diameter) / 2.0 - float(margin))
    if r_eff <= 0.0:
        return cx, cz, 0.0, 0.0
    offs = _footprint_offsets(width, depth, yaw_deg, offsets)
    if float(np.max(np.hypot(offs[:, 0], offs[:, 1]))) > r_eff + 1e-6:
        return cx, cz, 0.0, 0.0
    x, z = float(cx), float(cz)
    for _ in range(160):
        moved = False
        for ox, oz in offs:
            qx, qz = x + float(ox), z + float(oz)
            d = math.hypot(qx, qz)
            if d > r_eff + 1e-9:
                k = (d - r_eff) / d
                x -= qx * k
                z -= qz * k
                moved = True
        if not moved:
            break
    return x, z, x - cx, z - cz


def aabb_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float],
                 eps: float = 0.0) -> tuple[float, float]:
    """返回两个 AABB 的重叠量 (ox, oz)（<=0 表示不重叠）。"""
    ox = min(a[2], b[2]) - max(a[0], b[0]) - eps
    oz = min(a[3], b[3]) - max(a[1], b[1]) - eps
    return ox, oz


def _obb_axes_radii(yaw_deg: float, width: float, depth: float, axes: list[tuple[float, float]]) -> list[float]:
    t = math.radians(yaw_deg)
    ux, uz = math.cos(t), -math.sin(t)   # 局部 X 轴在 (X,Z) 平面方向
    vx, vz = math.sin(t), math.cos(t)    # 局部 Z 轴在 (X,Z) 平面方向
    hw, hd = width / 2.0, depth / 2.0
    return [abs(ux * ax + uz * az) * hw + abs(vx * ax + vz * az) * hd for ax, az in axes]


def obb_overlap(ca: tuple[float, float], wa: float, da: float, yawa: float,
                cb: tuple[float, float], wb: float, db: float, yawb: float
                ) -> tuple[float, tuple[float, float]] | None:
    """两个桌面平面有向矩形（OBB）的分离轴检测（SAT）。

    返回 None 表示不相交；否则返回 (最小穿透深度 cm, 从 a 指向 b 的单位法向 (nx, nz))。
    """
    ta, tb = math.radians(yawa), math.radians(yawb)
    axes = [
        (math.cos(ta), -math.sin(ta)), (math.sin(ta), math.cos(ta)),
        (math.cos(tb), -math.sin(tb)), (math.sin(tb), math.cos(tb)),
    ]
    d = (cb[0] - ca[0], cb[1] - ca[1])
    ra = _obb_axes_radii(yawa, wa, da, axes)
    rb = _obb_axes_radii(yawb, wb, db, axes)
    min_ov = float("inf")
    min_ax = (1.0, 0.0)
    min_sign = 1.0
    for (ax, az), r_a, r_b in zip(axes, ra, rb):
        dist = abs(d[0] * ax + d[1] * az)
        ov = r_a + r_b - dist
        if ov <= 0.0:
            return None
        if ov < min_ov:
            min_ov = ov
            min_ax = (ax, az)
            min_sign = 1.0 if (d[0] * ax + d[1] * az) >= 0.0 else -1.0
    return float(min_ov), (min_ax[0] * min_sign, min_ax[1] * min_sign)


# ============================ 形状感知碰撞体 ============================
# 参考 Box2D 的碰撞管线段（b2CollideCircles / b2CollidePolygonAndCircle /
# b2CollidePolygons）与 SAT 分离轴定理：把统一矩形 OBB 近似升级为“圆盘 + 有向矩形 +
# 凸多边形（网格凸包）”三类凸碰撞体，两两之间求精确最小平移向量（MTD）。


def polygon_area(poly: np.ndarray) -> float:
    """多边形面积（鞋带公式，顶点顺序任意）。"""
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        return 0.0
    x, z = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))))


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Andrew 单调链求 2D 点集凸包（CCW，去重、无共线中间点）。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        return pts
    pts = np.unique(np.round(pts, 9), axis=0)
    if len(pts) < 3:
        return pts
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]

    def _cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append((float(p[0]), float(p[1])))
    upper: list[tuple[float, float]] = []
    for p in pts[::-1]:
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append((float(p[0]), float(p[1])))
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def simplify_convex_polygon(poly: np.ndarray, tol_cm: float = 0.12) -> np.ndarray:
    """凸多边形顶点精简：反复去掉到相邻两点连线距离 < tol_cm 的冗余顶点（保持 CCW）。"""
    pts = [(float(p[0]), float(p[1])) for p in np.asarray(poly, dtype=np.float64).reshape(-1, 2)]
    if len(pts) <= 3 or tol_cm <= 0.0:
        return np.asarray(pts, dtype=np.float64)
    changed = True
    while changed and len(pts) > 3:
        changed = False
        best_i, best_d = -1, float("inf")
        n = len(pts)
        for i in range(n):
            ax, az = pts[(i - 1) % n]
            bx, bz = pts[i]
            cx, cz = pts[(i + 1) % n]
            ex, ez = cx - ax, cz - az
            ln = math.hypot(ex, ez)
            if ln < 1e-12:
                continue
            d = abs(ex * (bz - az) - ez * (bx - ax)) / ln
            if d < best_d:
                best_d, best_i = d, i
        if best_i >= 0 and best_d < tol_cm:
            pts.pop(best_i)
            changed = True
    return np.asarray(pts, dtype=np.float64)


def disc_overlap(ca: tuple[float, float], ra: float,
                 cb: tuple[float, float], rb: float) -> tuple[float, tuple[float, float]] | None:
    """两圆盘 MTD（Box2D b2CollideCircles 思路）：返回 (穿透深度, 从 a 指向 b 的单位法向)。"""
    dx, dz = cb[0] - ca[0], cb[1] - ca[1]
    d = math.hypot(dx, dz)
    pen = float(ra) + float(rb) - d
    if pen <= 0.0:
        return None
    if d < 1e-9:
        return pen, (1.0, 0.0)
    return pen, (dx / d, dz / d)


def disc_obb_overlap(c: tuple[float, float], r: float,
                     cb: tuple[float, float], wb: float, db: float, yawb: float
                     ) -> tuple[float, tuple[float, float]] | None:
    """圆盘（圆心 c、半径 r）与有向矩形的 MTD（参考 Box2D b2CollidePolygonAndCircle 的
    “圆心变换到多边形局部坐标 -> 找最近边 / 最近点”做法）。

    返回 (穿透深度, 从圆盘指向矩形中心的单位法向)。圆心在矩形外时最近点是 clamp 到
    半宽半深的角点，穿透 = r - 距离；圆心在矩形内时沿最近面推出，穿透 = r + 面距。
    """
    t = math.radians(yawb)
    ux, uz = math.cos(t), -math.sin(t)
    vx, vz = math.sin(t), math.cos(t)
    dx, dz = c[0] - cb[0], c[1] - cb[1]
    lx = dx * ux + dz * uz
    lz = dx * vx + dz * vz
    hw, hd = wb / 2.0, db / 2.0
    clx = min(max(lx, -hw), hw)
    clz = min(max(lz, -hd), hd)
    ox, oz = lx - clx, lz - clz
    dist = math.hypot(ox, oz)
    if dist > 1e-9:
        pen = r - dist
        if pen <= 0.0:
            return None
        wx = ox * ux + oz * vx
        wz = ox * uz + oz * vz
        return float(pen), (-wx / dist, -wz / dist)
    # 圆心落在矩形内部：找最近的面沿其法向捅出
    dxf, dzf = hw - abs(lx), hd - abs(lz)
    if dxf <= dzf:
        sgn = 1.0 if lx >= 0.0 else -1.0
        return float(r + dxf), (-sgn * ux, -sgn * uz)
    sgn = 1.0 if lz >= 0.0 else -1.0
    return float(r + dzf), (-sgn * vx, -sgn * vz)


def convex_polygon_overlap(pa: np.ndarray, pb: np.ndarray) -> tuple[float, tuple[float, float]] | None:
    """两凸多边形（世界坐标 (n,2)）的 SAT 分离轴检测 + 最小平移向量。

    对两多边形的每条边取法向作为候选轴，投影区间按“把 b 沿 +轴 / -轴 推开所需距离”
    取绝对值更小者作为该轴的带符号穿透；所有轴中最小者即 MTD。
    返回 None 或 (穿透深度, 从 a 指向 b 的单位法向)。
    """
    a = np.asarray(pa, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(pb, dtype=np.float64).reshape(-1, 2)
    if len(a) < 3 or len(b) < 3:
        return None
    best_pen = float("inf")
    best_n = (1.0, 0.0)
    for poly in (a, b):
        n = len(poly)
        for i in range(n):
            ex, ez = poly[(i + 1) % n] - poly[i]
            ln = math.hypot(ex, ez)
            if ln < 1e-12:
                continue
            nx, nz = -ez / ln, ex / ln
            a_proj = a[:, 0] * nx + a[:, 1] * nz
            b_proj = b[:, 0] * nx + b[:, 1] * nz
            amin, amax = float(a_proj.min()), float(a_proj.max())
            bmin, bmax = float(b_proj.min()), float(b_proj.max())
            t_pos = amax - bmin   # b 沿 +n 推开的距离（<=0 表示已分离）
            t_neg = amin - bmax   # b 沿 -n 推开的带符号距离（>=0 表示已分离）
            if t_pos <= 0.0 or t_neg >= 0.0:
                return None
            if t_pos <= -t_neg:
                pen, sgn = t_pos, 1.0
            else:
                pen, sgn = -t_neg, -1.0
            if pen < best_pen:
                best_pen = pen
                best_n = (nx * sgn, nz * sgn)
    if not math.isfinite(best_pen):
        return None
    return float(best_pen), best_n


def _closest_point_on_segment(px: float, pz: float, ax: float, az: float, bx: float, bz: float) -> tuple[float, float]:
    ex, ez = bx - ax, bz - az
    l2 = ex * ex + ez * ez
    if l2 < 1e-18:
        return ax, az
    t = max(0.0, min(1.0, ((px - ax) * ex + (pz - az) * ez) / l2))
    return ax + t * ex, az + t * ez


def _point_in_convex_polygon(px: float, pz: float, poly: np.ndarray) -> bool:
    """CCW 凸多边形内外测试（所有边左侧即在内）。"""
    n = len(poly)
    for i in range(n):
        ax, az = poly[i]
        bx, bz = poly[(i + 1) % n]
        if (bx - ax) * (pz - az) - (bz - az) * (px - ax) < -1e-9:
            return False
    return True


def disc_convex_polygon_overlap(c: tuple[float, float], r: float,
                                poly_world: np.ndarray) -> tuple[float, tuple[float, float]] | None:
    """圆盘与凸多边形 MTD（参考 Box2D b2CollidePolygonAndCircle）。

    圆心在多边形外：对每条边求最近点，取距离最小者，穿透 = r - 距离；
    圆心在多边形内：取到各边的最小内距与对应外边法向，穿透 = r + 内距。
    返回 (穿透深度, 从圆盘指向多边形的单位法向)。
    """
    poly = np.asarray(poly_world, dtype=np.float64).reshape(-1, 2)
    if len(poly) < 3:
        return None
    cx, cz = float(c[0]), float(c[1])
    n = len(poly)
    if _point_in_convex_polygon(cx, cz, poly):
        best_d, best_n = float("inf"), (1.0, 0.0)
        for i in range(n):
            ax, az = poly[i]
            bx, bz = poly[(i + 1) % n]
            ex, ez = bx - ax, bz - az
            ln = math.hypot(ex, ez)
            if ln < 1e-12:
                continue
            # CCW 多边形外边法向（右手侧）
            nx, nz = ez / ln, -ex / ln
            d = (cx - ax) * nx + (cz - az) * nz  # 圆心到该边内距（<=0）
            if -d < best_d:
                best_d, best_n = -d, (nx, nz)
        if not math.isfinite(best_d):
            return None
        return float(r + best_d), best_n
    best_dist, best_pt = float("inf"), (poly[0, 0], poly[0, 1])
    for i in range(n):
        ax, az = poly[i]
        bx, bz = poly[(i + 1) % n]
        qx, qz = _closest_point_on_segment(cx, cz, ax, az, bx, bz)
        d = math.hypot(cx - qx, cz - qz)
        if d < best_dist:
            best_dist, best_pt = d, (qx, qz)
    pen = r - best_dist
    if pen <= 0.0:
        return None
    if best_dist < 1e-9:
        return float(pen), (1.0, 0.0)
    return float(pen), ((best_pt[0] - cx) / best_dist, (best_pt[1] - cz) / best_dist)


# ---- 圆盘足迹的桌面边界（圆盘对凸桌面区域的内缩：直边 / 圆角都按半径精确内缩） ----

def disc_inside_table(cx: float, cz: float, radius: float, table_w: float, table_d: float,
                      margin: float = 0.0) -> bool:
    """圆盘是否完全位于矩形桌面内（考虑 margin）。"""
    hx = float(table_w) / 2.0 - float(margin) - float(radius)
    hz = float(table_d) / 2.0 - float(margin) - float(radius)
    if hx < -1e-9 or hz < -1e-9:
        return False
    return abs(cx) <= hx + 1e-6 and abs(cz) <= hz + 1e-6


def clamp_disc_inside_table(cx: float, cz: float, radius: float, table_w: float, table_d: float,
                            margin: float = 0.0) -> tuple[float, float, float, float]:
    """把圆盘中心夹入矩形桌面内缩区域，返回 (cx, cz, dx, dz)；放不下时零调整。"""
    hx = float(table_w) / 2.0 - float(margin) - float(radius)
    hz = float(table_d) / 2.0 - float(margin) - float(radius)
    if hx < 0.0 or hz < 0.0:
        return cx, cz, 0.0, 0.0
    nx = min(max(float(cx), -hx), hx)
    nz = min(max(float(cz), -hz), hz)
    return nx, nz, nx - cx, nz - cz


def disc_inside_circle(cx: float, cz: float, radius: float, table_diameter: float,
                       margin: float = 0.0) -> bool:
    """圆盘是否完全位于圆形桌面内（圆心到桌心距离 <= R - margin - r）。"""
    r_eff = float(table_diameter) / 2.0 - float(margin) - float(radius)
    if r_eff < -1e-9:
        return False
    return math.hypot(cx, cz) <= max(r_eff, 0.0) + 1e-6


def clamp_disc_inside_circular_table(cx: float, cz: float, radius: float, table_diameter: float,
                                     margin: float = 0.0) -> tuple[float, float, float, float]:
    """把圆盘中心沿径向夹入圆形桌面可用区域，返回 (cx, cz, dx, dz)；放不下时零调整。"""
    r_eff = float(table_diameter) / 2.0 - float(margin) - float(radius)
    if r_eff < 0.0:
        return cx, cz, 0.0, 0.0
    d = math.hypot(cx, cz)
    if d <= r_eff + 1e-9:
        return cx, cz, 0.0, 0.0
    k = r_eff / d
    nx, nz = cx * k, cz * k
    return nx, nz, nx - cx, nz - cz


def disc_inside_rounded_table(cx: float, cz: float, radius: float, table_w: float, table_d: float,
                              corner_radius: float, margin: float = 0.0) -> bool:
    """圆盘是否完全位于圆角矩形桌面内：圆角矩形按 (margin + radius) 精确内缩后再判中心点。"""
    hx = float(table_w) / 2.0 - float(margin) - float(radius)
    hz = float(table_d) / 2.0 - float(margin) - float(radius)
    if hx <= 0.0 or hz <= 0.0:
        return False
    c_eff = max(0.0, float(corner_radius) - float(margin) - float(radius))
    return bool(rounded_rect_sdf(float(cx), float(cz), hx, hz, c_eff) <= 1e-6)


def clamp_disc_inside_rounded_table(cx: float, cz: float, radius: float, table_w: float, table_d: float,
                                    corner_radius: float, margin: float = 0.0
                                    ) -> tuple[float, float, float, float]:
    """把圆盘中心投影回圆角矩形桌面的内缩区域，返回 (cx, cz, dx, dz)；放不下时零调整。"""
    hx = float(table_w) / 2.0 - float(margin) - float(radius)
    hz = float(table_d) / 2.0 - float(margin) - float(radius)
    if hx <= 0.0 or hz <= 0.0:
        return cx, cz, 0.0, 0.0
    c_eff = max(0.0, float(corner_radius) - float(margin) - float(radius))
    if rounded_rect_sdf(float(cx), float(cz), hx, hz, c_eff) <= 1e-9:
        return cx, cz, 0.0, 0.0
    nx, nz = _project_to_rounded_rect(float(cx), float(cz), hx, hz, c_eff)
    return nx, nz, nx - cx, nz - cz


@dataclass
class CollisionVolume:
    """桌面平面内的凸碰撞体（二维支撑域，沿高度方向拉伸成碰撞体积）：

    - "rect"：有向矩形 OBB（width × depth，绕 +Y yaw）；
    - "disc"：圆盘（radius）；
    - "poly"：凸多边形（hull_local 为相对中心的局部 (x,z) 顶点，CCW）。

    overlap / inside_table / clamp_inside_table 提供统一的两两 MTD 与桌面边界约束。
    """
    shape: str = "rect"
    cx: float = 0.0
    cz: float = 0.0
    width: float = 0.0
    depth: float = 0.0
    yaw_deg: float = 0.0
    radius: float = 0.0
    hull_local: np.ndarray | None = None

    def translated(self, dx: float, dz: float) -> "CollisionVolume":
        return CollisionVolume(self.shape, float(self.cx) + dx, float(self.cz) + dz,
                               self.width, self.depth, self.yaw_deg, self.radius, self.hull_local)

    def local_offsets(self) -> np.ndarray:
        """世界朝向的偏移点集（不含平移）：圆盘采样点 / 变换后的凸包 / 矩形 4 角。"""
        if self.shape == "disc":
            n = 32
            ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
            return np.column_stack([self.radius * np.cos(ang), self.radius * np.sin(ang)])
        if self.shape == "poly" and self.hull_local is not None:
            hl = np.asarray(self.hull_local, dtype=np.float64).reshape(-1, 2)
            t = math.radians(self.yaw_deg)
            c, s = math.cos(t), math.sin(t)
            # 与 local_to_world_xz(0, 0, yaw, lx, lz) 一致：x' = lx·c + lz·s, z' = −lx·s + lz·c
            return np.column_stack([hl[:, 0] * c + hl[:, 1] * s, -hl[:, 0] * s + hl[:, 1] * c])
        return footprint_corners_world(0.0, 0.0, self.width, self.depth, self.yaw_deg)

    def world_polygon(self) -> np.ndarray:
        pts = self.local_offsets()
        return pts + np.array([float(self.cx), float(self.cz)], dtype=np.float64)[None, :]

    def aabb(self) -> tuple[float, float, float, float]:
        pts = self.world_polygon()
        return (float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max()))

    def overlap(self, other: "CollisionVolume") -> tuple[float, tuple[float, float]] | None:
        """与另一碰撞体的 MTD：None 或 (穿透深度, 从 self 指向 other 的单位法向)。"""
        sa, sb = self.shape, other.shape
        if sa == "rect" and sb == "rect":
            return obb_overlap((self.cx, self.cz), self.width, self.depth, self.yaw_deg,
                               (other.cx, other.cz), other.width, other.depth, other.yaw_deg)
        if sa == "disc" and sb == "disc":
            return disc_overlap((self.cx, self.cz), self.radius, (other.cx, other.cz), other.radius)
        if sa == "disc" and sb == "rect":
            return disc_obb_overlap((self.cx, self.cz), self.radius, (other.cx, other.cz),
                                    other.width, other.depth, other.yaw_deg)
        if sa == "rect" and sb == "disc":
            res = disc_obb_overlap((other.cx, other.cz), other.radius, (self.cx, self.cz),
                                   self.width, self.depth, self.yaw_deg)
            return None if res is None else (res[0], (-res[1][0], -res[1][1]))
        if sa == "disc":
            return disc_convex_polygon_overlap((self.cx, self.cz), self.radius, other.world_polygon())
        if sb == "disc":
            res = disc_convex_polygon_overlap((other.cx, other.cz), other.radius, self.world_polygon())
            return None if res is None else (res[0], (-res[1][0], -res[1][1]))
        return convex_polygon_overlap(self.world_polygon(), other.world_polygon())

    def inside_table(self, table_shape: str, table_w: float, table_d: float,
                     table_corner_radius: float = 0.0, margin: float = 0.0) -> bool:
        if self.shape == "disc":
            if table_shape == "circle":
                return disc_inside_circle(self.cx, self.cz, self.radius, table_w, margin)
            if table_corner_radius > 1e-6:
                return disc_inside_rounded_table(self.cx, self.cz, self.radius, table_w, table_d,
                                                 table_corner_radius, margin)
            return disc_inside_table(self.cx, self.cz, self.radius, table_w, table_d, margin)
        offs = self.local_offsets() if self.shape == "poly" else None
        if table_shape == "circle":
            return footprint_inside_circle(self.cx, self.cz, self.width, self.depth, self.yaw_deg,
                                           table_w, margin, offsets=offs)
        if table_corner_radius > 1e-6:
            return footprint_inside_rounded_table(self.cx, self.cz, self.width, self.depth,
                                                  self.yaw_deg, table_w, table_d,
                                                  table_corner_radius, margin, offsets=offs)
        return footprint_inside_rect_table(self.cx, self.cz, self.width, self.depth, self.yaw_deg,
                                           table_w, table_d, margin, offsets=offs)

    def clamp_inside_table(self, table_shape: str, table_w: float, table_d: float,
                           table_corner_radius: float = 0.0, margin: float = 0.0
                           ) -> tuple[float, float, float, float]:
        if self.shape == "disc":
            if table_shape == "circle":
                return clamp_disc_inside_circular_table(self.cx, self.cz, self.radius, table_w, margin)
            if table_corner_radius > 1e-6:
                return clamp_disc_inside_rounded_table(self.cx, self.cz, self.radius, table_w, table_d,
                                                       table_corner_radius, margin)
            return clamp_disc_inside_table(self.cx, self.cz, self.radius, table_w, table_d, margin)
        offs = self.local_offsets() if self.shape == "poly" else None
        if table_shape == "circle":
            return clamp_inside_circular_table(self.cx, self.cz, self.width, self.depth, self.yaw_deg,
                                               table_w, margin, offsets=offs)
        if table_corner_radius > 1e-6:
            return clamp_inside_rounded_table(self.cx, self.cz, self.width, self.depth, self.yaw_deg,
                                              table_w, table_d, table_corner_radius, margin, offsets=offs)
        return clamp_inside_table(self.cx, self.cz, self.width, self.depth, self.yaw_deg,
                                  table_w, table_d, margin, offsets=offs)