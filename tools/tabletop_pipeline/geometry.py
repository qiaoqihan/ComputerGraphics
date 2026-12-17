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


def clamp_inside_table(cx: float, cz: float, width: float, depth: float, yaw_deg: float,
                       table_w: float, table_d: float, margin: float = 0.0) -> tuple[float, float, float, float]:
    """把 AABB 夹到矩形桌面范围（考虑 margin），返回 (cx, cz, dx, dz) 调整量。"""
    min_x, min_z, max_x, max_z = footprint_aabb(cx, cz, width, depth, yaw_deg)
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
                                   margin: float = 0.0) -> bool:
    """有向矩形底面（4 角点）是否全部位于圆角矩形桌面内（考虑 margin）。"""
    hx = float(table_w) / 2.0 - float(margin)
    hz = float(table_d) / 2.0 - float(margin)
    r_eff = max(0.0, float(corner_radius) - float(margin))
    if hx <= 0.0 or hz <= 0.0:
        return False
    pts = footprint_corners_world(cx, cz, width, depth, yaw_deg)
    return bool(np.all([rounded_rect_sdf(float(px), float(pz), hx, hz, r_eff) <= 1e-6
                        for px, pz in pts]))


def clamp_inside_rounded_table(cx: float, cz: float, width: float, depth: float, yaw_deg: float,
                               table_w: float, table_d: float, corner_radius: float,
                               margin: float = 0.0) -> tuple[float, float, float, float]:
    """把有向矩形底面夹入圆角矩形桌面（考虑 margin），返回 (cx, cz, dx, dz)。

    圆角矩形是凸集，约束“每个底面角点在圆角矩形内”同样是凸集投影问题；对每个
    越界角点沿最近点方向平移物体中心（POCS），迭代至全部角点满足约束。若物体
    宽/深已超过可用桌面边界（任何位置都放不下），则跳过返回零调整。
    """
    hx = float(table_w) / 2.0 - float(margin)
    hz = float(table_d) / 2.0 - float(margin)
    r_eff = max(0.0, float(corner_radius) - float(margin))
    if hx <= 0.0 or hz <= 0.0:
        return cx, cz, 0.0, 0.0
    pts_aabb = footprint_aabb(cx, cz, width, depth, yaw_deg)
    if pts_aabb[2] - pts_aabb[0] > 2.0 * hx + 1e-6 or pts_aabb[3] - pts_aabb[1] > 2.0 * hz + 1e-6:
        return cx, cz, 0.0, 0.0
    offs = footprint_corners_world(0.0, 0.0, width, depth, yaw_deg)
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


def footprint_inside_circle(cx: float, cz: float, width: float, depth: float, yaw_deg: float,
                            table_diameter: float, margin: float = 0.0) -> bool:
    """有向矩形底面（4 个角点）是否全部位于圆形桌面内（考虑 margin）。"""
    r_eff = float(table_diameter) / 2.0 - float(margin)
    if r_eff <= 0.0:
        return False
    pts = footprint_corners_world(cx, cz, width, depth, yaw_deg)
    return bool(np.all(np.hypot(pts[:, 0], pts[:, 1]) <= r_eff + 1e-6))


def clamp_inside_circular_table(cx: float, cz: float, width: float, depth: float, yaw_deg: float,
                                table_diameter: float, margin: float = 0.0) -> tuple[float, float, float, float]:
    """把有向矩形底面夹入圆形桌面（考虑 margin），返回 (cx, cz, dx, dz)。

    约束为每个底面角点满足 ||c + o_i|| <= R_eff，是凸集投影问题；采用循环投影
    （POCS）逐角点把中心向桌内推，迭代收敛后四角全部在圆内。若物体外接圆直径
    超过桌面可用直径（任何位置都放不下），则跳过并返回零调整，由调用方处理。
    """
    r_eff = max(0.0, float(table_diameter) / 2.0 - float(margin))
    if r_eff <= 0.0:
        return cx, cz, 0.0, 0.0
    if 0.5 * math.hypot(width, depth) > r_eff + 1e-6:
        return cx, cz, 0.0, 0.0
    offs = footprint_corners_world(0.0, 0.0, width, depth, yaw_deg)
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