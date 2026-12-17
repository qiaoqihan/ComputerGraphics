"""圆形桌面支持：椭圆轮廓标注/拟合、单应校正、单视图相机位姿与尺度恢复。

核心思路
--------
1. 圆形桌面在照片中的投影仍是椭圆（圆锥曲线）。用 5 个以上桌沿像素点拟合椭圆
   （`cv2.fitEllipse`，Fitzgibbon 直接最小二乘），或用中心+半径/半轴直接给出。
2. 俯拍校正：无相机内参时用仿射椭圆归一化 `M = R(phi) diag(R/a, R/b) R(-phi)`
   把椭圆映射成半径 R 的圆（近似正射，适合近垂直俯拍）；有相机内参时可进一步
   由椭圆反解相机位姿（固定水平手持 roll=0 与 +Z 方位规范），用
   `table_homography_from_pose` 做透视精确校正。
3. view1 相机标定：把水平圆盘边界投影到图像得到椭圆，优化相机参数
   `[Cx, Cy, Cz, Tz]`（规范：相机光轴的水平投影沿 -Z，roll=0；相机光心
   `(Cx, Cy, Cz)`，注视点 `(Cx, 0, Tz)`）使投影边界到观测椭圆的像素距离最小。
   圆形桌面绕竖轴对称，方位角不可由单圆观测得到，因此默认规范 `azimuth_deg=0`
   （相机在 +Z 前侧），可用注释 `view1_camera_azimuth_deg` 指定相对俯拍图
   下边缘的拍摄方位。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .camera import (
    _camera_look_and_axes,
    intrinsics_from_image,
    rotation_matrix_to_euler_zyx,
)
from .homography import rectify_top_image_with_H, table_world_corners_cm


def normalize_table_shape(raw: Any) -> str:
    s = str(raw or "rect").strip().lower()
    if s in ("circle", "round", "circular", "disk", "disc", "oval"):
        return "circle"
    return "rect"


def resolve_table_geometry(spec: dict[str, Any], annotations: dict[str, Any] | None = None) -> dict[str, Any]:
    """归一化桌面形状与实际尺寸。

    圆形桌面读取顺序：spec.table_diameter_cm > spec.table_cm[0]（当长宽相等时）
    > max(table_cm[0], table_cm[1])；返回统一 [D, D, thickness] 便于后续复用
    俯拍单应、纹理分辨率、布局边界与 Dandelion 导出。
    """
    ann = annotations or {}
    raw_shape = spec.get("table_shape", ann.get("table_shape", "rect"))
    shape = normalize_table_shape(raw_shape)
    raw_t = spec.get("table_cm", [120.0, 60.0, 3.0])
    if isinstance(raw_t, (int, float)):
        t = [float(raw_t), float(raw_t), 3.0]
    else:
        t = [float(v) for v in raw_t]
        if len(t) == 1:
            t = [t[0], t[0], 3.0]
        elif len(t) == 2:
            t.append(3.0)
        elif len(t) >= 3:
            t = t[:3]
    warnings: list[str] = []
    if shape == "circle":
        if spec.get("table_diameter_cm") is not None:
            diameter = float(spec["table_diameter_cm"])
        elif abs(t[0] - t[1]) < 1e-6:
            diameter = t[0]
        else:
            diameter = max(t[0], t[1])
            warnings.append(
                f"table_shape=circle 但 table_cm={t[:2]} 长宽不等，按直径 {diameter:.1f} cm 处理；"
                "建议设置 table_diameter_cm 或 table_cm=[D, D, 厚度]"
            )
        table_cm = [diameter, diameter, t[2]]
    else:
        table_cm = [t[0], t[1], t[2]]
        diameter = None
    corner_radius = 0.0
    if shape != "circle":
        raw_radius = spec.get("table_corner_radius_cm", ann.get("table_corner_radius_cm", 0.0))
        try:
            corner_radius = float(raw_radius or 0.0)
        except (TypeError, ValueError):
            corner_radius = 0.0
        max_radius = 0.42 * min(table_cm[0], table_cm[1])
        if corner_radius < 0.0:
            warnings.append(f"table_corner_radius_cm={corner_radius:.2f} 为负，按 0 处理")
            corner_radius = 0.0
        elif corner_radius > max_radius:
            warnings.append(
                f"table_corner_radius_cm={corner_radius:.2f} 超过桌面短边 42%（{max_radius:.2f} cm），已截断")
            corner_radius = max_radius
    return {
        "table_shape": shape,
        "table_cm": table_cm,
        "table_diameter_cm": diameter,
        "table_corner_radius_cm": float(corner_radius),
        "warnings": warnings,
    }


def _fit_circle_ls(points: np.ndarray) -> tuple[float, float, float]:
    """最小二乘圆拟合：x^2 + y^2 + D x + E y + F = 0。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    A = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts))])
    b = -(pts[:, 0] ** 2 + pts[:, 1] ** 2)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    D, E, F = float(sol[0]), float(sol[1]), float(sol[2])
    cx, cy = -D / 2.0, -E / 2.0
    r2 = cx * cx + cy * cy - F
    return cx, cy, math.sqrt(max(r2, 1e-6))


def ellipse_boundary_points(ellipse: dict[str, Any], n: int = 96) -> np.ndarray:
    """按规范椭圆参数采样 N 个边界像素点。"""
    cx, cy = [float(v) for v in ellipse["center_px"]]
    a, b = [float(v) for v in ellipse["semi_axes_px"]]
    phi = math.radians(float(ellipse.get("angle_deg", 0.0)))
    t = np.linspace(0.0, 2.0 * math.pi, int(n), endpoint=False)
    lx = a * np.cos(t)
    ly = b * np.sin(t)
    c, s = math.cos(phi), math.sin(phi)
    return np.column_stack([cx + c * lx - s * ly, cy + s * lx + c * ly])


def _canonical_ellipse_from_cvfit(center: tuple[float, float], size: tuple[float, float],
                                  angle_deg: float) -> dict[str, Any]:
    cx, cy = float(center[0]), float(center[1])
    # cv2.fitEllipse 的 size 是完整轴长，angle 是 size[0] 方向相对图像 +x 的旋转角
    a = abs(float(size[0])) / 2.0
    b = abs(float(size[1])) / 2.0
    ang = float(angle_deg) % 180.0
    if a < b:
        a, b = b, a
        ang = (ang + 90.0) % 180.0
    ellipse = {
        "center_px": [cx, cy],
        "semi_axes_px": [a, b],
        "axes_px": [2.0 * a, 2.0 * b],
        "angle_deg": ang,
    }
    ellipse["points_px"] = ellipse_boundary_points(ellipse, 96).tolist()
    return ellipse


def _ellipse_radial_errors(points: np.ndarray, ell: dict[str, Any]) -> np.ndarray:
    """点到规范椭圆的近似像素距离（沿归一化径向缩放到边界，适合作为 RANSAC 内点残差）。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    cx, cy = [float(v) for v in ell["center_px"]]
    a, b = [float(v) for v in ell["semi_axes_px"]]
    phi = math.radians(float(ell.get("angle_deg", 0.0)))
    c, s = math.cos(phi), math.sin(phi)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    rho = np.sqrt((lx / max(a, 1e-9)) ** 2 + (ly / max(b, 1e-9)) ** 2)
    # 径向从中心到边界距离近似；到边界的距离 ≈ |rho-1| * 该方向半径
    ray = np.sqrt(lx ** 2 + ly ** 2) / np.maximum(rho, 1e-9)
    return np.abs(rho - 1.0) * ray


def _fit_robust_ellipse(points: np.ndarray, rng_seed: int = 0) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """RANSAC 椭圆拟合：处理人工点击桌沿时的少量离群点。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n < 5:
        return None

    def _fit(sub: np.ndarray) -> dict[str, Any] | None:
        try:
            center, size, angle = cv2.fitEllipse(sub.astype(np.float32).reshape(-1, 1, 2))
        except cv2.error:
            return None
        ell = _canonical_ellipse_from_cvfit(center, size, angle)
        a, b = ell["semi_axes_px"]
        cx, cy = ell["center_px"]
        if not all(math.isfinite(v) for v in (a, b, cx, cy)):
            return None
        if a < 2.0 or b < 2.0 or a / max(b, 1e-9) > 30.0:
            return None
        return ell

    full = _fit(pts)
    if full is None:
        return None
    mean_r = 0.5 * sum(full["semi_axes_px"])
    tol = max(3.0, 0.012 * mean_r)
    # 点数较少时穷举 5 点最小子集；否则由固定种子的 RNG 采样
    from itertools import combinations
    subsets: list[Any] = []
    if n <= 11:
        subsets = list(combinations(range(n), 5))
    else:
        rng = np.random.default_rng(int(rng_seed))
        seen: set[tuple[int, ...]] = set()
        for _ in range(500):
            idx = tuple(sorted(int(v) for v in rng.choice(n, size=5, replace=False)))
            if idx not in seen:
                seen.add(idx)
                subsets.append(idx)
    best_score = -1
    best_med = float("inf")
    best_ell: dict[str, Any] | None = None
    for idx in subsets:
        cand = _fit(pts[list(idx)])
        if cand is None:
            continue
        err = _ellipse_radial_errors(pts, cand)
        inl = err <= tol
        cnt = int(inl.sum())
        med = float(np.median(err))
        if cnt > best_score or (cnt == best_score and med < best_med):
            best_score, best_med, best_ell = cnt, med, cand
    if best_ell is None or best_score < 5:
        return full, {"method": "direct_fit", "n_points": n, "inliers": n,
                      "outliers": 0, "rms_px": float(np.sqrt(np.mean(_ellipse_radial_errors(pts, full) ** 2)))}
    err = _ellipse_radial_errors(pts, best_ell)
    inliers = np.where(err <= tol)[0]
    if len(inliers) >= 5:
        refit = _fit(pts[inliers])
        if refit is not None:
            best_ell = refit
            err = _ellipse_radial_errors(pts, best_ell)
            inliers = np.where(err <= tol)[0]
    if len(inliers) < 5:
        return full, {"method": "direct_fit", "n_points": n, "inliers": n,
                      "outliers": 0, "rms_px": float(np.sqrt(np.mean(_ellipse_radial_errors(pts, full) ** 2)))}
    stats = {
        "method": "ransac_ellipse" if len(inliers) < n else "direct_fit",
        "n_points": n,
        "inliers": int(len(inliers)),
        "outliers": int(n - len(inliers)),
        "outlier_indices": [int(i) for i in range(n) if i not in set(inliers.tolist())],
        "rms_px": float(np.sqrt(np.mean(err[inliers] ** 2))),
        "tolerance_px": float(tol),
    }
    return best_ell, stats


def parse_ellipse_annotation(raw: Any, image_size: tuple[int, int] | list[int] | None = None) -> dict[str, Any]:
    """把圆形桌面标注规范化为椭圆参数。

    支持：
    - {"points": [[x,y], ...]}：>=5 点拟合椭圆；3~4 点按圆形最小二乘拟合；
    - {"center_px":[cx,cy], "radius_px":r}：正圆；
    - {"center_px":[cx,cy], "semi_axes_px":[a,b], "angle_deg":phi}；
    - {"center_px":[cx,cy], "axes_px":[A,B], "angle_deg":phi}（完整轴长）；
    - 直接传 [[x,y], ...] 点列。
    """
    if raw is None:
        raise ValueError("缺少圆形桌面标注（top_circle / view1_circle）")
    if isinstance(raw, np.ndarray):
        if raw.ndim == 2 and raw.shape[1] == 2:
            raw = {"points": raw.tolist()}
        else:
            raw = raw.tolist()
    if isinstance(raw, (list, tuple)):
        if len(raw) >= 3 and all(isinstance(v, (list, tuple, np.ndarray)) and len(v) >= 2 for v in raw):
            raw = {"points": raw}
        else:
            raise ValueError(f"无法识别的圆形桌面标注格式: {raw!r}")
    if not isinstance(raw, dict):
        raise ValueError(f"无法识别的圆形桌面标注格式: {raw!r}")

    # 椭圆参数直接给出
    if "center_px" in raw or "center" in raw:
        c = raw.get("center_px", raw.get("center"))
        cx, cy = float(c[0]), float(c[1])
        angle = float(raw.get("angle_deg", raw.get("angle", 0.0)))
        if "semi_axes_px" in raw:
            sa = [float(v) for v in raw["semi_axes_px"]]
            a, b = abs(sa[0]), abs(sa[1])
        elif "axes_px" in raw:
            ax = [float(v) for v in raw["axes_px"]]
            a, b = abs(ax[0]) / 2.0, abs(ax[1]) / 2.0
        elif "radius_px" in raw or "radius" in raw:
            r = abs(float(raw.get("radius_px", raw.get("radius"))))
            a = b = r
        else:
            raise ValueError("圆形标注 center_px 需要同时提供 radius_px / semi_axes_px / axes_px")
        if a < 2.0 or b < 2.0:
            raise ValueError(f"椭圆半轴过小: ({a}, {b})")
        ell = {
            "center_px": [cx, cy],
            "semi_axes_px": [a, b],
            "axes_px": [2.0 * a, 2.0 * b],
            "angle_deg": angle % 180.0,
        }
        ell["points_px"] = ellipse_boundary_points(ell, 96).tolist()
        return ell

    pts_raw = raw.get("points")
    if pts_raw is None:
        pts_raw = raw.get("polygon", raw.get("contour"))
    if pts_raw is None:
        raise ValueError("圆形标注需要 points 或 center_px")
    pts = np.asarray(pts_raw, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        raise ValueError("圆形桌面至少需要 3 个桌沿点（斜拍椭圆建议 >=5 个）")
    if len(pts) >= 5:
        robust = _fit_robust_ellipse(pts)
        if robust is not None:
            ell, stats = robust
            ell["points_px"] = ellipse_boundary_points(ell, 96).tolist()
            ell["fit_stats"] = stats
            return ell
    cx, cy, r = _fit_circle_ls(pts)
    if r < 2.0:
        raise ValueError(f"拟合得到的圆半径过小: {r}")
    ell = {
        "center_px": [cx, cy],
        "semi_axes_px": [r, r],
        "axes_px": [2.0 * r, 2.0 * r],
        "angle_deg": 0.0,
    }
    ell["points_px"] = ellipse_boundary_points(ell, 96).tolist()
    return ell


def ellipse_signed_distance(points_uv: np.ndarray, ellipse: dict[str, Any]) -> np.ndarray:
    """像素点到规范椭圆边界的一阶近似有符号距离（椭圆外为正）。"""
    p = np.asarray(points_uv, dtype=np.float64).reshape(-1, 2)
    c = np.asarray(ellipse["center_px"], dtype=np.float64)
    a, b = [float(v) for v in ellipse["semi_axes_px"]]
    phi = math.radians(float(ellipse.get("angle_deg", 0.0)))
    cs, sn = math.cos(phi), math.sin(phi)
    R = np.array([[cs, -sn], [sn, cs]], dtype=np.float64)
    q = (p - c) @ R  # 局部坐标 = R^T (p-c)
    u, v = q[:, 0], q[:, 1]
    rho = np.sqrt((u / a) ** 2 + (v / b) ** 2)
    gx = (u / (a * a)) / np.maximum(rho, 1e-12)
    gy = (v / (b * b)) / np.maximum(rho, 1e-12)
    gnorm = np.hypot(gx, gy)
    dist = (rho - 1.0) / np.maximum(gnorm, 1e-9)
    return dist


def homography_ellipse_to_table(ellipse: dict[str, Any],
                                table_cm: list[float] | tuple[float, ...]) -> np.ndarray:
    """俯拍椭圆 -> 桌面世界 (X,Z) cm 的仿射椭圆归一化单应（近正射近似）。

    映射在图像坐标方向铺设桌面轴：M = R(phi) diag(R/a, R/b) R(-phi)，
    把椭圆压/拉成正圆（半径 R = 桌面直径/2），同时尽量保持原照片的朝向。
    """
    cx, cy = [float(v) for v in ellipse["center_px"]]
    a, b = [float(v) for v in ellipse["semi_axes_px"]]
    phi = math.radians(float(ellipse.get("angle_deg", 0.0)))
    Rtab = float(table_cm[0]) / 2.0
    cs, sn = math.cos(phi), math.sin(phi)
    Rm = np.array([[cs, -sn], [sn, cs]], dtype=np.float64)
    S = np.diag([Rtab / max(a, 1e-9), Rtab / max(b, 1e-9)])
    M = Rm @ S @ Rm.T
    c = np.array([cx, cy], dtype=np.float64)
    t = -M @ c
    return np.array([[M[0, 0], M[0, 1], t[0]],
                     [M[1, 0], M[1, 1], t[1]],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def circle_to_image_homography(ellipse: dict[str, Any],
                               table_cm: list[float] | tuple[float, ...]) -> np.ndarray:
    """桌面世界 (X,Z) cm -> 图像像素的仿射单应（`homography_ellipse_to_table` 的逆）。"""
    H = homography_ellipse_to_table(ellipse, table_cm)
    return np.linalg.inv(H)


def rectify_top_image_circle(image_bgr: np.ndarray, raw_circle: Any,
                             table_cm: list[float] | tuple[float, ...],
                             px_per_cm: float = 8.0,
                             ellipse: dict[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """圆形桌面俯拍拉正（仿射椭圆归一化版本）。"""
    ell = ellipse or parse_ellipse_annotation(raw_circle, (image_bgr.shape[1], image_bgr.shape[0]))
    H = homography_ellipse_to_table(ell, table_cm)
    return rectify_top_image_with_H(image_bgr, H, table_cm, px_per_cm)


def table_circle_boundary_world(table_diameter: float, segments: int = 96) -> np.ndarray:
    """桌面圆周的世界坐标 (X,Z) cm 采样点（逆时针）。"""
    R = float(table_diameter) / 2.0
    th = np.linspace(0.0, 2.0 * math.pi, int(segments), endpoint=False)
    return np.column_stack([R * np.cos(th), R * np.sin(th)])


def look_rotation_world_to_cam(camera_center: np.ndarray, target: np.ndarray,
                               roll_deg: float = 0.0) -> np.ndarray:
    """由相机位置/注视点构造 roll=0（水平手持）的世界->相机旋转矩阵。

    相机 +Z 指向目标，+X 为图像右、+Y 为图像下；接近垂直俯拍时用世界 +X
    作为图像右，保证拉正后图像右/下与世界 +X/+Z 对齐。
    """
    C = np.asarray(camera_center, dtype=np.float64).reshape(3)
    T = np.asarray(target, dtype=np.float64).reshape(3)
    z = T - C
    n = np.linalg.norm(z)
    if n < 1e-9:
        raise ValueError("相机位置与注视点重合")
    z = z / n
    up = np.array([0.0, 1.0, 0.0])
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0]) if z[1] < 0 else np.array([-1.0, 0.0, 0.0])
    else:
        x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    y = y / np.linalg.norm(y)
    if abs(roll_deg) > 1e-9:
        r = math.radians(roll_deg)
        cr, sr = math.cos(r), math.sin(r)
        x2 = cr * x + sr * y
        y2 = -sr * x + cr * y
        x, y = x2, y2
    return np.vstack([x, y, z])


def _pose_params_to_RC(params: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """参数 [Cx, Cy, Cz, Tz] -> (R_world_to_cam, C, target)。"""
    cx, cy, cz, tz = [float(v) for v in params]
    C = np.array([cx, cy, cz], dtype=np.float64)
    T = np.array([cx, 0.0, tz], dtype=np.float64)
    R = look_rotation_world_to_cam(C, T, 0.0)
    return R, C, T


def _project_table_circle(C: np.ndarray, R_wc: np.ndarray, K: np.ndarray,
                          table_diameter: float, n: int = 64) -> tuple[np.ndarray, np.ndarray]:
    world_xz = table_circle_boundary_world(table_diameter, n)
    Pw = np.column_stack([world_xz[:, 0], np.zeros(len(world_xz)), world_xz[:, 1]])
    t = -R_wc @ C
    cam = (R_wc @ Pw.T).T + t
    z = cam[:, 2]
    u = K[0, 0] * cam[:, 0] / np.maximum(z, 1e-9) + K[0, 2]
    v = K[1, 1] * cam[:, 1] / np.maximum(z, 1e-9) + K[1, 2]
    return np.column_stack([u, v]), z


def _predicted_ellipse(uv: np.ndarray) -> dict[str, Any] | None:
    try:
        center, size, angle = cv2.fitEllipse(np.asarray(uv, dtype=np.float32).reshape(-1, 1, 2))
        ell = _canonical_ellipse_from_cvfit(center, size, angle)
        ell.pop("points_px", None)
        return ell
    except cv2.error:
        return None


def evaluate_world_points(eval_points: list[dict] | None, K: np.ndarray,
                          rvec: np.ndarray, tvec: np.ndarray) -> tuple[list[dict], float | None, float | None]:
    """计算人工验证点重投影误差（与 corner 相机标定共用）。"""
    eval_results: list[dict] = []
    if eval_points:
        rv = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        tv = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        for ep in eval_points:
            xy = np.asarray(ep["xy"], dtype=np.float64).reshape(1, 2)
            if "world_cm" in ep:
                wpt = np.asarray(ep["world_cm"], dtype=np.float64).reshape(1, 3)
            else:
                xz = ep["world_xz_cm"]
                wpt = np.array([[float(xz[0]), float(ep.get("y_cm", 0.0)), float(xz[1])]], dtype=np.float64)
            proj, _ = cv2.projectPoints(wpt, rv, tv, K, None)
            proj = proj.reshape(1, 2)
            err = float(np.linalg.norm(proj - xy, axis=1)[0])
            eval_results.append({
                "name": ep.get("name", ""),
                "world_cm": wpt.reshape(3).tolist(),
                "clicked_px": xy.reshape(2).tolist(),
                "predicted_px": proj.reshape(2).tolist(),
                "error_px": err,
            })
    if eval_results:
        return (eval_results,
                float(np.mean([e["error_px"] for e in eval_results])),
                float(np.max([e["error_px"] for e in eval_results])))
    return [], None, None


def solve_circle_pose_from_ellipse(ellipse: dict[str, Any], table_cm: list[float] | tuple[float, ...],
                                   K: np.ndarray, image_size: tuple[int, int] | list[int],
                                   prefer: str = "oblique", azimuth_deg: float = 0.0,
                                   eval_points: list[dict] | None = None,
                                   max_accept_px: float = 6.0,
                                   roll_prior_deg: float = 0.0) -> dict[str, Any]:
    """由圆形桌面椭圆与已知直径求相机位姿（roll 先验 + 方位规范解析 4 自由度）。

    参数化：[Cx, Cy, Cz, Tz]，相机 C=(Cx,Cy,Cz)，注视点 T=(Cx,0,Tz)，
    因此图像右方向对齐世界 +X、图像下方向对齐 +Z（roll=0 水平手持）；
    圆形桌面绕 Y 轴对称，方位角为不可观测规范自由度，求解后按
    `azimuth_deg` 把相机绕桌心 Y 轴旋转到指定方位（默认 0，即 +Z 前侧）。
    """
    from scipy.optimize import least_squares

    W, H = int(image_size[0]), int(image_size[1])
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx0, cy0 = float(K[0, 2]), float(K[1, 2])
    f_mean = 0.5 * (fx + fy)
    diameter = float(table_cm[0])
    radius_cm = diameter / 2.0
    u0, v0 = [float(v) for v in ellipse["center_px"]]
    a, b = [float(v) for v in ellipse["semi_axes_px"]]
    ratio = float(np.clip(min(a, b) / max(max(a, b), 1e-9), 0.03, 0.9995))
    elev_est = math.degrees(math.asin(ratio))
    d_est = f_mean * radius_cm / max(max(a, b), 1.0)
    c_x0 = float(np.clip(-(u0 - cx0) * d_est / max(fx, 1.0), -2.5 * radius_cm, 2.5 * radius_cm))

    # 多起点：俯仰角估计附近 ± 8°，距离 ± 约 10%
    elev_starts = [elev_est - 8.0, elev_est, elev_est + 8.0]
    if str(prefer).lower() == "top":
        elev_starts.append(86.0)
    elev_starts = sorted({round(float(np.clip(e, 5.0, 89.5)), 2) for e in elev_starts})
    scales = [0.90, 1.10]
    lb = np.array([-3.0 * radius_cm, 2.0, 0.0, -3.0 * radius_cm], dtype=np.float64)
    ub = np.array([3.0 * radius_cm, 6000.0, 6000.0, 3.0 * radius_cm], dtype=np.float64)
    n_samples = 56

    def residual(params: np.ndarray) -> np.ndarray:
        try:
            R_wc, C, _ = _pose_params_to_RC(params)
        except ValueError:
            return np.full(n_samples + 1, 1e4, dtype=np.float64)
        uv, z = _project_table_circle(C, R_wc, K, diameter, n_samples)
        if np.any(z <= 1e-4):
            return np.full(n_samples + 1, 1e4, dtype=np.float64)
        dist = ellipse_signed_distance(uv, ellipse)
        # 约束光轴水平分量朝 -Z（Tz <= Cz）或严格垂直俯拍（Cz≈0），防止图像左右翻转
        look_z = float(params[3] - params[2])
        orient_penalty = 1000.0 * max(0.0, look_z - 1e-4)
        return np.concatenate([np.clip(dist, -5e3, 5e3), [orient_penalty]])

    starts: list[np.ndarray] = []
    for elev in elev_starts:
        e = math.radians(elev)
        for sc in scales:
            d = max(d_est * sc, radius_cm * 1.2)
            cy = d * math.sin(e)
            cz = max(d * math.cos(e), 0.05)
            x0 = np.array([c_x0, cy, cz, 0.0], dtype=np.float64)
            x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)
            starts.append(x0)

    best = None
    for x0 in starts:
        try:
            res = least_squares(residual, x0, bounds=(lb, ub), loss="soft_l1", f_scale=4.0,
                                max_nfev=140, xtol=1e-9, ftol=1e-9, gtol=1e-9)
        except Exception:
            continue
        r = residual(res.x)
        cost = float(np.sqrt(np.mean(r[:-1] ** 2)))
        if best is None or cost < best[0]:
            best = (cost, res.x, res)
            if cost < 0.35:  # 已达到亚像素拟合，无需继续多起点搜索
                break
    if best is None:
        return {
            "ok": False, "valid": False, "calibration_type": "circle_ellipse_roll0",
            "reason": "circle_pose_optimization_failed", "ellipse_observed": ellipse,
        }

    params = best[1]
    R_wc, C, T = _pose_params_to_RC(params)
    # 绕桌心 Y 轴旋转指定方位（圆形桌旋转对称，椭圆投影不变）
    az = math.radians(float(azimuth_deg))
    if abs(az) > 1e-9:
        ca, sa = math.cos(az), math.sin(az)
        Ry = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float64)
        C = Ry @ C
        T = Ry @ T
        R_wc = R_wc @ Ry.T
    tvec = (-R_wc @ C).reshape(3)
    rvec = cv2.Rodrigues(R_wc)[0].reshape(3)

    # 用最终位姿重新统计椭圆边界误差
    uv_final, z_final = _project_table_circle(C, R_wc, K, diameter, 128)
    depth_ok = bool(np.all(z_final > 1e-4))
    if depth_ok:
        boundary_err = ellipse_signed_distance(uv_final, ellipse)
        abs_err = np.abs(boundary_err)
        mean_err = float(abs_err.mean())
        rmse = float(np.sqrt(np.mean(boundary_err ** 2)))
        max_err = float(abs_err.max())
    else:
        boundary_err = np.full(128, 1e6)
        mean_err = rmse = max_err = 1e6

    look, right_cam, up_cam = _camera_look_and_axes(R_wc)
    world_up = np.array([0.0, 1.0, 0.0])
    inv_dir = -look / np.linalg.norm(look)
    right_d = np.cross(world_up, inv_dir)
    if np.linalg.norm(right_d) < 1e-6:
        right_d = right_cam.copy()
    right_d /= np.linalg.norm(right_d)
    up_d = np.cross(inv_dir, right_d)
    up_d /= np.linalg.norm(up_d)
    roll_error = math.degrees(math.acos(float(np.clip(np.dot(up_d, up_cam), -1.0, 1.0))))

    C_u = C / 10.0
    target_u = C_u + look * 5.0
    depths = [float(np.linalg.norm(C - p)) for p in
              np.column_stack([table_circle_boundary_world(diameter, 24)[:, 0], np.zeros(24),
                               table_circle_boundary_world(diameter, 24)[:, 1]])]
    near_u = max(0.1, 0.25 * min(depths) / 10.0)
    far_u = max(max(depths) / 10.0 * 2.0 + 5.0, 30.0)
    fov_y = 2.0 * math.degrees(math.atan(H / (2.0 * max(fy, 1e-9))))
    aspect = W / float(max(H, 1))
    eval_results, eval_mean, eval_max = evaluate_world_points(eval_points, K, rvec, tvec)
    rx, ry, rz = rotation_matrix_to_euler_zyx(R_wc)
    valid = bool(depth_ok and _camera_above_table(C) and mean_err <= max_accept_px and look[1] < -1e-4)
    predicted = _predicted_ellipse(uv_final)
    return {
        "ok": True,
        "valid": valid,
        "calibration_type": "circle_ellipse_roll0",
        "reason": "" if valid else ("boundary_error_too_large" if mean_err > max_accept_px else "invalid_pose"),
        "image_size": [W, H],
        "K": K,
        "rvec": rvec,
        "tvec": tvec,
        "R_world_to_cam": R_wc,
        "camera_center_cm": C,
        "camera_center_units": C_u,
        "look_dir_world": look,
        "camera_euler_deg_world_to_cam_RxRyRz": [math.degrees(rx), math.degrees(ry), math.degrees(rz)],
        "camera_metadata": {
            "position": [float(v) for v in C_u],
            "target": [float(v) for v in target_u],
            "near_plane": float(near_u),
            "far_plane": float(far_u),
            "fov_y_degrees": float(fov_y),
            "aspect_ratio": float(aspect),
        },
        "near_plane": float(near_u),
        "far_plane": float(far_u),
        "fov_y_degrees": float(fov_y),
        "aspect_ratio": float(aspect),
        "reprojection_mean_px": mean_err,
        "reprojection_rmse_px": rmse,
        "reprojection_max_px": max_err,
        "boundary_errors_px": [float(e) for e in boundary_err],
        "corner_errors_px": None,
        "eval_points": eval_results,
        "eval_mean_px": eval_mean,
        "eval_max_px": eval_max,
        "roll_error_deg": roll_error,
        "camera_in_front_of_table": bool(C[2] > 0),
        "table_shape": "circle",
        "azimuth_deg": float(azimuth_deg),
        "ellipse_observed": ellipse,
        "ellipse_predicted": predicted,
        "solve_params_rule": "roll0_yawgauge_CxCyCzTz",
    }


def _camera_above_table(C: np.ndarray) -> bool:
    """相机在桌面上方且视线朝下。"""
    return bool(float(C[1]) > 1.0)


def solve_circle_camera_pose(image_path: str | Path, raw_circle: Any,
                             table_cm: list[float] | tuple[float, ...],
                             camera_cfg: dict | None = None,
                             eval_points: list[dict] | None = None,
                             prefer: str = "oblique",
                             azimuth_deg: float = 0.0,
                             max_accept_px: float = 6.0) -> dict[str, Any]:
    """读取图像内参并求解圆形桌面相机位姿（返回与 solve_camera_pose 兼容的字典）。"""
    intr = intrinsics_from_image(image_path, camera_cfg)
    ellipse = parse_ellipse_annotation(raw_circle, (intr["width"], intr["height"]))
    pose = solve_circle_pose_from_ellipse(
        ellipse, table_cm, intr["K"], (intr["width"], intr["height"]),
        prefer=prefer, azimuth_deg=azimuth_deg, eval_points=eval_points,
        max_accept_px=max_accept_px,
    )
    pose["image_path"] = str(image_path)
    pose["intrinsics"] = {k: v for k, v in intr.items() if k != "K"}
    pose["ellipse_observed"] = ellipse
    return pose