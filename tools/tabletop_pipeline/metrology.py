"""单视图度量（Single-View Metrology）与矩形桌面遮挡角恢复。

本模块只依赖桌面物理尺寸（`table_cm`）与相机几何，不依赖任何物体真实尺寸表：

1. **矩形桌面第四角恢复**：
   已知桌面长宽与 3 个可见角点像素（第 4 角被物体遮挡/出画）时，利用
   已知内参 K 做 P3P（透视三点定位，`cv2.solveP3P`），得到候选相机位姿并
   投影出缺失角点。P3P 对共面 3 点一般有多个几何解，结合“相机在桌面上方、
   朝向桌面、倾斜角/roll 先验、缺失角应落在画面内、四角投影构成正向凸四边形”
   等约束筛选；俯拍照片使用“光轴尽量垂直向下”先验，斜拍主视图使用
   “相机水平（roll≈0）且在 +Z 前侧”先验。若内参缺失或 P3P 失败，退回
   仿射平行四边形定律 `P_missing = P_adj1 + P_adj2 - P_opposite`。

2. **仅知桌面尺度时的物体尺寸/高度确定**：
   - 物体底面尺寸：由桌面平面单应矩阵从俯拍图（或 view1 底面多边形）映射到
     桌面坐标系得到，桌面 `table_cm` 是唯一绝对尺度来源；
   - 物体高度：用 `solve_camera_pose` 得到的相机位姿，把物体底部接触点像素
     反投影到桌面平面得到世界位置，再由顶部像素射线与竖直直线的交点解出高度
     （单视图度量中的“参考平面 + 竖直消失方向”法，见 Criminisi 等 SVMetrology）。
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .geometry import OrientedFootprint
from .homography import (
    apply_homography,
    polygon_to_world_footprint,
    table_world_corners_cm,
)


def _norm(s: str) -> str:
    return str(s).strip().lower().replace(" ", "_")


# =============================================================================
# 1. 部分角点解析与矩形第四角恢复
# =============================================================================

def parse_partial_rect_corners(raw_corners: Any,
                               missing_index: int | None = None) -> dict[str, Any]:
    """解析 4 或 3 个桌面角点标注。

    支持：
    - 完整 4 点：`[[x,y], ...]`；
    - 4 项列表且其中一项为 `None`（自动识别缺失角索引）；
    - 3 点列表，同时用 `missing_index`（0..3）指定缺失的是哪一角。
    角点顺序与 `table_world_corners_cm` 一致：
    0=后左(-X,-Z), 1=后右(+X,-Z), 2=前右(+X,+Z), 3=前左(-X,+Z)。
    """
    if raw_corners is None:
        raise ValueError("缺少角点标注")
    if not isinstance(raw_corners, (list, tuple)):
        raise ValueError("角点标注必须是列表，元素为 [x,y] 或 None")
    entries = list(raw_corners)
    if len(entries) not in (3, 4):
        raise ValueError(f"角点标注需要 4 个点（可含 1 个 null）或 3 个点+缺失索引，当前 {len(entries)} 项")

    def _valid_point(p: Any) -> bool:
        if p is None:
            return False
        try:
            arr = np.asarray(p, dtype=np.float64).reshape(-1)
        except Exception:
            return False
        return arr.size == 2 and bool(np.all(np.isfinite(arr)))

    pts = np.full((4, 2), np.nan, dtype=np.float64)
    if len(entries) == 4:
        null_idx = [i for i, p in enumerate(entries) if not _valid_point(p)]
        if len(null_idx) == 0:
            for i, p in enumerate(entries):
                pts[i] = np.asarray(p, dtype=np.float64).reshape(2)
            return {
                "points_px": pts,
                "observed_indices": [0, 1, 2, 3],
                "missing_index": None,
                "is_complete": True,
            }
        if len(null_idx) > 1:
            raise ValueError("最多只能有一个被遮挡/缺失的桌面角点")
        if missing_index is not None and int(missing_index) != null_idx[0]:
            raise ValueError(f"角点列表中的 null 位置({null_idx[0]})与 missing_index({missing_index})不一致")
        miss = int(null_idx[0])
        for i, p in enumerate(entries):
            if i != miss:
                pts[i] = np.asarray(p, dtype=np.float64).reshape(2)
    else:  # 3 点 + 显式 missing_index
        if missing_index is None:
            raise ValueError("提供 3 个角点时，必须在 annotations 中用 *_missing_corner 指定缺失角索引 0..3")
        miss = int(missing_index)
        if miss not in (0, 1, 2, 3):
            raise ValueError(f"missing_index 必须在 0..3，当前 {missing_index}")
        obs = [i for i in range(4) if i != miss]
        for idx, p in zip(obs, entries):
            if not _valid_point(p):
                raise ValueError("3 点模式下每个角点都必须是有效 [x,y]")
            pts[idx] = np.asarray(p, dtype=np.float64).reshape(2)

    return {
        "points_px": pts,
        "observed_indices": [i for i in range(4) if i != miss],
        "missing_index": miss,
        "is_complete": False,
    }


def parallelogram_fourth_corner(points_px: np.ndarray, missing_index: int) -> np.ndarray:
    """仿射/正交投影下的平行四边形补角：P_i = P_adj1 + P_adj2 - P_opposite。"""
    opp = (missing_index + 2) % 4
    a = (missing_index + 1) % 4
    b = (missing_index + 3) % 4
    return np.asarray(points_px[a], dtype=np.float64) + np.asarray(points_px[b], dtype=np.float64) - np.asarray(points_px[opp], dtype=np.float64)


def _table_world_corners_3d(table_cm: list[float] | tuple[float, ...]) -> np.ndarray:
    xz = table_world_corners_cm(table_cm)
    return np.column_stack([xz[:, 0], np.zeros(4, dtype=np.float64), xz[:, 1]])


def _camera_axes_from_R(R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """R: world->cam。返回世界坐标系中的 look(+Z_cam), right(+X_cam), up(-Y_cam)。"""
    look = R.T @ np.array([0.0, 0.0, 1.0])
    right = R.T @ np.array([1.0, 0.0, 0.0])
    up = R.T @ np.array([0.0, -1.0, 0.0])
    return (look / max(float(np.linalg.norm(look)), 1e-12),
            right / max(float(np.linalg.norm(right)), 1e-12),
            up / max(float(np.linalg.norm(up)), 1e-12))


def camera_roll_deg(R: np.ndarray) -> tuple[float, bool]:
    """计算相机相对“世界 +Y 向上”的带符号滚转角（度）；近似垂直俯拍时 roll 病态，返回 (0, False)。"""
    look, right, up = _camera_axes_from_R(R)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    up_d = world_up - look * float(np.dot(world_up, look))
    n = float(np.linalg.norm(up_d))
    if n < 1e-3:  # 光轴几乎与重力方向平行，滚转角无定义
        return 0.0, False
    up_d /= n
    cos_a = float(np.clip(np.dot(up, up_d), -1.0, 1.0))
    sin_a = float(np.dot(up, right))
    return math.degrees(math.atan2(sin_a, cos_a)), True


def _polygon_geometry(poly: np.ndarray) -> tuple[float, list[float], bool]:
    """返回 (有符号面积, 四个相邻边叉积, 是否严格凸且正向)。图像 y 向下，正向=顺时针视觉顺序。"""
    area = 0.5 * float(sum(
        poly[i, 0] * poly[(i + 1) % 4, 1] - poly[(i + 1) % 4, 0] * poly[i, 1]
        for i in range(4)
    ))
    crosses: list[float] = []
    for i in range(4):
        a = poly[(i + 1) % 4] - poly[i]
        b = poly[(i + 2) % 4] - poly[(i + 1) % 4]
        crosses.append(float(a[0] * b[1] - a[1] * b[0]))
    convex = bool(area > 0.5 and all(c > 0.2 for c in crosses))
    return area, crosses, convex


def complete_rectangle_corner(raw_corners: Any,
                              table_cm: list[float] | tuple[float, ...],
                              K: np.ndarray | None = None,
                              missing_index: int | None = None,
                              image_size: tuple[int, int] | None = None,
                              prefer: str = "oblique",
                              roll_prior_deg: float = 0.0) -> dict[str, Any]:
    """由矩形桌面 3 个可见角点恢复被遮挡/缺失的第 4 个角点像素位置。

    参数
    ----
    raw_corners : 完整 4 点，或含 1 个 None 的 4 项列表，或 3 点列表
    table_cm : 桌面物理尺寸 [长 W, 宽 D, 厚 T] (cm)
    K : 相机内参 3x3；为 None 时退回仿射平行四边形补角
    missing_index : 缺失角索引 0..3（3 点模式必填；4 项含 None 可省略）
    image_size : (W_img, H_img)，用于惩罚投影到画面外的候选
    prefer : 'top'（俯拍：优先光轴垂直向下）或 'oblique'（主视角：优先 roll≈0 且在 +Z 前侧）
    roll_prior_deg : 斜拍时相机滚转角先验（默认 0，即手持水平）

    返回 dict：`corners_px`(4x2)、`missing_index`、`method`、`pose`、`candidates`、
    `parallelogram_px`、`ambiguous` 等，可直接接入现有相机位姿求解流程。
    """
    parsed = parse_partial_rect_corners(raw_corners, missing_index)
    full = parsed["points_px"].copy()
    miss = parsed["missing_index"]
    obs = parsed["observed_indices"]

    if parsed["is_complete"]:
        return {
            "corners_px": full.tolist(),
            "observed_indices": obs,
            "missing_index": None,
            "is_complete": True,
            "method": "provided",
            "completed": False,
            "ambiguous": False,
            "confidence": "high",
            "pose": None,
            "candidates": [],
            "parallelogram_px": None,
        }

    assert miss is not None
    para = parallelogram_fourth_corner(full, miss)
    result: dict[str, Any] = {
        "observed_indices": obs,
        "missing_index": int(miss),
        "is_complete": False,
        "completed": False,
        "method": "parallelogram_fallback",
        "ambiguous": False,
        "confidence": "low",
        "pose": None,
        "candidates": [],
        "parallelogram_px": para.tolist(),
        "note": "",
    }

    if K is None:
        full[miss] = para
        result.update({"corners_px": full.tolist(), "method": "parallelogram_no_intrinsics",
                       "note": "未提供相机内参，使用仿射平行四边形补角"})
        return result

    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    world = _table_world_corners_3d(table_cm)
    obs_img = full[obs].astype(np.float32)
    obs_world = world[obs].astype(np.float32)

    candidates: list[dict[str, Any]] = []
    p3p_error: str | None = None
    try:
        ok, rvecs, tvecs = cv2.solveP3P(
            obs_world, obs_img.reshape(-1, 1, 2), K, None, cv2.SOLVEPNP_AP3P)
        if not (ok and rvecs):
            p3p_error = "solveP3P 无解"
    except Exception as e:  # noqa: BLE001
        ok, rvecs, tvecs = False, [], []
        p3p_error = f"solveP3P 异常: {e}"

    if ok and rvecs:
        diag = float(math.hypot(image_size[0], image_size[1])) if image_size else None
        for rv, tv in zip(rvecs, tvecs):
            rv_arr = np.asarray(rv, dtype=np.float64).reshape(3)
            tv_arr = np.asarray(tv, dtype=np.float64).reshape(3)
            try:
                R, _ = cv2.Rodrigues(rv_arr.reshape(3, 1))
            except Exception:
                continue
            R = np.asarray(R, dtype=np.float64)
            C = (-R.T @ tv_arr).reshape(3)
            look, _, _ = _camera_axes_from_R(R)
            proj, _ = cv2.projectPoints(world, rv_arr.reshape(3, 1), tv_arr.reshape(3, 1), K, None)
            proj = np.asarray(proj, dtype=np.float64).reshape(4, 2)
            if not np.all(np.isfinite(proj)):
                continue
            # 四角必须都在相机前方（相机坐标 z>0）
            cam_pts = (R @ world.T + tv_arr[:, None]).T
            if np.any(cam_pts[:, 2] <= 1e-4):
                continue
            obs_err = np.linalg.norm(proj[obs] - full[obs], axis=1)
            reproj_mean = float(obs_err.mean())
            area, crosses, convex = _polygon_geometry(proj)
            roll, roll_defined = camera_roll_deg(R)
            diff = (roll - float(roll_prior_deg) + 180.0) % 360.0 - 180.0
            # roll 无定义（光轴近似垂直桌面）时不视为满足先验，按固定惩罚处理
            roll_err = abs(diff) if roll_defined else 30.0
            outside_px = 0.0
            if image_size is not None:
                Wi, Hi = float(image_size[0]), float(image_size[1])
                p = proj[miss]
                dx = max(0.0, -p[0], p[0] - (Wi - 1.0))
                dy = max(0.0, -p[1], p[1] - (Hi - 1.0))
                outside_px = float(math.hypot(dx, dy))
            # 几何有效性：相机在桌面上方且俯视、四角投影构成正向凸四边形
            valid_geom = bool(C[1] > 1.0 and look[1] < -0.05 and convex and area > 0.5)
            if prefer == "oblique":
                # 主视角约定相机位于桌面 +Z 一侧
                valid_geom = bool(valid_geom and C[2] > 0.5)
            outside_pen = 0.0
            if outside_px > 0.0:
                scale = diag if diag else 1000.0
                outside_pen = 30.0 + 50.0 * min(outside_px / max(0.25 * scale, 1e-6), 4.0)
            if prefer == "top":
                # 俯拍：光轴应尽量垂直向下（-look_y 越大越好）
                downward = float(np.clip(-look[1], 0.0, 1.0))
                score = 400.0 * (1.0 - downward) + 0.05 * roll_err + outside_pen + 0.1 * reproj_mean
            else:
                # 主视角：水平手持 roll≈0，画面内其次，重投影误差微调
                score = roll_err + outside_pen + 0.1 * reproj_mean
            candidates.append({
                "rvec": rv_arr.tolist(),
                "tvec": tv_arr.tolist(),
                "R": R.tolist(),
                "camera_center_cm": C.tolist(),
                "look_dir_world": look.tolist(),
                "roll_deg": float(roll),
                "roll_defined": bool(roll_defined),
                "roll_error_to_prior_deg": float(roll_err),
                "reproj_observed_mean_px": reproj_mean,
                "missing_px": proj[miss].tolist(),
                "corners_px": proj.tolist(),
                "outside_px": float(outside_px),
                "valid": bool(valid_geom),
                "score": float(score),
            })

    valid = [c for c in candidates if c["valid"]]
    if valid:
        valid.sort(key=lambda c: c["score"])
        best = valid[0]
        full[miss] = np.asarray(best["missing_px"], dtype=np.float64)
        result["corners_px"] = full.tolist()
        result["method"] = "p3p_topdown_prior" if prefer == "top" else "p3p_roll_prior"
        result["pose"] = {k: best[k] for k in (
            "rvec", "tvec", "camera_center_cm", "look_dir_world", "roll_deg",
            "roll_defined", "roll_error_to_prior_deg", "reproj_observed_mean_px")}
        result["confidence"] = "high" if (best["outside_px"] == 0.0 and len(valid) == 1) else (
            "medium" if best["outside_px"] == 0.0 else "low")
        result["ambiguous"] = False
        if len(valid) > 1:
            alt = valid[1]
            gap_px = float(np.linalg.norm(
                np.asarray(alt["missing_px"]) - np.asarray(best["missing_px"])))
            score_gap = float(alt["score"] - best["score"])
            result["ambiguous"] = bool(gap_px > 4.0 and score_gap < 5.0)
            if result["ambiguous"]:
                result["confidence"] = "medium"
            result["alternative_missing_px"] = alt["missing_px"]
            result["alternative_score"] = alt["score"]
            result["score_gap"] = score_gap
        result["completed"] = True
        result["candidates"] = valid[:4]
        return result

    # P3P 无可接受解：退回仿射平行四边形补角（top 视图下仍可工作但存在透视误差）
    full[miss] = para
    result["corners_px"] = full.tolist()
    result["method"] = "parallelogram_fallback"
    base_note = "P3P 未找到满足相机在上方且凸四边形约束的解"
    result["note"] = f"{base_note}（{p3p_error}），退回仿射平行四边形补角" if p3p_error \
        else f"{base_note}（候选解均不满足约束），退回仿射平行四边形补角"
    result["candidates"] = candidates[:4]
    return result


# =============================================================================
# 2. 单视图度量：桌面平面反投影、物体高度与底面尺寸
# =============================================================================

def _pose_arrays(pose: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    K = np.asarray(pose["K"], dtype=np.float64).reshape(3, 3)
    R = np.asarray(pose["R_world_to_cam"], dtype=np.float64).reshape(3, 3)
    t = np.asarray(pose["tvec"], dtype=np.float64).reshape(3)
    return K, R, t


def table_homography_from_pose(pose: dict[str, Any]) -> np.ndarray:
    """由相机位姿构造图像像素 -> 桌面世界 (X,Z) cm 的单应矩阵 H_img_to_world。

    桌面平面 y=0 时，世界点 (X,0,Z) 投影为 K [r1 r3 t] [X,Z,1]^T。
    """
    K, R, t = _pose_arrays(pose)
    H_world_to_img = K @ np.column_stack([R[:, 0], R[:, 2], t])
    H_img_to_world = np.linalg.inv(H_world_to_img)
    if abs(H_img_to_world[2, 2]) > 1e-12:
        H_img_to_world = H_img_to_world / H_img_to_world[2, 2]
    return H_img_to_world


def table_plane_point_from_pixel(px: np.ndarray | list[float],
                                 pose: dict[str, Any],
                                 plane_y: float = 0.0) -> np.ndarray:
    """把像素射线与水平面 y=plane_y 求交，返回世界坐标 (X,Y,Z) cm。"""
    K, R, t = _pose_arrays(pose)
    uv = np.asarray(px, dtype=np.float64).reshape(2)
    ray_cam = np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0], dtype=np.float64)
    ray_world = R.T @ ray_cam
    C = -R.T @ t
    if abs(float(ray_world[1])) < 1e-9:
        raise ValueError("像素射线与水平面近乎平行，无法求交")
    s = (float(plane_y) - float(C[1])) / float(ray_world[1])
    if s <= 1e-6:
        raise ValueError("像素射线与桌面平面的交点位于相机后方")
    return C + s * ray_world


def height_from_base_world(top_px: np.ndarray | list[float],
                           base_world_xyz: np.ndarray | list[float],
                           pose: dict[str, Any]) -> dict[str, Any]:
    """已知物体底部世界坐标 (X, y_base, Z) 与顶部像素，由投影方程线性解出高度 h。

    世界竖直方向 +Y 在相机系中为 d = R[:,1]；点 (X, y_base+h, Z) 投影到 top_px：
      (u-cx)(Z0 + h*dZ) = fx (X0 + h*dX)
    对 u、v 两式做最小二乘即得 h，并返回重投影残差用于质量检查。
    """
    K, R, t = _pose_arrays(pose)
    base = np.asarray(base_world_xyz, dtype=np.float64).reshape(3)
    top = np.asarray(top_px, dtype=np.float64).reshape(2)
    C0 = R @ base + t
    Cd = R[:, 1]
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    a0 = (top[0] - cx) * Cd[2] - fx * Cd[0]
    b0 = fx * C0[0] - (top[0] - cx) * C0[2]
    a1 = (top[1] - cy) * Cd[2] - fy * Cd[1]
    b1 = fy * C0[1] - (top[1] - cy) * C0[2]
    denom = a0 * a0 + a1 * a1
    if denom < 1e-12:
        return {"ok": False, "reason": "投影方程退化（顶部像素接近主点或相机正对竖直方向）",
                "height_cm": None}
    h = float((a0 * b0 + a1 * b1) / denom)
    top_world = base + np.array([0.0, h, 0.0])
    proj, _ = cv2.projectPoints(top_world.reshape(1, 1, 3), np.asarray(pose["rvec"]).reshape(3, 1),
                                np.asarray(pose["tvec"]).reshape(3, 1), K, None)
    reproj = float(np.linalg.norm(proj.reshape(2) - top))
    depth = float(C0[2] + h * Cd[2])
    ok = bool(0.05 < h < 300.0 and depth > 1e-3 and reproj < 20.0)
    return {
        "ok": ok,
        "height_cm": h,
        "base_world_cm": [float(v) for v in base],
        "top_world_cm": [float(v) for v in top_world],
        "reprojection_error_px": reproj,
        "top_in_front_of_camera": bool(depth > 0),
        "reason": "" if ok else ("高度非正/过大或顶部反投影残差过大" if depth > 0 else "顶部点位于相机后方"),
    }


def height_from_base_and_top_pixels(base_px: np.ndarray | list[float],
                                    top_px: np.ndarray | list[float],
                                    pose: dict[str, Any],
                                    base_y_cm: float = 0.0) -> dict[str, Any]:
    """物体底部接触像素 + 顶部像素 -> 世界高度（单视图度量）。"""
    try:
        base_world = table_plane_point_from_pixel(base_px, pose, plane_y=float(base_y_cm))
    except Exception as e:
        return {"ok": False, "reason": f"底部像素反投影失败: {e}", "height_cm": None}
    res = height_from_base_world(top_px, base_world, pose)
    res["base_px"] = [float(v) for v in np.asarray(base_px, dtype=np.float64).reshape(2)]
    res["top_px"] = [float(v) for v in np.asarray(top_px, dtype=np.float64).reshape(2)]
    res["base_y_cm"] = float(base_y_cm)
    return res


def footprint_from_view1_polygon(polygon_px: np.ndarray | list,
                                 pose: dict[str, Any]) -> dict[str, Any]:
    """把 view1 中物体底面轮廓像素反投影到桌面平面，得到桌面世界足迹与尺寸 (cm)。"""
    poly = np.asarray(polygon_px, dtype=np.float64).reshape(-1, 2)
    if len(poly) < 3:
        raise ValueError("底面多边形至少需要 3 个点")
    H = table_homography_from_pose(pose)
    fp = polygon_to_world_footprint(poly, H)
    poly_world = apply_homography(H, poly)
    return {
        "ok": True,
        "cx": float(fp.cx),
        "cz": float(fp.cz),
        "width_cm": float(fp.width),
        "depth_cm": float(fp.depth),
        "yaw_deg": float(fp.yaw_deg),
        "polygon_world": np.round(poly_world, 3).tolist(),
    }


def measure_view1_objects(annotations: dict[str, Any] | None,
                          pose: dict[str, Any] | None) -> dict[str, Any]:
    """读取 annotations['view1_object_metrics']，用单视图度量算出物体高度与底面足迹。

    标注格式（列表或 dict 均可）：
      "view1_object_metrics": [
        {"id": "mug",
         "base_px": [u_base, v_base],        # 物体底部与桌面接触点（高度估计必需）
         "top_px":  [u_top, v_top],          # 物体顶部像素（高度估计必需）
         "base_y_cm": 0.0,                   # 可选，堆叠物底部高度
         "base_polygon_px": [[x,y], ...]}    # 可选，底面轮廓（足迹尺寸估计）
      ]
    返回 {"heights": {id: info}, "footprints": {id: info}, "warnings": [...]}。
    """
    out: dict[str, Any] = {"heights": {}, "footprints": {}, "warnings": []}
    if not annotations or pose is None:
        return out
    raw = annotations.get("view1_object_metrics")
    if not raw:
        return out
    if isinstance(raw, dict):
        items = []
        for k, v in raw.items():
            if isinstance(v, dict):
                it = dict(v)
                it.setdefault("id", k)
                items.append(it)
    elif isinstance(raw, list):
        items = [it for it in raw if isinstance(it, dict)]
    else:
        out["warnings"].append("view1_object_metrics 格式应为列表或字典，已忽略")
        return out

    for it in items:
        oid = it.get("id") or it.get("label")
        if not oid:
            out["warnings"].append("view1_object_metrics 存在缺少 id 的条目，已忽略")
            continue
        key = _norm(oid)
        base_y = float(it.get("base_y_cm", 0.0) or 0.0)
        top_px = it.get("top_px")
        base_px = it.get("base_px")
        base_world_xz = it.get("base_world_xz_cm")
        if top_px is not None and (base_px is not None or base_world_xz is not None):
            if base_px is not None:
                hres = height_from_base_and_top_pixels(base_px, top_px, pose, base_y_cm=base_y)
            else:
                bw = np.array([float(base_world_xz[0]), base_y, float(base_world_xz[1])], dtype=np.float64)
                hres = height_from_base_world(top_px, bw, pose)
            hres["id"] = oid
            hres["source"] = "view1_base_top_pixels"
            out["heights"][key] = hres
            if not hres.get("ok"):
                out["warnings"].append(f"{oid}: view1 单视图高度估计无效（{hres.get('reason', '')}）")
        poly = it.get("base_polygon_px")
        if poly is not None and len(np.asarray(poly).reshape(-1, 2)) >= 3:
            try:
                fres = footprint_from_view1_polygon(poly, pose)
                fres["id"] = oid
                fres["source"] = "view1_base_polygon"
                out["footprints"][key] = fres
            except Exception as e:
                out["warnings"].append(f"{oid}: view1 底面轮廓反投影失败（{e}）")
    return out