"""view1 相机位姿求解：桌面四角 solvePnP -> Dandelion 相机参数 + 重投影误差。

相机模型假设：
- 针孔相机，无畸变（手机主摄畸变很小；若误差偏大，建议先用 Lightroom/PS 做镜头校正，
  或后续接入 cv2.fisheye / 棋盘格标定；见 README 的"已知限制"）。
- 焦距来源优先级：spec.camera.fx_px > 照片 EXIF 的 FocalLengthIn35mmFilm > spec.camera.focal_mm_35
  > 默认 26mm 等效（常见手机主摄 24~28mm）。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ExifTags

from .geometry import rotation_matrix_to_euler_zyx


def read_exif_focal(image_path: str | Path) -> dict[str, Any]:
    """读取 EXIF 中与焦距相关的字段。"""
    info: dict[str, Any] = {}
    try:
        with Image.open(image_path) as im:
            exif = im.getexif()
            if not exif:
                return info
            tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
            if "Make" in tags:
                info["make"] = str(tags["Make"]).strip("\x00 ")
            if "Model" in tags:
                info["model"] = str(tags["Model"]).strip("\x00 ")
            if "FocalLengthIn35mmFilm" in tags:
                info["focal_35mm"] = float(tags["FocalLengthIn35mmFilm"])
            if "FocalLength" in tags:
                try:
                    info["focal_mm"] = float(tags["FocalLength"])
                except Exception:
                    pass
            if "Orientation" in tags:
                info["orientation"] = int(tags["Orientation"])
            # 子 IFD 中也可能有 35mm 等效焦距
            if "focal_35mm" not in info:
                for ifd_key in (0x8769, 0xA005):
                    try:
                        sub = exif.get_ifd(ifd_key)
                    except Exception:
                        sub = None
                    if sub:
                        sub_tags = {ExifTags.TAGS.get(k, k): v for k, v in sub.items()}
                        if "FocalLengthIn35mmFilm" in sub_tags:
                            info["focal_35mm"] = float(sub_tags["FocalLengthIn35mmFilm"])
                        if "FocalLength" in sub_tags and "focal_mm" not in info:
                            try:
                                info["focal_mm"] = float(sub_tags["FocalLength"])
                            except Exception:
                                pass
    except Exception:
        pass
    return info


def image_size(image_path: str | Path) -> tuple[int, int]:
    """返回图像 (width, height)，考虑 EXIF Orientation 的 90° 旋转。"""
    with Image.open(image_path) as im:
        w, h = im.size
        try:
            orient = im.getexif().get(274, 1)
        except Exception:
            orient = 1
    if orient in (5, 6, 7, 8):
        w, h = h, w
    return int(w), int(h)


def intrinsics_from_image(image_path: str | Path, camera_cfg: dict | None = None) -> dict[str, Any]:
    """根据图像尺寸与焦距配置/EXIF 生成 K 的内参。"""
    camera_cfg = dict(camera_cfg or {})
    W, H = image_size(image_path)
    exif = read_exif_focal(image_path)

    source = "default_26mm"
    f35 = None
    if camera_cfg.get("fx_px"):
        fx = float(camera_cfg["fx_px"])
        fy = float(camera_cfg.get("fy_px", fx))
        source = "config_fx_px"
        f35 = None
    else:
        if camera_cfg.get("focal_mm_35"):
            f35 = float(camera_cfg["focal_mm_35"])
            source = "config_focal_35mm"
        elif "focal_35mm" in exif:
            f35 = float(exif["focal_35mm"])
            source = "exif_focal_35mm"
        else:
            f35 = 26.0
            source = "default_26mm"
        diag_px = math.hypot(W, H)
        diag_35 = math.hypot(36.0, 24.0)  # 43.27mm
        f_px = f35 / diag_35 * diag_px
        fx = fy = f_px

    cx = float(camera_cfg.get("cx_px", W / 2.0))
    cy = float(camera_cfg.get("cy_px", H / 2.0))
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    fov_y = 2.0 * math.degrees(math.atan(H / (2.0 * fy)))
    return {
        "width": W,
        "height": H,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "focal_35mm": f35,
        "focal_35mm_source": source,
        "fov_y_degrees": fov_y,
        "aspect_ratio": W / float(H),
        "K": K,
        "exif": exif,
    }


def _reproj_error_px(objp: np.ndarray, imgp: np.ndarray, rvec: np.ndarray, tvec: np.ndarray,
                     K: np.ndarray) -> tuple[float, np.ndarray]:
    proj, _ = cv2.projectPoints(objp, rvec, tvec, K, None)
    proj = proj.reshape(-1, 2)
    err = np.linalg.norm(proj - imgp.reshape(-1, 2), axis=1)
    return float(err.mean()), err


def _camera_look_and_axes(R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """R: 世界->相机。返回世界坐标中的 look_dir（相机 +Z）、right、up。"""
    look = R.T @ np.array([0.0, 0.0, 1.0])
    right = R.T @ np.array([1.0, 0.0, 0.0])
    up = R.T @ np.array([0.0, -1.0, 0.0])  # 图像坐标 y 向下，所以相机 up = -y_cam
    return look / np.linalg.norm(look), right / np.linalg.norm(right), up / np.linalg.norm(up)


def _invalid_camera_pose(view1_path: str | Path, intr: dict[str, Any], reason: str) -> dict[str, Any]:
    """标定失败时的结构化无效位姿（调用方据此回退默认相机，不继续导出）。"""
    return {
        "image_path": str(view1_path),
        "image_size": [intr["width"], intr["height"]],
        "intrinsics": {k: v for k, v in intr.items() if k not in ("K",)},
        "K": intr["K"],
        "rvec": None,
        "tvec": None,
        "camera_metadata": None,
        "reprojection_mean_px": None,
        "reprojection_rmse_px": None,
        "reprojection_max_px": None,
        "corner_errors_px": [],
        "eval_points": [],
        "eval_mean_px": None,
        "eval_max_px": None,
        "valid": False,
        "reason": reason,
    }


def solve_camera_pose(view1_path: str | Path, corners_px: np.ndarray | list, table_cm: list[float],
                      camera_cfg: dict | None = None,
                      eval_points: list[dict] | None = None) -> dict[str, Any]:
    """由 view1 中桌面四角像素（左上/后左、右上/后右、右下/前右、左下/前左）求相机位姿。

    相机初始假定位于 +Z 一侧（主视角），若求出的解相机在 -Z 一侧会被视为无效解。
    求解失败返回带 valid=False / reason 的结构化结果，不抛异常。
    """
    from .homography import table_world_corners_cm

    intr = intrinsics_from_image(view1_path, camera_cfg)
    W, H = intr["width"], intr["height"]
    K = intr["K"]
    corners2d = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    if not np.all(np.isfinite(corners2d)):
        return _invalid_camera_pose(view1_path, intr, "corners_not_finite")

    table_xz = table_world_corners_cm(table_cm)  # 4x2
    # 注意：桌面平面是 y=0，世界坐标顺序为 (X, Y, Z)
    objp = np.column_stack([table_xz[:, 0], np.zeros(4), table_xz[:, 1]]).astype(np.float64)

    solutions: list[tuple[np.ndarray, np.ndarray]] = []
    try:
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            objp, corners2d, K, None, flags=cv2.SOLVEPNP_IPPE)
        if ok and rvecs:
            for rv, tv in zip(rvecs, tvecs):
                solutions.append((np.asarray(rv, dtype=np.float64).reshape(3, 1),
                                  np.asarray(tv, dtype=np.float64).reshape(3, 1)))
    except Exception:
        solutions = []
    if not solutions:
        try:
            ok, rv, tv = cv2.solvePnP(objp, corners2d, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                solutions.append((np.asarray(rv, dtype=np.float64).reshape(3, 1),
                                  np.asarray(tv, dtype=np.float64).reshape(3, 1)))
        except Exception:
            solutions = []

    best = None
    candidates = []
    for rv, tv in solutions:
        if not (np.all(np.isfinite(rv)) and np.all(np.isfinite(tv))):
            continue  # 退化角点可能让求解器返回 NaN 解，直接丢弃
        R, _ = cv2.Rodrigues(rv)
        C = (-R.T @ tv).reshape(3)
        mean_err, per_err = _reproj_error_px(objp, corners2d, rv, tv, K)
        if not (np.all(np.isfinite(R)) and np.all(np.isfinite(C)) and np.isfinite(mean_err)):
            continue
        look, _, _ = _camera_look_and_axes(R)
        valid = bool(C[1] > 1.0 and look[1] < -1e-4)  # 相机在桌面上方且俯视
        # 主视角相机应位于 +Z 一侧（允许斜角拍摄时 |z| 较小）
        prefer_front = bool(C[2] > 0)
        score = mean_err + (0.0 if valid else 1e6) + (0.0 if prefer_front else 1e4)
        candidates.append({
            "rvec": rv, "tvec": tv, "R": R, "C": C,
            "mean_err": mean_err, "per_err": per_err, "valid": valid,
            "score": score,
        })
    if not candidates:
        return _invalid_camera_pose(view1_path, intr, "pnp_failed")
    best = min(candidates, key=lambda c: c["score"])

    rv, tv, R, C = best["rvec"], best["tvec"], best["R"], best["C"]
    look, right_cam, up_cam = _camera_look_and_axes(R)

    # Dandelion 由 position/target 构造相机：right = up_world × inv_dir, up = inv_dir × right
    world_up = np.array([0.0, 1.0, 0.0])
    inv_dir = -look / np.linalg.norm(look)
    right_d = np.cross(world_up, inv_dir)
    if np.linalg.norm(right_d) < 1e-6:
        right_d = right_cam.copy()
    right_d /= np.linalg.norm(right_d)
    up_d = np.cross(inv_dir, right_d)
    up_d /= np.linalg.norm(up_d)
    cos_roll = float(np.clip(np.dot(up_d, up_cam), -1.0, 1.0))
    roll_error = math.degrees(math.acos(cos_roll))

    # 相机中心/目标换算到 Dandelion 单位（1 单位 = 10cm）
    C_u = C / 10.0
    forward_units = look / np.linalg.norm(look)
    target_u = C_u + forward_units * 5.0

    # near/far：按桌面四角到相机的距离设置
    corner_depths = [float(np.linalg.norm(C - p)) for p in objp]
    min_d, max_d = min(corner_depths), max(corner_depths)
    near_u = max(0.1, 0.25 * min_d / 10.0)
    far_u = max(max_d / 10.0 * 2.0 + 5.0, 30.0)

    # 重投影误差统计
    mean_err = best["mean_err"]
    per_err = best["per_err"]
    rmse = float(np.sqrt(np.mean(per_err ** 2)))
    max_err = float(per_err.max())

    # 验证点误差
    eval_results = []
    if eval_points:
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
        eval_mean = float(np.mean([e["error_px"] for e in eval_results]))
        eval_max = float(np.max([e["error_px"] for e in eval_results]))
    else:
        eval_mean = eval_max = None

    rx, ry, rz = rotation_matrix_to_euler_zyx(R)
    cam_dict = {
        "position": [float(v) for v in C_u],
        "target": [float(v) for v in target_u],
        "near_plane": float(near_u),
        "far_plane": float(far_u),
        "fov_y_degrees": float(intr["fov_y_degrees"]),
        "aspect_ratio": float(intr["aspect_ratio"]),
    }

    return {
        "image_path": str(view1_path),
        "image_size": [W, H],
        "intrinsics": {k: v for k, v in intr.items() if k not in ("K",)},
        "K": K,
        "rvec": rv.reshape(3),
        "tvec": tv.reshape(3),
        "R_world_to_cam": R,
        "camera_center_cm": C,
        "camera_center_units": C_u,
        "look_dir_world": look,
        "camera_euler_deg_world_to_cam_RxRyRz": [math.degrees(rx), math.degrees(ry), math.degrees(rz)],
        "camera_metadata": cam_dict,
        "near_plane": float(near_u),
        "far_plane": float(far_u),
        "fov_y_degrees": float(intr["fov_y_degrees"]),
        "aspect_ratio": float(intr["aspect_ratio"]),
        "reprojection_mean_px": mean_err,
        "reprojection_rmse_px": rmse,
        "reprojection_max_px": max_err,
        "corner_errors_px": [float(e) for e in per_err],
        "eval_points": eval_results,
        "eval_mean_px": eval_mean,
        "eval_max_px": eval_max,
        "roll_error_deg": roll_error,
        "camera_in_front_of_table": bool(C[2] > 0),
        "valid": bool(best["valid"]),
        "reason": "" if best["valid"] else "pose_not_above_table",
    }


def project_points_world(pose: dict[str, Any], pts_world_cm: np.ndarray | list) -> np.ndarray:
    """把世界坐标点（cm，3D 或 Nx2 桌面平面点）投影到 view1 像素。"""
    p = np.asarray(pts_world_cm, dtype=np.float64)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if p.shape[1] == 2:
        # 输入为桌面平面坐标 (X, Z)，补 y=0 得到世界坐标 (X, 0, Z)
        p = np.column_stack([p[:, 0], np.zeros(p.shape[0]), p[:, 1]])
    rvec = np.asarray(pose["rvec"], dtype=np.float64).reshape(3, 1)
    tvec = np.asarray(pose["tvec"], dtype=np.float64).reshape(3, 1)
    proj, _ = cv2.projectPoints(p, rvec, tvec, pose["K"], None)
    return proj.reshape(-1, 2)


def pose_for_output_json(pose: dict[str, Any]) -> dict[str, Any]:
    """把 solve 结果转成可 JSON 序列化的精简字典。"""
    out = {k: v for k, v in pose.items() if k not in ("K",)}
    return out