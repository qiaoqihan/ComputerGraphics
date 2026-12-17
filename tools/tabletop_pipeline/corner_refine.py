"""桌面四角/边线的图像梯度鲁棒精修。

用途
----
1. 圆角桌面：人工点选四角时容易点在圆角圆弧上，使“桌面四角”向内偏移，直接求单应
   会让整张俯视校正图产生系统性尺度/位置偏差。这里沿四条桌边分别拟合直线，再以
   相邻直线交点作为“虚拟尖角”，与矩形桌面的几何定义一致。
2. 局部遮挡 / 点击噪声：每条边独立用 RANSAC 拟合（参考常见平面标定中的边缘直线
   拟合 + 交点定角做法，如 TT Lab 的球台标定：每条边只使用靠近该边的边界点，先鲁棒
   估计斜率再迭代最小二乘，被遮挡的角可由两条仍可见的边求交）。遮挡物、阴影或
   圆角附近的少量异常采样会被 RANSAC 自动剔除。
3. 安全性：若某条边梯度不足或拟合不稳定，该边相邻的角点保持原标注不替换；所有
   替换都受最大位移比例、凸四边形与面积变化约束，避免错误吸附到背景线条。
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def _bilinear_sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """在 float32 单通道图上做向量化双线性采样（越界返回 0）。"""
    h, w = img.shape[:2]
    inside = (xs >= 0) & (xs <= w - 1) & (ys >= 0) & (ys <= h - 1)
    x = np.clip(xs, 0, w - 1.001)
    y = np.clip(ys, 0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = x - x0
    fy = y - y0
    out = ((1 - fy) * ((1 - fx) * img[y0, x0] + fx * img[y0, x1])
           + fy * ((1 - fx) * img[y1, x0] + fx * img[y1, x1]))
    return np.where(inside, out, 0.0)


def _subpixel_peak(offsets: np.ndarray, values: np.ndarray, idx: int) -> tuple[float, float]:
    """对离散极大值做三点抛物线亚像素插值，返回 (offset, strength)。"""
    v = float(values[idx])
    if 0 < idx < len(values) - 1:
        v0, v1, v2 = float(values[idx - 1]), v, float(values[idx + 1])
        den = v0 - 2.0 * v1 + v2
        if abs(den) > 1e-9:
            delta = 0.5 * (v0 - v2) / den
            if abs(delta) <= 1.0:
                step = float(offsets[1] - offsets[0]) if len(offsets) > 1 else 0.0
                return float(offsets[idx] + delta * step), max(v1, 0.0)
    return float(offsets[idx]), max(v, 0.0)


def _fit_side_line(chans: list[tuple[np.ndarray, np.ndarray]], p0: np.ndarray, p1: np.ndarray,
                   band_px: float, rng: np.random.Generator) -> dict:
    """沿一条粗定桌边采样法向梯度并鲁棒拟合直线。

    以粗边为局部坐标：u 沿边方向、v 沿法向。局部坐标下图像中的一条直线仍可写成
    v = a + b*u，因此 RANSAC 只需拟合 2 个参数，数值稳定且对遮挡/圆角更鲁棒。
    返回 line = (point, unit_dir) 以及内点率、残差等诊断。
    """
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    if length < 8.0:
        return {"ok": False, "reason": "side_too_short"}
    tangent = d / length
    normal = np.array([-tangent[1], tangent[0]], dtype=np.float64)

    n_samples = int(np.clip(length / 9.0, 60, 220))
    # 两端各让出 14%：避开圆角圆弧与角点附近的遮挡物
    us = np.linspace(0.14 * length, 0.86 * length, n_samples)
    step = 0.5
    offsets = np.arange(-band_px, band_px + 1e-9, step)
    base_x = p0[0] + tangent[0] * us
    base_y = p0[1] + tangent[1] * us
    sx = base_x[:, None] + normal[0] * offsets[None, :]
    sy = base_y[:, None] + normal[1] * offsets[None, :]
    # 沿法向的方向导数（取多通道最大值；灰度 + Lab 亮度/色度，避免低饱和边缘被漏掉）
    resp = np.zeros((n_samples, len(offsets)), dtype=np.float32)
    for gx, gy in chans:
        resp = np.maximum(resp,
                          np.abs(_bilinear_sample(gx, sx, sy) * normal[0]
                                 + _bilinear_sample(gy, sx, sy) * normal[1]))

    sample_u: list[float] = []
    sample_v: list[float] = []
    sample_w: list[float] = []
    for i in range(n_samples):
        vals = resp[i]
        peak = float(vals.max())
        local_thr = max(0.8, 0.30 * float(np.quantile(vals, 0.95)))
        if peak < local_thr:
            continue
        # 只考虑足够强的局部极大值；优先选择离粗边最近（|v| 最小）的强峰，
        # 避免吸附到桌板下沿/阴影等平行次边缘。
        strongest = peak
        peak_idx = np.where((vals[1:-1] >= vals[:-2]) & (vals[1:-1] >= vals[2:]))[0] + 1
        if len(peak_idx) == 0:
            continue
        good = [int(k) for k in peak_idx if float(vals[k]) >= 0.32 * strongest]
        if not good:
            continue
        k = min(good, key=lambda kk: abs(float(offsets[kk])))
        v_sub, w_sub = _subpixel_peak(offsets, vals, k)
        # 带边界附近的峰多为搜索带截断或旁边物体/阴影，不作为可靠桌边点
        if abs(v_sub) > band_px + 0.5 or abs(v_sub) > 0.88 * band_px:
            continue
        sample_u.append(float(us[i]))
        sample_v.append(float(v_sub))
        sample_w.append(float(w_sub))
    n = len(sample_u)
    if n < 12:
        return {"ok": False, "reason": f"too_few_edge_samples({n})", "inlier_ratio": 0.0}

    u = np.asarray(sample_u, dtype=np.float64)
    v = np.asarray(sample_v, dtype=np.float64)
    w = np.asarray(sample_w, dtype=np.float64)
    # 法向偏移过大的点（更可能是旁边物体/阴影）先降权，不直接丢掉以保留鲁棒性
    tol = max(1.0, 0.015 * band_px)
    max_slope = 0.24  # 约 13.5°，允许圆角/被遮挡角导致的粗边偏转
    best_mask = None
    best_score = -1.0
    # RANSAC 两参数直线
    for _ in range(360):
        i, j = rng.choice(n, size=2, replace=False)
        du = u[i] - u[j]
        if abs(du) < 0.18 * length:
            continue
        b = (v[i] - v[j]) / du
        if abs(b) > max_slope:
            continue
        a = v[i] - b * u[i]
        # 中点偏移也必须落在搜索带内，防止拟合到带外斜线
        if abs(a + b * (0.5 * length)) > band_px + 0.5:
            continue
        res = np.abs(v - (a + b * u))
        mask = res <= tol
        cnt = int(mask.sum())
        if cnt < 10:
            continue
        # 内点计数 + 强度奖励，打破平局
        score = cnt + 0.002 * float(w[mask].sum())
        if score > best_score:
            best_score = score
            best_mask = mask
    if best_mask is None:
        return {"ok": False, "reason": "ransac_failed", "inlier_ratio": 0.0}

    mask = best_mask
    # 以 RANSAC 结果做 2 轮最小二乘重拟合（使用加权最小二乘）
    for _ in range(2):
        if int(mask.sum()) < 2:
            break
        A = np.column_stack([np.ones(int(mask.sum())), u[mask]])
        wm = np.sqrt(np.maximum(w[mask], 1e-3))
        sol, *_ = np.linalg.lstsq(A * wm[:, None], v[mask] * wm, rcond=None)
        a, b = float(sol[0]), float(sol[1])
        res = np.abs(v - (a + b * u))
        new_mask = res <= tol
        if int(new_mask.sum()) >= 8:
            mask = new_mask
        else:
            break
    inliers = int(mask.sum())
    ratio = inliers / float(n)
    res = np.abs(v - (a + b * u))
    rms = float(np.sqrt(np.mean(res[mask] ** 2))) if inliers else 1e9
    mid_off = a + b * (0.5 * length)
    rms_limit = max(1.2, 0.02 * band_px)
    if inliers < max(10, int(0.32 * n)) or ratio < 0.32 or rms > rms_limit:
        return {"ok": False, "reason": f"weak_fit(inliers={inliers}/{n},rms={rms:.2f})",
                "inlier_ratio": float(ratio), "rms_px": rms}
    if abs(b) > max_slope or abs(mid_off) > band_px + 0.5:
        return {"ok": False, "reason": "slope_or_offset_limit",
                "inlier_ratio": float(ratio), "rms_px": rms}
    # 局部直线 v=a+b*u -> 图像直线：point(u=0)=p0+a*n，direction=t+b*n
    point = p0 + normal * a
    direction = tangent + normal * b
    direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
    return {
        "ok": True,
        "point": point,
        "direction": direction,
        "offset_mid_px": float(mid_off),
        "offset_span_px": float((a + b * length) - a),
        "slope": float(b),
        "tangent": tangent,
        "length": length,
        "angle_change_deg": float(math.degrees(math.atan(b))),
        "inliers": inliers,
        "samples": n,
        "inlier_ratio": float(ratio),
        "rms_px": rms,
    }


def _line_intersection(l1: dict, l2: dict) -> np.ndarray | None:
    p = np.asarray(l1["point"], dtype=np.float64)
    r = np.asarray(l1["direction"], dtype=np.float64)
    q = np.asarray(l2["point"], dtype=np.float64)
    s = np.asarray(l2["direction"], dtype=np.float64)
    den = float(r[0] * s[1] - r[1] * s[0])
    if abs(den) < 1e-6:
        return None
    t = float((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / den
    pt = p + t * r
    if not np.all(np.isfinite(pt)):
        return None
    return pt


def _quad_convex_and_area(corners: np.ndarray) -> tuple[bool, float, int]:
    signs = []
    area = 0.0
    for i in range(4):
        a = corners[i]
        b = corners[(i + 1) % 4]
        c = corners[(i + 2) % 4]
        cross = float((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
        signs.append(cross)
        area += float(a[0] * b[1] - b[0] * a[1])
    area = abs(area) * 0.5
    pos = sum(1 for s in signs if s > 1e-6)
    neg = sum(1 for s in signs if s < -1e-6)
    return (pos == 4 or neg == 4), area, (1 if pos == 4 else (-1 if neg == 4 else 0))


def refine_quad_corners_from_edges(image_bgr: np.ndarray, corners_px, *,
                                   max_shift_ratio: float = 0.08,
                                   band_ratio: float = 0.09,
                                   min_shift_px: float = 6.0,
                                   rng_seed: int = 0) -> dict:
    """用四条桌边的法向梯度直线精修四边形角点（按顺序 TL,TR,BR,BL）。

    返回字典：
      - corners_px：精修后四角（未通过验证的角保持原值）；
      - applied：是否有角点被替换；
      - edges：四条边的拟合诊断（是否成功、内点率、RMS、相对粗边偏角等）；
      - max_shift_px / mean_shift_px：与原标注的位移统计；
      - note：未通过安全检查时的回退说明。
    """
    src = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    result = {
        "corners_px": src.tolist(),
        "applied": False,
        "edges": [],
        "max_shift_px": 0.0,
        "mean_shift_px": 0.0,
        "note": "",
    }
    if image_bgr is None or image_bgr.size == 0:
        result["note"] = "empty_image"
        return result
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    chans: list[tuple[np.ndarray, np.ndarray]] = []
    source_channels = [gray.astype(np.float32)]
    if image_bgr.ndim == 3:
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        source_channels.extend([lab[:, :, 0].astype(np.float32),
                                lab[:, :, 1].astype(np.float32),
                                lab[:, :, 2].astype(np.float32)])
    for ch in source_channels:
        blur = cv2.GaussianBlur(ch, (0, 0), 2.0)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        chans.append((gx, gy))
    h, w = gray.shape[:2]
    # 用对角线/边长组合作为尺度参考，限制最大角点位移
    extent = max(float(np.linalg.norm(src.max(axis=0) - src.min(axis=0))),
                 float(np.ptp(src[:, 0])), float(np.ptp(src[:, 1])))
    max_shift = max(4.0, max_shift_ratio * extent)
    orig_convex, orig_area, orig_sign = _quad_convex_and_area(src)
    if not orig_convex:
        result["note"] = "input_quad_not_convex"
        return result
    rng = np.random.default_rng(int(rng_seed) + 2026)

    edge_infos: list[dict] = []
    for i in range(4):
        p0, p1 = src[i], src[(i + 1) % 4]
        side_len = float(np.linalg.norm(p1 - p0))
        band = float(np.clip(band_ratio * side_len, 5.0, 0.075 * min(h, w)))
        info = _fit_side_line(chans, p0, p1, band, rng)
        info["side_index"] = i
        info["band_px"] = band
        edge_infos.append(info)

    refined = src.copy()
    moved = np.zeros(4, dtype=bool)
    for i in range(4):
        prev_edge = edge_infos[(i - 1) % 4]
        next_edge = edge_infos[i]
        if not (prev_edge.get("ok") and next_edge.get("ok")):
            continue
        pt = _line_intersection(prev_edge, next_edge)
        if pt is None:
            continue
        if not (-0.05 * w <= pt[0] <= 1.05 * w and -0.05 * h <= pt[1] <= 1.05 * h):
            continue
        # 交点必须落在两条边端点附近的延长线上：当前边 u≈0，前一条边 u≈L；
        # 避免两条拟合线在很远的平行区域相交后把角点拽到旁边物体/阴影边缘。
        cur_u = float(np.dot(pt - src[i], next_edge["tangent"]) / next_edge["length"])
        prev_u = float(np.dot(pt - src[(i - 1) % 4], prev_edge["tangent"]) / prev_edge["length"])
        if not (-0.35 <= cur_u <= 0.35 and 0.65 <= prev_u <= 1.35):
            continue
        shift = float(np.linalg.norm(pt - src[i]))
        if shift > max_shift:
            continue
        refined[i] = pt
        moved[i] = True

    # 整体验证：凸性保持、面积不突变；若失败则整组回退（保护性设计）
    proposed = refined.copy()
    ok_convex, new_area, new_sign = _quad_convex_and_area(proposed)
    area_ratio = (new_area / orig_area) if orig_area > 1e-6 else 1.0
    accepted = False
    if moved.any():
        if not ok_convex or new_sign != orig_sign:
            result["note"] = "refined_quad_not_convex_fallback"
            refined = src.copy()
            moved[:] = False
        elif not (0.75 <= area_ratio <= 1.55):
            result["note"] = f"area_change_rejected({area_ratio:.3f})"
            refined = src.copy()
            moved[:] = False
        elif min_shift_px > 0.0:
            # 只接受位移显著的角点，避免把图像中桌板侧壁/描边造成的 1~4px 外轮廓
            # 误当成真实桌角（合成精确标注上这类微小统一外移会放大重投影误差）。
            prop_shift = np.linalg.norm(proposed - src, axis=1)
            keep = moved & (prop_shift >= float(min_shift_px))
            if not bool(keep.any()):
                result["note"] = f"all_corner_shifts_below_min_shift({float(min_shift_px):.1f}px)"
                refined = src.copy()
                moved[:] = False
            else:
                cand = src.copy()
                cand[keep] = proposed[keep]
                ok_c, area_c, sign_c = _quad_convex_and_area(cand)
                ratio_c = (area_c / orig_area) if orig_area > 1e-6 else 1.0
                if ok_c and sign_c == orig_sign and 0.75 <= ratio_c <= 1.55:
                    refined = cand
                    moved = keep
                    area_ratio = ratio_c
                    accepted = True
                else:
                    result["note"] = "filtered_quad_rejected_fallback"
                    refined = src.copy()
                    moved[:] = False
        else:
            accepted = True
    shifts = np.linalg.norm(refined - src, axis=1)
    result.update({
        "corners_px": refined.tolist(),
        "applied": bool(accepted),
        "moved_corners": [int(i) for i in range(4) if moved[i]],
        "edges": [
            {k: (v.tolist() if isinstance(v, np.ndarray) else v)
             for k, v in e.items() if k in (
                 "side_index", "ok", "reason", "inlier_ratio", "inliers", "samples",
                 "rms_px", "offset_mid_px", "offset_span_px", "angle_change_deg",
                 "band_px")}
            for e in edge_infos
        ],
        "max_shift_px": round(float(shifts.max()), 3),
        "mean_shift_px": round(float(shifts.mean()), 3),
        "area_ratio": round(float(area_ratio if moved.any() else 1.0), 4),
    })
    if not accepted and not result["note"]:
        result["note"] = "no_corner_passed_checks"
    result["min_shift_px"] = float(min_shift_px)
    return result