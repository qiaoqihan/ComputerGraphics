"""过程可视化：检测框、俯视布局图、重投影对比图、布局在 view1 上的投影叠加。"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle as MplCircle
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.patches import Rectangle
import numpy as np

from .camera import project_points_world
from .geometry import CollisionVolume, footprint_corners_world
from .io_utils import imwrite_unicode, imread_unicode

PALETTE_BGR = [
    (56, 56, 255), (0, 170, 255), (0, 200, 0), (255, 120, 0), (200, 0, 200),
    (0, 220, 220), (180, 80, 255), (60, 180, 120), (255, 200, 0), (120, 120, 255),
]


def draw_detections(image_path: str | Path, detections: list[dict[str, Any]], out_path: str | Path,
                    manual_boxes: list[dict[str, Any]] | None = None,
                    corners_px: list | None = None,
                    completed_corner_indices: list[int] | None = None,
                    table_circle_px: dict[str, Any] | None = None) -> None:
    img = imread_unicode(image_path).copy()
    if table_circle_px:
        try:
            c = table_circle_px["center_px"]
            a, b = table_circle_px["semi_axes_px"]
            ang = float(table_circle_px.get("angle_deg", 0.0))
            cv2.ellipse(img, (int(round(c[0])), int(round(c[1]))),
                        (max(1, int(round(a))), max(1, int(round(b)))), ang, 0, 360,
                        (0, 255, 255), 2)
            cv2.drawMarker(img, (int(round(c[0])), int(round(c[1]))), (0, 255, 255),
                           cv2.MARKER_CROSS, 18, 2)
            cv2.putText(img, "circle table", (int(c[0]) + 12, int(c[1]) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(img, "circle table", (int(c[0]) + 12, int(c[1]) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        except Exception:
            pts = table_circle_px.get("points_px")
            if pts:
                cv2.polylines(img, [np.asarray(pts, dtype=np.int32).reshape(-1, 2)], True, (0, 255, 255), 2)
    if corners_px is not None:
        pts = np.asarray(corners_px, dtype=np.int32).reshape(-1, 2)
        cv2.polylines(img, [pts], True, (0, 255, 255), 2)
        for idx in (completed_corner_indices or []):
            if 0 <= int(idx) < len(pts):
                c = pts[int(idx)]
                cv2.circle(img, (int(c[0]), int(c[1])), 11, (255, 0, 255), 3)
                cv2.putText(img, "recovered", (int(c[0]) + 12, int(c[1]) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)
    for i, d in enumerate(detections):
        col = PALETTE_BGR[i % len(PALETTE_BGR)]
        poly = d.get("mask_polygon")
        if poly is not None:
            pm = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            overlay = img.copy()
            cv2.fillPoly(overlay, [pm.astype(np.int32)], col)
            img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)
            cv2.polylines(img, [pm.astype(np.int32)], True, col, 2)
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        txt = f"{d.get('semantic', d.get('class_name', '?'))} {float(d.get('confidence', 0)):.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        ty = max(y1, th + 8)
        cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), col, -1)
        cv2.putText(img, txt, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    if manual_boxes:
        for mb in manual_boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in mb["bbox"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 2)
            txt = f"manual:{mb.get('id', mb.get('label', '?'))}"
            cv2.putText(img, txt, (x1 + 4, max(y1 - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 0, 255), 2)
    imwrite_unicode(out_path, img)


def _setup_cjk_font() -> None:
    try:
        from matplotlib import font_manager
        wanted = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "Arial Unicode MS"]
        available = {f.name for f in font_manager.fontManager.ttflist}
        for w in wanted:
            if w in available:
                plt.rcParams["font.sans-serif"] = [w, "DejaVu Sans"]
                plt.rcParams["axes.unicode_minus"] = False
                return
    except Exception:
        pass


def _collision_volume_from_obj(obj: dict[str, Any]) -> CollisionVolume | None:
    """由布局条目重建碰撞体（圆盘 / 网格凸包多边形 / 矩形 OBB），用于俯视图叠加核对。"""
    cw = obj.get("collision_width_cm", obj.get("width_cm"))
    cd = obj.get("collision_depth_cm", obj.get("depth_cm"))
    if cw is None or cd is None:
        return None
    cs = str(obj.get("collision_shape") or "rect")
    cx, cz = obj.get("center_xz_cm", [0.0, 0.0])
    yaw = float(obj.get("yaw_deg", 0.0))
    if cs == "disc":
        r = obj.get("collision_radius_cm")
        r = 0.5 * float(cw) if r is None else float(r)
        return CollisionVolume("disc", float(cx), float(cz), 2.0 * r, 2.0 * r, yaw, float(r))
    if cs == "poly" and obj.get("collision_polygon_cm"):
        hull = np.asarray(obj["collision_polygon_cm"], dtype=np.float64).reshape(-1, 2)
        return CollisionVolume("poly", float(cx), float(cz), float(cw), float(cd), yaw, 0.0, hull)
    return CollisionVolume("rect", float(cx), float(cz), float(cw), float(cd), yaw)


def draw_layout_topview(layout: dict[str, Any], out_path: str | Path) -> None:
    """绘制桌面俯视布局图（X 向右，Z 向下，即俯拍视角），标注编号/尺寸/朝向。

    实线填充 = 视觉底面足迹（width × depth）；绿色虚线 = 形状感知碰撞体
    （圆形容器 / 花盆的圆盘、香蕉 / 鼠标 / 椭球的网格凸包、缩小后的显示器底座矩形）。
    """
    _setup_cjk_font()
    W, D = float(layout["table_cm"][0]), float(layout["table_cm"][1])
    is_circle = str(layout.get("table_shape", "rect")).lower() == "circle"
    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=150)
    if is_circle:
        ax.add_patch(MplCircle((0.0, 0.0), W / 2.0, facecolor="#f3ead8",
                               edgecolor="#6b4f2a", linewidth=2.2))
        ax.text(-W / 2 + 2.5, -D / 2 + 4.0, f"圆形桌面 直径 {W:.0f} cm（+X →, +Z ↓）",
                fontsize=9, color="#6b4f2a")
    else:
        ax.add_patch(Rectangle((-W / 2, -D / 2), W, D, facecolor="#f3ead8",
                               edgecolor="#6b4f2a", linewidth=2.2))
        ax.text(-W / 2 + 1.5, -D / 2 + 3.5, f"桌面 {W:.0f} × {D:.0f} cm（+X →, +Z ↓）",
                fontsize=9, color="#6b4f2a")
    # 桌面中心十字
    ax.plot([0], [0], marker="+", color="#888888", markersize=10)
    palette = plt.get_cmap("tab10")
    for i, obj in enumerate(layout.get("objects", [])):
        cx, cz = obj["center_xz_cm"]
        w, d, yaw = obj["width_cm"], obj["depth_cm"], obj["yaw_deg"]
        corners = footprint_corners_world(cx, cz, w, d, yaw)
        # 注意 matplotlib y 轴向上；我们的 +Z 向下 -> 画图时 y 取 -Z，使图像方向与俯拍一致
        poly_xy = np.stack([corners[:, 0], -corners[:, 1]], axis=1)
        color = palette(i % 10)
        base_y = obj.get("base_y_cm", 0.0)
        alpha = 0.75 if base_y < 1e-6 else 0.55
        ec = "#222222" if base_y < 1e-6 else "#aa2222"
        ax.add_patch(MplPolygon(poly_xy, closed=True, facecolor=color, edgecolor=ec, alpha=alpha, linewidth=1.6))
        # 碰撞体轮廓（绿色虚线）：圆盘 / 凸包多边形 / 缩小后的矩形 OBB
        vol = _collision_volume_from_obj(obj)
        if vol is not None and (str(obj.get("collision_shape") or "rect") != "rect"
                                or abs(float(vol.width) - float(w)) > 0.05
                                or abs(float(vol.depth) - float(d)) > 0.05):
            cpts = vol.world_polygon()
            cpoly_xy = np.stack([cpts[:, 0], -cpts[:, 1]], axis=1)
            ax.add_patch(MplPolygon(cpoly_xy, closed=True, facecolor="none", edgecolor="#0b7a4b",
                                    linestyle="--", linewidth=1.2, alpha=0.95, zorder=4))
        # 局部 +X 方向箭头（亮度/朝向指示）
        t = math.radians(yaw)
        ax.arrow(cx, -cz, 0.35 * w * math.cos(t), 0.35 * w * math.sin(t),
                 head_width=1.2, head_length=1.8, fc="#111111", ec="#111111", length_includes_head=True, alpha=0.8)
        label = f"{obj['id']}\n{w:.1f}×{d:.1f}cm\nh={obj['height_cm']:.1f}cm"
        if base_y > 1e-6:
            label += f"\ny={base_y:.1f}"
        if obj.get("needs_review"):
            label += "\n(需复核)"
        if base_y > 1e-6:
            # 叠放物体把标签放到矩形上方，避免遮挡下层物体
            ty = -cz + d / 2.0 + 5.0
            ax.annotate(label, xy=(cx, -cz), xytext=(cx, ty), ha="center", va="bottom",
                        fontsize=7.0, color="#7a1010", weight="bold",
                        arrowprops=dict(arrowstyle="-", color="#7a1010", lw=0.8))
        else:
            ax.text(cx, -cz, label, ha="center", va="center", fontsize=7.5, color="black", weight="bold")
    ax.set_xlim(-W / 2 - 8, W / 2 + 8)
    ax.set_ylim(-D / 2 - 8, D / 2 + 8)
    # y 轴向上（-Z），但希望俯拍方向：Z 向下意味着 -Z 向上；等比的坐标轴
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (cm)  →")
    ax.set_ylabel("−Z (cm)  ↑（绘图上方=桌面后方）")
    ax.set_title(f"桌面布局俯视图 — {layout.get('scene', '')}（箭头为物体局部 +X / 长边方向；绿色虚线 = 碰撞体）", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _project_visible(camera_pose: dict[str, Any], pts: np.ndarray) -> np.ndarray | None:
    """投影点集；若有点位于相机后方（相机坐标 z<=0）或非有限值，返回 None（避免镜像投影）。"""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    rvec = np.asarray(camera_pose.get("rvec", np.zeros(3)), dtype=np.float64).reshape(3, 1)
    tvec = np.asarray(camera_pose.get("tvec", np.zeros(3)), dtype=np.float64).reshape(3, 1)
    R, _ = cv2.Rodrigues(rvec)
    z = (p @ R.T + tvec.reshape(1, 3))[:, 2]
    if np.any(z <= 1e-4):
        return None
    proj = project_points_world(camera_pose, p)
    if not np.all(np.isfinite(proj)):
        return None
    return proj


def _polyline_3d_box(cx: float, cz: float, w: float, d: float, yaw: float, y0: float, y1: float) -> tuple[np.ndarray, np.ndarray]:
    """返回底面与顶面 4 角（世界坐标 X,Y,Z，cm，Nx3）。"""
    base_xz = footprint_corners_world(cx, cz, w, d, yaw)
    bottom = np.column_stack([base_xz[:, 0], np.full(4, y0), base_xz[:, 1]])
    top = np.column_stack([base_xz[:, 0], np.full(4, y1), base_xz[:, 1]])
    return bottom, top


def draw_camera_overlay(view1_path: str | Path, camera_pose: dict[str, Any], layout: dict[str, Any],
                        out_path: str | Path, table_cm: list[float] | None = None,
                        corners_clicked_px: list | None = None, show_layout: bool = True,
                        completed_corner_indices: list[int] | None = None,
                        table_shape: str | None = None,
                        table_circle_px: dict[str, Any] | None = None) -> None:
    """在 view1 照片上叠加：桌面边界（矩形四角 / 圆形桌沿）与各物体投影线框。"""
    img = imread_unicode(view1_path).copy()
    table_cm = table_cm or layout.get("table_cm", [120.0, 60.0])
    W, D = float(table_cm[0]), float(table_cm[1])
    shape = str(table_shape or layout.get("table_shape", "rect")).lower()
    if shape == "circle":
        R = min(W, D) / 2.0
        th = np.linspace(0.0, 2.0 * math.pi, 129)
        table_pts = np.column_stack([R * np.cos(th), np.zeros(len(th)), R * np.sin(th)])
        proj = _project_visible(camera_pose, table_pts)
        if proj is not None:
            cv2.polylines(img, [proj.astype(np.int32)], True, (0, 255, 255), 2)
            cv2.drawMarker(img, tuple(np.round(proj[0]).astype(int)), (0, 255, 255),
                           cv2.MARKER_CROSS, 16, 2)
        if table_circle_px:
            c = table_circle_px.get("center_px")
            a, b = table_circle_px.get("semi_axes_px", [0, 0])
            if c and a and b:
                cv2.ellipse(img, (int(round(c[0])), int(round(c[1]))),
                            (max(1, int(round(a))), max(1, int(round(b)))),
                            float(table_circle_px.get("angle_deg", 0.0)), 0, 360, (255, 255, 0), 1)
        mean_e = float(camera_pose.get("reprojection_mean_px", 0.0) or 0.0)
        max_e = float(camera_pose.get("reprojection_max_px", 0.0) or 0.0)
        txt = f"circle boundary reproj mean={mean_e:.2f}px max={max_e:.2f}px"
        cv2.putText(img, txt, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4)
        cv2.putText(img, txt, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    else:
        # 桌面四角投影（世界坐标顺序 X, Y, Z）
        table_xz = np.array([[-W / 2, -D / 2], [W / 2, -D / 2], [W / 2, D / 2], [-W / 2, D / 2]])
        table_pts = np.column_stack([table_xz[:, 0], np.zeros(4), table_xz[:, 1]])
        proj = _project_visible(camera_pose, table_pts)
        if proj is not None:
            cv2.polylines(img, [proj.astype(np.int32)], True, (0, 255, 255), 2)
            for i, p in enumerate(proj):
                cv2.drawMarker(img, (int(round(p[0])), int(round(p[1]))), (0, 255, 255),
                               cv2.MARKER_CROSS, 18, 2)
        if corners_clicked_px is not None and proj is not None:
            cp = np.asarray(corners_clicked_px, dtype=np.float64).reshape(-1, 2)
            for i, p in enumerate(cp):
                is_completed = bool(completed_corner_indices and i in completed_corner_indices)
                cv2.circle(img, (int(round(p[0])), int(round(p[1]))), 9 if is_completed else 7,
                           (255, 0, 255) if is_completed else (0, 0, 255), 3 if is_completed else 2)
                if is_completed:
                    cv2.putText(img, "recovered corner", (int(p[0]) + 10, int(p[1]) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)
            # 连接点击点（红）与重投影点（黄）的误差线
            for p_clk, p_proj in zip(cp, proj):
                err = float(np.linalg.norm(p_clk - p_proj))
                cv2.line(img, (int(round(p_clk[0])), int(round(p_clk[1]))),
                         (int(round(p_proj[0])), int(round(p_proj[1]))), (0, 128, 255), 1)
            errs = np.linalg.norm(cp - proj, axis=1)
            cv2.putText(img, f"corner reproj mean={errs.mean():.2f}px max={errs.max():.2f}px",
                        (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(img, f"corner reproj mean={errs.mean():.2f}px max={errs.max():.2f}px",
                        (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    if show_layout:
        for obj in layout.get("objects", []):
            cx, cz = obj["center_xz_cm"]
            w, d, yaw = obj["width_cm"], obj["depth_cm"], obj["yaw_deg"]
            y0, y1 = obj["base_y_cm"], obj["base_y_cm"] + obj["height_cm"]
            bottom, top = _polyline_3d_box(cx, cz, w, d, yaw, y0, y1)
            pb = _project_visible(camera_pose, bottom)
            pt = _project_visible(camera_pose, top)
            col = (0, 255, 0) if not obj.get("needs_review") else (0, 165, 255)
            if pb is not None:
                cv2.polylines(img, [pb.astype(np.int32)], True, col, 2)
            if pt is not None:
                cv2.polylines(img, [pt.astype(np.int32)], True, col, 2)
            center_top = top.mean(axis=0).reshape(1, 3)
            pc_raw = _project_visible(camera_pose, center_top)
            if pb is not None and pt is not None:
                for k in range(4):
                    cv2.line(img, (int(pb[k, 0]), int(pb[k, 1])), (int(pt[k, 0]), int(pt[k, 1])), col, 1)
            if pc_raw is not None:
                pc = pc_raw[0]
                cv2.putText(img, str(obj["id"]), (int(pc[0]) - 10, int(pc[1]) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4)
                cv2.putText(img, str(obj["id"]), (int(pc[0]) - 10, int(pc[1]) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2)

    imwrite_unicode(out_path, img)


def draw_eval_points(view1_path: str | Path, camera_pose: dict[str, Any], out_path: str | Path) -> None:
    """绘制验证点（点击 vs 投影）误差图。"""
    img = imread_unicode(view1_path).copy()
    evs = camera_pose.get("eval_points") or []
    for ep in evs:
        c = np.asarray(ep["clicked_px"], dtype=np.float64)
        p = np.asarray(ep["predicted_px"], dtype=np.float64)
        cv2.circle(img, (int(round(c[0])), int(round(c[1]))), 6, (0, 0, 255), 2)
        cv2.drawMarker(img, (int(round(p[0])), int(round(p[1]))), (0, 255, 0),
                       cv2.MARKER_CROSS, 14, 2)
        cv2.line(img, (int(round(c[0])), int(round(c[1]))), (int(round(p[0])), int(round(p[1]))),
                 (0, 128, 255), 1)
        cv2.putText(img, f"{ep.get('name', '')} {ep['error_px']:.1f}px",
                    (int(c[0]) + 8, int(c[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, f"{ep.get('name', '')} {ep['error_px']:.1f}px",
                    (int(c[0]) + 8, int(c[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
    imwrite_unicode(out_path, img)


def draw_textures_preview(textures: list[tuple[str, str | Path]], out_path: str | Path,
                          cols: int = 3, tile_w: int = 420, tile_h: int = 280) -> None:
    """把所有导出的图集/贴图拼成一张预览图（报告用），标出物体 id 与分辨率。"""
    tiles: list[tuple[str, np.ndarray]] = []
    for name, p in textures:
        try:
            img = imread_unicode(p)
        except Exception:
            continue
        if img is None or img.size == 0:
            continue
        tiles.append((str(name), img))
    if not tiles:
        return
    rows = int(math.ceil(len(tiles) / float(cols)))
    pad, cap_h = 12, 30
    canvas = np.full((rows * (tile_h + cap_h + pad) + pad,
                      cols * (tile_w + pad) + pad, 3), 245, dtype=np.uint8)
    for i, (name, img) in enumerate(tiles):
        r, c = divmod(i, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + cap_h + pad)
        h, w = img.shape[:2]
        s = min((tile_w - 4) / float(max(w, 1)), (tile_h - 4) / float(max(h, 1)))
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = x0 + (tile_w - nw) // 2
        oy = y0 + (tile_h - nh) // 2
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w, y0 + tile_h), (215, 215, 215), 1)
        canvas[oy:oy + nh, ox:ox + nw] = resized
        cap = f"{name}  ({w}x{h})"
        cv2.putText(canvas, cap, (x0 + 4, y0 + tile_h + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 1, cv2.LINE_AA)
    imwrite_unicode(out_path, canvas)