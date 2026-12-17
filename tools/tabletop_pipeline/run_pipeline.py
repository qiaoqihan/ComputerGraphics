"""总入口：prepare -> build（含导出、过程可视化与校验）。

示例（PowerShell）：
  & D:\\PythonSource\\py312\\python.exe -m tabletop_pipeline.run_pipeline prepare --scene main_desk
  & D:\\PythonSource\\py312\\python.exe -m tabletop_pipeline.run_pipeline build --scene main_desk
  & D:\\PythonSource\\py312\\python.exe -m tabletop_pipeline.run_pipeline all --scene main_desk
  & D:\\PythonSource\\py312\\python.exe -m tabletop_pipeline.run_pipeline validate --scene main_desk
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .annotate import load_annotations
from .camera import image_size, intrinsics_from_image, pose_for_output_json, solve_camera_pose
from .circle_table import (
    homography_ellipse_to_table,
    parse_ellipse_annotation,
    resolve_table_geometry,
    solve_circle_camera_pose,
)
from .corner_refine import refine_quad_corners_from_edges
from .detect import detect_objects, resolve_model_path
from .export_scene import export_scene_dir
from .homography import rectify_top_image, rectify_top_image_with_H
from .io_utils import ensure_dir, imwrite_unicode, imread_unicode, load_json, load_json_if_exists, save_json
from .layout import solve_layout
from .metrology import complete_rectangle_corner, measure_view1_objects, table_homography_from_pose
from .preview import render_scene_preview
from .textures import resize_max, synthesize_clean_tabletop
from .validate import validate_scene_dir
from .visualize import (
    draw_camera_overlay,
    draw_detections,
    draw_eval_points,
    draw_layout_topview,
    draw_textures_preview,
)
from .workspace import (
    annotations_path,
    default_root,
    find_spec_path,
    input_root,
    output_root,
    process_dir,
    scene_input_dir,
    scene_output_dir,
    work_dir,
)


def _resolve_top_path(input_dir: Path) -> Path:
    for name in ("top.jpg", "top.jpeg", "top.png", "top.JPG", "top.PNG"):
        p = input_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"找不到俯拍照片 {input_dir / 'top.jpg'}")


def _resolve_view1_path(input_dir: Path) -> Path | None:
    for name in ("view1.jpg", "view1.jpeg", "view1.png", "view1.JPG", "view1.PNG"):
        p = input_dir / name
        if p.exists():
            return p
    return None


def _load_spec(root: str | Path, scene: str, spec_arg: str | None) -> tuple[dict[str, Any], Path]:
    sp = find_spec_path(root, scene, spec_arg)
    if sp is None or not sp.exists():
        raise FileNotFoundError(
            f"找不到 objects_spec.json（scene={scene}）。请放在 01_采集与原始资产/{scene}/objects_spec.json "
            f"或 01_采集与原始资产/objects_spec.json，或用 --spec 指定。")
    spec = load_json(sp)
    if not isinstance(spec, dict):
        raise ValueError(f"objects_spec.json 格式错误: {sp}")
    spec.setdefault("scene", scene)
    spec.setdefault("table_cm", [120.0, 60.0, 3.0])
    spec.setdefault("table_height_cm", 75.0)
    spec.setdefault("objects", [])
    return spec, sp


def _complete_corners(image_path: Path, raw_corners: Any, table_cm: list[float],
                      camera_cfg: dict[str, Any] | None, missing_index: int | None,
                      prefer: str, roll_prior_deg: float = 0.0) -> dict[str, Any]:
    """允许桌面角点标注只有 3 个可见角（或用 null 占位被遮挡角），自动恢复第 4 角。"""
    intr = intrinsics_from_image(image_path, camera_cfg)
    comp = complete_rectangle_corner(
        raw_corners, table_cm, K=intr["K"], missing_index=missing_index,
        image_size=(intr["width"], intr["height"]), prefer=prefer,
        roll_prior_deg=roll_prior_deg)
    comp["intrinsics"] = {
        "width": intr["width"], "height": intr["height"],
        "fx": intr["fx"], "fy": intr["fy"],
        "focal_35mm": intr["focal_35mm"], "focal_35mm_source": intr["focal_35mm_source"],
    }
    return comp


def _completion_brief(comp: dict[str, Any] | None) -> dict[str, Any] | None:
    if not comp or comp.get("missing_index") is None:
        return None
    keys = ("missing_index", "method", "completed", "ambiguous", "confidence", "note",
            "corners_px", "parallelogram_px", "pose", "intrinsics", "score_gap")
    return {k: comp.get(k) for k in keys if k in comp}


def _apply_table_geometry(spec: dict[str, Any], ann: dict[str, Any], tag: str) -> dict[str, Any]:
    tg = resolve_table_geometry(spec, ann)
    spec["table_shape"] = tg["table_shape"]
    spec["table_cm"] = [float(v) for v in tg["table_cm"]]
    if tg.get("table_diameter_cm") is not None:
        spec["table_diameter_cm"] = float(tg["table_diameter_cm"])
    spec["table_corner_radius_cm"] = float(tg.get("table_corner_radius_cm") or 0.0)
    for w in tg.get("warnings") or []:
        print(f"[{tag}] 桌面提示: {w}")
    return tg


def _circle_pose_brief(pose: dict[str, Any] | None) -> dict[str, Any] | None:
    if not pose:
        return None
    keys = ("valid", "calibration_type", "reason", "camera_center_cm", "reprojection_mean_px",
            "reprojection_rmse_px", "reprojection_max_px", "roll_error_deg", "camera_in_front_of_table",
            "ellipse_observed", "ellipse_predicted", "azimuth_deg")
    return {k: pose.get(k) for k in keys if k in pose}


def _refine_enabled(args: argparse.Namespace, spec: dict[str, Any], ann: dict[str, Any]) -> bool:
    if getattr(args, "no_refine_corners", False):
        return False
    return bool(spec.get("refine_table_corners", ann.get("refine_table_corners", True)))


def _refine_brief(ref: dict[str, Any] | None) -> dict[str, Any] | None:
    if not ref:
        return None
    return {k: ref.get(k) for k in ("applied", "moved_corners", "max_shift_px", "mean_shift_px",
                                    "area_ratio", "note") if k in ref}


def _ensure_rectified_top(root: str | Path, scene: str, spec: dict[str, Any], ann: dict[str, Any],
                          px_per_cm: float, refine_corners: bool = True) -> tuple[Path, np.ndarray, np.ndarray, Path, dict[str, Any]]:
    input_dir = scene_input_dir(root, scene)
    top_path = _resolve_top_path(input_dir)
    wdir = ensure_dir(work_dir(root, scene))
    table_shape = spec.get("table_shape", "rect")
    if table_shape == "circle":
        raw_circle = ann.get("top_circle")
        if not raw_circle:
            raise ValueError(
                f"圆形桌面缺少 top_circle 标注（{annotations_path(root, scene)}）。请先运行：\n"
                f"  python -m tabletop_pipeline.annotate circle --scene {scene} --image top\n"
                f"或 set-circle --center cx,cy --radius r / --ellipse cx,cy,ra,rb,angle / --points \"x,y;...\"。")
        img = imread_unicode(top_path)
        ellipse = parse_ellipse_annotation(raw_circle, (img.shape[1], img.shape[0]))
        print(f"[top] 圆形桌面椭圆: center=({ellipse['center_px'][0]:.1f},{ellipse['center_px'][1]:.1f}) "
              f"semi=({ellipse['semi_axes_px'][0]:.1f},{ellipse['semi_axes_px'][1]:.1f}) "
              f"angle={ellipse['angle_deg']:.1f}°")
        H = None
        method = "circle_ellipse_affine"
        top_pose: dict[str, Any] | None = None
        az = float(ann.get("top_camera_azimuth_deg", spec.get("top_camera_azimuth_deg", 0.0)) or 0.0)
        try:
            top_pose = solve_circle_camera_pose(
                top_path, raw_circle, spec["table_cm"], spec.get("camera"),
                prefer="top", azimuth_deg=az, max_accept_px=4.0)
            print(f"[top] 圆形桌面相机反解: valid={top_pose.get('valid')} "
                  f"boundary mean={top_pose.get('reprojection_mean_px')} px "
                  f"max={top_pose.get('reprojection_max_px')} px")
            if top_pose.get("valid") and float(top_pose.get("reprojection_mean_px", 1e9)) <= 4.0:
                H = table_homography_from_pose(top_pose)
                method = "circle_ellipse_pose"
            else:
                print("[top] 提示：圆形俯拍椭圆反解误差较大，回退仿射椭圆归一化校正。")
        except Exception as e:
            print(f"[top] 提示：圆形俯拍位姿反解失败（{e}），回退仿射椭圆归一化校正。")
        if H is None:
            H = homography_ellipse_to_table(ellipse, spec["table_cm"])
        rect, H, _M = rectify_top_image_with_H(img, H, spec["table_cm"], px_per_cm)
        rect_path = wdir / "top_rectified.png"
        imwrite_unicode(rect_path, rect)
        top_comp = {
            "table_shape": "circle",
            "ellipse": ellipse,
            "method": method,
            "calibration": _circle_pose_brief(top_pose),
            "corners_px": None,
            "missing_index": None,
            "boundary_mean_px": top_pose.get("reprojection_mean_px") if top_pose else None,
            "boundary_max_px": top_pose.get("reprojection_max_px") if top_pose else None,
        }
        save_json(wdir / "top_homography.json", {
            "table_shape": "circle",
            "H_img_to_world_cm": H,
            "table_cm": spec["table_cm"],
            "table_diameter_cm": spec.get("table_diameter_cm", spec["table_cm"][0]),
            "px_per_cm": px_per_cm,
            "ellipse": ellipse,
            "method": method,
            "calibration": top_comp["calibration"],
        })
        if top_pose is not None:
            save_json(wdir / "top_circle_calibration.json", {
                **pose_for_output_json(top_pose),
                "ellipse_observed": ellipse,
            })
        print(f"[top] 圆形桌面俯拍校正: method={method}")
        return top_path, rect, H, rect_path, top_comp

    corners_raw = ann.get("top_corners")
    if not corners_raw:
        raise ValueError(
            f"annotations 缺少 top_corners（{annotations_path(root, scene)}）。请先运行：\n"
            f"  python -m tabletop_pipeline.annotate corners --scene {scene} --image top\n"
            f"或使用 set-corners 直接写入四角像素坐标（被遮挡的一角可写 null 并配 top_missing_corner）。")
    top_comp = _complete_corners(
        top_path, corners_raw, spec["table_cm"], spec.get("camera"),
        missing_index=ann.get("top_missing_corner"), prefer="top")
    corners = top_comp["corners_px"]
    if top_comp.get("missing_index") is not None:
        print(f"[top] 由 3 个可见角恢复缺失角 #{top_comp['missing_index']}："
              f"method={top_comp.get('method')} confidence={top_comp.get('confidence')} "
              f"ambiguous={top_comp.get('ambiguous')}")
        if top_comp.get("note"):
            print(f"[top] 说明：{top_comp['note']}")
    img = imread_unicode(top_path)
    top_refine = None
    if refine_corners:
        top_refine = refine_quad_corners_from_edges(img, corners)
        if top_refine.get("applied"):
            corners = np.asarray(top_refine["corners_px"], dtype=np.float64)
            top_comp["corners_px"] = corners.tolist()
        save_json(wdir / "top_corner_refinement.json", top_refine)
        print(f"[top] 角点边缘精修: applied={top_refine.get('applied')} "
              f"moved={top_refine.get('moved_corners')} "
              f"max_shift={top_refine.get('max_shift_px', 0.0):.2f}px "
              f"mean={top_refine.get('mean_shift_px', 0.0):.2f}px")
    rect, H, _M = rectify_top_image(img, corners, spec["table_cm"], px_per_cm)
    rect_path = wdir / "top_rectified.png"
    imwrite_unicode(rect_path, rect)
    save_json(wdir / "top_homography.json", {
        "table_shape": "rect",
        "H_img_to_world_cm": H, "table_cm": spec["table_cm"],
        "px_per_cm": px_per_cm, "corners_px": corners,
        "corner_completion": _completion_brief(top_comp),
        "corner_refinement": _refine_brief(top_refine),
    })
    if top_comp.get("missing_index") is not None:
        save_json(wdir / "top_corner_completion.json", _completion_brief(top_comp))
    top_comp["table_shape"] = "rect"
    top_comp["ellipse"] = None
    top_comp["corner_refinement"] = _refine_brief(top_refine)
    return top_path, rect, H, rect_path, top_comp


def cmd_prepare(args: argparse.Namespace) -> int:
    root = Path(args.root)
    scene = args.scene
    spec, spec_path = _load_spec(root, scene, args.spec)
    ann = load_annotations(root, scene)
    _apply_table_geometry(spec, ann, "prepare")
    top_path, rect, H, rect_path, top_comp = _ensure_rectified_top(
        root, scene, spec, ann, args.px_per_cm,
        refine_corners=_refine_enabled(args, spec, ann))
    wdir = ensure_dir(work_dir(root, scene))
    pdir = ensure_dir(process_dir(root, scene))

    detections: list[dict[str, Any]] = []
    if not args.no_yolo:
        models_dir = Path(args.models_dir) if args.models_dir else (root / "models")
        mp = resolve_model_path(args.model, models_dir, prefer_seg=not args.det_only)
        if mp is None:
            print(f"[prepare] 警告：找不到本地 YOLO 权重（{models_dir}），跳过自动检测；可用 --no-yolo 或补标。")
        else:
            print(f"[prepare] 运行 YOLO: {mp.name} (conf={args.conf}, imgsz={getattr(args, 'imgsz', 1280)}) ...")
            detections = detect_objects(top_path, mp, conf=args.conf, iou=0.5, device=args.device,
                                        imgsz=getattr(args, "imgsz", 1280))
    save_json(wdir / "detections.json", detections)

    # 过程可视化
    imwrite_unicode(pdir / "01_rectified_top.jpg", resize_max(rect, 1400), quality=92)
    draw_detections(top_path, detections, pdir / "02_detections.jpg",
                    manual_boxes=ann.get("manual_boxes"), corners_px=top_comp.get("corners_px"),
                    completed_corner_indices=[top_comp["missing_index"]] if top_comp.get("missing_index") is not None else None,
                    table_circle_px=top_comp.get("ellipse") if top_comp.get("table_shape") == "circle" else None)

    def _brief(d):
        return {k: v for k, v in d.items() if k != "mask_polygon"} | {"has_mask": d.get("mask_polygon") is not None}

    print(f"[prepare] 场景 {scene}: 检测到 {len(detections)} 个候选物体"
          f"（人工补标 {len(ann.get('manual_boxes', []))} 个）")
    for d in detections:
        print(f"   - {d['class_name']} -> {d['semantic']}  conf={d['confidence']:.2f}  "
              f"bbox={[round(v, 1) for v in d['bbox']]}  mask={d['mask_polygon'] is not None}")
    save_json(wdir / "detections_brief.json", [_brief(d) for d in detections])
    print(f"[prepare] 输出: {wdir}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    root = Path(args.root)
    scene = args.scene
    spec, spec_path = _load_spec(root, scene, args.spec)
    ann = load_annotations(root, scene)
    _apply_table_geometry(spec, ann, "build")
    input_dir = scene_input_dir(root, scene)
    wdir = ensure_dir(work_dir(root, scene))
    pdir = ensure_dir(process_dir(root, scene))

    top_path, rect_top, H, _rect_path, top_comp = _ensure_rectified_top(
        root, scene, spec, ann, args.px_per_cm,
        refine_corners=_refine_enabled(args, spec, ann))
    if top_comp.get("missing_index") is not None or (top_comp.get("corner_refinement") or {}).get("applied"):
        # 内存中使用补全/精修后的四角，供检测叠加图/后续步骤统一使用（不写回源 annotations）
        ann = {**ann, "top_corners": top_comp["corners_px"]}
    det_path = wdir / "detections.json"
    detections = load_json(det_path) if det_path.exists() else []
    if not detections:
        print("[build] 提示：未加载到 YOLO 检测结果（work/<scene>/detections.json），仅使用人工补标/规格兜底。")

    # 相机位姿：先于布局求解，使 view1 单视图度量（高度/底面轮廓）可参与布局尺寸确定。
    table_shape = spec.get("table_shape", "rect")
    view1_path = _resolve_view1_path(input_dir)
    camera_pose = None
    camera_metrics = None
    view1_comp = None
    view1_circle_ellipse = None
    view1_metrology: dict[str, Any] = {"heights": {}, "footprints": {}, "warnings": []}
    if table_shape == "circle":
        if view1_path is not None and ann.get("view1_circle"):
            try:
                v1_size = image_size(view1_path)
                view1_circle_ellipse = parse_ellipse_annotation(ann.get("view1_circle"), v1_size)
                az = float(ann.get("view1_camera_azimuth_deg",
                                   spec.get("view1_camera_azimuth_deg", 0.0)) or 0.0)
                camera_pose = solve_circle_camera_pose(
                    view1_path, ann.get("view1_circle"), spec["table_cm"], spec.get("camera"),
                    eval_points=ann.get("eval_points"), prefer="oblique", azimuth_deg=az)
                ctr = view1_circle_ellipse["center_px"]
                sa = view1_circle_ellipse["semi_axes_px"]
                print(f"[view1] 圆形桌面椭圆: center=({ctr[0]:.1f},{ctr[1]:.1f}) "
                      f"semi=({sa[0]:.1f},{sa[1]:.1f}) angle={view1_circle_ellipse['angle_deg']:.1f}°")
                cc = [float(v) for v in camera_pose.get("camera_center_cm", [0.0, 0.0, 0.0])]
                print(f"[view1] 相机位置 (cm)=({cc[0]:.2f},{cc[1]:.2f},{cc[2]:.2f}) "
                      f"边界重投影 mean={camera_pose.get('reprojection_mean_px', 0.0):.3f}px "
                      f"max={camera_pose.get('reprojection_max_px', 0.0):.3f}px valid={camera_pose.get('valid')}")
                save_json(wdir / "view1_circle_calibration.json", {
                    **pose_for_output_json(camera_pose),
                    "ellipse_observed": view1_circle_ellipse,
                })
                if not camera_pose.get("valid"):
                    print(f"[view1] 警告：圆形桌面相机标定未通过（{camera_pose.get('reason')}），回退默认兜底相机，请人工核对桌沿标注/焦距。")
                    camera_pose = None
            except Exception as e:
                print(f"[build] 圆形桌面 view1 相机标定失败: {e}")
                camera_pose = None
        elif view1_path is not None:
            print("[build] 提示：圆形桌面缺少 view1_circle 标注，使用默认兜底相机（不计算重投影误差）。")
    elif view1_path is not None and ann.get("view1_corners"):
        view1_comp = _complete_corners(
            view1_path, ann.get("view1_corners"), spec["table_cm"], spec.get("camera"),
            missing_index=ann.get("view1_missing_corner"), prefer="oblique",
            roll_prior_deg=float(ann.get("view1_camera_roll_deg", 0.0) or 0.0))
        view1_corners = view1_comp["corners_px"]
        if view1_comp.get("missing_index") is not None:
            save_json(wdir / "view1_corner_completion.json", _completion_brief(view1_comp))
            print(f"[view1] 由 3 个可见角恢复缺失角 #{view1_comp['missing_index']}："
                  f"method={view1_comp.get('method')} confidence={view1_comp.get('confidence')} "
                  f"ambiguous={view1_comp.get('ambiguous')}")
            if view1_comp.get("note"):
                print(f"[view1] 说明：{view1_comp['note']}")
            ann = {**ann, "view1_corners": view1_corners}
        view1_refine = None
        if _refine_enabled(args, spec, ann):
            try:
                v1_img = imread_unicode(view1_path)
                view1_refine = refine_quad_corners_from_edges(v1_img, view1_corners)
                if view1_refine.get("applied"):
                    view1_corners = np.asarray(view1_refine["corners_px"], dtype=np.float64)
                    view1_comp["corners_px"] = view1_corners.tolist()
                    ann = {**ann, "view1_corners": view1_corners}
                save_json(wdir / "view1_corner_refinement.json", view1_refine)
                print(f"[view1] 角点边缘精修: applied={view1_refine.get('applied')} "
                      f"moved={view1_refine.get('moved_corners')} "
                      f"max_shift={view1_refine.get('max_shift_px', 0.0):.2f}px "
                      f"mean={view1_refine.get('mean_shift_px', 0.0):.2f}px")
            except Exception as e:
                print(f"[view1] 提示：角点边缘精修跳过（{e}）")
        view1_comp["corner_refinement"] = _refine_brief(view1_refine)
        camera_pose = solve_camera_pose(view1_path, view1_corners, spec["table_cm"],
                                        spec.get("camera"), eval_points=ann.get("eval_points"))
        if not camera_pose.get("valid"):
            print(f"[view1] 警告：矩形桌面相机标定未通过（{camera_pose.get('reason', 'invalid')}），回退默认兜底相机。")
            save_json(wdir / "camera.json", pose_for_output_json(camera_pose))
            camera_pose = None

    if camera_pose is not None and view1_path is not None:
        save_json(wdir / "camera.json", pose_for_output_json(camera_pose))
        camera_metrics = {
            "image": view1_path.name,
            "image_size": camera_pose["image_size"],
            "intrinsics": camera_pose["intrinsics"],
            "camera_metadata": camera_pose["camera_metadata"],
            "camera_center_cm": [float(v) for v in camera_pose["camera_center_cm"]],
            "reprojection_mean_px": camera_pose["reprojection_mean_px"],
            "reprojection_rmse_px": camera_pose["reprojection_rmse_px"],
            "reprojection_max_px": camera_pose["reprojection_max_px"],
            "corner_errors_px": camera_pose.get("corner_errors_px"),
            "eval_points": camera_pose.get("eval_points", []),
            "eval_mean_px": camera_pose.get("eval_mean_px"),
            "eval_max_px": camera_pose.get("eval_max_px"),
            "roll_error_deg": camera_pose["roll_error_deg"],
            "camera_valid": camera_pose["valid"],
            "camera_in_front_of_table": camera_pose["camera_in_front_of_table"],
            "calibration_type": camera_pose.get("calibration_type", "solvePnP_rect_corners"),
            "view1_corner_completion": _completion_brief(view1_comp) if table_shape != "circle" else None,
            "view1_corner_refinement": _refine_brief(view1_comp.get("corner_refinement"))
            if table_shape != "circle" else None,
        }
        if table_shape == "circle":
            camera_metrics.update({
                "boundary_errors_px": camera_pose.get("boundary_errors_px"),
                "ellipse_observed": view1_circle_ellipse or camera_pose.get("ellipse_observed"),
                "ellipse_predicted": camera_pose.get("ellipse_predicted"),
                "azimuth_deg": camera_pose.get("azimuth_deg", 0.0),
            })
        save_json(pdir / "camera_metrics.json", camera_metrics)
        view1_metrology = measure_view1_objects(ann, camera_pose)
        if view1_metrology.get("heights") or view1_metrology.get("footprints"):
            save_json(wdir / "view1_metrology.json", view1_metrology)
            for oid, hr in view1_metrology.get("heights", {}).items():
                if hr.get("ok"):
                    print(f"[view1] 单视图高度 {oid}: {hr['height_cm']:.2f}cm "
                          f"(残差 {hr['reprojection_error_px']:.2f}px)")
            for oid, fp in view1_metrology.get("footprints", {}).items():
                print(f"[view1] 底面单应反投影 {oid}: {fp['width_cm']:.1f}×{fp['depth_cm']:.1f}cm")
        for w in view1_metrology.get("warnings", []):
            print(f"[view1] 提示: {w}")
    elif table_shape != "circle" and view1_comp is None:
        print("[build] 提示：未找到 view1_corners，使用默认兜底相机（不计算重投影误差）。")

    spec_dir = spec_path.parent
    layout = solve_layout(spec, detections, ann, H, input_root=root / "01_采集与原始资产",
                          spec_dir=spec_dir, rect_top_bgr=rect_top,
                          table_px_per_cm=args.px_per_cm,
                          view1_metrology=view1_metrology if (view1_metrology.get("heights")
                                                             or view1_metrology.get("footprints")) else None)
    save_json(wdir / "layout.json", layout)

    # 清除桌面纹理中的物体/阴影残影（TabletopGen 风格：先把物体从桌面图移除再贴回桌面）
    desk_clean_info: dict[str, Any] = {"used": False}
    desk_texture = rect_top
    if bool(spec.get("clean_desk_texture", True)):
        desk_texture, desk_mask, desk_clean_info = synthesize_clean_tabletop(
            rect_top, layout, ann, detections, H, spec["table_cm"], args.px_per_cm)
    save_json(wdir / "desk_texture_clean.json", desk_clean_info)

    # 导出 Dandelion 场景
    out_scene = scene_output_dir(root, scene)
    view1_aspect = None
    if view1_path is not None:
        w, h = image_size(view1_path)
        view1_aspect = w / float(h)
    max_faces = int(spec.get("max_faces_per_object", 12000))
    build_report = export_scene_dir(
        layout=layout, spec=spec, output_dir=out_scene, rect_top_bgr=rect_top,
        table_cm=spec["table_cm"], px_per_cm=args.px_per_cm, annotations=ann,
        scene_input_dir=input_dir, input_root=root / "01_采集与原始资产",
        camera_pose=camera_pose, view1_aspect=view1_aspect, max_faces=max_faces,
        desk_texture_bgr=desk_texture)

    # ---------------- 过程可视化 ----------------
    imwrite_unicode(pdir / "01_rectified_top.jpg", resize_max(rect_top, 1400), quality=92)
    if desk_clean_info.get("used"):
        imwrite_unicode(pdir / "01b_desk_texture_clean.jpg", resize_max(desk_texture, 1400), quality=92)
        vis_mask = rect_top.copy()
        vis_mask[desk_mask > 0] = (
            vis_mask[desk_mask > 0].astype(np.float32) * 0.45 + np.array([40, 40, 230], np.float32) * 0.55
        ).astype(np.uint8)
        imwrite_unicode(pdir / "01c_desk_texture_mask.jpg", resize_max(vis_mask, 1400), quality=90)
    draw_detections(
        top_path, detections, pdir / "02_detections.jpg",
        manual_boxes=ann.get("manual_boxes"),
        corners_px=ann.get("top_corners") if table_shape != "circle" else None,
        completed_corner_indices=[top_comp["missing_index"]] if top_comp.get("missing_index") is not None else None,
        table_circle_px=top_comp.get("ellipse") if table_shape == "circle" else None)
    draw_layout_topview(layout, pdir / "03_layout_topview.png")
    if camera_pose is not None and view1_path is not None:
        v1_completed = [view1_comp["missing_index"]] if view1_comp and view1_comp.get("missing_index") is not None else None
        v1_corners_clicked = ann.get("view1_corners") if table_shape != "circle" else None
        draw_camera_overlay(view1_path, camera_pose, layout,
                            pdir / "04_camera_reprojection.jpg",
                            table_cm=spec["table_cm"],
                            corners_clicked_px=v1_corners_clicked, show_layout=False,
                            completed_corner_indices=v1_completed,
                            table_shape=table_shape,
                            table_circle_px=view1_circle_ellipse)
        draw_camera_overlay(view1_path, camera_pose, layout,
                            pdir / "05_layout_on_view1.jpg",
                            table_cm=spec["table_cm"],
                            corners_clicked_px=v1_corners_clicked, show_layout=True,
                            completed_corner_indices=v1_completed,
                            table_shape=table_shape,
                            table_circle_px=view1_circle_ellipse)
        if camera_pose.get("eval_points"):
            draw_eval_points(view1_path, camera_pose, pdir / "06_eval_points.jpg")
    tex_items = [(o.get("id", ""), out_scene / o["texture"])
                 for o in build_report.get("objects", []) if o.get("texture")]
    draw_textures_preview(tex_items, pdir / "07_textures_preview.png")
    render_scene_preview(out_scene, pdir / "08_textured_preview.png")

    # ---------------- 校验 ----------------
    validation = None
    if not args.skip_validate:
        validation = validate_scene_dir(out_scene, layout=layout,
                                        expected_objects=len(layout["objects"]) + 1)
        save_json(wdir / "validation.json", validation)
        save_json(pdir / "validation.json", validation)

    # ---------------- 汇总报告 ----------------
    summary = {
        "scene": scene,
        "spec_file": str(spec_path),
        "output_scene_dir": str(out_scene),
        "process_dir": str(pdir),
        "table_cm": spec["table_cm"],
        "table_shape": table_shape,
        "table_diameter_cm": spec.get("table_diameter_cm"),
        "objects": [
            {k: o.get(k) for k in (
                "id", "label", "shape", "is_external", "center_xz_cm", "base_y_cm", "height_cm",
                "width_cm", "depth_cm", "collision_width_cm", "collision_depth_cm", "collision_shape", "yaw_deg",
                "height_source", "footprint_source", "measured_from", "silhouette_fit",
                "needs_review", "adjustments_cm", "on_top_of")}
            for o in layout["objects"]
        ],
        "layout_warnings": layout.get("warnings", []),
        "collisions_remaining": layout.get("collisions_remaining", []),
        "unmatched_detections": layout.get("unmatched_detections", []),
        "build_summary": {
            "total_objects": build_report["total_objects"],
            "total_faces": build_report["total_faces"],
            "camera_source": build_report["camera_source"],
            "objects": [
                {k: o.get(k) for k in ("id", "file", "source", "shape", "faces", "texture",
                                       "height_cm", "footprint_cm", "warnings")}
                for o in build_report["objects"]
            ],
            "warnings": build_report["warnings"],
        },
        "camera_metrics": camera_metrics,
        "desk_texture_clean": desk_clean_info,
        "validation": validation,
    }
    save_json(pdir / "layout_report.json", summary)

    print(f"[build] 场景 {scene} 已导出: {out_scene}")
    print(f"[build] 物体 {len(layout['objects'])} 个（+桌面），总面数 {build_report['total_faces']}，"
          f"相机来源: {build_report['camera_source']}")
    if camera_metrics is not None:
        print(f"[build] 相机重投影误差: mean={camera_metrics['reprojection_mean_px']:.3f}px "
              f"rmse={camera_metrics['reprojection_rmse_px']:.3f}px "
              f"max={camera_metrics['reprojection_max_px']:.3f}px; roll误差={camera_metrics['roll_error_deg']:.3f}°")
        if camera_metrics.get("eval_mean_px") is not None:
            print(f"[build] 留出验证点误差: mean={camera_metrics['eval_mean_px']:.3f}px "
                  f"max={camera_metrics['eval_max_px']:.3f}px")
    for w in layout.get("warnings", []):
        print(f"[build] 警告: {w}")
    if validation is not None:
        status = "PASS" if validation["ok"] else "FAIL"
        print(f"[build] 校验: {status}  (errors={len(validation['errors'])}, warnings={len(validation['warnings'])})")
        for e in validation["errors"]:
            print(f"   [ERROR] {e}")
        for w in validation["warnings"][:10]:
            print(f"   [WARN] {w}")
    print(f"[build] 过程图与报告: {pdir}")
    return 0 if (validation is None or validation["ok"]) else 2


def cmd_validate(args: argparse.Namespace) -> int:
    root = Path(args.root)
    out_scene = scene_output_dir(root, args.scene)
    layout = load_json_if_exists(work_dir(root, args.scene) / "layout.json")
    expected = (len(layout["objects"]) + 1) if layout else None
    res = validate_scene_dir(out_scene, layout=layout, expected_objects=expected)
    print(f"校验 {out_scene}: {'PASS' if res['ok'] else 'FAIL'}")
    for e in res["errors"]:
        print(f"  [ERROR] {e}")
    for w in res["warnings"]:
        print(f"  [WARN] {w}")
    print(f"汇总: {res['summary']}")
    return 0 if res["ok"] else 2


def cmd_all(args: argparse.Namespace) -> int:
    args.no_yolo = getattr(args, "no_yolo", False)
    args.det_only = getattr(args, "det_only", False)
    args.model = getattr(args, "model", None)
    args.models_dir = getattr(args, "models_dir", None)
    args.conf = getattr(args, "conf", 0.25)
    args.imgsz = getattr(args, "imgsz", 1280)
    args.device = getattr(args, "device", None)
    args.spec = getattr(args, "spec", None)
    rc = cmd_prepare(args)
    if rc != 0:
        return rc
    return cmd_build(args)


def cmd_init(args: argparse.Namespace) -> int:
    root = Path(args.root)
    scene = args.scene
    sdir = ensure_dir(scene_input_dir(root, scene))
    ensure_dir(annotations_path(root, scene).parent)
    ensure_dir(output_root(root))
    ann_p = annotations_path(root, scene)
    if not ann_p.exists():
        save_json(ann_p, load_annotations(root, scene))
    sp = scene_input_dir(root, scene) / "objects_spec.json"
    if not sp.exists():
        table_vals = [float(v) for v in args.table.split(",")]
        table_shape = getattr(args, "table_shape", "rect") or "rect"
        spec = {
            "scene": scene,
            "table_shape": table_shape,
            "table_cm": table_vals,
            "table_height_cm": 75.0,
            "scale_reference": "桌面长宽实测或 A4 纸（21.0×29.7 cm）标定",
            "camera": {"focal_mm_35": 26.0},
            "objects": [
                {"id": "laptop", "label": "laptop", "source": "procedural", "shape": "laptop",
                 "thickness_cm": 1.8, "scale_basis": "2D 框 + 俯拍单应性映射"},
                {"id": "book1", "label": "book", "source": "procedural", "shape": "book",
                 "thickness_cm": 2.0, "scale_basis": "2D 框 + 俯拍单应性映射"},
                {"id": "phone", "label": "phone", "source": "procedural", "shape": "phone",
                 "thickness_cm": 0.8, "scale_basis": "2D 框 + 俯拍单应性映射"},
                {"id": "mug", "label": "mug", "source": "tripo3d", "model_file": "assets_raw/mug/mug.obj",
                 "scale_basis": "异形资产，由俯拍 2D 框长边定尺度"},
            ],
        }
        if str(table_shape).lower() == "circle":
            spec["table_diameter_cm"] = float(table_vals[0])
            if len(table_vals) >= 2 and abs(table_vals[0] - table_vals[1]) > 1e-6:
                spec["table_cm"] = [float(table_vals[0]), float(table_vals[0]),
                                    float(table_vals[2]) if len(table_vals) >= 3 else 3.0]
        save_json(sp, spec)
    print(f"[init] 场景目录: {sdir}")
    print(f"[init] 标注文件: {ann_p}")
    print(f"[init] 规格文件: {sp}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tabletop_pipeline", description="桌面场景生成 B 部分管线")
    ap.add_argument("--root", default=str(default_root()), help="工作根目录（含 01_采集与原始资产 / 02_导出场景与过程图）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--root", default=argparse.SUPPRESS, help="工作根目录")
        p.add_argument("--scene", required=True, help="场景名，如 main_desk / generalize_desk")
        p.add_argument("--spec", default=None, help="objects_spec.json 路径（默认按团队目录约定自动查找）")

    def add_prepare_args(p):
        p.add_argument("--px-per-cm", type=float, default=8.0, help="俯视校正分辨率（像素/cm），默认 8")
        p.add_argument("--conf", type=float, default=0.25, help="YOLO 置信度阈值")
        p.add_argument("--imgsz", type=int, default=1280,
                       help="YOLO 推理分辨率（默认 1280；大图缩到 640 易漏检小目标/显示器/键盘）")
        p.add_argument("--model", default=None, help="YOLO 权重路径（默认 models/yolov8n-seg.pt，其次 yolov8n.pt）")
        p.add_argument("--models-dir", default=None, help="权重目录（默认 <root>/models）")
        p.add_argument("--det-only", action="store_true", help="只用检测权重（不用 seg）")
        p.add_argument("--no-yolo", action="store_true", help="不跑 YOLO（仅人工补标/规格兜底）")
        p.add_argument("--device", default=None, help="ultralytics device，如 cpu / 0")
        p.add_argument("--no-refine-corners", action="store_true",
                       help="关闭桌边直线鲁棒角点精修（默认开启；圆角/被遮挡角时由边线交点恢复虚拟尖角）")

    p = sub.add_parser("prepare", help="校正俯拍 + YOLO 检测 + 生成检测过程图")
    add_common(p); add_prepare_args(p)

    p = sub.add_parser("build", help="布局求解 + 相机 solvePnP + 导出场景 + 可视化 + 校验")
    add_common(p)
    p.add_argument("--px-per-cm", type=float, default=8.0)
    p.add_argument("--skip-validate", action="store_true")
    p.add_argument("--no-refine-corners", action="store_true",
                   help="关闭桌边直线鲁棒角点精修（默认开启）")

    p = sub.add_parser("all", help="prepare + build")
    add_common(p); add_prepare_args(p)
    p.add_argument("--skip-validate", action="store_true")

    p = sub.add_parser("validate", help="校验已导出场景")
    add_common(p)

    p = sub.add_parser("init", help="初始化场景输入目录与模板文件")
    p.add_argument("--root", default=argparse.SUPPRESS)
    p.add_argument("--scene", required=True)
    p.add_argument("--table", default="120,60,3", help="桌面长,宽,厚 cm（圆形桌面给 直径,直径,厚 或 --table-shape circle）")
    p.add_argument("--table-shape", choices=["rect", "circle"], default="rect", help="桌面形状（默认矩形）")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        return cmd_prepare(args)
    if args.cmd == "build":
        return cmd_build(args)
    if args.cmd == "all":
        return cmd_all(args)
    if args.cmd == "validate":
        return cmd_validate(args)
    if args.cmd == "init":
        return cmd_init(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())