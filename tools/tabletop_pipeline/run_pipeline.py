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
from .camera import pose_for_output_json, solve_camera_pose
from .detect import detect_objects, resolve_model_path
from .export_scene import export_scene_dir
from .homography import rectify_top_image
from .io_utils import ensure_dir, imwrite_unicode, imread_unicode, load_json, load_json_if_exists, save_json
from .layout import solve_layout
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


def _ensure_rectified_top(root: str | Path, scene: str, spec: dict[str, Any], ann: dict[str, Any],
                          px_per_cm: float) -> tuple[Path, np.ndarray, np.ndarray, Path]:
    input_dir = scene_input_dir(root, scene)
    top_path = _resolve_top_path(input_dir)
    corners = ann.get("top_corners")
    if not corners or len(corners) != 4:
        raise ValueError(
            f"annotations 缺少 top_corners（{annotations_path(root, scene)}）。请先运行：\n"
            f"  python -m tabletop_pipeline.annotate corners --scene {scene} --image top\n"
            f"或使用 set-corners 直接写入四角像素坐标。")
    img = imread_unicode(top_path)
    rect, H, _M = rectify_top_image(img, corners, spec["table_cm"], px_per_cm)
    wdir = ensure_dir(work_dir(root, scene))
    rect_path = wdir / "top_rectified.png"
    imwrite_unicode(rect_path, rect)
    save_json(wdir / "top_homography.json", {"H_img_to_world_cm": H, "table_cm": spec["table_cm"],
                                             "px_per_cm": px_per_cm, "corners_px": corners})
    return top_path, rect, H, rect_path


def cmd_prepare(args: argparse.Namespace) -> int:
    root = Path(args.root)
    scene = args.scene
    spec, spec_path = _load_spec(root, scene, args.spec)
    ann = load_annotations(root, scene)
    top_path, rect, H, rect_path = _ensure_rectified_top(root, scene, spec, ann, args.px_per_cm)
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
                    manual_boxes=ann.get("manual_boxes"), corners_px=ann.get("top_corners"))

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
    input_dir = scene_input_dir(root, scene)
    wdir = ensure_dir(work_dir(root, scene))
    pdir = ensure_dir(process_dir(root, scene))

    top_path, rect_top, H, _rect_path = _ensure_rectified_top(root, scene, spec, ann, args.px_per_cm)
    det_path = wdir / "detections.json"
    detections = load_json(det_path) if det_path.exists() else []
    if not detections:
        print("[build] 提示：未加载到 YOLO 检测结果（work/<scene>/detections.json），仅使用人工补标/规格兜底。")

    spec_dir = spec_path.parent
    layout = solve_layout(spec, detections, ann, H, input_root=root / "01_采集与原始资产",
                          spec_dir=spec_dir, rect_top_bgr=rect_top,
                          table_px_per_cm=args.px_per_cm)
    save_json(wdir / "layout.json", layout)

    # 清除桌面纹理中的物体/阴影残影（TabletopGen 风格：先把物体从桌面图移除再贴回桌面）
    desk_clean_info: dict[str, Any] = {"used": False}
    desk_texture = rect_top
    if bool(spec.get("clean_desk_texture", True)):
        desk_texture, desk_mask, desk_clean_info = synthesize_clean_tabletop(
            rect_top, layout, ann, detections, H, spec["table_cm"], args.px_per_cm)
    save_json(wdir / "desk_texture_clean.json", desk_clean_info)

    # 相机位姿
    view1_path = _resolve_view1_path(input_dir)
    camera_pose = None
    camera_metrics = None
    if view1_path is not None and ann.get("view1_corners") and len(ann["view1_corners"]) == 4:
        camera_pose = solve_camera_pose(view1_path, ann["view1_corners"], spec["table_cm"],
                                        spec.get("camera"), eval_points=ann.get("eval_points"))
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
            "corner_errors_px": camera_pose["corner_errors_px"],
            "eval_points": camera_pose["eval_points"],
            "eval_mean_px": camera_pose.get("eval_mean_px"),
            "eval_max_px": camera_pose.get("eval_max_px"),
            "roll_error_deg": camera_pose["roll_error_deg"],
            "camera_valid": camera_pose["valid"],
            "camera_in_front_of_table": camera_pose["camera_in_front_of_table"],
        }
        save_json(pdir / "camera_metrics.json", camera_metrics)
    else:
        print("[build] 提示：未找到 view1_corners，使用默认兜底相机（不计算重投影误差）。")

    # 导出 Dandelion 场景
    out_scene = scene_output_dir(root, scene)
    view1_aspect = None
    if view1_path is not None:
        from .camera import image_size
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
    draw_detections(top_path, detections, pdir / "02_detections.jpg",
                    manual_boxes=ann.get("manual_boxes"), corners_px=ann.get("top_corners"))
    draw_layout_topview(layout, pdir / "03_layout_topview.png")
    if camera_pose is not None and view1_path is not None:
        draw_camera_overlay(view1_path, camera_pose, layout,
                            pdir / "04_camera_reprojection.jpg",
                            table_cm=spec["table_cm"],
                            corners_clicked_px=ann.get("view1_corners"), show_layout=False)
        draw_camera_overlay(view1_path, camera_pose, layout,
                            pdir / "05_layout_on_view1.jpg",
                            table_cm=spec["table_cm"],
                            corners_clicked_px=ann.get("view1_corners"), show_layout=True)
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
        "objects": [
            {k: o.get(k) for k in (
                "id", "label", "shape", "is_external", "center_xz_cm", "base_y_cm", "height_cm",
                "width_cm", "depth_cm", "collision_width_cm", "collision_depth_cm", "yaw_deg",
                "footprint_source", "measured_from", "silhouette_fit",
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
        spec = {
            "scene": scene,
            "table_cm": [float(v) for v in args.table.split(",")],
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

    p = sub.add_parser("prepare", help="校正俯拍 + YOLO 检测 + 生成检测过程图")
    add_common(p); add_prepare_args(p)

    p = sub.add_parser("build", help="布局求解 + 相机 solvePnP + 导出场景 + 可视化 + 校验")
    add_common(p)
    p.add_argument("--px-per-cm", type=float, default=8.0)
    p.add_argument("--skip-validate", action="store_true")

    p = sub.add_parser("all", help="prepare + build")
    add_common(p); add_prepare_args(p)
    p.add_argument("--skip-validate", action="store_true")

    p = sub.add_parser("validate", help="校验已导出场景")
    add_common(p)

    p = sub.add_parser("init", help="初始化场景输入目录与模板文件")
    p.add_argument("--root", default=argparse.SUPPRESS)
    p.add_argument("--scene", required=True)
    p.add_argument("--table", default="120,60,3", help="桌面长,宽,厚 cm")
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