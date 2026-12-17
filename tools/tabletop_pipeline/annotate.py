"""交互标注工具（OpenCV GUI）与对应的非交互命令行入口。

交互（需要桌面显示）：
  python -m tabletop_pipeline.annotate corners --scene main_desk --image top
  python -m tabletop_pipeline.annotate corners --scene main_desk --image view1
  python -m tabletop_pipeline.annotate box     --scene main_desk --id tissue_box
  python -m tabletop_pipeline.annotate poly    --scene main_desk --id tissue_box
  python -m tabletop_pipeline.annotate quad    --scene main_desk --name laptop_screen --image view1

非交互（直接写像素坐标，便于远程/脚本/复核）：
  python -m tabletop_pipeline.annotate set-corners --scene main_desk --image top --points "x,y;x,y;x,y;x,y"
  python -m tabletop_pipeline.annotate add-box --scene main_desk --id tissue_box --bbox "x1,y1,x2,y2" --yaw 12
  python -m tabletop_pipeline.annotate add-poly --scene main_desk --id tissue_box --points "x,y;x,y;..." --yaw 12
  python -m tabletop_pipeline.annotate set-quad --scene main_desk --name laptop_screen --src view1.jpg --points "x,y;x,y;x,y;x,y"
  python -m tabletop_pipeline.annotate yaw --scene main_desk --id book1 --deg 12
  python -m tabletop_pipeline.annotate size --scene main_desk --id book1 --cm 21.0,14.8
  python -m tabletop_pipeline.annotate eval --scene main_desk --name cup --xy "px,py" --world-xz "X,Z"
  python -m tabletop_pipeline.annotate show --scene main_desk
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .circle_table import parse_ellipse_annotation
from .io_utils import ensure_dir, load_json_if_exists, save_json
from .workspace import annotations_path, default_root, scene_input_dir


def load_annotations(root: str | Path, scene: str) -> dict[str, Any]:
    p = annotations_path(root, scene)
    data = load_json_if_exists(p)
    if not isinstance(data, dict):
        data = {}
    data.setdefault("scene", scene)
    data.setdefault("top_corners", None)
    data.setdefault("view1_corners", None)
    data.setdefault("top_circle", None)
    data.setdefault("view1_circle", None)
    data.setdefault("manual_boxes", [])
    data.setdefault("manual_polygons", [])
    data.setdefault("object_yaw_deg", {})
    data.setdefault("object_size_cm", {})
    data.setdefault("object_position_cm", {})
    data.setdefault("texture_quads", {})
    data.setdefault("eval_points", [])
    return data


def save_annotations(root: str | Path, scene: str, data: dict[str, Any]) -> Path:
    p = annotations_path(root, scene)
    ensure_dir(p.parent)
    save_json(p, data)
    return p


def _resolve_image(root: str | Path, scene: str, image: str) -> Path:
    p = Path(image)
    if p.is_absolute() and p.exists():
        return p
    base = scene_input_dir(root, scene)
    candidates = [base / image, base / f"{image}.jpg", base / f"{image}.jpeg", base / f"{image}.png"]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"找不到图像 {image}（已尝试 {[str(c) for c in candidates]}）")


def _fit_display(img: np.ndarray, max_w: int = 1440, max_h: int = 920) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = min(1.0, max_w / max(w, 1), max_h / max(h, 1))
    if s >= 1.0:
        return img.copy(), 1.0
    disp = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return disp, s


def _draw_marker(img: np.ndarray, p: tuple[float, float], idx: int, color=(0, 255, 0)) -> None:
    x, y = int(round(p[0])), int(round(p[1]))
    cv2.circle(img, (x, y), 6, color, 2)
    cv2.drawMarker(img, (x, y), color, cv2.MARKER_CROSS, 16, 2)
    cv2.putText(img, str(idx + 1), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(img, str(idx + 1), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def pick_points_interactive(img_bgr: np.ndarray, n_points: int, title: str, hint: str,
                            color=(0, 255, 0), allow_more: bool = False) -> np.ndarray | None:
    """点击拾取 n 个点（原图坐标）。左键添加，右键撤销，Enter/空格确认，Esc 取消。"""
    disp0, scale = _fit_display(img_bgr)
    points: list[tuple[float, float]] = []
    win = title

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if allow_more or len(points) < n_points:
                points.append((x / scale, y / scale))
        elif event == cv2.EVENT_RBUTTONDOWN:
            if points:
                points.pop()

    try:
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    except Exception as e:  # pragma: no cover
        raise RuntimeError(f"无法创建 OpenCV 窗口（无图形界面？请使用 set-* 非交互命令）: {e}")
    cv2.setMouseCallback(win, on_mouse)
    while True:
        canvas = disp0.copy()
        # 顶部提示条
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 44), (30, 30, 30), -1)
        cv2.putText(canvas, f"{hint}  [{len(points)}/{n_points}]  L=添加 R=撤销 Enter=完成 Esc=取消",
                    (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1)
        for i, p in enumerate(points):
            _draw_marker(canvas, (p[0] * scale, p[1] * scale), i, color)
        if len(points) >= 2:
            pts = np.array([[p[0] * scale, p[1] * scale] for p in points], dtype=np.int32)
            closed = len(points) >= (n_points if not allow_more else 3)
            cv2.polylines(canvas, [pts], closed, color, 2)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(25) & 0xFF
        if key == 27:  # Esc
            points = []
            break
        if key in (13, 32):  # Enter / Space
            if len(points) == n_points or (allow_more and len(points) >= 1):
                break
        if key in (8, 127):  # Backspace
            if points:
                points.pop()
    cv2.destroyWindow(win)
    cv2.waitKey(1)
    if len(points) < (n_points if not allow_more else 1):
        return None
    return np.asarray(points, dtype=np.float64)


def pick_box_interactive(img_bgr: np.ndarray, title: str) -> list[float] | None:
    """两点确定一个检测框（左上、右下）。"""
    pts = pick_points_interactive(img_bgr, 2, title,
                                  "点击框的两个对角（建议左上→右下）", color=(255, 0, 255))
    if pts is None:
        return None
    x1, x2 = float(min(pts[0, 0], pts[1, 0])), float(max(pts[0, 0], pts[1, 0]))
    y1, y2 = float(min(pts[0, 1], pts[1, 1])), float(max(pts[0, 1], pts[1, 1]))
    return [x1, y1, x2, y2]


def _parse_points(s: str) -> list[list[float]]:
    pts: list[list[float]] = []
    for k, part in enumerate(s.replace("\n", ";").split(";")):
        part = part.strip()
        if not part:
            continue
        vals = part.replace(",", " ").split()
        if len(vals) < 2:
            raise ValueError(f'第 {k + 1} 个点 "{part}" 需要 "x,y" 两个坐标')
        try:
            pts.append([float(vals[0]), float(vals[1])])
        except ValueError as e:
            raise ValueError(f'第 {k + 1} 个点 "{part}" 含非数值坐标') from e
    for x, y in pts:
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError("点坐标含 NaN/Inf")
    return pts


def _corner_key(image: str) -> tuple[str, str]:
    """返回 (annotations 键, 显示名)。"""
    stem = Path(image).stem.lower()
    if stem.startswith("top"):
        return "top_corners", "top"
    if stem.startswith("view1"):
        return "view1_corners", "view1"
    raise ValueError("桌面四角只支持 top / view1 图像（文件名需以 top / view1 开头）")


def _circle_key(image: str) -> tuple[str, str]:
    stem = Path(image).stem.lower()
    if stem.startswith("top"):
        return "top_circle", "top"
    if stem.startswith("view1"):
        return "view1_circle", "view1"
    raise ValueError("圆形桌面标注只支持 top / view1 图像（文件名需以 top / view1 开头）")


CORNER_HINT_TOP = "按顺序点击桌面四角：左上(后左) → 右上(后右) → 右下(前右) → 左下(前左)"
CORNER_HINT_VIEW1 = "按顺序点击桌面四角：远左(后左) → 远右(后右) → 近右(前右) → 近左(前左)"
CIRCLE_HINT_TOP = "沿圆形桌沿均匀点击至少 5 点（建议 8~12 点，Enter 完成）"
CIRCLE_HINT_VIEW1 = "沿斜视图中圆形桌沿（椭圆边界）均匀点击至少 5 点（建议 8~12 点，Enter 完成）"
QUAD_HINT = "按顺序点击四边形四角：左上 → 右上 → 右下 → 左下"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="tabletop_pipeline 交互/非交互标注工具")
    ap.add_argument("--root", default=str(default_root()), help="工作根目录（含 01_采集与原始资产）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default=argparse.SUPPRESS, help="工作根目录")
    common.add_argument("--scene", required=True, help="场景名，如 main_desk / generalize_desk")

    sp = sub.add_parser("corners", parents=[common], help="交互点击桌面四角")
    sp.add_argument("--image", default="top", help="top 或 view1（或图像路径）")

    sp = sub.add_parser("set-corners", parents=[common], help="非交互写入桌面四角（可只给 3 点 + --missing）")
    sp.add_argument("--image", default="top")
    sp.add_argument("--points", required=True, help='像素坐标 "x1,y1;x2,y2;x3,y3;x4,y4"（--missing 时给 3 点）')
    sp.add_argument("--missing", type=int, default=None, choices=[0, 1, 2, 3],
                    help="被遮挡角序号 0=后左 1=后右 2=前右 3=前左；将写入 null 与 <image>_missing_corner")

    sp = sub.add_parser("circle", parents=[common], help="交互点击圆形桌沿（≥5 点拟合椭圆）")
    sp.add_argument("--image", default="top", help="top 或 view1")

    sp = sub.add_parser("set-circle", parents=[common], help="非交互写入圆形桌面椭圆标注")
    sp.add_argument("--image", default="top", help="top 或 view1")
    sp.add_argument("--center", default=None, help='圆心像素 "cx,cy"（配合 --radius 或 --ellipse）')
    sp.add_argument("--radius", type=float, default=None, help="圆形桌面半径（像素，仅正圆俯拍）")
    sp.add_argument("--ellipse", default=None, help='椭圆 "cx,cy,ra,rb,angle_deg"（半轴像素 + 旋转角）')
    sp.add_argument("--points", default=None, help='桌沿像素点 "x1,y1;x2,y2;..."（≥3 点，斜拍椭圆建议 ≥5 点）')

    sp = sub.add_parser("box", parents=[common], help="交互补标一个物体的 2D 框")
    sp.add_argument("--id", required=True, help="与 objects_spec.json 中 id 对应")
    sp.add_argument("--label", default=None)
    sp.add_argument("--image", default="top")
    sp.add_argument("--yaw", type=float, default=None, help="可选：同时写入物体 yaw（度）")

    sp = sub.add_parser("add-box", parents=[common], help="非交互写入一个物体的 2D 框")
    sp.add_argument("--id", required=True)
    sp.add_argument("--label", default=None)
    sp.add_argument("--bbox", required=True, help='"x1,y1,x2,y2"')
    sp.add_argument("--yaw", type=float, default=None)

    sp = sub.add_parser("poly", parents=[common], help="交互补标一个物体的轮廓多边形")
    sp.add_argument("--id", required=True, help="与 objects_spec.json 中 id 对应")
    sp.add_argument("--label", default=None)
    sp.add_argument("--image", default="top")
    sp.add_argument("--yaw", type=float, default=None)

    sp = sub.add_parser("add-poly", parents=[common], help="非交互写入一个物体的轮廓多边形")
    sp.add_argument("--id", required=True)
    sp.add_argument("--label", default=None)
    sp.add_argument("--points", required=True, help='像素坐标 "x1,y1;x2,y2;..."（至少 3 点）')
    sp.add_argument("--yaw", type=float, default=None)

    sp = sub.add_parser("quad", parents=[common], help="交互从斜视图裁出纹理四边形（如笔记本屏幕）")
    sp.add_argument("--name", required=True, help="纹理名，如 laptop_screen")
    sp.add_argument("--image", default="view1", help="默认 view1；也可是 view2 等")
    sp.add_argument("--inset", type=float, default=0.0)

    sp = sub.add_parser("set-quad", parents=[common], help="非交互写入纹理四边形")
    sp.add_argument("--name", required=True)
    sp.add_argument("--src", default="view1.jpg")
    sp.add_argument("--points", required=True, help="TL;TR;BR;BL 像素坐标")
    sp.add_argument("--inset", type=float, default=0.0)

    sp = sub.add_parser("yaw", parents=[common], help="设置物体 yaw（度，绕 +Y，局部 +X 长轴方向）")
    sp.add_argument("--id", required=True)
    sp.add_argument("--deg", type=float, required=True)

    sp = sub.add_parser("size", parents=[common], help="覆盖物体底面尺寸 [长, 宽] cm")
    sp.add_argument("--id", required=True)
    sp.add_argument("--cm", required=True, help='"长,宽"')

    sp = sub.add_parser("eval", parents=[common], help="添加 view1 相机重投影验证点")
    sp.add_argument("--name", required=True)
    sp.add_argument("--xy", required=True, help="图像像素 px,py")
    sp.add_argument("--world-xz", required=True, help="桌面平面真实坐标 X,Z（cm）")
    sp.add_argument("--y-cm", type=float, default=0.0)

    sp = sub.add_parser("show", parents=[common], help="打印当前 annotations 摘要")

    args = ap.parse_args(argv)
    root = args.root
    scene = args.scene
    ann = load_annotations(root, scene)

    if args.cmd in ("corners", "set-corners"):
        img_path = _resolve_image(root, scene, args.image)
        key, disp_name = _corner_key(args.image if args.image not in ("top", "view1") else args.image)
        if args.cmd == "corners":
            img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            hint = CORNER_HINT_TOP if key == "top_corners" else CORNER_HINT_VIEW1
            pts = pick_points_interactive(img, 4, f"桌面四角 - {disp_name}", hint, color=(0, 255, 255))
            if pts is None:
                print("已取消，未修改。")
                return 1
            ann[key] = [[round(float(x), 2), round(float(y), 2)] for x, y in pts]
        else:
            pts = _parse_points(args.points)
            missing = args.missing
            if missing is not None:
                if len(pts) != 3:
                    raise ValueError("指定 --missing 时 --points 需要 3 个可见角点")
                out: list[Any] = [[round(float(x), 2), round(float(y), 2)] for x, y in pts]
                out.insert(missing, None)
                ann[key] = out
                prefix = "top" if key == "top_corners" else "view1"
                ann[f"{prefix}_missing_corner"] = missing
            else:
                if len(pts) != 4:
                    raise ValueError("--points 需要 4 个点（仅 3 个可见角时加 --missing 0/1/2/3）")
                ann[key] = [[round(float(x), 2), round(float(y), 2)] for x, y in pts]
        p = save_annotations(root, scene, ann)
        print(f"已写入 {key}: {ann[key]} -> {p}")
        return 0

    if args.cmd in ("circle", "set-circle"):
        img_path = _resolve_image(root, scene, args.image)
        key, disp_name = _circle_key(args.image if args.image not in ("top", "view1") else args.image)
        img_size = None
        try:
            probe = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if probe is not None:
                img_size = (probe.shape[1], probe.shape[0])
        except Exception:
            probe = None
        if args.cmd == "circle":
            if probe is None:
                probe = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            hint = CIRCLE_HINT_TOP if key == "top_circle" else CIRCLE_HINT_VIEW1
            pts = pick_points_interactive(probe, 12, f"圆形桌面 - {disp_name}",
                                          hint, color=(0, 255, 255), allow_more=True)
            if pts is None:
                print("已取消，未修改。")
                return 1
            raw: dict[str, Any] = {"points": [[round(float(x), 2), round(float(y), 2)] for x, y in pts]}
        elif args.ellipse:
            vals = [float(v) for v in args.ellipse.replace(" ", ",").split(",") if v != ""]
            if len(vals) not in (4, 5):
                raise ValueError('--ellipse 需要 "cx,cy,ra,rb[,angle_deg]"')
            raw = {"center_px": [round(vals[0], 2), round(vals[1], 2)],
                   "semi_axes_px": [abs(vals[2]), abs(vals[3])],
                   "angle_deg": float(vals[4]) if len(vals) == 5 else 0.0}
        elif args.center and args.radius:
            c = [float(v) for v in args.center.replace(" ", ",").split(",") if v != ""]
            if len(c) != 2:
                raise ValueError('--center 需要 "cx,cy"')
            raw = {"center_px": [round(c[0], 2), round(c[1], 2)], "radius_px": abs(float(args.radius))}
        elif args.points:
            pts_list = _parse_points(args.points)
            if len(pts_list) < 3:
                raise ValueError("--points 至少需要 3 个桌沿点（斜拍椭圆建议 >=5 点）")
            raw = {"points": [[round(float(x), 2), round(float(y), 2)] for x, y in pts_list]}
        else:
            raise ValueError("set-circle 需要 --points 或 --ellipse 或 --center + --radius")
        ell = parse_ellipse_annotation(raw, img_size)
        ann[key] = raw
        ann["table_shape"] = "circle"
        p = save_annotations(root, scene, ann)
        print(f"已写入 {key}（拟合椭圆 center={ell['center_px']}, semi={ell['semi_axes_px']}, "
              f"angle={ell['angle_deg']:.1f}°）-> {p}")
        return 0

    if args.cmd in ("box", "add-box"):
        if args.cmd == "box":
            img_path = _resolve_image(root, scene, args.image)
            img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            bbox = pick_box_interactive(img, f"补标 {args.id}")
            if bbox is None:
                print("已取消，未修改。")
                return 1
        else:
            bbox = [float(v) for v in args.bbox.replace(" ", ",").split(",") if v != ""]
            if len(bbox) != 4 or not all(np.isfinite(v) for v in bbox):
                raise ValueError("--bbox 需要 4 个有限数值 x1,y1,x2,y2")
            bbox = [min(bbox[0], bbox[2]), min(bbox[1], bbox[3]),
                    max(bbox[0], bbox[2]), max(bbox[1], bbox[3])]
        ann["manual_boxes"] = [b for b in ann.get("manual_boxes", []) if b.get("id") != args.id]
        ann["manual_boxes"].append({"id": args.id, "label": args.label or args.id,
                                    "bbox": [round(v, 2) for v in bbox], "source": "manual"})
        if args.yaw is not None:
            ann.setdefault("object_yaw_deg", {})[args.id] = float(args.yaw)
        p = save_annotations(root, scene, ann)
        print(f"已写入 manual_box[{args.id}] = {bbox} -> {p}")
        return 0

    if args.cmd in ("poly", "add-poly"):
        if args.cmd == "poly":
            img_path = _resolve_image(root, scene, args.image)
            img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            pts = pick_points_interactive(img, 24, f"补标轮廓 {args.id}",
                                          "沿物体轮廓依次点击（至少 3 点，自动闭合）",
                                          color=(255, 0, 255), allow_more=True)
            if pts is None:
                print("已取消，未修改。")
                return 1
        else:
            pts_list = _parse_points(args.points)
            if len(pts_list) < 3:
                raise ValueError("--points 至少需要 3 个点")
            pts = np.asarray(pts_list, dtype=np.float64)
        if len(pts) < 3:
            print("轮廓点不足 3 个，未修改。")
            return 1
        ann["manual_polygons"] = [p for p in ann.get("manual_polygons", [])
                                  if p.get("id") != args.id]
        item: dict[str, Any] = {
            "id": args.id,
            "label": args.label or args.id,
            "points": [[round(float(x), 2), round(float(y), 2)] for x, y in pts],
            "source": "manual",
        }
        if args.yaw is not None:
            item["yaw_deg"] = float(args.yaw)
        ann["manual_polygons"].append(item)
        p = save_annotations(root, scene, ann)
        print(f"已写入 manual_polygon[{args.id}]（{len(pts)} 点） -> {p}")
        return 0

    if args.cmd in ("quad", "set-quad"):
        if args.cmd == "quad":
            img_path = _resolve_image(root, scene, args.image)
            img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            pts = pick_points_interactive(img, 4, f"纹理四边形 - {args.name}", QUAD_HINT, color=(255, 255, 0))
            if pts is None:
                print("已取消，未修改。")
                return 1
            src_name = img_path.name
        else:
            pts = _parse_points(args.points)
            if len(pts) != 4:
                raise ValueError("--points 需要 4 个点")
            src_name = args.src
        ann.setdefault("texture_quads", {})[args.name] = {
            "src": src_name,
            "quad": [[round(float(x), 2), round(float(y), 2)] for x, y in pts],
            "inset": float(args.inset),
        }
        p = save_annotations(root, scene, ann)
        print(f"已写入 texture_quads[{args.name}] (src={src_name}) -> {p}")
        return 0

    if args.cmd == "yaw":
        ann.setdefault("object_yaw_deg", {})[args.id] = float(args.deg)
        p = save_annotations(root, scene, ann)
        print(f"已写入 object_yaw_deg[{args.id}] = {args.deg} -> {p}")
        return 0

    if args.cmd == "size":
        vals = [float(v) for v in args.cm.replace(" ", ",").split(",") if v != ""]
        if len(vals) != 2:
            raise ValueError("--cm 需要两个数：长,宽")
        ann.setdefault("object_size_cm", {})[args.id] = vals
        p = save_annotations(root, scene, ann)
        print(f"已写入 object_size_cm[{args.id}] = {vals} -> {p}")
        return 0

    if args.cmd == "eval":
        xy = [float(v) for v in args.xy.replace(" ", ",").split(",") if v != ""]
        xz = [float(v) for v in args.world_xz.replace(" ", ",").split(",") if v != ""]
        if len(xy) != 2 or len(xz) != 2:
            raise ValueError("--xy 与 --world-xz 都需要两个数")
        # 同名点覆盖而非重复追加
        ann["eval_points"] = [e for e in ann.get("eval_points", []) if e.get("name") != args.name]
        ann["eval_points"].append({
            "name": args.name, "xy": xy, "world_xz_cm": xz, "y_cm": float(args.y_cm)})
        p = save_annotations(root, scene, ann)
        print(f"已追加 eval_point[{args.name}] -> {p}")
        return 0

    if args.cmd == "show":
        brief = {
            "scene": ann.get("scene"),
            "table_shape": ann.get("table_shape"),
            "top_corners": ann.get("top_corners"),
            "view1_corners": ann.get("view1_corners"),
            "top_circle": ann.get("top_circle"),
            "view1_circle": ann.get("view1_circle"),
            "manual_boxes": ann.get("manual_boxes"),
            "manual_polygons": ann.get("manual_polygons"),
            "object_yaw_deg": ann.get("object_yaw_deg"),
            "object_size_cm": ann.get("object_size_cm"),
            "texture_quads": {k: {"src": v.get("src"), "quad": v.get("quad")}
                              for k, v in (ann.get("texture_quads") or {}).items()},
            "eval_points": ann.get("eval_points"),
        }
        print(json.dumps(brief, ensure_ascii=False, indent=2))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())