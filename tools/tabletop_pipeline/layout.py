"""布局求解：检测框/分割轮廓 -> 真实底面尺寸与朝向 -> 贴地/堆叠/防碰撞约束。

输入：
- objects_spec.json（组内模板，可扩展可选字段）
- detections.json（YOLOv8 输出）与 annotations/<scene>.json（人工补标、yaw 修正、尺寸覆盖）
- 俯拍桌面单应矩阵 H（像素 -> 桌面世界 (X,Z) cm）
输出：
- layout.json：每个物体在桌面坐标系下的中心 (x,z)、底面高度 y、yaw、底面尺寸 (w,d)、高度 h 等
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .asset_norm import inspect_asset_dims
from .geometry import (
    CollisionVolume,
    OrientedFootprint,
    convex_hull_2d,
    norm_angle_90,
    simplify_convex_polygon,
    wrap_angle_deg,
)
from .circle_table import resolve_table_geometry
from .homography import apply_homography, bbox_to_world_footprint, polygon_to_world_footprint
from .procedural import (
    DEFAULT_COLORS_RGB,
    DEFAULT_HEIGHTS_CM,
    build_object,
    infer_shape,
)
from .silhouette_fit import mesh_silhouette_contours, refine_mask_footprint

# 物体标签别名（中文/英文/COCO 语义 -> 统一语义 match key）
LABEL_ALIASES: dict[str, list[str]] = {
    "手机": ["phone", "cell_phone", "cell phone", "cellphone"],
    "水杯": ["mug", "cup", "杯子"],
    "杯子": ["mug", "cup"],
    "马克杯": ["mug", "cup"],
    "笔记本": ["laptop", "笔记本电脑"],
    "笔记本电脑": ["laptop", "notebook_pc"],
    "电脑": ["laptop"],
    "合盖笔记本": ["laptop_closed", "closed_laptop"],
    "闭合笔记本": ["laptop_closed", "closed_laptop"],
    "书": ["book", "books"],
    "书本": ["book"],
    "教材": ["book"],
    "鼠标": ["mouse"],
    "耳机盒": ["earphone_case", "earphones", "earbud_case"],
    "耳机充电盒": ["earphone_case", "earphones", "earbud_case"],
    "眼镜盒": ["glasses_case", "glasses case", "case", "pen_case"],
    "眼镜包": ["glasses_case", "eyeglass case"],
    "笔袋": ["pencil_case", "glasses_case"],
    "笔": ["pen"],
    "钢笔": ["pen"],
    "签字笔": ["pen"],
    "圆珠笔": ["pen"],
    "中性笔": ["pen"],
    "纸巾盒": ["tissue_box", "tissue", "tissuebox", "box"],
    "抽纸": ["tissue_box", "tissue"],
    "耳机": ["headphones", "headphone", "earphone", "earphones"],
    "键盘": ["keyboard"],
    "显示器": ["monitor", "tv"],
    "瓶子": ["bottle"],
    "水壶": ["bottle", "kettle"],
    "碗": ["bowl"],
    "苹果": ["apple"],
    "橙子": ["orange"],
    "香蕉": ["banana"],
    "摆件": ["toy", "teddy bear", "ornament"],
}


def _norm(s: str) -> str:
    return str(s).strip().lower().replace(" ", "_")


def _candidate_labels(obj: dict[str, Any]) -> set[str]:
    keys: set[str] = set()
    for raw in (obj.get("id", ""), obj.get("label", ""), obj.get("shape", "")):
        if raw:
            keys.add(_norm(raw))
            for a in LABEL_ALIASES.get(str(raw), []):
                keys.add(_norm(a))
            for a in LABEL_ALIASES.get(str(raw).lower(), []):
                keys.add(_norm(a))
    for extra in obj.get("match_labels", []) or []:
        keys.add(_norm(extra))
    return keys


def _det_matches(det: dict[str, Any], keys: set[str]) -> bool:
    return _norm(det.get("semantic", "")) in keys or _norm(det.get("class_name", "")) in keys


def _is_external(obj: dict[str, Any]) -> bool:
    if obj.get("model_file"):
        src = str(obj.get("source", "")).lower()
        if src in ("procedural", "proc", "programmatic", "rule"):
            return False
        return True
    return False


def _resolve_model_path(obj: dict[str, Any], input_root: Path, spec_dir: Path) -> Path | None:
    mf = obj.get("model_file")
    if not mf:
        return None
    p = Path(mf)
    candidates = [p] if p.is_absolute() else [
        spec_dir / p if not str(mf).startswith("assets_raw") else spec_dir.parent / p,
        input_root / p,
        input_root.parent / p,
        input_root / "assets_raw" / p,
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _procedural_dims_and_height(obj: dict[str, Any], width: float, depth: float) -> tuple[float, dict[str, float]]:
    """返回 (height_cm, proc_dims)。"""
    label = obj.get("label") or obj.get("id") or ""
    shape = infer_shape(label, obj.get("shape"))
    thickness = obj.get("thickness_cm")
    height = obj.get("height_cm")
    dims: dict[str, float] = {"width": float(width), "depth": float(depth)}
    if shape == "laptop":
        bt = float(thickness if thickness is not None else 1.8)
        sh = float(obj.get("screen_height_cm", 0.58 * width))
        tilt = float(obj.get("screen_tilt_deg", 15.0))
        dims.update({"base_thickness": bt, "screen_height": sh, "screen_tilt_deg": tilt,
                     "height": float(height if height is not None else bt + sh * math.cos(math.radians(tilt)))})
        return dims["height"], dims
    if shape == "laptop_closed":
        h = float(height if height is not None else (
            thickness if thickness is not None else DEFAULT_HEIGHTS_CM.get(shape, 2.4)))
        dims["height"] = h
        if obj.get("base_thickness_cm") is not None:
            dims["base_thickness"] = float(obj["base_thickness_cm"])
        return h, dims
    if shape == "glasses_case":
        h = float(height if height is not None else (
            thickness if thickness is not None else DEFAULT_HEIGHTS_CM.get(shape, 4.0)))
        dims["height"] = h
        return h, dims
    if shape == "pen":
        d_fp = float(min(width, depth))
        h = float(height if height is not None else (
            thickness if thickness is not None else max(0.8, min(1.5, d_fp))))
        dims.update({"height": h, "depth": h, "radius": 0.5 * h})
        return h, dims
    if shape in ("box", "book", "phone", "tissue_box", "mouse", "earphone_case"):
        h = height if height is not None else (
            thickness if thickness is not None else DEFAULT_HEIGHTS_CM.get(label, DEFAULT_HEIGHTS_CM["default"]))
        if label and label in DEFAULT_HEIGHTS_CM and height is None and thickness is None:
            h = DEFAULT_HEIGHTS_CM[label]
        if shape == "earphone_case" and height is None and thickness is None:
            h = DEFAULT_HEIGHTS_CM["earphone_case"]
        if shape == "mouse":
            if height is None and thickness is None:
                h = DEFAULT_HEIGHTS_CM["mouse"]
            wv = obj.get("wheel")
            if wv is not None:
                if isinstance(wv, str):
                    dims["wheel"] = 0.0 if wv.strip().lower() in ("0", "false", "no", "off") else 1.0
                else:
                    dims["wheel"] = 1.0 if bool(wv) else 0.0
        dims["height"] = float(h)
        return float(h), dims
    if shape == "monitor":
        h = float(height if height is not None else DEFAULT_HEIGHTS_CM.get("monitor", 32.0))
        aspect = float(obj.get("screen_aspect", 16.0 / 9.0))
        if not (0.5 <= aspect <= 3.5):
            aspect = 16.0 / 9.0
        dims.update({"height": h, "screen_aspect": aspect})
        # 俯视足迹通常只覆盖显示器底座/支架；屏幕宽度由高度与画幅比例推导，
        # 也允许 objects_spec 用 screen_width_cm 显式覆盖。
        if obj.get("screen_width_cm") is not None:
            dims["screen_width_cm"] = float(obj["screen_width_cm"])
        if obj.get("screen_tilt_deg") is not None:
            dims["screen_tilt_deg"] = float(obj["screen_tilt_deg"])
        return h, dims
    if shape == "drawer_box":
        h = float(height if height is not None else DEFAULT_HEIGHTS_CM.get("drawer_box", 13.0))
        dims["height"] = h
        if obj.get("drawer_count") is not None:
            dims["drawer_count"] = int(obj["drawer_count"])
        return h, dims
    if shape in ("keyboard", "plant", "banana"):
        h = float(height if height is not None else DEFAULT_HEIGHTS_CM.get(shape, DEFAULT_HEIGHTS_CM["default"]))
        dims["height"] = h
        return h, dims
    if shape in ("cylinder", "mug", "vase"):
        h = float(height if height is not None else DEFAULT_HEIGHTS_CM.get(label, 9.5))
        # 圆形容器按圆直径统一 X/Z 足迹（取较小边，避免人工框把圆瓶拉成扁椭圆）
        r = 0.5 * min(float(width), float(depth))
        if shape == "vase":
            r = min(r, 0.58 * h)  # 保持花瓶细高比例，也同步缩小碰撞/边界足迹
        dims.update({"radius": r, "height": h, "width": 2.0 * r, "depth": 2.0 * r})
        return h, dims
    if shape == "ellipsoid":
        h = float(height if height is not None else DEFAULT_HEIGHTS_CM.get(label, 5.0))
        dims.update({"rx": width / 2.0, "ry": h / 2.0, "rz": depth / 2.0})
        return h, dims
    h = float(height if height is not None else DEFAULT_HEIGHTS_CM.get(label, 5.0))
    dims["height"] = h
    return h, dims


def _procedural_footprint_hull(shape: str, proc_dims: dict[str, Any], obj: dict[str, Any],
                               width: float, depth: float, height_cm: float) -> np.ndarray | None:
    """用程序化网格的 XZ 正交投影凸包作为弯曲物体的碰撞体（相对物体中心的局部 (x,z)，cm）。

    香蕉（弯月）、鼠标（超椭圆）、椭球等轮廓的凸包明显小于外接矩形 OBB：例如双根香蕉
    串的凸包只有外接框的约 59% 面积，用凸包做碰撞检测才能让相邻物体贴近其内凹一侧。
    构建参数与 export_scene 一致（同一 proc_dims），失败时返回 None 回退矩形 OBB。
    """
    try:
        dims: dict[str, Any] = dict(proc_dims)
        dims.setdefault("width", float(width))
        dims.setdefault("depth", float(depth))
        dims.setdefault("height", float(height_cm))
        if shape == "banana":
            dims["banana_count"] = int(proc_dims.get("banana_count", obj.get("banana_count", 2)))
        built = build_object(shape, dims)
        verts = np.asarray(built["mesh"].verts, dtype=np.float64)
        if verts.size == 0:
            return None
        hull = convex_hull_2d(verts[:, [0, 2]])
        hull = simplify_convex_polygon(hull, tol_cm=0.12)
        if len(hull) < 3:
            return None
        return hull
    except Exception:
        return None


def solve_layout(spec: dict[str, Any], detections: list[dict[str, Any]],
                 annotations: dict[str, Any] | None, H_img_to_world: np.ndarray,
                 input_root: str | Path, spec_dir: str | Path | None = None,
                 collision_eps_cm: float = 0.02, table_margin_cm: float = 0.4,
                 max_iters: int = 80,
                 rect_top_bgr: np.ndarray | None = None,
                 table_px_per_cm: float | None = None,
                 view1_metrology: dict[str, Any] | None = None) -> dict[str, Any]:
    """核心布局求解，返回 layout.json 结构。

    view1_metrology 可选：由 `metrology.measure_view1_objects` 从 view1 图像 +
    已知桌面尺度求出的物体高度/底面足迹（单视图度量），在规格未显式给定高度
    或俯拍图缺少该物体标注时作为度量结果参与布局。
    """
    annotations = annotations or {}
    input_root = Path(input_root)
    spec_dir = Path(spec_dir) if spec_dir else input_root
    tg = resolve_table_geometry(spec, annotations)
    table_shape = tg["table_shape"]
    table_cm = [float(v) for v in tg["table_cm"]]
    W, D, T = table_cm[0], table_cm[1], table_cm[2]
    table_corner_radius = float(tg.get("table_corner_radius_cm") or 0.0)
    table_diameter = float(tg["table_diameter_cm"]) if tg.get("table_diameter_cm") is not None else None
    table_height = float(spec.get("table_height_cm", 75.0))

    warnings: list[str] = list(tg.get("warnings") or [])
    view1_metrology = view1_metrology or {}
    met_heights = {_norm(k): v for k, v in (view1_metrology.get("heights") or {}).items()
                   if isinstance(v, dict) and v.get("ok")}
    met_footprints = {_norm(k): v for k, v in (view1_metrology.get("footprints") or {}).items()
                      if isinstance(v, dict) and v.get("ok")}
    manual_boxes: dict[str, dict[str, Any]] = {}
    for mb in annotations.get("manual_boxes", []) or []:
        key = mb.get("id") or mb.get("label")
        if key:
            manual_boxes[_norm(key)] = mb
    yaw_overrides: dict[str, float] = {_norm(k): float(v) for k, v in (annotations.get("object_yaw_deg") or {}).items()}
    size_overrides: dict[str, list[float]] = {_norm(k): [float(v[0]), float(v[1])]
                                              for k, v in (annotations.get("object_size_cm") or {}).items()}
    position_overrides: dict[str, list[float]] = {_norm(k): [float(v[0]), float(v[1])]
                                                  for k, v in (annotations.get("object_position_cm") or {}).items()}
    # 人工轮廓标注（参考 TabletopGen 的实例 mask 工作流：比 2D 框更贴合不规则物体，
    # 同时可作为贴图清理 mask，避免把相邻物体/桌面裁进顶层纹理）
    manual_polygons: dict[str, np.ndarray] = {}
    for mp in annotations.get("manual_polygons", []) or []:
        key = mp.get("id") or mp.get("label")
        pts = mp.get("points") or mp.get("polygon")
        if not key or not pts:
            continue
        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if len(arr) >= 3:
            manual_polygons[_norm(key)] = arr
            if mp.get("yaw_deg") is not None:
                yaw_overrides[_norm(key)] = float(mp["yaw_deg"])

    used_det = set()
    entries: list[dict[str, Any]] = []

    for idx, obj in enumerate(spec.get("objects", [])):
        if str(obj.get("role", "")).lower() in ("table", "desk"):
            continue
        oid = str(obj.get("id", f"obj{idx}"))
        label = str(obj.get("label", oid))
        keys = _candidate_labels(obj)
        keys.add(_norm(oid)); keys.add(_norm(label))
        met_height_info = None
        met_footprint_info = None
        for k in (_norm(oid), _norm(label)):
            if met_height_info is None and k in met_heights:
                met_height_info = met_heights[k]
            if met_footprint_info is None and k in met_footprints:
                met_footprint_info = met_footprints[k]
        used_metrology: dict[str, Any] = {}
        height_source = "default"
        shape = infer_shape(label, obj.get("shape"))
        external = _is_external(obj)
        measured_from = ""
        fp = None
        matched_det = None
        matched_manual = None
        matched_manual_poly = None
        mask_polygon_world: list[list[float]] | None = None
        silhouette_poly_world: np.ndarray | None = None
        silhouette_fit_info: dict[str, Any] | None = None
        render_fit_info: dict[str, Any] | None = None

        # 1) 人工轮廓标注优先（比 2D 框更贴合不规则形状，来源优先级最高）
        for k in (_norm(oid), _norm(label)):
            if k in manual_polygons:
                matched_manual_poly = manual_polygons[k]
                break
        # 2) 其次人工补标框（按 id / label）
        if matched_manual_poly is None:
            for k in (_norm(oid), _norm(label)):
                if k in manual_boxes:
                    matched_manual = manual_boxes[k]
                    break
        # 3) 或使用指明的 detection 索引/ID
        if matched_manual_poly is None and matched_manual is None and obj.get("detection_index") is not None:
            di = int(obj["detection_index"])
            if 0 <= di < len(detections):
                matched_det = detections[di]
                used_det.add(di)
        # 4) 否则用 YOLO 检测按语义匹配（取置信度最高且未使用）
        if matched_manual_poly is None and matched_manual is None and matched_det is None:
            cands = [(i, d) for i, d in enumerate(detections)
                     if i not in used_det and _det_matches(d, keys)]
            if cands:
                cands.sort(key=lambda t: -float(t[1].get("confidence", 0.0)))
                matched_det = cands[0][1]
                used_det.add(cands[0][0])

        if matched_manual_poly is not None:
            fp = polygon_to_world_footprint(matched_manual_poly, H_img_to_world)
            fp.source = "manual_mask"
            measured_from = "manual_polygon"
            poly_world = apply_homography(H_img_to_world, matched_manual_poly)
            silhouette_poly_world = poly_world
            mask_polygon_world = np.round(poly_world, 3).tolist()
        elif matched_manual is not None:
            bbox = matched_manual["bbox"]
            fp = bbox_to_world_footprint(bbox, H_img_to_world)
            fp.source = "manual"
            measured_from = "manual_box"
            if matched_manual.get("yaw_deg") is not None:
                yaw_overrides[_norm(oid)] = float(matched_manual["yaw_deg"])
        elif matched_det is not None:
            poly = matched_det.get("mask_polygon")
            used_mask = False
            poly_world = None
            if poly is not None:
                try:
                    poly_arr = np.asarray(poly, dtype=np.float64)
                    fp = polygon_to_world_footprint(poly_arr, H_img_to_world)
                    used_mask = True
                    fp.source = "mask"
                    poly_world = apply_homography(H_img_to_world, poly_arr)
                    mask_polygon_world = np.round(poly_world, 3).tolist()
                except Exception:
                    fp = None
            if fp is None:
                fp = bbox_to_world_footprint(matched_det["bbox"], H_img_to_world)
                fp.source = "bbox"
            measured_from = f"yolo_{'seg' if used_mask else 'det'}({matched_det.get('class_name', '')})"
            # 合理性检查：分割轮廓异常（例如把整张桌子/桌布当成物体）时退回 bbox
            if fp.width > W * 0.9 or fp.depth > D * 0.9 or fp.width <= 1.0 or fp.depth <= 1.0:
                warnings.append(f"{oid}: 检测足迹异常 ({fp.width:.1f}x{fp.depth:.1f} cm)，改用检测框")
                fp = bbox_to_world_footprint(matched_det["bbox"], H_img_to_world)
                fp.source = "bbox"
                mask_polygon_world = None
                poly_world = None
            if used_mask and fp.source == "mask" and poly_world is not None:
                silhouette_poly_world = poly_world
        else:
            # 4.5) view1 底面多边形单应反投影（只知桌面尺度时的备用度量）
            if met_footprint_info is not None:
                poly_world_met = np.asarray(met_footprint_info["polygon_world"], dtype=np.float64)
                fp = OrientedFootprint(
                    cx=float(met_footprint_info["cx"]),
                    cz=float(met_footprint_info["cz"]),
                    width=float(met_footprint_info["width_cm"]),
                    depth=float(met_footprint_info["depth_cm"]),
                    yaw_deg=float(met_footprint_info["yaw_deg"]),
                    source="view1_base_polygon",
                    raw_quad_world=poly_world_met,
                )
                measured_from = "view1_base_polygon"
                poly_world = poly_world_met
                silhouette_poly_world = poly_world_met
                mask_polygon_world = np.round(poly_world_met, 3).tolist()
                used_metrology["footprint"] = met_footprint_info
            else:
                # 5) 规格文件直接给定的兜底位置/尺寸（或默认占位）
                fb_pos = obj.get("fallback_position_cm") or position_overrides.get(_norm(oid))
                fb_size = obj.get("fallback_footprint_cm") or size_overrides.get(_norm(oid)) or obj.get("footprint_cm")
                if fb_pos is not None and fb_size is not None:
                    fp = OrientedFootprint(cx=float(fb_pos[0]), cz=float(fb_pos[1]),
                                           width=float(fb_size[0]), depth=float(fb_size[1]),
                                           yaw_deg=0.0, source="fallback")
                    measured_from = "spec_fallback"
                    warnings.append(f"{oid}: 未匹配到检测/补标，使用规格文件中的兜底位置与尺寸（需人工核对）")
                else:
                    # 暂放桌面中心，后面 collide 逻辑会推开；标记 needs_review
                    fp = OrientedFootprint(cx=0.0, cz=0.0, width=14.0, depth=10.0, yaw_deg=0.0, source="placeholder")
                    measured_from = "placeholder"
                    warnings.append(f"{oid}: 未匹配到检测/补标，也没有兜底数据，已放在中心占位（needs_review）")

        assert fp is not None
        # 实例轮廓拟合（TabletopGen DRO 思路的轻量实现）：用程序化轮廓模板 /
        # 实际网格正交投影轮廓与掩膜做 IoU + 边缘距离搜索，修正局部遮挡造成的
        # yaw/包围尺寸偏差。香蕉为强弯曲/非对称形状，直接投影实际程序化网格轮廓。
        if silhouette_poly_world is not None and fp.source in ("mask", "manual_mask"):
            mesh_contours = None
            if shape == "banana":
                try:
                    h_hint = float(obj.get("height_cm") or DEFAULT_HEIGHTS_CM.get(shape, 10.0))
                    built = build_object(shape, {
                        "width": float(fp.width), "depth": float(fp.depth), "height": h_hint,
                        "banana_count": int(obj.get("banana_count", 2)),
                    })
                    mesh_contours = mesh_silhouette_contours(built["mesh"], res=160)
                except Exception:
                    mesh_contours = None
            try:
                fit_res = refine_mask_footprint(fp, silhouette_poly_world, shape,
                                                mesh_contours=mesh_contours)
            except Exception:
                fit_res = None
            if fit_res is not None:
                silhouette_fit_info = fit_res.metrics
                if silhouette_fit_info.get("applied"):
                    fp = fit_res.footprint
                    measured_from += "+silhouette_fit"
        # 尺寸覆盖
        for k in (_norm(oid), _norm(label)):
            if k in size_overrides:
                fp.width, fp.depth = size_overrides[k][0], size_overrides[k][1]
        if obj.get("size_cm"):
            fp.width, fp.depth = float(obj["size_cm"][0]), float(obj["size_cm"][1])
        if obj.get("width_cm"):
            fp.width = float(obj["width_cm"])
        if obj.get("depth_cm"):
            fp.depth = float(obj["depth_cm"])
        # 中心位置覆盖
        if obj.get("position_cm") is not None:
            fp.cx, fp.cz = float(obj["position_cm"][0]), float(obj["position_cm"][1])
        for k in (_norm(oid), _norm(label)):
            if k in position_overrides:
                fp.cx, fp.cz = position_overrides[k][0], position_overrides[k][1]
        # yaw 覆盖
        yaw_override = None
        for k in (_norm(oid), _norm(label)):
            if k in yaw_overrides:
                yaw_override = yaw_overrides[k]
                break
        if obj.get("yaw_deg") is not None and yaw_override is None:
            yaw_override = float(obj["yaw_deg"])

        # 轴对齐 2D 框 + 已知 yaw 时，可由 AABB 精确反解旋转矩形自身长宽：
        #   A = w|cosθ| + d|sinθ|,  B = w|sinθ| + d|cosθ|
        #   => w = (cA - sB)/(c²-s²), d = (cB - sA)/(c²-s²)
        # 仅在来源是 axis-aligned bbox（检测框或人工补标框）、且 |det| 不太小（避开 ~45° 病态）时使用。
        if yaw_override is not None and fp.source in ("bbox", "manual") and fp.raw_quad_world is not None \
                and abs(norm_angle_90(float(yaw_override))) < 44.0 and not obj.get("size_cm") \
                and not obj.get("width_cm") and not obj.get("footprint_cm"):
            rq = np.asarray(fp.raw_quad_world, dtype=np.float64).reshape(-1, 2)
            A = float(rq[:, 0].max() - rq[:, 0].min())
            B = float(rq[:, 1].max() - rq[:, 1].min())
            th = math.radians(float(yaw_override))
            c, s = abs(math.cos(th)), abs(math.sin(th))
            det = c * c - s * s
            if abs(det) > 0.15 and A > 0.5 and B > 0.5:
                w_s = (c * A - s * B) / det
                d_s = (c * B - s * A) / det
                if 0.5 < w_s < max(A, B) * 1.2 and 0.5 < d_s < max(A, B) * 1.2:
                    fp.cx = float((rq[:, 0].min() + rq[:, 0].max()) / 2.0)
                    fp.cz = float((rq[:, 1].min() + rq[:, 1].max()) / 2.0)
                    fp.width, fp.depth = float(w_s), float(d_s)
                    measured_from += "+yaw_aabb_solve"
        if yaw_override is not None:
            fp.yaw_deg = float(yaw_override)

        # 统一约定：局部 X 为长边（width >= depth）
        if fp.depth > fp.width:
            fp.width, fp.depth = fp.depth, fp.width
            fp.yaw_deg = norm_angle_90(fp.yaw_deg - 90.0)
        if not math.isfinite(fp.yaw_deg):
            warnings.append(f"{oid}: yaw 非有限值，重置为 0°")
            fp.yaw_deg = 0.0
        fp.yaw_deg = wrap_angle_deg(fp.yaw_deg)
        if not (math.isfinite(fp.width) and math.isfinite(fp.depth)):
            warnings.append(f"{oid}: 足迹尺寸非有限值 ({fp.width}, {fp.depth})，回退为 0.5 cm")
        fp.width = max(0.5, fp.width) if math.isfinite(fp.width) else 0.5
        fp.depth = max(0.5, fp.depth) if math.isfinite(fp.depth) else 0.5
        if not (math.isfinite(fp.cx) and math.isfinite(fp.cz)):
            warnings.append(f"{oid}: 中心坐标非有限值 ({fp.cx}, {fp.cz})，重置到桌面中心")
            fp.cx, fp.cz = 0.0, 0.0

        # 高度
        proc_dims: dict[str, float] = {}
        asset_info: dict[str, Any] | None = None
        asset_path = _resolve_model_path(obj, input_root, spec_dir) if external else None
        target_ext = None
        if external:
            if asset_path is None:
                warnings.append(f"{oid}: 找不到外部资产文件 model_file={obj.get('model_file')}，回退为程序化占位")
                external = False
            else:
                try:
                    up_axis = obj.get("up_axis", "Y")
                    if str(up_axis).upper() == "AUTO" and obj.get("height_cm") is not None:
                        target_ext = (float(fp.width), float(fp.depth), float(obj["height_cm"]))
                    info = inspect_asset_dims(asset_path, up_axis,
                                              float(obj.get("asset_yaw_offset_deg", 0.0)),
                                              target_extents_cm=target_ext)
                    asset_info = info
                    h_est = info["aspect_height_over_long"] * fp.width
                    if obj.get("height_cm") is not None:
                        h_est = float(obj["height_cm"])
                        height_source = "spec"
                    elif met_height_info is not None:
                        h_est = float(met_height_info["height_cm"])
                        height_source = "view1_metrology"
                        measured_from += "+view1_metrology_height"
                        used_metrology["height"] = met_height_info
                    else:
                        # 用资产自身长宽比修正深度（避免视觉上超出/不足检测框）
                        ratio = min(info["extents_raw"][0], info["extents_raw"][2]) / max(info["extents_raw"][0], info["extents_raw"][2])
                        asset_depth = fp.width * ratio
                        if abs(asset_depth - fp.depth) / max(fp.depth, 1e-6) > 0.20:
                            warnings.append(
                                f"{oid}: 资产自身长宽比给出深度 {asset_depth:.1f}cm 与检测深度 {fp.depth:.1f}cm 相差>20%，"
                                f"碰撞检测取较大值")
                            fp.depth = max(fp.depth, asset_depth)
                        height_source = "asset_aspect"
                    height_cm = float(h_est)
                    proc_dims = {}
                except Exception as e:
                    warnings.append(f"{oid}: 读取外部资产失败 ({e})，回退为程序化占位")
                    external = False
                    asset_path = None
        if not external:
            has_explicit_height = bool(obj.get("height_cm") is not None or obj.get("thickness_cm") is not None)
            if met_height_info is not None and not has_explicit_height:
                # 规格未给高度时，用 view1 单视图度量高度（仅依赖桌面物理尺度 + 相机位姿）
                obj_dims = dict(obj)
                obj_dims["height_cm"] = float(met_height_info["height_cm"])
                height_cm, proc_dims = _procedural_dims_and_height(obj_dims, fp.width, fp.depth)
                height_source = "view1_metrology"
                measured_from += "+view1_metrology_height"
                used_metrology["height"] = met_height_info
            else:
                height_cm, proc_dims = _procedural_dims_and_height(obj, fp.width, fp.depth)
                height_source = "spec" if has_explicit_height else "default"
            if shape in ("cylinder", "mug", "vase"):
                # 程序化几何是圆形的，足迹也统一成等直径圆的外接方形，避免碰撞检测用拉长矩形
                diameter = 2.0 * float(proc_dims.get("radius", 0.5 * min(fp.width, fp.depth)))
                fp.width = fp.depth = diameter
                proc_dims["width"] = diameter
                proc_dims["depth"] = diameter
            if shape == "banana":
                # 串香蕉根数写入 proc_dims，使导出几何、轮廓拟合与碰撞凸包使用同一参数
                proc_dims["banana_count"] = max(1, min(4, int(obj.get("banana_count", 2))))

        # 外部资产 + 实例掩膜 + 校正俯视图：用 TabletopGen 风格渲染-对比细化 yaw/尺度/中心
        if (external and asset_path is not None and silhouette_poly_world is not None
                and rect_top_bgr is not None and table_px_per_cm is not None):
            try:
                from .pose_render_fit import (
                    fit_pose_render_compare,
                    make_render_observation,
                    prepare_render_mesh_from_path,
                )
                obs = make_render_observation(silhouette_poly_world, rect_top_bgr,
                                              table_cm, float(table_px_per_cm))
                rmesh = prepare_render_mesh_from_path(
                    asset_path, str(obj.get("up_axis", "Y")),
                    float(obj.get("asset_yaw_offset_deg", 0.0)),
                    target_extents_cm=target_ext)
                fit_res = fit_pose_render_compare(rmesh, obs, float(fp.cx), float(fp.cz),
                                                  float(fp.width), float(fp.yaw_deg))
                render_fit_info = fit_res.metrics
                if render_fit_info.get("applied"):
                    fp.cx, fp.cz = float(fit_res.cx), float(fit_res.cz)
                    fp.yaw_deg = float(fit_res.yaw_deg)
                    fp.width = float(fit_res.width)
                    fp.depth = max(0.5, float(fit_res.depth))
                    measured_from += "+render_fit"
            except Exception:
                render_fit_info = None

        # 碰撞/边界使用的有效碰撞体积（形状感知凸碰撞体，沿 [base_y, top_y] 高度区间拉伸）：
        # - "disc"：圆形容器（cylinder/mug/vase）按圆直径、盆栽按花盆底座，用圆盘精确检测，
        #   不再用外接正方形 OBB（斜向会多占 41% 半径、把邻近物体推得过远）；
        # - "poly"：香蕉 / 鼠标 / 椭球等弯曲轮廓，用程序化网格 XZ 投影凸包多边形（贴合真实轮廓）；
        # - "rect"：其余盒状物体（含显示器底座 / 外部资产）用有向矩形 OBB。
        # 另外盆栽叶片可自然探出，只按花盆底座参与碰撞与贴边；显示器屏幕近乎竖直，俯视框
        # 常被屏幕 / 支架视差拉大，碰撞几何只采用底座 / 支架尺寸。
        collision_shape = "rect"
        collision_radius = 0.0
        collision_hull: np.ndarray | None = None
        if not external and shape == "plant":
            pot_d = max(2.0, 0.56 * min(fp.width, fp.depth))
            collision_w, collision_d = pot_d, pot_d
            collision_shape = "disc"
            collision_radius = 0.5 * pot_d
        elif not external and shape in ("cylinder", "mug", "vase"):
            # 上方已把 fp.width = fp.depth 统一成圆直径
            collision_w, collision_d = fp.width, fp.depth
            collision_shape = "disc"
            collision_radius = 0.5 * fp.width
        elif not external and shape == "monitor":
            aspect = float(proc_dims.get("screen_aspect", 16.0 / 9.0))
            tilt = math.radians(float(proc_dims.get("screen_tilt_deg", 6.0)))
            base_h = min(1.5, max(0.7, 0.06 * height_cm))
            panel_bottom = base_h + max(1.2, 0.12 * height_cm)
            panel_h = max(1.0, (height_cm - panel_bottom) / max(math.cos(tilt), 0.2))
            sw = proc_dims.get("screen_width_cm")
            if sw is None:
                sw = max(0.55 * panel_h, min(2.8 * panel_h, panel_h * aspect))
            collision_w = max(2.0, min(fp.width * 0.90, 0.56 * sw))
            collision_d = max(2.0, min(fp.depth * 0.88, 0.46 * sw))
        elif not external and shape in ("banana", "mouse", "earphone_case", "ellipsoid", "glasses_case", "pen",
                                        "laptop_closed"):
            hull = _procedural_footprint_hull(shape, proc_dims, obj, fp.width, fp.depth, height_cm)
            if hull is not None:
                collision_shape = "poly"
                collision_hull = hull
                collision_w = float(hull[:, 0].max() - hull[:, 0].min())
                collision_d = float(hull[:, 1].max() - hull[:, 1].min())
            else:
                collision_w, collision_d = fp.width, fp.depth
        else:
            collision_w, collision_d = fp.width, fp.depth

        needs_review = fp.source in ("placeholder", "fallback", "view1_base_polygon")
        entries.append({
            "id": oid,
            "label": label,
            "shape": shape if not external else "external",
            "source": obj.get("source", "procedural"),
            "is_external": bool(external),
            "asset_path": str(asset_path) if asset_path else None,
            "asset_info": asset_info,
            "proc_dims": proc_dims,
            "spec_index": idx,
            "center_xz_cm": [float(fp.cx), float(fp.cz)],
            "base_y_cm": 0.0,
            "height_cm": float(height_cm),
            "height_source": height_source,
            "view1_metrology": used_metrology or None,
            "width_cm": float(fp.width),
            "depth_cm": float(fp.depth),
            "collision_width_cm": float(collision_w),
            "collision_depth_cm": float(collision_d),
            "collision_shape": collision_shape,
            "collision_radius_cm": float(collision_radius) if collision_shape == "disc" else None,
            "collision_polygon_cm": (np.round(collision_hull, 3).tolist()
                                     if collision_shape == "poly" and collision_hull is not None else None),
            "yaw_deg": float(fp.yaw_deg),
            "footprint_source": fp.source,
            "measured_from": measured_from,
            "silhouette_fit": silhouette_fit_info,
            "render_fit": render_fit_info,
            "mask_polygon_world": mask_polygon_world,
            "needs_review": bool(needs_review),
            "adjustments_cm": [0.0, 0.0],
            "scale_basis": obj.get("scale_basis", ""),
            "on_top_of": obj.get("on_top_of"),
            "textures": obj.get("textures", {}),
            "material": obj.get("material", {}),
            "spec_object": obj,
        })

    by_id = {e["id"]: e for e in entries}

    # ---------- 贴地 / 堆叠：按 on_top_of 递归求 base_y ----------
    visiting: set[str] = set()

    def resolve_base(e: dict[str, Any]) -> float:
        eid = e["id"]
        sup = e.get("on_top_of")
        if not sup:
            e["base_y_cm"] = 0.0
            return 0.0
        sup_list = sup if isinstance(sup, list) else [sup]
        if eid in visiting:
            warnings.append(f"{eid}: on_top_of 存在循环依赖，忽略")
            e["base_y_cm"] = 0.0
            return 0.0
        visiting.add(eid)
        top = 0.0
        for s in sup_list:
            base = by_id.get(s) or by_id.get(str(s))
            if base is None:
                warnings.append(f"{eid}: on_top_of={s} 不存在，按贴桌面处理")
                continue
            resolve_base(base)
            top = max(top, base["base_y_cm"] + base["height_cm"])
        visiting.discard(eid)
        e["base_y_cm"] = float(top)
        return e["base_y_cm"]

    for e in entries:
        resolve_base(e)

    # 子孙映射：移动支撑物时带动其上的物体
    children: dict[str, list[str]] = {e["id"]: [] for e in entries}
    for e in entries:
        sup = e.get("on_top_of")
        if sup:
            for s in (sup if isinstance(sup, list) else [sup]):
                if s in children:
                    children[s].append(e["id"])

    def _move_with_children(eid: str, dx: float, dz: float, adjusted: dict[str, list[float]]):
        stack = [eid]
        seen = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            ce = by_id[cur]
            ce["center_xz_cm"][0] += dx
            ce["center_xz_cm"][1] += dz
            adjusted[cur][0] += dx
            adjusted[cur][1] += dz
            stack.extend(children.get(cur, []))

    adjusted: dict[str, list[float]] = {e["id"]: [0.0, 0.0] for e in entries}

    def _volume_of(e: dict[str, Any], dx: float = 0.0, dz: float = 0.0) -> CollisionVolume:
        """按物体当前中心（可叠加候选平移）构造形状感知碰撞体（圆盘 / 凸包多边形 / 矩形 OBB）。"""
        cs = str(e.get("collision_shape") or "rect")
        cx = float(e["center_xz_cm"][0]) + dx
        cz = float(e["center_xz_cm"][1]) + dz
        yaw = float(e["yaw_deg"])
        if cs == "disc":
            r = e.get("collision_radius_cm")
            r = 0.5 * float(e["collision_width_cm"]) if r is None else float(r)
            return CollisionVolume(shape="disc", cx=cx, cz=cz, width=2.0 * r, depth=2.0 * r,
                                   yaw_deg=yaw, radius=r)
        if cs == "poly" and e.get("collision_polygon_cm"):
            hull = np.asarray(e["collision_polygon_cm"], dtype=np.float64).reshape(-1, 2)
            return CollisionVolume(shape="poly", cx=cx, cz=cz,
                                   width=float(e["collision_width_cm"]),
                                   depth=float(e["collision_depth_cm"]), yaw_deg=yaw, hull_local=hull)
        return CollisionVolume(shape="rect", cx=cx, cz=cz, width=float(e["collision_width_cm"]),
                               depth=float(e["collision_depth_cm"]), yaw_deg=yaw)

    def _inside(e: dict[str, Any], dx: float = 0.0, dz: float = 0.0) -> bool:
        return _volume_of(e, dx, dz).inside_table(table_shape, W, D, table_corner_radius, table_margin_cm)

    # ---------- 边界夹取 + 同层碰撞体防碰撞 ----------
    for _it in range(max_iters):
        changed = False
        # 1) 边界
        for e in entries:
            cx, cz = e["center_xz_cm"]
            vol = _volume_of(e)
            dmg_txt = (f"圆盘碰撞体直径 {e['collision_width_cm']:.1f}cm"
                       if e.get("collision_shape") == "disc"
                       else f"底面尺寸 {e['collision_width_cm']:.1f}x{e['collision_depth_cm']:.1f}cm")
            nx, nz, dx, dz = vol.clamp_inside_table(table_shape, W, D, table_corner_radius, table_margin_cm)
            if abs(dx) <= 1e-6 and abs(dz) <= 1e-6:
                # 碰撞体比桌面还大（如错误标注/视差导致），clamp 会跳过；
                # 至少把中心夹回桌面可用区域内，避免物体被推到桌面外。
                if table_shape == "circle":
                    limr = max(0.0, W / 2.0 - table_margin_cm)
                    dist = math.hypot(cx, cz)
                    if dist > limr > 0:
                        k = limr / dist
                        tx, tz = cx * k, cz * k
                    else:
                        tx, tz = cx, cz
                else:
                    limx = max(0.0, W / 2.0 - table_margin_cm)
                    limz = max(0.0, D / 2.0 - table_margin_cm)
                    tx = min(max(cx, -limx), limx)
                    tz = min(max(cz, -limz), limz)
                if abs(tx - cx) > 1e-6 or abs(tz - cz) > 1e-6:
                    dx, dz = tx - cx, tz - cz
                    nx, nz = tx, tz
                    if _it == 0:
                        shape_txt = "圆形桌面可用范围" if table_shape == "circle" else "桌面可用范围"
                        warnings.append(
                            f"{e['id']}: {dmg_txt} 超出{shape_txt}，"
                            "无法完全置于桌面内，请检查 2D 框/尺寸是否包含物体高度造成的视差")
                elif _it == 0 and not _inside(e):
                    if table_shape == "circle":
                        warnings.append(
                            f"{e['id']}: {dmg_txt} 外接圆超出圆形桌面可用直径，无法完全置于桌面内，请检查标注 / 尺寸")
                    elif table_corner_radius > 1e-6:
                        warnings.append(
                            f"{e['id']}: {dmg_txt} 超出圆角桌面可用范围，"
                            "请检查标注 / 尺寸 / table_corner_radius_cm")
            if abs(dx) > 1e-6 or abs(dz) > 1e-6:
                _move_with_children(e["id"], dx, dz, adjusted)
                changed = True
        # 2) 两两碰撞（仅当竖直区间真实重叠时）；碰撞体两两求 MTD（最小平移向量）
        n = len(entries)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = entries[i], entries[j]
                ya0, ya1 = a["base_y_cm"], a["base_y_cm"] + a["height_cm"]
                yb0, yb1 = b["base_y_cm"], b["base_y_cm"] + b["height_cm"]
                if min(ya1, yb1) - max(ya0, yb0) <= 0.05:
                    continue  # 上下叠放/不接触，不视为碰撞
                # 若 a 在 b 的支撑链上或反之，也在不同层，不会走到这里
                res = _volume_of(a).overlap(_volume_of(b))
                if res is None:
                    continue
                pen, nrm = res
                if pen <= collision_eps_cm:
                    continue
                # 沿最小平移方向推开（法向从 a 指向 b）；预留 0.03cm 间隙，
                # 保证迭代结束后不会留下 >0.05cm 的“检查误差”。
                # 关键：靠桌边的物体可能被边界夹回而陷入“推开-夹回”死循环，
                # 因此先检查移动后是否仍在桌内；若对称推开不可行，则只移动仍在桌内的一方。
                half_push = pen / 2.0 + 0.03
                a_half = _inside(a, -nrm[0] * half_push, -nrm[1] * half_push)
                b_half = _inside(b, nrm[0] * half_push, nrm[1] * half_push)
                if a_half and b_half:
                    _move_with_children(a["id"], -nrm[0] * half_push, -nrm[1] * half_push, adjusted)
                    _move_with_children(b["id"], nrm[0] * half_push, nrm[1] * half_push, adjusted)
                    changed = True
                    continue
                full_push = pen + 0.06
                a_full = _inside(a, -nrm[0] * full_push, -nrm[1] * full_push)
                b_full = _inside(b, nrm[0] * full_push, nrm[1] * full_push)
                if a_full and not b_full:
                    _move_with_children(a["id"], -nrm[0] * full_push, -nrm[1] * full_push, adjusted)
                    changed = True
                elif b_full and not a_full:
                    _move_with_children(b["id"], nrm[0] * full_push, nrm[1] * full_push, adjusted)
                    changed = True
                elif a_full and b_full:
                    _move_with_children(a["id"], -nrm[0] * half_push, -nrm[1] * half_push, adjusted)
                    _move_with_children(b["id"], nrm[0] * half_push, nrm[1] * half_push, adjusted)
                    changed = True
                else:
                    # 双方都无法在不越界的前提下让位（如物体尺寸过大或夹在中间）；
                    # 不再反复推挤，留给最终碰撞检查报告并提示人工复核。
                    if _it == 0:
                        warnings.append(f"{a['id']}/{b['id']}: 桌面空间不足，无法自动消除重叠（pen={pen:.1f}cm），请人工复核")
        if not changed:
            break

    # 最终写回调整量 / 标记
    for e in entries:
        dx, dz = adjusted[e["id"]]
        e["adjustments_cm"] = [round(dx, 3), round(dz, 3)]
        if math.hypot(dx, dz) > 1.5:
            e["needs_review"] = True
            warnings.append(f"{e['id']}: 防碰撞/边界约束移动了 {math.hypot(dx, dz):.2f} cm，请检查布局")
        e["top_y_cm"] = round(e["base_y_cm"] + e["height_cm"], 3)
        e["center_xz_cm"] = [round(float(e["center_xz_cm"][0]), 3), round(float(e["center_xz_cm"][1]), 3)]
        e["yaw_deg"] = round(float(e["yaw_deg"]), 3)
        e["width_cm"] = round(float(e["width_cm"]), 3)
        e["depth_cm"] = round(float(e["depth_cm"]), 3)
        e["collision_width_cm"] = round(float(e["collision_width_cm"]), 3)
        e["collision_depth_cm"] = round(float(e["collision_depth_cm"]), 3)
        if e.get("collision_radius_cm") is not None:
            e["collision_radius_cm"] = round(0.5 * e["collision_width_cm"], 3)
        e["height_cm"] = round(float(e["height_cm"]), 3)
        e["base_y_cm"] = round(float(e["base_y_cm"]), 3)

    # 最终碰撞检查（报告用）
    collisions = []
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            a, b = entries[i], entries[j]
            if min(a["top_y_cm"], b["top_y_cm"]) - max(a["base_y_cm"], b["base_y_cm"]) <= 0.05:
                continue
            res = _volume_of(a).overlap(_volume_of(b))
            if res is not None and res[0] > 0.05:
                collisions.append({"a": a["id"], "b": b["id"], "overlap_cm": round(res[0], 2),
                                   "shapes": [a.get("collision_shape", "rect"), b.get("collision_shape", "rect")]})

    return {
        "scene": spec.get("scene", ""),
        "table_cm": [W, D, T],
        "table_shape": table_shape,
        "table_diameter_cm": table_diameter,
        "table_corner_radius_cm": table_corner_radius,
        "table_height_cm": table_height,
        "scale_reference": spec.get("scale_reference", ""),
        "objects": entries,
        "collisions_remaining": collisions,
        "warnings": warnings,
        "unmatched_detections": [
            {"index": i, "class_name": d.get("class_name"), "semantic": d.get("semantic"),
             "confidence": d.get("confidence"), "bbox": d.get("bbox")}
            for i, d in enumerate(detections) if i not in used_det
        ],
    }