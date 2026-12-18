"""导出 Dandelion 场景目录：metadata.json + 00_desk.obj/.mtl/.png + 01_xxx.obj/..."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .asset_norm import inspect_asset_dims, normalize_asset
from .geometry import OrientedFootprint, yaw_to_quaternion
from .io_utils import ensure_dir, imread_unicode, imwrite_unicode, save_json
from .obj_writer import write_mtl, write_obj_corners
from .procedural import build_object, infer_shape
from .circle_table import resolve_table_geometry
from .textures import crop_oriented_top_texture, crop_quad_texture, mean_rgb_bgr01

MAX_FACES_DEFAULT = 12000


def sanitize_mesh_name(raw: str, fallback: str = "obj") -> str:
    s = re.sub(r"[^0-9A-Za-z_]+", "_", str(raw)).strip("_").lower()
    if not s:
        s = fallback
    if s[0].isdigit():
        s = "o_" + s
    return s


def build_lights(spec: dict[str, Any], table_cm: list[float]) -> list[dict[str, Any]]:
    """生成 Dandelion lights 列表。单位：Dandelion 单位（1 单位 = 10cm）。

    注意：Dandelion 软光栅点/面光源衰减为 1/d²，因此在本场景尺度下强度约 60~300。
    最终亮度可在 Dandelion 灯光 UI 里微调；spec.lights 可覆盖默认灯光。
    """
    cfg = spec.get("lights")
    if cfg:
        lights: list[dict[str, Any]] = []
        for l in cfg:
            pos = l.get("position")
            if pos is None and l.get("position_cm") is not None:
                pos = [float(v) / 10.0 for v in l["position_cm"]]
            if pos is None:
                continue
            out: dict[str, Any] = {
                "position": [float(v) for v in pos],
                "intensity": float(l.get("intensity", 150.0)),
            }
            ltype = str(l.get("type", "point")).lower()
            if ltype == "area":
                out["type"] = "area"
                if l.get("width") is not None:
                    out["width"] = float(l["width"])
                else:
                    out["width"] = float(l.get("width_cm", 30.0)) / 10.0
            else:
                out["type"] = "point"
            lights.append(out)
        if lights:
            return lights

    W, D = float(table_cm[0]), float(table_cm[1])
    wu, du = W / 10.0, D / 10.0
    return [
        # 主光：左前上方的大面光源（Dandelion 软光栅优先用第一个 AreaLight 做 shadow map）
        {"type": "area", "position": [-0.42 * wu, 10.0, 0.55 * du],
         "intensity": 260.0, "width": 3.0},
        # 辅光：右前方点光源
        {"type": "point", "position": [0.55 * wu, 7.0, 0.30 * du], "intensity": 85.0},
        # 轮廓光：后上方点光源
        {"type": "point", "position": [0.0, 6.5, -0.55 * du], "intensity": 60.0},
    ]


def default_camera_metadata(table_cm: list[float], aspect: float = 4.0 / 3.0) -> dict[str, Any]:
    """没有 view1 四角时使用的兜底相机（桌面斜 45° 主视角）。"""
    W, D = float(table_cm[0]), float(table_cm[1])
    wu, du = W / 10.0, D / 10.0
    pos = [0.0, max(9.0, du * 1.35), max(12.0, du * 2.1 + 2.0)]
    return {
        "position": pos,
        "target": [0.0, 0.5, 0.0],
        "near_plane": 0.5,
        "far_plane": max(60.0, float(np.linalg.norm(pos)) * 3.0),
        "fov_y_degrees": 55.0,
        "aspect_ratio": float(aspect),
    }


def _obj_meta(center_units: list[float], yaw_deg: float) -> dict[str, Any]:
    return {
        "center": [float(v) for v in center_units],
        "rotation": yaw_to_quaternion(yaw_deg),
        "scaling": [1.0, 1.0, 1.0],
        "velocity": [0.0, 0.0, 0.0],
        "force": [0.0, 0.0, 0.0],
        "mass": 1.0,
    }


def _load_image_cached(path: Path, cache: dict[str, np.ndarray]) -> np.ndarray:
    key = str(path)
    if key not in cache:
        cache[key] = imread_unicode(path)
    return cache[key]


def _resize_to(img: np.ndarray, out_size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(img, (int(out_size[0]), int(out_size[1])), interpolation=cv2.INTER_AREA)


def resolve_texture_choice(choice: Any, *, footprint: OrientedFootprint | None,
                           rect_top: np.ndarray | None, table_cm: list[float], px_per_cm: float,
                           annotations: dict[str, Any], scene_input_dir: Path, input_root: Path,
                           img_cache: dict[str, np.ndarray], out_size: tuple[int, int] = (512, 512),
                           inset_ratio: float = 0.03,
                           mask_polygon_world: np.ndarray | list | None = None,
                           occluder_polygons_world: list | None = None) -> np.ndarray | None:
    """解析 spec 中的纹理配置，返回 BGR 图像或 None（用程序化默认纹理/纯色）。

    取值：
      - "auto"           : 从校正后的俯视图按物体 footprint 裁切（仅对俯视可见的顶面有意义）
      - "default"/"none" : 不提供纹理（由程序化生成器生成默认纹理或使用材质颜色）
      - "quad:<name>"    : 从 annotations.texture_quads[name] 的斜视图四边形透视裁切
      - 图片路径          : 直接读取文件（相对路径依次相对 scene_input_dir / input_root 解析）
    """
    if choice is None:
        return None
    if isinstance(choice, bool):
        return None if not choice else (crop_oriented_top_texture(
            rect_top, footprint, table_cm, px_per_cm, out_size=out_size, inset_ratio=inset_ratio,
            mask_polygon_world=mask_polygon_world,
            occluder_polygons_world=occluder_polygons_world)
            if rect_top is not None and footprint is not None else None)
    s = str(choice).strip()
    low = s.lower()
    if low in ("", "none", "null", "false", "default"):
        return None
    if low == "auto":
        if rect_top is None or footprint is None:
            return None
        return crop_oriented_top_texture(rect_top, footprint, table_cm, px_per_cm,
                                         out_size=out_size, inset_ratio=inset_ratio,
                                         mask_polygon_world=mask_polygon_world,
                                         occluder_polygons_world=occluder_polygons_world)
    if low.startswith("quad:"):
        qname = s.split(":", 1)[1].strip()
        q = (annotations.get("texture_quads") or {}).get(qname)
        if not q:
            return None
        src = q.get("src", "view1.jpg")
        src_path = Path(src) if Path(src).is_absolute() else (scene_input_dir / src)
        if not src_path.exists():
            src_path = input_root / src
        if not src_path.exists():
            return None
        img = _load_image_cached(src_path, img_cache)
        return crop_quad_texture(img, q["quad"], out_size=out_size, inset=float(q.get("inset", 0.0)))
    # 文件路径
    p = Path(s)
    candidates = [p] if p.is_absolute() else [scene_input_dir / p, input_root / p, input_root / "assets_raw" / p]
    for c in candidates:
        if c.exists():
            return _resize_to(_load_image_cached(c, img_cache), out_size)
    return None


def export_scene_dir(layout: dict[str, Any], spec: dict[str, Any], output_dir: str | Path,
                     rect_top_bgr: np.ndarray | None, table_cm: list[float], px_per_cm: float,
                     annotations: dict[str, Any] | None, scene_input_dir: str | Path,
                     input_root: str | Path, camera_pose: dict[str, Any] | None = None,
                     view1_aspect: float | None = None,
                     max_faces: int = MAX_FACES_DEFAULT,
                     desk_texture_bgr: np.ndarray | None = None) -> dict[str, Any]:
    """把布局结果导出为 Dandelion 场景目录。返回导出报告。"""
    annotations = annotations or {}
    output_dir = ensure_dir(output_dir)
    scene_input_dir = Path(scene_input_dir)
    input_root = Path(input_root)
    table_cm = [float(v) for v in table_cm]
    if len(table_cm) == 2:
        table_cm.append(3.0)
    tg = resolve_table_geometry(
        {**spec, "table_cm": table_cm, "table_shape": layout.get("table_shape", spec.get("table_shape", "rect"))},
        annotations,
    )
    table_shape = tg["table_shape"]
    table_cm = [float(v) for v in tg["table_cm"]]
    table_corner_radius = float(tg.get("table_corner_radius_cm") or 0.0)
    W, D, T = table_cm
    table_height = float(layout.get("table_height_cm", spec.get("table_height_cm", 75.0)))

    # 清理场景目录中旧的导出文件，避免残留
    for pat in ("*.obj", "*.mtl", "*.png", "metadata.json", "scene_build_report.json"):
        for old in output_dir.glob(pat):
            try:
                old.unlink()
            except Exception:
                pass

    img_cache: dict[str, np.ndarray] = {}

    # ---------------- 相机 / 灯光 ----------------
    if camera_pose is not None:
        cam = dict(camera_pose["camera_metadata"])
        cam_source = "solvePnP(view1)"
        if view1_aspect is not None and "aspect_ratio" not in cam:
            cam["aspect_ratio"] = float(view1_aspect)
    else:
        aspect = float(view1_aspect) if view1_aspect else float(spec.get("camera", {}).get("aspect_ratio", 4.0 / 3.0))
        cam = default_camera_metadata(table_cm, aspect)
        cam_source = "default"
    lights = build_lights(spec, table_cm)

    groups: list[dict[str, Any]] = []
    build_objects: list[dict[str, Any]] = []
    warnings: list[str] = []

    # ---------------- 桌体（00_desk） ----------------
    # desk_texture_bgr 为清除物体残影后的桌面木纹（run_pipeline 生成）；缺省回退原始校正图
    desk_tex = desk_texture_bgr if desk_texture_bgr is not None else rect_top_bgr
    if desk_tex is None:
        desk_tex = None  # build_object 会用程序化木纹
    desk_style = {
        "table_shape": table_shape,
        "table_corner_radius_cm": table_corner_radius,
        "leg_style": spec.get("desk_leg_style", "pedestal" if table_shape == "circle" else "legs"),
        "desk_segments": spec.get("desk_segments", 96),
    }
    if spec.get("desk_leg_size_cm") is not None:
        desk_style["leg_size_cm"] = spec.get("desk_leg_size_cm")
    elif table_shape != "circle":
        desk_style["leg_size_cm"] = 5.0
    if spec.get("desk_leg_ring_frac") is not None:
        desk_style["leg_ring_frac"] = spec.get("desk_leg_ring_frac")
    if spec.get("desk_leg_foot_ring_frac") is not None:
        desk_style["leg_foot_ring_frac"] = spec.get("desk_leg_foot_ring_frac")
    if spec.get("desk_leg_azimuth_deg") is not None:
        desk_style["leg_azimuth_deg"] = spec.get("desk_leg_azimuth_deg")
    if spec.get("desk_leg_foot_azimuth_offset_deg") is not None:
        desk_style["leg_foot_azimuth_offset_deg"] = spec.get("desk_leg_foot_azimuth_offset_deg")
    desk = build_object("desk",
                        {"width": W, "depth": D, "thickness": T, "height": table_height,
                         "table_shape": table_shape, "corner_radius": table_corner_radius},
                        textures={"top": desk_tex}, style=desk_style,
                        label="desk")
    desk_name = "desk"
    desk_stem = "00_desk"
    desk_png = None
    if desk["atlas"] is not None:
        desk_png = f"{desk_stem}_tex.png"
        imwrite_unicode(output_dir / desk_png, desk["atlas"])
    mtl_name = f"{desk_name}_mat"
    write_obj_corners(output_dir / f"{desk_stem}.obj", desk_name, desk["mesh"].verts, desk["mesh"].uvs,
                      desk["mesh"].faces, mtllib=f"{desk_stem}.mtl", mat_name=mtl_name, scale_to_units=0.1)
    write_mtl(output_dir / f"{desk_stem}.mtl", mtl_name, kd=desk["kd"], ks=desk["ks"], ns=desk["ns"],
              map_kd=desk_png)
    groups.append({
        "filename": f"{desk_stem}.obj",
        "metadata": {"name": desk_name, "objects_info": {desk_name: _obj_meta([0.0, 0.0, 0.0], 0.0)}},
    })
    build_objects.append({
        "id": "desk", "mesh_name": desk_name, "file": f"{desk_stem}.obj", "texture": desk_png,
        "source": "procedural", "shape": "desk", "faces": desk["mesh"].num_faces,
        "size_cm": {"width": W, "depth": D, "thickness": T, "height": table_height,
                    "corner_radius": table_corner_radius},
        "center_cm": [0.0, 0.0, 0.0], "yaw_deg": 0.0,
    })

    # ---------------- 各物体 ----------------
    used_names: set[str] = {desk_name}
    for n, entry in enumerate(layout.get("objects", [])):
        idx = n + 1
        oid = str(entry["id"])
        mesh_name = sanitize_mesh_name(oid, fallback=f"obj{idx}")
        while mesh_name in used_names:
            mesh_name = f"{mesh_name}_{idx}"
        used_names.add(mesh_name)
        stem = f"{idx:02d}_{mesh_name}"
        label = str(entry.get("label", oid))
        spec_obj = entry.get("spec_object", {}) or {}
        center_cm = [entry["center_xz_cm"][0], entry["base_y_cm"], entry["center_xz_cm"][1]]
        yaw_deg = float(entry["yaw_deg"])
        fp = OrientedFootprint(cx=entry["center_xz_cm"][0], cz=entry["center_xz_cm"][1],
                               width=entry["width_cm"], depth=entry["depth_cm"], yaw_deg=yaw_deg)
        tex_cfg = entry.get("textures") or spec_obj.get("textures") or {}
        mat_cfg = entry.get("material") or spec_obj.get("material") or {}

        if not entry.get("is_external"):
            shape = infer_shape(label, spec_obj.get("shape") or entry.get("shape"))
            dims = dict(entry.get("proc_dims") or {})
            # --- 纹理解析 ---
            textures: dict[str, np.ndarray] = {}
            top_choice = tex_cfg.get("top", "auto")
            # 位于该物体上方的堆叠物体（on_top_of 指向本物体）遮挡的区域需从顶面贴图修补
            occluder_polys: list = []
            for other in layout.get("objects", []):
                if other is entry:
                    continue
                sup = other.get("on_top_of")
                sup_list = sup if isinstance(sup, list) else ([sup] if sup else [])
                if any(str(s) == oid for s in sup_list) and other.get("mask_polygon_world"):
                    occluder_polys.append(other["mask_polygon_world"])
            top_img = resolve_texture_choice(
                top_choice, footprint=fp, rect_top=rect_top_bgr, table_cm=table_cm, px_per_cm=px_per_cm,
                annotations=annotations, scene_input_dir=scene_input_dir, input_root=input_root,
                img_cache=img_cache, out_size=(512, 512), inset_ratio=float(tex_cfg.get("top_inset", 0.03)),
                mask_polygon_world=entry.get("mask_polygon_world"),
                occluder_polygons_world=occluder_polys or None)
            if top_img is not None:
                textures["top"] = top_img
            if shape in ("laptop", "monitor"):
                screen_img = resolve_texture_choice(
                    tex_cfg.get("screen", tex_cfg.get("front", "default")),
                    footprint=None, rect_top=None, table_cm=table_cm, px_per_cm=px_per_cm,
                    annotations=annotations, scene_input_dir=scene_input_dir, input_root=input_root,
                    img_cache=img_cache, out_size=(512, 512))
                if screen_img is not None:
                    textures["screen"] = screen_img
            # --- 样式/材质 ---
            # 不强制注入默认颜色：未显式给 material.color 时，由 build_object 根据
            # 实拍裁图色板自动估计外壳主色（没有裁图时再回退到 DEFAULT_COLORS_RGB）。
            style = {
                "ks": mat_cfg.get("ks"),
                "ns": mat_cfg.get("ns"),
            }
            if mat_cfg.get("color") is not None:
                style["color"] = mat_cfg["color"]
            for extra_key in ("clip_color", "band_color", "corner_radius_cm", "wheel"):
                if mat_cfg.get(extra_key) is not None:
                    style[extra_key] = mat_cfg[extra_key]
            style = {k: v for k, v in style.items() if v is not None}
            if shape == "laptop" and dims.get("screen_tilt_deg") is not None:
                style["screen_tilt_deg"] = dims["screen_tilt_deg"]
            res = build_object(shape, dims, textures=textures, style=style, label=label)
            mesh = res["mesh"]
            png_name = None
            if res["atlas"] is not None:
                png_name = f"{stem}_tex.png"
                imwrite_unicode(output_dir / png_name, res["atlas"])
            mat_name = f"{mesh_name}_mat"
            write_obj_corners(output_dir / f"{stem}.obj", mesh_name, mesh.verts, mesh.uvs, mesh.faces,
                              mtllib=f"{stem}.mtl", mat_name=mat_name, scale_to_units=0.1)
            write_mtl(output_dir / f"{stem}.mtl", mat_name, kd=tuple(res["kd"]), ks=float(res["ks"]),
                      ns=float(res["ns"]), map_kd=png_name)
            groups.append({
                "filename": f"{stem}.obj",
                "metadata": {"name": mesh_name,
                             "objects_info": {mesh_name: _obj_meta([v / 10.0 for v in center_cm], yaw_deg)}},
            })
            build_objects.append({
                "id": oid, "mesh_name": mesh_name, "file": f"{stem}.obj", "mtl": f"{stem}.mtl",
                "texture": png_name, "source": "procedural", "shape": shape,
                "faces": mesh.num_faces,
                "dims_cm": {k: round(float(v), 3) for k, v in dims.items()},
                "center_cm": [round(float(v), 3) for v in center_cm],
                "yaw_deg": round(yaw_deg, 3),
                "footprint_cm": [round(entry["width_cm"], 3), round(entry["depth_cm"], 3)],
                "collision_footprint_cm": [round(entry.get("collision_width_cm", entry["width_cm"]), 3),
                                           round(entry.get("collision_depth_cm", entry["depth_cm"]), 3)],
                "collision_shape": entry.get("collision_shape", "rect"),
                "height_cm": round(float(entry["height_cm"]), 3),
                "scale_basis": entry.get("scale_basis", ""),
                "measured_from": entry.get("measured_from", ""),
                "needs_review": entry.get("needs_review", False),
                "warnings": [],
            })
        else:
            # ---------- 外部资产：归一化 + 重导出 ----------
            asset_path = Path(entry["asset_path"]) if entry.get("asset_path") else None
            if asset_path is None or not asset_path.exists():
                raise FileNotFoundError(f"{oid}: 外部资产不存在 {entry.get('asset_path')}")
            up_axis = spec_obj.get("up_axis", "Y")
            base_off = float(spec_obj.get("asset_yaw_offset_deg", 0.0))
            target_ext = None
            target_height = None
            if spec_obj.get("height_cm") is not None:
                target_height = float(spec_obj["height_cm"])
                if str(up_axis).upper() == "AUTO":
                    target_ext = (float(entry["width_cm"]), float(entry["depth_cm"]), target_height)
            info = inspect_asset_dims(asset_path, up_axis, base_off,
                                      target_extents_cm=target_ext)
            ext = info["extents_raw"]
            total_off = base_off + (90.0 if ext[2] > ext[0] else 0.0)  # 让资产长边对齐局部 X
            allow_drop = bool(spec_obj.get("allow_texture_drop_on_decimate", False))
            mf = int(spec_obj.get("max_faces", max_faces))
            res = normalize_asset(asset_path, output_dir, name=mesh_name, target_long_cm=float(entry["width_cm"]),
                                  up_axis=up_axis, yaw_offset_deg=total_off, max_faces=mf,
                                  allow_texture_drop_on_decimate=allow_drop, file_stem=stem,
                                  target_extents_cm=target_ext, target_height_cm=target_height)
            groups.append({
                "filename": res["obj_file"],
                "metadata": {"name": mesh_name,
                             "objects_info": {mesh_name: _obj_meta([v / 10.0 for v in center_cm], yaw_deg)}},
            })
            build_objects.append({
                "id": oid, "mesh_name": mesh_name, "file": res["obj_file"], "mtl": res["mtl_file"],
                "texture": res["texture_file"], "source": "external", "shape": entry.get("shape", "external"),
                "faces": res["faces"], "original_faces": res["original_faces"],
                "asset_size_cm": res["size_cm"], "asset_yaw_offset_total_deg": total_off,
                "center_cm": [round(float(v), 3) for v in center_cm],
                "yaw_deg": round(yaw_deg, 3),
                "footprint_cm": [round(entry["width_cm"], 3), round(entry["depth_cm"], 3)],
                "collision_footprint_cm": [round(entry.get("collision_width_cm", entry["width_cm"]), 3),
                                           round(entry.get("collision_depth_cm", entry["depth_cm"]), 3)],
                "collision_shape": entry.get("collision_shape", "rect"),
                "height_cm": round(float(entry["height_cm"]), 3),
                "scale_basis": entry.get("scale_basis", ""),
                "measured_from": entry.get("measured_from", ""),
                "needs_review": entry.get("needs_review", False),
                "warnings": res["warnings"],
            })
            for wmsg in res["warnings"]:
                warnings.append(f"{oid}: {wmsg}")

    metadata = {
        "camera": cam,
        "main_camera": cam,
        "lights": lights,
        "groups": groups,
    }
    save_json(output_dir / "metadata.json", metadata)

    total_faces = sum(int(o["faces"]) for o in build_objects)
    report = {
        "scene": layout.get("scene", spec.get("scene", "")),
        "camera_source": cam_source,
        "camera": cam,
        "lights": lights,
        "table_cm": table_cm,
        "table_shape": table_shape,
        "table_diameter_cm": tg.get("table_diameter_cm"),
        "total_objects": len(build_objects),
        "total_faces": total_faces,
        "objects": build_objects,
        "warnings": warnings,
        "layout_warnings": layout.get("warnings", []),
        "collisions_remaining": layout.get("collisions_remaining", []),
    }
    save_json(output_dir / "scene_build_report.json", report)
    return report