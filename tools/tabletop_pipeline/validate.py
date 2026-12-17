"""导出场景的结构与布局约束校验（尽量贴近 Dandelion 的实际读取逻辑）。"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .io_utils import load_json
from .obj_writer import read_obj_basic


def _parse_mtl(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"materials": [], "kd": {}, "map_kd": {}, "ks": {}, "ns": {}}
    cur = None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        key = parts[0]
        try:
            if key == "newmtl" and len(parts) >= 2:
                cur = parts[1]
                info["materials"].append(cur)
            elif key == "Kd" and cur and len(parts) >= 4:
                info["kd"][cur] = [float(v) for v in parts[1:4]]
            elif key == "Ks" and cur and len(parts) >= 4:
                info["ks"][cur] = [float(v) for v in parts[1:4]]
            elif key == "Ns" and cur and len(parts) >= 2:
                info["ns"][cur] = float(parts[1])
            elif key == "map_Kd" and cur and len(parts) >= 2:
                info["map_kd"][cur] = parts[-1]
        except (ValueError, IndexError):
            continue
    return info


def _parse_obj_bounds(path: Path) -> dict[str, Any]:
    xs, ys, zs = [], [], []
    max_index = 0
    max_vt_index = 0
    n_v = n_vt = n_f = 0
    parse_errors: list[str] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for lineno, line in enumerate(f, start=1):
            s = line.strip()
            if s.startswith("v "):
                parts = s.split()
                if len(parts) < 4:
                    parse_errors.append(f"第 {lineno} 行 v 顶点字段不足")
                    continue
                try:
                    xs.append(float(parts[1])); ys.append(float(parts[2])); zs.append(float(parts[3]))
                    n_v += 1
                except ValueError:
                    parse_errors.append(f"第 {lineno} 行 v 顶点非数值")
                except Exception as e:  # noqa: BLE001
                    parse_errors.append(f"第 {lineno} 行 v 顶点解析失败: {e}")
            elif s.startswith("vt "):
                n_vt += 1
                parts = s.split()
                if len(parts) < 3:
                    parse_errors.append(f"第 {lineno} 行 vt 字段不足")
            elif s.startswith("f "):
                toks = s.split()[1:]
                if len(toks) < 3:
                    parse_errors.append(f"第 {lineno} 行面顶点数不足 3")
                    continue
                n_f += 1
                for tok in toks:
                    seg = tok.split("/")
                    try:
                        a = int(seg[0])
                        max_index = max(max_index, a)
                        if len(seg) >= 2 and seg[1]:
                            max_vt_index = max(max_vt_index, int(seg[1]))
                    except ValueError:
                        parse_errors.append(f"第 {lineno} 行面索引非整数: {tok}")
    bounds = None
    if xs:
        bounds = {"min": [min(xs), min(ys), min(zs)], "max": [max(xs), max(ys), max(zs)]}
    return {"n_v": n_v, "n_vt": n_vt, "n_f": n_f, "max_index": max_index,
            "max_vt_index": max_vt_index, "parse_errors": parse_errors, "bounds": bounds}


def validate_scene_dir(scene_dir: str | Path, layout: dict[str, Any] | None = None,
                       expected_objects: int | None = None) -> dict[str, Any]:
    scene_dir = Path(scene_dir)
    errors: list[str] = []
    warnings: list[str] = []
    meta_path = scene_dir / "metadata.json"
    if not meta_path.exists():
        return {"ok": False, "errors": [f"缺少 metadata.json: {meta_path}"], "warnings": [], "summary": {}}
    try:
        meta = load_json(meta_path)
    except Exception as e:
        return {"ok": False, "errors": [f"metadata.json 解析失败: {e}"], "warnings": [], "summary": {}}

    # ---- 相机与灯光 ----
    for cam_key in ("main_camera", "camera"):
        cam = meta.get(cam_key)
        if not isinstance(cam, dict):
            errors.append(f"metadata 缺少 {cam_key}")
            continue
        for k in ("position", "target", "near_plane", "far_plane", "fov_y_degrees", "aspect_ratio"):
            if k not in cam:
                errors.append(f"{cam_key} 缺少字段 {k}")
        for k in ("position", "target"):
            v = cam.get(k)
            if isinstance(v, (list, tuple)):
                if len(v) != 3 or not all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in v):
                    errors.append(f"{cam_key} {k} 必须是 3 个有限数值")
            elif v is not None:
                errors.append(f"{cam_key} {k} 必须是长度为 3 的数组")
        if "position" in cam and "target" in cam:
            try:
                if np.allclose(cam["position"], cam["target"]):
                    errors.append(f"{cam_key} position 与 target 重合")
            except Exception:
                pass
        try:
            if cam.get("near_plane", 0) <= 0 or cam.get("far_plane", 0) <= cam.get("near_plane", 0):
                errors.append(f"{cam_key} near/far 平面不合理")
        except TypeError:
            errors.append(f"{cam_key} near/far 非数值")
        fov = cam.get("fov_y_degrees")
        if fov is not None and not (isinstance(fov, (int, float)) and math.isfinite(float(fov)) and 0.0 < float(fov) < 180.0):
            errors.append(f"{cam_key} fov_y_degrees 非法 (应在 (0,180) 内): {fov}")
        asp = cam.get("aspect_ratio")
        if asp is not None and not (isinstance(asp, (int, float)) and math.isfinite(float(asp)) and float(asp) > 0.0):
            errors.append(f"{cam_key} aspect_ratio 非法 (应 > 0): {asp}")
    lights = meta.get("lights")
    if not isinstance(lights, list) or len(lights) == 0:
        errors.append("metadata.lights 为空")
    else:
        n_area = 0
        for i, l in enumerate(lights):
            if not isinstance(l, dict):
                errors.append(f"lights[{i}] 不是对象")
                continue
            if "position" not in l or "intensity" not in l:
                errors.append(f"lights[{i}] 缺少 position/intensity")
            pos = l.get("position")
            if pos is not None and (not isinstance(pos, (list, tuple)) or len(pos) != 3
                                    or not all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in pos)):
                errors.append(f"lights[{i}] position 必须是 3 个有限数值")
            inten = l.get("intensity")
            if inten is not None and not (isinstance(inten, (int, float)) and math.isfinite(float(inten)) and float(inten) > 0.0):
                errors.append(f"lights[{i}] intensity 应为正有限数: {inten}")
            if str(l.get("type", "point")) == "area":
                n_area += 1
                try:
                    if "width" not in l or float(l.get("width", 0)) <= 0:
                        errors.append(f"lights[{i}] 为 area 但缺少合法 width（Dandelion 加载 area 灯需要 width）")
                except (TypeError, ValueError):
                    errors.append(f"lights[{i}] 为 area 但 width 非数值")
        if n_area == 0:
            warnings.append("lights 中没有 AreaLight；Dandelion 软光栅会退回第一个点光源做阴影，阴影质量一般")

    # ---- groups ----
    groups = meta.get("groups")
    if not isinstance(groups, list) or len(groups) == 0:
        errors.append("metadata.groups 为空")
        groups = []
    total_faces = 0
    total_objects = 0
    n_textures = 0
    seen_mesh_names: set[str] = set()
    for gi, g in enumerate(groups):
        fname = g.get("filename")
        gm = g.get("metadata") or {}
        objects_info = gm.get("objects_info") or {}
        if not fname:
            errors.append(f"groups[{gi}] 缺少 filename")
            continue
        obj_path = scene_dir / fname
        if not obj_path.exists():
            errors.append(f"groups[{gi}] 的 OBJ 不存在: {fname}")
            continue
        if not objects_info:
            errors.append(f"groups[{gi}] ({fname}) objects_info 为空")
            continue
        basic = read_obj_basic(obj_path)
        parsed = _parse_obj_bounds(obj_path)
        for pe in parsed.get("parse_errors", []):
            errors.append(f"{fname}: OBJ 解析异常: {pe}")
        total_faces += parsed["n_f"]
        total_objects += len(objects_info)
        if len(objects_info) != 1:
            warnings.append(f"{fname}: 单文件包含 {len(objects_info)} 个网格（本管线约定每个 OBJ 一个网格）")
        for mesh_name, oinfo in objects_info.items():
            if mesh_name in seen_mesh_names:
                errors.append(f"mesh 名重复: {mesh_name}")
            seen_mesh_names.add(mesh_name)
            if mesh_name not in basic["names"]:
                errors.append(f"{fname}: OBJ 的 o/g 名称 {basic['names']} 不包含 metadata 键 '{mesh_name}'"
                              "（Dandelion 按 Assimp 网格名查 objects_info，会直接抛异常）")
            # 字段完整性/四元数单位长度
            for k, ln in (("center", 3), ("scaling", 3), ("rotation", 4)):
                if k not in oinfo or len(oinfo[k]) != ln:
                    errors.append(f"{fname}:{mesh_name} 的 {k} 字段缺失或长度不为 {ln}")
                elif not all(np.isfinite(float(v)) for v in oinfo[k]):
                    errors.append(f"{fname}:{mesh_name} 的 {k} 含 NaN/Inf")
            rot = oinfo.get("rotation")
            if rot is not None and len(rot) == 4:
                nq = math.sqrt(sum(float(v) ** 2 for v in rot))
                if abs(nq - 1.0) > 1e-3:
                    errors.append(f"{fname}:{mesh_name} rotation 四元数未归一化 (norm={nq:.4f})")
                elif max(abs(float(rot[0])), abs(float(rot[2]))) > 1e-3:
                    errors.append(f"{fname}:{mesh_name} rotation 不是纯 yaw 四元数 (x={rot[0]}, z={rot[2]})")
            if oinfo.get("scaling") is not None:
                if any(abs(float(v) - 1.0) > 1e-6 for v in oinfo["scaling"]):
                    warnings.append(f"{fname}:{mesh_name} scaling 不为 [1,1,1]（本管线几何已烘入尺度）")
            # 垂直范围
            b = parsed["bounds"]
            if b is None:
                errors.append(f"{fname}: OBJ 没有顶点")
            else:
                if not all(np.isfinite(b["min"] + b["max"])):
                    errors.append(f"{fname}: 顶点含 NaN/Inf")
                is_desk = fname.startswith("00_") or mesh_name == "desk"
                if not is_desk:
                    if abs(b["min"][1]) > 0.05:
                        errors.append(f"{fname}: 物体底面不在 y=0（min_y={b['min'][1]:.4f} 单位）")
                    if float(oinfo.get("center", [0, 0, 0])[1]) < -0.01:
                        errors.append(f"{fname}: center.y 为负（物体穿桌）")
                else:
                    if abs(b["max"][1]) > 0.05:
                        errors.append(f"{fname}: 桌面顶面不在 y=0（max_y={b['max'][1]:.4f} 单位）")
        if parsed["max_index"] > parsed["n_v"]:
            errors.append(f"{fname}: 面索引越界 (max={parsed['max_index']}, n_v={parsed['n_v']})")
        if parsed.get("max_vt_index", 0) > parsed["n_vt"]:
            errors.append(f"{fname}: UV 索引越界 (max={parsed['max_vt_index']}, n_vt={parsed['n_vt']})")
        if parsed["n_f"] == 0:
            errors.append(f"{fname}: 没有三角面")
        # 材质与贴图
        if basic["mtllib"]:
            mtl_path = scene_dir / basic["mtllib"]
            if not mtl_path.exists():
                errors.append(f"{fname}: mtllib 指向的 {basic['mtllib']} 不存在")
            else:
                mtl = _parse_mtl(mtl_path)
                for um in set(basic["usemtl"]):
                    if um not in mtl["materials"]:
                        errors.append(f"{fname}: usemtl '{um}' 在 {basic['mtllib']} 中没有对应 newmtl")
                    if um in mtl["map_kd"]:
                        tex = mtl["map_kd"][um]
                        tex_path = mtl_path.parent / tex
                        if not tex_path.exists():
                            errors.append(f"{mtl_path.name}: map_Kd 指向的贴图不存在: {tex}")
                        else:
                            n_textures += 1
                            if tex_path.stat().st_size < 100:
                                errors.append(f"贴图文件疑似为空: {tex}")
                for um, kd in mtl["kd"].items():
                    if any(not np.isfinite(v) for v in kd):
                        errors.append(f"{mtl_path.name}: Kd 含非法值")
        else:
            warnings.append(f"{fname}: OBJ 没有 mtllib（Dandelion 将使用默认材质）")
        if parsed["n_f"] > 20000:
            warnings.append(f"{fname}: 面数 {parsed['n_f']} 超过 20000（组内建议 5k–15k）")

    # ---- 与布局报告交叉校验 ----
    report_path = scene_dir / "scene_build_report.json"
    if report_path.exists():
        rep = load_json(report_path)
        if rep.get("collisions_remaining"):
            for c in rep["collisions_remaining"]:
                errors.append(f"布局仍有碰撞: {c}")
        for o in rep.get("objects", []):
            if o.get("needs_review"):
                warnings.append(f"{o.get('id')}: needs_review=True（{o.get('measured_from', '')}）")
            for wmsg in o.get("warnings", []) or []:
                warnings.append(f"{o.get('id')}: {wmsg}")
        if expected_objects is not None and len(rep.get("objects", [])) != expected_objects:
            errors.append(f"对象数量不一致: 报告 {len(rep.get('objects', []))} vs 预期 {expected_objects}")
    if layout is not None:
        if layout.get("collisions_remaining"):
            for c in layout["collisions_remaining"]:
                errors.append(f"布局仍有碰撞: {c}")
        # 形状感知碰撞体自检：圆盘半径与碰撞足迹一致 / 凸包多边形顶点完整 / 类型合法
        for e in layout.get("objects", []) or []:
            cs = e.get("collision_shape")
            eid = e.get("id")
            if cs == "disc":
                r = e.get("collision_radius_cm")
                cw = float(e.get("collision_width_cm", 0.0))
                cd = float(e.get("collision_depth_cm", 0.0))
                if r is None or not math.isfinite(float(r)) or float(r) <= 0.0 \
                        or abs(2.0 * float(r) - cw) > 0.05 or abs(2.0 * float(r) - cd) > 0.05:
                    errors.append(f"{eid}: 圆盘碰撞体半径与 collision_width/depth 不一致 (r={r}, {cw}x{cd})")
            elif cs == "poly":
                pg = e.get("collision_polygon_cm") or []
                ok = len(pg) >= 3 and all(len(pt) == 2 and all(math.isfinite(float(v)) for v in pt) for pt in pg)
                if not ok:
                    errors.append(f"{eid}: 凸多边形碰撞体顶点缺失或非法 (n={len(pg)})")
            elif cs not in (None, "rect"):
                errors.append(f"{eid}: 未知 collision_shape={cs}")
    if expected_objects is not None and total_objects != expected_objects:
        errors.append(f"场景对象数 {total_objects} != 预期 {expected_objects}")

    summary = {
        "scene_dir": str(scene_dir),
        "groups": len(groups),
        "objects": total_objects,
        "total_faces": total_faces,
        "textures": n_textures,
        "lights": len(lights) if isinstance(lights, list) else 0,
    }
    return {"ok": len(errors) == 0, "errors": errors, "warnings": warnings, "summary": summary}