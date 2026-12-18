"""外部 3D 资产（Tripo / 腾讯混元等）的减面与坐标系归一化。

输入：任意外部 OBJ/GLB/PLY 等（推荐 Tripo 导出 OBJ + MTL + 漫反射 PNG）
处理：
1. 读入网格（trimesh），支持 Z 轴朝上自动转 Y 轴朝上；
2. 可选绕 Y 轴的资产朝向补偿（asset_yaw_offset_deg，使物体"正面"朝向 -Z，即局部 +Z 为正面）；
3. 清理退化面；若面数超过 max_faces，则做二次误差减面：带贴图资产默认使用
   "最近表面点 + 重心坐标"UV 重投影保住 UV（不再跳过减面），无法重投影时才保留原网格；
4. 归一化：XZ 居中、底面 y=0，长边缩放至布局阶段测得的真实尺寸（cm）；
5. 以 Dandelion 单位（1 单位 = 10 cm）重写 OBJ/MTL/PNG（g <name> 与 metadata 键一致）。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .io_utils import ensure_dir, imwrite_unicode
from .obj_writer import write_mtl, write_obj, write_obj_corner_uvs
from .textures import mean_rgb_bgr01

# 把源资产「朝上轴」旋转到管线统一的 +Y 朝上（右手旋转，det=+1）。
# 例如 Z-up 资产 (x, y, z) -> (x, z, -y)：原 +Z 映射到 +Y，原 +Y 映射到 -Z。
# 注意旧实现 [[1,0,0],[0,0,-1],[0,1,0]] 把原 +Z 映到了 -Y（上下颠倒），仅适用于 -Z 朝上的资产。
_Z_TO_Y = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
_NEG_Z_TO_Y = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
_X_TO_Y = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
_NEG_X_TO_Y = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
UP_AXIS_MATRICES = {
    "Y": np.eye(3),
    "Z": _Z_TO_Y,
    "Z-UP": _Z_TO_Y,
    "-Z": _NEG_Z_TO_Y,
    "NEG_Z": _NEG_Z_TO_Y,
    "X": _X_TO_Y,
    "-X": _NEG_X_TO_Y,
    "-Y": np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]),
}

# 超过该面数且带可保留顶点 UV 的外部网格直接走保 UV 顶点聚类：
# 首先百万面级 QEM 耗时数分钟，其次多 UV 岛（UV 接缝顶点未焊合）常让 QEM 退化，
# 最后仍会落到聚类兜底；直接聚类既保留 UV 又避免无意义的长时间等待。
UV_CLUSTER_DIRECT_FACE_THRESHOLD = 300_000


def enumerate_y_up_rotations() -> list[np.ndarray]:
    """枚举 24 个将某一坐标轴转到 +Y 的右手旋转矩阵（参考 final_xy_alignment 的轴对齐）。"""
    mats: list[np.ndarray] = []
    for y_axis in range(3):
        for sy in (1.0, -1.0):
            row_y = np.zeros(3)
            row_y[y_axis] = sy
            rem = [a for a in range(3) if a != y_axis]
            for x_axis in rem:
                for sx in (1.0, -1.0):
                    row_x = np.zeros(3)
                    row_x[x_axis] = sx
                    row_z = np.cross(row_x, row_y)
                    mats.append(np.stack([row_x, row_y, row_z], axis=0))
    return mats


def auto_align_mesh_axes(verts: np.ndarray, target_extents_cm: tuple[float, float, float] | None = None,
                         min_aspect_for_thin: float = 5.0) -> tuple[np.ndarray, dict[str, Any]]:
    """自动把网格对齐到“+Y 朝上、XZ 长边沿 +X”的标准坐标系。

    对应 TabletopGen ``final_xy_alignment.py`` 的轴对齐思路并做了扩展：
    - 有目标尺寸 (width, depth, height) 时，选使旋转后三轴包围尺寸与目标尺寸
      最一致的旋转（含薄物体最小轴 -> Y、长轴 -> X 的处理）；
    - 无目标尺寸时采用薄物体启发式（max/min > 5 时最小轴朝上），否则保持
      原 Y 朝上并只确保 XZ 长边沿 X。
    """
    V = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    ext0 = V.max(axis=0) - V.min(axis=0)
    ext0 = np.maximum(ext0, 1e-9)
    thin = bool(float(ext0.max() / ext0.min()) > float(min_aspect_for_thin))
    best_M: np.ndarray | None = None
    best_loss = float("inf")
    method = "target_extents_match" if target_extents_cm is not None else "thin_object_heuristic"
    if target_extents_cm is not None:
        tgt = np.asarray(target_extents_cm, dtype=np.float64).reshape(-1)
        if tgt.size < 3:
            tgt = None
        else:
            tgt = np.maximum(tgt[:3], 1e-6)
    else:
        tgt = None

    for M in enumerate_y_up_rotations():
        Vr = V @ M.T
        e = Vr.max(axis=0) - Vr.min(axis=0)
        e = np.maximum(e, 1e-9)
        if tgt is not None:
            # 目标尺寸语义为 (宽/局部X长边, 深/局部Z短边, 高/局部Y朝上)；
            # 允许 X/Z 互换（平面内 90°），但不允许把高度轴误当成长/宽轴。
            tw, td, th = float(tgt[0]), float(tgt[1]), float(tgt[2])
            tw, td, th = max(tw, 1e-6), max(td, 1e-6), max(th, 1e-6)
            l1 = (math.log(e[0] / tw) ** 2 + math.log(e[1] / th) ** 2
                  + math.log(e[2] / td) ** 2) / 3.0
            l2 = (math.log(e[2] / tw) ** 2 + math.log(e[1] / th) ** 2
                  + math.log(e[0] / td) ** 2) / 3.0
            loss = float(min(l1, l2))
        else:
            # 无目标尺寸：薄物体让最小轴朝上；其余保持 Y 轴不变并偏好 X 为长边
            loss = 0.0
            if thin and e[1] > 1.0001 * min(e[0], e[2]):
                loss += 10.0 + float(e[1] / max(min(e[0], e[2]), 1e-9))
            if e[0] + 1e-9 < e[2]:
                loss += 0.5 + float(e[2] / max(e[0], 1e-9)) * 0.01
            # 非薄物体优先保留原始 up 轴为 Y
            if not thin and not np.allclose(M[1], np.array([0.0, 1.0, 0.0])):
                loss += 0.2
        # 平局打破：偏好 X 长于 Z（局部 +X 为长边）
        if e[0] + 1e-9 < e[2]:
            loss += 1e-4
        # 朝向符号：优先正轴朝上/朝前，避免把直立物体判成倒置（上下翻转）
        if float(np.sum(M[1])) < 0:
            loss += 0.5
        if float(np.sum(M[0])) < 0:
            loss += 0.1
        if loss < best_loss - 1e-12:
            best_loss = loss
            best_M = M
    assert best_M is not None
    V_out = V @ best_M.T
    ext_out = V_out.max(axis=0) - V_out.min(axis=0)
    info = {
        "method": method,
        "thin_object": thin,
        "aspect_ratio": float(ext0.max() / ext0.min()),
        "extents_before": [round(float(v), 4) for v in ext0],
        "extents_after": [round(float(v), 4) for v in ext_out],
        "rotation_matrix": [[round(float(v), 6) for v in row] for row in best_M],
        "changed": bool(not np.allclose(best_M, np.eye(3))),
    }
    return V_out, info


def _rotate_y(verts: np.ndarray, deg: float) -> np.ndarray:
    if abs(deg) < 1e-9:
        return verts
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return verts @ R.T


def load_mesh_any(path: str | Path):
    """用 trimesh 读入任意网格，返回 trimesh.Trimesh（若为多几何 scene 则合并）。"""
    import trimesh

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"外部资产不存在: {p}")
    suffix = p.suffix.lower()
    if suffix == ".obj":
        loaded = trimesh.load(str(p), file_type="obj", force="scene", process=False)
    else:
        loaded = trimesh.load(str(p), force="scene", process=False)
    if isinstance(loaded, trimesh.Scene):
        geoms = list(loaded.geometry.values())
        if len(geoms) == 0:
            raise ValueError(f"资产中没有几何体: {p}")
        if len(geoms) == 1:
            mesh = geoms[0].copy()
            # 应用节点变换（若 OBJ 被放在带变换的节点下）
            try:
                for node_name in loaded.graph.nodes_geometry:
                    tf, geom_name = loaded.graph[node_name]
                    if geom_name in loaded.geometry:
                        mesh = loaded.geometry[geom_name].copy()
                        mesh.apply_transform(tf)
                        break
            except Exception:
                pass
        else:
            mesh = loaded.dump(concatenate=True)
    else:
        mesh = loaded
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"无法解析为三角网格: {p}")
    return mesh


def _load_obj_vertices_only(path: str | Path) -> np.ndarray:
    """快速扫描 OBJ 的 ``v`` 行，仅返回顶点数组（供尺寸/朝上轴预检）。

    避免为读取包围盒而对百万面 OBJ 做完整 trimesh 解析（面/法线/UV/材质）；
    兼容前导空白、科学计数法与额外的 w 分量。
    """
    verts: list[tuple[float, float, float]] = []
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b"v "):
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
                    except ValueError:
                        continue
    if not verts:
        raise ValueError(f"OBJ 中没有顶点: {path}")
    return np.asarray(verts, dtype=np.float64)


def _closest_point_on_tris(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray):
    """向量化求点 p 到三角形 (a,b,c) 的最近点及重心坐标（Ericson 算法）。

    p: (N,3)；a/b/c: (N,M,3)。返回 (closest (N,M,3), bary (N,M,3))。
    """
    ab = b - a
    ac = c - a
    ap = p[:, None, :] - a
    d1 = np.einsum("nmk,nmk->nm", ab, ap)
    d2 = np.einsum("nmk,nmk->nm", ac, ap)
    bp = p[:, None, :] - b
    d3 = np.einsum("nmk,nmk->nm", ab, bp)
    d4 = np.einsum("nmk,nmk->nm", ac, bp)
    cp = p[:, None, :] - c
    d5 = np.einsum("nmk,nmk->nm", ab, cp)
    d6 = np.einsum("nmk,nmk->nm", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    inv = 1.0 / np.where(np.abs(denom) > 1e-20, denom, 1.0)
    v = vb * inv
    w = vc * inv
    u = 1.0 - v - w
    u_out, v_out, w_out = u.copy(), v.copy(), w.copy()

    def _safe_div(num, den):
        return num / np.where(np.abs(den) > 1e-20, den, 1.0)

    m = (d1 <= 0) & (d2 <= 0)
    u_out[m], v_out[m], w_out[m] = 1.0, 0.0, 0.0
    m = (d3 >= 0) & (d4 <= d3)
    u_out[m], v_out[m], w_out[m] = 0.0, 1.0, 0.0
    m = (d6 >= 0) & (d5 <= d6)
    u_out[m], v_out[m], w_out[m] = 0.0, 0.0, 1.0
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = _safe_div(d1, d1 - d3)
    u_out[m], v_out[m], w_out[m] = (1.0 - t)[m], t[m], 0.0
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t = _safe_div(d2, d2 - d6)
    u_out[m], v_out[m], w_out[m] = (1.0 - t)[m], 0.0, t[m]
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    t = _safe_div(d4 - d3, (d4 - d3) + (d5 - d6))
    u_out[m], v_out[m], w_out[m] = 0.0, (1.0 - t)[m], t[m]
    q = a * u_out[..., None] + b * v_out[..., None] + c * w_out[..., None]
    return q, np.stack([u_out, v_out, w_out], axis=-1)


def transfer_uv_barycentric(src_V: np.ndarray, src_F: np.ndarray, src_UV: np.ndarray,
                            query_V: np.ndarray, k: int = 10) -> tuple[np.ndarray, float]:
    """把原网格顶点 UV 通过"最近表面点 + 重心坐标插值"转移到新顶点（减面后保 UV）。

    trimesh/fast-simplification 的二次误差减面只输出顶点与面，会丢弃 UV；
    对新顶点 p，在原始表面找最近点 q = u·A + v·B + w·C（所在原三角形），
    则 UV(p) = u·UV(A) + v·UV(B) + w·UV(C)。用 scipy cKDTree 在
    (原顶点 + 面重心) 上找 k 近邻候选三角形，再精确求最近点，避免 O(N·M) 暴力。
    返回 (新 UV (N,2), 最大最近点距离)。
    """
    try:
        from scipy.spatial import cKDTree
    except Exception as e:  # pragma: no cover
        raise RuntimeError("UV 重投影需要 scipy（pip install scipy）") from e

    V = np.asarray(src_V, dtype=np.float64)
    F = np.asarray(src_F, dtype=np.int64)
    UV = np.asarray(src_UV, dtype=np.float64)
    Q = np.asarray(query_V, dtype=np.float64)
    nv = len(V)
    if nv == 0 or len(F) == 0 or len(Q) == 0:
        return np.zeros((len(Q), 2), dtype=np.float64), 0.0

    # 顶点 -> 相邻面（CSR 结构）
    incident: list[list[int]] = [[] for _ in range(nv)]
    for fi, tri in enumerate(F):
        incident[int(tri[0])].append(fi)
        incident[int(tri[1])].append(fi)
        incident[int(tri[2])].append(fi)
    deg = np.array([len(x) for x in incident], dtype=np.int64)
    off = np.zeros(nv + 1, dtype=np.int64)
    off[1:] = np.cumsum(deg)
    flat = np.array([fi for lst in incident for fi in lst], dtype=np.int64)

    centroids = V[F].mean(axis=1)
    tree = cKDTree(np.vstack([V, centroids]))
    kk = int(min(max(1, k), len(V) + len(F)))
    _, idx = tree.query(Q, k=kk)
    if kk == 1:
        idx = idx[:, None]

    best_d = np.full(len(Q), np.inf, dtype=np.float64)
    best_uv = np.zeros((len(Q), 2), dtype=np.float64)

    def _update(sel: np.ndarray, cand_faces: np.ndarray) -> None:
        if len(sel) == 0:
            return
        cf = np.asarray(cand_faces, dtype=np.int64)
        tri = F[cf]
        a = V[tri[..., 0]]
        b = V[tri[..., 1]]
        c = V[tri[..., 2]]
        q, bary = _closest_point_on_tris(Q[sel], a, b, c)
        dd = np.linalg.norm(q - Q[sel][:, None, :], axis=-1)
        m = np.argmin(dd, axis=1)
        rows = np.arange(len(sel))
        md = dd[rows, m]
        better = md < best_d[sel]
        if np.any(better):
            rs = rows[better]
            qsel = sel[rs]
            fsel = cf[rs, m[better]]
            wsel = bary[rs, m[better]]
            tri_uv = UV[F[fsel]]
            best_uv[qsel] = np.einsum("nk,nkc->nc", wsel, tri_uv)
            best_d[qsel] = md[better]

    for j in range(kk):
        ids = idx[:, j]
        # 1) 最近的是原顶点：收集其所有相邻面，按度数分组向量化
        vi = np.where(ids < nv)[0]
        if len(vi):
            vids = ids[vi]
            for dval in np.unique(deg[vids]):
                if dval <= 0:
                    continue
                mask = deg[vids] == dval
                sel = vi[mask]
                vv = vids[mask]
                starts = off[vv][:, None] + np.arange(int(dval))[None, :]
                _update(sel, flat[starts])
        # 2) 最近的是面重心：直接把该面作为候选
        ci = np.where(ids >= nv)[0]
        if len(ci):
            _update(ci, (ids[ci] - nv)[:, None])
    return best_uv, float(np.max(best_d)) if len(best_d) else 0.0


def _extract_texture(mesh) -> tuple[np.ndarray | None, bool]:
    """尝试从 trimesh 网格中取出漫反射贴图。返回 (BGR 图像 | None, 是否有 UV)。"""
    uv = getattr(mesh.visual, "uv", None)
    has_uv = uv is not None and len(uv) == len(mesh.vertices)
    img = None
    try:
        mat = getattr(mesh.visual, "material", None)
        if mat is not None:
            pil_img = None
            if hasattr(mat, "image") and mat.image is not None:
                pil_img = mat.image
            elif hasattr(mat, "baseColorTexture") and mat.baseColorTexture is not None:
                pil_img = mat.baseColorTexture
            if pil_img is not None:
                if hasattr(pil_img, "convert"):
                    pil_img = pil_img.convert("RGB")
                    img = np.array(pil_img)[:, :, ::-1].copy()  # RGB->BGR
    except Exception:
        img = None
    return img, bool(has_uv)


def _material_color(mesh, tex_bgr: np.ndarray | None) -> tuple[float, float, float]:
    if tex_bgr is not None:
        return mean_rgb_bgr01(tex_bgr)
    try:
        mat = getattr(mesh.visual, "material", None)
        if mat is not None:
            for attr in ("baseColorFactor", "diffuse", "kd"):
                val = getattr(mat, attr, None)
                if val is not None:
                    arr = np.asarray(val, dtype=np.float64).reshape(-1)
                    if arr.size >= 3:
                        arr = arr[:3]
                        if arr.max() > 1.0:
                            arr = arr / 255.0
                        return float(arr[0]), float(arr[1]), float(arr[2])
    except Exception:
        pass
    return (0.65, 0.65, 0.68)


def _cluster_decimate_with_uv(V: np.ndarray, F: np.ndarray, UV: np.ndarray,
                              target_faces: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """保 UV 的顶点聚类减面（接缝鲁棒兜底）。

    以规则体素格子把顶点聚类到格子内原始顶点质心，逐面记录其来源原始三角面，
    并直接复制来源面的三个角点 UV，因此每个面角点携带独立的 UV 索引：UV 接缝
    两侧的面保留各自图集坐标，不会跨图集插值。常用于高面数且沿 UV 接缝严重
    分裂的扫描/生成资产（QEM 会把接缝岛屿拆成裂缝）。
    """
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    UV = np.asarray(UV, dtype=np.float64)
    if len(UV) != len(V):
        raise ValueError("顶点聚类 UV 绑定需要逐顶点 UV")
    UVF = UV[F].copy()  # (M,3,2) 每面角点 UV（管线内部 v 向下约定）
    mn = V.min(axis=0)
    ext = np.maximum(V.max(axis=0) - mn, 1e-9)
    diag = float(np.linalg.norm(ext))
    target = max(4, int(target_faces))

    # 抽样估计原始表面积，用于初始化体素边长（随后按实测面数迭代修正）
    stride = max(1, len(F) // 50000)
    Fs = F[::stride]
    tri_s = V[Fs]
    area_est = float(np.sum(np.linalg.norm(
        np.cross(tri_s[:, 1] - tri_s[:, 0], tri_s[:, 2] - tri_s[:, 0]), axis=1)) * 0.5 * stride)
    area_est = max(area_est, 1e-12)
    cell = float(np.sqrt(max(12.0 * area_est / target, 1e-12)))
    cell = min(max(cell, diag * 5e-4), diag * 0.25)

    def _cluster_once(step: float):
        cid = np.floor((V - mn) / step).astype(np.int64)
        nxy = np.maximum(cid.max(axis=0) + 1, 1)
        flat = (cid[:, 0] * nxy[1] + cid[:, 1]) * nxy[2] + cid[:, 2]
        _, first_idx, inv, counts = np.unique(
            flat, return_index=True, return_inverse=True, return_counts=True)
        nc = len(first_idx)
        Vc = np.zeros((nc, 3), dtype=np.float64)
        np.add.at(Vc, inv, V)
        Vc /= counts[:, None]
        F2 = inv[F]
        ok = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 2] != F2[:, 0])
        idx_ok = np.where(ok)[0]
        F2 = F2[ok]
        U2 = UVF[idx_ok]
        if len(F2) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3, 2)), 0
        # 去重面：合并后同一顶点三元组只保留一个来源面
        fs = np.sort(F2, axis=1)
        fkey = (fs[:, 0].astype(np.int64) * nc + fs[:, 1]) * nc + fs[:, 2]
        _, keep = np.unique(fkey, return_index=True)
        keep.sort()
        F2 = F2[keep]
        U2 = U2[keep]
        orig_idx = idx_ok[keep]
        # 朝向与原始面对齐（格子质心可能让少数薄面翻面）
        tri_new = Vc[F2]
        n_new = np.cross(tri_new[:, 1] - tri_new[:, 0], tri_new[:, 2] - tri_new[:, 0])
        tri_old = V[F[orig_idx]]
        n_old = np.cross(tri_old[:, 1] - tri_old[:, 0], tri_old[:, 2] - tri_old[:, 0])
        flip = np.einsum("ij,ij->i", n_new, n_old) < 0.0
        if np.any(flip):
            F2[flip] = F2[flip][:, [0, 2, 1]]
            U2[flip] = U2[flip][:, [0, 2, 1]]
            n_new[flip] = -n_new[flip]
        area_ok = np.linalg.norm(n_new, axis=1) > diag * diag * 1e-12
        F2 = F2[area_ok]
        U2 = U2[area_ok]
        # 去除未被引用的聚类顶点
        used = np.unique(F2)
        remap = -np.ones(nc, dtype=np.int64)
        remap[used] = np.arange(len(used), dtype=np.int64)
        Vc = Vc[used]
        F2 = remap[F2]
        return Vc, F2, U2, int(len(F2))

    best = None
    best_diff = float("inf")
    for _ in range(5):
        Vc, F2, U2, nf = _cluster_once(cell)
        diff = abs(nf - target) / max(target, 1)
        if diff < best_diff:
            best = (Vc, F2, U2)
            best_diff = diff
        if 0.8 * target <= nf <= 1.25 * target:
            break
        if nf == 0:
            cell *= 0.6
        else:
            cell *= float(np.sqrt(nf / target))
            cell = min(max(cell, diag * 5e-4), diag * 0.35)
    assert best is not None
    return best


def _welded_connectivity_stats(V: np.ndarray, F: np.ndarray) -> dict[str, float]:
    """按位置焊合后统计网格边界边比例，用于识别减面引入的 UV 裂缝。

    返回 boundary_edges（只被一个面使用的边）、nonmanifold_edges（被三个及以上面使用）、
    edge_count、boundary_ratio 与 nonmanifold_ratio。焊合只基于几何位置，与 UV 索引无关，
    因此 UV 接缝本身不算边界；若减面把接缝两侧顶点拉裂，就会出现大量边界边。
    """
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    if len(V) == 0 or len(F) == 0:
        return {"boundary_edges": 0, "nonmanifold_edges": 0, "edge_count": 0,
                "boundary_ratio": 0.0, "nonmanifold_ratio": 0.0}
    diag = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0))) or 1.0
    q = np.round(V / (diag * 1e-6)).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    Fw = inv[F]
    ok = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 2] != Fw[:, 0])
    Fw = Fw[ok]
    if len(Fw) == 0:
        return {"boundary_edges": 0, "nonmanifold_edges": 0, "edge_count": 0,
                "boundary_ratio": 0.0, "nonmanifold_ratio": 0.0}
    # 面去重（忽略绕序）后统计无向边使用次数
    fs = np.sort(Fw, axis=1)
    _, keep = np.unique(fs, axis=0, return_index=True)
    Fw = Fw[np.sort(keep)]
    edges = np.vstack([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    _, cnt = np.unique(edges, axis=0, return_counts=True)
    n_edges = int(len(cnt))
    nb = int((cnt == 1).sum())
    nm = int((cnt > 2).sum())
    return {"boundary_edges": nb, "nonmanifold_edges": nm, "edge_count": n_edges,
            "boundary_ratio": nb / max(n_edges, 1),
            "nonmanifold_ratio": nm / max(n_edges, 1)}


def normalize_asset(src_path: str | Path, out_dir: str | Path, name: str,
                    target_long_cm: float, up_axis: str = "Y",
                    yaw_offset_deg: float = 0.0, max_faces: int = 12000,
                    allow_texture_drop_on_decimate: bool = False,
                    write_mtl_map: bool = True,
                    file_stem: str | None = None,
                    target_extents_cm: tuple[float, float, float] | None = None,
                    target_height_cm: float | None = None) -> dict[str, Any]:
    """把外部资产归一化并写出到场景目录（OBJ/MTL/PNG，单位=Dandelion 单位）。

    up_axis="auto" 时启用自动轴对齐（参考 TabletopGen final_xy_alignment）。
    target_height_cm 非空时在保持 XZ 足迹（长边 target_long_cm）不变的前提下，
    单独按目标高度校正 Y 向比例（用于规格中已按实拍标定高度的外部资产）。
    """
    import trimesh

    out_dir = ensure_dir(out_dir)
    mesh = load_mesh_any(src_path)
    orig_faces = int(len(mesh.faces))
    warnings: list[str] = []

    V = np.asarray(mesh.vertices, dtype=np.float64).copy()
    F = np.asarray(mesh.faces, dtype=np.int64).copy()
    UV = getattr(mesh.visual, "uv", None)
    UV = None if UV is None else np.asarray(UV, dtype=np.float64).copy()
    if UV is not None and len(UV) and str(src_path).lower().endswith(".obj"):
        # trimesh 按 OBJ 约定返回 v 向上；管线内部统一 v 向下（write_obj 写盘时再翻回 v 向上），
        # 否则外部 OBJ 资产重导出后 vt 上下镜像。
        UV[:, 1] = 1.0 - UV[:, 1]
    tex_bgr, has_uv = _extract_texture(mesh)

    # 1) 朝上轴转换（支持 auto 自动轴对齐）
    key = (up_axis or "Y").upper()
    axis_alignment: dict[str, Any] | None = None
    if key == "AUTO":
        V, axis_alignment = auto_align_mesh_axes(V, target_extents_cm)
        if axis_alignment.get("changed"):
            warnings.append(
                "自动轴对齐：{0} (前 {1} -> 后 {2})".format(
                    axis_alignment["method"], axis_alignment["extents_before"],
                    axis_alignment["extents_after"]))
    else:
        M_up = UP_AXIS_MATRICES.get(key)
        if M_up is None:
            warnings.append(f"未知 up_axis={up_axis}，按 Y 朝上处理")
            M_up = np.eye(3)
        V = V @ M_up.T
    # 2) 绕 Y 轴朝向补偿
    V = _rotate_y(V, yaw_offset_deg)

    # 3) 清理退化面
    def _clean(V_, F_, UV_):
        tri = V_[F_]
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        keep = area > 1e-12
        F2 = F_[keep]
        used = np.zeros(len(V_), dtype=bool)
        used[F2.reshape(-1)] = True
        remap = -np.ones(len(V_), dtype=np.int64)
        remap[used] = np.arange(int(used.sum()))
        V2 = V_[used]
        F2 = remap[F2]
        UV2 = UV_[used] if UV_ is not None and len(UV_) == len(V_) else UV_
        return V2, F2, UV2

    V, F, UV = _clean(V, F, UV)
    UV_corners: np.ndarray | None = (
        UV[F].copy() if (UV is not None and len(UV) == len(V)) else None)
    uv_corner_mode = False

    # 4) 面数控制（减少 GPU/软光栅负担；组内建议单物体 5k-15k，本管线默认上限 12k）
    out_faces = int(len(F))
    if max_faces and len(F) > max_faces:
        has_vertex_uv = UV is not None and len(UV) == len(V)
        can_preserve_uv = has_vertex_uv and (not allow_texture_drop_on_decimate)
        can_decimate = (not has_uv) or allow_texture_drop_on_decimate or can_preserve_uv
        if can_preserve_uv:
            # 带贴图资产：中小网格先做 QEM 减面；若输出面数远超目标、焊合后边界边比例
            # 显著上升（UV 接缝被切裂）或表面偏差过大，改用保 UV 的顶点聚类兜底。
            # 超大网格（> UV_CLUSTER_DIRECT_FACE_THRESHOLD）直接聚类，跳过耗时数分钟的 QEM。
            diag_raw = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0))) or 1.0
            used_cluster = bool(len(F) > int(UV_CLUSTER_DIRECT_FACE_THRESHOLD))
            try:
                if not used_cluster:
                    tmp = trimesh.Trimesh(vertices=V, faces=F, process=False)
                    dec = tmp.simplify_quadric_decimation(face_count=int(max_faces))
                    V_new = np.asarray(dec.vertices, dtype=np.float64)
                    F_new = np.asarray(dec.faces, dtype=np.int64)
                    if len(F_new) > int(max_faces) * 1.35:
                        used_cluster = True
                    elif _welded_connectivity_stats(V_new, F_new)["boundary_ratio"] > 0.05:
                        # QEM 沿 UV 接缝岛屿切出真实裂缝：焊合后的边界边比例显著上升
                        src_stat = _welded_connectivity_stats(V, F)
                        dst_stat = _welded_connectivity_stats(V_new, F_new)
                        if (dst_stat["boundary_edges"] > max(50, 2 * src_stat["boundary_edges"] + 20)
                                and dst_stat["boundary_ratio"]
                                > max(0.05, 2.5 * src_stat["boundary_ratio"] + 0.01)):
                            used_cluster = True
                    if not used_cluster:
                        UV_new, max_dev = transfer_uv_barycentric(V, F, UV, V_new)
                        if max_dev > 0.02 * diag_raw:
                            used_cluster = True
                        else:
                            V, F, UV = V_new, F_new, UV_new
                            out_faces = int(len(F))
                            warnings.append(
                                f"保 UV 减面 {orig_faces} -> {out_faces}"
                                f"（UV 重心坐标重投影，最大表面偏差 {max_dev:.4g} 模型单位）")
            except Exception as e:  # pragma: no cover
                warnings.append(f"保 UV 减面（QEM 重心重投影失败，转顶点聚类）: {e}")
                used_cluster = True
            if used_cluster:
                try:
                    Vc, Fc, UVc = _cluster_decimate_with_uv(V, F, UV, int(max_faces))
                    V, F = Vc, Fc
                    UV = None
                    UV_corners = UVc
                    uv_corner_mode = True
                    out_faces = int(len(F))
                    warnings.append(
                        f"保 UV 减面（顶点聚类兜底）{orig_faces} -> {out_faces}"
                        "（逐面角点保留原图集 UV）")
                except Exception as e:  # pragma: no cover
                    warnings.append(f"保 UV 减面失败（忽略，保留原网格）: {e}")
                    out_faces = int(len(F))
        elif can_decimate:
            try:
                tmp = trimesh.Trimesh(vertices=V, faces=F, process=False)
                if UV is not None and len(UV) == len(V):
                    tmp.visual = trimesh.visual.TextureVisuals(uv=UV)
                dec = tmp.simplify_quadric_decimation(face_count=int(max_faces))
                V = np.asarray(dec.vertices, dtype=np.float64)
                F = np.asarray(dec.faces, dtype=np.int64)
                UV_new = getattr(dec.visual, "uv", None)
                if UV_new is not None and len(UV_new) == len(V):
                    UV = np.asarray(UV_new, dtype=np.float64)
                else:
                    UV = None
                    has_uv = False
                out_faces = int(len(F))
                warnings.append(f"已减面 {orig_faces} -> {out_faces}")
            except Exception as e:  # pragma: no cover
                warnings.append(f"减面失败（忽略，保留原网格）: {e}")
                out_faces = int(len(F))
        else:
            warnings.append(
                f"面数 {len(F)} 超过 max_faces={max_faces}，但资产带贴图且无法重投影 UV，"
                "保留原面数。建议在 Tripo/混元导出时选择低面数。")
            out_faces = int(len(F))

    # 5) 归一化：XZ 居中、底面 y=0、长边 = target_long_cm（可选按标定高度校正 Y）
    min_v = V.min(axis=0)
    max_v = V.max(axis=0)
    ext = max_v - min_v
    long_raw = float(max(ext[0], ext[2]))
    if long_raw < 1e-9:
        raise ValueError(f"资产尺寸异常（长边为 0）: {src_path}")
    scale_cm = float(target_long_cm) / long_raw
    scale_y = 1.0
    if target_height_cm is not None and float(target_height_cm) > 1e-6 and ext[1] > 1e-9:
        raw_h_cm = float(ext[1]) * scale_cm
        scale_y = max(0.05, min(20.0, float(target_height_cm) / raw_h_cm))
    cx, cz = (min_v[0] + max_v[0]) / 2.0, (min_v[2] + max_v[2]) / 2.0
    V = V - np.array([cx, min_v[1], cz], dtype=np.float64)
    V = V * np.array([scale_cm, scale_cm * scale_y, scale_cm], dtype=np.float64)
    size_cm = [float(ext[0] * scale_cm), float(ext[1] * scale_cm * scale_y), float(ext[2] * scale_cm)]
    V_units = V / 10.0  # Dandelion 单位

    # 6) 贴图与材质
    stem = file_stem or name
    mat_name = f"{name}_mat"
    mtl_file = f"{stem}.mtl"
    obj_file = f"{stem}.obj"
    tex_file = None
    has_uv_effective = (UV is not None and len(UV) == len(V)) or (
        uv_corner_mode and UV_corners is not None and len(UV_corners) == len(F))
    if tex_bgr is not None and has_uv_effective and write_mtl_map:
        tex_file = f"{stem}_tex.png"
        imwrite_unicode(out_dir / tex_file, tex_bgr)
    kd = _material_color(mesh, tex_bgr)
    if uv_corner_mode and UV_corners is not None:
        write_obj_corner_uvs(out_dir / obj_file, name, V_units, UV_corners, F,
                             mtllib=mtl_file, mat_name=mat_name, scale_to_units=1.0)
    else:
        write_obj(out_dir / obj_file, name, V_units,
                  UV if (UV is not None and len(UV) == len(V)) else None,
                  F, mtllib=mtl_file, mat_name=mat_name, scale_to_units=1.0)
    write_mtl(out_dir / mtl_file, mat_name, kd=kd, ks=0.20, ns=35.0,
              map_kd=tex_file if tex_file else None)

    return {
        "name": name,
        "source_asset": str(src_path),
        "obj_file": obj_file,
        "mtl_file": mtl_file,
        "texture_file": tex_file,
        "has_uv": bool(has_uv_effective),
        "original_faces": orig_faces,
        "faces": out_faces,
        "warnings": warnings,
        "size_cm": [round(v, 3) for v in size_cm],
        "long_extent_cm": round(target_long_cm, 3),
        "scale_cm_per_raw": scale_cm,
        "height_cm": round(size_cm[1], 3),
        "kd": [round(c, 4) for c in kd],
        "axis_alignment": axis_alignment,
    }


def inspect_asset_dims(src_path: str | Path, up_axis: str = "Y",
                       yaw_offset_deg: float = 0.0,
                       target_extents_cm: tuple[float, float, float] | None = None) -> dict[str, Any]:
    """不落盘，读取外部资产归一化后的尺寸比例（供布局阶段估算高度/占用）。"""
    p = Path(src_path)
    if not p.exists():
        raise FileNotFoundError(f"外部资产不存在: {p}")
    if p.suffix.lower() == ".obj":
        V = _load_obj_vertices_only(p)
    else:
        mesh = load_mesh_any(p)
        V = np.asarray(mesh.vertices, dtype=np.float64)
    key = (up_axis or "Y").upper()
    axis_alignment: dict[str, Any] | None = None
    if key == "AUTO":
        V, axis_alignment = auto_align_mesh_axes(V, target_extents_cm)
    else:
        M_up = UP_AXIS_MATRICES.get(key, np.eye(3))
        V = V @ M_up.T
    V = _rotate_y(V, yaw_offset_deg)
    ext = V.max(axis=0) - V.min(axis=0)
    long_raw = float(max(ext[0], ext[2], 1e-9))
    return {
        "extents_raw": [float(e) for e in ext],
        "aspect_height_over_long": float(ext[1] / long_raw),
        "long_axis_is_x": bool(ext[0] >= ext[2]),
        "aspect_x_over_z": float(ext[0] / max(ext[2], 1e-9)),
        "axis_alignment": axis_alignment,
    }