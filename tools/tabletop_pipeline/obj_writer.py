"""最小但规范的 OBJ / MTL 写出器（供程序化物体与外部资产归一化共用）。"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .io_utils import ensure_dir


def write_obj(path: str | Path, name: str, verts_cm: np.ndarray, uvs_img: np.ndarray | None,
              faces: np.ndarray | list, mtllib: str | None = None,
              mat_name: str | None = None, scale_to_units: float = 0.1) -> None:
    """写 OBJ 文件。

    - verts_cm: (N,3) 顶点，单位 cm；写出时乘以 scale_to_units（默认 0.1，即 1 单位=10cm）。
    - uvs_img: (N,2) 或 (M,2) 纹理坐标（图像约定：u 向右，v 向下）；写出时翻转 v 为 OBJ 约定。
      若 uvs_img 比顶点少（按面角点索引），faces 需用 (v_idx, vt_idx, ...) 三元组形式，此处仅支持
      uvs_img 与顶点一一对应的简单网格；面角点独立 UV 的程序化网格由 `write_obj_corners` 写出。
    - faces: (F,3) int 或 list of (i,j,k)，0-based 顶点索引。
    """
    p = ensure_dir(Path(path).parent) / Path(path).name
    V = np.asarray(verts_cm, dtype=np.float64) * float(scale_to_units)
    lines: list[str] = [f"# tabletop_pipeline OBJ ({name})"]
    if mtllib:
        lines.append(f"mtllib {mtllib}")
    lines.append(f"o {name}")
    lines.append(f"g {name}")
    for v in V:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    if uvs_img is not None:
        UV = np.asarray(uvs_img, dtype=np.float64)
        for uv in UV:
            lines.append(f"vt {uv[0]:.6f} {1.0 - uv[1]:.6f}")
    if mat_name:
        lines.append(f"usemtl {mat_name}")
    if uvs_img is not None and len(uvs_img) == len(V):
        for f in faces:
            i, j, k = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
            lines.append(f"f {i}/{i} {j}/{j} {k}/{k}")
    else:
        for f in faces:
            i, j, k = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
            lines.append(f"f {i} {j} {k}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_obj_corners(path: str | Path, name: str, corners_cm: list | np.ndarray,
                      corner_uvs_img: list | np.ndarray, faces: np.ndarray | list,
                      mtllib: str | None = None, mat_name: str | None = None,
                      scale_to_units: float = 0.1) -> None:
    """写"每面角点独立顶点/UV"的 OBJ（程序化硬边盒子、图集 UV 用）。

    - corners_cm: (N,3) 顶点列表，每个角点独立。
    - corner_uvs_img: (N,2) 与顶点一一对应的图像约定 UV（v 向下）。
    - faces: (F,3) 索引（0-based）。
    """
    p = ensure_dir(Path(path).parent) / Path(path).name
    V = np.asarray(corners_cm, dtype=np.float64).reshape(-1, 3) * float(scale_to_units)
    UV = np.asarray(corner_uvs_img, dtype=np.float64).reshape(-1, 2)
    if len(V) != len(UV):
        raise ValueError("corners_cm 与 corner_uvs_img 数量必须一致")
    lines: list[str] = [f"# tabletop_pipeline OBJ ({name})"]
    if mtllib:
        lines.append(f"mtllib {mtllib}")
    lines.append(f"o {name}")
    lines.append(f"g {name}")
    for v in V:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for uv in UV:
        lines.append(f"vt {uv[0]:.6f} {1.0 - uv[1]:.6f}")
    if mat_name:
        lines.append(f"usemtl {mat_name}")
    for f in faces:
        i, j, k = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
        lines.append(f"f {i}/{i} {j}/{j} {k}/{k}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_obj_corner_uvs(path: str | Path, name: str, verts_cm: np.ndarray,
                         corner_uvs_img: np.ndarray, faces: np.ndarray | list,
                         mtllib: str | None = None, mat_name: str | None = None,
                         scale_to_units: float = 0.1) -> None:
    """写共享顶点、但每个面角点独立 UV 的 OBJ（标准 v/vt 分离索引）。

    - verts_cm: (N,3) 顶点（cm），写出时乘 scale_to_units。
    - corner_uvs_img: (F,3,2) 每个面 3 个角点的图像约定 UV（u 向右、v 向下）。
    - faces: (F,3) 顶点索引（0-based，与 corner_uvs_img 的面顺序对应）。
    重复 UV 会按 6 位小数去重，面行写为 ``f v0/vt0 v1/vt1 v2/vt2``。
    """
    p = ensure_dir(Path(path).parent) / Path(path).name
    V = np.asarray(verts_cm, dtype=np.float64).reshape(-1, 3) * float(scale_to_units)
    F = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    UVF = np.asarray(corner_uvs_img, dtype=np.float64).reshape(-1, 3, 2)
    if len(F) != len(UVF):
        raise ValueError("corner_uvs_img 面数必须与 faces 一致")
    flat_uv = UVF.reshape(-1, 2)
    uv_keys = np.round(flat_uv, 6)
    _uniq_uv, first_idx, uv_inv = np.unique(
        uv_keys, axis=0, return_index=True, return_inverse=True)
    # 去重值用原始 UV 的首个出现值写出，避免四舍五入损失精度（first_idx 与唯一行排序对齐）
    uv_out = flat_uv[first_idx]
    vt_ids = uv_inv.reshape(-1, 3) + 1
    lines: list[str] = [f"# tabletop_pipeline OBJ ({name})"]
    if mtllib:
        lines.append(f"mtllib {mtllib}")
    lines.append(f"o {name}")
    lines.append(f"g {name}")
    for v in V:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for uv in uv_out:
        lines.append(f"vt {uv[0]:.6f} {1.0 - uv[1]:.6f}")
    if mat_name:
        lines.append(f"usemtl {mat_name}")
    for fi, f in enumerate(F):
        i, j, k = int(f[0]) + 1, int(f[1]) + 1, int(f[2]) + 1
        t0, t1, t2 = int(vt_ids[fi, 0]), int(vt_ids[fi, 1]), int(vt_ids[fi, 2])
        lines.append(f"f {i}/{t0} {j}/{t1} {k}/{t2}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_mtl(path: str | Path, mat_name: str, kd: tuple[float, float, float],
              ka: tuple[float, float, float] | None = None,
              ks: float = 0.12, ns: float = 24.0,
              map_kd: str | None = None) -> None:
    """写 MTL。kd/ka 为 RGB [0,1]；map_kd 为相对 MTL 的文件名。"""
    p = ensure_dir(Path(path).parent) / Path(path).name
    if ka is None:
        ka = tuple(float(0.65 * c) for c in kd)
    lines = [
        f"# tabletop_pipeline MTL ({mat_name})",
        f"newmtl {mat_name}",
        f"Ka {ka[0]:.4f} {ka[1]:.4f} {ka[2]:.4f}",
        f"Kd {kd[0]:.4f} {kd[1]:.4f} {kd[2]:.4f}",
        f"Ks {ks:.4f} {ks:.4f} {ks:.4f}",
        f"Ns {ns:.2f}",
        "Ni 1.45",
        "d 1.0",
        "illum 2",
    ]
    if map_kd:
        lines.append(f"map_Kd {map_kd}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_obj_basic(path: str | Path) -> dict:
    """读取 OBJ 的基本统计（校验用，不依赖 trimesh）。"""
    n_v = n_vt = n_f = 0
    names: list[str] = []
    mtllib = None
    usemtl: list[str] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s.startswith("v "):
                n_v += 1
            elif s.startswith("vt "):
                n_vt += 1
            elif s.startswith("f "):
                n_f += 1
            elif s.startswith("o ") or s.startswith("g "):
                nm = s[2:].strip()
                if nm and nm not in names:
                    names.append(nm)
            elif s.startswith("mtllib "):
                mtllib = s[len("mtllib "):].strip()
            elif s.startswith("usemtl "):
                usemtl.append(s[len("usemtl "):].strip())
    return {"n_v": n_v, "n_vt": n_vt, "n_f": n_f, "names": names,
            "mtllib": mtllib, "usemtl": usemtl}