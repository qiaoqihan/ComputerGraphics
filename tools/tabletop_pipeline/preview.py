"""轻量软件光栅预览（带贴图 + 深度缓冲 + 阴影贴图 + PBR 着色）。

用途：Dandelion 预编译版不解析 MTL 的 map_Kd，无法直观检查 B 部分导出的贴图效果；
本模块直接读取场景目录的 metadata.json + OBJ/MTL/PNG，从场景相机渲染一张
带贴图预览图（08_textured_preview.png），同时可用于核对 UV 朝向与模型外观。

为提升物体边界/轮廓与材质的观感，预览器采用：
- SSAA 超采样抗锯齿（默认 2×2 渲染后用 INTER_AREA 下采样）；
- 共享顶点法线插值的平滑着色（硬边重复顶点仍保持锐利棱线）；
- 透视校正的双线性纹理采样；
- 线性光工作流 + 物理渲染着色（Cook-Torrance 微表面 BRDF）：贴图 / Kd 先由 sRGB
  解码到线性空间，MTL 的 Ns 按 roughness = sqrt(2/(Ns+2)) 换算为 GGX 粗糙度，
  Ks 作为正入射反射率 F0；镜面项为 GGX 法线分布 D × Smith-Schlick 遮蔽 G ×
  Schlick 菲涅尔 F，漫反射按能量守恒乘 (1 - F)；直接光含暖白主光与冷色辅光；
- 主光 Shadow Mapping 阴影贴图：正交光源相机 z-buffer 深度图 + PCSS
  （Percentage-Closer Soft Shadows）：遮挡物搜索 -> 相似三角形估计半影宽度 ->
  16 点 Vogel 圆盘旋转 PCF，实现近处接触硬、远处渐软的接触硬化软阴影；
- 相机空间 G-buffer 半球 SSAO（Screen-Space Ambient Occlusion）：在法线半球内
  12 点余弦加权采样并与深度图比较，做小半径高斯模糊后衰减环境 / 辅光等间接项
  （直接主光由 Shadow Map 负责），给接触面和夹缝加深遮蔽；
- 切空间 Bump Mapping：由贴图亮度构造归一化高度场梯度，经三角形 UV 推导切/副切线
  扰动着色法线，为木纹、书封、键盘等表面增加微观凹凸细节；
- 解析棚拍环境反射（Schlick Fresnel + 半球天光 / 地面渐变）：按 Ks/Ns 与掠射角
  为陶瓷、塑料、金属等光滑表面叠加环境高光，改善轮廓边缘的高光层次；
- ACES Filmic 色调映射（Narkowicz 2015 曲线拟合）+ sRGB 显示编码，让高光在肩部
  柔和滚降而不是硬裁切。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .io_utils import imread_unicode, imwrite_unicode, load_json


def _quat_to_mat(q: list[float] | np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _load_obj_uv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """读取本管线写出的 OBJ（v / vt / f i/i ...），返回 V, UV, F, FUV。"""
    V: list[list[float]] = []
    UV: list[list[float]] = []
    F: list[list[int]] = []
    FUV: list[list[int]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("v "):
            V.append([float(x) for x in s.split()[1:4]])
        elif s.startswith("vt "):
            UV.append([float(x) for x in s.split()[1:3]])
        elif s.startswith("f "):
            vids, tids = [], []
            for tok in s.split()[1:]:
                p = tok.split("/")
                vids.append(int(p[0]) - 1)
                tids.append(int(p[1]) - 1 if len(p) > 1 and p[1] else -1)
            for i in range(1, len(vids) - 1):
                F.append([vids[0], vids[i], vids[i + 1]])
                FUV.append([tids[0], tids[i], tids[i + 1]])
    return (np.asarray(V, np.float64).reshape(-1, 3), np.asarray(UV, np.float64).reshape(-1, 2),
            np.asarray(F, np.int64).reshape(-1, 3), np.asarray(FUV, np.int64).reshape(-1, 3))


def _load_material(scene_dir: Path, obj_path: Path) -> tuple[np.ndarray, np.ndarray | None,
                                                              np.ndarray, float]:
    """读取 MTL：返回 (Kd, map_Kd 图像或 None, Ks, Ns 高光指数)。"""
    kd = np.array([0.7, 0.7, 0.7], dtype=np.float64)
    ks = np.array([0.12, 0.12, 0.12], dtype=np.float64)
    ns = 24.0
    map_kd = None
    mtl_file = None
    for line in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("mtllib "):
            mtl_file = s.split(None, 1)[1].strip()
            break
    if not mtl_file:
        return kd, map_kd, ks, ns
    mtl_path = scene_dir / mtl_file
    if not mtl_path.exists():
        return kd, map_kd, ks, ns
    for line in mtl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "Kd" and len(parts) >= 4:
            kd = np.array([float(v) for v in parts[1:4]], dtype=np.float64)
        elif parts[0] == "Ks" and len(parts) >= 4:
            ks = np.array([float(v) for v in parts[1:4]], dtype=np.float64)
        elif parts[0] == "Ns" and len(parts) >= 2:
            ns = max(1.0, float(parts[1]))
        elif parts[0] == "map_Kd" and len(parts) >= 2:
            tp = scene_dir / parts[-1]
            if tp.exists():
                img = imread_unicode(tp)
                if img is not None:
                    if img.ndim == 2:
                        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                    elif img.shape[2] == 4:
                        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                    map_kd = img
    return kd, map_kd, ks, ns


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """sRGB 显示编码 -> 线性光（IEC 61966-2-1 分段 EOTF）。

    贴图 / Kd 都是显示参考的 sRGB 值，必须在光照计算前解码到线性空间：
    否则漫反射与高光叠加、能量守恒 (1-F) 和 ACES 色调映射的亮度关系都会失真。
    """
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, None)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    """线性光 -> sRGB 显示编码（色调映射之后输出到图像）。"""
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def _aces_tonemap(x: np.ndarray) -> np.ndarray:
    """Narkowicz 2015 的 ACES Filmic 近似曲线（S 形肩部，高光柔和压缩不硬裁切）。"""
    x = np.asarray(x, dtype=np.float64)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


def _phong_ns_to_ggx_roughness(ns: float) -> float:
    """把 MTL 的 Blinn-Phong 高光指数 Ns 换算成 GGX 粗糙度。

    参考 Filament / 实时 PBR 常用的等价换算 roughness = sqrt(2 / (Ns + 2))，
    再限制到 [0.08, 0.95]：Ns=72 -> 0.16（接近镜面），Ns=12 -> 0.38（哑光）。
    """
    ns = max(float(ns), 0.0)
    return float(np.clip(math.sqrt(2.0 / (ns + 2.0)), 0.08, 0.95))


def _cook_torrance_specular(ndl: np.ndarray, ndv: np.ndarray, ndh: np.ndarray,
                            vdh: np.ndarray, roughness: float, f0: np.ndarray
                            ) -> tuple[np.ndarray, np.ndarray]:
    """Cook-Torrance 微表面镜面项：GGX D × Smith-Schlick G × Schlick F。

    参考 LearnOpenGL PBR Theory 与 glTF 2.0 的金属-粗糙度 BRDF 定义：
      D_GGX(h) = a² / (π ((N·H)²(a²-1)+1)²), a = roughness²
      G_Smith = G1(N·L) · G1(N·V), G1(x) = x / (x(1-k)+k), k = (r+1)²/8
      F = F0 + (1-F0)(1 - V·H)^5
      f_spec = D · G · F / (4 · N·L · N·V)
    返回 (specular_brdf, F)。相比 Blinn-Phong 的 (N·H)^Ns，GGX 的高光长尾更接近
    真实表面：粗糙材质高光宽而软、光滑材质高光集中并在掠射角按菲涅尔增强。
    """
    r = float(roughness)
    a = max(r * r, 1e-6)
    a2 = a * a
    denom_d = ndh * ndh * (a2 - 1.0) + 1.0
    d = a2 / (math.pi * denom_d * denom_d + 1e-12)
    k = (r + 1.0) ** 2 / 8.0
    g_l = ndl / (ndl * (1.0 - k) + k + 1e-12)
    g_v = ndv / (ndv * (1.0 - k) + k + 1e-12)
    f = f0[None, :] + (1.0 - f0[None, :]) * ((1.0 - np.clip(vdh, 0.0, 1.0)) ** 5)[:, None]
    spec = (d * g_l * g_v)[:, None] * f / np.maximum(4.0 * ndl * ndv, 1e-6)[:, None]
    return spec, f


# 棚拍光照参数（RGB 线性光）：暖白主光 + 冷色辅光 + 半球天光 / 地面反弹
_PBR_KEY_COLOR = np.array([1.00, 0.98, 0.94], dtype=np.float64)
_PBR_FILL_COLOR = np.array([0.82, 0.90, 1.00], dtype=np.float64)
_PBR_SKY_AMBIENT = np.array([0.55, 0.62, 0.74], dtype=np.float64)
_PBR_GROUND_AMBIENT = np.array([0.30, 0.25, 0.20], dtype=np.float64)
_PBR_KEY_INTENSITY = 1.9
_PBR_FILL_INTENSITY = 0.55
_PBR_AMBIENT_GAIN = 0.30
_PBR_EXPOSURE = 0.74


def _vertex_normals(Vw: np.ndarray, F: np.ndarray) -> np.ndarray:
    """按面积加权计算共享顶点法线：共享顶点网格做平滑着色，重复顶点保持硬边。"""
    N = np.zeros_like(Vw)
    tri = Vw[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    return N / np.where(ln < 1e-12, 1.0, ln)


_BUMP_RMS_FLOOR = 0.04


def _texture_bump_gradients(tex_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """由贴图亮度生成归一化高度场梯度 (dh/du, dh/dv)，供切空间 Bump Mapping 使用。

    参考 Blinn 1978 高度场法线扰动与 Cornell CS5625 detail mapping 讲义：
    将纹理亮度视为高度场，先做轻微高斯平滑抑制像素噪声，再用中心差分 Sobel
    求纹理空间梯度；按 RMS 归一到单位典型幅值并限幅，避免文字/UI 硬边产生过强凹凸。
    OBJ 的 v 轴向上而图像行号向下，因此 dh/dv 取行方向梯度的相反数。

    归一化分母设下限 ``_BUMP_RMS_FLOOR`` 并按 ``(rms/floor)^3`` 衰减置信度：实拍裁图/
    纯色烤漆贴图本身非常平滑（梯度 RMS 通常只有 0.002~0.01），若直接除以极小 RMS
    会把孤立像素噪点、压缩块和抗锯齿毛边放大成强烈凹凸（预览上表现为白色闪点/颗粒）。
    平滑贴图保持近零凹凸，只有纹理本身有丰富高频细节时才达到单位幅值。
    """
    gray = cv2.cvtColor(tex_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gray = cv2.GaussianBlur(gray, (0, 0), 1.0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gu = gx
    gv = -gy
    rms = float(np.sqrt(np.mean(gu * gu + gv * gv)))
    # 置信度：梯度能量远低于下限的平滑贴图按 (rms/floor)^3 衰减到近零，
    # 避免孤立高光/压缩噪点被归一化放大；细节丰富的贴图保持满幅细节凹凸。
    conf = min(1.0, rms / _BUMP_RMS_FLOOR) ** 3
    inv = conf / max(rms, _BUMP_RMS_FLOOR)
    return (np.clip(gu * inv, -2.0, 2.0).astype(np.float32),
            np.clip(gv * inv, -2.0, 2.0).astype(np.float32))


def _fresnel_environment_spec(n_shade: np.ndarray, vdir: np.ndarray,
                              ks: np.ndarray, ns: float,
                              shadow: np.ndarray | None = None,
                              light_dir: np.ndarray | None = None,
                              env_strength: float = 0.55) -> np.ndarray:
    """Schlick Fresnel + 解析棚拍环境反射，返回线性空间 RGB 间接镜面辐射度。

    参考 Schlick 1994 菲涅尔近似、Cornell CS4620 反射着色与 LearnOpenGL PBR
    的间接镜面思路：MTL 的 Ks 作为正入射反射率 F0，随视角掠射按
    F = F0 + (1-F0)(1 - N·V)^5 增大；反射方向采样上方冷白天光/下方暖色地面的
    平滑环境梯度，并按 Ns 估计光泽度衰减。相比单一直接光高光，
    这项环境高光能让陶瓷、玻璃、塑料和金属在轮廓处产生更自然的掠射反光。
    """
    n = np.asarray(n_shade, dtype=np.float64)
    v = np.asarray(vdir, dtype=np.float64)
    ndv = np.clip(np.sum(n * v, axis=1), 0.0, 1.0)
    rvec = 2.0 * ndv[:, None] * n - v
    rlen = np.linalg.norm(rvec, axis=1, keepdims=True)
    rvec = rvec / np.where(rlen < 1e-12, 1.0, rlen)
    # 摄影棚环境：上方冷白天光、下方暖色桌面反射，平滑过渡地平线
    t = np.clip(0.5 + 0.5 * rvec[:, 1], 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    sky = np.array([0.76, 0.82, 0.90], dtype=np.float64)
    ground = np.array([0.32, 0.28, 0.24], dtype=np.float64)
    env = ground[None, :] * (1.0 - t[:, None]) + sky[None, :] * t[:, None]
    if light_dir is not None:
        ld = np.asarray(light_dir, dtype=np.float64)
        ld = ld / max(float(np.linalg.norm(ld)), 1e-9)
        lobe = np.clip(rvec @ ld, 0.0, 1.0) ** 24
        env = env + 0.55 * lobe[:, None] * np.array([1.0, 0.96, 0.90])[None, :]
    k = np.clip(np.asarray(ks, dtype=np.float64).reshape(3), 0.0, 0.9)
    fres = k[None, :] + (1.0 - k[None, :]) * ((1.0 - ndv)[:, None] ** 5)
    gloss = float(np.clip((float(ns) - 2.0) / (float(ns) + 60.0), 0.0, 0.75))
    vis = (0.6 + 0.4 * np.asarray(shadow, dtype=np.float64)
           if shadow is not None else np.ones(len(n), dtype=np.float64))
    return fres * env * (gloss * float(env_strength) * vis)[:, None]


def _disk_samples(n: int) -> np.ndarray:
    """返回单位圆盘内 n 个低差异 Vogel 螺旋采样点（用于 PCSS 遮挡搜索与 PCF 圆盘滤波）。"""
    i = np.arange(n, dtype=np.float64) + 0.5
    r = np.sqrt(i / max(n, 1))
    theta = i * 2.399963229728653  # 黄金角
    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)


_DISK_BLOCKER = _disk_samples(12)
_DISK_PCF = _disk_samples(16)


def _build_shadow_map(world_tris: list[np.ndarray], light_dir: np.ndarray,
                      size: int = 1024) -> dict[str, Any] | None:
    """从平行主光方向构建正交 Shadow Map（参考 GAMES202 实时阴影 ShadowMap + bias 流程）。

    world_tris: 每个元素为世界空间三角形数组 (F,3,3)。返回包含光源正交相机基、
    投影包围盒、深度图 smap 与 bias 的上下文字典；空场景返回 None。
    """
    tri_list = [np.asarray(t, dtype=np.float64).reshape(-1, 3, 3) for t in world_tris
                if len(t) > 0]
    if not tri_list:
        return None
    tris = np.concatenate(tri_list, axis=0)
    if len(tris) == 0:
        return None
    pts = tris.reshape(-1, 3)
    cmin, cmax = pts.min(axis=0), pts.max(axis=0)
    center = 0.5 * (cmin + cmax)
    ld = np.asarray(light_dir, dtype=np.float64)
    ld = ld / max(float(np.linalg.norm(ld)), 1e-9)
    fwd = -ld  # 光源相机朝向场景
    up0 = np.array([0.0, 1.0, 0.0]) if abs(float(fwd[1])) < 0.95 else np.array([1.0, 0.0, 0.0])
    right = np.cross(fwd, up0)
    rn = float(np.linalg.norm(right))
    right = np.array([1.0, 0.0, 0.0]) if rn < 1e-8 else right / rn
    up = np.cross(right, fwd)
    Rwc = np.stack([right, up, -fwd], axis=1)
    radius = float(np.linalg.norm(cmax - cmin)) * 0.5 + 1e-3
    light_pos = center - fwd * (radius * 3.0 + 1.0)
    Lc = (pts - light_pos) @ Rwc
    lx, ly, ldepth = Lc[:, 0], Lc[:, 1], -Lc[:, 2]
    margin = 0.04 * max(float(lx.max() - lx.min()), float(ly.max() - ly.min()), 1e-3) + 1e-3
    minx, maxx = float(lx.min() - margin), float(lx.max() + margin)
    miny, maxy = float(ly.min() - margin), float(ly.max() + margin)
    S = int(max(128, size))
    sx_all = (lx - minx) / max(maxx - minx, 1e-9) * S
    sy_all = (ly - miny) / max(maxy - miny, 1e-9) * S
    sx = sx_all.reshape(-1, 3)
    sy = sy_all.reshape(-1, 3)
    dz = ldepth.reshape(-1, 3)
    smap = np.full((S, S), np.inf, dtype=np.float64)
    for i in range(len(tris)):
        px, py = sx[i], sy[i]
        x0 = max(int(math.floor(float(px.min()))), 0)
        x1 = min(int(math.ceil(float(px.max()))), S) - 1
        y0 = max(int(math.floor(float(py.min()))), 0)
        y1 = min(int(math.ceil(float(py.max()))), S) - 1
        if x1 < x0 or y1 < y0:
            continue
        ax, ay = px[0], py[0]
        bx, by = px[1], py[1]
        cx, cy = px[2], py[2]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
        w1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
        w2 = 1.0 - w0 - w1
        mask = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not mask.any():
            continue
        depth = w0 * dz[i, 0] + w1 * dz[i, 1] + w2 * dz[i, 2]
        sub = smap[y0:y1 + 1, x0:x1 + 1]
        upd = mask & (depth < sub)
        sub[upd] = depth[upd]
    # 深度偏移 bias：约 2.5 个阴影图纹素对应的世界深度，抑制自阴影 acne，
    # 同时避免偏移过大导致阴影与物体底部脱离（peter-panning）
    bias = float(np.clip(2.5 * max(maxx - minx, maxy - miny) / max(S - 1, 1), 0.012, 0.06))
    # PCSS 参数：light_angle 为方向主光的等效角直径（tan 值，约 6.9° 的面光源），
    # 配合接收点-遮挡物沿光线的深度差，按相似三角形估计半影宽度实现接触硬化
    light_angle = 0.12
    px_per_world = 0.5 * (S / max(maxx - minx, 1e-9) + S / max(maxy - miny, 1e-9))
    blocker_radius_px = float(np.clip(0.22 * px_per_world, 2.0, 40.0))
    return {
        "smap": smap,
        "size": S,
        "pos": light_pos,
        "Rwc": Rwc,
        "minx": minx, "maxx": maxx,
        "miny": miny, "maxy": maxy,
        "bias": bias,
        "light_angle": light_angle,
        "px_per_world": float(px_per_world),
        "blocker_radius_px": blocker_radius_px,
    }


def _shadow_visibility(wpos: np.ndarray, ctx: dict[str, Any] | None,
                       bias_scale: float | np.ndarray = 1.0) -> np.ndarray:
    """对一组世界坐标点计算主光可见度（0=全阴影，1=全受光），PCSS 软阴影。

    PCSS 三步（参考 NVIDIA PCSS 白皮书与 GAMES202 实时阴影作业）：
    1) Blocker search：在圆盘搜索窗内统计比接收点更靠近光源的遮挡物平均深度；
    2) Penumbra estimation：按平行平面相似三角形估计半影宽度
       w = (d_receiver - d_blocker) * light_angle，离遮挡物越近越硬、越远越软；
    3) PCF filtering：以半影半宽为圆盘滤波半径做 16 点 Vogel 螺旋采样比较。
    之前使用的固定 3×3 PCF 可视为 light_angle=0 的退化特例。
    """
    P = np.asarray(wpos, dtype=np.float64).reshape(-1, 3)
    if ctx is None or len(P) == 0:
        return np.ones(len(P), dtype=np.float64)
    Lc = (P - ctx["pos"]) @ ctx["Rwc"]
    S = int(ctx["size"])
    u = (Lc[:, 0] - ctx["minx"]) / max(ctx["maxx"] - ctx["minx"], 1e-9) * S
    v = (Lc[:, 1] - ctx["miny"]) / max(ctx["maxy"] - ctx["miny"], 1e-9) * S
    d = -Lc[:, 2]
    inside = (u >= 0.0) & (u < S) & (v >= 0.0) & (v < S) & np.isfinite(d)
    if not inside.any():
        return np.ones(len(P), dtype=np.float64)
    bs = np.asarray(bias_scale, dtype=np.float64)
    if bs.ndim == 0:
        bs = np.full(len(P), float(bs), dtype=np.float64)
    bias = ctx["bias"] * bs
    z_test = d - bias  # 比较阈值：阴影图中 sz < z_test 视为遮挡物，否则受光
    uu = u[inside]
    vv = v[inside]
    zt = z_test[inside]
    d_in = d[inside]
    ix0 = np.clip(np.floor(uu).astype(np.int64), 0, S - 1)
    iy0 = np.clip(np.floor(vv).astype(np.int64), 0, S - 1)
    smap = ctx["smap"]
    light_angle = float(ctx.get("light_angle", 0.0))
    px_per_world = float(ctx.get("px_per_world", 1.0))
    search_px = float(ctx.get("blocker_radius_px", 3.0))

    # ---- 步骤 1：Blocker search ----
    # 先采样中心 texel，再在圆盘搜索窗内采 12 个低差异点；只累计比接收点更靠近光源的深度
    sz0 = smap[iy0, ix0]
    is_b = sz0 < zt
    blocker_sum = np.where(is_b, sz0, 0.0)
    blocker_count = is_b.astype(np.float64)
    for ox, oy in _DISK_BLOCKER:
        xx = np.clip(np.floor(uu + ox * search_px).astype(np.int64), 0, S - 1)
        yy = np.clip(np.floor(vv + oy * search_px).astype(np.int64), 0, S - 1)
        sz = smap[yy, xx]
        is_b = sz < zt
        blocker_sum += np.where(is_b, sz, 0.0)
        blocker_count += is_b.astype(np.float64)
    has_blocker = blocker_count > 0.0
    vis_in = np.ones(len(d_in), dtype=np.float64)

    # ---- 步骤 2：Penumbra estimation ----
    avg_blocker = np.where(has_blocker, blocker_sum / np.maximum(blocker_count, 1.0), 0.0)
    penumbra_width = np.maximum(d_in - avg_blocker, 0.0) * light_angle
    radius_px = 0.5 * penumbra_width * px_per_world
    radius_px = np.clip(radius_px, 0.5, 32.0)

    # ---- 步骤 3：PCF filtering（16 点旋转圆盘，半径随半影宽度变化） ----
    # 每片元按影子图纹素坐标做确定性哈希旋转采样核，打散规则采样图案的条带
    hsh = np.sin(ix0 * 12.9898 + iy0 * 78.233) * 43758.5453
    ang = (hsh - np.floor(hsh)) * (2.0 * math.pi)
    ca, sa = np.cos(ang), np.sin(ang)
    lit = np.zeros(len(d_in), dtype=np.float64)
    for ox, oy in _DISK_PCF:
        rx = ox * ca - oy * sa
        ry = ox * sa + oy * ca
        xx = np.clip(np.floor(uu + rx * radius_px).astype(np.int64), 0, S - 1)
        yy = np.clip(np.floor(vv + ry * radius_px).astype(np.int64), 0, S - 1)
        lit += (zt <= smap[yy, xx]).astype(np.float64)
    vis_pcf = lit / len(_DISK_PCF)
    vis_in[has_blocker] = vis_pcf[has_blocker]

    vis = np.ones(len(P), dtype=np.float64)
    vis[inside] = vis_in
    return vis


def _hemisphere_samples(n: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """余弦加权单位半球采样方向（局部 z 为法线）及沿射线随机距离比例。"""
    i = np.arange(n, dtype=np.float64) + 0.5
    u = i / max(n, 1)
    r = np.sqrt(u)
    phi = i * 2.399963229728653
    dirs = np.stack([r * np.cos(phi), r * np.sin(phi),
                     np.sqrt(np.maximum(0.0, 1.0 - u))], axis=1)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    ts = 0.20 + 0.80 * ((i * 0.618033988749895) % 1.0)
    return dirs, ts


_SSAO_DIRS, _SSAO_TS = _hemisphere_samples(12)


def _compute_ssao_occupancy(g_cam: np.ndarray, g_nrm: np.ndarray, zbuf: np.ndarray,
                            valid: np.ndarray, fx: float, fy: float,
                            wr: int, hr: int, radius: float = 0.30) -> np.ndarray:
    """基于相机空间 G-buffer 的半球 SSAO 遮蔽率（0=无遮挡，1=完全遮挡）。

    参考 Cornell CS5625 PA8 / Crytek SSAO：在表面法线半球内按余弦分布撒 12 个
    采样点，投影回屏幕深度图，判断采样点是否被前景几何遮挡；采样核按像素位置
    做确定性哈希旋转以打散条带噪声，最终由调用方做小半径高斯模糊并乘到环境项。
    """
    H, W = valid.shape
    occ = np.zeros((H, W), dtype=np.float32)
    if not valid.any():
        return occ
    P = g_cam.astype(np.float64)
    N = g_nrm.astype(np.float64)
    nn = np.linalg.norm(N, axis=2, keepdims=True)
    N = N / np.where(nn < 1e-8, 1.0, nn)
    up = np.zeros_like(N)
    up[..., 1] = 1.0
    T = np.cross(N, up)
    tlen = np.linalg.norm(T, axis=2, keepdims=True)
    bad = tlen < 1e-4
    alt = np.zeros_like(N)
    alt[..., 0] = 1.0
    T = np.where(bad, np.cross(N, alt), T)
    tlen = np.linalg.norm(T, axis=2, keepdims=True)
    T = T / np.where(tlen < 1e-8, 1.0, tlen)
    B = np.cross(N, T)
    yy, xx = np.mgrid[0:H, 0:W]
    hsh = np.sin(xx * 12.9898 + yy * 78.233) * 43758.5453
    ang = (hsh - np.floor(hsh)) * (2.0 * math.pi)
    ca, sa = np.cos(ang), np.sin(ang)
    occ_count = np.zeros((H, W), dtype=np.float32)
    bias = 0.025
    for k in range(len(_SSAO_DIRS)):
        dx0, dy0, dz0 = _SSAO_DIRS[k]
        tk = float(_SSAO_TS[k]) * radius
        dxr = dx0 * ca - dy0 * sa
        dyr = dx0 * sa + dy0 * ca
        ox = tk * (dxr * T[..., 0] + dyr * B[..., 0] + dz0 * N[..., 0])
        oy = tk * (dxr * T[..., 1] + dyr * B[..., 1] + dz0 * N[..., 1])
        oz = tk * (dxr * T[..., 2] + dyr * B[..., 2] + dz0 * N[..., 2])
        px_c = P[..., 0] + ox
        py_c = P[..., 1] + oy
        pz_c = P[..., 2] + oz
        dep_i = -pz_c
        ok = valid & (dep_i > 1e-3)
        safe_d = np.where(ok, dep_i, 1.0)
        sx = fx * px_c / safe_d + wr * 0.5
        sy = -fy * py_c / safe_d + hr * 0.5
        ix = np.floor(sx).astype(np.int64)
        iy = np.floor(sy).astype(np.int64)
        inb = ok & (ix >= 0) & (ix < wr) & (iy >= 0) & (iy < hr)
        ixc = np.clip(ix, 0, wr - 1)
        iyc = np.clip(iy, 0, hr - 1)
        zraw = zbuf[iyc, ixc]
        zvalid = np.isfinite(zraw) & (zraw < -1e-4)
        zs = -zraw  # 深度缓冲存相机空间 z（负值），转成到相机的正深度再比较
        occl = inb & zvalid & (zs < dep_i - bias) & (dep_i - zs < radius * 1.8)
        occ_count += occl.astype(np.float32)
    occ = occ_count / float(len(_SSAO_DIRS))
    occ[~valid] = 0.0
    return occ


def render_scene_preview(scene_dir: str | Path, out_path: str | Path,
                         width: int = 1200, height: int = 800,
                         supersample: int = 2) -> bool:
    """从场景 metadata 相机渲染带贴图预览图；成功返回 True。

    参考常见实时预览器的 SSAA（超采样抗锯齿）做法：先按 `supersample` 倍分辨率
    光栅化（2×2 超采样覆盖物体的锯齿边界），完成后用 INTER_AREA 盒式下采样；
    同时使用顶点法线插值的平滑着色与双线性纹理采样，避免曲面物体出现折面硬边；
    着色在线性光空间完成（sRGB 贴图先解码），用 Cook-Torrance GGX 微表面 BRDF
    计算主光 / 辅光与半球环境，叠加上下渐变的棚拍环境反射；并用平行主光
    Shadow Map + PCSS 生成接触硬化的面积光软阴影，用相机空间 G-buffer 计算半球
    SSAO 只衰减间接项，让物体底部/夹缝接触感更真实；最后统一做曝光、
    ACES Filmic 色调映射与 sRGB 编码。着色阶段同时对贴图亮度做切空间 Bump Mapping。
    """
    sd = Path(scene_dir)
    meta_path = sd / "metadata.json"
    if not meta_path.exists():
        return False
    meta: dict[str, Any] = load_json(meta_path)
    cam = meta.get("main_camera") or meta.get("camera")
    if not isinstance(cam, dict):
        return False
    W, H = int(width), int(height)
    ss = max(1, min(4, int(supersample)))
    Wr, Hr = W * ss, H * ss
    pos = np.asarray(cam["position"], dtype=np.float64)
    target = np.asarray(cam["target"], dtype=np.float64)
    fov = math.radians(float(cam.get("fov_y_degrees", 55.0)))
    fwd = target - pos
    n = float(np.linalg.norm(fwd))
    if n < 1e-9:
        return False
    fwd /= n
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    Rwc = np.stack([right, up, -fwd], axis=1)
    fy = (Hr / 2.0) / math.tan(fov / 2.0)
    fx = fy
    light_dir = np.array([0.35, 1.0, 0.55], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)
    fill_dir = np.array([-0.55, 0.65, -0.35], dtype=np.float64)
    fill_dir /= np.linalg.norm(fill_dir)

    # ---- 预加载场景物体与世界几何，供阴影贴图与主渲染通道共用 ----
    scene_objects: list[dict[str, Any]] = []
    world_tris: list[np.ndarray] = []
    for g in meta.get("groups", []):
        fname = g.get("filename")
        if not fname or not (sd / fname).exists():
            continue
        obj_path = sd / fname
        V, UV, F, FUV = _load_obj_uv(obj_path)
        if len(V) == 0 or len(F) == 0:
            continue
        kd, tex, ks, ns = _load_material(sd, obj_path)
        th, tw = (tex.shape[:2] if tex is not None else (0, 0))
        bgrad = _texture_bump_gradients(tex) if tex is not None else None
        objects_info = (g.get("metadata") or {}).get("objects_info") or {}
        for oinfo in objects_info.values():
            R = _quat_to_mat(oinfo.get("rotation", [0, 0, 0, 1]))
            S = np.asarray(oinfo.get("scaling", [1, 1, 1]), dtype=np.float64)
            C = np.asarray(oinfo.get("center", [0, 0, 0]), dtype=np.float64)
            Vw = (V * S) @ R.T + C
            Nw = _vertex_normals(Vw, F)
            scene_objects.append({
                "Vw": Vw, "Nw": Nw, "UV": UV, "F": F, "FUV": FUV,
                "kd": kd, "tex": tex, "ks": ks, "ns": ns, "th": th, "tw": tw,
                "bgrad": bgrad,
            })
            world_tris.append(Vw[F])

    shadow_ctx = _build_shadow_map(world_tris, light_dir, size=1024)

    # 线性光工作流：先把直接光（主光）与间接项（辅光 + 半球环境 + 环境反射）分别累加到
    # float32 线性缓冲，SSAO 只衰减间接项，最后统一做曝光 / ACES 色调映射 / sRGB 编码。
    direct_buf = np.zeros((Hr, Wr, 3), dtype=np.float32)
    indirect_buf = np.zeros((Hr, Wr, 3), dtype=np.float32)
    zbuf = np.full((Hr, Wr), -np.inf, dtype=np.float64)
    g_cam = np.zeros((Hr, Wr, 3), dtype=np.float32)
    g_nrm = np.zeros((Hr, Wr, 3), dtype=np.float32)

    for obj in scene_objects:
        Vw = obj["Vw"]
        Nw = obj["Nw"]
        UV = obj["UV"]
        F = obj["F"]
        FUV = obj["FUV"]
        kd = obj["kd"]
        tex = obj["tex"]
        bgrad = obj.get("bgrad")
        ks = obj["ks"]
        ns = obj["ns"]
        th, tw = obj["th"], obj["tw"]
        Vc = (Vw - pos) @ Rwc
        z = Vc[:, 2]
        xs = fx * Vc[:, 0] / (-z) + Wr / 2.0
        ys = -fy * Vc[:, 1] / (-z) + Hr / 2.0
        for ti, tri in enumerate(F):
            zt = z[tri]
            if np.any(zt >= -1e-6):
                continue
            px = np.stack([xs[tri], ys[tri]], axis=1)
            x0 = max(int(math.floor(float(px[:, 0].min()))), 0)
            x1 = min(int(math.ceil(float(px[:, 0].max()))), Wr - 1)
            y0 = max(int(math.floor(float(px[:, 1].min()))), 0)
            y1 = min(int(math.ceil(float(px[:, 1].max()))), Hr - 1)
            if x1 < x0 or y1 < y0:
                continue
            a, b, c = px[0], px[1], px[2]
            den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(den) < 1e-9:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            w0 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / den
            w1 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / den
            w2 = 1.0 - w0 - w1
            mask = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not mask.any():
                continue
            iz = w0 / zt[0] + w1 / zt[1] + w2 / zt[2]
            depth = 1.0 / iz
            sub_z = zbuf[y0:y1 + 1, x0:x1 + 1]
            m2 = mask & (depth > sub_z)
            if not m2.any():
                continue
            nrm = np.cross(Vw[tri[1]] - Vw[tri[0]], Vw[tri[2]] - Vw[tri[0]])
            nl = float(np.linalg.norm(nrm))
            if nl < 1e-12:
                continue
            nrm /= nl
            orient = 1.0
            if float(np.dot(nrm, pos - Vw[tri].mean(axis=0))) < 0:
                orient = -1.0
            n0 = Nw[tri[0]] * orient
            n1 = Nw[tri[1]] * orient
            n2 = Nw[tri[2]] * orient
            w0s = w0[m2]
            w1s = w1[m2]
            w2s = w2[m2]
            nvec = w0s[:, None] * n0 + w1s[:, None] * n1 + w2s[:, None] * n2
            nlen = np.linalg.norm(nvec, axis=1, keepdims=True)
            nvec = nvec / np.where(nlen < 1e-12, 1.0, nlen)
            # 透视校正插值世界坐标 -> 视线方向与阴影查询点
            iz_m = iz[m2]
            w0m = w0s / zt[0]
            w1m = w1s / zt[1]
            w2m = w2s / zt[2]
            wpos = (w0m[:, None] * Vw[tri[0]] + w1m[:, None] * Vw[tri[1]] +
                    w2m[:, None] * Vw[tri[2]]) / iz_m[:, None]
            vdir = pos[None, :] - wpos
            vlen = np.linalg.norm(vdir, axis=1, keepdims=True)
            vdir = vdir / np.where(vlen < 1e-12, 1.0, vlen)
            # ---- 切空间 Bump Mapping（Blinn 高度场法线扰动）----
            # 先采样贴图与归一化亮度梯度，再由三角形世界位置/UV 推导切线 T、副切线 B，
            # 用 N' = normalize(N - strength * (dh/du * T + dh/dv * B)) 扰动着色法线。
            n_shade = nvec
            tex_ok = False
            tex_color = None
            if tex is not None and FUV[ti, 0] >= 0 and len(UV) > int(FUV[ti].max()):
                fuv = UV[FUV[ti]]
                u = (w0m * fuv[0, 0] + w1m * fuv[1, 0] + w2m * fuv[2, 0]) / iz_m
                v = (w0m * fuv[0, 1] + w1m * fuv[1, 1] + w2m * fuv[2, 1]) / iz_m
                # OBJ 写出时 v 已翻转为向上；图像采样需再翻回向下；双线性采样避免贴图像素锯齿
                tx = np.clip(u * tw - 0.5, 0.0, max(tw - 1.001, 0.0))
                ty = np.clip((1.0 - v) * th - 0.5, 0.0, max(th - 1.001, 0.0))
                ix0 = tx.astype(np.int64)
                iy0 = ty.astype(np.int64)
                ix1 = np.minimum(ix0 + 1, tw - 1)
                iy1 = np.minimum(iy0 + 1, th - 1)
                fxw = (tx - ix0)[:, None].astype(np.float32)
                fyw = (ty - iy0)[:, None].astype(np.float32)
                c00 = tex[iy0, ix0].astype(np.float32)
                c10 = tex[iy0, ix1].astype(np.float32)
                c01 = tex[iy1, ix0].astype(np.float32)
                c11 = tex[iy1, ix1].astype(np.float32)
                tex_color = (c00 * (1.0 - fxw) * (1.0 - fyw) + c10 * fxw * (1.0 - fyw) +
                             c01 * (1.0 - fxw) * fyw + c11 * fxw * fyw)
                tex_ok = True
                if bgrad is not None:
                    du1 = float(fuv[1, 0] - fuv[0, 0])
                    dv1 = float(fuv[1, 1] - fuv[0, 1])
                    du2 = float(fuv[2, 0] - fuv[0, 0])
                    dv2 = float(fuv[2, 1] - fuv[0, 1])
                    det = du1 * dv2 - du2 * dv1
                    if abs(det) > 1e-12:
                        e1 = Vw[tri[1]] - Vw[tri[0]]
                        e2 = Vw[tri[2]] - Vw[tri[0]]
                        Tw = (e1 * dv2 - e2 * dv1) / det
                        Bw = (-e1 * du2 + e2 * du1) / det
                        t_o = Tw[None, :] - np.sum(Tw[None, :] * nvec, axis=1, keepdims=True) * nvec
                        tlen = np.linalg.norm(t_o, axis=1, keepdims=True)
                        t_o = t_o / np.where(tlen < 1e-12, 1.0, tlen)
                        b_o = Bw[None, :] - np.sum(Bw[None, :] * nvec, axis=1, keepdims=True) * nvec
                        b_o = b_o - np.sum(b_o * t_o, axis=1, keepdims=True) * t_o
                        blen = np.linalg.norm(b_o, axis=1, keepdims=True)
                        b_o = b_o / np.where(blen < 1e-12, 1.0, blen)
                        gu_t, gv_t = bgrad
                        g00 = gu_t[iy0, ix0][:, None]
                        g10 = gu_t[iy0, ix1][:, None]
                        g01 = gu_t[iy1, ix0][:, None]
                        g11 = gu_t[iy1, ix1][:, None]
                        gu_s = (g00 * (1.0 - fxw) * (1.0 - fyw) + g10 * fxw * (1.0 - fyw) +
                                g01 * (1.0 - fxw) * fyw + g11 * fxw * fyw)
                        h00 = gv_t[iy0, ix0][:, None]
                        h10 = gv_t[iy0, ix1][:, None]
                        h01 = gv_t[iy1, ix0][:, None]
                        h11 = gv_t[iy1, ix1][:, None]
                        gv_s = (h00 * (1.0 - fxw) * (1.0 - fyw) + h10 * fxw * (1.0 - fyw) +
                                h01 * (1.0 - fxw) * fyw + h11 * fxw * fyw)
                        n_shade = (nvec - 0.16 * (gu_s * t_o + gv_s * b_o))
                        ns_len = np.linalg.norm(n_shade, axis=1, keepdims=True)
                        n_shade = n_shade / np.where(ns_len < 1e-12, 1.0, ns_len)
            ndl = np.clip(n_shade @ light_dir, 0.0, 1.0)
            ndl_fill = np.clip(n_shade @ fill_dir, 0.0, 1.0)
            ndl_geom = np.clip(nvec @ light_dir, 0.0, 1.0)
            # 斜射表面使用稍大 bias（slope-scaled bias），避免掠射角自阴影 acne
            bias_scale = 1.0 + 1.4 * np.clip(1.0 - ndl_geom, 0.0, 1.0)
            shadow = _shadow_visibility(wpos, shadow_ctx, bias_scale=bias_scale)
            # ---- 线性空间 PBR：albedo 由 sRGB 解码，Ks/Ns 换算为 F0 / GGX 粗糙度 ----
            if tex_ok and tex_color is not None:
                albedo = _srgb_to_linear(tex_color[:, ::-1].astype(np.float64) / 255.0)
            else:
                albedo = np.broadcast_to(
                    _srgb_to_linear(np.clip(kd, 0.0, 1.0))[None, :], (len(ndl), 3))
            ndv = np.clip(np.sum(n_shade * vdir, axis=1), 1e-4, 1.0)
            hvec = light_dir[None, :] + vdir
            hlen = np.linalg.norm(hvec, axis=1, keepdims=True)
            hvec = hvec / np.where(hlen < 1e-12, 1.0, hlen)
            ndh = np.clip(np.sum(n_shade * hvec, axis=1), 0.0, 1.0)
            vdh = np.clip(np.sum(vdir * hvec, axis=1), 0.0, 1.0)
            rough = _phong_ns_to_ggx_roughness(ns)
            f0 = np.clip(np.asarray(ks, dtype=np.float64).reshape(3), 0.02, 0.90)
            spec_key, f_key = _cook_torrance_specular(ndl, ndv, ndh, vdh, rough, f0)
            # 能量守恒漫反射：diffuse = albedo/π · (1 - F)
            diff_key = albedo * (1.0 / math.pi) * (1.0 - f_key)
            direct = ((diff_key + spec_key) * (ndl * shadow * _PBR_KEY_INTENSITY)[:, None]
                      * _PBR_KEY_COLOR[None, :])
            # 辅光：同一 BRDF，不加阴影，作为柔和冷色补光
            hfill = fill_dir[None, :] + vdir
            hflen = np.linalg.norm(hfill, axis=1, keepdims=True)
            hfill = hfill / np.where(hflen < 1e-12, 1.0, hflen)
            ndh_fill = np.clip(np.sum(n_shade * hfill, axis=1), 0.0, 1.0)
            vdh_fill = np.clip(np.sum(vdir * hfill, axis=1), 0.0, 1.0)
            spec_fill, f_fill = _cook_torrance_specular(ndl_fill, ndv, ndh_fill, vdh_fill, rough, f0)
            diff_fill = albedo * (1.0 / math.pi) * (1.0 - f_fill)
            fill_rad = ((diff_fill + spec_fill) * (ndl_fill * _PBR_FILL_INTENSITY)[:, None]
                        * _PBR_FILL_COLOR[None, :])
            # 半球环境光（天光 / 地面反弹），按法线 Y 平滑过渡
            t_sky = np.clip(0.5 + 0.5 * n_shade[:, 1], 0.0, 1.0)
            t_sky = t_sky * t_sky * (3.0 - 2.0 * t_sky)
            amb_col = (_PBR_GROUND_AMBIENT[None, :] * (1.0 - t_sky[:, None]) +
                       _PBR_SKY_AMBIENT[None, :] * t_sky[:, None])
            amb_rad = albedo * amb_col * _PBR_AMBIENT_GAIN
            # 解析棚拍环境反射（Schlick Fresnel，线性辐射度）
            env_rad = _fresnel_environment_spec(
                n_shade, vdir, ks, ns, shadow=shadow, light_dir=light_dir)
            indirect = fill_rad + amb_rad + env_rad
            ys_idx, xs_idx = np.where(m2)
            yy_dst = y0 + ys_idx
            xx_dst = x0 + xs_idx
            direct_buf[yy_dst, xx_dst] = direct.astype(np.float32)
            indirect_buf[yy_dst, xx_dst] = indirect.astype(np.float32)
            g_cam[yy_dst, xx_dst] = ((wpos - pos) @ Rwc).astype(np.float32)
            g_nrm[yy_dst, xx_dst] = (nvec @ Rwc).astype(np.float32)
            sub_z[m2] = depth[m2]

    if ss > 1:
        direct_s = cv2.resize(direct_buf, (W, H), interpolation=cv2.INTER_AREA)
        indirect_s = cv2.resize(indirect_buf, (W, H), interpolation=cv2.INTER_AREA)
        g_cam_s = g_cam[ss // 2::ss, ss // 2::ss]
        g_nrm_s = g_nrm[ss // 2::ss, ss // 2::ss]
        zbuf_s = zbuf[ss // 2::ss, ss // 2::ss]
    else:
        direct_s = direct_buf
        indirect_s = indirect_buf
        g_cam_s = g_cam
        g_nrm_s = g_nrm
        zbuf_s = zbuf
    valid_s = np.isfinite(zbuf_s) & (zbuf_s < -1e-4)
    occ = _compute_ssao_occupancy(g_cam_s, g_nrm_s, zbuf, valid_s, fx, fy, Wr, Hr,
                                  radius=0.30)
    occ = cv2.GaussianBlur(occ, (5, 5), 0.0)
    occ = np.where(valid_s, occ, 0.0)
    # SSAO 只衰减间接项（环境 / 辅光 / 环境反射），直接主光由 Shadow Map 负责
    ao = 1.0 - 0.65 * occ
    lin = (direct_s.astype(np.float64) + indirect_s.astype(np.float64) * ao[..., None]) * _PBR_EXPOSURE
    srgb = (_linear_to_srgb(_aces_tonemap(lin)) * 255.0).astype(np.float32)
    out_bgr = np.full((H, W, 3), 242, dtype=np.uint8)
    out_bgr[valid_s] = np.clip(srgb[valid_s][:, ::-1] + 0.5, 0.0, 255.0).astype(np.uint8)
    imwrite_unicode(out_path, out_bgr)
    return True