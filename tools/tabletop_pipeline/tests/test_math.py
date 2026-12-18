"""数学与管线核心单元测试（仅依赖 numpy / cv2 / PIL / trimesh + 标准库）。

运行：
    set PYTHONPATH=D:\\Documents\\ComputerGraphics\\TabletopHW\\tools
    python -m tabletop_pipeline.tests.test_math
或：
    python -m unittest tabletop_pipeline.tests.test_math -v
覆盖：
1. yaw 约定 / 四元数 / ZYX 欧拉分解一致性（与 Dandelion T·Rx·Ry·Rz 对齐）；
2. 旋转矩形 OBB 分离轴检测（SAT）；
3. 俯视单应性投影往返、rectified 像素 <-> 桌面平面往返；
4. 2D 框 + yaw 反解真实底部长宽（由 AABB 反解 OBB）；
5. 布局求解：堆叠 base_y、防碰撞推开、桌面边界夹取、4 邻域朝向归一化；
6. view1 四角 solvePnP 相机位姿与像素级重投影误差 + 留出验证点；
7. 外部带贴图 OBJ 归一化（Y 朝上、底面 y=0、长边尺寸、MTL map_Kd）；
8. 导出目录校验器 validate_scene_dir（若 demo 已生成）。
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_TOOLS_DIR = Path(__file__).resolve().parents[2]
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from tabletop_pipeline.geometry import (  # noqa: E402
    footprint_aabb,
    footprint_corners_world,
    local_to_world_xz,
    norm_angle_90,
    obb_overlap,
    rotation_matrix_to_euler_zyx,
    yaw_rotation_matrix,
    yaw_to_quaternion,
)
from tabletop_pipeline.homography import (  # noqa: E402
    apply_homography,
    bbox_to_world_footprint,
    homography_image_to_table,
    rectified_pixel_size,
    table_plane_to_rectified_pixel,
    rectified_pixel_to_table_plane,
    table_world_corners_cm,
)


def _quat_to_rot(q) -> np.ndarray:
    """Eigen 顺序四元数 [x, y, z, w] -> 3x3 旋转矩阵。"""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _euler_rx_ry_rz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


class TestGeometry(unittest.TestCase):
    def test_yaw_convention_and_quaternion(self):
        for deg in (-170.0, -90.0, -33.5, 0.0, 8.0, 90.0, 145.0, 170.0):
            # 局部 +X 在 (X,Z) 平面的世界方向 = (cosθ, -sinθ)
            wx, wz = local_to_world_xz(0.0, 0.0, deg, 1.0, 0.0)
            self.assertAlmostEqual(wx, math.cos(math.radians(deg)), places=9)
            self.assertAlmostEqual(wz, -math.sin(math.radians(deg)), places=9)

            R = yaw_rotation_matrix(deg)
            Rq = _quat_to_rot(yaw_to_quaternion(deg))
            self.assertTrue(np.allclose(R, Rq, atol=1e-12), f"quaternion mismatch at {deg}")

            # Dandelion: Rx·Ry·Rz 在纯 yaw 时等于 Ry(θ)
            rx, ry, rz = rotation_matrix_to_euler_zyx(R)
            self.assertTrue(np.allclose(_euler_rx_ry_rz(rx, ry, rz), R, atol=1e-10))
            if abs(deg) <= 90.0:
                self.assertAlmostEqual(math.degrees(ry), deg, places=6)

    def test_footprint_corners_and_norm_angle(self):
        pts = footprint_corners_world(10.0, -5.0, 20.0, 12.0, 0.0)
        self.assertTrue(np.allclose(pts[:, 0].min(), 0.0))
        self.assertTrue(np.allclose(pts[:, 0].max(), 20.0))
        self.assertTrue(np.allclose(pts[:, 1].min(), -11.0))
        self.assertTrue(np.allclose(pts[:, 1].max(), 1.0))
        self.assertAlmostEqual(norm_angle_90(100.0), -80.0)
        self.assertAlmostEqual(norm_angle_90(-100.0), 80.0)
        self.assertAlmostEqual(norm_angle_90(95.0), -85.0)

    def test_obb_sat(self):
        # 同一矩形：必须判重叠
        res = obb_overlap((0, 0), 20.0, 10.0, 25.0, (0, 0), 20.0, 10.0, 25.0)
        self.assertIsNotNone(res)
        self.assertGreater(res[0], 5.0)
        # 沿局部 X 方向平移 25cm（半长 10+10=20 + 间隙）：不重叠
        dx, dz = math.cos(math.radians(25.0)) * 25.0, -math.sin(math.radians(25.0)) * 25.0
        res = obb_overlap((0, 0), 20.0, 10.0, 25.0, (dx, dz), 20.0, 10.0, 25.0)
        self.assertIsNone(res)
        # AABB 会误判但 OBB 不应误判：
        # A: 20x4 @ yaw45 位于原点（AABB [-8.49,8.49]^2）；
        # B: 4x20 @ yaw45 位于 (8.6,8.6)（AABB ≈ [0.11,17.09]^2，与 A 的 AABB 相交）；
        # 沿 A 短轴 v=(0.707,0.707) 投影：d·v = 12.16 > A 半径 2 + B 半径 10 = 12 → 分离。
        res = obb_overlap((0, 0), 20.0, 4.0, 45.0, (8.6, 8.6), 4.0, 20.0, 45.0)
        self.assertIsNone(res)

    def test_bbox_yaw_inversion(self):
        W, D = 120.0, 60.0
        table_xz = table_world_corners_cm([W, D, 3.0])
        px_per_cm = 8.0
        img_corners = np.array([[0, 0], [W * px_per_cm, 0],
                                [W * px_per_cm, D * px_per_cm], [0, D * px_per_cm]], dtype=np.float64)
        H = homography_image_to_table(img_corners, [W, D, 3.0])
        # 世界角点 -> 像素
        def w2p(xz):
            return np.column_stack([(xz[:, 0] + W / 2) * px_per_cm, (xz[:, 1] + D / 2) * px_per_cm])
        for yaw in (20.0, -15.0, 35.0):
            cx, cz, w, d = 8.0, -4.0, 21.0, 14.8
            corners = footprint_corners_world(cx, cz, w, d, yaw)
            p = w2p(corners)
            bbox = [p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()]
            fp = bbox_to_world_footprint(bbox, H)
            self.assertAlmostEqual(fp.cx, cx, places=3)
            self.assertAlmostEqual(fp.cz, cz, places=3)
            # 反解：A=|c|w+|s|d, B=|s|w+|c|d
            rq = fp.raw_quad_world
            A = rq[:, 0].max() - rq[:, 0].min()
            B = rq[:, 1].max() - rq[:, 1].min()
            th = math.radians(yaw)
            c, s = abs(math.cos(th)), abs(math.sin(th))
            det = c * c - s * s
            w_s = (c * A - s * B) / det
            d_s = (c * B - s * A) / det
            self.assertAlmostEqual(w_s, w, places=3)
            self.assertAlmostEqual(d_s, d, places=3)


class TestHomography(unittest.TestCase):
    def test_homography_roundtrip(self):
        W, D = 120.0, 60.0
        table_xz = table_world_corners_cm([W, D, 3.0])
        src = np.array([[120, 80], [1500, 60], [1550, 980], [80, 1020]], dtype=np.float64)
        H = homography_image_to_table(src, [W, D, 3.0])
        back = apply_homography(H, src)
        self.assertTrue(np.allclose(back, table_xz, atol=1e-6))
        # 桌面平面 -> rectified 像素 -> 桌面平面
        rw, rh = rectified_pixel_size([W, D, 3.0], 8.0)
        wxz = np.array([[-W / 2, -D / 2], [0.0, 0.0], [W / 2, D / 2], [12.5, -7.5]])
        px = table_plane_to_rectified_pixel(wxz, [W, D, 3.0], 8.0)
        self.assertTrue(np.allclose(px[0], [0.0, 0.0], atol=1e-6))
        self.assertTrue(np.allclose(px[2], [rw, rh], atol=1e-3))
        wxz2 = rectified_pixel_to_table_plane(px, [W, D, 3.0], 8.0)
        self.assertTrue(np.allclose(wxz2, wxz, atol=1e-3))


class TestLayout(unittest.TestCase):
    def _base_spec(self, objects):
        return {
            "scene": "unit",
            "table_cm": [120.0, 60.0, 3.0],
            "table_height_cm": 75.0,
            "objects": objects,
        }

    def _identity_corners_H(self):
        W, D = 120.0, 60.0
        s = 8.0
        img_corners = np.array([[0, 0], [W * s, 0], [W * s, D * s], [0, D * s]], dtype=np.float64)
        return homography_image_to_table(img_corners, [W, D, 3.0])

    def _world_bbox_px(self, cx, cz, w, d, yaw):
        W, D, s = 120.0, 60.0, 8.0
        pts = footprint_corners_world(cx, cz, w, d, yaw)
        px = np.column_stack([(pts[:, 0] + W / 2) * s, (pts[:, 1] + D / 2) * s])
        return [float(px[:, 0].min()), float(px[:, 1].min()), float(px[:, 0].max()), float(px[:, 1].max())]

    def test_stack_bbox_yaw_and_collision(self):
        from tabletop_pipeline.layout import solve_layout

        H = self._identity_corners_H()
        spec = self._base_spec([
            {"id": "book1", "label": "book", "shape": "book", "thickness_cm": 2.0},
            {"id": "book2", "label": "book", "shape": "book", "thickness_cm": 2.2, "on_top_of": "book1"},
            {"id": "phone", "label": "phone", "shape": "phone"},
        ])
        ann = {
            "manual_boxes": [
                {"id": "book1", "label": "book", "bbox": self._world_bbox_px(8.0, -4.0, 21.0, 14.8, 20.0), "yaw_deg": 20.0},
                {"id": "book2", "label": "book", "bbox": self._world_bbox_px(8.0, -4.0, 21.0, 14.8, 20.0), "yaw_deg": 20.0},
                {"id": "phone", "label": "phone", "bbox": self._world_bbox_px(30.0, 12.0, 15.0, 7.2, 0.0), "yaw_deg": 0.0},
            ]
        }
        layout = solve_layout(spec, [], ann, H, input_root=".", spec_dir=".")
        objs = {o["id"]: o for o in layout["objects"]}
        # 2D 框 + yaw 反解真实底部长宽
        self.assertAlmostEqual(objs["book1"]["width_cm"], 21.0, delta=0.05)
        self.assertAlmostEqual(objs["book1"]["depth_cm"], 14.8, delta=0.05)
        self.assertAlmostEqual(objs["book1"]["yaw_deg"], 20.0, delta=0.01)
        self.assertAlmostEqual(objs["phone"]["width_cm"], 15.0, delta=0.05)
        self.assertAlmostEqual(objs["phone"]["depth_cm"], 7.2, delta=0.05)
        # 贴地 / 堆叠
        self.assertAlmostEqual(objs["book1"]["base_y_cm"], 0.0, places=6)
        self.assertAlmostEqual(objs["book2"]["base_y_cm"], 2.0, places=3)
        self.assertAlmostEqual(objs["book2"]["top_y_cm"], 4.2, places=3)
        # 同投影的叠放书不应被判为碰撞
        self.assertEqual(layout["collisions_remaining"], [])

    def test_circular_and_plant_collision_footprints(self):
        """圆形容器按圆直径统一足迹；盆栽碰撞/贴边只用花盆底座，叶片可探出。"""
        from tabletop_pipeline.layout import solve_layout

        H = self._identity_corners_H()
        spec = self._base_spec([
            {"id": "vase", "label": "vase", "shape": "vase", "height_cm": 13.0},
            {"id": "plant", "label": "plant", "shape": "plant", "height_cm": 16.0},
        ])
        ann = {"manual_boxes": [
            # 人工框把圆瓶拉成 29x21 的扁矩形；把盆栽放在贴近左边界处
            {"id": "vase", "label": "vase", "bbox": self._world_bbox_px(10.0, 0.0, 29.0, 21.0, 0.0), "yaw_deg": 0.0},
            {"id": "plant", "label": "plant", "bbox": self._world_bbox_px(-57.0, -8.0, 21.0, 18.0, 0.0), "yaw_deg": 0.0},
        ]}
        layout = solve_layout(spec, [], ann, H, input_root=".", spec_dir=".", max_iters=10)
        objs = {o["id"]: o for o in layout["objects"]}
        vase = objs["vase"]
        expected_d = 2.0 * min(10.5, 0.58 * 13.0)
        self.assertAlmostEqual(vase["width_cm"], expected_d, delta=0.05)
        self.assertAlmostEqual(vase["depth_cm"], expected_d, delta=0.05)
        self.assertAlmostEqual(vase["collision_width_cm"], expected_d, delta=0.05)
        plant = objs["plant"]
        self.assertAlmostEqual(plant["width_cm"], 21.0, delta=0.2)
        self.assertAlmostEqual(plant["depth_cm"], 18.0, delta=0.2)
        self.assertAlmostEqual(plant["collision_width_cm"], 10.08, delta=0.2)
        self.assertAlmostEqual(plant["collision_depth_cm"], 10.08, delta=0.2)
        # 边界夹取只要求花盆底座在桌内，允许叶片略微探出
        x0, _, x1, _ = footprint_aabb(plant["center_xz_cm"][0], plant["center_xz_cm"][1],
                                      plant["collision_width_cm"], plant["collision_depth_cm"],
                                      plant["yaw_deg"])
        self.assertGreaterEqual(x0, -60.4)
        self.assertLessEqual(x1, 60.4)
        self.assertEqual(layout["collisions_remaining"], [])

    def test_manual_polygon_priority_and_silhouette_fit(self):
        """人工轮廓优先于人工框，并触发鼠标轮廓拟合与贴图 mask 透传。"""
        from tabletop_pipeline.layout import solve_layout
        from tabletop_pipeline.silhouette_fit import superellipse_polygon
        from tabletop_pipeline.geometry import local_to_world_xz

        H = self._identity_corners_H()
        spec = self._base_spec([
            {"id": "mouse", "label": "mouse", "shape": "mouse"},
            {"id": "book", "label": "book", "shape": "book", "thickness_cm": 2.0},
        ])
        W, D, s = 120.0, 60.0, 8.0

        def w2p(xz):
            return np.column_stack([(xz[:, 0] + W / 2) * s, (xz[:, 1] + D / 2) * s])

        # 鼠标：真实 yaw=30°，长 11、宽 6.2 的超椭圆轮廓
        loc = superellipse_polygon(11.0, 6.2, exponent=2.6, n=72)
        mouse_w = np.array([local_to_world_xz(10.0, -5.0, 30.0, x, z) for x, z in loc])
        mouse_poly = w2p(mouse_w)
        # 书：矩形轮廓
        book_w = footprint_corners_world(35.0, 15.0, 21.0, 14.8, -15.0)
        book_poly = w2p(book_w)
        ann = {
            "manual_boxes": [
                # 同 id 的旧人工框应被人工轮廓覆盖
                {"id": "mouse", "label": "mouse", "bbox": self._world_bbox_px(0.0, 0.0, 20.0, 20.0, 0.0),
                 "yaw_deg": 0.0},
            ],
            "manual_polygons": [
                {"id": "mouse", "label": "mouse", "points": mouse_poly.tolist(), "source": "manual"},
                {"id": "book", "label": "book", "points": book_poly.tolist(), "source": "manual"},
            ],
        }
        layout = solve_layout(spec, [], ann, H, input_root=".", spec_dir=".", max_iters=5)
        objs = {o["id"]: o for o in layout["objects"]}
        mouse, book = objs["mouse"], objs["book"]
        self.assertEqual(mouse["footprint_source"], "manual_mask")
        self.assertTrue(mouse["measured_from"].startswith("manual_polygon"))
        self.assertIsNotNone(mouse["mask_polygon_world"])
        self.assertIsNotNone(mouse["silhouette_fit"])
        self.assertGreaterEqual(mouse["silhouette_fit"]["iou_after"],
                                mouse["silhouette_fit"]["iou_before"])
        self.assertAlmostEqual(mouse["center_xz_cm"][0], 10.0, delta=0.6)
        self.assertAlmostEqual(mouse["center_xz_cm"][1], -5.0, delta=0.6)
        self.assertAlmostEqual(mouse["width_cm"], 11.0, delta=0.6)
        self.assertLess(abs(math.radians(mouse["yaw_deg"] - 30.0)), math.radians(4.0))
        self.assertEqual(book["footprint_source"], "manual_mask")
        self.assertEqual(book["measured_from"], "manual_polygon")
        self.assertAlmostEqual(book["width_cm"], 21.0, delta=0.05)
        self.assertAlmostEqual(book["depth_cm"], 14.8, delta=0.05)
        self.assertAlmostEqual(book["yaw_deg"], -15.0, delta=0.05)

    def test_silhouette_fit_occluded_mouse(self):
        """掩膜有局部缺口时，轮廓模板 IoU 拟合应改善鼠标朝向估计（参考 DRO 思路）。"""
        from tabletop_pipeline.geometry import local_to_world_xz, OrientedFootprint
        from tabletop_pipeline.homography import oriented_rect_from_world_points
        from tabletop_pipeline.silhouette_fit import refine_mask_footprint, superellipse_polygon

        true_yaw, w, d, cx, cz = 32.0, 11.0, 6.2, 10.0, -5.0
        loc = superellipse_polygon(w, d, exponent=2.6, n=72)
        keep = []
        for x, z in loc:
            ang = math.degrees(math.atan2(z, x)) % 360.0
            if 150.0 <= ang <= 225.0:  # 模拟局部遮挡/缺口
                continue
            keep.append((x, z))
        poly_w = np.array([local_to_world_xz(cx, cz, true_yaw, x, z) for x, z in keep])
        rcx, rcz, rw, rd, ryaw = oriented_rect_from_world_points(poly_w)
        fp = OrientedFootprint(rcx, rcz, rw, rd, ryaw, source="mask")
        res = refine_mask_footprint(fp, poly_w, "mouse")
        self.assertIsNotNone(res)
        m = res.metrics
        self.assertTrue(m["applied"])
        self.assertGreater(m["iou_after"], m["iou_before"] + 0.004)
        self.assertLess(abs(m["yaw_after"] - true_yaw), abs(m["yaw_before"] - true_yaw))
        self.assertLessEqual(abs(m["yaw_after"] - true_yaw), 2.5)

    def test_monitor_and_plant_base_collision_footprint(self):
        """显示器/盆栽的碰撞足迹只取底座，避免竖直物体俯视框被视差拉大。"""
        from tabletop_pipeline.layout import solve_layout

        H = self._identity_corners_H()
        spec = self._base_spec([
            {"id": "monitor", "label": "monitor", "shape": "monitor", "height_cm": 34.0},
            {"id": "plant", "label": "plant", "shape": "plant", "height_cm": 16.0},
        ])
        ann = {
            "manual_boxes": [
                {"id": "monitor", "label": "monitor",
                 "bbox": self._world_bbox_px(10.0, -10.0, 22.4, 22.2, 0.0), "yaw_deg": 0.0},
                {"id": "plant", "label": "plant",
                 "bbox": self._world_bbox_px(-40.0, 10.0, 20.4, 18.1, 0.0), "yaw_deg": 0.0},
            ]
        }
        layout = solve_layout(spec, [], ann, H, input_root=".", spec_dir=".")
        objs = {o["id"]: o for o in layout["objects"]}
        monitor, plant = objs["monitor"], objs["plant"]
        self.assertLess(monitor["collision_width_cm"], monitor["width_cm"])
        self.assertLess(monitor["collision_depth_cm"], monitor["depth_cm"])
        self.assertGreater(monitor["collision_width_cm"], 2.0)
        self.assertAlmostEqual(plant["collision_width_cm"], plant["collision_depth_cm"], delta=1e-6)
        self.assertAlmostEqual(plant["collision_width_cm"], 0.56 * 18.1, delta=0.1)

    def test_collision_push_and_boundary_clamp(self):
        from tabletop_pipeline.layout import solve_layout

        H = self._identity_corners_H()
        spec = self._base_spec([
            {"id": "a", "label": "book", "shape": "book"},
            {"id": "b", "label": "book", "shape": "book"},
            {"id": "c", "label": "phone", "shape": "phone"},
        ])
        # a/b 重叠 6cm；c 超出桌面右边界
        ann = {"manual_boxes": [
            {"id": "a", "label": "book", "bbox": self._world_bbox_px(-20.0, 0.0, 21.0, 14.8, 0.0), "yaw_deg": 0.0},
            {"id": "b", "label": "book", "bbox": self._world_bbox_px(-14.0, 0.0, 21.0, 14.8, 0.0), "yaw_deg": 0.0},
            {"id": "c", "label": "phone", "bbox": self._world_bbox_px(57.0, 20.0, 15.0, 7.2, 0.0), "yaw_deg": 0.0},
        ]}
        layout = solve_layout(spec, [], ann, H, input_root=".", spec_dir=".")
        objs = {o["id"]: o for o in layout["objects"]}
        res = obb_overlap(tuple(objs["a"]["center_xz_cm"]), objs["a"]["width_cm"], objs["a"]["depth_cm"], objs["a"]["yaw_deg"],
                          tuple(objs["b"]["center_xz_cm"]), objs["b"]["width_cm"], objs["b"]["depth_cm"], objs["b"]["yaw_deg"])
        self.assertTrue(res is None or res[0] <= 0.05, f"residual overlap {res}")
        self.assertEqual(layout["collisions_remaining"], [])
        # 边界：手机 AABB 必须完全落在桌面 [-60,60]x[-30,30] 内（margin 0.4）
        x0, z0, x1, z1 = footprint_aabb(objs["c"]["center_xz_cm"][0], objs["c"]["center_xz_cm"][1],
                                        objs["c"]["width_cm"], objs["c"]["depth_cm"], objs["c"]["yaw_deg"])
        self.assertGreaterEqual(x0, -60.4)
        self.assertLessEqual(x1, 60.0 - 0.4 + 1e-3)
        self.assertLessEqual(z1, 30.0 - 0.4 + 1e-3)


class TestCameraPnP(unittest.TestCase):
    def test_solve_pnp_exact_reprojection(self):
        from PIL import Image
        from tabletop_pipeline.camera import project_points_world, solve_camera_pose

        W, H = 1600, 1200
        fx = fy = 1250.0
        cx, cy = W / 2.0, H / 2.0
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        C = np.array([66.0, 84.0, 126.0], dtype=np.float64)
        target = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        f = (target - C) / np.linalg.norm(target - C)
        r = np.cross(f, np.array([0.0, 1.0, 0.0]))
        r /= np.linalg.norm(r)
        up_c = np.cross(r, f)
        R = np.vstack([r, -up_c, f])  # 世界->相机（OpenCV：x 右 y 下 z 前）
        t = -R @ C

        def proj(P):
            Pc = (R @ np.asarray(P, dtype=np.float64).reshape(3, 1) + t.reshape(3, 1)).reshape(3)
            return np.array([fx * Pc[0] / Pc[2] + cx, fy * Pc[1] / Pc[2] + cy])

        table_xz = table_world_corners_cm([120.0, 60.0, 3.0])
        corners_world = np.column_stack([table_xz[:, 0], np.zeros(4), table_xz[:, 1]])
        corners_px = np.array([proj(p) for p in corners_world])
        eval_world = [(20.0, 0.0, -14.0), (-32.0, 0.0, -4.0), (45.0, 9.5, -3.0)]
        eval_px = np.array([proj(p) for p in eval_world])

        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "view1.png"
            Image.new("RGB", (W, H), (180, 180, 180)).save(img_path)
            pose = solve_camera_pose(
                img_path, corners_px, [120.0, 60.0, 3.0],
                camera_cfg={"fx_px": fx, "fy_px": fy},
                eval_points=[{"name": f"p{i}", "xy": px, "world_cm": w}
                             for i, (px, w) in enumerate(zip(eval_px, eval_world))],
            )
        self.assertTrue(pose["valid"])
        self.assertLess(pose["reprojection_mean_px"], 1e-3)
        self.assertLess(pose["reprojection_max_px"], 1e-2)
        self.assertTrue(np.allclose(pose["camera_center_cm"], C, atol=1e-2), pose["camera_center_cm"])
        self.assertLess(pose["eval_max_px"], 1e-2)
        self.assertLess(pose["roll_error_deg"], 1e-3)
        # project_points_world 与直接投影一致
        proj2 = project_points_world(pose, np.array([[20.0, 0.0, -14.0]]))
        self.assertTrue(np.allclose(proj2[0], eval_px[0], atol=1e-2))
        # 输出的相机 metadata 单位 = 10cm
        self.assertTrue(np.allclose(pose["camera_metadata"]["position"], C / 10.0, atol=1e-3))


class TestAssetAndValidate(unittest.TestCase):
    def test_normalize_external_mug(self):
        from tabletop_pipeline.asset_norm import normalize_asset
        from tabletop_pipeline.validate import validate_scene_dir

        root = Path(__file__).resolve().parents[3]
        src = root / "demo" / "01_采集与原始资产" / "assets_raw" / "mug" / "mug.obj"
        if not src.exists():
            self.skipTest(f"demo 资产不存在: {src}")
        with tempfile.TemporaryDirectory() as td:
            info = normalize_asset(src, td, "mug", target_long_cm=8.5, up_axis="Y")
            self.assertTrue(info["has_uv"])
            self.assertIsNotNone(info["texture_file"])
            self.assertTrue((Path(td) / info["obj_file"]).exists())
            self.assertTrue((Path(td) / info["mtl_file"]).exists())
            self.assertTrue((Path(td) / info["texture_file"]).exists())
            mtl_text = (Path(td) / info["mtl_file"]).read_text(encoding="utf-8")
            self.assertIn("map_Kd", mtl_text)
            # 顶点范围：底面 y=0，长边 8.5cm -> 0.85 Dandelion 单位
            verts = []
            for line in (Path(td) / info["obj_file"]).read_text(encoding="utf-8").splitlines():
                if line.startswith("v "):
                    verts.append([float(x) for x in line.split()[1:4]])
            v = np.array(verts)
            self.assertAlmostEqual(float(v[:, 1].min()), 0.0, places=4)
            self.assertAlmostEqual(float(max(v[:, 0].max() - v[:, 0].min(), v[:, 2].max() - v[:, 2].min())), 0.85, places=3)
            self.assertAlmostEqual(float(v[:, 0].min() + v[:, 0].max()), 0.0, places=4)
            self.assertAlmostEqual(float(v[:, 2].min() + v[:, 2].max()), 0.0, places=4)
            # 构造最小 MTL/OBJ 文件测试校验器不报错路径在 demo 场景上测试
        for scene in ("main_desk", "generalize_desk"):
            sd = root / "demo" / "02_导出场景与过程图" / scene
            if not (sd / "metadata.json").exists():
                continue
            rep = validate_scene_dir(sd)
            self.assertTrue(rep["ok"], f"{scene}: {rep.get('errors')}")

    def test_uv_preserving_decimation(self):
        """带 UV 的网格减面后，UV 需要通过重心坐标重投影保留（不能丢贴图）。"""
        import trimesh
        from PIL import Image
        from tabletop_pipeline.asset_norm import normalize_asset, transfer_uv_barycentric

        # 1) 解析 UV 校验：icosphere 解析球面 UV 与重投影结果对比
        src = trimesh.creation.icosphere(subdivisions=4, radius=5.0)  # 5120 面
        v = np.asarray(src.vertices)
        uv = np.stack([
            np.arctan2(v[:, 2], v[:, 0]) / (2.0 * np.pi) + 0.5,
            np.arcsin(np.clip(v[:, 1] / 5.0, -1.0, 1.0)) / np.pi + 0.5,
        ], axis=1)
        src.visual = trimesh.visual.TextureVisuals(uv=uv)
        dec = src.simplify_quadric_decimation(face_count=1200)
        tuv, max_dev = transfer_uv_barycentric(v, np.asarray(src.faces), uv,
                                              np.asarray(dec.vertices))
        self.assertLess(max_dev, 0.2)
        dv = np.asarray(dec.vertices)
        ref_uv = np.stack([
            np.arctan2(dv[:, 2], dv[:, 0]) / (2.0 * np.pi) + 0.5,
            np.arcsin(np.clip(dv[:, 1] / 5.0, -1.0, 1.0)) / np.pi + 0.5,
        ], axis=1)
        du = np.abs(tuv - ref_uv)
        du[:, 0] = np.minimum(du[:, 0], 1.0 - du[:, 0])
        self.assertLess(float(du.mean()), 0.02)
        self.assertLess(float(np.percentile(du, 95)), 0.03)

        # 2) 端到端：带贴图 GLB 经 normalize_asset 减面后仍保留 UV/贴图
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            mat = trimesh.visual.material.SimpleMaterial(
                image=Image.fromarray(np.full((64, 64, 3), 180, dtype=np.uint8)))
            src.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
            glb = td / "sphere.glb"
            trimesh.Scene(geometry={"sphere": src}).export(glb)
            info = normalize_asset(glb, td / "out", "sphere", target_long_cm=10.0, max_faces=300)
            self.assertTrue(info["has_uv"])
            self.assertLessEqual(info["faces"], 300)
            self.assertIsNotNone(info["texture_file"])
            self.assertTrue((td / "out" / info["texture_file"]).exists())
            self.assertTrue(any("保 UV 减面" in w for w in info["warnings"]))
            obj_lines = (td / "out" / info["obj_file"]).read_text(encoding="utf-8").splitlines()
            n_v = sum(1 for ln in obj_lines if ln.startswith("v "))
            n_vt = sum(1 for ln in obj_lines if ln.startswith("vt "))
            self.assertEqual(n_v, n_vt)


    def test_cluster_decimation_and_corner_uv(self):
        """UV 接缝网格：顶点聚类兜底不产生退化面，角点 UV 写出为分离 v/vt 索引。"""
        from tabletop_pipeline.asset_norm import (
            _cluster_decimate_with_uv, _welded_connectivity_stats)
        from tabletop_pipeline.obj_writer import write_obj_corner_uvs

        # 单位立方体：每个面顶点独立（模拟 UV 接缝把同一位置顶点复制成多份）
        quads = [
            ([-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1]),
            ([-1, -1, 1], [-1, 1, 1], [1, 1, 1], [1, -1, 1]),
            ([-1, -1, -1], [-1, -1, 1], [1, -1, 1], [1, -1, -1]),
            ([-1, 1, -1], [1, 1, -1], [1, 1, 1], [-1, 1, 1]),
            ([-1, -1, -1], [-1, 1, -1], [-1, 1, 1], [-1, -1, 1]),
            ([1, -1, -1], [1, -1, 1], [1, 1, 1], [1, 1, -1]),
        ]
        V, F, UV = [], [], []
        for qi, q in enumerate(quads):
            base = len(V)
            V.extend(q)
            for k, (u, v) in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
                # 每个面映射到图集中不同区块，强化接缝
                UV.append([(qi % 3) / 3.0 + u / 3.0, (qi // 3) / 2.0 + v / 2.0])
            F.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]])
        V, F, UV = np.asarray(V, float), np.asarray(F, int), np.asarray(UV, float)
        # 焊合后应为闭合流形：无边界边；删一个面后应出现边界边
        self.assertEqual(_welded_connectivity_stats(V, F)["boundary_edges"], 0)
        self.assertGreater(_welded_connectivity_stats(V, F[:-1])["boundary_edges"], 0)

        Vc, Fc, Uc = _cluster_decimate_with_uv(V, F, UV, target_faces=8)
        self.assertGreater(len(Fc), 0)
        self.assertLessEqual(len(Fc), len(F))
        self.assertTrue(np.all(Fc >= 0) and np.all(Fc < len(Vc)))
        self.assertTrue(np.all((Fc[:, 0] != Fc[:, 1]) & (Fc[:, 1] != Fc[:, 2])
                               & (Fc[:, 0] != Fc[:, 2])))
        # 每个新面角点 UV 必须来自某个原始面的角点（不得跨接缝插值出中间值）
        orig_corners = {tuple(np.round(x, 6)) for x in UV[F].reshape(-1, 2)}
        for row in Uc.reshape(-1, 2):
            self.assertIn(tuple(np.round(row, 6)), orig_corners)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cube.obj"
            write_obj_corner_uvs(p, "cube", Vc, Uc, Fc, mtllib="cube.mtl",
                                 mat_name="cube_mat", scale_to_units=0.1)
            lines = p.read_text(encoding="utf-8").splitlines()
            n_v = sum(1 for ln in lines if ln.startswith("v "))
            n_vt = sum(1 for ln in lines if ln.startswith("vt "))
            self.assertLess(n_v, len(Uc) * 3)  # 共享顶点，不按面复制 v
            self.assertLessEqual(n_vt, len(Uc) * 3)
            face_lines = [ln for ln in lines if ln.startswith("f ")]
            self.assertEqual(len(face_lines), len(Fc))
            vts = [[float(x) for x in ln.split()[1:3]] for ln in lines if ln.startswith("vt ")]
            for fi, ln in enumerate(face_lines):
                parts = ln.split()[1:]
                self.assertEqual(len(parts), 3)
                self.assertTrue(all("/" in t for t in parts))
                for ci, tok in enumerate(parts):
                    vi, ti = tok.split("/")
                    self.assertGreaterEqual(int(vi), 1)
                    self.assertLessEqual(int(vi), n_v)
                    self.assertGreaterEqual(int(ti), 1)
                    self.assertLessEqual(int(ti), n_vt)
                    # 写出 v 向上（1-v），应与面角点 UV 对应
                    self.assertAlmostEqual(vts[int(ti) - 1][0], float(Uc[fi, ci, 0]), places=4)
                    self.assertAlmostEqual(vts[int(ti) - 1][1], 1.0 - float(Uc[fi, ci, 1]), places=4)

    def test_mask_guided_texture_cleanup(self):
        """带实例 mask 的顶面裁剪：mask 外背景应被修复为物体颜色，而不是残留桌面背景。"""
        import cv2
        from tabletop_pipeline.geometry import OrientedFootprint
        from tabletop_pipeline.textures import crop_oriented_top_texture

        table_cm = [60.0, 40.0]
        px_per_cm = 8.0
        rect = np.zeros((320, 480, 3), dtype=np.uint8)
        rect[:, :] = (40, 90, 150)  # 木色桌面背景（BGR）
        cv2.ellipse(rect, (240, 160), (70, 42), 0, 0, 360, (60, 180, 70), -1)  # 绿色物体
        ang = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
        mask_world = np.stack([8.75 * np.cos(ang), 5.25 * np.sin(ang)], axis=1)
        fp = OrientedFootprint(cx=0.0, cz=0.0, width=20.0, depth=12.0, yaw_deg=0.0)
        raw = crop_oriented_top_texture(rect, fp, table_cm, px_per_cm, out_size=(160, 96),
                                        clean_table_bg=False)
        clean = crop_oriented_top_texture(rect, fp, table_cm, px_per_cm, out_size=(160, 96),
                                          mask_polygon_world=mask_world, clean_table_bg=False)
        desk = np.array([40.0, 90.0, 150.0])
        obj = np.array([60.0, 180.0, 70.0])

        def _corner_dist(img):
            pts = np.array([img[2, 2], img[2, -3], img[-3, 2], img[-3, -3]], dtype=np.float32)
            return float(np.linalg.norm(pts - obj[None, :], axis=1).mean())

        # 未清理时四角是桌面背景；清理后四角应接近绿色物体表面
        self.assertLess(float(np.linalg.norm(raw[2, 2].astype(np.float32) - desk)), 20.0)
        self.assertLess(_corner_dist(clean), 30.0)
        self.assertLess(float(np.linalg.norm(clean[48, 80].astype(np.float32) - obj)), 25.0)

    def test_table_background_texture_cleanup(self):
        """无 mask 的人工补标裁剪：按整张俯视图桌面主色清理边界连通背景。"""
        import cv2
        from tabletop_pipeline.textures import clean_table_background

        desk = np.full((120, 200, 3), (170, 200, 220), dtype=np.uint8)
        desk[:, 98:102] = (162, 192, 212)  # 轻微木纹变化，不改变主色
        bg_lab = cv2.cvtColor(desk, cv2.COLOR_BGR2LAB).astype(np.float32).mean(axis=(0, 1))
        crop = np.full((120, 160, 3), (170, 200, 220), dtype=np.uint8)
        crop[25:95, 30:130] = (115, 115, 115)  # 居中灰色键盘，外圈是木色桌面
        out, applied = clean_table_background(crop, bg_lab, tol=28.0)
        self.assertTrue(applied)
        self.assertLess(float(np.linalg.norm(out[60, 80].astype(np.float32) - 115.0)), 6.0)
        self.assertLess(float(np.linalg.norm(out[3, 3].astype(np.float32) - 115.0)), 40.0)
        # 满幅物体（没有桌面背景）不应被误清理
        full = np.full((120, 160, 3), (115, 115, 115), dtype=np.uint8)
        _, applied2 = clean_table_background(full, bg_lab, tol=28.0)
        self.assertFalse(applied2)

    def test_desk_texture_cleanup_removes_object_ghosts(self):
        """桌面纹理清理：根据布局足迹抹掉实拍物体残影并重铺干净木纹。"""
        from tabletop_pipeline.textures import synthesize_clean_tabletop

        H, W = 400, 800
        px_per_cm, table_cm = 8.0, [100.0, 50.0]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        base = np.zeros((H, W, 3), dtype=np.float32)
        base[..., 0] = 165.0 + 12.0 * np.sin(yy / 25.0) + 0.02 * xx
        base[..., 1] = 195.0 + 14.0 * np.sin(yy / 25.0) + 0.02 * xx
        base[..., 2] = 220.0 + 16.0 * np.sin(yy / 25.0) + 0.02 * xx
        rect = np.clip(base, 0, 255).astype(np.uint8)
        rect[150:260, 300:470] = (45, 55, 70)  # 深色物体残影贴在图中央
        rect[150:260, 300:470] = np.where(
            (np.arange(150, 260)[:, None] % 17 < 3)[..., None], (40, 90, 200), rect[150:260, 300:470])
        H_img_to_world = np.array([[1.0 / px_per_cm, 0.0, -table_cm[0] / 2.0],
                                   [0.0, 1.0 / px_per_cm, -table_cm[1] / 2.0],
                                   [0.0, 0.0, 1.0]])
        layout = {"objects": [{
            "center_xz_cm": [0.0, 0.0], "width_cm": 21.25, "depth_cm": 13.75,
            "yaw_deg": 0.0, "height_cm": 10.0,
        }]}
        cleaned, mask, info = synthesize_clean_tabletop(
            rect, layout, {}, [], H_img_to_world, table_cm, px_per_cm)
        self.assertTrue(info["used"])
        self.assertGreater(float((mask > 0).mean()), 0.05)
        center = cleaned[175:235, 330:440].astype(np.float32)
        wood = base[175:235, 330:440]
        # 修补后中心区域应回到木色（与原木色均值差小），明显不再是深色物体
        self.assertLess(float(np.linalg.norm(center.mean(axis=(0, 1)) - wood.mean(axis=(0, 1)))), 48.0)
        self.assertGreater(float(center[..., 0].mean()), 130.0)
        self.assertGreater(float(np.linalg.norm(center.mean(axis=(0, 1)) - np.array([45.0, 55.0, 70.0]))), 150.0)
        # 边缘仍保持木色亮度，不会被深色物体污染
        self.assertGreater(float(cleaned[8, 8, 0]), 120.0)

    def test_desk_texture_image_quilting_and_plank_seams(self):
        """桌面木纹 Image Quilting：重叠块最小误差边界拼接，并连续重建横向拼板缝。"""
        from tabletop_pipeline.textures import (
            _min_cut_vertical,
            synthesize_clean_tabletop,
        )

        # 1) 最小误差边界：低误差谷在对角线时应沿谷切割
        yy, xx = np.mgrid[0:40, 0:24].astype(np.float64)
        err = 0.05 + np.abs(xx - (yy * 0.5 + 2.0))
        seam = _min_cut_vertical(err)
        self.assertEqual(len(seam), 40)
        self.assertLessEqual(int(np.max(np.abs(np.diff(seam)))), 1)
        self.assertLess(float(np.mean(np.abs(seam - (np.arange(40) * 0.5 + 2.0)))), 2.0)

        # 2) 带明确横向拼板缝 + 木纹波动的桌面：拼接后缝线应贯穿原物体遮挡区
        H, W = 360, 720
        px_per_cm, table_cm = 8.0, [90.0, 45.0]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        base = np.zeros((H, W, 3), dtype=np.float32)
        grain = 8.0 * np.sin(yy / 9.0 + 0.4 * np.sin(xx / 90.0)) + 3.0 * np.sin(yy / 3.1 + xx / 170.0)
        for c, val in enumerate((105.0, 140.0, 172.0)):
            base[..., c] = val + grain
        for seam_y in (90, 180, 270):
            base[seam_y:seam_y + 2, :, :] *= 0.55
        rng = np.random.default_rng(7)
        base += rng.normal(0.0, 1.8, size=(H, W, 1)).astype(np.float32)
        rect = np.clip(base, 0, 255).astype(np.uint8)
        rect[120:240, 280:460] = (40, 55, 75)  # 居中深色物体（压住 y=180 的缝线）
        H_img_to_world = np.array([[1.0 / px_per_cm, 0.0, -table_cm[0] / 2.0],
                                   [0.0, 1.0 / px_per_cm, -table_cm[1] / 2.0],
                                   [0.0, 0.0, 1.0]])
        layout = {"objects": [{
            "center_xz_cm": [0.0, 0.0], "width_cm": 22.5, "depth_cm": 15.0,
            "yaw_deg": 0.0, "height_cm": 8.0,
        }]}
        cleaned, mask, info = synthesize_clean_tabletop(
            rect, layout, {}, [], H_img_to_world, table_cm, px_per_cm)
        self.assertTrue(info["used"])
        self.assertEqual(info.get("synthesis"), "image_quilting")
        self.assertGreater(int(info.get("quilt_patches", 0)), 4)
        self.assertGreaterEqual(int(info.get("seam_lines_reconstructed", 0)), 2)
        seam_rows = info.get("seam_rows_px", [])
        self.assertTrue(any(abs(int(r) - 180) <= 4 for r in seam_rows), seam_rows)
        r = min(seam_rows, key=lambda v: abs(int(v) - 180))
        lum = cleaned.astype(np.float32).mean(axis=2)
        ref = 0.5 * (lum[max(r - 8, 0)] + lum[min(r + 8, H - 1)])
        contrast = ref - lum[r]
        # 缝线在干净列（x=120）与被物体占用的列（x=370）都应连续存在
        self.assertGreater(float(contrast[100:200].mean()), 8.0)
        self.assertGreater(float(contrast[330:430].mean()), 8.0)
        # 修补区域整体应与干净木面同色，而不是深色物体残影
        region_mean = cleaned[135:225, 300:440].astype(np.float32).mean(axis=(0, 1))
        clean_mean = cleaned[135:225, 100:240].astype(np.float32).mean(axis=(0, 1))
        self.assertLess(float(np.linalg.norm(region_mean - clean_mean)), 30.0)
        self.assertGreater(float(np.linalg.norm(region_mean - np.array([40.0, 55.0, 75.0]))), 120.0)

    def test_procedural_special_shapes(self):
        """monitor/keyboard/plant/banana/mug/vase 程序化形状、包围盒、UV 与 label 推断。"""
        from tabletop_pipeline.procedural import build_object, infer_shape

        cases = [
            ("monitor", {"width": 34.0, "depth": 12.0, "height": 30.0}, 80, 30.0),
            ("keyboard", {"width": 40.0, "depth": 14.0, "height": 2.0}, 400, 2.0),
            ("plant", {"width": 22.0, "depth": 22.0, "height": 18.0}, 500, 18.05),
            ("banana", {"width": 18.0, "depth": 7.0, "height": 3.5}, 180, 3.5),
            ("mug", {"radius": 4.2, "height": 9.5}, 200, 9.5),
            ("vase", {"radius": 5.0, "height": 16.0}, 400, 16.05),
            ("drawer_box", {"width": 23.0, "depth": 10.2, "height": 13.0, "drawer_count": 3}, 300, 13.05),
        ]
        for shape, dims, min_faces, max_h in cases:
            res = build_object(shape, dims)
            mesh = res["mesh"]
            v = np.array(mesh.verts, dtype=np.float64)
            uv = np.array(mesh.uvs, dtype=np.float64)
            self.assertTrue(np.isfinite(v).all(), shape)
            self.assertGreaterEqual(mesh.num_faces, min_faces, shape)
            self.assertGreaterEqual(float(v[:, 1].min()), -1e-3, shape)
            self.assertLessEqual(float(v[:, 1].max()), max_h + 1e-3, shape)
            self.assertIsNotNone(res["atlas"], shape)
            self.assertGreaterEqual(float(uv.min()), -1e-4, shape)
            self.assertLessEqual(float(uv.max()), 1.0 + 1e-4, shape)
        self.assertEqual(infer_shape("monitor"), "monitor")
        self.assertEqual(infer_shape("tv"), "monitor")
        self.assertEqual(infer_shape("keyboard"), "keyboard")
        self.assertEqual(infer_shape("potted plant"), "plant")
        self.assertEqual(infer_shape("banana"), "banana")
        self.assertEqual(infer_shape("mug"), "mug")
        self.assertEqual(infer_shape("mouse"), "mouse")
        self.assertEqual(infer_shape("vase"), "vase")
        self.assertEqual(infer_shape("water bottle"), "vase")
        self.assertEqual(infer_shape("drawer_box"), "drawer_box")
        self.assertEqual(infer_shape("storage_box"), "drawer_box")
        self.assertEqual(infer_shape("收纳盒"), "drawer_box")

        # 三层抽屉柜：整体高度不超限，顶面浅色 + 橙色抽屉面板/白色把手图集
        dres = build_object("drawer_box", {"width": 23.0, "depth": 10.2, "height": 13.0, "drawer_count": 3},
                            style={"color": (0.72, 0.32, 0.16)})
        self.assertGreaterEqual(dres["mesh"].num_faces, 300)
        vd = np.array(dres["mesh"].verts, dtype=np.float64)
        self.assertAlmostEqual(float(vd[:, 1].max()), 13.0, delta=0.05)
        self.assertAlmostEqual(float(vd[:, 0].max() - vd[:, 0].min()), 23.0, delta=0.05)
        # 抽屉面板/把手在 +Z 法向略微前凸，但不能超出桌面碰撞足迹太多
        self.assertGreater(float(vd[:, 2].max()), 5.1 + 0.2)
        self.assertLess(float(vd[:, 2].max()), 5.1 + 1.2)
        mon = build_object("monitor", {"width": 22.0, "depth": 21.0, "height": 34.0,
                                       "screen_aspect": 16.0 / 9.0})
        vm = np.array(mon["mesh"].verts, dtype=np.float64)
        self.assertGreater(float(vm[:, 0].max() - vm[:, 0].min()), 45.0)
        self.assertAlmostEqual(float(vm[:, 1].max()), 34.0, delta=0.05)
        # 底座/支架仍留在俯视足迹深度范围内（不因屏幕变宽而撑大碰撞足迹）
        self.assertLess(float(vm[:, 2].max() - vm[:, 2].min()), 21.5)
        # 显式 screen_width_cm 覆盖优先
        mon2 = build_object("monitor", {"width": 22.0, "depth": 21.0, "height": 34.0,
                                        "screen_width_cm": 60.0})
        vm2 = np.array(mon2["mesh"].verts, dtype=np.float64)
        self.assertAlmostEqual(float(vm2[:, 0].max() - vm2[:, 0].min()), 60.0, delta=0.3)

    def test_hardcover_book_and_smooth_tessellation(self):
        """精装书几何拆件（封面/书芯/圆脊）与曲面网格加密（边界更光滑）。"""
        import numpy as np
        from tabletop_pipeline.procedural import build_object
        from tabletop_pipeline.preview import _vertex_normals

        b = build_object("book", {"width": 21.0, "depth": 14.8, "height": 2.0})
        mesh = b["mesh"]
        v = np.array(mesh.verts, dtype=np.float64)
        self.assertGreaterEqual(mesh.num_faces, 120)  # 旧单盒体仅 44 面
        self.assertAlmostEqual(float(v[:, 0].max() - v[:, 0].min()), 21.0, delta=0.05)
        self.assertAlmostEqual(float(v[:, 2].max() - v[:, 2].min()), 14.8, delta=0.05)
        self.assertAlmostEqual(float(v[:, 1].max()), 2.0, delta=0.03)
        self.assertAlmostEqual(float(v[:, 1].min()), 0.0, delta=1e-3)
        self.assertIsNotNone(b["atlas"])
        # 圆弧书脊最外端到达 -depth/2 但不超出碰撞足迹
        self.assertAlmostEqual(float(v[:, 2].min()), -7.4, delta=0.05)

        # 曲面物体加密细分：香蕉 28×18、花瓶/内腔 Catmull-Rom+48 段、盆栽叶片 10×5-8×5、鼠标 48×16
        expectations = [
            ("banana", {"width": 18.0, "depth": 7.0, "height": 3.5}, 1800),
            ("vase", {"radius": 5.0, "height": 16.0}, 2000),
            ("plant", {"width": 22.0, "depth": 22.0, "height": 18.0}, 2500),
            ("mouse", {"width": 11.0, "depth": 6.2, "height": 3.5}, 1200),
        ]
        for shape, dims, min_faces in expectations:
            m = build_object(shape, dims)["mesh"]
            self.assertGreaterEqual(m.num_faces, min_faces, shape)
            vv = np.array(m.verts, dtype=np.float64)
            self.assertTrue(np.isfinite(vv).all(), shape)
        # 顶点法线归一化（平滑着色）
        V = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float64)
        F = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        N = _vertex_normals(V, F)
        self.assertTrue(np.allclose(np.linalg.norm(N, axis=1), 1.0, atol=1e-6))

    def test_mesh_silhouette_fit_curved_banana(self):
        """实际网格正交投影轮廓拟合：强弯曲双根香蕉的 yaw/尺寸恢复（TabletopGen 轮廓拟合思路）。"""
        from tabletop_pipeline.geometry import OrientedFootprint, local_to_world_xz
        from tabletop_pipeline.homography import oriented_rect_from_world_points
        from tabletop_pipeline.procedural import build_object
        from tabletop_pipeline.silhouette_fit import mesh_silhouette_contours, refine_mask_footprint

        mesh = build_object("banana", {"width": 19.0, "depth": 12.0, "height": 4.0,
                                       "banana_count": 2})["mesh"]
        contours = mesh_silhouette_contours(mesh, res=160)
        self.assertGreaterEqual(len(contours), 1)
        true_yaw, w, d, cx, cz = 38.0, 19.0, 12.0, 10.0, -5.0
        world_polys = []
        for lc in contours:
            lx = lc[:, 0] * w
            lz = lc[:, 1] * d
            world_polys.append(np.array([
                local_to_world_xz(cx, cz, true_yaw, float(x), float(z))
                for x, z in zip(lx, lz)
            ], dtype=np.float64))
        target = max(world_polys, key=lambda p: len(p))
        rcx, rcz, rw, rd, ryaw = oriented_rect_from_world_points(target)
        fp = OrientedFootprint(rcx, rcz, rw, rd, ryaw, source="mask")
        res = refine_mask_footprint(fp, target, "banana", mesh_contours=contours)
        self.assertIsNotNone(res)
        m = res.metrics
        self.assertEqual(m["template"], "mesh")
        self.assertTrue(m["applied"])
        self.assertGreater(m["iou_after"], 0.90)
        self.assertGreater(m["iou_after"], m["iou_before"] + 0.15)
        self.assertLessEqual(abs(m["yaw_after"] - true_yaw), 2.0)
        self.assertLess(abs(m["yaw_after"] - true_yaw), abs(m["yaw_before"] - true_yaw))

    def test_render_compare_recovers_textured_rotation(self):
        """俯视渲染-对比（TabletopGen estimate_rotation_single_obj 轻量版）恢复贴图物体 yaw。"""
        from tabletop_pipeline.pose_render_fit import (
            RenderObservation,
            fit_pose_render_compare,
            prepare_render_mesh,
            render_color_top,
        )

        # 4x4 顶面细分 + 四周侧壁的扁长方体，贴图左红右蓝+右上黄角（带朝向语义）
        verts, uvs, faces = [], [], []

        def add_vert(x, z, y, u, v):
            verts.append((x, y, z))
            uvs.append((u, v))
            return len(verts) - 1

        nx, nz = 4, 4
        for j in range(nz):
            for i in range(nx):
                x0, x1 = -0.5 + i / nx, -0.5 + (i + 1) / nx
                z0, z1 = -0.3 + j / nz * 0.6, -0.3 + (j + 1) / nz * 0.6
                u0, u1 = i / nx, (i + 1) / nx
                v0, v1 = j / nz, (j + 1) / nz
                a = add_vert(x0, z0, 0.12, u0, v0)
                b = add_vert(x1, z0, 0.12, u1, v0)
                c = add_vert(x1, z1, 0.12, u1, v1)
                d = add_vert(x0, z1, 0.12, u0, v1)
                faces.extend([(a, b, c), (a, c, d)])
        corners = [(-0.5, -0.3), (0.5, -0.3), (0.5, 0.3), (-0.5, 0.3)]
        for k in range(4):
            x0, z0 = corners[k]
            x1, z1 = corners[(k + 1) % 4]
            a = add_vert(x0, z0, 0.0, 0.0, 0.0)
            b = add_vert(x1, z1, 0.0, 0.0, 0.0)
            c = add_vert(x1, z1, 0.12, 0.0, 0.0)
            d = add_vert(x0, z0, 0.12, 0.0, 0.0)
            faces.extend([(a, b, c), (a, c, d)])
        tex = np.zeros((32, 32, 3), dtype=np.uint8)
        tex[:, :16] = (40, 40, 220)
        tex[:, 16:] = (220, 80, 40)
        tex[:12, 16:] = (30, 210, 240)
        mesh = prepare_render_mesh(np.array(verts), np.array(faces), np.array(uvs), tex)

        # 用同一正交俯视渲染器合成观测量（真值 yaw=37°，朝向与初始 200° 不同）
        scratch = RenderObservation(mask=np.full((180, 220), 255, dtype=np.uint8), color_bgr=None,
                                    ox=-5.0, oz=-4.0, px_per_cm=8.0)
        true_yaw, cx0, cz0, w0 = 37.0, 8.0, 1.0, 12.0
        obs_mask, obs_color = render_color_top(mesh, cx0, cz0, true_yaw, w0, scratch, flip_v=True)
        self.assertGreater(int((obs_mask > 0).sum()), 2000)
        obs = RenderObservation(mask=obs_mask.copy(), color_bgr=obs_color.copy(),
                                ox=scratch.ox, oz=scratch.oz, px_per_cm=scratch.px_per_cm)
        res = fit_pose_render_compare(mesh, obs, cx=8.5, cz=0.5, width=11.8, yaw_deg=200.0)
        m = res.metrics
        self.assertTrue(m["applied"])
        self.assertTrue(m["texture_used"])
        self.assertLessEqual(abs(res.yaw_deg - true_yaw), 2.5)
        self.assertGreater(m["iou_after"], m["iou_before"] + 0.05)
        self.assertGreater(m["score_after"], m["score_before"] + 0.1)
        self.assertLess(m["appearance_after"], 0.5)

    def test_auto_axis_alignment_external(self):
        """外部资产自动轴对齐（TabletopGen final_xy_alignment）：Z-up 薄资产自动转为 Y-up 并长边沿 X。"""
        import trimesh
        from tabletop_pipeline.asset_norm import auto_align_mesh_axes, normalize_asset

        # 8(x) x 4(y) x 2(z) 扁平盒（实际平躺、厚度在 Z 轴），目标尺寸 (10, 6, 3)
        box = trimesh.creation.box(extents=[8.0, 4.0, 2.0])
        V, info = auto_align_mesh_axes(np.asarray(box.vertices), (10.0, 6.0, 3.0))
        self.assertTrue(info["changed"])
        self.assertAlmostEqual(float(info["extents_after"][1]), 2.0, delta=1e-3)
        self.assertAlmostEqual(float(info["extents_after"][0]), 8.0, delta=1e-3)
        self.assertAlmostEqual(float(info["extents_after"][2]), 4.0, delta=1e-3)

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src = td / "book.obj"
            box.export(src)
            res = normalize_asset(src, td / "out", "book", target_long_cm=10.0,
                                  up_axis="AUTO", target_extents_cm=(10.0, 6.0, 3.0))
            aa = res["axis_alignment"]
            self.assertIsNotNone(aa)
            self.assertTrue(aa["changed"])
            # 长边缩放至 10cm：x=10, y=2.5, z=5
            self.assertAlmostEqual(res["size_cm"][0], 10.0, delta=0.05)
            self.assertAlmostEqual(res["size_cm"][1], 2.5, delta=0.05)
            self.assertAlmostEqual(res["size_cm"][2], 5.0, delta=0.05)

        # 无目标尺寸时的薄物体启发式：aspect=8 的薄板让最小轴朝上
        thin = trimesh.creation.box(extents=[8.0, 4.0, 1.0])
        _, info2 = auto_align_mesh_axes(np.asarray(thin.vertices), None)
        self.assertTrue(info2["thin_object"])
        self.assertAlmostEqual(float(info2["extents_after"][1]), 1.0, delta=1e-3)

    def test_soft_silhouette_fit_subpixel(self):
        """超采样软 IoU + Nelder-Mead 连续精修：恢复带小数的亚像素位姿与尺寸。"""
        from tabletop_pipeline.geometry import OrientedFootprint
        from tabletop_pipeline.homography import oriented_rect_from_world_points
        from tabletop_pipeline.procedural import build_object
        from tabletop_pipeline.silhouette_fit import (
            _world_polygon,
            mesh_silhouette_contours,
            refine_mask_footprint,
        )

        mesh = build_object("banana", {"width": 19.0, "depth": 12.0, "height": 4.0,
                                       "banana_count": 2})["mesh"]
        contours = mesh_silhouette_contours(mesh, res=160)
        self.assertGreaterEqual(len(contours), 1)
        self.assertGreaterEqual(sum(len(c) for c in contours), 30)
        true_yaw, w, d, cx, cz = 38.37, 19.2, 11.8, 10.13, -4.87
        world_polys = [_world_polygon(lc * np.array([w, d]), cx, cz, true_yaw)
                       for lc in contours]
        target = max(world_polys, key=len)
        rcx, rcz, rw, rd, ryaw = oriented_rect_from_world_points(target)
        fp = OrientedFootprint(rcx, rcz, rw, rd, ryaw, source="mask")
        res = refine_mask_footprint(fp, target, "banana", mesh_contours=contours)
        self.assertIsNotNone(res)
        m = res.metrics
        self.assertEqual(m["optimizer"], "coarse_cd+nelder_mead")
        self.assertTrue(m["applied"])
        self.assertGreater(m["iou_after"], 0.95)
        self.assertLessEqual(abs(m["yaw_after"] - true_yaw), 0.8)
        self.assertLessEqual(abs(m["center_after"][0] - cx), 0.3)
        self.assertLessEqual(abs(m["center_after"][1] - cz), 0.3)
        self.assertLessEqual(abs(m["width_after"] - w), 0.4)
        self.assertLessEqual(abs(m["depth_after"] - d), 0.4)

    def test_preview_pbr_material(self):
        """预览器读取 MTL 的 Ks/Ns 与贴图，在线性空间完成 PBR 着色渲染。"""
        import cv2
        from tabletop_pipeline.io_utils import imwrite_unicode
        from tabletop_pipeline.preview import _load_material, render_scene_preview

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            tex = np.zeros((8, 8, 3), dtype=np.uint8)
            tex[:, :] = (30, 120, 230)  # BGR 橙色
            imwrite_unicode(td / "quad_tex.png", tex)
            (td / "quad.mtl").write_text(
                "newmtl quad_mat\nKd 0.80 0.40 0.20\nKs 0.60 0.60 0.60\nNs 72\n"
                "map_Kd quad_tex.png\n", encoding="utf-8")
            (td / "quad.obj").write_text(
                "mtllib quad.mtl\no quad\nv -10 -8 0\nv 10 -8 0\nv 10 8 0\nv -10 8 0\n"
                "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl quad_mat\n"
                "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n", encoding="utf-8")
            meta = {
                "main_camera": {"position": [0, 0, 30], "target": [0, 0, 0],
                                "fov_y_degrees": 50.0},
                "groups": [{"filename": "quad.obj", "metadata": {"objects_info": {
                    "quad": {"center": [0, 0, 0], "rotation": [0, 0, 0, 1],
                             "scaling": [1, 1, 1]}}}}],
            }
            (td / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            kd, map_kd, ks, ns = _load_material(td, td / "quad.obj")
            self.assertIsNotNone(map_kd)
            self.assertAlmostEqual(float(kd[0]), 0.80, delta=1e-6)
            self.assertAlmostEqual(float(ks[0]), 0.60, delta=1e-6)
            self.assertAlmostEqual(float(ns), 72.0, delta=1e-6)
            out = td / "preview.png"
            self.assertTrue(render_scene_preview(td, out, width=64, height=48, supersample=1))
            self.assertTrue(out.exists())
            img = cv2.imread(str(out))
            self.assertEqual(img.shape[:2], (48, 64))
            # 中间像素应被橙色方块覆盖，背景为 242 灰
            self.assertLess(float(img[24, 32].mean()), 235.0)
            self.assertGreater(float(img[24, 32, 2]), float(img[24, 32, 0]))

    def test_preview_srgb_linear_aces(self):
        """线性光工作流：sRGB 往返一致，ACES 色调映射单调且肩部平滑压缩不溢出。"""
        from tabletop_pipeline.preview import _aces_tonemap, _linear_to_srgb, _srgb_to_linear

        srgb = np.array([0.0, 0.02, 0.25, 0.5, 0.75, 1.0])
        rt = _linear_to_srgb(_srgb_to_linear(srgb))
        self.assertTrue(np.allclose(rt, srgb, atol=1e-9))
        # 中间调 0.5 sRGB 解码后约 0.214 线性
        self.assertAlmostEqual(float(_srgb_to_linear(np.array(0.5))), 0.2140, delta=1e-3)
        xs = np.array([0.0, 0.05, 0.18, 0.5, 1.0, 4.0, 20.0])
        ys = _aces_tonemap(xs)
        self.assertTrue(np.all((ys >= 0.0) & (ys <= 1.0)))
        self.assertTrue(np.all(np.diff(ys) > 0.0))
        self.assertAlmostEqual(float(ys[0]), 0.0, delta=1e-9)
        # 高光肩部：x=1.0 处约 0.80（并未硬裁成 1），x=4.0 接近 1 但仍有层次
        self.assertGreater(float(ys[3]), 0.55)
        self.assertLess(float(ys[3]), 0.70)
        self.assertGreater(float(ys[4]), 0.75)
        self.assertLess(float(ys[4]), 0.90)
        self.assertGreater(float(ys[5]), 0.93)
        self.assertLess(float(ys[5]), 1.0)
        self.assertAlmostEqual(float(ys[6]), 1.0, delta=1e-9)

    def test_preview_cook_torrance_ggx(self):
        """Cook-Torrance 微表面项：粗糙度换算单调，GGX 高光峰值随粗糙度下降，掠射菲涅尔增强。"""
        from tabletop_pipeline.preview import _cook_torrance_specular, _phong_ns_to_ggx_roughness

        self.assertLess(_phong_ns_to_ggx_roughness(72.0), _phong_ns_to_ggx_roughness(12.0))
        self.assertGreaterEqual(_phong_ns_to_ggx_roughness(0.0), 0.08)
        self.assertLessEqual(_phong_ns_to_ggx_roughness(1e6), 0.95)
        f0 = np.array([0.2, 0.2, 0.2])
        one = np.ones(1)
        spec_smooth, _ = _cook_torrance_specular(one, one, one, one, 0.15, f0)
        spec_rough, _ = _cook_torrance_specular(one, one, one, one, 0.70, f0)
        self.assertGreater(float(spec_smooth.mean()), float(spec_rough.mean()) * 10.0)
        # 掠射 V·H -> 菲涅尔增大
        _, f_head = _cook_torrance_specular(one, one, one, one, 0.3, f0)
        _, f_graze = _cook_torrance_specular(one, one, one, np.zeros(1), 0.3, f0)
        self.assertGreater(float(f_graze.mean()), float(f_head.mean()))
        # 背光 N·L=0 时镜面项必须为 0
        spec_back, _ = _cook_torrance_specular(np.zeros(1), one, one, one, 0.3, f0)
        self.assertEqual(float(spec_back.mean()), 0.0)
        self.assertTrue(np.all(np.isfinite(spec_smooth)))

    def test_preview_shadow_map_pcf(self):
        """正交 Shadow Map + PCSS：遮挡物下方受影、远处受光，且带深度偏移。"""
        from tabletop_pipeline.preview import _build_shadow_map, _shadow_visibility

        ldir = np.array([0.30, 1.0, 0.55], dtype=np.float64)
        ldir /= np.linalg.norm(ldir)
        # 受影面 y=0（10×10 桌面），遮挡板 y=1（3×3 正方形，中心在原点）
        rec = np.array([
            [[-5, 0, -5], [5, 0, -5], [5, 0, 5]],
            [[-5, 0, -5], [5, 0, 5], [-5, 0, 5]],
        ], dtype=np.float64)
        occ = np.array([
            [[-1.5, 1, -1.5], [1.5, 1, -1.5], [1.5, 1, 1.5]],
            [[-1.5, 1, -1.5], [1.5, 1, 1.5], [-1.5, 1, 1.5]],
        ], dtype=np.float64)
        ctx = _build_shadow_map([rec, occ], ldir, size=256)
        self.assertIsNotNone(ctx)
        self.assertGreater(float(ctx["bias"]), 0.0)
        self.assertGreater(float(ctx["light_angle"]), 0.0)
        # 遮挡板中心沿光线投到 y=0 的投影点
        p_shadow = np.array([-ldir[0] / ldir[1], 0.0, -ldir[2] / ldir[1]])
        p_lit = np.array([3.5, 0.0, 3.5])
        vis = _shadow_visibility(np.stack([p_shadow, p_lit]), ctx)
        self.assertLess(float(vis[0]), 0.25)
        self.assertGreater(float(vis[1]), 0.9)
        # 空几何返回 None
        self.assertIsNone(_build_shadow_map([], ldir))

    def test_preview_pcss_contact_hardening(self):
        """PCSS 接触硬化：遮挡板离桌面越远，阴影边缘过渡越宽（更软）。"""
        from tabletop_pipeline.preview import _build_shadow_map, _shadow_visibility

        ldir = np.array([0.30, 1.0, 0.55], dtype=np.float64)
        ldir /= np.linalg.norm(ldir)
        rec = np.array([
            [[-6, 0, -6], [6, 0, -6], [6, 0, 6]],
            [[-6, 0, -6], [6, 0, 6], [-6, 0, 6]],
        ], dtype=np.float64)
        half = 1.2

        def edge_softness(h: float) -> float:
            occ = np.array([
                [[-half, h, -half], [half, h, -half], [half, h, half]],
                [[-half, h, -half], [half, h, half], [-half, h, half]],
            ], dtype=np.float64)
            ctx = _build_shadow_map([rec, occ], ldir, size=512)
            cx = -h * ldir[0] / ldir[1]
            cz = -h * ldir[2] / ldir[1]
            xs = cx + half + np.linspace(-0.35, 0.35, 71)
            pts = np.stack([xs, np.zeros_like(xs), np.full_like(xs, cz)], axis=1)
            vis = _shadow_visibility(pts, ctx)
            return float(np.mean((vis > 0.05) & (vis < 0.95)))

        soft_near = edge_softness(0.25)
        soft_far = edge_softness(2.0)
        self.assertGreater(soft_far, soft_near + 0.05)
        self.assertGreater(soft_far, 0.08)

    def test_preview_ssao_hemisphere_occlusion(self):
        """SSAO 半球遮蔽：平坦表面无自遮挡，前景遮挡面显著提高遮蔽率。"""
        from tabletop_pipeline.preview import _compute_ssao_occupancy

        H = W = 32
        g_cam = np.zeros((H, W, 3), dtype=np.float32)
        g_cam[..., 2] = -5.0  # 相机朝 -Z，表面在 5 单位远处
        g_nrm = np.zeros((H, W, 3), dtype=np.float32)
        g_nrm[..., 2] = 1.0  # 朝向相机
        valid = np.ones((H, W), dtype=bool)
        zbuf_flat = np.full((H, W), -5.0, dtype=np.float32)
        occ_flat = _compute_ssao_occupancy(g_cam, g_nrm, zbuf_flat, valid,
                                           80.0, 80.0, W, H, radius=0.30)
        zbuf_front = np.full((H, W), -4.5, dtype=np.float32)
        occ_front = _compute_ssao_occupancy(g_cam, g_nrm, zbuf_front, valid,
                                            80.0, 80.0, W, H, radius=0.30)
        self.assertLess(float(occ_flat.mean()), 0.08)
        self.assertGreater(float(occ_front.mean()), 0.5)
        self.assertTrue(np.all((occ_front >= 0.0) & (occ_front <= 1.0)))

    def test_preview_texture_bump_gradients(self):
        """贴图亮度高度场梯度：竖直阶跃只产生 u 方向梯度，平坦贴图梯度为零。"""
        from tabletop_pipeline.preview import _texture_bump_gradients

        tex = np.zeros((32, 32, 3), dtype=np.uint8)
        tex[:, :16] = 240
        tex[:, 16:] = 20
        gu, gv = _texture_bump_gradients(tex)
        self.assertEqual(gu.shape, (32, 32))
        self.assertGreater(float(np.abs(gu).max()), 0.5)
        self.assertLess(float(np.abs(gv).max()), 0.05)
        flat = np.full((16, 16, 3), 128, dtype=np.uint8)
        gu_f, gv_f = _texture_bump_gradients(flat)
        self.assertTrue(np.allclose(gu_f, 0.0))
        self.assertTrue(np.allclose(gv_f, 0.0))
        # 平滑贴图上的孤立噪点不应被归一化成强烈凹凸
        sparse = np.full((64, 64, 3), 128, dtype=np.uint8)
        sparse[30:32, 30:32] = 250
        gu_s, gv_s = _texture_bump_gradients(sparse)
        self.assertLess(float(np.abs(gu_s).max()), 0.1)
        self.assertLess(float(np.abs(gv_s).max()), 0.1)

    def test_preview_fresnel_environment_spec(self):
        """Schlick Fresnel 环境高光：掠射角反射强于正入射，朝上反射亮于朝下。"""
        from tabletop_pipeline.preview import _fresnel_environment_spec

        ks = np.array([0.15, 0.15, 0.15])
        v_cam = np.array([[0.0, 0.0, 1.0]])
        head = np.array([[0.0, 0.0, 1.0]])
        grazing = np.array([[0.6, 0.8, 0.0]])
        e_head = _fresnel_environment_spec(head, v_cam, ks, 64.0)
        e_grazing = _fresnel_environment_spec(grazing, v_cam, ks, 64.0)
        self.assertGreater(float(e_grazing.mean()), 2.0 * float(e_head.mean()))
        # 法线与视线正交时反射方向分别朝上(+Y)与朝下(-Y)
        up_v = np.array([[0.0, -1.0, 0.0]])
        down_v = np.array([[0.0, 1.0, 0.0]])
        n = np.array([[0.0, 0.0, 1.0]])
        e_up = _fresnel_environment_spec(n, up_v, ks, 64.0)
        e_down = _fresnel_environment_spec(n, down_v, ks, 64.0)
        self.assertGreater(float(e_up.mean()), float(e_down.mean()))
        self.assertTrue(np.all(e_up >= 0.0))
        self.assertTrue(np.all(np.isfinite(e_grazing)))

    def test_metrology_partial_corners_and_parallelogram(self):
        """部分角点解析与仿射平行四边形补角。"""
        from tabletop_pipeline.metrology import (
            complete_rectangle_corner,
            parse_partial_rect_corners,
            parallelogram_fourth_corner,
        )

        corners = np.array([[100.0, 120.0], [500.0, 140.0], [480.0, 380.0], [80.0, 360.0]])
        # 4 项含 None
        p = parse_partial_rect_corners([corners[0].tolist(), None, corners[2].tolist(), corners[3].tolist()])
        self.assertEqual(p["missing_index"], 1)
        self.assertEqual(p["observed_indices"], [0, 2, 3])
        self.assertFalse(p["is_complete"])
        # 3 点 + 显式 missing_index
        p2 = parse_partial_rect_corners([corners[0].tolist(), corners[1].tolist(), corners[2].tolist()],
                                        missing_index=3)
        self.assertEqual(p2["missing_index"], 3)
        self.assertTrue(np.allclose(p2["points_px"][3], np.nan, equal_nan=True))
        # 3 点未指定 missing_index 应报错
        with self.assertRaises(ValueError):
            parse_partial_rect_corners(corners[:3].tolist())
        # 无内参时使用平行四边形补角：P0+P2 = P1+P3
        res = complete_rectangle_corner([None, corners[1].tolist(), corners[2].tolist(), corners[3].tolist()],
                                        [120.0, 60.0, 3.0], K=None)
        self.assertEqual(res["method"], "parallelogram_no_intrinsics")
        para = corners[1] + corners[3] - corners[2]
        self.assertTrue(np.allclose(res["corners_px"][0], para, atol=1e-6))
        self.assertTrue(np.allclose(parallelogram_fourth_corner(corners, 0), para))

    def test_metrology_complete_fourth_corner_p3p(self):
        """矩形桌面 3 可见角 + 内参 -> P3P 恢复第 4 角，并保持正确相机侧。"""
        import cv2
        from tabletop_pipeline.homography import table_world_corners_cm
        from tabletop_pipeline.metrology import complete_rectangle_corner

        table_cm = [120.0, 60.0, 3.0]
        xz = table_world_corners_cm(table_cm)
        world = np.column_stack([xz[:, 0], np.zeros(4), xz[:, 1]])
        W, H = 1600, 1200
        K = np.array([[1200.0, 0.0, 800.0], [0.0, 1200.0, 600.0], [0.0, 0.0, 1.0]])
        # 类似 view1 的前上方斜拍位姿（世界 -> 相机）
        C = np.array([60.0, 80.0, 120.0])
        f = -C / np.linalg.norm(C)
        r = np.cross(f, np.array([0.0, 1.0, 0.0])); r /= np.linalg.norm(r)
        up = np.cross(r, f)
        R = np.stack([r, -up, f], axis=0)
        rvec, _ = cv2.Rodrigues(R)
        tvec = (-R @ C).reshape(3, 1)
        proj, _ = cv2.projectPoints(world, rvec, tvec, K, None)
        proj = proj.reshape(4, 2)
        for miss in range(4):
            raw = [None if i == miss else proj[i].tolist() for i in range(4)]
            res = complete_rectangle_corner(raw, table_cm, K=K, image_size=(W, H), prefer="oblique")
            self.assertTrue(res["completed"])
            self.assertTrue(res["method"].startswith("p3p_"), res)
            got = np.asarray(res["corners_px"][miss])
            self.assertLess(float(np.linalg.norm(got - proj[miss])), 1.5)
        # 俯拍模式：光轴垂直向下 + 较小横向偏移
        C_top = np.array([4.0, 180.0, 6.0])
        f = -C_top / np.linalg.norm(C_top)
        r = np.cross(f, np.array([0.0, 1.0, 0.0])); r /= np.linalg.norm(r)
        up = np.cross(r, f)
        R_top = np.stack([r, -up, f], axis=0)
        rv_t, _ = cv2.Rodrigues(R_top)
        tv_t = (-R_top @ C_top).reshape(3, 1)
        proj_top, _ = cv2.projectPoints(world, rv_t, tv_t, K, None)
        proj_top = proj_top.reshape(4, 2)
        raw_top = [proj_top[0].tolist(), None, proj_top[2].tolist(), proj_top[3].tolist()]
        res_top = complete_rectangle_corner(raw_top, table_cm, K=K, image_size=(W, H), prefer="top")
        self.assertTrue(res_top["completed"])
        self.assertTrue(res_top["method"].startswith("p3p_"), res_top)
        self.assertLess(float(np.linalg.norm(np.asarray(res_top["corners_px"][1]) - proj_top[1])), 1.5)

    def test_metrology_single_view_height_and_footprint(self):
        """已知桌面尺度 + view1 位姿：由底部/顶部像素恢复高度，由底面轮廓恢复足迹尺寸。"""
        import cv2
        from tabletop_pipeline.metrology import (
            footprint_from_view1_polygon,
            height_from_base_and_top_pixels,
            measure_view1_objects,
            table_homography_from_pose,
        )
        from tabletop_pipeline.homography import apply_homography

        W, H = 1600, 1200
        K = np.array([[1200.0, 0.0, 800.0], [0.0, 1200.0, 600.0], [0.0, 0.0, 1.0]])
        C = np.array([30.0, 85.0, 130.0])
        f = -C / np.linalg.norm(C)
        r = np.cross(f, np.array([0.0, 1.0, 0.0])); r /= np.linalg.norm(r)
        up = np.cross(r, f)
        R = np.stack([r, -up, f], axis=0)
        rvec, _ = cv2.Rodrigues(R)
        tvec = (-R @ C).reshape(3, 1)
        pose = {"K": K, "R_world_to_cam": R, "rvec": rvec.reshape(3), "tvec": tvec.reshape(3)}

        def proj(pts):
            out, _ = cv2.projectPoints(np.asarray(pts, dtype=np.float64), rvec, tvec, K, None)
            return out.reshape(-1, 2)

        # 高度：世界 (20,0,10) 处高 12cm 的竖直物体
        base_xyz = np.array([20.0, 0.0, 10.0])
        top_xyz = np.array([20.0, 12.0, 10.0])
        bpx = proj(base_xyz.reshape(1, 3))[0]
        tpx = proj(top_xyz.reshape(1, 3))[0]
        hres = height_from_base_and_top_pixels(bpx, tpx, pose)
        self.assertTrue(hres["ok"], hres)
        self.assertAlmostEqual(float(hres["height_cm"]), 12.0, places=3)
        self.assertLess(float(hres["reprojection_error_px"]), 1e-3)

        # 足迹：桌面平面上的 20×10 cm 矩形（中心 (10,5)）
        rect_xz = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]])
        poly_px = proj(np.column_stack([rect_xz[:, 0], np.zeros(4), rect_xz[:, 1]]))
        fres = footprint_from_view1_polygon(poly_px, pose)
        self.assertAlmostEqual(float(fres["width_cm"]), 20.0, places=2)
        self.assertAlmostEqual(float(fres["depth_cm"]), 10.0, places=2)
        self.assertAlmostEqual(float(fres["cx"]), 10.0, places=2)
        self.assertAlmostEqual(float(fres["cz"]), 5.0, places=2)

        # H_img_to_world 与观测角点一致
        H_iw = table_homography_from_pose(pose)
        world_corners_xz = np.array([[-60.0, -30.0], [60.0, -30.0], [60.0, 30.0], [-60.0, 30.0]])
        img_corners = apply_homography(np.linalg.inv(H_iw), world_corners_xz)
        world_back = apply_homography(H_iw, img_corners)
        self.assertTrue(np.allclose(world_back, world_corners_xz, atol=1e-6))

        # 度量汇总接口
        ann = {
            "view1_object_metrics": [{
                "id": "book1", "base_px": bpx.tolist(), "top_px": tpx.tolist(),
                "base_polygon_px": poly_px.tolist(),
            }]
        }
        meas = measure_view1_objects(ann, pose)
        self.assertIn("book1", meas["heights"])
        self.assertTrue(meas["heights"]["book1"]["ok"])
        self.assertIn("book1", meas["footprints"])
        self.assertAlmostEqual(float(meas["footprints"]["book1"]["width_cm"]), 20.0, places=2)

        # 布局集成：无俯拍检测/补标且规格未给高度时，由 view1 度量提供尺寸与高度
        from tabletop_pipeline.layout import solve_layout
        spec = {
            "scene": "t", "table_cm": [120.0, 60.0, 3.0],
            "objects": [{"id": "book1", "label": "book", "source": "procedural", "shape": "book"}],
        }
        layout = solve_layout(spec, [], {}, np.eye(3), input_root=".",
                              view1_metrology={"heights": meas["heights"], "footprints": meas["footprints"]})
        ent = layout["objects"][0]
        self.assertAlmostEqual(float(ent["height_cm"]), 12.0, places=2)
        self.assertEqual(ent["height_source"], "view1_metrology")
        self.assertAlmostEqual(float(ent["width_cm"]), 20.0, places=2)
        self.assertAlmostEqual(float(ent["depth_cm"]), 10.0, places=2)
        self.assertEqual(ent["footprint_source"], "view1_base_polygon")


class TestCircleTable(unittest.TestCase):
    def _project_circle(self, K, C, T, diameter=120.0, n=64):
        from tabletop_pipeline.circle_table import look_rotation_world_to_cam, table_circle_boundary_world
        R_wc = look_rotation_world_to_cam(np.asarray(C, float), np.asarray(T, float))
        t = -R_wc @ np.asarray(C, float)
        xz = table_circle_boundary_world(diameter, n)
        P = np.column_stack([xz[:, 0], np.zeros(len(xz)), xz[:, 1]])
        cam = (R_wc @ P.T).T + t
        uv = np.column_stack([K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2],
                              K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]])
        return uv, R_wc, t

    def test_circle_ellipse_fit_pose_and_homography(self):
        from tabletop_pipeline.circle_table import (
            ellipse_signed_distance, homography_ellipse_to_table,
            parse_ellipse_annotation, solve_circle_pose_from_ellipse,
        )
        from tabletop_pipeline.metrology import table_homography_from_pose
        K = np.array([[1250.0, 0.0, 800.0], [0.0, 1250.0, 600.0], [0.0, 0.0, 1.0]])
        size = (1600, 1200)
        C = np.array([20.0, 90.0, 130.0])
        T = np.array([20.0, 0.0, 0.0])
        uv, R_wc, t = self._project_circle(K, C, T)
        ell = parse_ellipse_annotation({"points": uv.tolist()}, size)
        self.assertEqual(len(ell["semi_axes_px"]), 2)
        self.assertLess(float(np.abs(ellipse_signed_distance(uv, ell)).max()), 0.05)

        pose = solve_circle_pose_from_ellipse(ell, [120.0, 120.0, 3.0], K, size, prefer="oblique")
        self.assertTrue(pose["valid"], pose.get("reason"))
        self.assertEqual(pose["calibration_type"], "circle_ellipse_roll0")
        self.assertLess(float(pose["reprojection_mean_px"]), 0.1)
        C_rec = np.asarray(pose["camera_center_cm"], dtype=float)
        self.assertLess(float(np.linalg.norm(C_rec - C)), 0.25)

        # 位姿单应将圆周映射回半径 60cm，且圆内一点也保持透视正确
        H_pose = table_homography_from_pose(pose)
        import cv2
        back = cv2.perspectiveTransform(uv.reshape(-1, 1, 2), H_pose).reshape(-1, 2)
        radii = np.hypot(back[:, 0], back[:, 1])
        self.assertLess(float(np.abs(radii - 60.0).max()), 0.05)
        interior = np.array([25.0, 0.0, 15.0])
        cam = R_wc @ interior + t
        p_uv = np.array([K[0, 0] * cam[0] / cam[2] + K[0, 2],
                         K[1, 1] * cam[1] / cam[2] + K[1, 2]])
        b_pose = cv2.perspectiveTransform(p_uv.reshape(-1, 1, 2), H_pose).reshape(2)
        self.assertLess(float(np.abs(b_pose - np.array([25.0, 15.0])).max()), 0.05)

        # 仿射椭圆归一化只保证圆周正确，内部点有透视误差（说明需要位姿单应）
        H_aff = homography_ellipse_to_table(ell, [120.0, 120.0, 3.0])
        b_aff = cv2.perspectiveTransform(p_uv.reshape(-1, 1, 2), H_aff).reshape(2)
        aff_err = float(np.abs(b_aff - np.array([25.0, 15.0])).max())
        pose_err = float(np.abs(b_pose - np.array([25.0, 15.0])).max())
        self.assertGreater(aff_err, 0.3)
        self.assertLess(pose_err, aff_err)

        # 方位角规范：绕桌心旋转 30° 后边界重投影仍一致
        pose_az = solve_circle_pose_from_ellipse(ell, [120.0, 120.0, 3.0], K, size,
                                                 prefer="oblique", azimuth_deg=30.0)
        self.assertTrue(pose_az["valid"])
        self.assertLess(float(pose_az["reprojection_mean_px"]), 0.1)
        ang = math.radians(30.0)
        C_rot = np.array([math.cos(ang) * C[0] + math.sin(ang) * C[2], C[1],
                          -math.sin(ang) * C[0] + math.cos(ang) * C[2]])
        self.assertLess(float(np.linalg.norm(np.asarray(pose_az["camera_center_cm"]) - C_rot)), 0.25)

    def test_circle_top_pose_rectifies_perspective(self):
        from tabletop_pipeline.circle_table import parse_ellipse_annotation, solve_circle_pose_from_ellipse
        from tabletop_pipeline.metrology import table_homography_from_pose
        K = np.array([[1250.0, 0.0, 800.0], [0.0, 1250.0, 600.0], [0.0, 0.0, 1.0]])
        size = (1600, 1200)
        # 略倾斜俯拍：透视会让圆桌内部点偏离仿射近似
        C = np.array([10.0, 165.0, 32.0])
        T = np.array([10.0, 0.0, 0.0])
        uv, R_wc, t = self._project_circle(K, C, T, n=80)
        ell = parse_ellipse_annotation({"points": uv.tolist()}, size)
        pose = solve_circle_pose_from_ellipse(ell, [120.0, 120.0, 3.0], K, size, prefer="top")
        self.assertTrue(pose["valid"], pose.get("reason"))
        self.assertLess(float(pose["reprojection_mean_px"]), 0.05)
        H = table_homography_from_pose(pose)
        import cv2
        interior = np.array([-22.0, 0.0, 18.0])
        cam = R_wc @ interior + t
        p_uv = np.array([K[0, 0] * cam[0] / cam[2] + K[0, 2],
                         K[1, 1] * cam[1] / cam[2] + K[1, 2]])
        back = cv2.perspectiveTransform(p_uv.reshape(-1, 1, 2), H).reshape(2)
        self.assertLess(float(np.abs(back - interior[[0, 2]]).max()), 0.05)

    def test_circle_layout_texture_mask_and_round_desk_mesh(self):
        from tabletop_pipeline.circle_table import resolve_table_geometry
        from tabletop_pipeline.geometry import footprint_inside_circle
        from tabletop_pipeline.layout import solve_layout
        from tabletop_pipeline.procedural import build_object
        from tabletop_pipeline.textures import _table_disk_mask, synthesize_clean_tabletop

        tg = resolve_table_geometry({"table_shape": "circle", "table_cm": [130, 130, 3]})
        self.assertEqual(tg["table_shape"], "circle")
        self.assertEqual(tg["table_diameter_cm"], 130.0)
        self.assertEqual(tg["table_cm"], [130.0, 130.0, 3.0])
        tg2 = resolve_table_geometry({"table_shape": "circle", "table_cm": [130, 90, 3]})
        self.assertEqual(tg2["table_cm"], [130.0, 130.0, 3.0])
        self.assertTrue(tg2["warnings"])

        # 布局：圆形桌面边界按 4 角是否都在圆内夹取，不能使用矩形角落
        W = D = 100.0
        s = 8.0
        H = np.array([[1.0 / s, 0.0, -W / 2.0], [0.0, 1.0 / s, -D / 2.0], [0.0, 0.0, 1.0]])
        # 物体 10x10 放在 (46,0)，最大角 (51,5) 半径 51.2 > R-margin 49.6
        bbox = [(46 - 5 + W / 2) * s, (0 - 5 + D / 2) * s,
                (46 + 5 + W / 2) * s, (0 + 5 + D / 2) * s]
        spec = {
            "scene": "t", "table_shape": "circle", "table_cm": [100.0, 100.0, 3.0],
            "objects": [{"id": "box1", "label": "box", "source": "procedural", "shape": "box",
                         "height_cm": 8.0}],
        }
        ann = {"manual_boxes": [{"id": "box1", "label": "box", "bbox": bbox, "yaw_deg": 0.0}]}
        layout = solve_layout(spec, [], ann, H, input_root=".", spec_dir=".", max_iters=20)
        self.assertEqual(layout["table_shape"], "circle")
        self.assertEqual(layout["table_cm"], [100.0, 100.0, 3.0])
        ent = layout["objects"][0]
        cx, cz = ent["center_xz_cm"]
        self.assertLess(cx, 46.0)
        self.assertTrue(footprint_inside_circle(
            cx, cz, ent["collision_width_cm"], ent["collision_depth_cm"], ent["yaw_deg"],
            100.0, 0.35))
        # 圆形桌面边界警告不出现（物体可放入）
        self.assertEqual(layout["collisions_remaining"], [])

        # 圆形桌面的纹理清理：圆外白底不进入颜色补充与干净木纹样本
        rect_bgr = np.full((400, 400, 3), (150, 170, 200), dtype=np.uint8)
        rect_bgr[170:230, 170:230] = (30, 30, 40)  # 中央深色物体
        disk = _table_disk_mask(layout, [100.0, 100.0, 3.0], 400, 400, 4.0)
        self.assertIsNotNone(disk)
        self.assertFalse(bool(disk[0, 0]))
        self.assertTrue(bool(disk[200, 200]))
        cleaned, mask, info = synthesize_clean_tabletop(
            rect_bgr, layout, ann, [], H, [100.0, 100.0, 3.0], 4.0)
        self.assertEqual(info.get("table_shape"), "circle")
        self.assertFalse(bool((mask[~disk] > 0).any()))
        self.assertEqual(cleaned.shape, rect_bgr.shape)

        # 圆形程序化桌体：圆盘桌面 + 中柱底座 / 四腿两种结构、包围盒与 UV
        top_tex = np.full((256, 256, 3), 128, dtype=np.uint8)
        for leg_style in ("pedestal", "legs"):
            res = build_object(
                "desk",
                {"width": 120.0, "depth": 120.0, "thickness": 3.0, "height": 75.0,
                 "table_shape": "circle"},
                textures={"top": top_tex},
                style={"table_shape": "circle", "leg_style": leg_style},
                label="desk",
            )
            mesh = res["mesh"]
            verts = np.asarray(mesh.verts, dtype=float)
            self.assertGreater(mesh.num_faces, 400)
            self.assertAlmostEqual(float(verts[:, 1].max()), 0.0, places=5)
            self.assertAlmostEqual(float(verts[:, 1].min()), -75.0, places=5)
            radii = np.hypot(verts[:, 0], verts[:, 2])
            self.assertLessEqual(float(radii.max()), 60.01)
            # 不存在矩形桌角（|x|≈60 且 |z|≈60）顶点
            self.assertFalse(bool(np.any((np.abs(verts[:, 0]) > 55) & (np.abs(verts[:, 2]) > 55))))
            self.assertEqual(res["atlas"].ndim, 3)

    def test_round_desk_chrome_square_legs_near_rim(self):
        """圆桌 legs 样式：四根方形金属管腿贴近桌沿、方位角可控且不越出桌沿。"""
        from tabletop_pipeline.procedural import build_object, make_brushed_metal_texture

        top_tex = np.full((64, 64, 3), 160, dtype=np.uint8)
        D, H, T = 80.0, 75.0, 3.0
        res = build_object(
            "desk",
            {"width": D, "depth": D, "thickness": T, "height": H, "table_shape": "circle"},
            textures={"top": top_tex},
            style={"table_shape": "circle", "leg_style": "legs", "leg_size_cm": 3.0,
                   "leg_ring_frac": 0.96, "leg_azimuth_deg": 45.0},
            label="desk",
        )
        verts = np.asarray(res["mesh"].verts, dtype=float)
        radii = np.hypot(verts[:, 0], verts[:, 2])
        self.assertLessEqual(float(radii.max()), D / 2.0 + 1e-6)
        self.assertAlmostEqual(float(verts[:, 1].min()), -H, places=5)
        foot = verts[np.abs(verts[:, 1] + H) < 1e-6]
        ang = np.degrees(np.arctan2(foot[:, 2], foot[:, 0]))
        for target in (45.0, 135.0, 225.0, 315.0):
            delta = (ang - target + 180.0) % 360.0 - 180.0
            self.assertGreaterEqual(int(np.sum(np.abs(delta) < 10.0)), 8)
        # 金属贴图具有明显明暗反射条带，而非单一纯色
        metal = make_brushed_metal_texture()
        self.assertGreater(float(metal.std()), 0.05)
        self.assertEqual(res["atlas"].shape[1], 1024 + 384)

        # 轻微外撇 + 切向偏转：脚端仍不越出桌沿，高度仍落到地面
        res2 = build_object(
            "desk",
            {"width": D, "depth": D, "thickness": T, "height": H, "table_shape": "circle"},
            textures={"top": top_tex},
            style={"table_shape": "circle", "leg_style": "legs", "leg_size_cm": 3.0,
                   "leg_ring_frac": 0.88, "leg_foot_ring_frac": 0.96,
                   "leg_azimuth_deg": 45.0, "leg_foot_azimuth_offset_deg": 6.0},
            label="desk",
        )
        verts2 = np.asarray(res2["mesh"].verts, dtype=float)
        self.assertLessEqual(float(np.hypot(verts2[:, 0], verts2[:, 2]).max()), D / 2.0 + 1e-6)
        self.assertAlmostEqual(float(verts2[:, 1].min()), -H, places=5)


class TestRobustGeometryImprovements(unittest.TestCase):
    def test_rounded_rect_table_region_mask(self):
        from tabletop_pipeline.textures import _table_disk_mask

        layout = {"table_shape": "rect", "table_corner_radius_cm": 10.0}
        mask = _table_disk_mask(layout, [120.0, 60.0, 3.0], 240, 480, 4.0)
        self.assertIsNotNone(mask)
        self.assertTrue(bool(mask[120, 240]))          # 桌面中心
        self.assertTrue(bool(mask[120, 40]))           # 上边中点
        self.assertFalse(bool(mask[0, 0]))             # 圆角外左上角
        self.assertFalse(bool(mask[0, 479]))           # 圆角外右上角

    def test_rounded_rect_geometry_clamp_and_layout(self):
        from tabletop_pipeline.circle_table import resolve_table_geometry
        from tabletop_pipeline.geometry import (
            clamp_inside_rounded_table,
            footprint_inside_rounded_table,
            rounded_rect_sdf,
        )
        from tabletop_pipeline.layout import solve_layout

        # SDF：外正内负，圆角处比尖角更早越界
        self.assertLess(rounded_rect_sdf(49.0, 0.0, 50.0, 30.0, 10.0), 0.0)
        self.assertGreater(rounded_rect_sdf(49.0, 29.0, 50.0, 30.0, 10.0), 0.0)
        # 放在圆角外侧的物体应被投影回圆角桌面内
        x, z, dx, dz = clamp_inside_rounded_table(
            45.0, 25.0, 10.0, 10.0, 0.0, 100.0, 60.0, 12.0, margin=0.4)
        self.assertLess(dx, 0.0)
        self.assertLess(dz, 0.0)
        self.assertTrue(footprint_inside_rounded_table(
            x, z, 10.0, 10.0, 0.0, 100.0, 60.0, 12.0, margin=0.4))

        tg = resolve_table_geometry({"table_cm": [120, 60, 3], "table_corner_radius_cm": 100.0})
        self.assertAlmostEqual(tg["table_corner_radius_cm"], 0.42 * 60.0, places=5)
        self.assertTrue(tg["warnings"])

        s = 8.0
        W, D = 100.0, 60.0
        H = np.array([[1.0 / s, 0.0, -W / 2.0], [0.0, 1.0 / s, -D / 2.0], [0.0, 0.0, 1.0]])
        bbox = [(45.0 - 5.0 + W / 2.0) * s, (25.0 - 5.0 + D / 2.0) * s,
                (45.0 + 5.0 + W / 2.0) * s, (25.0 + 5.0 + D / 2.0) * s]
        spec = {
            "scene": "t", "table_cm": [100.0, 60.0, 3.0],
            "table_corner_radius_cm": 12.0,
            "objects": [{"id": "box1", "label": "box", "source": "procedural", "shape": "box",
                         "height_cm": 8.0}],
        }
        ann = {"manual_boxes": [{"id": "box1", "label": "box", "bbox": bbox, "yaw_deg": 0.0}]}
        layout = solve_layout(spec, [], ann, H, input_root=".", spec_dir=".", max_iters=20)
        self.assertAlmostEqual(layout["table_corner_radius_cm"], 12.0, places=5)
        ent = layout["objects"][0]
        cx, cz = ent["center_xz_cm"]
        self.assertLess(cx, 45.0)
        self.assertLess(cz, 25.0)
        self.assertTrue(footprint_inside_rounded_table(
            cx, cz, ent["collision_width_cm"], ent["collision_depth_cm"], ent["yaw_deg"],
            100.0, 60.0, 12.0, margin=0.35))
        self.assertEqual(layout["collisions_remaining"], [])

    def test_rounded_rect_desk_mesh(self):
        from tabletop_pipeline.procedural import build_object

        top_tex = np.full((256, 256, 3), 128, dtype=np.uint8)
        res = build_object(
            "desk",
            {"width": 120.0, "depth": 60.0, "thickness": 3.0, "height": 75.0,
             "table_shape": "rect", "corner_radius": 8.0},
            textures={"top": top_tex}, style={}, label="desk")
        mesh = res["mesh"]
        verts = np.asarray(mesh.verts, dtype=float)
        self.assertAlmostEqual(float(verts[:, 1].max()), 0.0, places=5)
        self.assertAlmostEqual(float(verts[:, 1].min()), -75.0, places=5)
        self.assertLessEqual(float(np.abs(verts[:, 0]).max()), 60.001)
        self.assertLessEqual(float(np.abs(verts[:, 2]).max()), 30.001)
        # 圆角桌板不存在同时接近 (60, 30) 的尖角顶点
        self.assertFalse(bool(np.any((np.abs(verts[:, 0]) > 59.0) & (np.abs(verts[:, 2]) > 29.0))))
        self.assertGreater(mesh.num_faces, 150)

    def test_robust_ellipse_with_outlier(self):
        from tabletop_pipeline.circle_table import ellipse_boundary_points, parse_ellipse_annotation

        ell = {"center_px": [300.0, 200.0], "semi_axes_px": [180.0, 90.0], "angle_deg": 20.0}
        pts = ellipse_boundary_points(ell, 24)
        pts[7] = [700.0, 520.0]  # 一个明显离群点
        fit = parse_ellipse_annotation({"points": pts.tolist()})
        self.assertTrue(np.allclose(fit["center_px"], [300.0, 200.0], atol=1.0))
        self.assertTrue(np.allclose(fit["semi_axes_px"], [180.0, 90.0], atol=1.5))
        self.assertAlmostEqual(fit["angle_deg"], 20.0, delta=0.5)
        stats = fit.get("fit_stats") or {}
        self.assertEqual(stats.get("outlier_indices"), [7])
        self.assertEqual(stats.get("inliers"), 23)

    def test_corner_refine_rounded_and_occluded(self):
        import cv2
        from tabletop_pipeline.corner_refine import refine_quad_corners_from_edges

        truth = np.array([[170.0, 120.0], [1030.0, 120.0], [1030.0, 680.0], [170.0, 680.0]])
        mask = np.zeros((800, 1200), dtype=np.uint8)
        cv2.rectangle(mask, (170, 120), (1030, 680), 255, -1)
        r = 55
        for x0, y0, cx, cy in [(170, 120, 225, 175), (975, 120, 975, 175),
                               (975, 625, 975, 625), (170, 625, 225, 625)]:
            cv2.rectangle(mask, (x0, y0), (x0 + r - 1, y0 + r - 1), 0, -1)
            cv2.circle(mask, (cx, cy), r, 255, -1)
        img = np.full((800, 1200, 3), 120, dtype=np.uint8)
        img[mask > 0] = (225, 225, 225)
        img = cv2.GaussianBlur(img, (0, 0), 1.2)
        d = r * (1.0 - 1.0 / math.sqrt(2.0))
        rough = truth + np.array([[d, d], [-d, d], [-d, -d], [d, -d]])
        ref = refine_quad_corners_from_edges(img, rough)
        self.assertTrue(ref["applied"])
        err = np.linalg.norm(np.asarray(ref["corners_px"], float) - truth, axis=1)
        self.assertLess(float(err.max()), 1.5)
        # 左上角局部遮挡时，其他三条边仍应稳定恢复虚拟尖角
        img2 = img.copy()
        img2[80:220, 120:260] = (20, 20, 20)
        ref2 = refine_quad_corners_from_edges(img2, rough)
        err2 = np.linalg.norm(np.asarray(ref2["corners_px"], float) - truth, axis=1)
        self.assertLess(float(err2.max()), 1.5)


class TestCollisionVolumes(unittest.TestCase):
    """形状感知凸碰撞体：圆盘 / 凸包多边形 / 矩形 OBB 的 MTD、边界内缩与布局集成。"""

    def _base_spec(self, objects):
        return {
            "scene": "unit",
            "table_cm": [120.0, 60.0, 3.0],
            "table_height_cm": 75.0,
            "objects": objects,
        }

    def _identity_corners_H(self):
        W, D = 120.0, 60.0
        s = 8.0
        img_corners = np.array([[0, 0], [W * s, 0], [W * s, D * s], [0, D * s]], dtype=np.float64)
        return homography_image_to_table(img_corners, [W, D, 3.0])

    def _world_bbox_px(self, cx, cz, w, d, yaw):
        W, D, s = 120.0, 60.0, 8.0
        pts = footprint_corners_world(cx, cz, w, d, yaw)
        px = np.column_stack([(pts[:, 0] + W / 2) * s, (pts[:, 1] + D / 2) * s])
        return [float(px[:, 0].min()), float(px[:, 1].min()), float(px[:, 0].max()), float(px[:, 1].max())]

    @staticmethod
    def _square_poly(cx, cz, half, yaw_deg=0.0):
        from tabletop_pipeline.geometry import local_to_world_xz
        pts = [(-half, -half), (half, -half), (half, half), (-half, half)]
        return np.array([local_to_world_xz(cx, cz, yaw_deg, x, z) for x, z in pts])

    def test_disc_overlap_mtd(self):
        from tabletop_pipeline.geometry import disc_overlap
        res = disc_overlap((0.0, 0.0), 5.0, (8.0, 0.0), 5.0)
        self.assertIsNotNone(res)
        pen, n = res
        self.assertAlmostEqual(pen, 2.0, places=6)
        self.assertAlmostEqual(n[0], 1.0, places=6)
        self.assertAlmostEqual(n[1], 0.0, places=6)
        # 恰好相切 / 分离：无碰撞
        self.assertIsNone(disc_overlap((0.0, 0.0), 5.0, (10.0, 0.0), 5.0))
        self.assertIsNone(disc_overlap((0.0, 0.0), 5.0, (12.0, 3.0), 5.0))
        # 同心：穿透 = ra + rb，方向取稳定默认值
        pen0, n0 = disc_overlap((1.0, 2.0), 4.0, (1.0, 2.0), 6.0)
        self.assertAlmostEqual(pen0, 10.0, places=6)
        self.assertAlmostEqual(math.hypot(*n0), 1.0, places=6)
        # 斜向：推出后应分离
        pen1, n1 = disc_overlap((0.0, 0.0), 4.0, (3.0, 4.0), 3.0)
        self.assertAlmostEqual(pen1, 2.0, places=6)
        self.assertTrue(np.allclose(n1, (0.6, 0.8), atol=1e-6))
        self.assertIsNone(disc_overlap((0.0, 0.0), 4.0, (3.0 + 2.0 * 0.6, 4.0 + 2.0 * 0.8), 3.0))

    def test_disc_obb_overlap(self):
        from tabletop_pipeline.geometry import disc_obb_overlap
        # 圆心在矩形外、正对右侧面
        pen, n = disc_obb_overlap((12.0, 0.0), 5.0, (0.0, 0.0), 20.0, 10.0, 0.0)
        self.assertAlmostEqual(pen, 3.0, places=6)
        self.assertTrue(np.allclose(n, (-1.0, 0.0), atol=1e-6))
        # 圆心在矩形内：沿最近面推出，穿透 = r + 面距（最近面为 z=±5，面距 5）
        pen, n = disc_obb_overlap((2.0, 0.0), 2.0, (0.0, 0.0), 20.0, 10.0, 0.0)
        self.assertAlmostEqual(pen, 7.0, places=6)
        self.assertTrue(np.allclose(n, (0.0, -1.0), atol=1e-6) or np.allclose(n, (0.0, 1.0), atol=1e-6))
        # 圆心在矩形外、靠近角点：最近点为角点 (10, 5)
        pen, n = disc_obb_overlap((12.0, 7.0), 3.0, (0.0, 0.0), 20.0, 10.0, 0.0)
        self.assertAlmostEqual(pen, 3.0 - math.hypot(2.0, 2.0), places=6)
        self.assertTrue(np.allclose(n, (-1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)), atol=1e-6))
        # 旋转矩形：MTD 与“同一矩形转凸多边形”的圆-凸多边形结果一致
        from tabletop_pipeline.geometry import disc_convex_polygon_overlap
        c, r = (12.0, 0.0), 2.0
        yaw = 30.0
        res_rect = disc_obb_overlap(c, r, (0.0, 0.0), 20.0, 10.0, yaw)
        from tabletop_pipeline.geometry import footprint_corners_world
        poly = footprint_corners_world(0.0, 0.0, 20.0, 10.0, yaw)
        res_poly = disc_convex_polygon_overlap(c, r, poly)
        self.assertIsNotNone(res_rect)
        self.assertIsNotNone(res_poly)
        self.assertAlmostEqual(res_rect[0], res_poly[0], places=6)
        self.assertGreater(float(np.dot(res_rect[1], res_poly[1])), 0.999)
        # 沿 MTD 把矩形推开后不再相交（允许浮点残差）
        nx, nz = res_rect[1]
        pushed = (0.0 + res_rect[0] * nx, 0.0 + res_rect[0] * nz)
        after = disc_obb_overlap(c, r, pushed, 20.0, 10.0, yaw)
        self.assertTrue(after is None or after[0] < 1e-9)

    def test_convex_hull_and_simplify(self):
        from tabletop_pipeline.geometry import convex_hull_2d, simplify_convex_polygon, polygon_area
        ang = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        ring = np.column_stack([10.0 * np.cos(ang), 10.0 * np.sin(ang)])
        rng = np.random.default_rng(7)
        inner = rng.uniform(-4.0, 4.0, size=(40, 2))
        hull = convex_hull_2d(np.vstack([ring, inner]))
        self.assertEqual(len(hull), 24)
        area = polygon_area(hull)
        self.assertAlmostEqual(area, 0.5 * 24 * 100.0 * math.sin(2.0 * math.pi / 24), delta=0.05)
        # CCW 定向（有符号面积 > 0）
        x, z = hull[:, 0], hull[:, 1]
        signed = 0.5 * float(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1)))
        self.assertGreater(signed, 0.0)
        # 共线中间点被去掉
        col = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]])
        hull_col = convex_hull_2d(col)
        self.assertEqual(len(hull_col), 4)
        self.assertAlmostEqual(polygon_area(hull_col), 9.0, places=6)
        # 冗余顶点精简：高密度凸包（200 边形）按 tol 抽稀，面积损失受周长×tol 约束，仍为凸且 CCW
        ang2 = np.linspace(0.0, 2.0 * math.pi, 200, endpoint=False)
        dense = np.column_stack([10.0 * np.cos(ang2), 10.0 * np.sin(ang2)])
        area_dense = polygon_area(dense)
        tol = 0.12
        simp = simplify_convex_polygon(dense, tol_cm=tol)
        self.assertGreaterEqual(len(simp), 3)
        self.assertLess(len(simp), 40)
        area_simp = polygon_area(simp)
        self.assertLessEqual(area_simp, area_dense + 1e-6)
        self.assertGreater(area_simp, area_dense - 2.0 * tol * 2.0 * math.pi * 10.0)
        # 每个被删顶点到精简多边形边界的距离均 <= 2·tol（受迭代累计影响放宽到 2 倍）
        n_s = len(simp)
        dmax = 0.0
        for p in dense:
            dmin = float("inf")
            for i in range(n_s):
                ax, az = simp[i]
                bx, bz = simp[(i + 1) % n_s]
                ex, ez = bx - ax, bz - az
                l2 = ex * ex + ez * ez
                t = max(0.0, min(1.0, ((p[0] - ax) * ex + (p[1] - az) * ez) / l2))
                dmin = min(dmin, math.hypot(p[0] - (ax + t * ex), p[1] - (az + t * ez)))
            dmax = max(dmax, dmin)
        self.assertLessEqual(dmax, 2.0 * tol)
        # 保持 CCW
        x, z = simp[:, 0], simp[:, 1]
        self.assertGreater(float(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))), 0.0)
        # tol<=0 时原样返回
        self.assertEqual(len(simplify_convex_polygon(dense, tol_cm=0.0)), len(dense))

    def test_convex_polygon_and_disc_polygon_mtd(self):
        from tabletop_pipeline.geometry import convex_polygon_overlap, disc_convex_polygon_overlap
        a = self._square_poly(0.0, 0.0, 5.0)
        b = self._square_poly(9.5, 0.0, 5.0)
        res = convex_polygon_overlap(a, b)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res[0], 0.5, places=6)
        self.assertTrue(np.allclose(res[1], (1.0, 0.0), atol=1e-6))
        # 反序：法向取反、穿透深度不变
        rev = convex_polygon_overlap(b, a)
        self.assertAlmostEqual(rev[0], res[0], places=6)
        self.assertTrue(np.allclose(rev[1], (-1.0, 0.0), atol=1e-6))
        # 相切 / 分离
        self.assertIsNone(convex_polygon_overlap(a, self._square_poly(10.0, 0.0, 5.0)))
        self.assertIsNone(convex_polygon_overlap(a, self._square_poly(11.5, 2.0, 5.0)))
        # 45° 菱形互相重叠：MTD 推出后不再相交
        c45 = self._square_poly(0.0, 0.0, 5.0, 45.0)
        res45 = convex_polygon_overlap(a, c45)
        self.assertIsNotNone(res45)
        self.assertAlmostEqual(res45[0], 5.0 + 5.0 * math.sqrt(2.0), places=4)
        self.assertAlmostEqual(math.hypot(*res45[1]), 1.0, places=6)
        nx, nz = res45[1]
        d = res45[0]
        moved = c45 + np.array([d * nx, d * nz])
        after45 = convex_polygon_overlap(a, moved)
        self.assertTrue(after45 is None or after45[0] < 1e-9)
        # 圆盘 - 凸多边形：边外 / 内部 / 分离
        res = disc_convex_polygon_overlap((8.0, 0.0), 4.0, a)
        self.assertAlmostEqual(res[0], 1.0, places=6)
        self.assertTrue(np.allclose(res[1], (-1.0, 0.0), atol=1e-6))
        self.assertIsNone(disc_convex_polygon_overlap((8.0, 0.0), 2.0, a))
        inside = disc_convex_polygon_overlap((0.0, 0.0), 2.0, a)
        self.assertAlmostEqual(inside[0], 7.0, places=6)
        self.assertAlmostEqual(math.hypot(*inside[1]), 1.0, places=6)
        moved = a + np.array([inside[0] * inside[1][0], inside[0] * inside[1][1]])
        after_in = disc_convex_polygon_overlap((0.0, 0.0), 2.0, moved)
        self.assertTrue(after_in is None or after_in[0] < 1e-9)

    def test_collision_volume_cross_shape_and_table_bounds(self):
        from tabletop_pipeline.geometry import (CollisionVolume, local_to_world_xz,
                                                footprint_corners_world)
        # local_offsets 与既有约定一致
        rect = CollisionVolume("rect", 10.0, -5.0, 20.0, 10.0, 30.0)
        self.assertTrue(np.allclose(rect.local_offsets(),
                                    footprint_corners_world(0.0, 0.0, 20.0, 10.0, 30.0), atol=1e-9))
        hull = np.array([(-4.0, -3.0), (4.0, -3.0), (5.0, 2.0), (0.0, 4.0), (-5.0, 1.0)])
        poly = CollisionVolume("poly", 3.0, 2.0, 10.0, 7.0, 25.0, hull_local=hull)
        expect = np.array([local_to_world_xz(3.0, 2.0, 25.0, x, z) for x, z in hull])
        self.assertTrue(np.allclose(poly.world_polygon(), expect, atol=1e-9))
        x0, z0, x1, z1 = poly.aabb()
        self.assertAlmostEqual(x0, float(expect[:, 0].min()), places=9)
        self.assertAlmostEqual(z1, float(expect[:, 1].max()), places=9)
        t = poly.translated(1.5, -2.5)
        self.assertTrue(np.allclose(t.world_polygon(), expect + np.array([1.5, -2.5]), atol=1e-9))

        disc = CollisionVolume("disc", 0.0, 0.0, 10.0, 10.0, 0.0, radius=5.0)
        box = CollisionVolume("rect", 8.5, 0.0, 10.0, 10.0, 0.0)
        res = disc.overlap(box)
        self.assertAlmostEqual(res[0], 1.5, places=6)
        self.assertTrue(np.allclose(res[1], (1.0, 0.0), atol=1e-6))
        rev = box.overlap(disc)
        self.assertAlmostEqual(rev[0], res[0], places=6)
        self.assertTrue(np.allclose(rev[1], (-1.0, 0.0), atol=1e-6))
        # 三种形状两两组合：正反序穿透一致、法向相反
        sq_rect = CollisionVolume("rect", 2.0, 3.0, 10.0, 10.0, 40.0)
        sq_poly = CollisionVolume("poly", 1.0, 1.0, 10.0, 10.0, 10.0,
                                  hull_local=self._square_poly(0.0, 0.0, 5.0))
        d2 = CollisionVolume("disc", 1.0, 2.0, 10.0, 10.0, 0.0, radius=6.0)
        vols = [disc, d2, box, sq_rect, sq_poly, poly]
        for i, va in enumerate(vols):
            for j, vb in enumerate(vols):
                if i == j:
                    continue
                ab = va.overlap(vb)
                ba = vb.overlap(va)
                self.assertEqual(ab is None, ba is None)
                if ab is None:
                    continue
                self.assertAlmostEqual(ab[0], ba[0], places=6)
                self.assertAlmostEqual(ab[1][0], -ba[1][0], places=5)
                self.assertAlmostEqual(ab[1][1], -ba[1][1], places=5)

    def test_disc_boundary_clamps_rect_circle_rounded(self):
        from tabletop_pipeline.geometry import (disc_inside_table, clamp_disc_inside_table,
                                                disc_inside_circle, clamp_disc_inside_circular_table,
                                                disc_inside_rounded_table, clamp_disc_inside_rounded_table)
        # 矩形桌面：半宽高各减 margin + r
        self.assertTrue(disc_inside_table(54.5, 0.0, 5.08, 120.0, 60.0, 0.4))
        self.assertFalse(disc_inside_table(54.6, 0.0, 5.08, 120.0, 60.0, 0.4))
        nx, nz, dx, dz = clamp_disc_inside_table(58.0, 29.0, 5.08, 120.0, 60.0, 0.4)
        self.assertAlmostEqual(nx, 54.52, places=6)
        self.assertAlmostEqual(nz, 24.52, places=6)
        self.assertAlmostEqual(dx, -3.48, places=6)
        self.assertTrue(disc_inside_table(nx, nz, 5.08, 120.0, 60.0, 0.4))
        # 放不下：零调整
        self.assertEqual(clamp_disc_inside_table(1.0, 2.0, 40.0, 120.0, 60.0, 0.4),
                         (1.0, 2.0, 0.0, 0.0))
        # 圆形桌面：R - margin - r 径向夹取
        self.assertTrue(disc_inside_circle(41.5, 0.0, 8.0, 100.0, 0.4))
        self.assertFalse(disc_inside_circle(42.0, 0.0, 8.0, 100.0, 0.4))
        nx, nz, dx, dz = clamp_disc_inside_circular_table(45.0, 0.0, 8.0, 100.0, 0.4)
        self.assertAlmostEqual(nx, 41.6, places=6)
        self.assertAlmostEqual(nz, 0.0, places=9)
        self.assertAlmostEqual(dx, -3.4, places=6)
        nx, nz, _, _ = clamp_disc_inside_circular_table(30.0, 30.0, 8.0, 100.0, 0.4)
        self.assertAlmostEqual(math.hypot(nx, nz), 41.6, places=6)
        # 圆角桌面：按 margin + r 精确内缩（hx=44.6, hz=24.6, c_eff=4.6）
        self.assertTrue(disc_inside_rounded_table(44.0, 0.0, 5.0, 100.0, 60.0, 10.0, 0.4))
        # (47, 23) 在圆角外：应被投影回内缩圆角矩形内
        self.assertFalse(disc_inside_rounded_table(47.0, 23.0, 5.0, 100.0, 60.0, 10.0, 0.4))
        nx, nz, dx, dz = clamp_disc_inside_rounded_table(47.0, 23.0, 5.0, 100.0, 60.0, 10.0, 0.4)
        self.assertTrue(disc_inside_rounded_table(nx, nz, 5.0, 100.0, 60.0, 10.0, 0.4))
        self.assertLess(dx, 0.0)
        self.assertLess(dz, 0.0)
        self.assertLessEqual(abs(nx), 44.6 + 1e-6)
        self.assertLessEqual(abs(nz), 24.6 + 1e-6)
        # 已在内部：零调整
        self.assertEqual(clamp_disc_inside_rounded_table(10.0, 5.0, 5.0, 100.0, 60.0, 10.0, 0.4),
                         (10.0, 5.0, 0.0, 0.0))

    def test_collision_volume_inside_table_all_shapes(self):
        from tabletop_pipeline.geometry import CollisionVolume
        square = self._square_poly(0.0, 0.0, 5.0)
        poly = CollisionVolume("poly", 44.0, 0.0, 10.0, 10.0, 0.0, hull_local=square)
        disc = CollisionVolume("disc", 41.0, 0.0, 16.0, 16.0, 0.0, radius=8.0)
        box = CollisionVolume("rect", 50.0, 0.0, 10.0, 10.0, 0.0)
        # 圆形桌面 D=100 margin 0.4
        self.assertTrue(poly.inside_table("circle", 100.0, 100.0, 0.0, 0.4))
        self.assertTrue(disc.inside_table("circle", 100.0, 100.0, 0.0, 0.4))
        self.assertFalse(box.inside_table("circle", 100.0, 100.0, 0.0, 0.4))
        for vol in (poly, disc, box):
            nx, nz, dx, dz = vol.clamp_inside_table("circle", 100.0, 100.0, 0.0, 0.4)
            moved = vol.translated(dx, dz)
            self.assertTrue(moved.inside_table("circle", 100.0, 100.0, 0.0, 0.4),
                            f"{vol.shape} clamp 后仍在圆桌外: {nx},{nz}")
            self.assertLessEqual(math.hypot(nx, nz), 49.6 + 1e-6)
            # 已在内部不应调整
            if vol.inside_table("circle", 100.0, 100.0, 0.0, 0.4):
                self.assertAlmostEqual(dx, 0.0, places=9)
                self.assertAlmostEqual(dz, 0.0, places=9)
        # 圆角矩形桌面 W=100 D=60 cr=10 margin=0.4
        far_poly = CollisionVolume("poly", 46.0, 25.0, 10.0, 10.0, 0.0, hull_local=square)
        self.assertFalse(far_poly.inside_table("rect", 100.0, 60.0, 10.0, 0.4))
        nx, nz, dx, dz = far_poly.clamp_inside_table("rect", 100.0, 60.0, 10.0, 0.4)
        self.assertTrue(far_poly.translated(dx, dz).inside_table("rect", 100.0, 60.0, 10.0, 0.4))
        self.assertLess(dx, 0.0)
        self.assertLess(dz, 0.0)
        # 普通矩形桌面
        for vol in (poly, disc, box):
            nx, nz, dx, dz = vol.clamp_inside_table("rect", 120.0, 60.0, 0.0, 0.4)
            self.assertTrue(vol.translated(dx, dz).inside_table("rect", 120.0, 60.0, 0.0, 0.4))
        # disc 的矩形边界只依赖 radius，不依赖 width/depth
        d2 = CollisionVolume("disc", 56.0, 0.0, 1.0, 99.0, 0.0, radius=4.0)
        self.assertFalse(d2.inside_table("rect", 120.0, 60.0, 0.0, 0.4))
        nx, nz, _, _ = d2.clamp_inside_table("rect", 120.0, 60.0, 0.0, 0.4)
        self.assertAlmostEqual(nx, 55.6, places=6)

    def test_layout_shape_aware_collision_and_boundaries(self):
        """布局输出携带碰撞体信息；圆罐/盆栽按圆盘求 MTD，鼠标按凸包求 MTD，贴边只按圆盘半径夹取。"""
        from tabletop_pipeline.layout import solve_layout
        from tabletop_pipeline.geometry import disc_overlap, polygon_area, footprint_aabb

        H = self._identity_corners_H()
        spec = self._base_spec([
            {"id": "jar1", "label": "vase", "shape": "vase", "height_cm": 13.0},
            {"id": "jar2", "label": "vase", "shape": "vase", "height_cm": 13.0},
            {"id": "plant", "label": "plant", "shape": "plant", "height_cm": 16.0},
            {"id": "mouse", "label": "mouse", "shape": "mouse"},
            {"id": "book", "label": "book", "shape": "book", "thickness_cm": 2.0},
        ])
        ann = {"manual_boxes": [
            # 两个直径 15.08 的圆罐中心相距 10cm：圆盘重叠 5.08cm，应沿连线推开到 ≥15.08
            {"id": "jar1", "label": "vase", "bbox": self._world_bbox_px(-20.0, 0.0, 15.08, 15.08, 0.0), "yaw_deg": 0.0},
            {"id": "jar2", "label": "vase", "bbox": self._world_bbox_px(-10.0, 0.0, 15.08, 15.08, 0.0), "yaw_deg": 0.0},
            # 盆栽贴右边界：圆盘半径 5.04，中心应被夹到 x = 60 - 0.4 - 5.04 = 54.56
            {"id": "plant", "label": "plant", "bbox": self._world_bbox_px(57.0, -20.0, 20.4, 18.1, 0.0), "yaw_deg": 0.0},
            # 鼠标（凸包碰撞体）与书（矩形 OBB）互不接触
            {"id": "mouse", "label": "mouse", "bbox": self._world_bbox_px(20.0, 18.0, 11.0, 6.2, 20.0), "yaw_deg": 20.0},
            {"id": "book", "label": "book", "bbox": self._world_bbox_px(15.0, -15.0, 21.0, 14.8, 0.0), "yaw_deg": 0.0},
        ]}
        layout = solve_layout(spec, [], ann, H, input_root=".", spec_dir=".", max_iters=12)
        objs = {o["id"]: o for o in layout["objects"]}
        jar1, jar2, plant, mouse = objs["jar1"], objs["jar2"], objs["plant"], objs["mouse"]
        # 圆盘字段
        for j in (jar1, jar2, plant):
            self.assertEqual(j["collision_shape"], "disc")
            self.assertAlmostEqual(2.0 * j["collision_radius_cm"], j["collision_width_cm"], delta=0.01)
            self.assertAlmostEqual(j["collision_width_cm"], j["collision_depth_cm"], delta=1e-6)
        self.assertAlmostEqual(plant["collision_radius_cm"], 0.5 * 0.56 * plant["depth_cm"], delta=0.05)
        # 圆罐间距：两圆盘不再重叠（容差 0.1cm）
        c1, c2 = jar1["center_xz_cm"], jar2["center_xz_cm"]
        d12 = math.hypot(c2[0] - c1[0], c2[1] - c1[1])
        self.assertGreater(d12, jar1["collision_radius_cm"] + jar2["collision_radius_cm"] - 0.1)
        self.assertLess(d12, jar1["collision_radius_cm"] + jar2["collision_radius_cm"] + 1.0)
        # 两只圆罐沿 x 轴互相推开（MTD 均分）
        self.assertAlmostEqual(c1[1], 0.0, delta=0.05)
        self.assertAlmostEqual(c2[1], 0.0, delta=0.05)
        self.assertAlmostEqual(0.5 * (c1[0] + c2[0]), -15.0, delta=0.2)
        # 盆栽圆盘贴右边界：中心 x = 60 - 0.4 - 5.04 = 54.56，叶片允许探出
        self.assertAlmostEqual(plant["center_xz_cm"][0], 54.56, delta=0.06)
        self.assertEqual(layout["collisions_remaining"], [])
        # 鼠标：凸包碰撞体
        self.assertEqual(mouse["collision_shape"], "poly")
        pg = np.asarray(mouse["collision_polygon_cm"], dtype=float)
        self.assertGreaterEqual(len(pg), 3)
        self.assertLess(polygon_area(pg), mouse["collision_width_cm"] * mouse["collision_depth_cm"] * 0.97)
        self.assertAlmostEqual(float(pg[:, 0].max() - pg[:, 0].min()), mouse["collision_width_cm"], delta=0.05)
        # 书本：矩形 OBB
        self.assertEqual(objs["book"]["collision_shape"], "rect")
        self.assertIsNone(objs["book"].get("collision_radius_cm"))
        self.assertIsNone(objs["book"].get("collision_polygon_cm"))

    def test_disc_vs_obb_footprint_corner_case(self):
        """圆罐位于书本右后角附近：OBB 足迹会重叠，但圆盘与书角距离足够，不应被误推。"""
        from tabletop_pipeline.layout import solve_layout
        from tabletop_pipeline.geometry import footprint_corners_world, obb_overlap

        W, D, s = 120.0, 60.0, 8.0
        H = self._identity_corners_H()

        def wb(cx, cz, w, d, yaw=0.0):
            pts = footprint_corners_world(cx, cz, w, d, yaw)
            px = np.column_stack([(pts[:, 0] + W / 2) * s, (pts[:, 1] + D / 2) * s])
            return [float(px[:, 0].min()), float(px[:, 1].min()), float(px[:, 0].max()), float(px[:, 1].max())]

        spec = self._base_spec([
            {"id": "book", "label": "book", "shape": "book", "thickness_cm": 2.0},
            {"id": "jar", "label": "vase", "shape": "vase", "height_cm": 13.0},
        ])
        # 书 21x14.8 居中于原点：x∈[-10.5,10.5], z∈[-7.4,7.4]；罐直径 15.08 (r=7.54)
        book_c = (0.0, 0.0)
        jar_c = (17.8, 13.0)
        # 验证测试前提：按旧矩形足迹 15.08x15.08，两个 OBB 确实相交
        pre = obb_overlap(book_c, 21.0, 14.8, 0.0, jar_c, 15.08, 15.08, 0.0)
        self.assertIsNotNone(pre)
        self.assertGreater(pre[0], 0.05)
        # 而圆盘到书角 (10.5, 7.4) 的距离 = hypot(7.3, 5.6) = 9.20 > 7.54，不碰撞
        self.assertGreater(math.hypot(jar_c[0] - 10.5, jar_c[1] - 7.4), 7.54)
        ann = {"manual_boxes": [
            {"id": "book", "label": "book", "bbox": wb(*book_c, 21.0, 14.8), "yaw_deg": 0.0},
            {"id": "jar", "label": "vase", "bbox": wb(*jar_c, 15.08, 15.08), "yaw_deg": 0.0},
        ]}
        layout = solve_layout(spec, [], ann, H, input_root=".", spec_dir=".", max_iters=6)
        objs = {o["id"]: o for o in layout["objects"]}
        jar = objs["jar"]
        self.assertEqual(jar["collision_shape"], "disc")
        self.assertAlmostEqual(jar["center_xz_cm"][0], jar_c[0], delta=0.05)
        self.assertAlmostEqual(jar["center_xz_cm"][1], jar_c[1], delta=0.05)
        self.assertEqual(jar["adjustments_cm"], [0.0, 0.0])
        self.assertEqual(layout["collisions_remaining"], [])


class TestReviewOptimizations(unittest.TestCase):
    """多智能体审查后的回归：碰撞方向、健壮性、可复现性、校验器与导出契约。"""

    def test_disc_inside_convex_polygon_mtd_direction(self):
        """圆心在凸多边形内部时 MTD 应指向推出方向（圆盘沿 -n 推出后分离）。"""
        from tabletop_pipeline.geometry import (CollisionVolume, disc_convex_polygon_overlap,
                                                _point_in_convex_polygon)
        sq = np.array([[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]])
        for poly in (sq, sq[::-1]):
            self.assertTrue(_point_in_convex_polygon(4.0, 0.0, poly))
            self.assertFalse(_point_in_convex_polygon(5.5, 5.5, poly))
            res = disc_convex_polygon_overlap((4.0, 0.0), 1.5, poly)
            self.assertIsNotNone(res)
            pen, n = res
            self.assertAlmostEqual(pen, 2.5, places=6)
            self.assertTrue(np.allclose(n, (-1.0, 0.0), atol=1e-6), f"n={n}")
            # 圆盘沿 -n 推出后应分离（圆盘-a 约定：a 沿 -n 推）
            cx, cz = 4.0 - n[0] * pen, 0.0 - n[1] * pen
            after = disc_convex_polygon_overlap((cx, cz), 1.5, poly)
            self.assertTrue(after is None or after[0] < 1e-9)
        # CollisionVolume: disc(self) vs poly(other) 与反向 poly vs disc 的法向相反、推出后分离
        hull_local = sq.copy()
        a = CollisionVolume(shape="disc", cx=4.0, cz=0.0, radius=1.5)
        b = CollisionVolume(shape="poly", cx=0.0, cz=0.0, hull_local=hull_local)
        res_ab = a.overlap(b)
        res_ba = b.overlap(a)
        self.assertIsNotNone(res_ab)
        self.assertIsNotNone(res_ba)
        self.assertTrue(np.allclose(res_ab[1], (-1.0, 0.0), atol=1e-6))
        self.assertTrue(np.allclose(res_ba[1], (1.0, 0.0), atol=1e-6))
        moved_a = a.translated(-res_ab[1][0] * res_ab[0], -res_ab[1][1] * res_ab[0])
        after_ab = moved_a.overlap(b)
        self.assertTrue(after_ab is None or after_ab[0] < 1e-9)

    def test_homography_degenerate_raises(self):
        H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
        with self.assertRaises(ValueError):
            apply_homography(H, [[0.0, 0.0]])
        out = apply_homography(np.eye(3), [[3.0, 4.0]])
        self.assertTrue(np.allclose(out, [[3.0, 4.0]]))

    def test_default_texture_deterministic_across_hashseed(self):
        """默认纹理种子不能依赖随机的内置 hash（跨进程 / 不同 PYTHONHASHSEED 一致）。"""
        import os
        import subprocess
        import sys
        code = (
            "import hashlib, numpy as np;"
            "from tabletop_pipeline.textures import make_default_texture;"
            "img = make_default_texture('default', (64, 64));"
            "print(hashlib.sha1(img.tobytes()).hexdigest())"
        )
        root = Path(__file__).resolve().parents[3]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(root / "tools") + os.pathsep + env.get("PYTHONPATH", "")
        digests = []
        for seed in ("1", "2"):
            env["PYTHONHASHSEED"] = seed
            out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip()
            digests.append(out)
        self.assertEqual(digests[0], digests[1])

    def test_plank_seam_empty_clean_band_no_nan(self):
        from tabletop_pipeline.textures import _detect_plank_seams, _apply_plank_seams
        H, W = 120, 240
        grain = np.full((H, W, 3), 180, dtype=np.float32)
        grain[59:62, :, :] = 120.0  # 横向暗缝
        clean = np.full((H, W), 255, dtype=np.uint8)
        clean[59:62, :] = 0  # 缝带整段落在非干净区域（无有效列）
        g2, seams = _detect_plank_seams(grain, clean)
        self.assertEqual(len(seams), 0)
        self.assertTrue(np.all(np.isfinite(g2)))
        self.assertTrue(np.all(np.isfinite(_apply_plank_seams(g2, seams))))

    def test_validate_malformed_obj_and_camera_fields(self):
        import json
        import tempfile
        from tabletop_pipeline.validate import validate_scene_dir

        cam = {"position": [0.0, 8.0, 10.0], "target": [0.0, 0.0, 0.0], "near_plane": 0.5,
               "far_plane": 50.0, "fov_y_degrees": 50.0, "aspect_ratio": 1.3333}
        meta = {
            "camera": cam, "main_camera": cam,
            "lights": [{"type": "area", "position": [0.0, 10.0, 0.0], "intensity": 200.0, "width": 3.0}],
            "groups": [{"filename": "00_desk.obj", "metadata": {"name": "desk", "objects_info": {
                "desk": {"center": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0],
                         "scaling": [1.0, 1.0, 1.0]}}}}],
        }
        good_obj = "o desk\ng desk\nv -5 0 -3\nv 5 0 -3\nv 5 0 3\nv -5 0 3\nf 1 2 3\nf 1 3 4\n"
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td)
            (sd / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            (sd / "00_desk.obj").write_text(good_obj, encoding="utf-8")
            rep0 = validate_scene_dir(sd)
            self.assertTrue(rep0["ok"], rep0.get("errors"))
            # 畸形 OBJ 行不应让校验器崩溃，而应记录为 error
            (sd / "00_desk.obj").write_text("o desk\ng desk\nv 1 2\nf 1 2 3\n", encoding="utf-8")
            rep_bad = validate_scene_dir(sd)
            self.assertFalse(rep_bad["ok"])
            self.assertTrue(any("OBJ 解析异常" in e for e in rep_bad["errors"]))
            # 写回合法 OBJ，修改相机/灯光字段为非法值
            (sd / "00_desk.obj").write_text(good_obj, encoding="utf-8")
            bad_meta = json.loads(json.dumps(meta))
            bad_meta["camera"]["fov_y_degrees"] = 0.0
            bad_meta["main_camera"]["position"] = [0.0, float("nan"), 0.0]
            bad_meta["lights"][0]["intensity"] = -5.0
            (sd / "metadata.json").write_text(json.dumps(bad_meta), encoding="utf-8")
            rep_bad2 = validate_scene_dir(sd)
            self.assertFalse(rep_bad2["ok"])
            joined = "\n".join(rep_bad2["errors"])
            self.assertIn("fov_y_degrees", joined)
            self.assertIn("有限数值", joined)
            self.assertIn("intensity", joined)

    def test_external_obj_uv_v_roundtrip(self):
        """外部 OBJ 资产（vt 约定 v 向上）重导出后 vt 不应上下镜像。"""
        from tabletop_pipeline.asset_norm import normalize_asset
        obj_text = (
            "o prop\nv 0 0 0\nv 0 4 0\nv 3 0 0\nv 3 4 0\n"
            "vt 0 0\nvt 0 1\nvt 1 0\nvt 1 1\n"
            "f 1/1 2/2 3/3\nf 2/2 4/4 3/3\n"
        )
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "prop.obj"
            src.write_text(obj_text, encoding="utf-8")
            info = normalize_asset(src, Path(td) / "out", "prop", target_long_cm=10.0, up_axis="Y")
            out_lines = (Path(td) / "out" / info["obj_file"]).read_text(encoding="utf-8").splitlines()
            vt_v = [float(ln.split()[2]) for ln in out_lines if ln.startswith("vt ")]
            self.assertEqual(len(vt_v), 4)
            for got, want in zip(sorted(vt_v), sorted([0.0, 1.0, 0.0, 1.0])):
                self.assertAlmostEqual(got, want, places=5)
            # 首顶点对应的 vt 也保持一致（源 vt0 = (0,0)）
            self.assertAlmostEqual(vt_v[0], 0.0, places=5)

    def test_external_asset_target_height_correction(self):
        """外部资产指定 height_cm 时：XZ 长边由 target_long_cm 决定，Y 向按标定高度校正。"""
        from tabletop_pipeline.asset_norm import normalize_asset
        obj_text = (
            "o prop\nv 0 0 0\nv 0 4 0\nv 3 0 0\nv 3 4 0\n"
            "f 1 2 3\nf 2 4 3\n"
        )
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "prop.obj"
            src.write_text(obj_text, encoding="utf-8")
            info = normalize_asset(src, Path(td) / "out", "prop", target_long_cm=10.0,
                                   up_axis="Y", target_height_cm=15.0)
            self.assertAlmostEqual(float(info["height_cm"]), 15.0, places=4)
            self.assertAlmostEqual(float(info["size_cm"][0]), 10.0, places=4)
            ys = []
            for ln in (Path(td) / "out" / info["obj_file"]).read_text(encoding="utf-8").splitlines():
                if ln.startswith("v "):
                    ys.append(float(ln.split()[2]) * 10.0)
            self.assertAlmostEqual(max(ys) - min(ys), 15.0, places=4)

    def test_up_axis_z_maps_plus_z_to_plus_y(self):
        """Z-up 资产转换：旧 +Z 应映射到新 +Y（不再上下颠倒），且绕序保持右手系。"""
        from tabletop_pipeline.asset_norm import UP_AXIS_MATRICES, inspect_asset_dims, normalize_asset
        for key, M in UP_AXIS_MATRICES.items():
            self.assertAlmostEqual(float(np.linalg.det(M)), 1.0, places=6, msg=key)
        Mz = UP_AXIS_MATRICES["Z"]
        self.assertTrue(np.allclose(Mz @ np.array([0.0, 0.0, 1.0]), [0.0, 1.0, 0.0]))
        # 2(x) × 1(y) × 3(z) 的 Z-up 长方体（v 向上）：转完应为 X=2、Y=3、Z=1
        obj_text = (
            "o box\nv 0 0 0\nv 2 0 0\nv 2 1 0\nv 0 1 0\n"
            "v 0 0 3\nv 2 0 3\nv 2 1 3\nv 0 1 3\n"
            "f 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n"
        )
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "box.obj"
            src.write_text(obj_text, encoding="utf-8")
            dims = inspect_asset_dims(src, up_axis="Z")
            from tabletop_pipeline.asset_norm import _load_obj_vertices_only
            self.assertEqual(_load_obj_vertices_only(src).shape, (8, 3))
            self.assertAlmostEqual(dims["aspect_height_over_long"], 1.5, places=4)
            self.assertAlmostEqual(dims["aspect_x_over_z"], 2.0, places=4)
            info = normalize_asset(src, Path(td) / "out", "box", target_long_cm=10.0,
                                   up_axis="Z", max_faces=0)
            self.assertAlmostEqual(info["size_cm"][0], 10.0, places=2)
            self.assertAlmostEqual(info["size_cm"][1], 15.0, places=2)
            self.assertAlmostEqual(info["size_cm"][2], 5.0, places=2)
            # 导出后底面 y=0、最高点 y=1.5 单位（10cm/单位）
            ys = [float(ln.split()[2]) for ln in (Path(td) / "out" / info["obj_file"])
                  .read_text(encoding="utf-8").splitlines() if ln.startswith("v ")]
            self.assertAlmostEqual(min(ys), 0.0, places=5)
            self.assertAlmostEqual(max(ys), 1.5, places=4)

    def test_large_textured_mesh_skips_qem_direct_cluster(self):
        """超过阈值且带 UV 的网格应直接走保 UV 顶点聚类，并写出逐角点 vt。"""
        import tempfile as _tf
        from unittest import mock
        from tabletop_pipeline import asset_norm
        # 用带贴图的小网格 + 把阈值临时降到 0 验证直通分支
        with _tf.TemporaryDirectory() as td:
            src = Path(td) / "quad.obj"
            src.write_text(
                "o quad\nv 0 0 0\nv 2 0 0\nv 2 1 0\nv 0 1 0\n"
                "vt 0 0\nvt 0 1\nvt 1 0\nvt 1 1\n"
                "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n", encoding="utf-8")
            with mock.patch.object(asset_norm, "UV_CLUSTER_DIRECT_FACE_THRESHOLD", 0):
                info = asset_norm.normalize_asset(src, Path(td) / "out", "quad",
                                                  target_long_cm=10.0, up_axis="Y",
                                                  max_faces=1)
            self.assertTrue(any("顶点聚类兜底" in w for w in info["warnings"]))
            out = (Path(td) / "out" / info["obj_file"]).read_text(encoding="utf-8")
            self.assertIn("vt ", out)
            self.assertTrue(any("/" in ln for ln in out.splitlines() if ln.startswith("f ")))

    def test_camera_degenerate_returns_invalid(self):
        import cv2
        from tabletop_pipeline.camera import solve_camera_pose
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "view1.png"
            cv2.imwrite(str(img), np.zeros((480, 640, 3), dtype=np.uint8))
            res = solve_camera_pose(img, [[10, 10], [10, 10], [10, 10], [10, 10]],
                                    [120.0, 60.0], {"focal_35mm": 26.0})
            self.assertFalse(res["valid"])
            self.assertTrue(res.get("reason"))
            self.assertIsNone(res.get("rvec"))
            res_nan = solve_camera_pose(img, [[float("nan"), 10], [100, 10], [100, 100], [10, 100]],
                                        [120.0, 60.0], {"focal_35mm": 26.0})
            self.assertFalse(res_nan["valid"])
            self.assertEqual(res_nan.get("reason"), "corners_not_finite")

    def test_sanitize_mesh_name_lowercase(self):
        from tabletop_pipeline.export_scene import sanitize_mesh_name
        self.assertEqual(sanitize_mesh_name("Laptop_123!"), "laptop_123")
        self.assertEqual(sanitize_mesh_name("3Box"), "o_3box")

    def test_procedural_radius_guards(self):
        from tabletop_pipeline.procedural import build_object
        res = build_object("cylinder", {"radius": -1.0, "height": 10.0})
        v = np.asarray(res["mesh"].verts)
        self.assertTrue(np.all(np.isfinite(v)))
        self.assertGreater(float(np.ptp(v[:, 0])), 0.0)
        res2 = build_object("vase", {"radius": 0.0, "height": 12.0})
        self.assertGreater(len(res2["mesh"].faces), 0)


class TestMissingAssetProceduralAndColor(unittest.TestCase):
    """缺失外部资产的程序化替代：新形状/碰撞体/照片主色/遮挡修补。"""

    def test_palette_extraction_deterministic_and_ordered(self):
        from tabletop_pipeline.textures import extract_palette_bgr01
        img = np.zeros((120, 120, 3), dtype=np.float32)
        img[:, :] = (0.20, 0.20, 0.22)          # BGR 深灰主体（70%）
        img[:36, :] = (0.70, 0.42, 0.78)         # 顶部 30% 粉色（BGR）
        p1 = extract_palette_bgr01(img, k=2)
        p2 = extract_palette_bgr01(img, k=2)
        self.assertEqual(len(p1), 2)
        self.assertEqual(len(p2), 2)
        for (c1, w1), (c2, w2) in zip(p1, p2):
            self.assertAlmostEqual(w1, w2, places=6)
            for a, b in zip(c1, c2):
                self.assertAlmostEqual(a, b, places=6)
        self.assertGreaterEqual(p1[0][1], p1[1][1])
        wsum = sum(w for _, w in p1)
        self.assertAlmostEqual(wsum, 1.0, places=4)
        # 权重最大的簇应是深灰主体（RGB 三分量接近且较小）
        dom = np.asarray(p1[0][0], dtype=np.float32)
        self.assertLess(float(dom.max()), 0.45)

    def test_procedural_new_shapes_and_bounds(self):
        from tabletop_pipeline.procedural import build_object, infer_shape
        self.assertEqual(infer_shape("眼镜盒"), "glasses_case")
        self.assertEqual(infer_shape("笔袋"), "glasses_case")
        self.assertEqual(infer_shape("钢笔"), "pen")
        self.assertEqual(infer_shape("pen_black"), "pen")
        self.assertEqual(infer_shape("合盖笔记本"), "laptop_closed")
        self.assertEqual(infer_shape("pencil"), "box")

        lap = build_object("laptop_closed", {"width": 36.0, "depth": 26.0, "height": 2.4})
        v = np.asarray(lap["mesh"].verts, dtype=np.float64)
        ext = v.max(axis=0) - v.min(axis=0)
        self.assertGreater(len(lap["mesh"].faces), 100)
        self.assertAlmostEqual(float(ext[0]), 36.0, delta=0.3)
        self.assertAlmostEqual(float(ext[1]), 2.4, delta=0.05)
        self.assertAlmostEqual(float(ext[2]), 26.0, delta=0.3)
        self.assertAlmostEqual(float(v[:, 1].min()), 0.0, places=4)

        case = build_object("glasses_case", {"width": 16.0, "depth": 6.2, "height": 4.0})
        vc = np.asarray(case["mesh"].verts, dtype=np.float64)
        ec = vc.max(axis=0) - vc.min(axis=0)
        self.assertAlmostEqual(float(ec[0]), 16.0, delta=0.4)
        self.assertAlmostEqual(float(ec[2]), 6.2, delta=0.4)
        self.assertAlmostEqual(float(ec[1]), 4.0, delta=0.05)

        pen = build_object("pen", {"width": 14.5, "depth": 1.15, "height": 1.15})
        vp = np.asarray(pen["mesh"].verts, dtype=np.float64)
        ep = vp.max(axis=0) - vp.min(axis=0)
        self.assertAlmostEqual(float(ep[0]), 14.5, delta=0.2)
        self.assertAlmostEqual(float(ep[1]), 1.15, delta=0.08)
        self.assertAlmostEqual(float(ep[2]), 1.15, delta=0.08)
        faces_detail = len(pen["mesh"].faces)

        # 提供俯拍裁图时直接用照片平铺笔杆、不再添加顶部笔夹几何
        photo = np.zeros((64, 64, 3), dtype=np.float32)
        photo[:, :] = (0.35, 0.55, 0.85)  # 偏粉（BGR）
        pen_photo = build_object("pen", {"width": 14.5, "depth": 1.15, "height": 1.15},
                                 textures={"top": photo})
        self.assertLess(len(pen_photo["mesh"].faces), faces_detail)
        self.assertIsNotNone(pen_photo["atlas"])
        # 平面投影 UV 让纹理 v 覆盖整个 [0,1] 区间
        uvs = np.asarray(getattr(pen_photo["mesh"], "uvs", None) if hasattr(pen_photo["mesh"], "uvs")
                         else [], dtype=np.float64)
        if uvs.size:
            self.assertLessEqual(float(uvs[:, 1].min()), 0.01)
            self.assertGreaterEqual(float(uvs[:, 1].max()), 0.99)

    def test_mouse_photo_auto_color_picks_dark_shell(self):
        from tabletop_pipeline.procedural import build_object
        img = np.zeros((256, 256, 3), dtype=np.float32)
        img[:, :] = (0.94, 0.94, 0.93)  # 白桌面
        yy, xx = np.mgrid[0:256, 0:256]
        m = ((xx - 128) / 88.0) ** 2 + ((yy - 128) / 70.0) ** 2 <= 1.0
        img[m] = (0.12, 0.12, 0.14)  # 深灰鼠标主体
        img[90:104, 100:150] = (0.92, 0.92, 0.92)  # 高光
        res = build_object("mouse", {"width": 10.5, "depth": 6.0, "height": 2.7, "wheel": 0.0},
                           textures={"top": img})
        kd = np.asarray(res["kd"], dtype=np.float64)
        self.assertLess(float(kd.mean()), 0.30)
        self.assertGreater(len(res["mesh"].faces), 100)

    def test_earphone_case_procedural_and_template(self):
        from tabletop_pipeline.procedural import build_object, infer_shape, make_earphone_case_texture, DEFAULT_HEIGHTS_CM
        from tabletop_pipeline.silhouette_fit import template_polygon
        from tabletop_pipeline.layout import _procedural_dims_and_height
        img = np.zeros((256, 256, 3), dtype=np.float32)
        img[:, :] = (0.94, 0.94, 0.93)
        yy, xx = np.mgrid[0:256, 0:256]
        m = ((xx - 128) / 96.0) ** 2 + ((yy - 128) / 78.0) ** 2 <= 1.0
        img[m] = (0.11, 0.14, 0.19)  # 深蓝灰亮面耳机盒
        res = build_object("earphone_case", {"width": 6.6, "depth": 5.0, "height": 2.6},
                           textures={"top": img})
        self.assertLess(float(np.asarray(res["kd"]).mean()), 0.35)
        self.assertGreater(len(res["mesh"].faces), 100)
        self.assertEqual(infer_shape("耳机充电盒"), "earphone_case")
        self.assertEqual(infer_shape("earphones"), "earphone_case")
        self.assertEqual(infer_shape("mouse"), "mouse")
        self.assertIsNotNone(template_polygon("earphone_case", 6.6, 5.0))
        self.assertGreaterEqual(float(np.asarray(make_earphone_case_texture((0.17, 0.19, 0.23))).std()), 0.0)
        h, d_ = _procedural_dims_and_height({"label": "耳机充电盒", "shape": "earphone_case"}, 6.6, 5.0)
        self.assertAlmostEqual(h, DEFAULT_HEIGHTS_CM["earphone_case"], places=4)
        self.assertAlmostEqual(d_["depth"], 5.0, places=4)

    def test_layout_dims_and_poly_collision_for_new_shapes(self):
        from tabletop_pipeline.layout import _procedural_dims_and_height, _procedural_footprint_hull
        h_lap, d_lap = _procedural_dims_and_height({"label": "合盖笔记本", "shape": "laptop_closed",
                                                    "thickness_cm": 2.6}, 36.0, 26.0)
        self.assertAlmostEqual(h_lap, 2.6, places=4)
        self.assertAlmostEqual(d_lap["width"], 36.0, places=4)
        h_case, d_case = _procedural_dims_and_height({"label": "眼镜盒", "shape": "glasses_case"}, 16.0, 6.2)
        self.assertAlmostEqual(h_case, 4.0, places=4)
        self.assertAlmostEqual(d_case["depth"], 6.2, places=4)
        h_pen, d_pen = _procedural_dims_and_height({"label": "钢笔", "shape": "pen"}, 14.5, 0.4)
        self.assertGreaterEqual(h_pen, 0.8)
        self.assertLessEqual(h_pen, 1.5)
        self.assertAlmostEqual(d_pen["depth"], h_pen, places=5)
        h_mouse, d_mouse = _procedural_dims_and_height(
            {"label": "鼠标", "shape": "mouse", "wheel": False}, 10.5, 6.0)
        self.assertAlmostEqual(d_mouse["wheel"], 0.0, places=4)
        self.assertAlmostEqual(h_mouse, 3.5, places=4)
        hull = _procedural_footprint_hull("glasses_case", {"width": 16.0, "depth": 6.2, "height": 4.0},
                                          {}, 16.0, 6.2, 4.0)
        self.assertIsNotNone(hull)
        self.assertGreaterEqual(len(hull), 3)

    def test_occluder_polygon_inpainted_from_base_texture(self):
        """放在底物体上的子物体（如笔记本盖上的笔）应在底物体顶面贴图中被修补掉。"""
        import cv2
        from tabletop_pipeline.geometry import OrientedFootprint
        from tabletop_pipeline.textures import crop_oriented_top_texture

        table_cm = [60.0, 40.0]
        px_per_cm = 8.0
        rect = np.full((320, 480, 3), 90, dtype=np.uint8)  # 均匀深灰底面
        # 俯视图中心画一条亮粉色遮挡物（模拟笔）
        cv2.rectangle(rect, (236, 100), (244, 220), (120, 60, 220), -1)
        fp = OrientedFootprint(cx=0.0, cz=0.0, width=20.0, depth=12.0, yaw_deg=0.0)
        occluder = np.array([[-0.5, -6.0], [0.5, -6.0], [0.5, 6.0], [-0.5, 6.0]], dtype=np.float64)
        raw = crop_oriented_top_texture(rect, fp, table_cm, px_per_cm, out_size=(160, 96),
                                        clean_table_bg=False)
        cleaned = crop_oriented_top_texture(rect, fp, table_cm, px_per_cm, out_size=(160, 96),
                                            clean_table_bg=False,
                                            occluder_polygons_world=[occluder])
        # 原裁剪中心应保留粉色像素；修补后中心应回到深灰底面
        self.assertGreater(float(raw[48, 80, 2]), 150.0)
        self.assertLess(float(cleaned[48, 80, 2]), 140.0)
        self.assertLess(abs(float(cleaned[48, 80].mean()) - 90.0), 25.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)