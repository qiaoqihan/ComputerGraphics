"""23 组《作业1：桌面场景生成》B 部分：算法与场景管线。

模块划分：
- homography : 桌面四角单应性，俯拍照片 <-> 桌面平面真实坐标（cm）
- camera     : view1 四角 solvePnP，换算为 Dandelion 相机参数 + 重投影误差
- detect     : YOLOv8 检测/分割 + 交互补标结果合并
- layout     : 2D 框 -> 真实底面尺寸/朝向，贴地/堆叠/防碰撞约束
- procedural : 规则物体程序化带 UV 的 OBJ/MTL/PNG 生成
- asset_norm : 外部（Tripo/混元）OBJ 的减面、坐标系归一化、重导出
- textures   : 俯拍桌面校正、俯视纹理裁切、斜视图四边形裁图
- export_scene: 导出 Dandelion 场景目录（metadata.json + OBJ/MTL/PNG）
- visualize  : 过程可视化（检测框、俯视布局图、重投影图等）
- validate   : 场景结构与布局约束校验
- annotate   : OpenCV 交互标注（四角、补标框、yaw、纹理四边形）
"""

__version__ = "1.0.0"