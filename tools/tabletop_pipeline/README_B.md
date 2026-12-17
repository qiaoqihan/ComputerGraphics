# 桌面场景生成管线（B 部分：算法与管线）

> 对应《23 组 - 桌面场景生成方案与分工.md》中成员 B 的交付：
>
> `tools/tabletop_pipeline/`
> 目标平台：Dandelion 2.0.0（Windows + MSVC + C++20）。
> 本文件说明依赖、目录约定、完整操作流程、算法与验证数据；拿到 C 的实拍照片与原始资产后可直接照第 4 节执行。



***

## 1. 交付内容



| 能力                    | 实现位置                                                                                                                                        | 说明                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 俯拍桌面四角单应性校正           | `homography.py`                                                                                                                             | `top.jpg` 四角 → 桌面世界平面 (X,Z) cm；输出 `top_rectified.png` 与 H 矩阵                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| YOLOv8 检测 / 实例分割      | `detect.py`                                                                                                                                 | 本地权重 `yolov8n-seg.pt`（优先）/`yolov8n.pt`；**默认&#x20;**`imgsz=1280`（`--imgsz` 可调），显著改善大俯拍图中显示器 / 键盘召回；COCO → 组内语义（如 `tv→monitor`、`potted plant→plant`）；分割 mask 多边形给真实轮廓（世界坐标 `mask_polygon_world` 还用于贴图背景修复）                                                                                                                                                                                                                                                                                            |
| 人工交互补标                | `annotate.py`                                                                                                                               | 桌面四角、2D 框、**物体轮廓多边形（**`poly`**/**`add-poly`**，参考实例 mask 工作流）**、yaw、尺寸覆盖、纹理四边形（如屏幕）、相机验证点；交互点击 + 非交互命令行两种方式                                                                                                                                                                                                                                                                                                                                                                                          |
| 2D 框 / 轮廓 → 真实底面尺寸与朝向 | `layout.py` + `geometry.py` + `homography.py` + `silhouette_fit.py` + `pose_render_fit.py`                                                  | 单应映射；对有 yaw 的轴对齐框用 `A,B` 联立反解 OBB 长宽；yaw 四邻域归一化（width≥depth，局部 X 为长边）；**鼠标 / 椭圆等掩膜物体用轻量 DRO 轮廓模板 IoU + 边缘距离拟合**；**弯曲物体（香蕉）把实际程序化网格沿 +Y 正交投影为多连通轮廓再做 360° yaw 扫描**；**带 mask 多边形 + 顶视贴图的外部资产用俯视渲染 - 对比（轮廓 IoU + 边缘 Chamfer+RGB 外观）精修 yaw / 尺寸 / 中心**；**轮廓拟合升级为 2× 超采样 4-bit 定点亚像素轮廓 + 软覆盖率 IoU + 距离场双线性采样 + Nelder-Mead 连续位姿精修**                                                                                                                                                                      |
| 贴地 / 堆叠 / 防碰撞 / 边界    | `layout.py`                                                                                                                                 | `on_top_of` 递归求 base\_y（移动支撑物带动上方物体）；SAT 分离轴 + 最小穿透轴推开（考虑边界可行性）；桌面边界夹取；**圆形瓶 / 杯按圆直径统一足迹，盆栽碰撞 / 贴边只用花盆底座（叶片可探出）**                                                                                                                                                                                                                                                                                                                                                                                   |
| view1 相机对齐            | `camera.py`                                                                                                                                 | 桌面四角 `solvePnP(IPPE)` 两解按重投影误差 + 相机在桌面上方 + +Z 侧选解；输出 Dandelion `main_camera`，含重投影误差、roll 误差、留出验证点误差                                                                                                                                                                                                                                                                                                                                                                                                 |
| 单视图度量与遮挡角恢复           | `metrology.py` + `run_pipeline.py` + `layout.py`                                                                                            | 只有桌面物理尺寸已知时，用桌面四角位姿把 view1 的底面 / 顶面像素反投影为 cm 高度、宽度与朝向；矩形桌面只标注 3 个角（或 4 项中 1 项为 `null`）时用 P3P 位姿先验恢复被遮挡第 4 角，斜拍退化时退回仿射平行四边形补角                                                                                                                                                                                                                                                                                                                                                                        |
| 圆形桌面支持                 | `circle_table.py` + `homography.py` + `layout.py` + `procedural.py` + `textures.py` + `annotate.py`                                          | 圆形桌面用桌沿椭圆标注（`top_circle` / `view1_circle`）：5+ 点最小二乘拟合椭圆或直接给中心 + 半轴；俯拍用椭圆反解 4 自由度针孔相机位姿（roll=0 规范）得到透视单应校正，失败时回退仿射椭圆归一化；view1 用圆周边界点重投影反解相机位置；布局按 4 角是否都在圆内做 POCS 夹取与防碰撞；程序化圆桌（圆盘 + 倒角侧壁 + 中柱圆盘底座 / 四腿）；桌面贴图清理限制在圆盘内采样                                                                                                                                                                                                                      |
| 规则物体程序化 OBJ/UV        | `procedural.py` + `obj_writer.py`                                                                                                           | desk（倒角桌板 + 4 腿）、laptop（倒角底座 + 边框屏幕 + 转轴）、**book（精装硬壳书：上下封面悬挑 + 内缩书芯 + 圆弧书脊）**、phone/box/tissue\_box（倒角盒体 + 分材质侧面 + 抽纸曲面）、mouse（超椭圆圆顶 + 滚轮）、**monitor（底座 + 立柱 + 倾斜屏；屏幕宽度按高度与&#x20;**`screen_aspect`**&#x20;推导，俯视足迹只表示底座）、keyboard（倒角底座 + 3D 键帽）、plant（圆台盆 + 盆土 + 15 片叶片）、banana（默认 2 根错位成串的月牙弯曲网格，**`banana_count`**&#x20;可调 1\~4）、mug（内腔 + 杯口 + 把手）、vase（收颈翻口 + 内腔的旋转体花瓶）、drawer\_box（按实拍还原的三层塑料收纳盒：上层浅金、中下层橙红，近平面板 + 居中的白色方形小标签，**`drawer_count`**&#x20;可调）**、cylinder/ellipsoid；带 Atlas 贴图 / 纯材质 |
| 实拍照片裁图作为贴图            | `textures.py`                                                                                                                               | 顶面按 footprint 从校正俯视图裁切；**带实例 mask 时做边界带离群色剔除 + Telea inpaint + 核心色收敛（参考 TabletopGen 实例 mask 提取 / 遮挡修复）**；**无 mask 的人工补标裁剪用整张俯视图 k-means 桌面主色（Lab）清理边界连通木色背景并 inpaint**；屏幕等斜视面从照片按四边形透视裁切；侧面按物体类型生成书页切口 / 金属中框 / 渐变纹理                                                                                                                                                                                                                                                                                |
| 桌面纹理去残影 / 重铺木纹        | `textures.py`（`build_tabletop_cleanup_mask` / `synthesize_clean_tabletop` / `_quilt_wood_grain` / `_detect_plank_seams`）+ `run_pipeline.py` | 参考 TabletopGen 先把物体从桌面图移除再作为桌纹理的做法：把 YOLO mask、人工框 / 轮廓、`texture_quads`、布局足迹统一投影到校正俯视图生成物体掩膜（低饱和浅色桌面再叠加颜色补充兜住视差漏框）；**高频木纹用 Efros-Freeman Image Quilting 从干净木面随机采多块样本、按重叠区 SSD 选块并用动态规划最小误差边界切割缝合**，横向拼板缝作为结构层检测、从样本中剥离后连续重绘；搭配稳健四次多项式拟合低频照明，消除物体 / 阴影残影与镜像平铺的明显周期；干净木面不足时回退镜像平铺或原图                                                                                                                                                                                                                  |
| 外部 OBJ 减面与归一化         | `asset_norm.py`                                                                                                                             | trimesh 读入（OBJ/GLB/PLY），Z-up 自动转 Y-up，可选 yaw 补偿；`up_axis:"AUTO"`**&#x20;枚举 24 个 Y-up 右手旋转并按目标尺寸语义 / 薄物体规则自动轴对齐**；**带贴图资产用 "最近表面点 + 重心坐标"UV 重投影保 UV 减面**；XZ 居中、底 y=0、长边定尺度                                                                                                                                                                                                                                                                                                                           |
| Dandelion 场景导出        | `export_scene.py`                                                                                                                           | `metadata.json`（`camera/main_camera/lights/groups`）+ `00_desk.obj/.mtl/_tex.png` + `01_xxx...`；1 单位 = 10 cm                                                                                                                                                                                                                                                                                                                                                                                         |
| 过程可视化与定量报告            | `visualize.py` + `preview.py` + `run_pipeline.py`                                                                                           | 校正图、检测图、俯视布局图、相机重投影图、布局叠加图、验证点误差图、**图集贴图预览、带贴图的软件光栅预览图（2×2 SSAA + 平滑顶点法线 + 双线性贴图采样 + 读取 MTL Ks/Ns 的 Blinn-Phong 高光 + 切空间 Bump Mapping + Schlick Fresnel 解析环境反射 + 主光正交 Shadow Map / PCSS 接触硬化软阴影 + 半球 SSAO 环境光遮蔽）**；`camera_metrics.json/layout_report.json/validation.json`                                                                                                                                                                                                                         |
| 场景自检                  | `validate.py`                                                                                                                               | 按 Dandelion 源码加载逻辑检查 metadata、OBJ 网格名与 `objects_info` 键对应、材质名非 `DefaultMaterial`、`map_Kd` 贴图存在、四元数单位长度、布局碰撞等                                                                                                                                                                                                                                                                                                                                                                                        |
| 测试                    | `tests/test_math.py`、`tests/make_synth_scene.py`                                                                                            | **35 项**数学 / 管线单测（第 14 轮 32 项 + **圆形桌面椭圆拟合 / 斜拍与俯拍位姿单应 / 圆形边界布局 / 圆盘贴图清理 / 圆桌网格 3 项**；含 UV 保真减面、mask / 桌面主色贴图清理、**Image Quilting 最小误差边界与拼板缝连续重建**、**桌面纹理去残影木纹合成**、7 种新增程序化形状含 vase/drawer\_box、圆形 / 盆栽碰撞足迹、人工轮廓优先级、轮廓拟合与遮挡掩膜 yaw 修正、**弯曲网格轮廓拟合**、**亚像素小数位姿轮廓精修**、**俯视渲染 - 对比旋转恢复**、**外部资产自动轴对齐**、**精装书几何拆件与曲面网格加密**、**Blinn-Phong 预览材质解析**、**Shadow Map + PCSS 遮挡 / 受光与接触硬化测试**、**SSAO 半球遮蔽测试**、**贴图高度场梯度与 Fresnel 环境高光测试**、**3 角点 P3P 补全 / 平行四边形补角与单视图高度 / 足迹度量**、monitor 屏幕 / 底座解耦）；合成两套场景端到端回归                                                                       |

**模块依赖关系**：`run_pipeline → prepare（homography/detect/visualize）→ build（layout → textures/procedural/asset_norm → camera → export_scene → validate）`；`annotate` 独立读写 `annotations/<scene>.json`。



***

## 2. 目录与产物约定



```
<工作根>/                                 # 建议 D:\Documents\ComputerGraphics\TabletopHW
├─ 01_采集与原始资产/
│  ├─ <scene>/top.jpg                     # 俯拍照片，含完整桌面四角
│  ├─ <scene>/view1.jpg                   # 斜 45° 主视角照片，含桌面四角（可选，无则用兜底相机）
│  ├─ <scene>/view2.jpg                   # 另一角度（展示用，管线不强依赖）
│  ├─ <scene>/objects_spec.json           # 物体清单/规格/尺度依据（见第 6 节）
│  ├─ annotations/<scene>.json            # 标注文件（annotate 工具读写）
│  └─ assets_raw/<name>/xxx.obj,.mtl,.png # C 提供的 Tripo/混元原始资产（带漫反射贴图）
├─ 02_导出场景与过程图/
│  ├─ <scene>/metadata.json               # Dandelion 场景元数据
│  ├─ <scene>/scene_build_report.json     # 导出明细（面数/纹理/警告）
│  ├─ <scene>/00_desk.obj/.mtl/_tex.png   # 桌面
│  ├─ <scene>/01_<id>.obj/.mtl/[_tex.png] # 各物体（编号按 objects_spec 顺序）
│  └─ <scene>_process/                    # 过程可视化与定量指标（见第 8 节）
├─ work/<scene>/                          # 中间结果（俯视校正、检测、布局、相机、校验 JSON）
├─ models/yolov8n-seg.pt, yolov8n.pt      # 本地 YOLO 权重
└─ tools/tabletop_pipeline/               # 本管线源码
```

命名规则：网格名 / 文件名清洗为小写字母数字下划线（`sanitize_mesh_name`）；`metadata.groups[].filename`、OBJ 的 `o/g <mesh_name>`、`objects_info` 键三者一致；MTL 中 `newmtl <mesh>_mat`、`map_Kd <stem>_tex.png`（相对同目录）。



***

## 3. 环境与依赖



* Python 3.12（本机 `D:\PythonSource\py312\python.exe`）；Windows 11 + PowerShell。

* 安装依赖：



```
& 'D:\PythonSource\py312\python.exe' -m pip install -r tools\tabletop_pipeline\requirements.txt
```



* 实测版本：numpy 2.5.4 /opencv-python 5.1.0.95 / Pillow 13.0.0 /matplotlib 3.11.2 /trimesh 5.2.5 /fast-simplification 0.2.0 /scipy 1.18.1 /ultralytics 8.4.244 /torch 2.14.1+cu130。

* 运行前设置模块路径：



```
$env:PYTHONPATH = 'D:\Documents\ComputerGraphics\TabletopHW\tools'
```



* 权重：优先本地 `models/yolov8n-seg.pt`（分割 mask 可给出更准轮廓与 yaw）；其次 `models/yolov8n.pt`。ultralytics 自动联网下载在部分网络会 SSL 失败，请手动下载权重放到本地或 `--model <路径>`。

* 中文路径：图像读写统一走 `io_utils.imread_unicode/imwrite_unicode`，不要绕过直接 `cv2.imread`。



***

## 4. 快速开始（拿到实拍照片后照此执行）

以 `main_desk` 为例，`generalize_desk` 换场景名即可（同一套脚本）：



```
$env:PYTHONPATH = 'D:\Documents\ComputerGraphics\TabletopHW\tools'
$py = 'D:\PythonSource\py312\python.exe'
$root = 'D:\Documents\ComputerGraphics\TabletopHW'

# 0) 初始化目录模板（自动生成 objects_spec.json 模板与 annotations/<scene>.json，已有则不覆盖）
& $py -m tabletop_pipeline.run_pipeline --root $root init --scene main_desk --table 120,60,3

# 1) 把 top.jpg / view1.jpg / view2.jpg / objects_spec.json 放入 01_采集与原始资产/main_desk/

# 2) 标注桌面四角（交互点击，顺序：图像左上/右上/右下/左下；或 set-corners 非交互）
& $py -m tabletop_pipeline.annotate --root $root corners --scene main_desk --image top
#    view1 四角（相机对齐必需；漏标 1 个角可只点 3 个角并用 set-corners --missing 指定缺失序号，或把该角写成 null 后设 top_missing_corner/view1_missing_corner）
& $py -m tabletop_pipeline.annotate --root $root corners --scene main_desk --image view1

# 3) YOLO 检测 + 俯视校正
& $py -m tabletop_pipeline.run_pipeline --root $root prepare --scene main_desk

# 4) 对未识别/不准确的物体人工补标（先看 02_导出场景与过程图/main_desk_process/02_detections.jpg）
& $py -m tabletop_pipeline.annotate --root $root box --scene main_desk --id tissue_box --label tissue_box
#    不规则物体/相邻物体粘连时可用轮廓多边形（比 2D 框更贴合，还可作为贴图清理 mask）：
& $py -m tabletop_pipeline.annotate --root $root poly --scene main_desk --id tissue_box --label tissue_box
#    填写/修正朝向（度，绕 +Y，局部 +X 长边方向）与尺寸（可选）：
& $py -m tabletop_pipeline.annotate --root $root yaw --scene main_desk --id laptop --deg 8
& $py -m tabletop_pipeline.annotate --root $root size --scene main_desk --id book1 --cm 21,14.8
#    斜视面纹理（如笔记本屏幕），从 view1 点击四边形：
& $py -m tabletop_pipeline.annotate --root $root quad --scene main_desk --name laptop_screen --src view1

# 5) 布局求解 + 相机 solvePnP + 导出场景 + 过程图 + 校验
& $py -m tabletop_pipeline.run_pipeline --root $root build --scene main_desk
#    或 直接 prepare 后再 build；也可一条命令（YOLO 路径）：
#    & $py -m tabletop_pipeline.run_pipeline --root $root all --scene main_desk

# 6) 单独复核导出目录（返回 0=PASS）
& $py -m tabletop_pipeline.run_pipeline --root $root validate --scene main_desk
```

无 YOLO 环境（如仅人工补标 / 合成自测）在 `prepare/all` 加 `--no-yolo`；检测默认推理分辨率 `--imgsz 1280`（大图可试 1600，CPU 显存有限时可降回 960/640）；全部检测不到时可在 `objects_spec.json` 给 `fallback_position_cm`/`fallback_footprint_cm` 兜底，或全部用 `manual_boxes`。

**圆形桌面流程（第 15 轮新增）**：初始化时加 `--table-shape circle --table 120,120,3`（或在 `objects_spec.json` 写 `"table_shape": "circle"` 与 `"table_diameter_cm": 120`），桌沿不再标四角，而是标椭圆：

```
# 交互沿桌沿点 8~12 个点（顶视图 / view1 各一次；写入 top_circle / view1_circle 并自动设 table_shape=circle）
& $py -m tabletop_pipeline.annotate --root $root circle --scene circle_desk --image top
& $py -m tabletop_pipeline.annotate --root $root circle --scene circle_desk --image view1
# 或非交互：--ellipse "cx,cy,ra,rb,angle" / --center "cx,cy" --radius r（仅正圆）/ --points "x,y;x,y;..."
& $py -m tabletop_pipeline.annotate --root $root set-circle --scene circle_desk --image top --ellipse "800,600,420,410,12"
```

圆形桌面绕 Y 轴旋转对称，单张圆桌椭圆无法确定 view1 相机相对俯拍图坐标的方位角：默认假设 view1 从俯拍图下边缘（+Z 前侧）拍摄（`azimuth_deg=0`），实际斜侧拍摄时可在 annotations 或 spec 写 `view1_camera_azimuth_deg`（俯拍倾斜方向可用 `top_camera_azimuth_deg`）。

**关键提示（实拍标注）**：高角度照片存在透视视差，桌面上的高物体（纸巾盒、水杯、盆栽、叠盒）顶部远离底部投影。**人工补标框请框 “与桌面接触的底面轮廓”，不要把物体竖起的部分 / 高度全框进去**，否则映射到桌面平面的 footprint 会明显偏大并触发防碰撞大位移警告。若 `layout_report.json` 出现 `needs_review`，先检查 03\_layout\_topview.png 的底面框尺寸。

标注 CLI 子命令一览：



| 子命令                                  | 作用                                                                                                            |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------- |
| `corners` / `set-corners`            | 交互点击 / 命令行写入桌面四角（`--image top\|view1`）                                                                        |
| `circle` / `set-circle`              | 圆形桌面：交互沿桌沿采点 / 命令行写入椭圆（`--image top\|view1`，`--ellipse cx,cy,ra,rb,angle` 或 `--center cx,cy --radius r` 或 `--points "x,y;..."`），自动设 `table_shape=circle` |
| `box` / `add-box`                    | 交互 / 命令行补标 2D 框（`--id --label --bbox "x1,y1,x2,y2" [--yaw]`）                                                  |
| `poly` / `add-poly`                  | 交互（左键沿轮廓点击、Enter 闭合）/ 命令行补标轮廓多边形（`--id --label --points "x,y;x,y;..." [--yaw]`，写入 `manual_polygons`，优先级高于人工框） |
| `yaw` / `size` / `quad` / `set-quad` | 设置朝向 / 底面尺寸 \[长，宽] cm / 斜视面纹理四边形                                                                              |
| `eval`                               | 添加 view1 重投影验证点（`--name --xy --world-xz --y`；与布局物体独立的点最可靠）                                                    |
| `show`                               | 打印当前 annotations 摘要（JSON）                                                                                     |



***

## 5. 坐标系与单位约定（与 Dandelion 对齐）



1. **内部计算全部用 cm**；导出除以 10，**1 Dandelion 单位 = 10 cm**。

2. 世界系：**+Y 朝上**；桌面顶面 **y=0**、中心 (0,0,0)；桌面长边沿 X（X∈\[-W/2,W/2]），短边沿 Z（Z∈\[-D/2,D/2]）；**+Z 指向 view1 相机**。

3. 物体局部系：底面中心在原点；**+Z 为物体正面**；**局部 X 为长边**（归一化后恒有 `width ≥ depth`，若原始 depth>width 则交换并把 yaw 减 90°，再取 `norm_angle_90` 到 (-90,90]）。

4. yaw θ 绕 +Y 右手系：局部 +X 在世界 (X,Z) 平面的方向为 `(cosθ, -sinθ)`，`local_to_world_xz = (cx + lx·cosθ + lz·sinθ, cz - lx·sinθ + lz·cosθ)`。

5. 四元数（Eigen 顺序 `[x,y,z,w]`）：纯 yaw 为 `[0, sin(θ/2), 0, cos(θ/2)]`。已核对 Dandelion `model = T·Rx·Ry·Rz·S`：四元数转 3×3 经 `rotation_matrix_to_euler_zyx` 再 `Rx·Ry·Rz` 在 -170°\~170° 与 `Ry(θ)` 完全一致（误差 0）。

6. 桌面四角顺序：图像上为 TL/TR/BR/BL；对应世界 `(-W/2,-D/2),(W/2,-D/2),(W/2,D/2),(-W/2,D/2)`；view1 中即远左 / 远右 / 近右 / 近左。

7. 导出 `metadata.json` 每个 group 的 `objects_info[mesh]`：`center=[cx, base_y, cz]/10`，`rotation=[0,sin(yaw/2),0,cos(yaw/2)]`，`scaling=[s,s,s]`（程序化物体为 1；外部资产已按真实 cm 归一化缩放，故同样为 1）。灯光 / 相机位置也除以 10。



***

## 6. `objects_spec.json` 字段说明



```
{
  "scene": "main_desk",
  "table_cm": [120, 60, 3],
  "table_height_cm": 75,
  "scale_reference": "卷尺实测桌面 120.0×60.0 cm",
  "camera": {"focal_mm_35": 26.0},
  "max_faces_per_object": 12000,
  "lights": [ ... 可选，覆盖默认三点光 ... ],
  "objects": [
    {
      "id": "laptop", "label": "laptop",
      "source": "procedural", "shape": "laptop",
      "thickness_cm": 1.8, "screen_height_cm": 20.3, "screen_tilt_deg": 15,
      "textures": {"top": "auto", "screen": "quad:laptop_screen"},
      "yaw_deg": 8, "scale_basis": "2D 框 + 俯拍单应性映射"
    },
    {
      "id": "mug", "label": "mug", "source": "tripo3d",
      "model_file": "assets_raw/mug/mug.obj", "up_axis": "Y",
      "asset_yaw_offset_deg": 0, "height_cm": 9.5,
      "scale_basis": "俯拍 2D 框长边定尺度"
    },
    {
      "id": "book2", "label": "book", "source": "procedural", "shape": "book",
      "thickness_cm": 2.2, "on_top_of": "book1"
    }
  ]
}
```



* `source` 含 `model_file` 且非 `procedural` 即按外部资产处理（高 / 深度比例取 `inspect_asset_dims` 的 `aspect_height_over_long`，若与检测深度相差 > 20% 则取较大 depth 并警告）。

* 常用可选字段：`size_cm:[w,d]`、`width_cm`、`depth_cm`、`height_cm`、`position_cm:[x,z]`、`yaw_deg`、`detection_index`、`match_labels`、`material:{color,ks,ns}`、`textures:{top:"auto"|"default"|"quad:<name>"|path, screen/front:...}`、`allow_texture_drop_on_decimate`、`max_faces`、`fallback_position_cm`、`fallback_footprint_cm`。

* 桌面形状可选字段（圆形桌面）：顶层 `table_shape: "rect"|"circle"`、`table_diameter_cm`（优先于 `table_cm[0]`）、`desk_leg_style: "pedestal"|"legs"`（圆桌默认单柱圆盘底座）、`desk_segments`（桌面圆周分段，默认 96）、`top_camera_azimuth_deg` / `view1_camera_azimuth_deg`（圆形桌面相机绕 Y 方位角，默认 0）。圆形时内部归一化 `table_cm=[D,D,T]`；若同时给不等长宽且无直径，会取最大边并给出警告。

* 显示器专用可选字段（参考 TabletopGen 的尺寸轴 / 支撑足迹分离）：俯视足迹 `width/depth` 表示底座，屏幕宽度默认按屏幕高度 × `screen_aspect`（默认 `1.777...` 即 16:9）推导；可用 `screen_width_cm` 直接覆盖，用 `screen_tilt_deg` 覆盖后倾角（默认 6°）。例如 34 cm 高、16:9 的显示器屏幕自动约 50.8 cm 宽，而底座仍保持俯视测得的约 20 cm，不会撑大碰撞足迹。

* 程序化 `shape`：`desk / laptop / book / phone / tissue_box / cylinder / ellipsoid / mouse / monitor / keyboard / plant / banana / mug / vase / box / drawer_box`；缺省按 label 关键词推断（`infer_shape`：`monitor/tv/显示器`→monitor、`keyboard/键盘`→keyboard、`potted plant/plant/盆栽`→plant、`banana/香蕉`→banana、`mug/cup/杯`→mug、`mouse`→mouse、`vase/bottle/jar`→vase、`drawer/storage_box/收纳/抽屉`→drawer\_box），显式 `shape` 优先。默认高度表 `DEFAULT_HEIGHTS_CM`：laptop 2.0 (+screen\_h・cos tilt)、book 2.0、phone 0.8、tissue\_box 9.0、mug 9.5、mouse 3.5、monitor 32.0、keyboard 1.8、plant 18.0、banana 3.5、vase 16.0、drawer\_box 13.0、default 5.0；ellipsoid 用 `height_cm` 或默认 5.0。

* 程序化形状可选字段：`drawer_count`（drawer\_box 抽屉层数，默认 3）、`layer_colors`（drawer\_box 每层 RGB 列表，覆盖默认上层浅金 / 中下层橙红）、`banana_count`（香蕉根数，默认 2，范围 1\~4）、`textures.top`（`quad:<name>` 指向 `annotations.texture_quads` 的实拍四边形，适合纸巾盒 / 收纳盒顶面）、`material:{color,ks,ns}` 覆盖默认色 / 高光。`spec.clean_desk_texture`（默认 `true`）控制是否启用桌面纹理去残影重铺。



***

## 7. 算法说明

### 7.1 俯拍单应性与校正俯视图



* 将图像四角 (u,v) 与桌面世界角点 (X,Z) 做四点归一化 DLT，得 3×3 单应矩阵 `H_img_to_world`，满足 `[X',Z',w]^T = H·[u,v,1]^T`，`(X,Z)=(X'/w, Z'/w)`（`homography.py`）。

* 用 `cv2.warpPerspective` 反向映射生成正交俯视图 `top_rectified.png`（默认 8 px/cm，120×60 cm → 960×480 px）；像素与桌面平面坐标线性对应（`table_plane_to_rectified_pixel`）。

* 检测框 / 分割轮廓经 H 映射到桌面平面，得到世界坐标系下的 AABB（`bbox_to_world_footprint`）或凸包最小外接矩形（`polygon_to_world_footprint`，给出中心、长宽与初始 yaw）。

* **圆形桌面（第 15 轮）**：`circle_table.py` 把桌沿点 / 椭圆标注规范为 `{center_px, semi_axes_px[a≥b], angle_deg}`：≥5 点用 `cv2.fitEllipse` 做代数最小二乘，3~4 点退回圆拟合，也支持直接给中心 + 半轴。仿射椭圆归一化 `M = R(φ)·diag(R/a, R/b)·R(-φ)` 把椭圆映射为标准圆（保留图像朝向），可快速得到边界完全贴合的俯视校正；由于仿射不保持圆内点的透视关系，管线优先用椭圆反解针孔相机位姿：固定 roll=0 与注视点横向坐标 `T_x=C_x`（规范图像右≈世界 +X、图像下≈世界 +Z），以 4 参数 `[C_x,C_y,C_z,T_z]` 最小化圆周采样点（56 点）投影到观测椭圆的法向距离，`scipy.least_squares(loss="soft_l1")` 多起点搜索并按方位角旋转回世界；成功（平均边界误差 ≤4 px）时用位姿单应校正，俯拍近圆椭圆病态或拟合失败时回退仿射归一化，过程图记录 `method=circle_ellipse_pose|circle_ellipse_affine`。

### 7.2 2D 框 + yaw 反解真实底面尺寸

轴对齐检测框映射到桌面后的世界 AABB 边长为 A、B。对已知 yaw θ 的旋转矩形（宽 w、深 d）：

$ 
A = w|\cos\theta| + d|\sin\theta|,\qquad
B = w|\sin\theta| + d|\cos\theta|
 $

当 $c^2-s^2 \neq 0$（$|Î¸| \mod 90Â° < 44Â°$，避开 45° 病态）时反解：

$ 
w = \frac{cA - sB}{c^2 - s^2},\qquad
d = \frac{cB - sA}{c^2 - s^2},\qquad c=|\cos\theta|,\ s=|\sin\theta|
 $

仅当来源为 bbox/manual、无显式 `size_cm` 且解在合理范围（0.5 \~ 1.2・max (A,B)）时采用，并在 `measured_from` 记录 `+yaw_aabb_solve`。这样不依赖高精度 mask 也能得到物体真实底部长宽（合成自测恢复 21.0×14.8 cm 等，误差 < 0.01 cm）。

### 7.3 检测 + 人工补标融合与布局求解



* 优先级：人工 `manual_polygons`（按 id/label 匹配，来源 `manual_mask`）> 人工 `manual_boxes` > `detection_index` 指定 > YOLO 语义匹配（置信度最高、未占用）> `position_cm`/spec 兜底 > 桌面中心占位并标 `needs_review`。

* 检测有 `mask_polygon` 时优先用 mask 轮廓；若足迹异常偏大（>0.9・W 或 ≤1 cm）则退回 bbox。人工轮廓与 YOLO mask 一样会写入 `mask_polygon_world`，直接传给贴图清理阶段，避免把相邻物体或桌面裁进顶面纹理。

* **掩膜轮廓拟合（**`silhouette_fit.py`**，参考 TabletopGen DRO 的 silhouette IoU + 边缘距离损失）**：对 `mouse/ellipse/ellipsoid` 等可解析顶视轮廓的形状，在世界平面把程序化轮廓模板（鼠标超椭圆指数 2.6）栅格化，与实例掩膜计算 IoU 和轮廓点到目标边界的平均距离；以最小外接矩形与掩膜 PCA 长轴为两个 yaw 初值，由粗到细搜索 `(cx, cz, yaw, width, depth)`。仅在 IoU 提升 ≥0.004 时采用，结果写入 `layout_report.json` 的 `silhouette_fit`（before/after IoU、边缘距离、yaw、宽深），`measured_from` 追加 `+silhouette_fit`。

* **实际网格正交投影轮廓拟合（TabletopGen DRO 渲染轮廓思路）**：`mesh_silhouette_contours` 把程序化 / 外部三角网格沿 +Y 正交投影取外轮廓（归一化到 \[-0.5,0.5]，保留多连通分量）；`refine_mask_footprint(..., mesh_contours=...)` 对多轮廓栅格化评分，做全 360° 粗 yaw 扫描（8° 步长）与尺度 `[0.80, 1.15]`、中心精修。`layout.py` 对 `shape=="banana"` 且有 mask / 人工轮廓时，用 `build_object` 构建双根香蕉**实际网格**（含 `banana_count` 与高度）提取轮廓后拟合；解析模板 mouse/ellipse 分支保持原行为并在指标中标记 `template: mesh|analytic`。

* **俯视渲染 - 对比旋转估计（**`pose_render_fit.py`**，TabletopGen&#x20;**`estimate_rotation_single_obj`**&#x20;的纯 numpy/cv2 轻量版）**：对外部资产且有 mask 多边形 + 校正俯视贴图，用正交俯视 z-buffer 光栅器渲染候选 yaw 的轮廓 mask 与 UV 贴图彩色图；损失 = 轮廓 IoU 惩罚 + 双向边缘 Chamfer（cm）+ 逐通道归一化 RGB L1 外观项，并自动探测贴图 v 轴翻转。360° 粗扫（15° 步长）NMS 保留最多 8 候选，对候选做贴图外观评分与局部 yaw（5°/2.5°/1°）、尺度、中心精修，仅当完整评分提升 ≥0.012 才写回 `center/width/depth/yaw`，结果写入布局条目的 `render_fit` 字段（`measured_from` 追加 `+render_fit`），不依赖 pytorch3d/LPIPS。

* 贴地 / 堆叠：`base_y = max(支撑物 base_y + height)`（递归处理链；循环引用报 warning）；移动支撑物时子物体同步平移。

* 防碰撞：桌面平面内 OBB-SAT 求最小穿透轴与深度；仅当两物体竖直区间重叠 >0.05 cm 才判碰撞（叠放自然豁免）。每次穿透 >0.02 cm 时沿最小穿透轴推开设 0.03 cm 间隙：若双方各退一半都会留在桌内则对称推开；否则只移动能留在桌内的一方；若双方都被边界卡住则不反复推挤，记录 warning 留给最终检查报告（防止 “推开 - 边界夹回” 死循环，最多 80 轮）。

* **有效底座足迹（**`collision_width_cm`**&#x20;/&#x20;**`collision_depth_cm`**）**：圆形容器（`cylinder/mug/vase`）按圆直径统一 X/Z 足迹，`vase` 半径同时限制为 `min(0.5·min(width,depth), 0.58·height)`，避免人工框把圆瓶拉成扁矩形；程序化盆栽视觉叶展保持原尺寸，但防碰撞与桌面边界夹取只使用花盆底座（`0.60·min(width,depth)` 的方形足迹），叶片允许自然探出桌沿 / 与邻近物体轻微遮叠。布局报告与 build 报告均输出碰撞足迹。

* 圆形足迹统一还会同步更新 `proc_dims.radius`，导出网格的直径与布局 footprint、碰撞框一致，避免 “网格缩小但碰撞仍按大框推挤”。

* 边界：矩形桌面用 AABB 夹到桌面内（margin 0.4 cm）；**圆形桌面（第 15 轮）**用 `footprint_inside_circle` 检查四个底面角点是否都在半径 `D/2−margin` 的圆内，`clamp_inside_circular_table` 把这些角点约束投影成 POCS 凸集迭代（最多 160 轮），逐步把中心推向圆内直到四角全部满足，而不是简单套用矩形 AABB；防碰撞推开时的「能否留在桌内」判断也走圆盘足迹。底面尺寸超过可用圆直径（`0.5·hypot(w,d) > R_eff`）的异常物体仅把中心径向夹回圆内并提示检查视差 / 标注。

* 最终 `<0.05 cm` 穿透由 `validate.py` 报 error，`>0.05 cm` 不存在即为收敛。

### 7.4 view1 相机对齐（solvePnP）



* 已知桌面四角世界坐标 `(X,0,Z)` 与其在 view1 的像素坐标，内参来自相机配置（`camera.focal_mm_35` 或 `fx_px`）或 EXIF（无则按 26 mm 等效焦距估算；`fov_y = 2·atan(H_px/(2fy))`）。

* 用 `cv2.solvePnPGeneric(SOLVEPNP_IPPE)` 求共面四点两解，按「重投影误差 + 相机在桌面上方且俯视 + 相机在 +Z 侧」评分选优；失败则回退 `SOLVEPNP_ITERATIVE`。

* 输出 `metadata.main_camera/camera`：`position = C_cm/10`，朝向用 `target = position + look·5`（单位 10 cm）；`near/far` 按桌面四角到相机距离计算；`aspect_ratio` 取 view1 实际宽高比。

* 指标：四角重投影误差（mean/rmse/max）、与 Dandelion `right=up×inv_dir` 约定比较的 roll 误差、留出验证点 `eval_points` 误差（关键点：**验证点必须是独立于四角、带世界坐标的点击点**）。

* 无 `view1_corners` 时使用兜底相机（`pos=[0, max(9,du·1.35), max(12,du·2.1+2)]`，fov 55°，看向桌面中心），不伪造重投影指标。

* **圆形桌面 view1 相机（第 15 轮）**：只有 `view1_circle` 时同样走 `solve_circle_camera_pose(prefer="oblique")`：由椭圆半轴比估计俯仰角，4 参数最小化 56 个圆周世界点投影到观测椭圆的边界误差（`soft_l1`，多起点，平均 <0.35 px 提前停止）；求解后按 `view1_camera_azimuth_deg` 绕 Y 旋转相机位置与姿态，再以世界 +X/+Z 轴重算 Dandelion 相机朝向与 `right/up`。输出与矩形标定兼容的 `camera.json` 字段，另写 `calibration_type="circle_ellipse_roll0"`、`boundary_errors_px`、观测 / 预测椭圆参数、`azimuth_deg`；`camera_metrics.json` 中对应记录。已验证合成斜拍 / 俯拍 1600×1200 (f=26 mm 等效) 相机位置恢复误差 < 0.001 cm、边界重投影误差 < 0.001 px（端到端 circle_desk 合成场景 0.000 px）。

### 7.5 程序化 OBJ / UV / 实拍贴图（已做外观增强）



* 每个程序化物体生成三角网格与 UV，图集 Atlas 统一为 1536×512（桌面为 `top_w+256`×1024，鼠标为 1024×512）：


  * **顶面** 768×512：从校正俯视图按物体 footprint 裁切（`top:"auto"`）或实拍裁图 / 默认纹理；

  * **侧面** 256×512：按物体类型生成，不再是一块纯色 —— 书 = 米白纸页切口 + 上下封面薄边 + 页层线；手机 = 金属渐变 + 侧键高光；纸巾盒 / 盒体 = 明暗渐变；桌面 = 木色侧条；

  * **倒角条 / 细节** 256×512 纯色或纸张白色。

* **倒角盒体** `add_beveled_box`：6 个内缩主面 + 12 条棱倒角 + 8 个角三角（44 面 / 盒），书 0.14 cm、手机 0.20 cm、纸巾盒 0.30 cm、桌板 0.5 cm 倒角；棱角在 Phong 光照下产生真实高光边，避免尖角塑料块。

* **laptop**：倒角底座（136 面）+ 倾斜屏幕面板；屏幕正面拆成实拍屏幕纹理 + 四周深色边框条（同平面不重叠）；根部加圆柱转轴（`add_cylinder_between`）；键盘默认纹理含键帽网格与触控板；总高 `thickness + screen_h·cos(tilt)`。

* **tissue\_box**：顶面自动画抽纸开口椭圆，并从开口长出两层双面褶皱纸巾曲面（`add_tissue_sheet`，约 376 面），解决纯盒子辨识度低的问题。

* **mouse**（`mouse` 形状）：超椭圆平面轮廓（指数 2.6）+ 前低后高圆顶，顶面 UV 用平面投影与俯拍裁图对齐（TL=(-x,-z)），前部加独立滚轮圆柱；默认顶面纹理含左右键分缝、滚轮槽、掌心高光；约 1032 面。

* **monitor**：底座（倒角盒）+ 背面支架立柱 + 后倾屏幕面板（内嵌屏幕纹理 + 四周边框条 + 背板 / 薄边，108 面）；默认屏幕为 16:9 程序化桌面（`textures.screen` 可替换实拍 / 截图）。**屏幕 / 底座尺寸解耦（参考 TabletopGen 尺寸轴思路）**：俯视足迹常只覆盖底座（屏幕近乎竖直、顶视投影窄），屏幕宽度由屏幕区高度 × `screen_aspect`（默认 16:9）推导或用 `screen_width_cm` 覆盖；底座尺寸 `min(0.90·footprint_w, 0.56·screen_w) × min(0.88·footprint_d, 0.46·screen_w)`，使底座留在碰撞足迹内、屏幕按真实画幅展开（实测 real\_desk 显示器由 21 cm 小方屏修正为 50.8 cm 宽屏，底座仍 19.7×18.6 cm）。

* **keyboard**：倒角底座 + **67 个 3D 键帽**（与 15×5 键盘纹理同一分数网格，含 9 列宽空格键），键帽顶面 UV 直接采样键盘纹理对应格，立体键帽在 Dandelion 纯色模式下也能看出键盘结构；714 面。

* **plant**：圆台花盆 + 加厚盆沿 + 盆土圆盘 + **15 片双面拱形叶片（9 片外层舒展大叶 + 6 片内层近直立小叶，7×3 网格、中央叶脉纹理、沿高度抛物线弯曲下垂）**；叶片主色从俯拍裁图的绿色像素聚类估计；1524 面。

* **book（精装硬壳书，参考精装书 / 程序化 book 资产常见结构）**：不再用单个倒角盒体混合封皮与纸页，而是拆成上下两块有悬挑的硬封面（`add_hardcover_book`，最上层保留整幅实拍封面贴图）、在 X/+Z 三个自由边内缩约 0.3\~0.4 cm 的书芯纸页块（`make_page_edge_texture` 细密页层线 + 端部遮蔽压暗）以及 -Z 侧沿 X 拉伸的半椭圆圆弧书脊（共享顶点平滑法线、`make_book_spine_texture` 圆柱明暗与压痕线）；圆弧最外端仍在原 `depth/2` 足迹内；单本 156 面（旧 44 面）。

* **banana**：默认生成 **一串 2 根**（`banana_count` 可调 1\~4）错位、小角度旋转的月牙管状网格（每根 **28 段 × 18 边**，旧 14×10，截面椭圆随长度收尖、底面贴桌），再按整体包围盒归一化到检测足迹与高度；纹理沿长度两端褐 / 青、中间黄色，带纵向果棱；单根约 1012 面、双根 2088 面，预览和 Dandelion 轮廓明显更圆顺。

* **drawer\_box（按实拍还原的三层塑料收纳盒）**：`make_drawer_side_texture` 按层填色（上层浅奶油金、中下层橙红，来自顶面实拍色 + `body_rgb`，可用 `style.layer_colors` 覆盖）并画层间压暗缝；`make_drawer_front_texture` 做每层独立近平面板（小幅凸出 0.22\~0.32 cm、倒角圆润），**取消夸张的横向白色长把手，改为贴近实拍的小方形白色标签 / 拉手**（约 0.085・w × 0.32・panel\_h，位于面板上沿居中）；顶面用实拍 `quad:boxes_top` 浅色顶板；默认高 13.0 cm，三层仍 308 面。

* **圆柱 UV 修正**：`add_cylinder` 侧面 / 端盖 UV 原先越界采样整张图集（导致花盆盆沿显示成叶片的绿色条纹、盆土错贴），现严格映射到各自 `uv_rect` 内（花盆盆沿赤陶色、盆土深褐颗粒正确显示）。

* **桌面纹理去残影（**`synthesize_clean_tabletop`**）**：实拍校正俯视图里桌面本身印着物体 / 阴影，3D 物体因视差和尺寸差盖不严时会出现 "瓶子底下的黑印"" 花盆旁的绿斑 " 等鬼影。参考 TabletopGen 的物体移除思路：① `build_tabletop_cleanup_mask` 合并 YOLO 实例 mask、人工框 / 轮廓、`texture_quads` 与布局足迹→校正图像素掩膜；对低饱和浅色桌面再用高饱和 / 暗色像素连通域补充漏框（深色高饱和木纹则只用几何掩膜）；② **木纹高频层用 Efros-Freeman Image Quilting（**`_quilt_wood_grain`**）**：在腐蚀后的干净掩膜内枚举可放块的源位置，每次随机抽 96 个候选块（允许随机水平 / 竖直翻转、均值归零），按左 / 上重叠区 SSD 选最优块，再用动态规划最小误差边界切割（`_min_cut_vertical`，1.5px 羽化）缝合，替代单块镜像平铺，消除明显周期与对称重复；块默认 18×9 cm、重叠 1/6；③ **横向拼板缝结构层（**`_detect_plank_seams`**/**`_apply_plank_seams`**）**：按行取干净像素的高频亮度中位数，检测宽度 1\~8px 且整行偏暗 >12（8-bit）的强拼板缝，从木纹样本库中剥离并在拼接完成后按原位置连续重绘，避免非平稳直线结构在块边界被切断成虚线；实拍无明显缝线时该层自动为空；④ 用稳健四次多项式曲面（Huber 迭代重加权）拟合原桌面低频木色 / 照明渐变，与合成木纹叠加输出干净桌面贴图；干净木面不足 / 物体占满整桌时自动回退镜像平铺或原图。过程图额外输出 `01b_desk_texture_clean.jpg` 与 `01c_desk_texture_mask.jpg`。

* **mug**：外壁 + 内腔（反向绕序法线朝内）+ 杯口圆环 + 独立圆弧把手（圆管截面）；陶瓷釉色渐变纹理；416 面。

* **曲面边界与预览平滑**：为改善物体轮廓观感，花瓶 / 内腔增加 `smooth_profile`（Catmull-Rom 3 次细分）并将环向分段提高到 48（3936 面）；盆栽花盆 40 段、叶片网格外层 10×5 / 内层 8×5（3168 面）；鼠标 48×16 环（1608 面）；马克杯 48 段 + 16×10 把手管；纸巾曲面 10×8/8×7。`preview.py` 参考常见实时预览器的 SSAA 做法：默认 2×2 超采样到 2400×1600 再 `INTER_AREA` 下采样，同时用共享顶点法线插值做平滑着色、透视校正双线性纹理采样，消除预览图中圆弧 / 斜边锯齿与曲面折面感（单次 real\_desk 重建约 17 s）。

* **带实例 mask 的顶面贴图清理**：`layout.py` 把 YOLO 实例 mask 经单应映射为 `mask_polygon_world` 写入布局条目；`export_scene.py` 传给 `crop_oriented_top_texture`：在 rectified 空间栅格化并 warp 到纹理空间；用深腐蚀核心区估计物体主色，把 mask 边缘带内明显偏离主色的像素（如鼠标周围圈入的浅色桌面 / 手指）一并剔除；mask 外用 Telea inpaint 沿边界补全，远离边界处逐渐收敛到核心均值色，避免框角残留木纹 / 白边。

* **vase**：旋转体花瓶 / 瓶类（圈足→鼓腹→收肩→收颈→翻口 10 点轮廓 + 内腔反向旋转面 + 口沿环面 + 内底封口，960 面）；`make_vase_texture` 加口沿 / 底足压暗和两道釉线；半径限制为 `≤0.58·height` 保持细高比例，避免 2D 框偏宽导致扁平巨盆；瓶身主色从顶面裁图估计。

* **无 mask 人工补标的桌面背景清理**：`estimate_table_background_lab` 对整张校正俯视图做 k-means 取占比最大的 Lab 主色（桌面木色）及其 90 分位容差；`clean_table_background` 在顶面裁剪中把与裁剪边界连通、Lab 色差小于容差的像素判为桌面背景，核心腐蚀后取物体主色，用 `_fill_outside_mask`（Telea inpaint + 远处核心色收敛 + 羽化）补全；满幅物体自动跳过，另有四角均匀纯色兜底 `clean_uniform_border_background`。

* **默认屏幕纹理**：深蓝渐变壁纸 + 左上柔光 + 斜向反光带 + 半透明状态栏 + 简化应用窗口（侧栏 / 图表 / 文本行）与带图标任务栏，替代旧的平面色块，供笔记本 / 无实拍屏幕纹理的显示器使用。

* desk：矩形桌面为倒角桌板 + 4 条桌腿（92 面）；**圆形桌面（第 15 轮）**为 96 段圆盘顶面（按俯拍平面 UV 映射）+ 圆角倒角侧壁（`add_lathe` 六点轮廓）+ 底盖，默认单柱圆盘底座（圆盘脚 + 立柱 + 柱顶 / 柱脚过渡圆台），也可用 `desk_leg_style:"legs"` 生成 4 条圆柱腿；桌面顶面 y=0、最大半径仍为 `D/2`，圆桌在俯视图中不会留下矩形桌角。cylinder 40 段平滑圆柱（160 面，`make_ceramic_texture` 渐变釉面）；ellipsoid 32×14 平滑椭球（832 面）。

### 7.6 外部资产（Tripo / 混元）减面与归一化



* 读入 OBJ/GLB/PLY（trimesh）；`up_axis:"Z"` 时左乘 `[[1,0,0],[0,0,-1],[0,1,0]]` 转 Y-up；`up_axis:"AUTO"` 时参考 TabletopGen `final_xy_alignment`：`enumerate_y_up_rotations` 枚举 24 个 Y-up 右手旋转（6 个向上轴 × 4 个绕 Y 朝向），若目标尺寸 `(width, depth, height)` 可用，则按语义匹配长 / 深 / 高轴（允许 X/Z 互换、不允许高度轴错配，并惩罚负轴翻转避免倒置）；无目标尺寸时薄物体（最大 / 最小轴比 >5）把最小轴朝上，否则保持 +Y 且 XZ 长边沿 X；结果在 `axis_alignment` 与布局 / 导出报告中记录。再绕 Y 旋转 `asset_yaw_offset_deg` 对齐 “正面朝 +Z”。

* 清理零面积面；若面数 > `max_faces`（默认 12000，spec 可覆盖）：


  * **带 UV / 贴图资产**：`fast-simplification` 二次误差减面后，对每个新顶点在原表面找最近点（`scipy.spatial.cKDTree` 在 “原顶点 + 面重心” 上找 k=10 候选三角形，精确求最近点），用重心坐标插值原三角形 UV（`transfer_uv_barycentric`），**减面同时保住 UV 与贴图**；单元测试中 icosphere 5120→1200 面重构 UV 与解析球面 UV 的平均误差 < 0.02（实测 0.0015）。

  * 无贴图资产或显式 `allow_texture_drop_on_decimate: true`：走 trimesh 普通减面（允许丢 UV）。

* 归一化：XZ 居中、底 y=0、长边缩放到布局阶段测得的真实长边；若归一化后深度方向比 X 长，导出时自动补 90° 使资产长边对齐局部 X；写出 `o/g <name>`、`mtllib`、`vt`、MTL `map_Kd <stem>_tex.png`。

* 若 metadata 中外部资产的 `height_cm` 测得与资产长宽比不一致，可在 spec 用 `height_cm` 显式指定或在布局报告里核对。

### 7.7 Dandelion 导出与灯光



* `metadata.json` 字段按 Dandelion 2.0.0 源码核对：`main_camera` 与 `camera` 同时写；`lights` 支持 `{"type":"point"|"area","position":[...],"intensity":...}`，area 灯必须带 `width`；每个 group `{filename, metadata:{name, objects_info:{<mesh>: {center, rotation, scaling, velocity:[0,0,0]}}}}`。

* 默认三点光（可被 spec.lights 覆盖，单位 Dandelion 单位）：Area `[-0.42*w/10, 10, 0.55*d/10]` intensity 260 width 3.0；Point `[0.55*w/10, 7, 0.30*d/10]` 85；Point `[0, 6.5, -0.55*d/10]` 60（软光栅按 1/d² 衰减，量级 60\~300）。

* 贴图对接（给 A 的渲染扩展）：MTL 形如



```
newmtl book1_mat
Ka ... / Kd ... / Ks 0.10 0.10 0.10 / Ns 20.0 / Ni 1.45 / d 1.0 / illum 2
map_Kd 02_book1_tex.png
```

若 A 的软光栅读取 `map_Kd`：UV 已在 OBJ 中按 `vt` 给出，贴图 PNG 与 OBJ 同目录；请勿将材质名改成 `DefaultMaterial`（Dandelion 加载会报错）。



***

## 8. 过程可视化与定量结果

`02_导出场景与过程图/<scene>_process/` 内容：



| 文件                           | 内容                                                                                                                                                                                                            |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `01_rectified_top.jpg`       | 单应性校正后的俯视桌面（含桌面外延裁剪）                                                                                                                                                                                          |
| `01b_desk_texture_clean.jpg` | 去掉物体 / 阴影残影并重铺木纹后的桌面贴图（未启用清理时不生成）                                                                                                                                                                             |
| `01c_desk_texture_mask.jpg`  | 桌面纹理清理掩膜叠加图（红色区域为被判为物体的像素，用于核对是否漏框）                                                                                                                                                                           |
| `02_detections.jpg`          | 原图叠加：YOLO 框 / 分割 mask + 人工补标框（紫色 `manual:`）+ 桌面四角（黄）                                                                                                                                                          |
| `03_layout_topview.png`      | 俯视布局图：每个物体 OBB、中心、w×d×h、yaw 箭头、标签、桌面边界与坐标轴（cm）                                                                                                                                                                |
| `04_camera_reprojection.jpg` | view1 上重投影：桌面四角投影像素 vs 点击像素、相机中心 / 视线示意                                                                                                                                                                       |
| `05_layout_on_view1.jpg`     | view1 上叠加所有物体 3D 线框（按布局尺寸 / 高度 /yaw 投影），用于检查对位与尺度                                                                                                                                                             |
| `06_eval_points.jpg`         | 留出验证点：点击位置 vs 相机重投影位置及误差（px）                                                                                                                                                                                  |
| `07_textures_preview.png`    | 场景所有导出贴图 / 图集的拼图预览（物体 id + 分辨率），快速检查贴图内容                                                                                                                                                                      |
| `08_textured_preview.png`    | **不依赖 A 的 Dandelion 扩展**：`preview.py` 读取 metadata 相机与导出 OBJ/MTL/PNG，用带贴图 + z-buffer+Blinn-Phong 光照 + 切空间 Bump Mapping+Schlick Fresnel 环境反射 + PCSS 接触硬化软阴影 + SSAO 环境光遮蔽的轻量软件光栅器渲染的预览图，可直接核对 UV 朝向、倒角、接触阴影与整体外观 |
| `camera_metrics.json`        | 相机内参、位姿、重投影 mean/rmse/max、各角误差、roll 误差、验证点误差、是否有效                                                                                                                                                             |
| `layout_report.json`         | 场景汇总：每个物体中心 / 底面 / 高度 / 宽深 / 碰撞足迹 /yaw/ 来源 / 调整量 /needs\_review、未匹配检测、碰撞、校验结果                                                                                                                                 |
| `validation.json`            | 导出目录自检结果（同 `work/<scene>/validation.json`）                                                                                                                                                                    |

### 已实测结果（合成数据端到端自测）

用 `tests/make_synth_scene.py` 生成两套完整合成场景（桌 120×60×3 cm；顶视相机 H=200 cm、f=2400 px；view1 相机 C=(66,84,126) cm、target=(0,1,0)、fx=fy=1250 px、1600×1200；每物体有独立真值 yaw / 尺寸 / 验证点与带贴图 mock OBJ 杯子），跑 `run_pipeline all --no-yolo`：



| 场景                                                 | 物体数    | 总面数  | 相机重投影 mean/rmse/max (px) | roll 误差 | 留出验证点 mean/max (px) | 布局碰撞 | 校验                      |
| -------------------------------------------------- | ------ | ---- | ------------------------ | ------- | ------------------- | ---- | ----------------------- |
| `main_desk`（宿舍书桌：笔记本 / 两本书堆叠 / 手机 / 纸巾盒 / 杯子 / 鼠标） | 7 + 桌面 | 2972 | 0.001 / 0.001 / 0.001    | 0.000°  | 0.003 / 0.006       | 0    | PASS (0 error / 0 warn) |
| `generalize_desk`（改摆放与朝向，同脚本重跑）                    | 7 + 桌面 | 2972 | 0.001 / 0.001 / 0.001    | 0.000°  | 0.004 / 0.007       | 0    | PASS (0 error / 0 warn) |

（第三轮外观增强后 1960 面；第八轮精装书 + 网格平滑加密后 2972 面：桌面 92、笔记本 136、精装书 156×2、手机 44、纸巾盒 588、杯子 192、鼠标 1608；仍远低于 12000 / 物体上限。）

尺寸 / 朝向恢复：笔记本 35.0×24.0 cm yaw 8°、书 21.0×14.8 cm、手机 15.0×7.2 cm、纸巾盒 21.0×11.5 cm、杯子 8.5×8.5×9.5 cm（外部资产归一化）、鼠标 11.0×6.2 cm、叠放书 `base_y=2.0 cm`；均与合成真值一致（误差 < 0.01 cm / 0.01°）。

### 真实照片检测路径验证（第三方桌面前视图，非组内交付素材）

从 TabletopGen 仓库下载 `real_image_4.png`（2848×1600，桌面 + 显示器 / 键盘 / 鼠标 / 纸巾盒 / 盒子 / 盆栽 / 香蕉 / 水杯），临时工作根 `demo_real/` 上执行完整 `prepare → 人工补标 → build`：



* 旧配置（ultralytics 默认 `imgsz=640`，conf 0.25）检出 7 个候选：`vase 0.91`、`banana 0.84`、`potted plant 0.60 / 0.32`、`mouse 0.59`、`remote 0.43`（实为键盘）、`book 0.37`（三只叠盒）；显示器漏检、键盘误检为 remote。

* **优化后（默认&#x20;**`imgsz=1280`**，conf 0.25，CPU 推理约 0.3 s）检出 9 个候选**：`vase 0.87`、`banana 0.84`、`tv 0.84 → monitor`**（显示器）**、`mouse 0.78`、`vase 0.66`、`keyboard 0.65`**（键盘）**、`potted plant 0.53 / 0.43`、`vase 0.32`；即无需人工补标即可自动命中显示器和键盘（原始标注中这两项的人工框可省略），所有候选仍带 mask。

* 用 `annotate.py` 非交互命令写入桌面四角 + 6 个人工补标框（显示器、键盘、纸巾盒、叠盒、盆栽、水杯底面），验证了「人工补标优先于 YOLO、未匹配检测记录到 `unmatched_detections`、mask 转为平面足迹」的合并路径。

* 结果：8 物体 + 桌面导出，总面数 **5714**（桌面 92、显示器 108、键盘 714、鼠标 1032、纸巾盒 376、花瓶 960、香蕉 600（双根）、盆栽 1524、抽屉柜 308）；显示器 / 键盘 / 盆栽 / 香蕉 / 花瓶 / 抽屉柜均走专用程序化形状，鼠标 / 香蕉的 YOLO 实例 mask 参与顶面贴图去除桌面背景，人工补标的键盘 / 纸巾盒 / 抽屉柜 / 显示器也通过桌面主色清理去除木色背景；`validate_scene_dir` **PASS**（errors=0，warnings=2：`plant` 4.69 cm、`boxes` 2.15 cm 防碰撞位移；引入有效底座足迹前为 3 条、最大 12.08 cm，现花瓶 29.2×21.6 cm 被归一为 15.1×15.1 cm 且无位移，纸巾盒不再被连锁推挤）；无 view1 时正确使用兜底相机并提示，不伪造重投影误差。

* **第五轮（参考 TabletopGen DRO / 尺寸轴与实例 mask 工作流）优化结果**：① 鼠标签名 `yolo_seg(mouse)+silhouette_fit`，掩膜 IoU **0.916 → 0.949**、边缘距离 **0.198 → 0.149 cm**、yaw **78.10° → 84.97°**、足迹 12.16×7.62 → **11.84×7.22 cm**；② 显示器屏幕由原 21.0 cm 小方屏改为 34 cm 高、16:9 推导的 **50.8 cm 宽屏**，底座 19.7×18.6 cm 仍落在 21.9×21.1 cm 碰撞足迹内，`08_textured_preview.png` 显示器形态与真实照片一致；③ 新增人工轮廓多边形标注链路（`manual_polygons` 优先级高于人工框，并自动透传 `mask_polygon_world` 做贴图清理）。全部像素 / 输出以重建后的 `layout_report.json` 与过程图为准。

* **第六轮（真实感 / 真实性细化）优化结果**：① 实拍叠盒由 `book` 改为 `drawer_box`（三层橙色抽屉 + 白色把手 + 实拍浅色顶板 `quad:boxes_top`），`boxes` 由 44 面变 308 面；纸巾盒顶面改用实拍 `quad:tissue_top` 并清理为干净白色顶面；② **桌面纹理去残影**：桌面贴图掩膜覆盖率 49.98%（`01c_desk_texture_mask.jpg`），从最大干净木面样本（300×99 px）重铺木纹并拟合原照明，`08_textured_preview.png` 中瓶底黑印、花盆绿斑、键盘 / 显示器照片残影消失；③ **香蕉默认双根成串**（300→600 面），与原照片的两根香蕉一致；④ 修正 `add_cylinder` 圆柱 UV 越界，花盆盆沿恢复赤陶色、盆土恢复深褐色（此前误采叶片绿色条纹）。布局位置 / 尺寸与第五轮一致，总面数 5414→**5714**，`validate_scene_dir` 仍 PASS（0 error / 2 warning）。

* **第七轮（TabletopGen 核心范式升级）优化结果**：① **香蕉实际网格轮廓拟合**：`layout.py` 用双根香蕉程序化网格正交投影轮廓对 YOLO 实例 mask 做 360° yaw 扫描 + 尺度 / 中心精修，`measured_from="yolo_seg(banana)+silhouette_fit"`（`template=mesh`），mask IoU **0.441 → 0.5967**、边缘距离 **1.624 → 1.536 cm**，yaw **61.50° → -136.5°**，足迹由 19.40×12.30 → **22.18×13.97 cm**、中心 \[-14.48,7.87] → \[-15.08,7.12] cm，预览图中双香蕉弧形与照片俯视姿态一致；② **俯视渲染 - 对比旋转估计**：新增 `pose_render_fit.py`（轮廓 + 边缘 + 贴图外观损失、v 翻转自动判定），合成平板贴图测试真值 yaw 37°、初值 200°，恢复 **37.25°**，IoU 0.764→0.888、score 0.306→0.827（约 0.42 s），已接入外部资产布局路径；③ **外部资产自动轴对齐**：`asset_norm.py` 新增 24 个 Y-up 旋转枚举与目标尺寸语义匹配，合成盒体 \[8,4,2]→目标 (10,6,3) 自动得 \[8,2,4] 轴序且高度轴不误判；以上 3 项由新增单测覆盖。总面数仍 5714，`validate_scene_dir` 仍 PASS（0 error / 2 warning），两套合成场景重建仍 PASS（0 error / 0 warning）。

* **第八轮（精装书 / 收纳盒外观与边界平滑）优化结果**：① 对照原图 `top.jpg` 放大确认 `boxes` 实为**三层塑料收纳盒**（上层奶油金 + 中下层橙红、正面居中小方形白色标签），此前误标 `book` 已统一修正为 `drawer_box`；重做后取消外凸长把手，改为每层独立配色近平面板 + 白色方形小标签，观感与原图一致且不再像通用办公抽屉柜；② `main_desk` 两本厚书升级为**精装硬壳书**（悬挑封面 + 内缩书芯纸页块 + 圆弧书脊，156 面 / 本），放大预览可见封面 / 书页 / 书脊分明；③ 曲面网格全面加密（香蕉 28×18、花瓶 Catmull-Rom+48 段、鼠标 48×16、盆栽叶片 10×5、纸巾 10×8），叠加预览器 **2×2 SSAA + 顶点法线平滑着色 + 双线性贴图**，桌面 / 物体边界锯齿与曲面折面明显消除。总面数：`real_desk` 5714→**12610**（盒子仍 308，香蕉 2088、花瓶 3936、盆栽 3168、鼠标 1608、纸巾 588），`main_desk`/`generalize_desk` 1960→**2972**；三套场景 `validate_scene_dir` 均 PASS（real\_desk 0 error/2 既有 warning，合成 0 error/0 warning），21 项单测全过。

* **第九轮（亚像素几何对齐 + 材质着色完善）优化结果**：① **轮廓拟合抗锯齿 / 亚像素化**：`mesh_silhouette_contours` 改为 2× 超采样 + `cv2.fillPoly(shift=4)` 4-bit 定点亚像素栅格化并缩小几何逼近容差；`_RasterGrid` 对目标 / 候选轮廓都做 2× 超采样 `INTER_AREA` 覆盖率（软 IoU = Σmin/Σmax），边缘 Chamfer 在距离场上双线性采样，并用向量化刚体变换替代逐点循环；② **连续位姿精修**：在离散坐标下降之后增加 Nelder-Mead 单纯形法联合优化 `(cx, cz, w, d, yaw)` 5 自由度（越界加惩罚而非静默截断），解决斜向山谷的步长锯齿；带小数的合成真值测试（yaw 38.37°、中心 (10.13,-4.87)、宽深 19.2×11.8）恢复 yaw 38.28°、中心误差约 0.02 cm、宽度误差 0.07 cm、软 IoU 0.994；`real_desk` 鼠标轮廓拟合 IoU 0.9086→**0.9414**、边缘距离 0.276→**0.168 cm**、yaw 78.10°→**87.12°**，香蕉软 IoU 0.4477→0.5955、边缘距离 1.584→1.526 cm；③ `pose_render_fit.render_mask_top` 同步改为 4-bit 定点亚像素填充，降低轮廓粗扫的整像素抖动；④ 预览器读取 MTL 的 `Ks/Ns`，升级为**主光 + 辅光 + 环境项的 Blinn-Phong 着色**（透视校正插值世界坐标求视线半程向量），陶瓷 / 玻璃 / 塑料高光更接近 Dandelion Phong 材质表现。三套场景重建后 `validate_scene_dir` 均 PASS（real\_desk 0 error/2 既有 warning，合成 0 error/0 warning），23 项单测全过，`dandelion_run\scenes` 已同步。

* **第十轮（桌面木纹真实感：Image Quilting + 拼板缝结构层）优化结果**：① 参考 Efros-Freeman Image Quilting（最小误差边界切割）重写桌面高频木纹合成：从干净木面枚举 1.8 万～5.2 万个合法块起点，每块随机抽样 96 个候选（水平 / 竖直翻转）、左 / 上重叠区 SSD 选块，再用动态规划最小误差路径切割并 1.5px 羽化；② 检测强横向拼板缝从样本库剥离、拼接后按原位置连续重绘，修复合成桌面上拼板缝被切碎成虚线的问题；③ 重建结果：`real_desk` 64 块拼接、0 条拼板缝（实拍无强直线缝），桌面贴图不再出现镜像平铺的重复亮纹 / 对称条带；`main_desk`/`generalize_desk` 各 64 块拼接并重建 3 条连续拼板缝（y=120/240/361px），三套场景 `validate_scene_dir` 均 PASS，24 项单测全过，`dandelion_run\scenes` 已同步。

* **第十一轮（预览渲染真实感：正交 Shadow Map + 3×3 PCF 软阴影）优化结果**：① 参考 GAMES202 实时阴影与 NVIDIA Soft Shadows 的 Percentage-Closer Filtering 流程，`preview.py` 在预加载阶段汇总所有物体世界三角形，构建覆盖整个场景包围盒的平行主光正交相机，用 z-buffer 光栅化 1024² 线性深度图；② 主渲染通道对每个片元经透视校正插值世界坐标后投影到光源空间，做 3×3 邻域深度比较（PCF）得到软阴影可见度，并加入约 2.5 个阴影像素宽的深度偏移 bias 与斜射表面放大的 slope-scaled bias（`1 + 1.4*(1-ndl)`）抑制自阴影 acne，避免阴影脱离物体的 peter-panning；③ 主光漫反射与高光按可见度衰减（辅光 / 环境项保留），重构 `render_scene_preview` 为 “预加载物体 + 共享阴影贴图 + 主渲染” 两阶段；新增 `test_preview_shadow_map_pcf` 验证遮挡点受影、远处点受光与空场景退化，三套场景重建后 `validate_scene_dir` 均 PASS，**25 项单测全过**，`dandelion_run\scenes` 已同步。

* **第十二轮（预览渲染真实感：PCSS 接触硬化软阴影 + 半球 SSAO 环境光遮蔽）优化结果**：① 参考 NVIDIA PCSS 白皮书、GAMES202 实时阴影作业与 Cornell CS5625 PA8 SSAO，把固定 3×3 PCF 升级为 **PCSS**：以 12 点 Vogel 螺旋圆盘加中心点做 blocker search 统计比接收点更靠近光源的平均遮挡深度，按相似三角形 `w_penumbra = (d_receiver - d_blocker) * light_angle` 估计半影宽度（等效方向主光角直径 0.12 rad），再做 16 点哈希旋转圆盘 PCF 采样，实现桌面上低矮物体阴影接触处锐利、显示器等较高物体投影边缘渐软的接触硬化效果；保留 slope-scaled bias 抑制自阴影；② 主渲染同时写入相机空间 G-buffer（位置 / 法线），按 12 点余弦加权半球采样投影回全分辨率深度缓冲计算 **SSAO 遮蔽率**（采样核确定性哈希旋转 + 5×5 高斯模糊），按 `1 - 0.50*occ` 对称乘到最终颜色，显著增强花瓶 / 盆栽 / 书堆 / 键盘 / 鼠标与桌面接触处的环境光遮蔽；③ 新增 `test_preview_pcss_contact_hardening`（远遮挡板阴影过渡明显宽于近遮挡板）与 `test_preview_ssao_hemisphere_occlusion`（平坦面不误遮挡、前景遮挡面遮蔽率 >0.5）单测，`preview.py` 单次渲染约 7 s；三套场景重建后 `validate_scene_dir` 均 PASS（real\_desk 0 error/2 既有 warning，合成 0 error/0 warning），**27 项单测全过**，`dandelion_run\scenes` 已同步。

* **第十三轮（预览材质真实感：切空间 Bump Mapping + Schlick Fresnel 环境反射）优化结果**：① 参考 Blinn 1978 高度场法线扰动与 Cornell CS5625 detail mapping，`preview.py` 新增 `_texture_bump_gradients`：把每张贴图的亮度先高斯平滑再以 Sobel 中心差分求纹理空间梯度，按 RMS 归一并限幅避免文字 / UI 硬边过冲；渲染时由三角形世界位置与 UV 微分推导切线 T、副切线 B，逐片元做 Gram-Schmidt 正交化并按 `N' = normalize(N - 0.16*(dh/du*T + dh/dv*B))` 扰动着色法线，同时保持几何法线用于阴影 bias 与 SSAO G-buffer；桌面木纹 / 拼板缝、书封、键盘、鼠标等的微观凹凸与高光破碎更自然；② 参考 Schlick 1994 菲涅尔近似、Cornell CS4620 反射着色与 LearnOpenGL PBR 间接镜面，新增 `_fresnel_environment_spec`：以 MTL 的 Ks 为 F0 按掠射角计算 `F = F0 + (1-F0)(1-N·V)^5`，沿反射方向采样上方冷白天光 / 下方暖色地面解析环境梯度并叠加主光方向柔光箱反射瓣，按 Ns 估计光泽度与阴影可见度调制后叠加到最终颜色，使陶瓷罐、鼠标、马克杯、笔记本外壳等出现更自然的轮廓边缘反光；③ 新增 `test_preview_texture_bump_gradients`（竖直亮度阶跃只产生 u 梯度、平坦贴图零梯度）与 `test_preview_fresnel_environment_spec`（掠射角反射强于正入射、朝上环境反射亮于朝下）单测；三套场景重建后 `validate_scene_dir` 均 PASS（real\_desk 0 error/2 既有 warning，合成 0 error/0 warning），**29 项单测全过**，`dandelion_run\scenes` 已同步。

* **第十四轮（单视图度量与遮挡角恢复）优化结果**：① 新增 `metrology.py`，解决 “只知桌面实测尺寸” 时其余物体尺度的确定：用 view1 的四角 `solvePnP` 位姿构造桌面平面单应 `H_world_to_img = K[r1 r3 t]`，底面接触像素先反投影到桌面平面 `y=0` 得世界位置，再由顶部像素与投影方程 `(u-cx)(Z0+h·dZ)=fx(X0+h·dX)` 最小二乘解高度 `h`；底面轮廓多边形反投影回桌面平面直接得到 `cx/cz/width_cm/depth_cm/yaw_deg`（`footprints`）；标注约定 `view1_object_metrics`（`base_px/top_px/base_polygon_px/base_y_cm/base_world_xz_cm`），结果写入 `work/<scene>/view1_metrology.json`，`layout.py` 对未显式给高度的外部资产 / 程序化物体注入实测高度（`height_source="view1_metrology"`），并在无俯拍框 / 轮廓时用底面多边形作为足迹（`footprint_source="view1_base_polygon"`）；② 解决矩形桌面只有 3 个角可见时第 4 角被遮挡的问题：`parse_partial_rect_corners` 支持 3 点 + `missing_index`（或 4 项中 1 项为 `null`，由 `top_missing_corner`/`view1_missing_corner` 指定），`complete_rectangle_corner` 先尝试 `cv2.solveP3P(SOLVEPNP_AP3P)` 由 3 个已知角 + 桌面实际长宽 + 相机内参求多组候选位姿，过滤相机前方 / 桌面上方俯视 / 正向凸四边形 / 斜拍 +Z 侧条件后按俯拍朝下先验、roll 先验（默认水平手持 `roll_prior_deg=0`，可配 `view1_camera_roll_deg`）、画面内与重投影评分选解，输出 `confidence/ambiguous/alternative_missing_px/score_gap`；无内参或 P3P 无解时退回仿射平行四边形补角 `P_i = P_adj1 + P_adj2 - P_opposite`；补全的角以洋红圈 `recovered` 标在过程图上并保存 `top/view1_corner_completion.json`；③ 实测留一验证：`main_desk` view1 与 top 四角分别隐藏任意 1 角均 4/4 精确恢复（重投影误差 0.00 px）；合成 12 cm 高物体单视图反算高度 11.999999999999996 cm（残差 1e-13 px）；P3P 对共面矩形存在 2\~4 个合法几何解，斜拍俯角较大 / 距离较远时错误解与真解可能仅差数像素，因此保留 `ambiguous` 提示并结合 roll 先验或人工核对；④ 三套场景重建 `validate_scene_dir` 均 PASS（real\_desk 0 error/2 既有 warning，合成 0 error/0 warning），**32 项单测全过**，`dandelion_run\scenes` 已同步。

* 该照片仅用于验证真实照片上的检测 / 分割 / 补标合并链路，非组内采集素材；且由于四角与补标框为目测估计，布局物体位置 / 尺寸不具精度意义。实测也暴露出高角度视差问题：把高物体整块框入会使平面 footprint 偏大（详见第 9 节）。

### Dandelion 2.0.0 预编译版实测（2026-12-17，外观增强后复测）

用 `D:\Documents\ComputerGraphics\dandelion-2.0.0-windows-x64\dandelion.exe`（复制到 `TabletopHW\dandelion_run\` 运行，保持只读目录不动）从 `File → Open Scene` 打开导出场景的纯英文副本 `dandelion_run\scenes\main_desk`：



* 日志输出 `scene loaded, 8/8 group(s) imported`，**无任何 error/warn**；导入面数与导出报告一致（desk 92、laptop 136、book1 44、book2 44、phone 44、tissue\_box 376、mug 192、mouse 1032；鼠标 BVH 2063 boxes）。

* 视口截图确认：8 个物体全部可见，位置 / 朝向 / 堆叠（两本书叠放）、尺寸比例与 `03_layout_topview.png` 一致；纸巾盒上方抽纸曲面、鼠标超椭圆外形与滚轮均正确显示；相机为 view1 solvePnP 给出的 4:3 视角（桌面居中、+Z 前方）；area/point 灯光正常照亮（无崩溃 / 无异常黑影）。

* 第三轮优化后复测新形状场景 `dandelion_run\scenes\real_desk`（8 物体 + 桌面，5150 面）：日志 `scene loaded, 9/9 group(s) imported`，无 error/warn；视口确认旋转体花瓶（收颈翻口 / 内腔）、15 片叶盆栽、3D 键帽键盘、倾斜屏显示器与月牙香蕉均正常显示。

* 第五轮重建后显示器屏幕改为 50.8 cm 宽屏（底座仍 19.7×18.6 cm）、鼠标轮廓拟合 yaw 更新为 84.97°；第六轮新增 `drawer_box`/ 双根香蕉 / 桌面纹理清理；第七轮升级香蕉网格轮廓拟合；第八轮重建后 `real_desk` 12610 面、`main_desk`/`generalize_desk` 2972 面；第九轮更新亚像素轮廓拟合与 Blinn-Phong 预览、第十轮更新桌面 Image Quilting 木纹合成与拼板缝连续重建、第十一轮预览器加入主光 Shadow Map 与 3×3 PCF 软阴影、第十二轮升级为 PCSS 接触硬化软阴影 + 半球 SSAO 环境光遮蔽、第十三轮加入切空间 Bump Mapping 与 Schlick Fresnel 环境反射，并同步 `dandelion_run\scenes` 为最新导出。OBJ 组名 / 材质 / UV / 元数据结构均未改变且 `validate_scene_dir` PASS，但 GUI 视口记录仍基于第三轮几何版本（5150 面），演示前可按上述纯英文路径流程再打开 `dandelion_run\scenes\real_desk` 确认一次。

* 实测发现两点（演示 / 验收时注意）：

1. **中文路径兼容问题**：直接选择 `...\02_导出场景与过程图\main_desk` 时，预编译版报 `failed: folder does not exist or path is a file` 并清空场景。原因是 `pfd::select_folder` 返回 UTF-8 字符串，而 `Scene::load` 直接用 `fs::path(directory)` 在 MSVC 下按本地 ANSI 代码页解释；**演示时把导出文件夹复制到纯英文路径打开**（如本测试的 `dandelion_run\scenes\...`），或在 A 的构建分支将路径改为 `std::filesystem::u8path(directory)` 即可。

2. **原始预编译版不解析&#x20;**`map_Kd`：视口里物体呈现 MTL 的 `Kd` 纯色（桌面棕色、书红色、纸巾盒白色、杯子浅色），未显示实拍 / 图集贴图；这是 A 的贴图 / 软光栅扩展负责的部分，UV/`map_Kd` 已在 OBJ/MTL/PNG 中给出，需在 A 扩展后的 Dandelion 构建里做最终纹理验收。

### 自动化测试



```
$env:PYTHONPATH = 'D:\Documents\ComputerGraphics\TabletopHW\tools'
& 'D:\PythonSource\py312\python.exe' -m tabletop_pipeline.tests.test_math
# Ran 35 tests ... OK
```

覆盖：yaw / 四元数 / ZYX 欧拉分解一致性、OBB-SAT、单应性与 rectified 像素往返、2D 框 + yaw 反解尺寸、布局（堆叠 / 碰撞推开 / 边界夹取）、**圆形桌面椭圆拟合 + 斜拍 / 俯拍位姿单应 + 圆周边界重投影恢复（3 项：椭圆解析与位姿单应、俯拍透视校正、圆形布局 POCS / 圆盘贴图清理 / 圆桌网格）**、**人工轮廓优先于人工框 + 掩膜透传**、**带遮挡缺口的鼠标掩膜轮廓拟合（IoU 提升、yaw 更接近真值）**、**精装书封面 / 书芯 / 圆脊拆件与曲面网格加密（香蕉 / 花瓶 / 盆栽 / 鼠标）**、**弯曲双根香蕉的网格正交投影轮廓拟合**、**亚像素小数位姿软 IoU + Nelder-Mead 连续精修**、**贴图平板俯视渲染 - 对比旋转恢复（yaw 200°→37.25°）**、**外部资产自动轴对齐 24 旋转枚举**、**monitor 屏幕宽度按画幅推导与 screen\_width\_cm 覆盖**、**预览器 Ks/Ns 材质解析与 Blinn-Phong 渲染**、**Shadow Map/PCSS 遮挡与接触硬化、SSAO 半球遮蔽**、**Image Quilting 最小误差边界路径与拼板缝连续重建**、**3 角点 P3P 补全 / 平行四边形补角与单视图高度 / 足迹度量**、solvePnP 重投影与留出验证点、外部带贴图 OBJ 归一化、**UV 保真减面（面数 5120→1200，表面最大偏差 < 0.2，解析球面 UV 平均误差 < 0.02）**、**mask 引导贴图清理与桌面主色背景清理**、**桌面纹理去残影清理（中心深色物体被木纹替换、边缘保持木色）**、**monitor/keyboard/plant/banana (双根)/mug/vase/drawer\_box 形状面数 / 包围盒 / UV/label 推断**、**圆形足迹归一与盆栽花盆底座碰撞足迹**、两套 demo 导出目录校验。**圆形桌面端到端自测（第 15 轮，临时合成场景 `circle_desk`，直径 120 cm 圆桌 + 书 / 杯 2 个物体，1600×1200 f=26 mm 等效）**：`prepare --no-yolo` 中俯拍椭圆位姿反解成功（`method=circle_ellipse_pose`，边界重投影 mean=5.5e-5 px、max=8.6e-5 px）；`build` 中 view1 圆形标定恢复相机位置 `(0.00, 85.00, 140.00) cm`、边界重投影 mean=0.000 px、留出验证点误差 0.001 px；布局恢复书中心 `(-22.1, 14.0)` 与杯中心 `(24.0, -12.0)`，圆桌程序化网格含中柱圆盘底座，`validation.json` PASS（errors=0, warnings=0），过程图 `05_layout_on_view1.jpg` 圆周与物体线框贴合，`08_textured_preview.png` 显示圆桌与物体贴图。合成场景可重生成：



```
& 'D:\PythonSource\py312\python.exe' tools\tabletop_pipeline\tests\make_synth_scene.py --out D:\Documents\ComputerGraphics\TabletopHW\demo
& 'D:\PythonSource\py312\python.exe' -m tabletop_pipeline.run_pipeline --root D:\Documents\ComputerGraphics\TabletopHW\demo all --scene main_desk --no-yolo
& 'D:\PythonSource\py312\python.exe' -m tabletop_pipeline.run_pipeline --root D:\Documents\ComputerGraphics\TabletopHW\demo all --scene generalize_desk --no-yolo
```



***

## 9. 已知限制与排障



1. **透视视差（实拍最大误差源）**：本管线假设桌面物体与桌面共面，将俯拍 / 高角照片的 2D 框经单应映射到 y=0 平面。高物体顶部投影偏移，直接框全物体会使 footprint 偏大。**缓解**：补标框只框底面接触区域；或给 `size_cm`/`fallback_footprint_cm` 用卷尺 / A4 标定值；相机尽量高（接近正俯拍），或对高物体单独测量高度写入 `height_cm`。程序化形状还会做合理比例约束（圆瓶 / 花瓶按高度限制半径并统一圆形足迹、盆栽只按花盆底座碰撞），但不会代替实测尺寸。

2. **镜头畸变未建模**：假设手机照片已直线化或畸变很小；若重投影角点误差 > 5 px 或验证点误差大，先用手机广角矫正 / 裁掉畸变边缘重拍，或调整四角点（四角应点在桌面顶面直角处，不是桌沿厚度下沿）。

3. **YOLO COCO 类别有限**：纸巾盒、显示器、盆栽等非标准类难以全部命中；已通过默认 `--imgsz 1280` 显著改善大俯拍图召回（真实测试图自动命中 `tv→monitor` 0.84 与 `keyboard` 0.65），但仍需结合 `annotate.py` 补标（模型仍可能把键盘标为 remote 等）；COCO 检出的 `vase` 可映射到旋转体花瓶（spec label 用 `vase` 或在 `match_labels` 加 `vase`）。YOLO 只作为初始候选，最终以补标为准。

4. **45° 附近 bbox+yaw 反解病态**：`|det|≤0.15` 时不反解，退回 bbox 尺寸，建议用 `size_cm` 覆盖或换分割 mask。

5. **外部资产减面与 UV**：带贴图资产超过 `max_faces` 时已默认做 UV 保真减面（最近表面点 + 重心坐标重投影，保留 `vt` 与 `map_Kd`），不会因减面丢贴图；若资产拓扑质量很差导致最近点查询慢 / 异常，可设 `allow_texture_drop_on_decimate: true` 退回普通减面，或让 Tripo / 混元导出低 / 中面数版本。外部资产必须为带 UV 与 MTL/PNG 的 OBJ/GLB。

6. **单目尺度依赖实测**：只有桌面长宽或 A4 纸（21.0×29.7 cm）至少一个已知尺寸，其余由单应性 / 像素比例推算；scale\_reference 请如实写进 spec 供报告引用。

7. **Dandelion 原始预编译版实测通过，但尚未在 A 的贴图 / 阴影扩展构建里验收**：`dandelion-2.0.0-windows-x64\dandelion.exe` 已实测两套场景 8/8 组导入、无 error/warn、布局与相机正确（详见第 8 节）；该原始版不解析 `map_Kd`（显示 Kd 纯色）且对中文路径 `fs::path` 处理有误，需按第 8 节方式复制到英文路径查看，并在 A 组装完成后用其构建再次验收纹理 / 阴影；若 A 的 MTL 解析对 `Kd`/`Ks`/`map_Kd` 有额外约定（如 gamma 或贴图与 Kd 相乘），在 `export_scene.write_mtl` 处对齐即可。

8. **交互 GUI 未在无桌面环境验证**：`annotate corners/box/quad` 基于 OpenCV highgui，需本机桌面会话运行；无 GUI 时全部可用 `set-corners/add-box/set-quad` 非交互命令（已在真实照片测试场景跑通）。

9. `layout.py`**&#x20;的&#x20;**`needs_review`：表示该物体来自占位 / 兜底或补标反解，或防碰撞移动 >1.5 cm，需要人看 `03_layout_topview.png` 确认；最终 `validation.ok=False` 时 `build` 返回码 2，不要带病交付。

10. **圆形桌面方位角与椭圆标注**：圆桌绕 Y 轴对称，单张圆桌边界椭圆无法唯一确定 view1 相机绕桌心的方位（以及俯拍相机在图像上下方向的一侧）。管线约定 view1 从俯拍图下边缘（+Z 前侧）看，默认 `azimuth_deg=0`；若实际从斜侧拍摄，请在 annotations 或 spec 写 `view1_camera_azimuth_deg`（俯拍对应 `top_camera_azimuth_deg`）。椭圆桌沿标注应点在桌面顶面外缘（不是桌板下沿 / 厚边），点尽量均匀覆盖 8~12 点；极接近正圆的俯拍（半轴接近相等）位姿反解会出现倾斜方向和倾角退化，此时自动回退仿射椭圆归一化，对圆周仍精确但对圆内高物体有轻微透视误差，建议俯拍尽量摆正或保证椭圆长短轴差异清晰。

11. **程序化形状与生成式资产**：新增 `monitor/keyboard/plant/banana/mug/vase/drawer_box` 为参数化几何，辨识度明显高于盒体 / 椭球，但外观仍与 Tripo / 混元生成的具体型号有差距；C 提供外部高保真资产时可继续走 `external` 归一化路径。顶面贴图清理覆盖两类来源：有 YOLO 实例 mask 的物体走 mask 边界离群色清理；人工补标物体走整张俯视图桌面主色（Lab k-means）+ 边界连通区域清理，必要时用四角均匀纯色兜底；若相邻物体也落在人工框内（如纸巾盒框同时框进叠盒），仅凭颜色无法分离，建议调整补标框或改用 `annotate poly` 画贴合轮廓的 `manual_polygons`（会作为 mask 做贴图清理与更准的 footprint）。



***

## 10. 与 A / C 的接口清单



* **C 提供**：`01_采集与原始资产/<scene>/top.jpg, view1.jpg, view2.jpg`、`objects_spec.json`（每场景一份，物体清单 / 尺度依据 / 外部资产相对路径）；`assets_raw/<name>/*.obj/*.mtl/*.png`（Tripo / 混元导出，带漫反射贴图、尽量低面数，注明上轴 / 正面朝向）。

* **B 交付给 A**：`02_导出场景与过程图/<scene>/metadata.json` + 每个网格 OBJ/MTL/PNG；`<scene>_process/` 过程图与指标供 A/C 报告与 PPT 使用。

* **A 需要知道**：① 1 单位 = 10 cm，桌面 y=0；② 材质名 `<mesh>_mat`、贴图 `map_Kd <stem>_tex.png`；③ OBJ 有 `vt` UV；④ metadata 灯光用 area+width 与 point；⑤ 若换场景只需重跑同一脚本（B 不硬编码物体列表，全部来自 spec + annotations + YOLO）；⑥ 原始 exe 的 `Scene::load` 对中文路径不兼容（`fs::path` 未按 UTF-8 解码），建议在 A 分支改为 `u8path`，演示期间可将导出目录复制到纯英文路径打开；⑦ 原始 exe 不解析 `map_Kd`，贴图 / UV 需 A 的扩展构建验收。

* **提交物命名**：组内最终提交目录按方案 `01_采集与原始资产/`、`02_导出场景与过程图/`、`03_渲染图与录屏/`，`23-汇报PPT`、`23-报告`；B 负责的第一、二目录内容与过程分析图表已可按第 4 节一键重生成。