# 桌面场景生成管线（B 部分：算法与管线）

> 对应《23 组 - 桌面场景生成方案与分工.md》中成员 B 的交付：
>
> `tools/tabletop_pipeline/`
> 目标平台：Dandelion 2.0.0（Windows + MSVC + C++20）。
> 本文件说明依赖、目录约定、完整操作流程与算法说明；拿到 C 的实拍照片与原始资产后可直接照第 4 节执行。



***

## 1. 交付内容



| 能力                    | 实现位置                                                                                                                                        | 说明                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 俯拍桌面四角单应性校正           | `homography.py`                                                                                                                             | `top.jpg` 四角 → 桌面世界平面 (X,Z) cm；输出 `top_rectified.png` 与 H 矩阵                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| 桌边直线鲁棒角点精修            | `corner_refine.py` + `run_pipeline.py`                                                                                                      | 对四条粗定桌边的法向梯度做亚像素峰值采样、2 参数 RANSAC 直线拟合与加权最小二乘重拟合，以相邻边交点恢复圆角桌面的虚拟尖角或被遮挡角；位移过小（默认 `< 6px`）的角点保持原标注，最终校验凸性与面积变化；诊断写入 `top_corner_refinement.json` / `view1_corner_refinement.json`，可用 `--no-refine-corners` 或 `refine_table_corners: false` 关闭 |
| YOLOv8 检测 / 实例分割      | `detect.py`                                                                                                                                 | 本地权重 `yolov8n-seg.pt`（优先）/`yolov8n.pt`；**默认&#x20;**`imgsz=1280`（`--imgsz` 可调）；COCO → 组内语义（如 `tv→monitor`、`potted plant→plant`）；分割 mask 多边形给真实轮廓（世界坐标 `mask_polygon_world` 还用于贴图背景修复）                                                                                                                                                                                                                                                                                            |
| 人工交互补标                | `annotate.py`                                                                                                                               | 桌面四角、2D 框、**物体轮廓多边形（**`poly`**/**`add-poly`**，参考实例 mask 工作流）**、yaw、尺寸覆盖、纹理四边形（如屏幕）、相机验证点；交互点击 + 非交互命令行两种方式                                                                                                                                                                                                                                                                                                                                                                                          |
| 2D 框 / 轮廓 → 真实底面尺寸与朝向 | `layout.py` + `geometry.py` + `homography.py` + `silhouette_fit.py` + `pose_render_fit.py`                                                  | 单应映射；对有 yaw 的轴对齐框用 `A,B` 联立反解 OBB 长宽；yaw 四邻域归一化（width≥depth，局部 X 为长边）；**鼠标 / 椭圆等掩膜物体用轻量 DRO 轮廓模板 IoU + 边缘距离拟合**；**弯曲物体（香蕉）把实际程序化网格沿 +Y 正交投影为多连通轮廓再做 360° yaw 扫描**；**带 mask 多边形 + 顶视贴图的外部资产用俯视渲染 - 对比（轮廓 IoU + 边缘 Chamfer+RGB 外观）精修 yaw / 尺寸 / 中心**；**轮廓拟合采用 2× 超采样 4-bit 定点亚像素轮廓 + 软覆盖率 IoU + 距离场双线性采样 + Nelder-Mead 连续位姿精修**                                                                                                                                                                      |
| 贴地 / 堆叠 / 防碰撞 / 边界    | `layout.py`                                                                                                 | `on_top_of` 递归求 base\_y（移动支撑物带动上方物体）；**形状感知凸碰撞体（`rect` 有向矩形 / `disc` 圆盘 / `poly` 网格凸包）按精确 MTD 推开（考虑边界可行性）**；桌面边界按碰撞体夹取（圆盘解析内缩）；**圆角矩形桌面按圆角 SDF 将越界碰撞体顶点投影回边界（POCS）**；**圆形瓶 / 杯 / 盆栽花盆 / 鼠标 / 香蕉等按真实形状参与防碰撞与贴边，显示器碰撞足迹只取底座 / 支架**                                                                                                                                                                                                                                                                                                                                                                                   |
| view1 相机对齐            | `camera.py`                                                                                                                                 | 桌面四角 `solvePnP(IPPE)` 两解按重投影误差 + 相机在桌面上方 + +Z 侧选解；输出 Dandelion `main_camera`，含重投影误差、roll 误差、留出验证点误差                                                                                                                                                                                                                                                                                                                                                                                                 |
| 单视图度量与遮挡角恢复           | `metrology.py` + `run_pipeline.py` + `layout.py`                                                                                            | 只有桌面物理尺寸已知时，用桌面四角位姿把 view1 的底面 / 顶面像素反投影为 cm 高度、宽度与朝向；矩形桌面只标注 3 个角（或 4 项中 1 项为 `null`）时用 P3P 位姿先验恢复被遮挡第 4 角，斜拍退化时退回仿射平行四边形补角                                                                                                                                                                                                                                                                                                                                                                        |
| 圆形桌面支持                 | `circle_table.py` + `homography.py` + `layout.py` + `procedural.py` + `textures.py` + `annotate.py`                                          | 圆形桌面用桌沿椭圆标注（`top_circle` / `view1_circle`）：5+ 点用 RANSAC 抗离群点椭圆拟合（自动剔除误点后重拟合，`fit_stats` 记录内点 / 离群点）或直接给中心 + 半轴；俯拍用椭圆反解 4 自由度针孔相机位姿（roll=0 规范）得到透视单应校正，失败时回退仿射椭圆归一化；view1 用圆周边界点重投影反解相机位置；布局按 4 角是否都在圆内做 POCS 夹取与防碰撞；程序化圆桌（圆盘 + 倒角侧壁 + 中柱圆盘底座 / 近桌沿方形镀铬四腿）；桌面贴图清理限制在圆形 / 圆角矩形桌面的有效区域内采样                                                                                                                                                                                                                      |
| 规则物体程序化 OBJ/UV        | `procedural.py` + `obj_writer.py`                                                                                                           | desk（倒角桌板 + 4 腿；`table_corner_radius_cm > 0` 时用圆角顶面扇形三角化 + 弧形侧壁桌板）、laptop（倒角底座 + 边框屏幕 + 转轴）、**book（精装硬壳书：上下封面悬挑 + 内缩书芯 + 圆弧书脊）**、phone/box/tissue\_box（倒角盒体 + 分材质侧面 + 抽纸曲面）、mouse（超椭圆圆顶 + 可选滚轮）、**earphone\_case（无线耳机充电盒：对称超椭圆圆顶鹅卵石壳，无滚轮，亮面高光材质，支持实拍丝印与自动深色外壳取色）**、**laptop\_closed（合盖笔记本：圆角上盖 + 内缩底壳 + 合盖缝 + 背部转轴盖）**、**glasses\_case/pencil\_case（胶囊眼镜盒 / 笔袋：跑道形平面 + 鼓腹放样 + 合缝侧壁）**、**pen（卧放笔：旋转体笔杆 + 俯视平面投影 UV，可选金属环与笔夹几何）**、**monitor（底座 + 立柱 + 倾斜屏；屏幕宽度按高度与&#x20;**`screen_aspect`**&#x20;推导，俯视足迹只表示底座）、keyboard（倒角底座 + 3D 键帽）、plant（圆台盆 + 盆土 + 15 片叶片）、banana（默认 2 根错位成串的月牙弯曲网格，**`banana_count`**&#x20;可调 1\~4）、mug（内腔 + 杯口 + 把手）、vase（收颈翻口 + 内腔的旋转体花瓶）、drawer\_box（按实拍还原的三层塑料收纳盒：上层浅金、中下层橙红，近平面板 + 居中的白色方形小标签，**`drawer_count`**&#x20;可调）**、cylinder/ellipsoid；带 Atlas 贴图 / 纯材质 |
| 实拍照片裁图作为贴图            | `textures.py`                                                                                                                               | 顶面按 footprint 从校正俯视图裁切；**带实例 mask 时做边界带离群色剔除 + Telea inpaint + 核心色收敛（参考 TabletopGen 实例 mask 提取 / 遮挡修复）**；**无 mask 的人工补标裁剪用整张俯视图 k-means 桌面主色（Lab）清理边界连通木色背景并 inpaint**；**被 `on_top_of` 上层物体遮挡的区域（如放在合盖笔记本上的笔）按子物体 `mask_polygon_world` 映射到顶面纹理空间后 Telea 修补，避免底物体贴图重复保留遮挡物影像**；**照片主色板 `extract_palette_bgr01`（Lab k-means，确定性种子，兼容 float/uint8 输入）用于按实拍给缺失物自动赋色，跳过桌面 / 高光 / 阴影簇**；屏幕等斜视面从照片按四边形透视裁切；侧面按物体类型生成书页切口 / 金属中框 / 渐变纹理                                                                                                                                                                                                                                                                                |
| 桌面纹理去残影 / 重铺木纹        | `textures.py`（`build_tabletop_cleanup_mask` / `synthesize_clean_tabletop` / `_quilt_wood_grain` / `_detect_plank_seams`）+ `run_pipeline.py` | 参考 TabletopGen 先把物体从桌面图移除再作为桌纹理的做法：把 YOLO mask、人工框 / 轮廓、`texture_quads`、布局足迹统一投影到校正俯视图生成物体掩膜（低饱和浅色桌面再叠加颜色补充兜住视差漏框）；**高频木纹用 Efros-Freeman Image Quilting 从干净木面随机采多块样本、按重叠区 SSD 选块并用动态规划最小误差边界切割缝合**，横向拼板缝作为结构层检测、从样本中剥离后连续重绘；搭配稳健四次多项式拟合低频照明，消除物体 / 阴影残影与镜像平铺的明显周期；干净木面不足时回退镜像平铺或原图                                                                                                                                                                                                                  |
| 外部 OBJ 减面与归一化         | `asset_norm.py`                                                                                                                             | trimesh 读入（OBJ/GLB/PLY），`up_axis` 支持 `Y / Z / Z-UP / -Z / X / -X / -Y` 右手旋转到 +Y-up（`Z` 把原 +Z 映到 +Y），可选 yaw 补偿；`up_axis:"AUTO"`**&#x20;枚举 24 个 Y-up 右手旋转并按目标尺寸语义 / 薄物体规则自动轴对齐**；**带贴图资产优先用 "最近表面点 + 重心坐标"UV 重投影保 UV 减面，UV 接缝岛屿导致面数未收敛或焊合裂缝比例上升时自动回退保 UV 顶点聚类（逐面角点保留原图集 UV，OBJ 以分离 `v/vt` 索引写出）；超过 30 万面且带顶点 UV 的超大网格直接走保 UV 顶点聚类**；XZ 居中、底 y=0、长边定尺度                                                                                                                                                                                                                                                                                                                           |
| Dandelion 场景导出        | `export_scene.py`                                                                                                                           | `metadata.json`（`camera/main_camera/lights/groups`）+ `00_desk.obj/.mtl/_tex.png` + `01_xxx...`；1 单位 = 10 cm                                                                                                                                                                                                                                                                                                                                                                                         |
| 过程可视化与指标输出            | `visualize.py` + `preview.py` + `run_pipeline.py`                                                                                           | 校正图、检测图、俯视布局图（含绿色虚线碰撞体轮廓）、相机重投影图、布局叠加图、验证点误差图、**图集贴图预览、带贴图的软件光栅预览图（2×2 SSAA + 平滑顶点法线 + 双线性贴图采样 + 线性光 Cook-Torrance GGX PBR 着色（Ks/Ns 换算 F0/粗糙度）+ ACES Filmic 色调映射 + 切空间 Bump Mapping（按梯度 RMS 与平滑置信度自适应衰减，避免光滑贴图噪点被放大）+ 解析环境反射 + 主光正交 Shadow Map / PCSS 接触硬化软阴影 + 只衰减间接项的半球 SSAO）**；`camera_metrics.json/layout_report.json/validation.json`                                                                                                                                                                                                                         |
| 场景自检                  | `validate.py`                                                                                                                               | 按 Dandelion 源码加载逻辑检查 metadata、OBJ 网格名与 `objects_info` 键对应、材质名非 `DefaultMaterial`、`map_Kd` 贴图存在、四元数单位长度、布局碰撞、碰撞体字段自检（圆盘半径与碰撞宽深一致 / 凸包顶点完整 / 类型合法）等                                                                                                                                                                                                                                                                                                                                                                                        |
| 测试                    | `tests/test_math.py`、`tests/make_synth_scene.py`                                                                                            | 数学 / 管线单元测试覆盖：几何与四元数、单应变换、2D 框 + yaw 反解、布局与防碰撞、形状感知碰撞体（圆盘 / 凸包 / OBB 的 MTD、凸包抽稀、圆盘边界内缩、圆盘-矩形角部不误推）、圆角矩形边界投影、桌边直线角点精修、抗离群椭圆拟合、相机位姿、单视图度量与 3 角点补全、圆形桌面椭圆位姿与圆形布局、程序化网格、贴图清理、Image Quilting、外部资产轴对齐与保 UV 减面、预览阴影 / SSAO / Bump / Fresnel / PBR（sRGB 线性化、ACES 色调映射、Cook-Torrance GGX）等；另含两套合成场景端到端验证脚本                                       |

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
│  └─ <scene>_process/                    # 过程可视化与指标文件（见第 8 节）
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



* 依赖版本参考：numpy 2.5.4 / opencv-python 5.1.0.95 / Pillow 13.0.0 / matplotlib 3.11.2 / trimesh 5.2.5 / fast-simplification 0.2.0 / scipy 1.18.1 / ultralytics 8.4.244 / torch 2.14.1+cu130。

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

无 YOLO 环境（如仅人工补标 / 合成数据）在 `prepare/all` 加 `--no-yolo`；检测默认推理分辨率 `--imgsz 1280`（大图可试 1600，CPU 显存有限时可降回 960/640）；全部检测不到时可在 `objects_spec.json` 给 `fallback_position_cm`/`fallback_footprint_cm` 兜底，或全部用 `manual_boxes`。

**圆形桌面流程**：初始化时加 `--table-shape circle --table 120,120,3`（或在 `objects_spec.json` 写 `"table_shape": "circle"` 与 `"table_diameter_cm": 120`），桌沿标椭圆：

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

5. 四元数（Eigen 顺序 `[x,y,z,w]`）：纯 yaw 为 `[0, sin(θ/2), 0, cos(θ/2)]`。与 Dandelion `model = T·Rx·Ry·Rz·S` 对齐：四元数转 3×3 经 `rotation_matrix_to_euler_zyx` 再 `Rx·Ry·Rz` 在 -170°\~170° 与 `Ry(θ)` 一致。

6. 桌面四角顺序：图像上为 TL/TR/BR/BL；对应世界 `(-W/2,-D/2),(W/2,-D/2),(W/2,D/2),(-W/2,D/2)`；view1 中即远左 / 远右 / 近右 / 近左。

7. 导出 `metadata.json` 每个 group 的 `objects_info[mesh]`：`center=[cx, base_y, cz]/10`，`rotation=[0,sin(yaw/2),0,cos(yaw/2)]`，`scaling=[s,s,s]`（程序化物体为 1；外部资产已按真实 cm 归一化缩放，故同样为 1）。灯光 / 相机位置也除以 10。



***

## 6. `objects_spec.json` 字段说明



```
{
  "scene": "main_desk",
  "table_cm": [120, 60, 3],
  "table_height_cm": 75,
  "scale_reference": "卷尺测量桌面 120.0×60.0 cm",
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



* `source` 含 `model_file` 且非 `procedural` 即按外部资产处理（高 / 深度比例取 `inspect_asset_dims` 的 `aspect_height_over_long`；OBJ 预检只扫描顶点行，不完整解析面/UV/材质；若与检测深度相差 > 20% 则取较大 depth 并警告）。

* 常用可选字段：`size_cm:[w,d]`、`width_cm`、`depth_cm`、`height_cm`、`position_cm:[x,z]`、`yaw_deg`、`detection_index`、`match_labels`、`material:{color,ks,ns}`、`textures:{top:"auto"|"default"|"quad:<name>"|path, screen/front:...}`、`allow_texture_drop_on_decimate`、`max_faces`、`fallback_position_cm`、`fallback_footprint_cm`。

* 桌面形状可选字段（圆形桌面）：顶层 `table_shape: "rect"|"circle"`、`table_diameter_cm`（优先于 `table_cm[0]`）、`table_corner_radius_cm`（矩形/圆角矩形桌面的圆角半径，默认 0，超过桌面短边 42% 会截断）、`refine_table_corners`（默认 true，桌边直线角点精修开关）、`desk_leg_style: "pedestal"|"legs"`（圆桌默认单柱圆盘底座；`legs` 生成四根靠近桌沿的方形镀铬金属管腿，可配 `desk_leg_size_cm`（腿截面边长，默认按直径 3.75% 并限制在 2.2~4 cm）、`desk_leg_ring_frac` / `desk_leg_foot_ring_frac`（腿顶 / 腿脚中心环半径占桌半径比例，默认均为 0.96，支持轻微外撇，并自动夹取保证外角不超出桌沿）、`desk_leg_azimuth_deg`（腿顶起始方位角，默认 45°）、`desk_leg_foot_azimuth_offset_deg`（腿脚相对腿顶的切向偏转角，默认 0°，用于匹配实拍中略带旋转外撇的桌腿走向））、`desk_segments`（桌面圆周分段，默认 96）、`top_camera_azimuth_deg` / `view1_camera_azimuth_deg`（圆形桌面相机绕 Y 方位角，默认 0）。圆形时内部归一化 `table_cm=[D,D,T]`；若同时给不等长宽且无直径，会取最大边并给出警告。

* 显示器专用可选字段（参考 TabletopGen 的尺寸轴 / 支撑足迹分离）：俯视足迹 `width/depth` 表示底座，屏幕宽度默认按屏幕高度 × `screen_aspect`（默认 `1.777...` 即 16:9）推导；可用 `screen_width_cm` 直接覆盖，用 `screen_tilt_deg` 覆盖后倾角（默认 6°）。例如 34 cm 高、16:9 的显示器屏幕自动约 50.8 cm 宽，而底座仍保持俯视测得的约 20 cm，不会撑大碰撞足迹。

* 程序化 `shape`：`desk / laptop / laptop_closed / book / phone / tissue_box / cylinder / ellipsoid / mouse / earphone_case / glasses_case / case / pencil_case / pen / monitor / keyboard / plant / banana / mug / vase / box / drawer_box`；缺省按 label 关键词推断（`infer_shape`：`monitor/tv/显示器`→monitor、`keyboard/键盘`→keyboard、`potted plant/plant/盆栽`→plant、`banana/香蕉`→banana、`mug/cup/杯`→mug、`earphone/earbud/耳机/充电盒`→earphone_case、`mouse`→mouse、`vase/bottle/jar`→vase、`drawer/storage_box/收纳/抽屉`→drawer\_box、`合盖/闭合/close*laptop/笔记本`→laptop_closed（普通笔记本→laptop）、`眼镜盒/眼镜包/笔袋/case/pencil_case`→glasses_case、`钢笔/签字笔/圆珠笔/中性笔/pen_*/*_pen`→pen（`pencil` 仍归 box）），显式 `shape` 优先。默认高度表 `DEFAULT_HEIGHTS_CM`：laptop 2.0 (+screen\_h・cos tilt)、laptop\_closed 2.4、book 2.0、phone 0.8、tissue\_box 9.0、mug 9.5、mouse 3.5、earphone\_case 2.6、glasses\_case 4.0、pen 1.1、monitor 32.0、keyboard 1.8、plant 18.0、banana 3.5、vase 16.0、drawer\_box 13.0、default 5.0；ellipsoid 用 `height_cm` 或默认 5.0。

* 程序化形状可选字段：`drawer_count`（drawer\_box 抽屉层数，默认 3）、`layer_colors`（drawer\_box 每层 RGB 列表，覆盖默认上层浅金 / 中下层橙红）、`banana_count`（香蕉根数，默认 2，范围 1\~4）、`wheel`（mouse 是否生成滚轮，默认 true，可写 `false` 生成无滚轮造型）、`base_thickness_cm`（laptop\_closed 底壳厚度）、`corner_radius_cm`（laptop\_closed 圆角半径）、`clip_color` / `band_color`（pen 默认笔夹 / 装饰环颜色）、`segments`（环向分段覆盖）、`textures.top`（`quad:<name>` 指向 `annotations.texture_quads` 的实拍四边形，或 `"auto"` 取校正俯视图裁图、`"default"` 使用程序化纹理）、`material:{color,ks,ns}` 覆盖默认色 / 高光（不写 `color` 时按实拍裁图自动取色）。`spec.clean_desk_texture`（默认 `true`）控制是否启用桌面纹理去残影重铺。



***

## 7. 算法说明

### 7.1 俯拍单应性与校正俯视图



* 将图像四角 (u,v) 与桌面世界角点 (X,Z) 做四点归一化 DLT，得 3×3 单应矩阵 `H_img_to_world`，满足 `[X',Z',w]^T = H·[u,v,1]^T`，`(X,Z)=(X'/w, Z'/w)`（`homography.py`）。

* 用 `cv2.warpPerspective` 反向映射生成正交俯视图 `top_rectified.png`（默认 8 px/cm，120×60 cm → 960×480 px）；像素与桌面平面坐标线性对应（`table_plane_to_rectified_pixel`）。

* 检测框 / 分割轮廓经 H 映射到桌面平面，得到世界坐标系下的 AABB（`bbox_to_world_footprint`）或凸包最小外接矩形（`polygon_to_world_footprint`，给出中心、长宽与初始 yaw）。

* **圆形桌面**：`circle_table.py` 把桌沿点 / 椭圆标注规范为 `{center_px, semi_axes_px[a≥b], angle_deg}`：≥5 点用 RANSAC 抗离群点椭圆拟合（5 点最小子集穷举 / 固定种子采样，按径向边界残差选内点并用内点重拟合，`fit_stats` 记录 `inliers/outliers/outlier_indices/rms_px`；若全部为内点则退化为直接拟合），3~4 点退回圆拟合，也支持直接给中心 + 半轴。仿射椭圆归一化 `M = R(φ)·diag(R/a, R/b)·R(-φ)` 把椭圆映射为标准圆（保留图像朝向），可快速得到边界贴合的俯视校正；由于仿射不保持圆内点的透视关系，管线优先用椭圆反解针孔相机位姿：固定 roll=0 与注视点横向坐标 `T_x=C_x`（规范图像右≈世界 +X、图像下≈世界 +Z），以 4 参数 `[C_x,C_y,C_z,T_z]` 最小化圆周采样点（56 点）投影到观测椭圆的法向距离，`scipy.least_squares(loss="soft_l1")` 多起点搜索并按方位角旋转回世界；得到有效位姿且平均边界误差 ≤4 px 时用位姿单应校正，否则回退仿射归一化，过程图记录 `method=circle_ellipse_pose|circle_ellipse_affine`。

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

仅当来源为 bbox/manual、无显式 `size_cm` 且解在合理范围（0.5 \~ 1.2・max (A,B)）时采用，并在 `measured_from` 记录 `+yaw_aabb_solve`。这样不依赖高精度 mask 也能得到物体真实底部长宽。

### 7.3 检测 + 人工补标融合与布局求解



* 优先级：人工 `manual_polygons`（按 id/label 匹配，来源 `manual_mask`）> 人工 `manual_boxes` > `detection_index` 指定 > YOLO 语义匹配（置信度最高、未占用）> `position_cm`/spec 兜底 > 桌面中心占位并标 `needs_review`。

* 检测有 `mask_polygon` 时优先用 mask 轮廓；若足迹异常偏大（>0.9・W 或 ≤1 cm）则退回 bbox。人工轮廓与 YOLO mask 一样会写入 `mask_polygon_world`，直接传给贴图清理阶段，避免把相邻物体或桌面裁进顶面纹理。

* **掩膜轮廓拟合（**`silhouette_fit.py`**，参考 TabletopGen DRO 的 silhouette IoU + 边缘距离损失）**：对 `mouse/earphone_case/ellipse/ellipsoid` 等可解析顶视轮廓的形状，在世界平面把程序化轮廓模板（鼠标超椭圆指数 2.6，耳机充电盒 2.25）栅格化，与实例掩膜计算 IoU 和轮廓点到目标边界的平均距离；以最小外接矩形与掩膜 PCA 长轴为两个 yaw 初值，由粗到细搜索 `(cx, cz, yaw, width, depth)`。仅在 IoU 提升 ≥0.004 时采用，结果写入 `layout_report.json` 的 `silhouette_fit`（before/after IoU、边缘距离、yaw、宽深），`measured_from` 追加 `+silhouette_fit`。

* **实际网格正交投影轮廓拟合（TabletopGen DRO 渲染轮廓思路）**：`mesh_silhouette_contours` 把程序化 / 外部三角网格沿 +Y 正交投影取外轮廓（归一化到 \[-0.5,0.5]，保留多连通分量）；`refine_mask_footprint(..., mesh_contours=...)` 对多轮廓栅格化评分，做全 360° 粗 yaw 扫描（8° 步长）与尺度 `[0.80, 1.15]`、中心精修。`layout.py` 对 `shape=="banana"` 且有 mask / 人工轮廓时，用 `build_object` 构建双根香蕉**实际网格**（含 `banana_count` 与高度）提取轮廓后拟合；解析模板 mouse/ellipse 分支使用解析轮廓，并在指标中标记 `template: mesh|analytic`。

* **俯视渲染 - 对比旋转估计（**`pose_render_fit.py`**，TabletopGen&#x20;**`estimate_rotation_single_obj`**&#x20;的纯 numpy/cv2 轻量版）**：对外部资产且有 mask 多边形 + 校正俯视贴图，用正交俯视 z-buffer 光栅器渲染候选 yaw 的轮廓 mask 与 UV 贴图彩色图；损失 = 轮廓 IoU 惩罚 + 双向边缘 Chamfer（cm）+ 逐通道归一化 RGB L1 外观项，并自动探测贴图 v 轴翻转。360° 粗扫（15° 步长）NMS 保留最多 8 候选，对候选做贴图外观评分与局部 yaw（5°/2.5°/1°）、尺度、中心精修，仅当完整评分提升 ≥0.012 才写回 `center/width/depth/yaw`，结果写入布局条目的 `render_fit` 字段（`measured_from` 追加 `+render_fit`），不依赖 pytorch3d/LPIPS。

* 贴地 / 堆叠：`base_y = max(支撑物 base_y + height)`（递归处理链；循环引用报 warning）；移动支撑物时子物体同步平移。

* 防碰撞：统一由 `geometry.CollisionVolume` 表示桌面平面内的二维凸碰撞体（沿高度方向拉伸为碰撞体积），按形状求精确最小平移向量（MTD），仅当两物体竖直区间重叠 >0.05 cm 才判碰撞（叠放自然豁免）。每次穿透 >0.02 cm 时沿 MTD 推开设 0.03 cm 间隙：若双方各退一半都会留在桌内则对称推开；否则只移动能留在桌内的一方；若双方都被边界卡住则不反复推挤，记录 warning 留给最终检查报告（防止 “推开 - 边界夹回” 死循环，最多 80 轮）。

* **形状感知碰撞体（**`collision_shape`**&#x20;与 MTD）**：参考 Box2D 碰撞管线段（`b2CollideCircles` / `b2CollidePolygonAndCircle` / `b2CollidePolygons`）的分离轴与最近点做法，`CollisionVolume` 支持三类凸体并两两求 MTD：
  * `rect`：有向矩形 OBB（沿用 OBB-SAT；外部资产、书本、显示器底座、键盘、纸巾盒、叠盒等）；
  * `disc`：圆盘（`collision_radius_cm`），用于圆形容器（`cylinder/mug/vase`，半径 = 直径/2）与盆栽（花盆底座半径 = `0.28·min(width,depth)`）；
  * `poly`：凸多边形（`collision_polygon_cm` 为相对中心的局部 (x,z) 顶点，CCW），用于 `mouse/earphone_case/banana/ellipsoid/glasses_case/pen/laptop_closed`——布局阶段把该形状的程序化网格沿 +Y 正交投影取 (x,z) 的 2D 凸包（Andrew 单调链 + `simplify_convex_polygon` 按 0.12 cm 容差抽稀），得到贴合物体真实轮廓的凸包，而不是旋转矩形。

  MTD 计算：圆盘-圆盘按圆心连线（Box2D `b2CollideCircles`）；圆盘-矩形把圆心变换到矩形局部坐标 clamp 最近点，圆心在矩形内时沿最近面推出；圆盘-凸多边形在多边形外取边最近点、在内取最近边内距沿外法向推出（`b2CollidePolygonAndCircle`）；凸多边形-凸多边形对两边所有边法向做 SAT，取绝对值最小的带符号穿透为该轴 MTD。圆盘 / 凸包碰撞体比外接旋转矩形更紧，能减少真实轮廓不重叠时的误推开（如圆瓶靠近书本角、鼠标两侧空隙），也让叶片 / 细长弯曲物体允许与邻近物体更自然贴近。

* **有效底座足迹（**`collision_width_cm`**&#x20;/&#x20;**`collision_depth_cm`**）**：圆形容器（`cylinder/mug/vase`）按圆直径统一 X/Z 足迹，`vase` 半径同时限制为 `min(0.5·min(width,depth), 0.58·height)`，避免人工框把圆瓶拉成扁矩形；程序化盆栽视觉叶展保持原尺寸，但防碰撞与桌面边界夹取只使用花盆底座（`disc`，直径 `0.56·min(width,depth)`），叶片允许自然探出桌沿 / 与邻近物体轻微遮叠；显示器碰撞足迹同样只取底座 / 支架（`rect`），屏幕竖直部分不撑大底面约束。布局报告与 build 报告均输出碰撞足迹与 `collision_shape`。

* 圆形足迹统一会同步设置 `proc_dims.radius`，使导出网格的直径与布局 footprint、碰撞圆盘一致。

* 边界：矩形桌面用 AABB 夹到桌面内（margin 0.4 cm）；**圆角矩形桌面**（`table_corner_radius_cm > 0`）用圆角矩形有符号距离函数 `rounded_rect_sdf` 判断碰撞体世界顶点（矩形 4 角 / 凸包顶点集 / 圆盘 32 个采样点），`clamp_inside_rounded_table` 把越界点沿最近边界点（直边投影 / 角部圆弧径向投影）平移物体中心，做 POCS 凸集迭代；**圆形桌面**用 `footprint_inside_circle` 检查碰撞体世界顶点是否都在半径 `D/2−margin` 的圆内，`clamp_inside_circular_table` 把这些点约束投影成 POCS 凸集迭代（最多 160 轮），逐步把中心推向圆内直到全部满足；防碰撞推开时的「能否留在桌内」判断同样基于碰撞体的 `inside_table`。圆盘碰撞体另有解析内缩（`disc_inside_table` / `disc_inside_circular_table` / `disc_inside_rounded_table` 及对应 `clamp_*`）：矩形桌面半宽高各减 `margin + radius`，圆形桌面径向限制 `R − margin − r`，圆角矩形按 `margin + r` 内缩后对圆心判 SDF / 投影，圆盘与桌面边界精确相切。底面尺寸超过可用圆直径 / 圆角矩形可用边界（任何位置都放不下）的异常物体仅把中心夹回并提示检查视差 / 标注。

* 最终 `<0.05 cm` 穿透由 `validate.py` 报 error，`>0.05 cm` 不存在即为收敛。

### 7.4 view1 相机对齐（solvePnP）



* 已知桌面四角世界坐标 `(X,0,Z)` 与其在 view1 的像素坐标，内参来自相机配置（`camera.focal_mm_35` 或 `fx_px`）或 EXIF（无则按 26 mm 等效焦距估算；`fov_y = 2·atan(H_px/(2fy))`）。

* 用 `cv2.solvePnPGeneric(SOLVEPNP_IPPE)` 求共面四点两解，按「重投影误差 + 相机在桌面上方且俯视 + 相机在 +Z 侧」评分选优；失败则回退 `SOLVEPNP_ITERATIVE`。

* 输出 `metadata.main_camera/camera`：`position = C_cm/10`，朝向用 `target = position + look·5`（单位 10 cm）；`near/far` 按桌面四角到相机距离计算；`aspect_ratio` 取 view1 实际宽高比。

* 指标：四角重投影误差（mean/rmse/max）、与 Dandelion `right=up×inv_dir` 约定比较的 roll 误差、留出验证点 `eval_points` 误差（关键点：**验证点必须是独立于四角、带世界坐标的点击点**）。

* 无 `view1_corners` 时使用兜底相机（`pos=[0, max(9,du·1.35), max(12,du·2.1+2)]`，fov 55°，看向桌面中心），不伪造重投影指标。

* **圆形桌面 view1 相机**：只有 `view1_circle` 时同样走 `solve_circle_camera_pose(prefer="oblique")`：由椭圆半轴比估计俯仰角，4 参数最小化 56 个圆周世界点投影到观测椭圆的边界误差（`soft_l1`，多起点，达到亚像素残差阈值时提前停止）；求解后按 `view1_camera_azimuth_deg` 绕 Y 旋转相机位置与姿态，再以世界 +X/+Z 轴重算 Dandelion 相机朝向与 `right/up`。输出与矩形标定兼容的 `camera.json` 字段，另写 `calibration_type="circle_ellipse_roll0"`、`boundary_errors_px`、观测 / 预测椭圆参数、`azimuth_deg`；`camera_metrics.json` 中对应记录。

### 7.5 程序化 OBJ / UV / 实拍贴图



* 每个程序化物体生成三角网格与 UV，图集 Atlas 统一为 1536×512（桌面为 `top_w+256`×1024，鼠标为 1024×512）：


  * **顶面** 768×512：从校正俯视图按物体 footprint 裁切（`top:"auto"`）或实拍裁图 / 默认纹理；

  * **侧面** 256×512：按物体类型生成：书 = 米白纸页切口 + 上下封面薄边 + 页层线；手机 = 金属渐变 + 侧键高光；纸巾盒 / 盒体 = 明暗渐变；桌面 = 木色侧条；

  * **倒角条 / 细节** 256×512 纯色或纸张白色。

* **倒角盒体** `add_beveled_box`：6 个内缩主面 + 12 条棱倒角 + 8 个角三角（44 面 / 盒），书 0.14 cm、手机 0.20 cm、纸巾盒 0.30 cm、桌板 0.5 cm 倒角；棱角在 Phong 光照下产生真实高光边，避免尖角塑料块。

* **laptop**：倒角底座（136 面）+ 倾斜屏幕面板；屏幕正面拆成实拍屏幕纹理 + 四周深色边框条（同平面不重叠）；根部加圆柱转轴（`add_cylinder_between`）；键盘默认纹理含键帽网格与触控板；总高 `thickness + screen_h·cos(tilt)`。

* **tissue\_box**：顶面自动画抽纸开口椭圆，并从开口长出两层双面褶皱纸巾曲面（`add_tissue_sheet`，约 376 面），解决纯盒子辨识度低的问题。

* **earphone\_case**（`earphone_case` 形状）：无线耳机充电盒，对称超椭圆（指数 2.25）+ 扁圆顶鹅卵石壳体，带底面与侧壁封口，无滚轮；顶面 UV 与俯拍裁图对齐，默认纹理为光滑深色烤漆渐变 + 压合缝线，提供实拍顶面裁图时自动取深蓝灰外壳主色并以超椭圆羽化边缘遮罩；默认 `ks=0.52, ns=120` 产生烤漆镜面高光，支持 `material.color/ks/ns` 覆盖。

* **mouse**（`mouse` 形状）：超椭圆平面轮廓（指数 2.6）+ 前低后高圆顶，顶面 UV 用平面投影与俯拍裁图对齐（TL=(-x,-z)），前部可加独立滚轮圆柱（`wheel:false` 生成无滚轮鹅卵石造型）；默认顶面纹理含左右键分缝、滚轮槽、掌心高光。提供实拍顶面裁图时自动取深色外壳主色，并将裁图四角桌面背景用主色椭圆羽化遮罩替换（避免圆顶肩部被浅色桌面染白）；侧面用主色压暗后的纯色带。

* **laptop\_closed（合盖笔记本）**：底壳略内缩 + 上盖圆角矩形放样（顶面窄倒角 + 合盖缝）+ 背部两枚转轴盖；顶面默认纹理为拉丝金属渐变 + 内压边 + 中置 Y 形徽标 + 后缘转轴块，实拍裁图可整幅替换顶盖；根据实拍裁图自动取深色金属外壳主色并生成侧壁渐变 / 深色底壳。

* **glasses\_case / pencil\_case / case（胶囊眼镜盒 / 笔袋）**：跑道形平面轮廓自下而上按鼓腹剖面放样，底盖 / 顶盖平面 UV 铺满对应图集矩形；侧面默认纹理含水平合缝线；根据实拍裁图自动取浅色壳主色（跳过深阴影簇），顶面可整幅替换为实拍裁图。

* **pen（笔）**：沿 X 轴卧放的旋转体笔杆（笔尖 -X、尾端 +X，底面 y=0），笔杆 UV 的 v 按俯视平面投影 `v=0.5+0.5·sinθ` 分配，实拍俯拍裁图可直接铺满上半圈保留笔杆配色、笔夹、标签等真实细节；无实拍图时使用程序化笔杆纹理并追加金属装饰环与顶部笔夹几何，实拍贴图模式下细节由照片表达。

* **monitor**：底座（倒角盒）+ 背面支架立柱 + 后倾屏幕面板（内嵌屏幕纹理 + 四周边框条 + 背板 / 薄边，108 面）；默认屏幕为 16:9 程序化桌面（`textures.screen` 可替换实拍 / 截图）。**屏幕 / 底座尺寸解耦（参考 TabletopGen 尺寸轴思路）**：俯视足迹常只覆盖底座（屏幕近乎竖直、顶视投影窄），屏幕宽度由屏幕区高度 × `screen_aspect`（默认 16:9）推导或用 `screen_width_cm` 覆盖；底座尺寸 `min(0.90·footprint_w, 0.56·screen_w) × min(0.88·footprint_d, 0.46·screen_w)`，使底座留在碰撞足迹内、屏幕按真实画幅展开。

* **keyboard**：倒角底座 + **67 个 3D 键帽**（与 15×5 键盘纹理同一分数网格，含 9 列宽空格键），键帽顶面 UV 直接采样键盘纹理对应格，立体键帽在 Dandelion 纯色模式下也能看出键盘结构；714 面。

* **plant**：圆台花盆 + 加厚盆沿 + 盆土圆盘 + **15 片双面拱形叶片（9 片外层舒展大叶 + 6 片内层近直立小叶，7×3 网格、中央叶脉纹理、沿高度抛物线弯曲下垂）**；叶片主色从俯拍裁图的绿色像素聚类估计；3168 面。

* **book（精装硬壳书）**：由上下两块有悬挑的硬封面（`add_hardcover_book`，最上层保留整幅实拍封面贴图）、在 X/+Z 三个自由边内缩约 0.3\~0.4 cm 的书芯纸页块（`make_page_edge_texture` 细密页层线 + 端部遮蔽压暗）以及 -Z 侧沿 X 拉伸的半椭圆圆弧书脊（共享顶点平滑法线、`make_book_spine_texture` 圆柱明暗与压痕线）组成；圆弧最外端在 `depth/2` 足迹内；单本 156 面。

* **banana**：默认生成 **一串 2 根**（`banana_count` 可调 1\~4）错位、小角度旋转的月牙管状网格（每根 **28 段 × 18 边**，截面椭圆随长度收尖、底面贴桌），再按整体包围盒归一化到检测足迹与高度；纹理沿长度两端褐 / 青、中间黄色，带纵向果棱；单根 1044 面、双根 2088 面。

* **drawer\_box（三层塑料收纳盒）**：`make_drawer_side_texture` 按层填色（上层浅奶油金、中下层橙红，来自顶面实拍色 + `body_rgb`，可用 `style.layer_colors` 覆盖）并画层间压暗缝；`make_drawer_front_texture` 做每层独立近平面板（小幅凸出 0.22\~0.32 cm、倒角圆润），**面板带贴近实拍的小方形白色标签 / 拉手**（约 0.085・w × 0.32・panel\_h，位于面板上沿居中）；顶面用实拍 `quad:boxes_top` 浅色顶板；默认高 13.0 cm，三层共 308 面。

* **圆柱 UV**：`add_cylinder` 侧面 / 端盖 UV 严格映射到各自 `uv_rect` 内（花盆盆沿赤陶色、盆土深褐颗粒正确显示）。

* **桌面纹理去残影（**`synthesize_clean_tabletop`**）**：实拍校正俯视图里桌面本身印着物体 / 阴影，3D 物体因视差和尺寸差盖不严时会出现 "瓶子底下的黑印"" 花盆旁的绿斑 " 等鬼影。参考 TabletopGen 的物体移除思路：① `build_tabletop_cleanup_mask` 合并 YOLO 实例 mask、人工框 / 轮廓、`texture_quads` 与布局足迹→校正图像素掩膜；对低饱和浅色桌面再用高饱和 / 暗色像素连通域补充漏框（深色高饱和木纹则只用几何掩膜）；② **木纹高频层用 Efros-Freeman Image Quilting（**`_quilt_wood_grain`**）**：在腐蚀后的干净掩膜内枚举可放块的源位置，每次随机抽 96 个候选块（允许随机水平 / 竖直翻转、均值归零），按左 / 上重叠区 SSD 选最优块，再用动态规划最小误差边界切割（`_min_cut_vertical`，1.5px 羽化）缝合，避免镜像平铺的明显周期与对称重复；块默认 18×9 cm、重叠 1/6；③ **横向拼板缝结构层（**`_detect_plank_seams`**/**`_apply_plank_seams`**）**：按行取干净像素的高频亮度中位数，检测宽度 1\~8px 且整行偏暗 >12（8-bit）的强拼板缝，从木纹样本库中剥离并在拼接完成后按原位置连续重绘，避免非平稳直线结构在块边界被切断成虚线；实拍无明显缝线时该层自动为空；④ 用稳健四次多项式曲面（Huber 迭代重加权）拟合原桌面低频木色 / 照明渐变，与合成木纹叠加输出干净桌面贴图；干净木面不足 / 物体占满整桌时自动回退镜像平铺或原图。过程图额外输出 `01b_desk_texture_clean.jpg` 与 `01c_desk_texture_mask.jpg`。

* **mug**：外壁 + 内腔（反向绕序法线朝内）+ 杯口圆环 + 独立圆弧把手（圆管截面）；陶瓷釉色渐变纹理；704 面。

* **曲面边界与预览平滑**：花瓶 / 内腔使用 `smooth_profile`（Catmull-Rom 3 次细分）与 48 段环向分段（3936 面）；盆栽花盆 40 段、叶片网格外层 10×5 / 内层 8×5（3168 面）；鼠标 48×16 环（1608 面）；马克杯 48 段 + 16×10 把手管；纸巾曲面 10×8/8×7。`preview.py` 采用 2×2 超采样到 2400×1600 再 `INTER_AREA` 下采样，同时用共享顶点法线插值做平滑着色、透视校正双线性纹理采样，减轻圆弧 / 斜边锯齿与曲面折面感。

* **线性空间 PBR 预览着色**（`preview.py`，参考 LearnOpenGL PBR Theory 与 glTF 2.0 金属-粗糙度 BRDF）：贴图与 `Kd` 先按 sRGB EOTF 解码到线性光空间；MTL 的 `Ns` 按 `roughness = sqrt(2/(Ns+2))` 换算成 GGX 粗糙度（限制在 `[0.08, 0.95]`），`Ks` 作为正入射反射率 `F0`；主光（暖白）与辅光（冷色）用 Cook-Torrance 微表面 BRDF：GGX 法线分布 `D` × Smith-Schlick 遮蔽 `G` × Schlick 菲涅尔 `F`，漫反射按能量守恒乘 `(1-F)`；间接项为按法线 Y 平滑过渡的半球天光 / 地面环境光与解析棚拍环境反射；SSAO 只衰减间接项，直接主光由 Shadow Map / PCSS 负责；最后统一曝光、ACES Filmic 色调映射（Narkowicz 2015 拟合）与 sRGB 编码输出，高光在肩部柔和滚降而不硬裁切，粗糙 / 光滑材质呈现宽软 / 集中的不同高光与掠射反射层次。

* **带实例 mask 的顶面贴图清理**：`layout.py` 把 YOLO 实例 mask 经单应映射为 `mask_polygon_world` 写入布局条目；`export_scene.py` 传给 `crop_oriented_top_texture`：在 rectified 空间栅格化并 warp 到纹理空间；用深腐蚀核心区估计物体主色，把 mask 边缘带内明显偏离主色的像素（如鼠标周围圈入的浅色桌面 / 手指）一并剔除；mask 外用 Telea inpaint 沿边界补全，远离边界处逐渐收敛到核心均值色，避免框角残留木纹 / 白边。

* **堆叠遮挡修补**：导出时若其他布局条目通过 `on_top_of` 指向当前物体且带 `mask_polygon_world`（YOLO 实例 mask 或人工轮廓），这些子物体的世界多边形会随当前物体的顶面裁剪一起 warp 到纹理空间并做膨胀 + Telea inpaint，自动抹掉底物体顶面贴图中的子物体残影（如笔记本盖上的两支笔），由独立 3D 子物体在原位重新呈现。

* **按实拍自动赋色**：`procedural.py` 的 `build_object` 在 spec / material 未显式给 `color` 时，从传入的实拍顶面裁图提取 Lab k-means 色板（`textures.extract_palette_bgr01`），按形状亮度区间选主色（深色电子设备跳过桌面 / 高光簇，浅色壳跳过阴影簇，鼠标仅取深色外壳簇），并把主色用于 `Kd` 与默认侧壁 / 底壳纹理；`material.color` 显式给出时以该色为准。

* **vase**：旋转体花瓶 / 瓶类（圈足→鼓腹→收肩→收颈→翻口 10 点轮廓 + 内腔反向旋转面 + 口沿环面 + 内底封口，3936 面）；`make_vase_texture` 加口沿 / 底足压暗和两道釉线；半径限制为 `≤0.58·height` 保持细高比例，避免 2D 框偏宽导致扁平巨盆；瓶身主色从顶面裁图估计。

* **无 mask 人工补标的桌面背景清理**：`estimate_table_background_lab` 对整张校正俯视图做 k-means 取占比最大的 Lab 主色（桌面木色）及其 90 分位容差；`clean_table_background` 在顶面裁剪中把与裁剪边界连通、Lab 色差小于容差的像素判为桌面背景，核心腐蚀后取物体主色，用 `_fill_outside_mask`（Telea inpaint + 远处核心色收敛 + 羽化）补全；满幅物体自动跳过，另有四角均匀纯色兜底 `clean_uniform_border_background`。

* **默认屏幕纹理**：深蓝渐变壁纸 + 左上柔光 + 斜向反光带 + 半透明状态栏 + 简化应用窗口（侧栏 / 图表 / 文本行）与带图标任务栏，供笔记本 / 无实拍屏幕纹理的显示器使用。

* desk：矩形桌面为倒角桌板 + 4 条桌腿（92 面）；`table_corner_radius_cm > 0` 的圆角矩形桌面改用 `add_rounded_rect_slab`（每圆角 10 段圆弧，顶/底扇形三角化 + 弧形侧壁按周长分配 u，顶面仍为平面 UV 映射到校正俯拍贴图，桌腿位置不变）；**圆形桌面**为 96 段圆盘顶面（按俯拍平面 UV 映射）+ 圆角倒角侧壁（`add_lathe` 六点轮廓）+ 底盖，默认单柱圆盘底座（圆盘脚 + 立柱 + 柱顶 / 柱脚过渡圆台），也可用 `desk_leg_style:"legs"` 生成 4 条贴近桌沿、沿径向/切向对齐的方形镀铬金属管腿（`add_square_tube_leg`，支持腿顶/腿脚环半径与切向偏转配置，图集附加拉丝高光金属条，桌体材质提高高光强度模拟镀铬反射）；桌面顶面 y=0、最大半径为 `D/2`。cylinder 40 段平滑圆柱（160 面，`make_ceramic_texture` 渐变釉面）；ellipsoid 32×14 平滑椭球（832 面）。

### 7.6 外部资产（Tripo / 混元）减面与归一化



* 读入 OBJ/GLB/PLY（trimesh）；OBJ 资产的 `vt` 按 OBJ 约定为 v 向上，读入后转换为管线内部 v 向下（写出 OBJ 时再翻回 v 向上，重导出保持原 `vt` 不变）；`up_axis:"Z"` 使用右手旋转 `[[1,0,0],[0,0,1],[0,-1,0]]` 把原 +Z 转到 +Y（`-Z` 对应 `[[1,0,0],[0,0,-1],[0,1,0]]`；另支持 `X / -X / -Y`）；`up_axis:"AUTO"` 时参考 TabletopGen `final_xy_alignment`：`enumerate_y_up_rotations` 枚举 24 个 Y-up 右手旋转（6 个向上轴 × 4 个绕 Y 朝向），若目标尺寸 `(width, depth, height)` 可用，则按语义匹配长 / 深 / 高轴（允许 X/Z 互换、不允许高度轴错配，并惩罚负轴翻转避免倒置）；无目标尺寸时薄物体（最大 / 最小轴比 >5）把最小轴朝上，否则保持 +Y 且 XZ 长边沿 X；结果在 `axis_alignment` 与布局 / 导出报告中记录。再绕 Y 旋转 `asset_yaw_offset_deg` 对齐 “正面朝 +Z”。

* 清理零面积面；若面数 > `max_faces`（默认 12000，spec 可覆盖）：


  * **带 UV / 贴图资产**：`fast-simplification` 二次误差减面后，对每个新顶点在原表面找最近点（`scipy.spatial.cKDTree` 在 “原顶点 + 面重心” 上找 k=10 候选三角形，精确求最近点），用重心坐标插值原三角形 UV（`transfer_uv_barycentric`），**减面同时保住 UV 与贴图**。若输出面数远超目标、表面偏差过大，或焊合后的边界边比例相对原网格明显上升（UV 接缝岛屿被 QEM 切出裂缝），自动回退**保 UV 顶点聚类兜底**：按规则体素把顶点聚类到格子质心，每个新面继承来源原始三角面的三个角点 UV，去退化面 / 重面并统一外法向；原网格超过 `UV_CLUSTER_DIRECT_FACE_THRESHOLD`（30 万面）且带可保留顶点 UV 时跳过 QEM 直接走该聚类分支；写出时用 `write_obj_corner_uvs` 共享 `v` 顶点、按面角点写独立 `vt` 索引（标准 `f vi/ti` 格式），预览与校验器均支持该分离索引。

  * 无贴图资产或显式 `allow_texture_drop_on_decimate: true`：走 trimesh 普通减面（允许丢 UV）。

* 归一化：XZ 居中、底 y=0、长边缩放到布局阶段测得的真实长边；若 spec 显式给出且布局采用的 `height_cm`，导出时保持 XZ 足迹不变、对 Y 向单独缩放使资产高度与标定值一致；若归一化后深度方向比 X 长，导出时自动补 90° 使资产长边对齐局部 X；写出 `o/g <name>`、`mtllib`、`vt`、MTL `map_Kd <stem>_tex.png`。

* 若外部资产按长宽比推导的高度与实拍标定不符，可在 spec 用 `height_cm` 显式指定：布局阶段采用该高度，导出阶段按该高度校正 OBJ 的 Y 向尺寸（XZ 足迹不变）。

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

## 8. 过程可视化与指标文件

`02_导出场景与过程图/<scene>_process/` 内容：



| 文件                           | 内容                                                                                                                                                                                                            |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `01_rectified_top.jpg`       | 单应性校正后的俯视桌面（含桌面外延裁剪）                                                                                                                                                                                          |
| `01b_desk_texture_clean.jpg` | 去掉物体 / 阴影残影并重铺木纹后的桌面贴图（未启用清理时不生成）                                                                                                                                                                             |
| `01c_desk_texture_mask.jpg`  | 桌面纹理清理掩膜叠加图（红色区域为被判为物体的像素，用于核对是否漏框）                                                                                                                                                                           |
| `02_detections.jpg`          | 原图叠加：YOLO 框 / 分割 mask + 人工补标框（紫色 `manual:`）+ 桌面四角（黄）                                                                                                                                                          |
| `03_layout_topview.png`      | 俯视布局图：每个物体 OBB、中心、w×d×h、yaw 箭头、标签、桌面边界与坐标轴（cm）；绿色虚线为形状感知碰撞体（圆盘 / 网格凸包多边形 / 与视觉足迹不同的矩形碰撞框） |
| `04_camera_reprojection.jpg` | view1 上重投影：桌面四角投影像素 vs 点击像素、相机中心 / 视线示意                                                                                                                                                                       |
| `05_layout_on_view1.jpg`     | view1 上叠加所有物体 3D 线框（按布局尺寸 / 高度 /yaw 投影），用于检查对位与尺度                                                                                                                                                             |
| `06_eval_points.jpg`         | 留出验证点：点击位置 vs 相机重投影位置及误差（px）                                                                                                                                                                                  |
| `07_textures_preview.png`    | 场景所有导出贴图 / 图集的拼图预览（物体 id + 分辨率），快速检查贴图内容                                                                                                                                                                      |
| `08_textured_preview.png`    | **不依赖 A 的 Dandelion 扩展**：`preview.py` 读取 metadata 相机与导出 OBJ/MTL/PNG，用带贴图 + z-buffer + 线性空间 Cook-Torrance GGX PBR 光照 + 切空间 Bump Mapping + Schlick Fresnel 环境反射 + PCSS 接触硬化软阴影 + SSAO 环境光遮蔽 + ACES Filmic 色调映射的轻量软件光栅器渲染的预览图，可直接核对 UV 朝向、倒角、接触阴影与整体外观 |
| `camera_metrics.json`        | 相机内参、位姿、重投影 mean/rmse/max、各角误差、roll 误差、验证点误差、是否有效                                                                                                                                                             |
| `layout_report.json`         | 场景汇总：每个物体中心 / 底面 / 高度 / 宽深 / 碰撞足迹（含 `collision_shape`）/yaw/ 来源 / 调整量 /needs\_review、未匹配检测、碰撞、校验结果                                                                                                                                 |
| `validation.json`            | 导出目录自检结果（同 `work/<scene>/validation.json`）                                                                                                                                                                    |

> 过程图与指标 JSON 用于人工检查、报告与 PPT 素材整理；具体数值以每次运行生成的 JSON 为准，不在文档中记录场景运行结果。

### 自动化测试

```
$env:PYTHONPATH = 'D:\Documents\ComputerGraphics\TabletopHW\tools'
& 'D:\PythonSource\py312\python.exe' -m tabletop_pipeline.tests.test_math
```

覆盖：yaw / 四元数 / ZYX 欧拉分解、OBB-SAT、形状感知碰撞体（圆盘 / 凸包多边形 / 矩形 OBB 两两 MTD、Andrew 凸包与抽稀、圆盘边界解析内缩、矩形 / 圆形 / 圆角桌面碰撞体边界夹取、布局凸包与圆盘字段）、单应性与 rectified 像素往返、2D 框 + yaw 反解、布局堆叠 / 碰撞推开 / 边界夹取、圆形桌面椭圆位姿与圆形布局、人工轮廓、轮廓拟合、相机 solvePnP、单视图度量与 3 角点补全、程序化网格（含 laptop_closed / glasses_case / pen 与鼠标无滚轮）、实拍色板提取与按照片自动赋色、堆叠遮挡贴图修补、贴图清理、Image Quilting、UV 保真减面与 UV 接缝顶点聚类兜底 / 分离 v-vt 角点 UV 写出、预览材质与光照 / 阴影 / SSAO、外部资产归一化与导出校验等。

合成场景可重生成：

```
& 'D:\PythonSource\py312\python.exe' tools\tabletop_pipeline\tests\make_synth_scene.py --out D:\Documents\ComputerGraphics\TabletopHW\demo
& 'D:\PythonSource\py312\python.exe' -m tabletop_pipeline.run_pipeline --root D:\Documents\ComputerGraphics\TabletopHW\demo all --scene main_desk --no-yolo
& 'D:\PythonSource\py312\python.exe' -m tabletop_pipeline.run_pipeline --root D:\Documents\ComputerGraphics\TabletopHW\demo all --scene generalize_desk --no-yolo
```

***

## 9. 已知限制与排障



1. **透视视差（主要误差来源）**：本管线假设桌面物体与桌面共面，将俯拍 / 高角照片的 2D 框经单应映射到 y=0 平面。高物体顶部投影偏移，直接框全物体会使 footprint 偏大。**缓解**：补标框只框底面接触区域；或给 `size_cm`/`fallback_footprint_cm` 用卷尺 / A4 标定值；相机尽量高（接近正俯拍），或对高物体单独测量高度写入 `height_cm`。程序化形状还会做合理比例约束（圆瓶 / 花瓶按高度限制半径并统一圆形足迹、盆栽只按花盆底座碰撞、显示器只按底座参与边界与防碰撞），但不会代替已知尺寸。

2. **镜头畸变未建模**：假设手机照片已直线化或畸变很小；若重投影角点误差 > 5 px 或验证点误差大，先用手机广角矫正 / 裁掉畸变边缘重拍，或调整四角点（四角应点在桌面顶面直角处，不是桌沿厚度下沿）。

3. **YOLO COCO 类别有限**：纸巾盒、显示器、盆栽等非标准类难以全部命中；默认 `--imgsz 1280` 有利于大俯拍图召回，但仍需结合 `annotate.py` 补标（模型可能把键盘标为 remote 等）；COCO 检出的 `vase` 可映射到旋转体花瓶（spec label 用 `vase` 或在 `match_labels` 加 `vase`）。YOLO 只作为初始候选，最终以补标为准。

4. **45° 附近 bbox+yaw 反解病态**：`|det|≤0.15` 时不反解，退回 bbox 尺寸，建议用 `size_cm` 覆盖或换分割 mask。

5. **外部资产减面与 UV**：带贴图资产超过 `max_faces` 时已默认做 UV 保真减面（最近表面点 + 重心坐标重投影，保留 `vt` 与 `map_Kd`），不会因减面丢贴图；高面数且沿 UV 接缝严重分裂的资产若 QEM 产生裂缝，会自动回退保 UV 顶点聚类并用分离 `v/vt` 索引写出，此时细部锐度取决于 `max_faces`（可提高单资产 `max_faces` 改善圆柱/曲面平滑度）；若资产拓扑质量很差导致最近点查询慢 / 异常，可设 `allow_texture_drop_on_decimate: true` 退回普通减面，或让 Tripo / 混元导出低 / 中面数版本。外部资产必须为带 UV 与 MTL/PNG 的 OBJ/GLB。

6. **单目尺度依赖已知尺寸**：只有桌面长宽或 A4 纸（21.0×29.7 cm）至少一个已知尺寸，其余由单应性 / 像素比例推算；scale\_reference 请如实写进 spec 供报告引用。

7. **Dandelion 版本兼容性**：原始预编译版不解析 `map_Kd`（显示 Kd 纯色），且对中文路径 `fs::path` 处理有误；演示时把导出目录复制到纯英文路径打开（如 `dandelion_run/scenes/`），或在 A 的构建分支将路径改为 `std::filesystem::u8path`，并在 A 的贴图 / 阴影扩展构建中验收纹理与阴影。若 A 的 MTL 解析对 `Kd`/`Ks`/`map_Kd` 有额外约定（如 gamma 或贴图与 Kd 相乘），在 `export_scene.write_mtl` 处对齐即可。

8. **交互 GUI 环境要求**：`annotate corners/box/quad` 基于 OpenCV highgui，需本机桌面会话运行；无 GUI 时全部可用 `set-corners/add-box/set-quad` 非交互命令。

9. `layout.py`**&#x20;的&#x20;**`needs_review`：表示该物体来自占位 / 规格兜底 / 单视图底面反投影（`placeholder` / `fallback` / `view1_base_polygon`），或防碰撞 / 边界移动 >1.5 cm，需要人看 `03_layout_topview.png` 确认；最终 `validation.ok=False` 时 `build` 返回码 2，不要带病交付。

10. **圆形桌面方位角与椭圆标注**：圆桌绕 Y 轴对称，单张圆桌边界椭圆无法唯一确定 view1 相机绕桌心的方位（以及俯拍相机在图像上下方向的一侧）。管线约定 view1 从俯拍图下边缘（+Z 前侧）看，默认 `azimuth_deg=0`；若实际从斜侧拍摄，请在 annotations 或 spec 写 `view1_camera_azimuth_deg`（俯拍对应 `top_camera_azimuth_deg`）。椭圆桌沿标注应点在桌面顶面外缘（不是桌板下沿 / 厚边），点尽量均匀覆盖 8~12 点；极接近正圆的俯拍（半轴接近相等）位姿反解会出现倾斜方向和倾角退化，此时自动回退仿射椭圆归一化，对圆周仍精确但对圆内高物体有轻微透视误差，建议俯拍尽量摆正或保证椭圆长短轴差异清晰。

11. **程序化形状与生成式资产**：`laptop_closed/glasses_case/pen/monitor/keyboard/plant/banana/mug/vase/drawer_box` 为参数化几何，辨识度高于盒体 / 椭球，但外观仍与 Tripo / 混元生成的具体型号有差距；C 提供外部高保真资产时可继续走 `external` 归一化路径。缺失外部资产时优先用程序化形状补齐并按实拍裁图赋色 / 铺顶面贴图（无需联网下载与额外许可）；若实拍裁图四角带入桌面背景，可给该物体标注 `manual_polygons` 轮廓作为贴图清理 mask，放置在底物体上方的子物体需在 spec 写 `on_top_of` 并用轮廓标注以便自动修补底物体顶面贴图。顶面贴图清理覆盖两类来源：有 YOLO 实例 mask 的物体走 mask 边界离群色清理；人工补标物体走整张俯视图桌面主色（Lab k-means）+ 边界连通区域清理，必要时用四角均匀纯色兜底；若相邻物体也落在人工框内（如纸巾盒框同时框进叠盒），仅凭颜色无法分离，建议调整补标框或改用 `annotate poly` 画贴合轮廓的 `manual_polygons`（会作为 mask 做贴图清理与更准的 footprint）。



***

## 10. 与 A / C 的接口清单



* **C 提供**：`01_采集与原始资产/<scene>/top.jpg, view1.jpg, view2.jpg`、`objects_spec.json`（每场景一份，物体清单 / 尺度依据 / 外部资产相对路径）；`assets_raw/<name>/*.obj/*.mtl/*.png`（Tripo / 混元导出，带漫反射贴图、尽量低面数，注明上轴 / 正面朝向）。

* **B 交付给 A**：`02_导出场景与过程图/<scene>/metadata.json` + 每个网格 OBJ/MTL/PNG；`<scene>_process/` 过程图与指标供 A/C 报告与 PPT 使用。

* **A 需要知道**：① 1 单位 = 10 cm，桌面 y=0；② 材质名 `<mesh>_mat`、贴图 `map_Kd <stem>_tex.png`；③ OBJ 有 `vt` UV；④ metadata 灯光用 area+width 与 point；⑤ 若换场景只需重跑同一脚本（B 不硬编码物体列表，全部来自 spec + annotations + YOLO）；⑥ 原始 exe 的 `Scene::load` 对中文路径不兼容（`fs::path` 未按 UTF-8 解码），建议在 A 分支改为 `u8path`，演示期间可将导出目录复制到纯英文路径打开；⑦ 原始 exe 不解析 `map_Kd`，贴图 / UV 需 A 的扩展构建验收。

* **提交物命名**：组内最终提交目录按方案 `01_采集与原始资产/`、`02_导出场景与过程图/`、`03_渲染图与录屏/`，`23-汇报PPT`、`23-报告`；B 负责的第一、二目录内容与过程分析图表已可按第 4 节一键重生成。