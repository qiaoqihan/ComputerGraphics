# 桌面场景生成 B 部分移交说明（给 A / C）

> 编制日期：2026-12-17
> 适用对象：成员 A（框架 / 联调 / 展示）与成员 C（采集 / 资产 / 文档）
> 代码仓库：<https://github.com/qiaoqihan/ComputerGraphics.git>（`main` 分支，最新提交以 `git log -1` 为准）
> 详细算法与完整命令见 `tools/tabletop_pipeline/README_B.md`；本文只保留交接时必须知道的信息。

---

## 1. 当前交付状态（先看这一节）

B 负责的核心代码全部在 `tools/tabletop_pipeline/`，已通过 GitHub `main` 分支共享。当前本地已生成并校验通过三套场景：

| 场景 | 数据性质 | 物体（不含桌面） | 导出网格数 | 总面数 | view1 相机 | 校验结果 |
|---|---|---:|---:|---:|---|---|
| `main_desk` | 合成演示场景（120×60 cm 矩形桌） | 7 | 8 | 2972 | solvePnP，重投影 mean 0.001 px，留出验证点 max 0.006 px | PASS（0 error / 0 warning） |
| `generalize_desk` | 合成演示场景（120×60 cm 矩形桌） | 7 | 8 | 2972 | solvePnP，重投影 mean 0.001 px，留出验证点 max 0.007 px | PASS（0 error / 0 warning） |
| `real_desk` | 真实照片参考场景（120×60 cm 矩形桌） | 8 | 9 | 12610 | 无 `view1_corners`，使用默认兜底相机 | PASS（0 error / 2 warning） |

> `real_desk` 的两条既有 warning：`plant` 因防碰撞 / 边界约束移动 4.43 cm，`boxes` 移动 1.55 cm；这是布局收敛提示，不是校验错误，答辩/报告里请如实说明。
>
> **重要说明**：当前 `main_desk`、`generalize_desk` 是合成演示数据；`real_desk` 是真实照片验证场景，但尚无 view1 四角标定（默认相机）。如果最终验收要求两套“真实拍摄 + 完整标定”的场景，请 C 按第 4 节规范尽快补齐照片 / `objects_spec.json` / 资产，B 再重跑。

此外，第 15 轮已加入**圆形桌面支持**（读取桌沿椭圆 → 反解相机位姿 → 透视校正俯拍 → 按圆盘做布局边界夹取 / 防碰撞 → 生成圆桌网格与圆盘贴图清理），并用一个直径 120 cm 的合成圆形场景验证：俯拍边界重投影 mean 约 5.5e-5 px，view1 相机位置恢复误差 < 0.001 cm，PASS（0 error / 0 warning）。该合成圆形场景仅用于回归验证，不在当前三套交付目录里。

碰撞体积采用**形状感知凸碰撞体**（`geometry.CollisionVolume`）：矩形 OBB（书本、显示器底座、键盘、纸巾盒、叠盒、外部资产）/ 圆盘（圆瓶、马克杯、盆栽花盆）/ 程序化网格凸包（鼠标、香蕉、椭球），两两之间按分离轴 / 最近点求精确 MTD 推开，桌面边界也按碰撞体真实形状内缩（圆盘对矩形 / 圆形 / 圆角桌面为解析内缩）。俯视布局图 `03_layout_topview.png` 的**绿色虚线**即碰撞体轮廓，`layout_report.json` 每个物体带 `collision_shape`（`rect`/`disc`/`poly`）以及 `collision_radius_cm` / `collision_polygon_cm`。如果调整了物体标注位置后仍出现位移 warning，先看绿色虚线是否与相邻物体 / 桌沿相交。

### 文件在哪里

每个运行根 `<root>` 的目录约定（`demo/` 用于 `main_desk` / `generalize_desk`，`demo_real/` 用于 `real_desk`）：

```text
<root>/
├─ 01_采集与原始资产/
│  ├─ <scene>/top.jpg, view1.jpg, view2.jpg, objects_spec.json   # C 提供；B 读取
│  ├─ annotations/<scene>.json                                    # B 标注 / 补标生成
│  └─ assets_raw/<id>/<id>.obj, .mtl, _tex.png                    # C 提供的外部资产
├─ work/<scene>/                                                  # B 中间结果：top_homography.json、camera.json、layout.json 等
└─ 02_导出场景与过程图/
   ├─ <scene>/                                                    # 导出的 Dandelion 场景（OBJ/MTL/PNG + metadata.json）
   └─ <scene>_process/                                            # 过程图 + camera_metrics/layout_report/validation.json
```

当前可直接取用的目录：

- 导出场景：
  - `demo/02_导出场景与过程图/main_desk/`
  - `demo/02_导出场景与过程图/generalize_desk/`
  - `demo_real/02_导出场景与过程图/real_desk/`
- 过程图与指标：对应的 `*_process/` 目录（例如 `demo/02_导出场景与过程图/main_desk_process/`）
- **给 Dandelion 直接加载的纯英文路径副本**：
  - `dandelion_run/scenes/main_desk/`
  - `dandelion_run/scenes/generalize_desk/`
  - `dandelion_run/scenes/real_desk/`

> 仓库 `.gitignore` 忽略了 `demo/`、`demo_real/`、`dandelion_run/` 等大文件与导出产物；**GitHub 只有代码与文档，不包含场景、照片和贴图**。大文件请走 QQ 群文件 / 共享盘，并保持上述目录结构。

---

## 2. 给成员 A：Dandelion 联调与展示

### 2.1 如何加载

1. 使用**支持 `UV + map_Kd` 的扩展版 Dandelion**（原始预编译版不解析 `map_Kd`，只会显示 MTL 的 `Kd` 纯色）。
2. 打开 `dandelion_run/scenes/<scene>`（纯英文路径）；不要直接选带中文的导出路径。若要在正式版里消掉这个限制，请把 `Scene::load` 里的路径构造从 `std::filesystem::path(directory)` 改为 `std::filesystem::u8path(directory)`。
3. 每次 B 重建导出后，同步更新 `dandelion_run/scenes/<scene>` 再打开。

### 2.2 导出场景约定（A 需要对齐的接口）

- **单位**：1 Dandelion 单位 = 10 cm；坐标 **+Y 朝上**，桌面顶面在 `y = 0`，桌心在 `(0, 0, 0)`；长边沿 X，**+Z 朝向 view1 相机**。
- **`metadata.json`** 顶层字段：`camera`、`main_camera`（两者当前为同一台 view1 相机）、`lights`、`groups`。
  - 相机：`position`、`target`、`near_plane`、`far_plane`、`fov_y_degrees`、`aspect_ratio`，**位置与距离均已除以 10（Dandelion 单位）**；`aspect_ratio` 取实际 view1 宽高比。
  - 灯光：3 盏默认灯，1 个 `type="area"`（带 `width`）+ 2 个 `type="point"`，位置 / 强度可直接用；如需调光在导出侧或 A 的灯光配置中统一调整。
  - `groups[i]`：`filename` 指向同目录 OBJ；`metadata.name` 是场景中物体名（小写字母 / 数字 / 下划线）；`metadata.objects_info[mesh]` 含 `center`（= `[center_x_cm, base_y_cm, center_z_cm]/10`）、`rotation`（`[x,y,z,w]` 纯 yaw 四元数）、`scaling`（程序化与归一化后资产均为 `[1,1,1]`，真实尺寸已烘进网格）。**请按 groups 顺序加载并应用这些变换，不要重复乘以 10 或再次缩放。**
- **OBJ**：每个物体一个文件 `00_desk.obj`、`01_laptop.obj`……；含 `v`、`vt`（UV）、`f`（`v/vt` 索引）；**当前不写 `vn` 法线**，如扩展渲染器需要法线请按共享顶点计算平滑法线或在加载器补算法线。
- **MTL**：`newmtl <mesh>_mat`，含 `Ka / Kd / Ks / Ns / Ni / d / illum 2` 与 `map_Kd <同目录贴图文件名>`；贴图为 PNG。贴图与 `Kd` 的合成方式（相乘 / 混合）由 A 的扩展渲染器决定，若与 `export_scene.write_mtl` 约定不一致请告知 B。
- 这些规则与 `validate.py` 的自检项一致：网格名、`objects_info` 键、材质名、`map_Kd` 文件存在、四元数单位长度、布局碰撞等。

### 2.3 A 的验收检查清单

- [ ] 用扩展版 Dandelion 打开 `dandelion_run/scenes/main_desk`、`generalize_desk`、`real_desk`，确认全部 groups 加载、无 error / warning。
- [ ] 检查贴图位置与 UV 方向：桌面木纹无错位、书封面 / 笔记本屏幕 / 鼠标 / 马克杯 / 盆栽叶片 / 收纳盒面板正确显示；若出现贴图上下翻转或颜色异常，记录具体物体并反馈 B。
- [ ] 对比 view1 相机视角（可参考 `*_process/05_layout_on_view1.jpg` 与 `04_camera_reprojection.jpg`），确认相机位置、fov、朝向与布局线框一致。
- [ ] 检查光照下阴影 / 高光；`main_desk` / `generalize_desk` 使用 solvePnP 相机，`real_desk` 为默认兜底相机，汇报时不要把 `real_desk` 相机标为“已标定”。
- [ ] 产出最终对比图与录屏并放到 `03_渲染图与录屏/`。B 的 `*_process/08_textured_preview.png` 是**管线软件自检预览**（SSAA + PCSS/SSAO + Bump/Fresnel 的轻量预览），不是 Dandelion 最终渲染图，不能替代 A 的最终截图。
- [ ] 如果发现网格 / 材质 / 相机字段契约问题，把场景名、物体 id、OBJ 行号或 Dandelion 日志发给 B；A 只改 `src/` 与 `resources/`，不要直接改 `tools/tabletop_pipeline/`。

---

## 3. 给成员 C：采集、资产与文档

### 3.1 每个场景要交的文件

以 `main_desk` 为例（`generalize_desk` 换场景名）：

```text
01_采集与原始资产/
├─ main_desk/
│  ├─ top.jpg              # 近似正俯拍整桌，完整包含桌面边界
│  ├─ view1.jpg            # 斜 45° 主视角，完整包含桌面边界 / 圆桌边缘
│  ├─ view2.jpg            # 另一侧斜视角（一致性检查用）
│  └─ objects_spec.json    # 物体清单与尺度依据（模板见下）
├─ annotations/
│  └─ main_desk.json       # 由 B 用 annotate 工具生成，C 不需要手写
└─ assets_raw/
   └─ <id>/<id>.obj, .mtl, <id>_tex.png   # Tripo / 混元 3D 导出的外部资产
```

文件命名统一用小写字母、数字、下划线；`id` 在 `objects_spec.json`、`assets_raw/<id>/`、B 的人工补标之间必须一致。主场景 / 泛化场景各准备一套。

### 3.2 拍摄规范（直接影响标定和重建质量）

**共同要求**

- 使用手机**主摄 1×**，不要用超广角（镜头畸变大，边缘会把桌面拉弯）；关闭人像 / 美颜 / 强滤镜；对焦桌面中心，开启高分辨率（建议长边 ≥ 2400 px，不要用截图或压缩图）。
- 拍摄时保持桌面和物体位置不变；三张照片在同一场景布置下拍完。
- 光线均匀、避免台灯直射产生强反光斑；桌面边界与背景有足够颜色对比。
- 实测并记录桌面尺寸：矩形量长 × 宽 × 板厚（cm）；圆形量直径 × 板厚。没有卷尺时，可在桌面平放一张标准 A4 纸（`21.0 × 29.7 cm`）并写入 `scale_reference`，但实测桌面尺寸更可靠。

**`top.jpg`（俯拍）**

- 相机尽量在桌面正上方（接近正俯拍），轻微倾斜也可以；**整张桌面边界必须完整在画面内并留 2~3 cm 边距**。
- 矩形桌：四个桌面顶面直角角点都要可见（不要被杯子 / 纸巾盒 / 手臂挡住）；圆形桌：完整桌沿椭圆都要可见（建议从上方垂直拍，边缘不要被画面裁切）。
- 相机不要转出明显滚转角；让桌面主要物体尽量完整可见。桌面四角 / 圆桌边缘应尽量清晰、不要被高物体遮挡。

**`view1.jpg`（主视角）**

- 从桌子前侧斜约 45°（30°~60° 均可）拍整桌；**完整包含桌面边界**（矩形四角或圆形桌沿椭圆都要在画面内，不要切边），避免水壶、盆栽等遮住桌沿。
- 相机保持水平、滚转接近 0°，与 `top.jpg` 中画面下边缘所对应的那侧一致（即规定世界 +Z 前侧）。
- 若圆形桌确实只能从斜侧拍，请记录观察到的方位角，并在交付说明或 spec / annotations 中告诉 B，设置 `view1_camera_azimuth_deg`（默认 0 表示从俯拍图下边缘正前方看；圆桌自身无法从一张照片推断这个角）。

**`view2.jpg`**

- 从另一侧斜拍一张用于多视角一致性展示；不参与 solvePnP 标定，但请尽量包含完整桌面。

**异形物体特写（用于生成 3D 资产）**

- 选择水杯、鼠标、耳机、摆件等异形物体，放在干净、纯色、无杂乱背景处，斜 45° 拍 1~2 张完整特写，避免遮挡和强高光。

### 3.3 `objects_spec.json` 填写说明

矩形桌示例：

```json
{
  "scene": "main_desk",
  "table_shape": "rect",
  "table_cm": [120.0, 60.0, 3.0],
  "table_height_cm": 75.0,
  "scale_reference": "卷尺实测桌面 120.0×60.0 cm，板厚 3.0 cm",
  "camera": {"focal_mm_35": 26.0},
  "objects": [
    {
      "id": "book1", "label": "book", "source": "procedural", "shape": "book",
      "thickness_cm": 2.0, "textures": {"top": "auto"},
      "scale_basis": "程序化规则物体：2D 框 + yaw 反解底面尺寸，书封取自俯拍"
    },
    {
      "id": "mug", "label": "mug", "source": "tripo3d",
      "model_file": "assets_raw/mug/mug.obj", "height_cm": 9.5,
      "scale_basis": "Tripo 带贴图 OBJ，按俯拍直径等比缩放"
    },
    {
      "id": "book2", "label": "book", "source": "procedural", "shape": "book",
      "thickness_cm": 2.0, "on_top_of": "book1",
      "textures": {"top": "auto"}
    }
  ]
}
```

圆形桌只需把桌面字段改为：

```json
{
  "table_shape": "circle",
  "table_diameter_cm": 120.0,
  "table_cm": [120.0, 120.0, 3.0]
}
```

关键字段：

- `table_cm`：矩形 `[长, 宽, 厚]` 或圆形 `[直径, 直径, 厚]`，单位 cm；`table_height_cm` 默认 75。
- `camera.focal_mm_35`：35 mm 等效焦距；常见手机主摄 24~26 mm，若已知写准确值（不写时管线也会尝试读 EXIF）。
- `source`：`procedural` 为程序化规则物体（`shape` 可选 `desk / laptop / book / phone / tissue_box / cylinder / ellipsoid / mouse / monitor / keyboard / plant / banana / mug / vase / box / drawer_box`）；外部生成资产写 `tripo3d` / `hunyuan` 等非 `procedural` 值并提供相对 `01_采集与原始资产/` 的 `model_file`。
- 常用可选字段：`size_cm:[宽,深]`、`width_cm`、`depth_cm`、`height_cm`、`yaw_deg`、`on_top_of`（堆叠支撑物 id）、`fallback_position_cm:[x,z]`、`fallback_footprint_cm:[宽,深]`、`textures:{top:"auto"|"quad:<name>"|路径}`、`material:{color,ks,ns}`；这些在 README 第 6 节有完整说明。
- 每个物体写 `scale_basis`，C 做“逐物体来源表 / 尺度依据表”时可直接引用；生成后面数从 `scene_build_report.json` 的 `objects[].faces` 读取更准确。

### 3.4 外部资产（Tripo / 混元）要求

- 导出 **OBJ + MTL + 贴图 PNG**（贴图在 MTL `map_Kd` 中引用，且与 OBJ 同目录；尽量不用没有贴图的纯色模型）。
- 保留 UV 与漫反射贴图；模型尽量 Y 轴朝上、正面朝 +Z、底面中心在原点（管线也有自动轴对齐与归一化，但规范导出能减少失败率）；文件使用英文名。
- 面数控制在 **5,000~15,000 面**；超过 `max_faces`（默认 12,000）时管线会自动做保 UV 减面，但低 / 中面数原始资产效果更稳。
- 每个资产放 `01_采集与原始资产/assets_raw/<id>/`，在 `objects_spec.json` 的 `model_file` 写相对路径。
- C 不需要使用 Git；照片、资产、视频等大文件放共享盘 / QQ 群文件。

### 3.5 C 可用的过程成果与报告素材

对每个场景，`*_process/` 下有：

- 图：`01_rectified_top.jpg`（校正俯视桌面）、`01b_desk_texture_clean.jpg`（去残影后的桌面贴图）、`01c_desk_texture_mask.jpg`（清理掩膜）、`02_detections.jpg`（检测 / 补标框）、`03_layout_topview.png`（俯视布局）、`04_camera_reprojection.jpg`（view1 相机重投影）、`05_layout_on_view1.jpg`（3D 布局线框叠加）、`06_eval_points.jpg`（留出验证点）、`07_textures_preview.png`（图集预览）、`08_textured_preview.png`（管线软件自检预览）。
- 数据：`camera_metrics.json`（重投影 / 验证点误差）、`layout_report.json`（每个物体位置、尺寸、yaw、碰撞足迹）、`validation.json`（自检结果）、`*_scene/scene_build_report.json`（物体面数、贴图、材料、来源）。
- 导出目录中还有 `metadata.json`（相机、灯光、groups）；对象面数请以 `scene_build_report.json` 为准。

写报告 / PPT 时请注意：

1. **不要写成三套都是真实拍摄**：当前 `main_desk`、`generalize_desk` 为合成演示场景，`real_desk` 为真实照片参考场景。
2. `*_process/08_textured_preview.png` 是 B 管线自带的软件预览，不是 Dandelion 最终渲染；最终渲染图 / 录屏以 A 的 `03_渲染图与录屏/` 为准，可在图注中区分“管线自检预览”和“Dandelion 渲染结果”。
3. 开源引用与工具声明建议包含：Dandelion 2.0.0、TabletopGen（思路参考）、Ultralytics YOLOv8、OpenCV、Trimesh、fast-simplification、scipy / numpy，以及 Tripo / 腾讯混元 3D（按实际使用情况列出）。
4. 若需要重新生成某场景，最终命令见 README 第 4 节；环境为 `D:\PythonSource\py312\python.exe`，运行前设置 `$env:PYTHONPATH='D:\Documents\ComputerGraphics\TabletopHW\tools'`。

---

## 4. 协作边界与沟通方式

- **代码归属**：B 只维护 `tools/tabletop_pipeline/`；A 的 Dandelion 扩展改动只放 Dandelion 的 `src/` / `resources/`。发现对方产物问题时附上：场景名、物体 `id`、对应图片 / JSON 路径、完整报错或截图。
- **重建流程**：补照片 / 补资产后，由 B 运行 `annotate → prepare → build`（或 `all`）并回传新的 `02_导出场景与过程图/<scene>/` 与 `*_process/`；A 再同步到 `dandelion_run/scenes/` 验收。
- **Git 仓库**只存源码与文档（不含 `demo/`、`demo_real/`、`dandelion_run/`、模型、照片）；这些大文件走共享盘。
- **时间节点**：最终提交 `23-汇报PPT`（8 分钟答辩，内嵌演示视频）与 `23-报告`（≤ 5 页）截止 **2026-12-20 23:00**（思源学堂）；A 负责最终材料审核与提交。