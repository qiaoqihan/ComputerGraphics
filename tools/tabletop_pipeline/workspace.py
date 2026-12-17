"""团队目录约定（与《23组-桌面场景生成方案与分工.md》对齐）。

工作根目录（默认 tools/tabletop_pipeline 的上三级，即 TabletopHW/）：
  01_采集与原始资产/
    <scene>/top.jpg, view1.jpg, view2.jpg
    objects_spec.json 或 objects_spec.<scene>.json
    assets_raw/<asset>/...
    annotations/<scene>.json
  work/<scene>/                 # 中间结果（检测 JSON、layout、camera、校验）
  02_导出场景与过程图/
    <scene>/                    # Dandelion 场景目录：metadata.json + *.obj/*.mtl/*.png
    <scene>_process/            # 过程可视化与定量分析
  03_渲染图与录屏/               # 由 A/C 产出（本管线不写）
"""
from __future__ import annotations

from pathlib import Path


def default_root() -> Path:
    # .../tools/tabletop_pipeline/workspace.py -> TabletopHW
    return Path(__file__).resolve().parents[2]


def input_root(root: str | Path) -> Path:
    return Path(root) / "01_采集与原始资产"


def scene_input_dir(root: str | Path, scene: str) -> Path:
    return input_root(root) / scene


def annotations_path(root: str | Path, scene: str) -> Path:
    return input_root(root) / "annotations" / f"{scene}.json"


def work_dir(root: str | Path, scene: str) -> Path:
    return Path(root) / "work" / scene


def output_root(root: str | Path) -> Path:
    return Path(root) / "02_导出场景与过程图"


def scene_output_dir(root: str | Path, scene: str) -> Path:
    return output_root(root) / scene


def process_dir(root: str | Path, scene: str) -> Path:
    return output_root(root) / f"{scene}_process"


def find_spec_path(root: str | Path, scene: str, spec_arg: str | None = None) -> Path | None:
    if spec_arg:
        p = Path(spec_arg)
        return p if p.is_absolute() else (Path(root) / p)
    candidates = [
        scene_input_dir(root, scene) / "objects_spec.json",
        input_root(root) / f"objects_spec.{scene}.json",
        input_root(root) / "objects_spec.json",
        scene_input_dir(root, scene) / f"objects_spec.{scene}.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None