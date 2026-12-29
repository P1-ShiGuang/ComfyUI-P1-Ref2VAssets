# -*- coding: utf-8 -*-
"""P1_剧组总控节点：单画布双分支共用的项目名 & 全局画风入口。"""
import json

try:
    from .scene_common import (
        STYLE_INHERIT,
        STYLE_PRESET_OPTIONS,
        STYLE_DEFAULT,
        _safe_name,
        write_project_style,
    )
except ImportError:
    from scene_common import (
        STYLE_INHERIT,
        STYLE_PRESET_OPTIONS,
        STYLE_DEFAULT,
        _safe_name,
        write_project_style,
    )

# 6 个标准风格预设（不含“继承项目画风”）
PROJECT_STYLE_OPTIONS = [s for s in STYLE_PRESET_OPTIONS if s != STYLE_INHERIT]


class P1_ProjectConfig:
    """项目名 / 全局画风唯一入口；原子写 project_style.json 并输出 JSON 配置。"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "project_name": ("STRING", {"default": "MyShortDrama"}),
                "style_preset": (list(PROJECT_STYLE_OPTIONS), {"default": STYLE_DEFAULT}),
            },
            "optional": {
                "custom_style_anchor": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "placeholder": "可选：全剧通用画风/年代/材质锚点（不写人物长相或具体场景物体）",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", list(STYLE_PRESET_OPTIONS))
    RETURN_NAMES = ("project_config", "project_name", "style_preset")
    FUNCTION = "build_config"
    CATEGORY = "P1_时光"

    def build_config(self, project_name="MyShortDrama", style_preset=STYLE_DEFAULT,
                     custom_style_anchor=""):
        safe_project = _safe_name(project_name, "MyShortDrama")
        style = str(style_preset or "").strip() or STYLE_DEFAULT
        if style == STYLE_INHERIT:
            style = STYLE_DEFAULT
        anchor = str(custom_style_anchor or "").strip()
        write_project_style(
            safe_project, style, anchor, updated_by="P1_ProjectConfig",
        )
        payload = {
            "node": "P1_ProjectConfig",
            "version": "1.0",
            "project_name": safe_project,
            "style_preset": style,
            "custom_style_anchor": anchor,
        }
        return json.dumps(payload, ensure_ascii=False, indent=1), safe_project, style
