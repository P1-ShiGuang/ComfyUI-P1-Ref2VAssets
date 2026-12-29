# -*- coding: utf-8 -*-
"""P1_360ScenePromptHub —— 工作流 2 V3 的总控 & 提示词中枢。

像资产卡的 P1_AssetPromptHub 一样，放在三自研节点链的第一位：
  P1_360ScenePromptHub → P1_360SceneGenerator → P1_ScenePanoramaSlicer

只负责：项目名 / 参考模式（无外部参考→自参考，有外部参考→外部参考）/ 场景描述，
并生成两套提示词和 scene_spec_json；不加载模型、不生成图。
"""
import json

try:
    from .scene_common import (
        DEFAULT_SCENE_PROMPT,
        DEFAULT_REF_MODE,
        REF_MODE_OPTIONS,
        REF_MODE_IDS,
        REF_MODE_EXTERNAL,
        REF_MODE_SELF,
        PANO_WIDTH,
        PANO_HEIGHT,
        PANO_RESOLUTION_OPTIONS,
        PANO_RESOLUTION_DEFAULT,
        resolve_pano_resolution,
        SEED_WIDTH,
        SEED_HEIGHT,
        STYLE_INHERIT,
        STYLE_PRESET_OPTIONS,
        STYLE_DEFAULT,
        SCENE_STYLE_PRESETS,
        _safe_name,
        parse_project_config,
        resolve_project_style,
        project_style_mtime,
        clean_scene_prompt,
        build_seed_prompt,
        build_panorama_prompt,
    )
except ImportError:  # 离线脚本按文件加载
    from scene_common import (
        DEFAULT_SCENE_PROMPT,
        DEFAULT_REF_MODE,
        REF_MODE_OPTIONS,
        REF_MODE_IDS,
        REF_MODE_EXTERNAL,
        REF_MODE_SELF,
        PANO_WIDTH,
        PANO_HEIGHT,
        PANO_RESOLUTION_OPTIONS,
        PANO_RESOLUTION_DEFAULT,
        resolve_pano_resolution,
        SEED_WIDTH,
        SEED_HEIGHT,
        STYLE_INHERIT,
        STYLE_PRESET_OPTIONS,
        STYLE_DEFAULT,
        SCENE_STYLE_PRESETS,
        _safe_name,
        parse_project_config,
        resolve_project_style,
        project_style_mtime,
        clean_scene_prompt,
        build_seed_prompt,
        build_panorama_prompt,
    )


class P1_360ScenePromptHub:
    CATEGORY = "P1_时光"
    FUNCTION = "build_specs"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("scene_spec_json", "seed_prompt", "pano_prompt", "project_name", "asset_name")

    @classmethod
    def IS_CHANGED(cls, project_name=None, style_preset=None, **kwargs):
        if kwargs.get("project_config"):
            return ""
        if style_preset == STYLE_INHERIT:
            return project_style_mtime(project_name)
        return ""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "project_name": ("STRING", {"default": "MyShortDrama"}),
                "reference_mode": (list(REF_MODE_OPTIONS), {"default": DEFAULT_REF_MODE}),
                "style_preset": (list(STYLE_PRESET_OPTIONS), {"default": STYLE_INHERIT}),
                "scene_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": DEFAULT_SCENE_PROMPT,
                    },
                ),
            },
            "optional": {
                "asset_name": (
                    "STRING",
                    {
                        "default": "",
                        "placeholder": "可选：角色/道具/场景名，如 lin_wan 或 palace_hall，留空写默认目录",
                    },
                ),
                "custom_style_anchor": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "placeholder": "可选：自定义画风/年代/材质描述（继承项目画风时，这里非空优先于 project_style.json）",
                    },
                ),
                "project_config": ("STRING", {"forceInput": True}),
                "pano_resolution": (
                    list(PANO_RESOLUTION_OPTIONS),
                    {"default": PANO_RESOLUTION_DEFAULT},
                ),
            },
        }

    def build_specs(
        self,
        project_name,
        reference_mode,
        scene_prompt,
        style_preset=STYLE_INHERIT,
        asset_name="",
        custom_style_anchor="",
        project_config="",
        pano_resolution=PANO_RESOLUTION_DEFAULT,
    ):
        cfg = parse_project_config(project_config)
        if cfg:
            project_name = cfg["project_name"] or "MyShortDrama"
            style_preset = cfg["style_preset"] or STYLE_DEFAULT
            local_anchor = str(custom_style_anchor or "").strip()
            resolved_custom = local_anchor or cfg.get("custom_style_anchor", "")
            resolved_preset = style_preset
            style_info = {
                "style_preset": style_preset,
                "resolved_style_preset": resolved_preset,
                "custom_style_anchor": resolved_custom,
                "style_inherited": True,
                "style_inherit_reason": "project_config",
            }
            config_source = "P1_ProjectConfig"
        else:
            project_name = str(project_name or "").strip() or "MyShortDrama"
            style_info = resolve_project_style(
                project_name, style_preset, custom_style_anchor,
                updated_by="P1_360ScenePromptHub",
            )
            resolved_preset = style_info.get("resolved_style_preset") or style_preset
            resolved_custom = style_info.get("custom_style_anchor") or ""
            config_source = ""
        mode_id = REF_MODE_IDS.get(reference_mode)
        if mode_id is None:
            raise ValueError(
                f"P1_360ScenePromptHub: 未知 reference_mode={reference_mode!r}，可选：{REF_MODE_OPTIONS}"
            )
        # 空 scene_prompt 在这里就报错（不等到生成时）
        clean_scene_prompt(scene_prompt)
        safe_asset = _safe_name(asset_name)
        style_base = SCENE_STYLE_PRESETS.get(resolved_preset, "")
        style_parts = [p.strip() for p in (style_base, resolved_custom) if p and p.strip()]
        style_anchor = ", ".join(style_parts)
        seed_prompt = build_seed_prompt(scene_prompt, style_anchor=style_anchor)
        pano_width, pano_height = resolve_pano_resolution(pano_resolution)
        pano_prompt = build_panorama_prompt(scene_prompt, pano_width, pano_height, style_anchor=style_anchor)
        spec = {
            "node": "P1_360ScenePromptHub",
            "version": "3.1",
            "project_name": project_name,
            "asset_name": safe_asset,
            "reference_mode": mode_id,
            "reference_mode_label": reference_mode,
            "scene_prompt": str(scene_prompt).strip(),
            "style_preset": style_preset,
            "resolved_style_preset": resolved_preset,
            "custom_style_anchor": resolved_custom,
            "style_anchor": style_anchor,
            "style_inherited": bool(style_info.get("style_inherited", False)),
            "style_inherit_reason": style_info.get("style_inherit_reason", ""),
            "seed_prompt": seed_prompt,
            "pano_prompt": pano_prompt,
            "pano_resolution": pano_resolution or PANO_RESOLUTION_DEFAULT,
            "pano_width": pano_width,
            "pano_height": pano_height,
            "seed_width": SEED_WIDTH,
            "seed_height": SEED_HEIGHT,
        }
        if config_source:
            spec["config_source"] = config_source
        return json.dumps(spec, ensure_ascii=False, indent=1), seed_prompt, pano_prompt, project_name, safe_asset
