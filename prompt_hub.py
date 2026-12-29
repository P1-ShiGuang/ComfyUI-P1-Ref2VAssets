import json
import re

try:
    from .scene_common import (
        STYLE_INHERIT,
        STYLE_PRESET_OPTIONS,
        STYLE_DEFAULT,
        STYLE_FOLLOW_REF,
        _safe_name,
        parse_project_config,
        resolve_project_style,
        project_style_mtime,
    )
except ImportError:
    from scene_common import (
        STYLE_INHERIT,
        STYLE_PRESET_OPTIONS,
        STYLE_DEFAULT,
        STYLE_FOLLOW_REF,
        _safe_name,
        parse_project_config,
        resolve_project_style,
        project_style_mtime,
    )

STYLE_PRESETS = {
    "写实电影感 (Cinematic Realism)": (
        "cinematic live-action photography, 35mm film grain, natural skin texture, "
        "realistic fabric weave, authentic material response, high dynamic range"
    ),
    "3D 国漫厚涂 (3D Donghua / Stylized CG)": (
        "high-end 3D animated feature film style, stylized PBR shaders, detailed sculpted "
        "hair strands, clean subsurface scattering, rich textile textures"
    ),
    "2D 漫剧赛璐璐 (2D Anime / Cel-Shaded)": (
        "clean 2D animation production style, crisp line art, consistent cel shading, "
        "cohesive color blocking, studio anime key art quality"
    ),
    "古风影视写实 (Historical Drama Realism)": (
        "cinematic historical drama live-action film still, authentic period textiles and "
        "craftsmanship, natural weathered wood and stone textures, subtle filmic softness"
    ),
    "自定义 (使用风格文本)": "",
    STYLE_FOLLOW_REF: (
        "strictly preserve the exact art style, rendering medium, linework, shading and visual aesthetic of the reference image; "
        "keep 2D flat illustration as clean 2D flat illustration and 3D render as 3D render"
    ),
}

# 只有纯白无影底能被排版器（flatten_bg/去头）稳定抠净；18%灰/浅灰有渐变与地面阴影，
# 排版器会判为掩码质量不合格而跳过抠图，要灰底无缝需另配外部抠图 mask（RMBG 等）。
# 去摄影棚干扰词：跟随参考图画风 / 2D 赛璐璐时用纯中性白底+中性无影光（不写 studio backdrop/studio lighting）。
_FLAT_BG_FOLLOW = "plain uniform pure white background, completely shadowless, no floor shadow, no cast shadow"
_FLAT_LIGHT_FOLLOW = "clean even lighting matching the reference image style, no cast shadow, no floor shadow"
_FOLLOW_CLEAN_VIEW = "clean character view matching the exact art style of the reference image"


def _is_follow_or_2d_style(preset):
    p = str(preset or "").strip()
    return p == STYLE_FOLLOW_REF or p.startswith("2D 漫剧赛璐璐")


def _is_nonreal_or_follow_style(preset):
    p = str(preset or "").strip()
    return p == STYLE_FOLLOW_REF or p.startswith("2D 漫剧赛璐璐") or p.startswith("3D 国漫厚涂")


DEFAULT_BG = "纯白无影底 (传统设定)"
BG_PRESETS = {
    DEFAULT_BG: "plain uniform pure white shadowless seamless studio backdrop, completely shadowless, no floor shadow, no cast shadow",
}

# 每槽宽高都在 slots 里写死（character_pack：01 896x1152，02/03/04 768x1280，05 1024x1024；
# expression_pack：全部 896x1152；prop_pack：全部 1024x1024）——不再有 aspect_ratio 控件。

# 下拉显示中文、内部仍用英文 id（输出目录名/缓存/manifest 不变）；同时兼容旧英文值
ASSET_MODE_OPTIONS = ["角色资产卡", "表情设定卡", "道具设定", "生物/怪兽/机甲设定"]
ASSET_MODE_IDS = {
    "角色资产卡": "character_pack",
    "表情设定卡": "expression_pack",
    "道具设定": "prop_pack",
    "生物/怪兽/机甲设定": "creature_pack",
}
_ASSET_PROPORTION_GUARD = (
    "strictly preserve the original head-to-body proportions, silhouette and art style "
    "(do not alter chibi or stylized proportions into realistic human proportions)"
)
ASSET_MODE_IDS.update({v: v for v in list(ASSET_MODE_IDS.values())})

# ref_intent 下拉（中文显示）；仅 character_pack 四档全用，prop_pack 只区分前两档
# 纯文生开局          (text_only)             02 不读参考图（即使接了 external_ref_image 也不用）
# 参考图·锁人锁衣     (ref_keep_all)          参考图→白底标准正面全身，锁脸+锁原衣，忽略 subject_prompt 整栏
# 参考图·文字换装     (ref_swap_outfit)       锁脸，整套服装鞋履换成 subject_prompt 描述
# 参考图·双图换装     (ref_swap_outfit_image) Picture 1=人物参考图(external_ref_image) 锁脸，
#                                             Picture 2=服装参考图(outfit_ref_image) 整套换衣；subject_prompt 忽略
REF_INTENT_OPTIONS = ["纯文生开局", "参考图·锁人锁衣", "参考图·文字换装", "参考图·双图换装"]
REF_INTENT_IDS = {
    "纯文生开局": "text_only",
    "参考图·锁人锁衣": "ref_keep_all",
    "参考图·文字换装": "ref_swap_outfit",
    "参考图·双图换装": "ref_swap_outfit_image",
}
REF_INTENT_IDS.update({v: v for v in list(REF_INTENT_IDS.values())})

# ---------------------------------------------------------------------------
# V1.3 分模型提示词适配（仅 character_pack + ref_intent=ref_keep_all 生效；
# 其它模式/意图原样返回 Qwen 提示词，绝不改动 Qwen 路径）
#   fibo2_edit  : VGL 结构化 JSON 字幕 + edit_instruction（Bria 官方格式）
#   flux3_klein : 官方 UpSampler 输入请求（无 upsampler 时退化为详细 caption）
#   h3_image    : <Picture 1> 句首角色定义 + 明确视角指令（官方参考编辑口吻）
# ---------------------------------------------------------------------------
_FLAT_LIGHT_EN = (
    "even flat diffused studio lighting, no cast shadow, no floor shadow, "
    "zero dramatic color cast, neutral white balance"
)
_NO_TEXT_EN = (
    "no text, no captions, no labels, no borders, no grid lines, "
    "no frames, no watermarks, no color swatches, no logo"
)

_SLOT_LINES = {
    "01_face_closeup": {
        "view": "a close-up head-and-shoulders portrait facing straight at the camera",
        "pose": "head and shoulders facing the camera, eyes looking directly into the lens, neutral relaxed expression",
        "framing": "close-up head-and-shoulders portrait, top of the hair near the top edge, cropped at the upper chest",
        "short": "A close-up head-and-shoulders studio portrait of a person facing the camera against a plain white seamless studio backdrop.",
        "edit": "Keep the exact same person from <image_1>: preserve the face, facial features, age, skin tone, hairstyle, bangs and the visible collar and neckline exactly. Change only the framing to a close-up head-and-shoulders studio portrait facing straight at the camera with a neutral relaxed expression, on a plain pure white seamless studio backdrop.",
    },
    "02_fullbody_front": {
        "view": "a full-body head-to-toe standing shot facing straight at the camera",
        "pose": "standing straight facing the camera, relaxed standing pose with arms naturally at the sides, full height filling the frame cleanly",
        "framing": "full-body head-to-toe shot, the whole body from the top of the head to the feet inside the frame",
        "short": "A full-body head-to-toe studio photograph of a person standing and facing the camera against a plain white seamless studio backdrop.",
        "edit": "Keep the exact same person from <image_1>: preserve the face, facial features, age, hairstyle, body proportions and the exact same outfit and shoes. Render a full-body head-to-toe standing shot facing straight at the camera, relaxed standing pose with arms naturally at the sides, full height filling the frame cleanly, on a plain pure white seamless studio backdrop.",
    },
    "03_fullbody_side": {
        "view": "a strict 90-degree left side-profile full-body standing shot",
        "pose": "standing in a strict 90-degree left side profile; head, face, gaze, torso and feet all pointing strictly sideways to the left, not looking at the camera, only one side of the face visible",
        "framing": "full-body side-profile shot, the whole body from head to feet inside the frame",
        "short": "A strict 90-degree left side-profile full-body studio photograph of a person standing against a plain white seamless studio backdrop.",
        "edit": "Keep the exact same person from <image_1>: preserve the face, hairstyle, body proportions, outfit silhouette, garment details and shoes. Rotate the person from <image_1> into a strict 90-degree left side-profile full-body standing shot; head, face, gaze, torso and feet all pointing strictly sideways to the left, not looking at the camera, only one side of the face visible, on a plain pure white seamless studio backdrop.",
    },
    "04_fullbody_back": {
        "view": "a pure rear back-view full-body standing shot",
        "pose": "back completely turned away from the camera, showing only the back of the head, back of the hair, back of the outfit and the heels of the shoes, face and front of clothing completely hidden",
        "framing": "full-body back-view shot, the whole body from head to heels inside the frame",
        "short": "A pure rear back-view full-body studio photograph of a person standing with their back to the camera against a plain white seamless studio backdrop.",
        "edit": "Keep the exact same person from <image_1>: preserve the hairstyle, body proportions, outfit silhouette, garment details and shoes. Rotate the person from <image_1> 180 degrees into a pure rear back-view full-body standing shot; back completely turned away from the camera, showing only the back of the head, back of the hair, back of the outfit and the heels of the shoes; face, eyes, nose and front of clothing completely hidden and not visible, on a plain pure white seamless studio backdrop.",
    },
    "05_face_3q": {
        "view": "a strict 90-degree left side-profile close-up head-and-shoulders portrait",
        "pose": "facing strictly to the left in full profile, nose and chin pointing toward the left edge of the frame, not facing the camera, only one eye and one ear visible, the far eye hidden behind the nose bridge",
        "framing": "close-up head-and-shoulders side-profile portrait, cropped at the upper chest",
        "short": "A strict 90-degree left side-profile close-up studio portrait of a person facing left against a plain white seamless studio backdrop.",
        "edit": "Keep the exact same person from <image_1>: preserve the face, facial features, age, skin tone, hairstyle, bangs and the visible collar and neckline. Rotate to a strict 90-degree left side-profile close-up head-and-shoulders portrait facing strictly to the left in full profile, nose and chin pointing toward the left edge of the frame, not facing the camera, only one eye and one ear visible, the far eye hidden behind the nose bridge, on a plain pure white seamless studio backdrop.",
    },
}


def _prompt_ctx(spec):
    preset = str(spec.get("resolved_style_preset") or spec.get("style_preset") or "").strip()
    if _is_follow_or_2d_style(preset):
        bg = _FLAT_BG_FOLLOW
        light = _FLAT_LIGHT_FOLLOW
    else:
        bg = BG_PRESETS.get(spec.get("background_tone"), BG_PRESETS[DEFAULT_BG])
        light = _FLAT_LIGHT_EN
    style = (spec.get("style_anchor") or "").strip()
    return bg, style, light, _NO_TEXT_EN


def _join_en(*parts):
    return " ".join(p.strip().rstrip(".") + "." for p in parts if p and p.strip())


def adapt_slot_prompt(ref_mode, slot_id, base_prompt, spec):
    """返回 {prompt, upsample_request, tag}。非适配范围原样返回 base_prompt。"""
    orig = {"prompt": base_prompt, "upsample_request": None, "tag": "orig"}
    if not ref_mode or ref_mode in ("qwen_image_2_1", "qwen_image_2_1_turbo"):
        return orig
    if spec.get("asset_mode") != "character_pack" or spec.get("ref_intent") != "ref_keep_all":
        return orig
    line = _SLOT_LINES.get(slot_id)
    if line is None:
        return orig
    bg, style, light, hygiene = _prompt_ctx(spec)
    preset = str(spec.get("resolved_style_preset") or spec.get("style_preset") or "").strip()
    nonreal = _is_nonreal_or_follow_style(preset)
    edit_line = line["edit"]
    if nonreal:
        edit_line = edit_line.replace(
            "studio portrait", _FOLLOW_CLEAN_VIEW
        ).replace(
            "plain pure white seamless studio backdrop", "plain uniform pure white background"
        )
    style_medium = "studio photograph" if not nonreal else _FOLLOW_CLEAN_VIEW
    artistic_style = "realistic photography" if not nonreal else _FOLLOW_CLEAN_VIEW

    # V1.3 实测：H3-Image 用原 Qwen 口吻提示词 01=0.591 / 01↔02=0.555，
    # 改官方 <Picture 1> 句首口吻后降到 0.438 / 0.462（版式也更挤）→ 回退为原提示词
    if ref_mode == "h3_image":
        return orig

    if ref_mode == "flux3_klein":
        req = _join_en(
            f"Generate {line['view']} of the exact same person from the reference image.",
            f"Pose: {line['pose']}.",
            "Keep the exact same face, facial features, age, skin tone, hairstyle and the exact same outfit and shoes from the reference image; do not redesign the face or clothing.",
            bg, light, hygiene,
        )
        fallback = _join_en(
            (
                f"A studio photograph of the exact same person from the reference image in {line['view']}."
                if not nonreal else
                f"A clean character view matching the exact art style of the reference image: "
                f"the exact same person from the reference image in {line['view']}."
            ),
            f"{line['pose']}.",
            "The exact same face, facial features, age, skin tone, hairstyle and the exact same outfit and shoes as the reference image.",
            f"Framing: {line['framing']}.",
            bg, light, "sharp focus on the face", style, hygiene,
        )
        return {"prompt": fallback, "upsample_request": req, "tag": "flux3_caption"}

    if ref_mode == "fibo2_edit":
        caption = {
            "short_description": (
                line["short"] if not nonreal else
                f"A clean character view matching the exact art style of the reference image in {line['view']}."
            ),
            "objects": [
                {
                    "description": "the exact same person from <image_1>, wearing the exact same outfit and shoes as <image_1>, with the same facial features, age, skin tone, hairstyle and body proportions",
                    "location": "center",
                    "relative_size": "large, filling the frame" if slot_id != "02_fullbody_front" else "full height filling the frame",
                    "pose": line["pose"],
                    "expression": "neutral relaxed expression",
                    "clothing": "the exact same outfit and shoes as shown in <image_1>",
                    "orientation": "facing the camera" if slot_id in ("01_face_closeup", "02_fullbody_front") else ("left side profile" if slot_id in ("03_fullbody_side", "05_face_3q") else "back to the camera"),
                }
            ],
            "background_setting": bg,
            "lighting": {"conditions": "even flat diffused studio lighting" if not nonreal else light, "direction": "frontal", "shadows": "no cast shadow, no floor shadow"},
            "aesthetics": {"composition": "centered", "color_scheme": "neutral and balanced", "mood_atmosphere": "clean neutral studio" if not nonreal else "clean neutral background"},
            "photographic_characteristics": {"depth_of_field": "deep, all in focus", "focus": "sharp on the subject", "camera_angle": "eye level", "lens_focal_length": "portrait lens"},
            "style_medium": style_medium,
            "text_render": [],
            "context": "character reference studio photograph" if not nonreal else "character reference view matching the exact art style of the reference image",
            "artistic_style": artistic_style,
            "edit_instruction": _join_en(edit_line, bg, light, "Do not change the identity or outfit.", hygiene),
        }
        if style:
            caption["artistic_style"] = f"{artistic_style}, {style}"
        pt = json.dumps(caption, ensure_ascii=False)
        return {"prompt": pt, "upsample_request": None, "tag": "fibo2_vgl"}

    return orig


def adapt_slot_ref_source(ref_mode, slot_id, ref_source, spec, has_external=False):
    """V1.4 实测优化：character_pack + 参考图·锁人锁衣 有原参考照时，
    01 脸部特写 / 05 侧脸特写直接参考原照（external，高分辨率正脸），
    不再从 02/03 全身图的小脸派生；03/04/02 保持原链。
    FLUX3 的 01 实测会从 0.693 掉到 0.638，故 FLUX3 01 继续用 slot_2；其余三家按实测全收益。"""
    if not has_external:
        return ref_source
    if spec.get("asset_mode") != "character_pack" or spec.get("ref_intent") != "ref_keep_all":
        return ref_source
    if slot_id == "01_face_closeup" and ref_mode in ("qwen_image_2_1", "qwen_image_2_1_turbo", "h3_image"):
        return "external"
    if slot_id == "05_face_3q" and ref_mode in ("qwen_image_2_1", "qwen_image_2_1_turbo", "h3_image"):
        return "external"
    return ref_source


RESOLUTION_TIER_OPTIONS = [
    "2K (推荐默认)",
    "1K (省显存/快速)",
    "4K (真4K·需16G+显存)",
]
RESOLUTION_TIER_DEFAULT = RESOLUTION_TIER_OPTIONS[0]
RESOLUTION_TIER_SCALES = {
    RESOLUTION_TIER_OPTIONS[0]: ("2K", 1.0),
    RESOLUTION_TIER_OPTIONS[1]: ("1K", 0.75),
    RESOLUTION_TIER_OPTIONS[2]: ("4K", 1.5),
}


def _resolve_tier_scale(output_resolution):
    """解析输出分辨率档为 (tier_code, scale)；旧值/未知值回退默认 2K / 1.0。"""
    s = str(output_resolution or "").strip()
    if s.startswith("1K"):
        return "1K", 0.75
    if s.startswith("4K"):
        return "4K", 1.5
    if s.startswith("2K"):
        return "2K", 1.0
    for opt in RESOLUTION_TIER_OPTIONS:
        if s == opt:
            return RESOLUTION_TIER_SCALES[opt]
    return "2K", 1.0


class P1_AssetPromptHub:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "project_name": ("STRING", {"default": "MyShortDrama"}),
                "asset_mode": (
                    list(ASSET_MODE_OPTIONS),
                    {"default": ASSET_MODE_OPTIONS[0]},
                ),
                "style_preset": (list(STYLE_PRESET_OPTIONS), {"default": STYLE_DEFAULT}),
                "subject_prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "25-year-old East Asian woman wearing a dark tailored trench coat, white knit sweater, dark trousers and black leather shoes",
                    },
                ),
                "background_tone": (list(BG_PRESETS.keys()), {"default": DEFAULT_BG}),
                "ref_intent": (REF_INTENT_OPTIONS, {"default": REF_INTENT_OPTIONS[0]}),
            },
            "optional": {
                "custom_style_anchor": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "placeholder": "可选：接 Qwen-VL 反推的全局画风/年代/材质描述（绝不要带人物长相或场景物体）",
                    },
                ),
                "negative_extra": ("STRING", {"default": ""}),
                "asset_name": (
                    "STRING",
                    {
                        "default": "",
                        "placeholder": "可选：角色/道具/场景名，如 lin_wan 或 palace_hall，留空写默认目录",
                    },
                ),
                "project_config": ("STRING", {"forceInput": True}),
                "output_resolution": (
                    RESOLUTION_TIER_OPTIONS,
                    {"default": RESOLUTION_TIER_DEFAULT},
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("asset_spec_json", "negative_prompt", "h3_ref_prompt", "asset_mode")
    FUNCTION = "build_specs"
    CATEGORY = "P1_时光"

    @classmethod
    def IS_CHANGED(cls, project_name=None, style_preset=None, **kwargs):
        if kwargs.get("project_config"):
            return ""
        if style_preset == STYLE_INHERIT:
            return project_style_mtime(project_name)
        return ""

    def build_specs(
        self,
        project_name,
        asset_mode,
        style_preset,
        subject_prompt,
        background_tone,
        custom_style_anchor="",
        negative_extra="",
        ref_intent=None,
        asset_name="",
        project_config="",
        output_resolution=RESOLUTION_TIER_DEFAULT,
    ):
        cfg = parse_project_config(project_config)
        if cfg:
            project_name = cfg["project_name"] or "MyShortDrama"
            style_preset = cfg["style_preset"] or STYLE_DEFAULT
            local_anchor = str(custom_style_anchor or "").strip()
            resolved_custom_anchor = local_anchor or cfg.get("custom_style_anchor", "")
            resolved_preset = style_preset
            style_info = {
                "style_preset": style_preset,
                "resolved_style_preset": resolved_preset,
                "custom_style_anchor": resolved_custom_anchor,
                "style_inherited": True,
                "style_inherit_reason": "project_config",
            }
            config_source = "P1_ProjectConfig"
        else:
            style_info = resolve_project_style(
                project_name, style_preset, custom_style_anchor,
                updated_by="P1_AssetPromptHub",
            )
            resolved_preset = style_info.get("resolved_style_preset") or style_preset
            resolved_custom_anchor = style_info.get("custom_style_anchor") or ""
            config_source = ""
        base_style = STYLE_PRESETS.get(resolved_preset, "")
        style_parts = [p.strip() for p in (base_style, resolved_custom_anchor.strip()) if p.strip()]
        style_anchor = ", ".join(style_parts)
        style_clause = f" {style_anchor}." if style_anchor.strip() else ""

        if _is_follow_or_2d_style(resolved_preset):
            bg_desc = _FLAT_BG_FOLLOW
        else:
            bg_desc = BG_PRESETS.get(background_tone, BG_PRESETS[DEFAULT_BG])

        no_text_hygiene = (
            "no text, no captions, no labels, no borders, no grid lines, "
            "no frames, no watermarks, no color swatches, no logo"
        )
        if _is_follow_or_2d_style(resolved_preset):
            flat_light = _FLAT_LIGHT_FOLLOW
        else:
            flat_light = (
                "even flat diffused studio lighting, no cast shadow, no floor shadow, "
                "zero dramatic color cast, neutral white balance"
            )

        # 中文下拉 → 内部英文 id（兼容旧英文值/旧脚本）
        mode_id = ASSET_MODE_IDS.get(asset_mode)
        if mode_id is None:
            raise ValueError(
                f"P1_资产总控: 未知 asset_mode '{asset_mode}'，可选：{ASSET_MODE_OPTIONS}"
            )
        intent = REF_INTENT_IDS.get(ref_intent, REF_INTENT_IDS[REF_INTENT_OPTIONS[0]])

        slots = []
        base_neg = (
            "text, watermark, label, subtitle, border, frame, grid, split screen, "
            "collage, duplicate person, extra limbs, distorted face, blurry, lowres"
        )

        if mode_id == "character_pack":
            # 参考链（反转后）：02 正面全身 = 根槽（吃完整 subject_prompt 把风衣/裤子/鞋定死，
            # 有 external_ref_image 时它参考外部图）；01 大脸 / 03 侧面 / 04 背面 都从 02 派生；
            # 05 侧脸特写从 03（严格 90° 侧面）派生——参考正脸图模型只会给浅 3/4（约 15-25°），
            # 参考侧身才能出真侧脸；且 01 提示词里绝不写 subject_prompt（写了裤子/鞋模型就画全身）。
            subject_clean = (subject_prompt or "").strip()
            if intent == "text_only" and not subject_clean:
                raise ValueError(
                    "P1_资产总控: ref_intent=「纯文生开局」必须在 subject_prompt 填写主体描述，"
                    "例如 '25-year-old woman wearing ...'，不能留空"
                )
            if intent == "ref_swap_outfit" and not subject_clean:
                raise ValueError(
                    "P1_资产总控: ref_intent=「参考图·文字换装」必须在 subject_prompt 填写新服装/鞋，"
                    "例如 'red qipao dress, white canvas sneakers'；锁人锁原衣请选「参考图·锁人锁衣」"
                )

            if intent == "text_only":
                # 纯文生开局：根槽不吃参考图（即使接了 external_ref_image 也忽略）
                slot2_ref_source = "none"
                slot2_req = {}
                slot2_prompt = (
                    f"Full-body head-to-toe standing shot of {subject_prompt}, "
                    f"facing straight forward, relaxed standing pose, arms naturally at sides, full height filling the frame cleanly. "
                    f"{bg_desc}. {flat_light}.{style_clause} {no_text_hygiene}."
                )
            elif intent == "ref_keep_all":
                # 参考图出角色卡：锁人 + 锁原衣，把参考图转成白底标准正面全身。
                # subject_prompt 整栏忽略（不追加任何文字，避免“风衣/裤子”之类默认残留把原衣顶掉）
                slot2_ref_source = "external"
                slot2_req = {"require_external": True}
                slot2_prompt = (
                    "Full-body head-to-toe standing shot of the exact same person from the reference image, "
                    "standing straight facing the camera, relaxed standing pose, arms naturally at sides, full height filling the frame cleanly. "
                    "Strictly KEEP the same face, facial features, age, hairstyle, body proportions and the EXACT SAME outfit from the reference image "
                    "(garment design, color, material, layers, accessories and shoes must stay unchanged) — do NOT redesign or replace the clothing. "
                    "If the reference image is not full-body, complete the unseen lower body and shoes consistently with the same outfit. "
                    f"{bg_desc}. {flat_light}.{style_clause} {no_text_hygiene}."
                )
            elif intent == "ref_swap_outfit_image":
                # 双图换装：Picture 1 = 人物(external_ref_image)，Picture 2 = 服装(outfit_ref_image)
                # （EditPlus 会把每张参考图自动拼成 "Picture 1: <vision>Picture 2: <vision>" 前缀）
                slot2_ref_source = "external"
                slot2_req = {"require_external": True, "use_outfit_ref": True}
                slot2_prompt = (
                    "Picture 1 is the person, Picture 2 is the target outfit. "
                    "Full-body head-to-toe standing shot of the exact same person from Picture 1, "
                    "standing straight facing the camera, relaxed standing pose, arms naturally at sides, full height filling the frame cleanly. "
                    "Strictly KEEP the face, facial features, age, hairstyle and body proportions from Picture 1. "
                    "COMPLETELY REPLACE the entire outfit and footwear of the person in Picture 1 with the outfit shown on Picture 2 exactly as depicted "
                    "(garment types, cut, design, color, material, layers, patterns, accessories and shoes must match Picture 2) — "
                    "do NOT keep any clothing from Picture 1; the person wears ONLY the outfit from Picture 2. "
                    f"{bg_desc}. {flat_light}.{style_clause} {no_text_hygiene}."
                )
            else:  # ref_swap_outfit
                # 参考图换装：锁脸，全身服装鞋履整套换成 subject_prompt
                slot2_ref_source = "external"
                slot2_req = {"require_external": True}
                slot2_prompt = (
                    "Full-body head-to-toe standing shot of the exact same person from the reference image, "
                    "standing straight facing the camera, relaxed standing pose, arms naturally at sides, full height filling the frame cleanly. "
                    "Strictly KEEP the same face, facial features, age and hairstyle from the reference image. "
                    f"COMPLETELY REPLACE the entire outfit and footwear with: {subject_clean}. "
                    "The new outfit must fit the same body proportions naturally; keep the same pose and framing. "
                    f"{bg_desc}. {flat_light}.{style_clause} {no_text_hygiene}."
                )

            slots = [
                {
                    "id": "01_face_closeup",
                    "label": "脸部高清特写",
                    "role": "face",
                    "ref_source": "slot_2",
                    "w": 896,
                    "h": 1152,
                    "prompt": (
                        "Close-up head and shoulders portrait of the exact same person from the reference image, "
                        "camera pushed in to fill the frame with the face and upper chest, facing straight toward camera, "
                        "sharp eyes and facial features, neutral relaxed expression, "
                        "consistent facial features, hairstyle, and collar and neckline from the reference. "
                        f"{bg_desc}. {flat_light}.{style_clause} {no_text_hygiene}."
                    ),
                },
                {
                    "id": "02_fullbody_front",
                    "label": "正面全身",
                    "role": "body_front",
                    "ref_source": slot2_ref_source,
                    "w": 768,
                    "h": 1280,
                    "prompt": slot2_prompt,
                    **slot2_req,
                },
                {
                    "id": "03_fullbody_side",
                    "label": "90度侧面全身",
                    "role": "body_side",
                    "ref_source": "slot_2",
                    "w": 768,
                    "h": 1280,
                    "prompt": (
                        f"Rotate the exact same person from the reference image into a strict 90-degree left side profile full-body standing shot. "
                        f"Head, face, gaze, torso, and feet all pointing strictly sideways to the left, NOT looking at the camera, only one side of the face visible. "
                        f"Keep the exact same outfit silhouette, garment length, accessories, and footwear as the reference, with the same hairstyle and proportions. "
                        f"{bg_desc}. {flat_light}.{style_clause} {no_text_hygiene}."
                    ),
                },
                {
                    "id": "04_fullbody_back",
                    "label": "背面全身",
                    "role": "body_back",
                    "ref_source": "slot_2",
                    "w": 768,
                    "h": 1280,
                    "prompt": (
                        f"Rotate the exact same person from the reference image 180 degrees into a pure rear back-view full-body standing shot. "
                        f"The person has their back completely turned away from the camera, showing ONLY the back of the head, back of the hair, "
                        f"back of the outfit and the heels of the footwear. Face, eyes, nose, and front of clothing are completely hidden and NOT visible. "
                        f"Keep the exact same garment length, color, fabric, and footwear from the reference. "
                        f"{bg_desc}. {flat_light}.{style_clause} {no_text_hygiene}."
                    ),
                },
                {
                    "id": "05_face_3q",
                    "label": "90度侧脸特写",
                    "role": "face_3q",
                    "ref_source": "slot_3",
                    "w": 1024,
                    "h": 1024,
                    "prompt": (
                        "Strict 90-degree side-profile close-up head and shoulders portrait of the exact same person from the reference image, "
                        "camera pushed in to fill the frame with the face in profile and the upper chest, "
                        "facing strictly to the left in full profile, nose and chin pointing toward the left edge of the frame, NOT facing the camera, "
                        "only one eye and one ear visible, the far eye completely hidden behind the nose bridge. "
                        "Consistent facial features, hairstyle, and collar and neckline from the reference. "
                        f"{bg_desc}. {flat_light}.{style_clause} {no_text_hygiene}."
                    ),
                },
            ]
            for _sl in slots:
                _p = _sl.get("prompt", "").rstrip()
                if _ASSET_PROPORTION_GUARD not in _p:
                    _p = (_p[:-1] if _p.endswith(".") else _p) + ". " + _ASSET_PROPORTION_GUARD + "."
                    _sl["prompt"] = _p
            h3_ref_prompt = (
                "<Picture 1> is the character's primary face and outfit reference. "
                "There is exactly ONE person matching <Picture 1> in the shot. "
                "Re-light the character naturally to match the scene environment."
            )

        elif mode_id == "creature_pack":
            # 生物/怪兽/机甲设定：5 槽与 character_pack 对应，直接复用版式4（双大脸+三全身）
            # ref_intent 只支持「纯文生开局」和「参考图·锁人锁衣」；换装类仅人物模式支持
            # 正向提示词只用抽象中性词，不写任何会诱导脑补的具体部位/装备名词（防脑补词统一放 base_neg）
            subject_clean = (subject_prompt or "").strip()
            if intent not in ("text_only", "ref_keep_all"):
                raise ValueError(
                    "P1_资产总控: 生物/怪兽/机甲设定仅支持 ref_intent=「纯文生开局」或「参考图·锁人锁衣」；"
                    "「参考图·文字换装 / 参考图·双图换装」仅角色资产卡支持"
                )
            if intent == "text_only" and not subject_clean:
                raise ValueError(
                    "P1_资产总控: 生物/怪兽/机甲设定 ref_intent=「纯文生开局」必须在 subject_prompt 填写主体描述，"
                    "例如 'a bipedal dragon with dark emerald hide'，不能留空"
                )
            # 纯文生主体描述里若自带脑补词，也从生成用的文本中剔除（不修改用户输入本身）
            for _bw in ("wings", "armor", "mecha", "mechanical", "scales", "fur", "helmet", "snout"):
                subject_clean = re.sub(r"(?i)\b" + re.escape(_bw) + r"\b", "", subject_clean)
            subject_clean = re.sub(r"\s+", " ", subject_clean).strip(" ,;")
            ctail = f"{bg_desc}. {flat_light}.{style_clause} {no_text_hygiene}."
            no_human_tail = "NO humanization, NO added human garments, NO added human footwear. "
            preserve = (
                "strictly preserving the exact same anatomy, body proportions, silhouette, colors, markings, "
                "and surface style from the reference image without adding any new objects or attachments."
            )
            preserve_text_only = (
                "strictly preserving the exact same anatomy, body proportions, silhouette, colors, markings, "
                "and surface style without adding any new objects or attachments."
            )
            if intent == "text_only":
                slot2_ref_source = "none"
                slot2_req = {}
                slot2_head = (
                    f"Full-body head-to-toe or nose-to-tail view of {subject_clean}, facing straight forward, "
                    f"complete body fully visible and filling the frame cleanly, {preserve_text_only} "
                    f"{no_human_tail}"
                )
            else:
                slot2_ref_source = "external"
                slot2_req = {"require_external": True}
                slot2_head = (
                    "Full-body head-to-toe or nose-to-tail view of the exact same subject from the reference image, "
                    f"facing straight forward, complete body fully visible and filling the frame cleanly, {preserve} "
                    f"{no_human_tail}"
                )
            slot2_prompt = slot2_head + ctail
            slots = [
                {
                    "id": "01_face_closeup",
                    "label": "头部正面特写",
                    "role": "face",
                    "ref_source": "slot_2",
                    "w": 896,
                    "h": 1152,
                    "prompt": (
                        "Front close-up of the head of the exact same subject from the reference image, "
                        "camera pushed in to fill the frame with the head and upper body, facing straight toward the camera, "
                        f"neutral relaxed expression, {preserve} {no_human_tail}{ctail}"
                    ),
                },
                {
                    "id": "02_fullbody_front",
                    "label": "正面全身",
                    "role": "body_front",
                    "ref_source": slot2_ref_source,
                    "w": 768,
                    "h": 1280,
                    "prompt": slot2_prompt,
                    **slot2_req,
                },
                {
                    "id": "03_fullbody_side",
                    "label": "90度左侧面全身",
                    "role": "body_side",
                    "ref_source": "slot_2",
                    "w": 768,
                    "h": 1280,
                    "prompt": (
                        "Strict 90-degree left side-profile full-body view of the exact same subject from the reference image. "
                        "Head, gaze, torso and limbs pointing strictly sideways to the left, NOT facing the camera, only one side visible. "
                        f"{preserve} {no_human_tail}{ctail}"
                    ),
                },
                {
                    "id": "04_fullbody_back",
                    "label": "纯背面全身",
                    "role": "body_back",
                    "ref_source": "slot_2",
                    "w": 768,
                    "h": 1280,
                    "prompt": (
                        "Rotate the exact same subject from the reference image 180 degrees into a pure rear back-view full-body shot. "
                        "Back completely turned away from the camera, showing only the natural continuous back of the head and rear body "
                        "matching the exact same color, texture and art style as the reference image; face and front features completely hidden and NOT visible. "
                        f"{preserve} {no_human_tail}{ctail}"
                    ),
                },
                {
                    "id": "05_face_3q",
                    "label": "90度左侧头部特写",
                    "role": "face_3q",
                    "ref_source": "slot_3",
                    "w": 1024,
                    "h": 1024,
                    "prompt": (
                        "Strict 90-degree left side-profile close-up of the head of the exact same subject from the reference image, "
                        "camera pushed in to fill the frame with the head and upper shoulders, facing strictly to the left in full profile, "
                        "nose or front of the face pointing toward the left edge of the frame, NOT facing the camera, "
                        "only one eye and one side of the head visible, the far eye hidden behind the front of the face. "
                        f"{preserve} {no_human_tail}{ctail}"
                    ),
                },
            ]
            base_neg = (
                "text, watermark, label, subtitle, border, frame, grid, split screen, "
                "collage, duplicate subject, extra limbs, distorted face, blurry, lowres, "
                "extra wings, mechanical wings, armor, backpack, jetpack, extra accessories, "
                "3d realistic fur if 2d reference"
            )
            h3_ref_prompt = (
                "<Picture 1> is the primary design reference for the subject. "
                "There is exactly ONE subject matching <Picture 1> in the shot; "
                f"{preserve} Re-light it naturally to match the scene environment."
            )

        elif mode_id == "expression_pack":
            # 5 表情特写：每个槽都直接吃 external_ref_image（同一人物参考图），只改表情、锁人锁衣
            default_exprs = [
                ("01_expr_happy", "开心", "bright joyful open smile slightly showing teeth, warmly crinkled laughing eyes, lifted cheeks"),
                ("02_expr_angry", "愤怒", "intense angry frown, deeply furrowed brows, piercing glare, tight jaw, keep the exact same facial structure, face shape, cheeks and age as the reference image"),
                ("03_expr_sad", "悲伤", "deeply sorrowful heartbroken expression, inner eyebrows pulled up in distress, glistening teary eyes, downturned mouth corners"),
                ("04_expr_surprised", "惊讶", "startled shocked expression, wide open eyes, raised high eyebrows, mouth open in a clear surprised O-shape"),
                ("05_expr_smirk", "自信冷笑", "confident cocky smirk, one mouth corner sharply curled up in a lopsided sneer, narrowed half-lidded eyes, one eyebrow raised, slight chin tilt down, clearly smug and mischievous"),
            ]
            # 防残留串台：只有 subject_prompt 里出现 "|" 才当自定义情绪（最多 5 个，不足用默认补齐）；否则整栏忽略
            exprs = [e[2] for e in default_exprs]
            if "|" in (subject_prompt or ""):
                custom = [p.strip() for p in subject_prompt.split("|")]
                custom = [c for c in custom if c][:5]
                for i, c in enumerate(custom):
                    exprs[i] = c
            slots = []
            for (sid, cn, _d), ex in zip(default_exprs, exprs):
                slots.append(
                    {
                        "id": sid,
                        "label": f"表情特写·{cn}",
                        "role": "expression",
                        "ref_source": "external",
                        "require_external": True,
                        "w": 896,
                        "h": 1152,
                        "prompt": (
                            "Head-and-shoulders close-up portrait of the exact same person from the reference image, "
                            "facing straight toward the camera, face and upper chest filling the frame. "
                            "Keep exactly the same facial features, age, hairstyle, collar/neckline and outfit as the reference image — "
                            f"change ONLY the facial expression: {ex}. "
                            f"{bg_desc}. {flat_light}.{style_clause} {no_text_hygiene}."
                        ),
                    }
                )
            h3_ref_prompt = (
                "<Picture 1> is the character's emotion close-up reference (same person as the character sheet); "
                "match this face identity and use the matching expression reference when the shot calls for that emotion."
            )

        elif mode_id == "prop_pack":
            prop_intent = intent
            if prop_intent == "text_only" and not (subject_prompt or "").strip():
                raise ValueError(
                    "P1_资产总控: 道具设定 ref_intent=「纯文生开局」必须在 subject_prompt 填写道具描述，"
                    "例如 'an antique brass oil lamp'，不能留空"
                )
            if prop_intent in ("ref_swap_outfit", "ref_swap_outfit_image"):
                raise ValueError(
                    "P1_资产总控: 道具设定只支持 ref_intent=「纯文生开局」或「参考图·锁人锁衣」；"
                    "「参考图·文字换装 / 参考图·双图换装」只有角色资产卡可用"
                )
            if prop_intent == "text_only":
                prop_root_ref = "none"
                prop_root_req = {}
                prop_root_text = f"Clean product-style studio reference shot of {subject_prompt}, front 3/4 view, centered with generous margin. "
            elif prop_intent == "ref_keep_all":
                prop_root_ref = "external"
                prop_root_req = {"require_external": True}
                prop_root_text = (
                    "Clean product-style studio reference shot of the exact same object from the reference image, "
                    "front 3/4 view, centered with generous margin. "
                )
            else:
                prop_root_ref = "external"
                prop_root_req = {}
                prop_root_text = f"Clean product-style studio reference shot of {subject_prompt}, front 3/4 view, centered with generous margin. "

            # 4 视图道具包（对标道具参考卡样张：前3/4主视 / 正侧 / 后3/4 / 正前）：
            # 01 = 根槽（纯文生 或 吃外部参考图）；02/03/04 都从 01 派生，保持同一物件。
            _prop_tail = f"{bg_desc}. {flat_light}.{style_clause} {no_text_hygiene}."
            slots = [
                {
                    "id": "01_prop_front34",
                    "label": "道具正面3/4主视",
                    "role": "prop_front34",
                    "ref_source": prop_root_ref,
                    "w": 1024,
                    "h": 1024,
                    "prompt": (
                        f"{prop_root_text}"
                        f"The whole object is fully visible and centered with generous margin around it, soft contact shadow beneath. "
                        f"{_prop_tail}"
                    ),
                    **prop_root_req,
                },
                {
                    "id": "02_prop_side",
                    "label": "道具正侧面",
                    "role": "prop_side",
                    "ref_source": "slot_1",
                    "w": 1024,
                    "h": 1024,
                    "prompt": (
                        "Rotate the exact same object from the reference image into a strict 90-degree side profile view (full side view). "
                        "The object is turned completely sideways so ONLY its side silhouette and side edge are visible; "
                        "the front face of the object is hidden and NOT facing the camera. "
                        "Whole object centered and fully visible with generous margin, identical proportions, materials, color, wear, scratches and details, soft contact shadow beneath. "
                        f"{_prop_tail}"
                    ),
                },
                {
                    "id": "03_prop_rear34",
                    "label": "道具后3/4视角",
                    "role": "prop_rear34",
                    "ref_source": "slot_1",
                    "w": 1024,
                    "h": 1024,
                    "prompt": (
                        "Rotate the exact same object from the reference image 180 degrees to show its BACK: rear three-quarter view shot from behind at a 45-degree angle, "
                        "the back of the object faces the camera and one side is visible; the front face, dial and front details are completely hidden and NOT visible. "
                        "Whole object centered and fully visible with generous margin, identical proportions, materials, color, wear, scratches and details, soft contact shadow beneath. "
                        f"{_prop_tail}"
                    ),
                },
                {
                    "id": "04_prop_front",
                    "label": "道具正前面",
                    "role": "prop_front",
                    "ref_source": "slot_1",
                    "w": 1024,
                    "h": 1024,
                    "prompt": (
                        "Straight-on front view: the same object from the reference image turned to face the camera directly head-on, "
                        "camera at eye level, zero tilt and zero three-quarter angle, perfectly symmetrical upright front view, front face fully visible. "
                        "Whole object centered and fully visible with generous margin, identical proportions, materials, color, wear, scratches and details, soft contact shadow beneath. "
                        f"{_prop_tail}"
                    ),
                },
            ]
            h3_ref_prompt = "<Picture 3> is the exact key prop design carried/used in the scene."

        else:
            raise ValueError(f"P1_资产总控: 不支持的 asset_mode '{asset_mode}'")

        if negative_extra.strip():
            base_neg = f"{base_neg}, {negative_extra.strip()}"

        res_tier, res_scale = _resolve_tier_scale(output_resolution)
        if res_scale != 1.0:
            for sl in slots:
                sl["w"] = max(256, int(round(sl["w"] * res_scale / 32.0)) * 32)
                sl["h"] = max(256, int(round(sl["h"] * res_scale / 32.0)) * 32)

        spec = {
            "project_name": project_name.strip() or "MyShortDrama",
            "asset_name": _safe_name(asset_name),
            "asset_mode": mode_id,
            "output_resolution": res_tier,
            "resolution_scale": res_scale,
            "ref_intent": (intent if mode_id in ("character_pack", "creature_pack") else ""),
            "style_preset": style_preset,
            "resolved_style_preset": resolved_preset,
            "custom_style_anchor": resolved_custom_anchor,
            "style_anchor": style_anchor,
            "style_inherited": bool(style_info.get("style_inherited", False)),
            "style_inherit_reason": style_info.get("style_inherit_reason", ""),
            "background_tone": background_tone,
            "slots": slots,
        }
        if config_source:
            spec["config_source"] = config_source
        # asset_mode（内部英文 id）→ 接排版器的 asset_mode 口做“模式→版式”自动联动
        return (json.dumps(spec, ensure_ascii=False, indent=2), base_neg, h3_ref_prompt, mode_id)

