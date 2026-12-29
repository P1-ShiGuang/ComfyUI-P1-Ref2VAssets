# -*- coding: utf-8 -*-
"""P1_360° 全景场景工作流 V3 的共享常量与提示词模板（纯 Python，无 torch / ComfyUI 依赖）。

V3 模型：
  - qwen_image_2_1       : Qwen-Image 2.1 底模 int8，无 LoRA；40 步 / CFG 1 / euler / simple
  - qwen_image_2_1_turbo : Qwen-Image 2.1 turbo int8 蒸馏版，无 LoRA；8 步 / CFG 1 / euler / simple
  - h3_image             : MiniMax H3-Image int8，无 LoRA；6 步 / CFG 1 / euler / simple

两种参考模式：
  - 无外部参考（文字→自参考）：先用文字生成 1280×720 普通透视 seed（可展开底图），
    再把 seed 当唯一参考生成 2880×1440 2:1 全景；
  - 有外部参考 1-4 张：外部参考图直接走 360 参考扩展。
"""
import json
import os
import re
import tempfile
from datetime import datetime

DEFAULT_SCENE_PROMPT = (
    "a traditional Chinese palace hall interior with dark carved wooden beams, red lacquered columns, "
    "painted folding screens, hanging warm lanterns, long console tables, gray stone paving, and bright "
    "courtyard daylight mixed with warm lantern light"
)

# 模型 id（与资产卡 ref_mode / 目录命名保持一致）
PANO_MODEL_QWEN = "qwen_image_2_1"
PANO_MODEL_QWEN_TURBO = "qwen_image_2_1_turbo"
PANO_MODEL_H3 = "h3_image"
QWEN_PANO_MODELS = (PANO_MODEL_QWEN, PANO_MODEL_QWEN_TURBO)
PANO_MODEL_OPTIONS = [PANO_MODEL_QWEN, PANO_MODEL_QWEN_TURBO, PANO_MODEL_H3]

# 参考模式（中文下拉显示；内部 spec 用英文 id）
REF_MODE_EXTERNAL = "有外部参考 1-4 张"
REF_MODE_SELF = "无外部参考（文字→自参考）"
REF_MODE_OPTIONS = [REF_MODE_EXTERNAL, REF_MODE_SELF]
DEFAULT_REF_MODE = REF_MODE_EXTERNAL
REF_MODE_IDS = {
    REF_MODE_EXTERNAL: "external_reference",
    REF_MODE_SELF: "self_reference",
}
REF_MODE_IDS.update({v: v for v in list(REF_MODE_IDS.values())})

PANO_WIDTH = 2880
PANO_HEIGHT = 1440
SEED_WIDTH = 1280
SEED_HEIGHT = 720
ENCODE_RESOLUTION = 1088

# 全景输出分辨率档位（P1_360ScenePromptHub 的 pano_resolution 下拉）
PANO_RESOLUTION_2048 = "2048x1024 (省显存推荐)"
PANO_RESOLUTION_2880 = "2880x1440 (高配24G+)"
PANO_RESOLUTION_1536 = "1536x768 (低显存8-12G)"
PANO_RESOLUTION_OPTIONS = [
    PANO_RESOLUTION_2048,
    PANO_RESOLUTION_2880,
    PANO_RESOLUTION_1536,
]
PANO_RESOLUTION_SIZES = {
    PANO_RESOLUTION_2048: (2048, 1024),
    PANO_RESOLUTION_2880: (2880, 1440),
    PANO_RESOLUTION_1536: (1536, 768),
}
# 默认 2880x1440：旧工作流 / 旧 AP1_不传 pano_resolution 时保持原行为不变
PANO_RESOLUTION_DEFAULT = PANO_RESOLUTION_2880


def resolve_pano_resolution(pano_resolution=None):
    """下拉标签 -> (width, height)；空值回退旧默认 2880x1440。"""
    if not pano_resolution:
        return PANO_WIDTH, PANO_HEIGHT
    size = PANO_RESOLUTION_SIZES.get(pano_resolution)
    if size is None:
        raise ValueError(
            "P1_360ScenePromptHub: 未知 pano_resolution=%r，可选：%s"
            % (pano_resolution, PANO_RESOLUTION_OPTIONS)
        )
    return int(size[0]), int(size[1])

# 固定 equirect 补丁参数（仅 Qwen 全景阶段使用）
ROLL_MODE = "random_per_step"
ROLL_SEED = 0
ROLL_FEATHER_COLUMNS = 0
ROLL_START_PERCENT = 0.0


def clean_scene_prompt(scene_prompt):
    scene = re.sub(r"\s+", " ", str(scene_prompt or "").strip())
    scene = scene.rstrip(" .。")
    if not scene:
        raise ValueError(
            "P1_360ScenePromptHub: scene_prompt 不能为空；请写英文场景描述（陈设/材质/光线），"
            "不要写 360/equirectangular/seamless 等指令词，节点会自动套对应提示词。"
        )
    return scene


def _same_scene_phrase(scene):
    """有参考模板里接在 'of ...' 之后的同场景短语（避免 'of the same a ...' 这类冠词重复）。"""
    m = re.match(r"^(?:a|an|the)\s+(.+)$", scene, flags=re.IGNORECASE)
    if m:
        return "the same " + m.group(1)
    return "the same scene: " + scene


# 跨工作流画风同步（键名与资产工作流 #4 style_preset 逐字一致）
STYLE_INHERIT = "继承项目画风 (读 project_style.json)"
STYLE_DEFAULT = "写实电影感 (Cinematic Realism)"
STYLE_CUSTOM = "自定义 (使用风格文本)"
STYLE_FOLLOW_REF = "跟随参考图画风 (锁原图风格)"
SCENE_STYLE_PRESETS = {
    "写实电影感 (Cinematic Realism)": (
        "cinematic live-action film still, 35mm film grain, authentic architectural materials, "
        "realistic surface response, natural environmental lighting, high dynamic range"
    ),
    "3D 国漫厚涂 (3D Donghua / Stylized CG)": (
        "high-end 3D animated feature film environment, stylized PBR architectural shaders, "
        "rich painterly textures, volumetric environmental lighting"
    ),
    "2D 漫剧赛璐璐 (2D Anime / Cel-Shaded)": (
        "clean 2D anime background art, crisp architectural line art, consistent cel-shaded environment, "
        "cohesive color blocking, studio anime key background quality"
    ),
    "古风影视写实 (Historical Drama Realism)": (
        "cinematic historical drama live-action set photography, authentic period architecture and "
        "craftsmanship, natural weathered wood and stone textures, subtle filmic softness"
    ),
    STYLE_CUSTOM: "",
    STYLE_FOLLOW_REF: (
        "strictly match the exact art style, rendering medium, color palette and visual aesthetic of the reference image"
    ),
}
STYLE_PRESET_OPTIONS = [STYLE_INHERIT] + list(SCENE_STYLE_PRESETS.keys())


def _safe_name(name, default=""):
    """项目/资产名统一清洗（非法字符、..、首尾点空格）；空则回退 default。"""
    s = str(name or "").replace("..", "_")
    s = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", s).strip(" .")
    return s or default


def parse_project_config(raw):
    """解析 P1_ProjectConfig 输出（JSON 字符串或 dict）；空/无效返回 None。"""
    if isinstance(raw, dict):
        data = raw
    else:
        s = str(raw or "").strip()
        if not s:
            return None
        try:
            data = json.loads(s)
        except Exception:
            return None
    if not isinstance(data, dict):
        return None
    pn = str(data.get("project_name") or "").strip()
    sp = str(data.get("style_preset") or "").strip()
    if not pn or not sp:
        return None
    return {
        "node": str(data.get("node") or "P1_ProjectConfig"),
        "version": str(data.get("version") or "1.0"),
        "project_name": _safe_name(pn, "MyShortDrama"),
        "style_preset": sp,
        "custom_style_anchor": str(data.get("custom_style_anchor") or "").strip(),
    }


def _output_directory(output_dir=None):
    if output_dir:
        return str(output_dir)
    try:
        import folder_paths
        return folder_paths.get_output_directory()
    except Exception:
        env_dir = os.environ.get("P1_OUTPUT_DIR")
        if env_dir:
            return env_dir
        raise RuntimeError("scene_common: 无法解析 ComfyUI 输出目录（folder_paths 不可用）")


def project_style_path(project_name, output_dir=None):
    safe_proj = _safe_name(project_name, "MyShortDrama")
    return os.path.join(_output_directory(output_dir), "P1_Assets", safe_proj, "project_style.json")


def read_project_style(project_name, output_dir=None):
    """返回 (data, reason)。data 为 dict 或 None；reason 为空表示有效。"""
    path = project_style_path(project_name, output_dir)
    if not os.path.exists(path):
        return None, "missing"
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as ex:
        return None, f"parse_error: {type(ex).__name__}: {ex}"
    if not isinstance(data, dict):
        return None, "invalid_json: not an object"
    if not str(data.get("style_preset") or "").strip():
        return None, "missing_style_preset"
    return data, ""


def write_project_style(project_name, style_preset, custom_style_anchor="", updated_by="", output_dir=None):
    """原子写 project_style.json（临时文件 + os.replace）。"""
    path = project_style_path(project_name, output_dir)
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    payload = {
        "project_name": str(project_name or "").strip() or "MyShortDrama",
        "style_preset": str(style_preset or "").strip(),
        "custom_style_anchor": str(custom_style_anchor or "").strip(),
        "updated_by": str(updated_by or "").strip(),
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    fd, tmp = tempfile.mkstemp(prefix=".project_style.", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return path


def project_style_mtime(project_name, output_dir=None):
    try:
        path = project_style_path(project_name, output_dir)
        return os.path.getmtime(path) if os.path.exists(path) else "missing"
    except Exception:
        return "missing"


def resolve_project_style(project_name, style_preset, custom_style_anchor="", updated_by="", output_dir=None):
    """解析继承/具体画风并处理 project_style.json 读写与回退记录。"""
    selected = str(style_preset or "").strip()
    cur_anchor = str(custom_style_anchor or "").strip()
    info = {
        "style_preset": selected,
        "resolved_style_preset": selected,
        "custom_style_anchor": cur_anchor,
        "style_inherited": False,
        "style_inherit_reason": "",
    }
    if selected == STYLE_INHERIT:
        data, reason = read_project_style(project_name, output_dir)
        if data is not None:
            file_preset = str(data.get("style_preset") or "").strip()
            file_anchor = str(data.get("custom_style_anchor") or "").strip()
            if file_preset == STYLE_INHERIT:
                resolved = STYLE_DEFAULT
                reason2 = "inherited_preset_is_inherit"
                inherited = False
            elif file_preset not in SCENE_STYLE_PRESETS:
                resolved = STYLE_DEFAULT
                reason2 = f"invalid_style_preset: {file_preset}"
                inherited = False
            else:
                resolved = file_preset
                reason2 = ""
                inherited = True
            info["resolved_style_preset"] = resolved
            info["custom_style_anchor"] = cur_anchor if cur_anchor else file_anchor
            info["style_inherited"] = inherited
            info["style_inherit_reason"] = reason2
        else:
            info["resolved_style_preset"] = STYLE_DEFAULT
            info["style_inherited"] = False
            info["style_inherit_reason"] = reason or "missing"
            info["custom_style_anchor"] = cur_anchor
    else:
        info["resolved_style_preset"] = selected
        info["custom_style_anchor"] = cur_anchor
        try:
            write_project_style(project_name, selected, cur_anchor, updated_by, output_dir)
            info["style_file_written"] = True
        except Exception as ex:
            info["style_file_written"] = False
            info["style_write_error"] = f"{type(ex).__name__}: {ex}"
    return info


def _style_clause(style_anchor):
    anchor = str(style_anchor or "").strip().strip(", ").rstrip(".")
    return f" {anchor}." if anchor else ""


def build_seed_prompt(scene_prompt, style_anchor=""):
    """自参考 stage-0：普通透视、正对中轴、左右对称、天花/地面完整的“可展开底图”。

    实测（H3 / Qwen 自参考）：如果只给普通斜角厅堂词，seed 的消失点偏、左右边缘被裁，
    后续 H3 参考扩展会出现跨格重复/接缝崩；所以 seed 必须明确中轴、对称、广角、
    主开口居中、上下空间完整。模板保持通用（不含具体题材词）。
    style_anchor 非空时放在场景内容之后、几何/空镜约束之前。
    """
    scene = clean_scene_prompt(scene_prompt)
    return (
        "A centered, strictly symmetrical, eye-level wide-angle 24mm architectural reference photograph of "
        + scene
        + "."
        + _style_clause(style_anchor)
        + " The camera is on the central axis at eye level, looking straight ahead; keep the main "
          "architectural feature or opening centered in the frame. If the scene is an interior, a large "
          "window or doorway on the far wall is centered and frames the bright exterior. Both the full "
          "ceiling or sky overhead and the full floor or ground below are visible inside the frame. "
          "Single-point perspective, straight vertical columns and door frames, balanced even lighting, "
          "rich architectural detail and natural materials, high detail, no people, no text, no watermark."
    )


def build_panorama_prompt(scene_prompt, width=PANO_WIDTH, height=PANO_HEIGHT, style_anchor=""):
    """stage-1（自参考用 seed / 外部参考用参考图）的 360 参考扩展提示词。"""
    scene = clean_scene_prompt(scene_prompt)
    return (
        "Extend this reference image into a full 360-degree equirectangular panorama of "
        + _same_scene_phrase(scene)
        + "."
        + _style_clause(style_anchor)
        + " Preserve the reference image's architecture, objects, materials, colors, lighting, and "
          "camera height exactly where they appear. Continue the scene consistently behind the camera "
          "and to both sides, with matching ground, repeating architectural features, matching windows "
          "and furnishings, and believable openings. Use a true equirectangular projection covering "
          "the entire 360-degree horizontal and 180-degree vertical field of view, including the ceiling "
          "overhead and the floor below. Keep the horizon a straight horizontal line through the middle "
          "of the frame, stretch and curve the ceiling and floor naturally toward the top and bottom "
          "edges, keep every object present only once, and make the left and right edges continue "
          "seamlessly into a single continuous scene. Output resolution: "
        + f"{int(width)} x {int(height)} pixels, with an exact 2:1 aspect ratio."
    )
