# -*- coding: utf-8 -*-
"""V1.5 工作流 2：360° 无缝全景空镜切片器（P1_ScenePanoramaSlicer）

把一张 2:1 equirectangular 全景图按针孔投影（F.grid_sample + 水平循环补边）
切成 4 个一致空间的多机位空镜，并输出 2×2 总览卡、H3 参考提示词与 manifest。

- 纯数学切片：0.05 秒级，不依赖任何模型
- 可选低降噪精修：refine_denoise > 0 且接齐 model/clip/vae 时执行（默认 0 = 不精修）
- 只依赖 PyTorch / PIL（ComfyUI 环境已有），不改 4 个核心插件文件
"""
import json
import math
import os
import re
import glob
import time

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    import folder_paths
except Exception:  # 离线测试允许无 ComfyUI
    folder_paths = None

try:
    from .scene_common import _safe_name
except ImportError:
    try:
        from scene_common import _safe_name
    except ImportError:
        def _safe_name(name, default=""):
            s = str(name or "").replace("..", "_")
            s = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", s).strip(" .")
            return s or default


# ---------------------------------------------------------------------------
# 预设机位 / 输出规格
# ---------------------------------------------------------------------------
PRESET_INTERIOR = "室内对话4机位 (0°全景 / 45°侧角 / 180°真反打 / 35°局部特写)"
PRESET_EXTERIOR = "室外环视4机位 (0° / 90° / 180° / 270°)"
PRESET_SHOTS = "正反打+双特写 (0°全景 / 180°真反打 / 左特写 / 右特写)"
PRESET_CUSTOM = "自定义4视角 (读 custom_angles)"

CAMERA_PRESETS = {
    PRESET_INTERIOR: [(0.0, 0.0, 80.0), (45.0, 0.0, 62.0), (180.0, 0.0, 75.0), (18.0, -6.0, 38.0)],
    PRESET_EXTERIOR: [(0.0, 0.0, 78.0), (90.0, 0.0, 78.0), (180.0, 0.0, 78.0), (270.0, 0.0, 78.0)],
    PRESET_SHOTS: [(0.0, 0.0, 80.0), (180.0, 0.0, 78.0), (-35.0, -4.0, 40.0), (35.0, -4.0, 40.0)],
    PRESET_CUSTOM: [],
}

ASPECTS = [
    "16:9 2K (卡2048×1152 · 推荐)",
    "16:9 1K (卡1280×720 · 快速)",
    "16:9 4K (卡3840×2160 · 真4K)",
    "9:16 2K (卡1152×2048 · 竖屏)",
    "9:16 1K (卡720×1280 · 竖屏快速)",
    "9:16 4K (卡2160×3840 · 竖屏真4K)",
]
# aspect_ratio 值 -> (view_w, view_h, card_w, card_h)
ASPECT_SPECS = {
    ASPECTS[0]: (1280, 720, 2048, 1152),
    ASPECTS[1]: (1024, 576, 1280, 720),
    ASPECTS[2]: (1920, 1080, 3840, 2160),
    ASPECTS[3]: (720, 1280, 1152, 2048),
    ASPECTS[4]: (576, 1024, 720, 1280),
    ASPECTS[5]: (1080, 1920, 2160, 3840),
    # 兼容旧工作流里的老选项名
    "16:9 横屏 (1280×720)": (1280, 720, 2048, 1152),
    "9:16 竖屏 (720×1280)": (720, 1280, 1152, 2048),
    "16:9 高清 (1920×1080)": (1920, 1080, 3840, 2160),
}
# 旧工作流 JSON 里可能仍存着老选项名；输入下拉必须收录旧名，否则 ComfyUI 会报 Value not in list。
LEGACY_ASPECTS = [
    "16:9 横屏 (1280×720)",
    "9:16 竖屏 (720×1280)",
    "16:9 高清 (1920×1080)",
]
ASPECT_CHOICES = ASPECTS + LEGACY_ASPECTS

DEFAULT_REFINE_PROMPT = (
    "high resolution cinematic empty location film plate, crisp natural textures, "
    "authentic architectural details and lighting, zero people, no humans, no text, no watermark"
)


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _safe_project_name(name):
    """复用 core_engine._safe_project_name；离线单元测试时退化为本地实现。"""
    try:
        from .core_engine import _safe_project_name as f
        return f(name)
    except Exception:
        import re
        s = str(name or "").replace("..", "_")
        s = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", s).strip(" .")
        return s or "MyShortDrama"


def _tensor_to_pil(t):
    """ComfyUI IMAGE [1,H,W,C] float 0..1 -> PIL RGB"""
    arr = t[0, :, :, :3].detach().float().cpu().numpy()
    arr = (arr.clip(0.0, 1.0) * 255.0).round().astype("uint8")
    return Image.fromarray(arr, "RGB")


def _pil_to_tensor(img):
    import numpy as np
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _save_ui_preview(pano_nchw, max_width=2048, keep=24):
    """保存一张临时全景预览图给前端节点内 360 取景/点选机位（不写 output）。

    pano_nchw: [1,3,H,W] float 0..1（与切片器内部一致）
    返回 ComfyUI /view 需要的 {filename, subfolder, type: "temp"}；无 folder_paths 时返回 None。
    """
    if folder_paths is None:
        return None
    try:
        pil = _tensor_to_pil(pano_nchw.permute(0, 2, 3, 1))
        if pil.width > max_width:
            nh = max(32, int(round(pil.height * max_width / float(pil.width))))
            pil = pil.resize((max_width, nh), Image.LANCZOS)
        temp_dir = folder_paths.get_temp_directory()
        os.makedirs(temp_dir, exist_ok=True)
        fname = f"p1_360_slicer_view_{int(time.time() * 1000)}_{os.getpid()}.png"
        pil.save(os.path.join(temp_dir, fname), compress_level=1)
        try:
            old = sorted(glob.glob(os.path.join(temp_dir, "p1_360_slicer_view_*.png")),
                         key=os.path.getmtime, reverse=True)
            for f in old[keep:]:
                try:
                    os.remove(f)
                except OSError:
                    pass
        except Exception:
            pass
        return {"filename": fname, "subfolder": "", "type": "temp"}
    except Exception as ex:
        print(f"[P1_SceneSlicer] preview UI skipped: {ex}", flush=True)
        return None


def _parse_custom_angles(text):
    """解析 'yaw,pitch,fov | ...' 或换行分隔，必须恰好 4 组。"""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("camera_preset=自定义4视角 时 custom_angles 为空；格式示例: 0,0,75 | 45,0,60 | 180,0,75 | 15,-8,35")
    parts = []
    for seg in raw.replace("\n", "|").split("|"):
        seg = seg.strip()
        if not seg:
            continue
        toks = [x for x in seg.replace("，", ",").replace(" ", ",").split(",") if x.strip()]
        if len(toks) != 3:
            raise ValueError(f"custom_angles 段 '{seg}' 格式不对，需要 'yaw,pitch,fov' 三个数")
        try:
            yaw, pitch, fov = (float(toks[0]), float(toks[1]), float(toks[2]))
        except ValueError:
            raise ValueError(f"custom_angles 段 '{seg}' 含非数字值")
        parts.append((yaw, pitch, fov))
    if len(parts) != 4:
        raise ValueError(f"custom_angles 需要恰好 4 组视角，当前 {len(parts)} 组")
    return parts


def _resolve_views(camera_preset, custom_angles, base_yaw, pitch_offset):
    """返回 4 个 {yaw,pitch,fov,display_yaw}，已叠加 base_yaw / pitch_offset 并规范化。"""
    if camera_preset == PRESET_CUSTOM:
        raw = _parse_custom_angles(custom_angles)
    else:
        raw = CAMERA_PRESETS[camera_preset]
    views = []
    for (yaw, pitch, fov) in raw:
        y = float(yaw) + float(base_yaw)
        # 数学角归一到 [-180, 180)
        ym = ((y + 180.0) % 360.0) - 180.0
        p = max(-75.0, min(75.0, float(pitch) + float(pitch_offset)))
        f = max(5.0, min(170.0, float(fov)))
        views.append({
            "yaw": ym,
            "pitch": p,
            "fov": f,
            "display_yaw": int(round(((y % 360.0) + 360.0) % 360.0)) % 360,
            "base_yaw": float(base_yaw),
            "raw_yaw": float(yaw),
        })
    return views


# ---------------------------------------------------------------------------
# 核心算法：针孔相机 -> equirect 球面 -> F.grid_sample（水平循环补边）
# ---------------------------------------------------------------------------
def _project_equirect_view(panorama_nchw, out_w, out_h, yaw_deg, pitch_deg, hfov_deg):
    """panorama_nchw: [1,3,H,W] float；返回 [1,out_h,out_w,3] float。

    - 相机：+Z 前向，+X 右，+Y 上；yaw 正向右转，pitch 正向上抬
    - equirect：u = lon/(2π)+0.5（0 在左边缘），v = 0.5 - lat/π（0 在北天顶）
    - 水平 padding=2px circular；u=0 与 u=1 相邻，跨 0°/360° 连续无撕裂
    """
    _, _, H, W = panorama_nchw.shape
    dev = panorama_nchw.device
    dtype = panorama_nchw.dtype

    tan_half = math.tan(math.radians(hfov_deg) / 2.0)
    half_w = out_w / 2.0
    half_h = out_h / 2.0
    focal = half_w / max(tan_half, 1e-6)

    xs = (torch.arange(out_w, device=dev, dtype=dtype) + 0.5 - half_w) / focal  # x/z
    ys = (half_h - (torch.arange(out_h, device=dev, dtype=dtype) + 0.5)) / focal  # y/z
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    zz = torch.ones_like(xx)
    # 像素射线 [H,W,3]
    vx, vy, vz = xx, yy, zz

    # pitch：正 pitch 向上抬（绕 X 轴转 -pitch）
    p = math.radians(pitch_deg)
    cp, sp = math.cos(p), math.sin(p)
    y1 = vy * cp + vz * sp
    z1 = -vy * sp + vz * cp
    # yaw：正 yaw 向右转（绕 Y 轴转 +yaw）
    yw = math.radians(yaw_deg)
    cy, sy = math.cos(yw), math.sin(yw)
    x2 = vx * cy + z1 * sy
    z2 = -vx * sy + z1 * cy
    y2 = y1

    # 单位化后求经纬度
    norm = torch.sqrt((x2 * x2 + y2 * y2 + z2 * z2).clamp_min(1e-12))
    x2, y2, z2 = x2 / norm, y2 / norm, z2 / norm
    lon = torch.atan2(x2, z2)                 # [-π, π]
    lat = torch.asin(y2.clamp(-1.0, 1.0))     # [-π/2, π/2]

    u = (lon / (2.0 * math.pi) + 0.5) % 1.0   # [0, 1)
    v = (0.5 - lat / math.pi).clamp(0.0, 1.0)

    # 水平 circular 补边 2px：采样跨 u=0/1 时不会碰硬边界
    pad = F.pad(panorama_nchw, (2, 2, 0, 0), mode="circular")
    Wp = W + 4

    # 原图像素中心坐标为 (u*W - 0.5)；补边后 +2；再用 align_corners=False 归一到 [-1,1]
    x_orig = u * W - 0.5
    x_pad = x_orig + 2.0
    gx = 2.0 * (x_pad + 0.5) / Wp - 1.0
    gy = 2.0 * v - 1.0

    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # [1,H,W,2]
    out = F.grid_sample(pad, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return out[0].permute(1, 2, 0).clamp(0.0, 1.0).contiguous()


# ---------------------------------------------------------------------------
# CircularVAE 污染检测 + 可选低降噪精修
# ---------------------------------------------------------------------------
def _circular_vae_patch_count(vae):
    """检测 VAE 是否被 circular padding 补丁（内置或第三方）修改过。

    兼容特征：
      1) 内置标记 _p1_circular_patch_state / 旧补丁标记 _equirect_*_patched
      2) forward 被替换为 circular_forward / circular_empty_output
      3) 原生 Conv padding_mode == 'circular'
    （注意：补丁后 padding_mode 可能被改成 zeros，只查 padding_mode 会漏报。）
    """
    if vae is None:
        return 0
    root = getattr(vae, "first_stage_model", None) or vae
    hits = 0
    try:
        modules = root.modules()
    except Exception:
        return 0
    for m in modules:
        try:
            if getattr(m, "_p1_circular_patch_state", None) is not None:
                hits += 1
                continue
            if getattr(m, "_equirect_circular_patched", False) or getattr(
                m, "_equirect_circular_empty_output_patched", False
            ):
                hits += 1
                continue
            if getattr(m, "padding_mode", None) == "circular":
                hits += 1
                continue
            fwd = getattr(m, "forward", None)
            fn = getattr(fwd, "__name__", "")
            if "circular" in fn.lower():
                hits += 1
        except Exception:
            continue
    return hits


def _refine_views(views, model, clip, vae, ref_mode, refine_prompt, refine_steps, refine_seed, refine_denoise, warnings):
    """可选低降噪 img2img 精修；返回 (new_views, applied, skipped_reason, circular_vae_patches)。"""
    if refine_denoise is None or float(refine_denoise) <= 0.0:
        return views, False, "disabled", 0
    if model is None or clip is None or vae is None:
        warnings.append("refine_denoise > 0 但没有接齐 model/clip/vae，已跳过精修（输出纯数学切片）")
        return views, False, "skipped_missing_inputs", 0
    n_circ = _circular_vae_patch_count(vae)
    if n_circ > 0:
        warnings.append(
            f"检测到 vae 已被 circular padding 补丁修改（命中 {n_circ} 层）；"
            "精修区请接独立的未打补丁 VAELoader（工作流 2 已单独放一个），已跳过精修，输出纯数学切片"
        )
        return views, False, "skipped_circular_vae", n_circ
    try:
        import nodes
        from .adapters import prepare_conditioning, encode_conditioning, NEW_REF_MODES
    except Exception as e:
        warnings.append(f"精修依赖导入失败（{type(e).__name__}: {e}），已跳过精修")
        return views, False, "skipped_import_error", 0

    new_views = []
    ok_count = 0
    for i, v in enumerate(views):
        try:
            H, W = int(v.shape[1]), int(v.shape[2])
            pad_h = (-H) % 32
            pad_w = (-W) % 32
            vp = v
            if pad_h or pad_w:
                # replicate 边到 32 倍数，精修后裁回原尺寸；避免几何被缩放
                vp = F.pad(v.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h), mode="replicate").permute(0, 2, 3, 1)
            vp = vp.contiguous()
            lat = vae.encode(vp[:, :, :, :3])
            if hasattr(lat, "samples"):
                lat_t = lat.samples
            else:
                lat_t = lat
            latent = {"samples": lat_t}
            if ref_mode in NEW_REF_MODES:
                prep = prepare_conditioning(
                    ref_mode, clip, vae, refine_prompt, "",
                    ref_image=None, ref_image2=None, guidance=3.5, width=int(vp.shape[2]), height=int(vp.shape[1]),
                )
                if prep is None:
                    raise RuntimeError(f"prepare_conditioning 不支持 ref_mode={ref_mode}")
                positive, negative = prep["positive"], prep["negative"]
            else:
                positive = encode_conditioning(ref_mode, clip, vae, refine_prompt, ref_image=None)
                negative = encode_conditioning(ref_mode, clip, vae, "", ref_image=None)
            samples = nodes.common_ksampler(
                model, int(refine_seed) + i, int(refine_steps), 1.0, "euler", "simple",
                positive, negative, latent, denoise=float(refine_denoise),
            )[0]
            dec = vae.decode(samples["samples"])
            if getattr(dec, "dim", lambda: 0)() == 5:
                dec = dec.reshape(-1, dec.shape[-3], dec.shape[-2], dec.shape[-1])
            dec = dec[:, :H, :W, :]
            new_views.append(dec.clamp(0.0, 1.0).float())
            ok_count += 1
        except Exception as e:
            warnings.append(f"精修 view_{i+1} 失败（{type(e).__name__}: {e}），该视图回退纯数学切片")
            new_views.append(v)
    if ok_count == 0:
        warnings.append("4 个机位全部精修失败，已回退纯数学切片")
        return new_views, False, "all_failed", 0
    return new_views, True, "", 0


# ---------------------------------------------------------------------------
# 2×2 总览卡
# ---------------------------------------------------------------------------
def _draw_label(pil_img, text):
    draw = ImageDraw.Draw(pil_img, "RGBA")
    fs = max(12, int(pil_img.height * 0.030))
    font = None
    for name in ("arial.ttf", "segoeui.ttf", "msyh.ttc", "simhei.ttf"):
        try:
            font = ImageFont.truetype(name, fs)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()
    pad_x, pad_y = max(8, fs // 3), max(4, fs // 5)
    try:
        box = draw.textbbox((0, 0), text, font=font)
        tw, th = box[2] - box[0], box[3] - box[1]
    except Exception:
        tw, th = len(text) * (fs // 2), fs
    margin = max(8, int(pil_img.width * 0.012))
    x0, y0 = margin, margin
    draw.rectangle([x0 - pad_x, y0 - pad_y, x0 + tw + pad_x, y0 + th + pad_y], fill=(0, 0, 0, 118))
    draw.text((x0, y0), text, font=font, fill=(255, 255, 255, 232))


def _compose_scene_card(pil_views, card_w, card_h, labels):
    gap = 8
    bg = (28, 28, 30)
    card = Image.new("RGB", (card_w, card_h), bg)
    cell_w = (card_w - gap) // 2
    cell_h = (card_h - gap) // 2
    for i, pil in enumerate(pil_views):
        im = ImageOps.fit(pil.convert("RGB"), (cell_w, cell_h), method=Image.LANCZOS, centering=(0.5, 0.5))
        if labels:
            _draw_label(im, labels[i])
        x = (i % 2) * (cell_w + gap)
        y = (i // 2) * (cell_h + gap)
        card.paste(im, (x, y))
    return card


def _h3_ref_prompt(views, panorama_size):
    lines = [
        "Four empty location film-plate views cut from one single 2:1 equirectangular 360° panorama of the same space; "
        "all four views share one identical environment, one architectural layout and one lighting setup, with zero people.",
    ]
    for i, v in enumerate(views):
        lines.append(
            f"<Picture {i+1}>: camera yaw {v['display_yaw']}°, pitch {v['pitch']:.1f}°, horizontal FOV {v['fov']:.1f}° "
            f"(reference panorama {panorama_size[0]}x{panorama_size[1]})."
        )
    lines.append(
        "Keep every wall, floor, ceiling, door, window, column, furniture item and material exactly consistent across "
        "the four views, preserve natural left-right handedness, keep straight lines straight and horizons level, "
        "and do not add, remove, move, duplicate or warp any object; no text, no watermark, no people."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# ComfyUI 节点
# ---------------------------------------------------------------------------
class P1_ScenePanoramaSlicer:
    CATEGORY = "P1_时光"
    FUNCTION = "slice_panorama"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("view_1", "view_2", "view_3", "view_4", "scene_card", "h3_ref_prompt", "manifest_json")
    OUTPUT_IS_LIST = (False, False, False, False, False, False, False)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "panorama_image": ("IMAGE",),
                "project_name": ("STRING", {"default": "MyShortDrama"}),
                "camera_preset": (list(CAMERA_PRESETS.keys()), {"default": PRESET_INTERIOR}),
                "base_yaw": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 5.0}),
                "pitch_offset": ("FLOAT", {"default": 0.0, "min": -30.0, "max": 30.0, "step": 2.0}),
                "aspect_ratio": (ASPECT_CHOICES, {"default": ASPECTS[0]}),
                "add_subtle_labels": ("BOOLEAN", {"default": False}),
                "save_to_output": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "custom_angles": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "yaw,pitch,fov | ... 例: 0,0,75 | 45,0,60 | 180,0,75 | 15,-8,35",
                }),
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "ref_mode": (["qwen_image_2_1", "qwen_image_2_1_turbo", "h3_image"], {"default": "qwen_image_2_1"}),
                "refine_denoise": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.55, "step": 0.02}),
                "refine_steps": ("INT", {"default": 8, "min": 1, "max": 40}),
                "refine_seed": ("INT", {"default": 100, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "refine_prompt": ("STRING", {"multiline": True, "default": DEFAULT_REFINE_PROMPT}),
                # V3：总控 P1_360ScenePromptHub 的 project_name 从这里覆盖（留空则用上面的 project_name）
                "project_name_override": ("STRING", {"default": ""}),
                "asset_name_override": ("STRING", {"default": ""}),
            },
        }

    def slice_panorama(
        self,
        panorama_image,
        project_name,
        camera_preset,
        base_yaw,
        pitch_offset,
        aspect_ratio,
        add_subtle_labels,
        save_to_output,
        custom_angles="",
        model=None,
        clip=None,
        vae=None,
        ref_mode="qwen_image_2_1",
        refine_denoise=0.0,
        refine_steps=8,
        refine_seed=100,
        refine_prompt=DEFAULT_REFINE_PROMPT,
        project_name_override="",
        asset_name_override="",
    ):
        warnings = []
        project_name = (project_name_override or "").strip() or project_name
        safe_proj = _safe_project_name(project_name)
        safe_asset = _safe_name(asset_name_override or "")
        out_w, out_h, card_w, card_h = ASPECT_SPECS.get(aspect_ratio, ASPECT_SPECS[ASPECTS[0]])
        views_def = _resolve_views(camera_preset, custom_angles, base_yaw, pitch_offset)

        # 输入：只取第一帧，RGB，clamp 0..1
        if panorama_image is None:
            raise ValueError("P1_360切片器: panorama_image 为空")
        pano = panorama_image[0] if getattr(panorama_image, "dim", lambda: 0)() == 4 else panorama_image
        if pano.dim() != 3:
            raise ValueError(f"P1_360切片器: panorama_image 形状不对（期望 [B,H,W,C]，得到 {tuple(panorama_image.shape)}）")
        pano = pano[:, :, :3].float().clamp(0.0, 1.0).permute(2, 0, 1).unsqueeze(0).contiguous()
        _, _, H, W = pano.shape
        ratio = W / float(H) if H else 0.0
        is_2_1 = abs(ratio - 2.0) <= 0.03
        if not is_2_1:
            warnings.append(f"输入全景宽高比 {W}x{H}（{ratio:.3f}）不是 2:1 equirect，切片可能出现几何变形")

        # 1) 纯数学切片
        views = []
        for vd in views_def:
            t = _project_equirect_view(pano, out_w, out_h, vd["yaw"], vd["pitch"], vd["fov"])
            views.append(t.unsqueeze(0))  # [1,H,W,3]

        # 2) 可选低降噪精修
        n_circ = _circular_vae_patch_count(vae) if vae is not None else 0
        views, refine_applied, refine_skip_reason, n_circ2 = _refine_views(
            views, model, clip, vae, ref_mode, refine_prompt, refine_steps, refine_seed,
            float(refine_denoise or 0.0), warnings,
        )
        if n_circ == 0 and n_circ2:
            n_circ = n_circ2

        # 3) PIL / 总览卡 / 落盘
        pil_views = [_tensor_to_pil(v) for v in views]
        labels = [f"CAM {i+1} · {views_def[i]['display_yaw']}°" for i in range(4)]
        card_pil = _compose_scene_card(pil_views, card_w, card_h, labels if add_subtle_labels else None)
        card_tensor = _pil_to_tensor(card_pil)

        saved_files = []
        card_file = ""
        scene_dir = ""
        if save_to_output and folder_paths is not None:
            base_out = folder_paths.get_output_directory()
            scene_dir = os.path.join(base_out, "P1_Assets", safe_proj, "scene_pack")
            if safe_asset:
                scene_dir = os.path.join(scene_dir, safe_asset)
            os.makedirs(scene_dir, exist_ok=True)
            # 固定机位文件名（角度变也不换名），并清掉旧版带角度命名的废图
            for old in glob.glob(os.path.join(scene_dir, "01_scene_*.png")):
                old_name = os.path.basename(old)
                if re.match(r"^01_scene_\d{2}_yaw.*\.png$", old_name):
                    try:
                        os.remove(old)
                    except OSError as ex:
                        warnings.append(f"旧图清理失败 {old_name}: {ex}")
            for i, (vd, pil) in enumerate(zip(views_def, pil_views)):
                fname = f"{i+1:02d}_scene_cam{i+1}.png"
                fp = os.path.join(scene_dir, fname)
                pil.save(fp)
                saved_files.append(fp)
            card_file = os.path.join(scene_dir, "scene_card.png")
            card_pil.save(card_file)
            saved_files.append(card_file)

        h3_prompt = _h3_ref_prompt(views_def, (W, H))
        manifest = {
            "node": "P1_ScenePanoramaSlicer",
            "version": "1.0",
            "project_name": safe_proj,
            "asset_name": safe_asset,
            "panorama_size": [int(W), int(H)],
            "panorama_is_2_1": bool(is_2_1),
            "camera_preset": camera_preset,
            "base_yaw": float(base_yaw),
            "pitch_offset": float(pitch_offset),
            "aspect_ratio": aspect_ratio,
            "view_size": [int(out_w), int(out_h)],
            "scene_card_size": [int(card_w), int(card_h)],
            "views": [
                {
                    "index": i + 1,
                    "yaw": round(vd["yaw"], 2),
                    "display_yaw": int(vd["display_yaw"]),
                    "pitch": round(vd["pitch"], 2),
                    "fov": round(vd["fov"], 2),
                    "file": saved_files[i] if len(saved_files) > i else "",
                }
                for i, vd in enumerate(views_def)
            ],
            "scene_card_file": card_file,
            "saved_to_output": bool(save_to_output),
            "refine": {
                "requested": bool(float(refine_denoise or 0.0) > 0.0),
                "applied": bool(refine_applied),
                "skipped_reason": refine_skip_reason,
                "refine_denoise": float(refine_denoise or 0.0),
                "refine_steps": int(refine_steps),
                "refine_seed": int(refine_seed),
                "ref_mode": ref_mode,
                "circular_vae_patches": int(n_circ),
            },
            "warnings": warnings,
            "h3_ref_prompt": h3_prompt,
        }
        for w in warnings:
            print(f"[P1_SceneSlicer] WARNING: {w}", flush=True)
        if saved_files:
            print(f"[P1_SceneSlicer] saved {len(saved_files)} files -> {scene_dir}", flush=True)

        result = (views[0], views[1], views[2], views[3], card_tensor, h3_prompt, json.dumps(manifest, ensure_ascii=False))
        preview = _save_ui_preview(pano)
        if preview:
            return {"ui": {"p1_360_pano": [preview]}, "result": result}
        return result
