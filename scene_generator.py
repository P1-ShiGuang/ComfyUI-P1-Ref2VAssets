# -*- coding: utf-8 -*-
"""P1_360SceneGenerator —— 工作流 2 V3 的全景生成引擎（Qwen2.1 / H3-Image，双模型、无 LoRA）。

三自研节点：P1_360ScenePromptHub → P1_360SceneGenerator → P1_ScenePanoramaSlicer

参考模式（由 hub 的 scene_spec_json 传入）：
  - self_reference    : 无外部参考 → 先用文字生成 1280×720 普通透视 seed（可展开底图），
                        再把 seed 当唯一参考图生成 2880×1440 2:1 全景；外部参考图忽略。
  - external_reference: 有外部参考 1-4 张 → 跳过 seed，直接用参考图生成 2880×1440 2:1 全景。

模型（pano_model）：
  - qwen_image_2_1       : Qwen-Image 2.1 底模 int8，无 LoRA；40 步 / CFG 1.0 / euler / simple；
  - qwen_image_2_1_turbo : Qwen-Image 2.1 turbo int8，无 LoRA；8 步 / CFG 1.0 / euler / simple；
  - h3_image             : MiniMax H3-Image int8，无 LoRA；6 步 / CFG 1.0 / euler / simple。
  Qwen 两个模型共用同一套 Qwen 加载器组（model/clip/vae）和生成链；pano_model 只决定
  参数档位（auto_model_params=True 时自动 40/8/6 步）与 generation_info 记录。
  Qwen 模式：seed 阶段 1280×720 普通 TextEncodeQwenImage21；全景阶段 EquirectPerStepRoll
  + EquirectCircularVAE 解码后恢复 VAE。H3 模式：MiniMaxH3ImageConditioning 直接出
  conditioning + 5D 24ch latent + ConditioningZeroOut 负向；VAE 解码后合并 5D 到 4D。

模型加载器（统一单接口，与资产引擎 #5 相同）：
  - `model / clip / vae` 三个输入不分模型；Qwen 与 H3-Image 都接这一套。
  - 切模型时按说明换加载器三件套（H3 的 CLIPLoader type 必须选 minimax）；`pano_model` 只决定
    采样参数、条件编码与接缝解码分支。
"""
import importlib
import json
import os
import re
import time

import torch
import nodes

try:
    import comfy.model_management
except Exception:  # 离线单元测试
    comfy = None

try:
    import folder_paths
except Exception:
    folder_paths = None

try:
    from .scene_common import (
        DEFAULT_SCENE_PROMPT,
        PANO_MODEL_QWEN,
        PANO_MODEL_QWEN_TURBO,
        PANO_MODEL_H3,
        PANO_MODEL_OPTIONS,
        QWEN_PANO_MODELS,
        REF_MODE_EXTERNAL,
        REF_MODE_SELF,
        REF_MODE_IDS,
        PANO_WIDTH,
        PANO_HEIGHT,
        SEED_WIDTH,
        SEED_HEIGHT,
        ENCODE_RESOLUTION,
        ROLL_MODE,
        ROLL_SEED,
        ROLL_FEATHER_COLUMNS,
        ROLL_START_PERCENT,
        build_seed_prompt,
        build_panorama_prompt,
        _safe_name,
    )
except ImportError:  # 离线脚本按文件加载
    from scene_common import (
        DEFAULT_SCENE_PROMPT,
        PANO_MODEL_QWEN,
        PANO_MODEL_QWEN_TURBO,
        PANO_MODEL_H3,
        PANO_MODEL_OPTIONS,
        QWEN_PANO_MODELS,
        REF_MODE_EXTERNAL,
        REF_MODE_SELF,
        REF_MODE_IDS,
        PANO_WIDTH,
        PANO_HEIGHT,
        SEED_WIDTH,
        SEED_HEIGHT,
        ENCODE_RESOLUTION,
        ROLL_MODE,
        ROLL_SEED,
        ROLL_FEATHER_COLUMNS,
        ROLL_START_PERCENT,
        build_seed_prompt,
        build_panorama_prompt,
        _safe_name,
    )


# 兼容旧测试/脚本的别名
TARGET_WIDTH = PANO_WIDTH
TARGET_HEIGHT = PANO_HEIGHT
H3_VAE_BLEND_COLUMNS = 1  # EquirectMiniMaxH3VAEDecode：实测 blend=1 接缝最自然
# Qwen 全景 tiled VAE 解码参数（像素单位；decode_tiled 内部按 VAE 压缩比换算成 latent tile）
TILED_VAE_PAD_LATENT = 8
TILED_VAE_TILE_PIXELS = 512
TILED_VAE_OVERLAP_PIXELS = 64

AUTO_MODEL_PARAMS = {
    PANO_MODEL_QWEN: {"steps": 40, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple"},
    PANO_MODEL_QWEN_TURBO: {"steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple"},
    PANO_MODEL_H3: {"steps": 6, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple"},
}


def _node_mapping():
    return getattr(nodes, "NODE_CLASS_MAPPINGS", {}) or {}


def _get_core_node(node_id):
    cls = _node_mapping().get(node_id)
    if cls is not None:
        return cls
    fallback = {
        "TextEncodeQwenImage21": ("comfy_extras.nodes_qwen", "TextEncodeQwenImage21"),
        "MiniMaxH3ImageConditioning": ("comfy_extras.nodes_minimax_h3", "MiniMaxH3ImageConditioning"),
        "ConditioningZeroOut": ("comfy_extras.nodes_cond", "ConditioningZeroOut"),
    }
    hint = fallback.get(node_id)
    if hint:
        try:
            return getattr(importlib.import_module(hint[0]), hint[1], None)
        except Exception:
            return None
    return None


def _run_core_node(node_id, **kwargs):
    cls = _get_core_node(node_id)
    if cls is None:
        raise RuntimeError(
            f"P1_360SceneGenerator 需要 ComfyUI 核心节点 {node_id}（请更新 ComfyUI 到支持该模型的版本）。"
        )
    try:
        return cls.execute(**kwargs)
    except AttributeError:
        inst = cls()
        return getattr(inst, getattr(inst, "FUNCTION", "execute"))(**kwargs)


def _require_seamless_node(node_id):
    cls = _node_mapping().get(node_id)
    if cls is None:
        raise RuntimeError(
            f"P1_360SceneGenerator 需要 ComfyUI-Seamless-Equirectangular 提供的节点 {node_id!r}；"
            "请确认 custom_nodes/ComfyUI-Seamless-Equirectangular 已安装并重启 ComfyUI。"
        )
    return cls


def _run_qwen_encode(clip, vae, prompt_text, images):
    """调用核心 TextEncodeQwenImage21（同工作流：resolution 1088 / negative 空）。"""
    cls = _get_core_node("TextEncodeQwenImage21")
    if cls is None:
        raise RuntimeError(
            "P1_360SceneGenerator 需要 ComfyUI 核心节点 TextEncodeQwenImage21（请更新 ComfyUI）。"
        )
    kw = dict(
        clip=clip,
        prompt=prompt_text,
        negative_prompt="",
        vae=vae,
        resolution=ENCODE_RESOLUTION,
        images=images,
    )
    try:
        fn = getattr(cls, "execute")
    except AttributeError:
        inst = cls()
        fn = getattr(inst, getattr(inst, "FUNCTION", "execute"))
    return fn(**kw)


def _h3_condition(clip, vae, prompt_text, width, height, refs=None):
    """MiniMax H3-Image 条件 + 5D 24ch latent + ConditioningZeroOut 负向。"""
    images = {}
    for i, img in enumerate(refs or []):
        if img is None:
            continue
        if getattr(img, "dim", lambda: 0)() == 4 and img.shape[-1] >= 3:
            img = img[:, :, :, :3]
        images[f"image_{i + 1}"] = img
    out = _run_core_node(
        "MiniMaxH3ImageConditioning",
        clip=clip,
        prompt=prompt_text,
        width=int(width),
        height=int(height),
        vae=vae,
        images=images if images else None,
    )
    pos = out[0]
    lat = out[1]
    lat_t = lat["samples"] if isinstance(lat, dict) and "samples" in lat else lat
    try:
        neg = _run_core_node("ConditioningZeroOut", conditioning=pos)[0]
    except Exception:
        neg = pos
    return pos, neg, lat_t


def _find_unpatch_vae_fn(circular_cls):
    """找到 EquirectCircularVAE 同包的 unpatch_vae_circular（恢复被就地补丁的 VAE）。"""
    mod_name = getattr(circular_cls, "__module__", "") or ""
    candidates = []
    if "." in mod_name:
        candidates.append(mod_name.rsplit(".", 1)[0] + ".circular_conv")
    candidates.append(mod_name)
    for cand in candidates:
        if not cand:
            continue
        try:
            mod = importlib.import_module(cand)
        except Exception:
            continue
        fn = getattr(mod, "unpatch_vae_circular", None)
        if callable(fn):
            return fn
    for m in list(__import__("sys").modules.values()):
        fn = getattr(m, "unpatch_vae_circular", None)
        if callable(fn):
            return fn
    raise RuntimeError(
        "P1_360SceneGenerator: 找不到 EquirectCircularVAE 的 unpatch_vae_circular，"
        "无法在解码后恢复 VAE 状态；请更新 ComfyUI-Seamless-Equirectangular。"
    )


def _empty_latent(width, height, model=None):
    """按 model 的 latent_format 构造空 latent（失败回退 4 通道 / 8×）。"""
    if comfy is not None and hasattr(comfy, "model_management"):
        mm = comfy.model_management
        dev = mm.intermediate_device()
        dtype = mm.intermediate_dtype()
    else:
        dev = "cpu"
        dtype = torch.float32
    latent_format = None
    if model is not None:
        try:
            if hasattr(model, "get_model_object"):
                latent_format = model.get_model_object("latent_format")
        except Exception:
            latent_format = None
        if latent_format is None:
            latent_format = getattr(getattr(model, "model", None), "latent_format", None)
    channels = int(getattr(latent_format, "latent_channels", 4) or 4)
    ratio = int(getattr(latent_format, "spacial_downscale_ratio", 8) or 8)
    latent = torch.zeros([1, channels, int(height) // ratio, int(width) // ratio], device=dev, dtype=dtype)
    return {"samples": latent, "downscale_ratio_spacial": ratio}


def _image_from_tensor(out, label="VAE"):
    if getattr(out, "dim", lambda: 0)() == 5:
        out = out.reshape(-1, out.shape[-3], out.shape[-2], out.shape[-1])
    if out.dim() != 4 or out.shape[-1] < 3:
        raise RuntimeError(f"P1_360SceneGenerator: {label} 输出形状异常: {tuple(out.shape)}")
    return out[:1, :, :, :3].detach()


def _decode_to_image(vae, latent_samples, label="VAE"):
    return _image_from_tensor(vae.decode(latent_samples), label)


def _soft_empty_cache():
    """清一次 CUDA 缓存（离线测试没有 ComfyUI 时静默跳过）。"""
    try:
        mm = getattr(comfy, "model_management", None) if comfy is not None else None
        fn = getattr(mm, "soft_empty_cache", None)
        if callable(fn):
            fn()
    except Exception:
        pass


def _vae_spatial_ratio(vae, fallback=8):
    """VAE 的空间压缩/解压倍率（Qwen-Image 2.1 VAE 为 16）。"""
    fn = getattr(vae, "spacial_compression_decode", None)
    if callable(fn):
        try:
            r = fn()
            if callable(r):
                r = r(1)
            r = int(r)
            if r > 0:
                return r
        except Exception:
            pass
    for attr in ("upscale_ratio", "downscale_ratio"):
        r = getattr(vae, attr, None)
        if isinstance(r, (int, float)) and r > 0:
            return int(r)
    return int(fallback or 8)


def _decode_qwen_pano(vae, samples, latent_ratio=8, tiled_vae_decode=True, label="Qwen panorama VAE"):
    """Qwen 全景 VAE 解码：可选横向循环补边 + tiled decode，保持左右 360° 接缝。"""
    latent_tensor = samples["samples"]
    if not (tiled_vae_decode and hasattr(vae, "decode_tiled")):
        return _decode_to_image(vae, latent_tensor, label)

    x = latent_tensor
    pad = TILED_VAE_PAD_LATENT
    if x.shape[-1] > pad:
        padded = torch.cat([x[..., -pad:], x, x[..., :pad]], dim=-1)
    else:
        padded = x
        pad = 0

    ratio = _vae_spatial_ratio(vae, fallback=latent_ratio)
    # ComfyUI VAE.decode_tiled 的 tile_x / tile_y / overlap 是 latent 单位；
    # 512px / 64px 按 VAE 压缩比换算成 latent tile（Qwen 2.1 ratio=16 → 32 / 4）。
    tile_lat = max(1, TILED_VAE_TILE_PIXELS // ratio)
    overlap_lat = max(0, TILED_VAE_OVERLAP_PIXELS // ratio)
    if overlap_lat >= tile_lat:
        overlap_lat = max(0, tile_lat // 4)
    out = vae.decode_tiled(padded, tile_x=tile_lat, tile_y=tile_lat, overlap=overlap_lat)

    left = pad * ratio
    want = x.shape[-1] * ratio
    if out.dim() == 4:
        if out.shape[2] >= left + want:
            out = out[:, :, left:left + want, :]
        elif pad > 0:
            actual = out.shape[2]
            pad_px = int(round(pad * actual / float(padded.shape[-1])))
            out = out[:, :, pad_px:actual - pad_px, :]
    return _image_from_tensor(out, label + " (tiled)")


def _tensor_to_pil(image):
    from PIL import Image
    arr = image[0, :, :, :3].detach().float().cpu().numpy()
    arr = (arr.clip(0.0, 1.0) * 255.0).round().astype("uint8")
    return Image.fromarray(arr, "RGB")


def _safe_project_name(name):
    s = str(name or "").replace("..", "_")
    s = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", s).strip(" .")
    return s or "MyShortDrama"


def _save_seed_image(image, project_name, asset_name=""):
    if folder_paths is None:
        return ""
    try:
        base_out = folder_paths.get_output_directory()
        safe_proj = _safe_project_name(project_name)
        safe_asset = _safe_name(asset_name)
        if safe_asset:
            seed_dir = os.path.join(base_out, "P1_Assets", safe_proj, "scene_pack", safe_asset, "seed")
        else:
            seed_dir = os.path.join(base_out, "P1_Assets", safe_proj, "seed")
        os.makedirs(seed_dir, exist_ok=True)
        path = os.path.join(seed_dir, "seed_reference.png")
        _tensor_to_pil(image).save(path)
        return path
    except Exception as ex:
        print(f"[P1_360SceneGenerator] seed 存盘跳过: {ex}", flush=True)
        return ""


def _save_panorama_image(image, project_name, asset_name=""):
    if folder_paths is None:
        return ""
    try:
        base_out = folder_paths.get_output_directory()
        safe_proj = _safe_project_name(project_name)
        safe_asset = _safe_name(asset_name)
        scene_dir = os.path.join(base_out, "P1_Assets", safe_proj, "scene_pack")
        if safe_asset:
            scene_dir = os.path.join(scene_dir, safe_asset)
        os.makedirs(scene_dir, exist_ok=True)
        path = os.path.join(scene_dir, "panorama.png")
        _tensor_to_pil(image).save(path)
        return path
    except Exception as ex:
        print(f"[P1_360SceneGenerator] 全景存盘跳过: {ex}", flush=True)
        return ""


def _collect_external_refs(refs):
    """有外部参考模式：ref1 必填、必须从 1 开始连续、最多 4 张。"""
    if refs[0] is None:
        raise ValueError(
            "P1_360SceneGenerator: 有外部参考模式至少需要连接 ref_image_1（参考图 1）；"
            "若不用外部参考请把总控 reference_mode 改为「无外部参考（文字→自参考）」。"
        )
    out = []
    gap = False
    for i, img in enumerate(refs):
        if img is None:
            gap = True
        elif gap:
            raise ValueError(
                f"P1_360SceneGenerator: 参考图需从参考图 1 开始连续连接，不能跳过参考图 {i} 只接参考图 {i + 1}。"
            )
        else:
            out.append(img)
    return out


def _effective_params(pano_model, auto_model_params, steps, cfg, sampler_name, scheduler):
    if auto_model_params is None:
        auto_model_params = True
    auto = bool(auto_model_params)
    if auto:
        ap = AUTO_MODEL_PARAMS[pano_model]
        return {
            "auto_model_params": True,
            "steps": int(ap["steps"]),
            "cfg": float(ap["cfg"]),
            "sampler_name": ap["sampler_name"],
            "scheduler": ap["scheduler"],
        }
    return {
        "auto_model_params": False,
        "steps": int(steps),
        "cfg": float(cfg),
        "sampler_name": str(sampler_name),
        "scheduler": str(scheduler),
    }


def _sample(model, seed, p, positive, negative, latent):
    return nodes.common_ksampler(
        model,
        int(seed),
        int(p["steps"]),
        float(p["cfg"]),
        p["sampler_name"],
        p["scheduler"],
        positive,
        negative,
        latent,
        denoise=1.0,
    )[0]


def _qwen_seed_image(model, clip, vae, prompt_text, seed, p):
    enc = _run_qwen_encode(clip, vae, prompt_text, {})
    positive, negative = enc[0], enc[1]
    latent = _empty_latent(SEED_WIDTH, SEED_HEIGHT, model)
    samples = _sample(model, seed, p, positive, negative, latent)
    return _decode_to_image(vae, samples["samples"], "Qwen seed VAE")


def _h3_seed_image(model, clip, vae, prompt_text, seed, p):
    positive, negative, lat_t = _h3_condition(clip, vae, prompt_text, SEED_WIDTH, SEED_HEIGHT, refs=[])
    samples = _sample(model, seed, p, positive, negative, {"samples": lat_t})
    return _decode_to_image(vae, samples["samples"], "H3 seed VAE")


def _qwen_pano_image(model, clip, vae, prompt_text, refs, seed, p,
                     width=PANO_WIDTH, height=PANO_HEIGHT, tiled_vae_decode=True):
    images = {f"image_{i + 1}": img for i, img in enumerate(refs)}
    enc = _run_qwen_encode(clip, vae, prompt_text, images)
    positive, negative = enc[0], enc[1]

    # EquirectPerStepRoll：每步随机横向滚动，修补左右接缝
    roll_cls = _require_seamless_node("EquirectPerStepRoll")
    rolled_model = roll_cls().patch(
        model,
        enabled=True,
        mode=ROLL_MODE,
        seed=ROLL_SEED,
        feather_columns=ROLL_FEATHER_COLUMNS,
        start_percent=ROLL_START_PERCENT,
    )[0]

    latent = _empty_latent(width, height, model)
    samples = _sample(rolled_model, seed, p, positive, negative, latent)

    # 低显存：先释放采样期的大对象（条件/编码结果/滚动的模型引用），清缓存后再解码
    try:
        del enc, positive, negative, rolled_model
    except Exception:
        pass
    _soft_empty_cache()

    # EquirectCircularVAE decoder 补丁 + VAE 解码；必须恢复 VAE 原始状态
    circular_cls = _require_seamless_node("EquirectCircularVAE")
    unpatch_fn = _find_unpatch_vae_fn(circular_cls)
    patched = False
    try:
        circular_cls().patch(vae, patch_encoder=False, patch_decoder=True, enabled=True)
        patched = True
        return _decode_qwen_pano(
            vae,
            samples,
            latent_ratio=latent.get("downscale_ratio_spacial", 8),
            tiled_vae_decode=tiled_vae_decode,
            label="Qwen panorama VAE",
        )
    finally:
        if patched:
            unpatch_fn(vae.first_stage_model)


def _h3_pano_image(model, clip, vae, prompt_text, refs, seed, p,
                   width=PANO_WIDTH, height=PANO_HEIGHT):
    positive, negative, lat_t = _h3_condition(
        clip, vae, prompt_text, width, height, refs=refs
    )
    samples = _sample(model, seed, p, positive, negative, {"samples": lat_t})
    # 采样完成后先释放条件/文本 latent，再走 H3 双旋转解码
    del positive, negative, lat_t
    _soft_empty_cache()
    # H3 专用接缝保护：EquirectMiniMaxH3VAEDecode 双旋转解码（H3 是 tiled ViT VAE，
    # 不能套 Qwen 的 EquirectCircularVAE；EquirectMiniMaxH3RoPE 需要 H3 视频/音频双流，
    # 在 H3-Image 上会 IndexError，已实测排除）。实测接缝 12.66 → 7.51。
    h3_decode_cls = _require_seamless_node("EquirectMiniMaxH3VAEDecode")
    out = h3_decode_cls().decode(samples=samples, vae=vae, blend_columns=H3_VAE_BLEND_COLUMNS)[0]
    return _image_from_tensor(out, "H3 panorama VAE").detach().cpu()


class P1_360SceneGenerator:
    """Qwen2.1 / H3-Image 双模型 360° 全景生成器（无 LoRA；自参考 / 外部参考）。"""

    CATEGORY = "P1_时光"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("panorama_image", "generation_info")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "scene_spec_json": ("STRING", {"forceInput": True}),
                "pano_model": (list(PANO_MODEL_OPTIONS), {"default": PANO_MODEL_QWEN}),
                "auto_model_params": ("BOOLEAN", {"default": True}),
                "steps": ("INT", {"default": 40, "min": 1, "max": 80}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "sampler_name": (
                    ["euler", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "uni_pc"],
                    {"default": "euler"},
                ),
                "scheduler": (
                    ["simple", "normal", "karras", "sgm_uniform", "beta"],
                    {"default": "simple"},
                ),
                "seed_value": ("INT", {"default": 123456789, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {
                # 统一单接口（与资产 #5 一致）：Qwen / H3 共用 model / clip / vae
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                # 外部参考图 1-4（仅 external_reference 使用；self_reference 忽略）
                "ref_image_1": ("IMAGE",),
                "ref_image_2": ("IMAGE",),
                "ref_image_3": ("IMAGE",),
                "ref_image_4": ("IMAGE",),
                "tiled_vae_decode": ("BOOLEAN", {"default": True}),
            },
        }

    def generate(
        self,
        scene_spec_json,
        pano_model,
        auto_model_params=True,
        steps=40,
        cfg=1.0,
        sampler_name="euler",
        scheduler="simple",
        seed_value=123456789,
        model=None,
        clip=None,
        vae=None,
        ref_image_1=None,
        ref_image_2=None,
        ref_image_3=None,
        ref_image_4=None,
        tiled_vae_decode=True,
    ):
        t0 = time.time()
        if not scene_spec_json:
            raise ValueError("P1_360SceneGenerator: scene_spec_json 为空；请把 P1_360ScenePromptHub 的 scene_spec_json 接进来。")
        try:
            spec = json.loads(scene_spec_json) if isinstance(scene_spec_json, str) else dict(scene_spec_json)
        except Exception as ex:
            raise ValueError(f"P1_360SceneGenerator: scene_spec_json 不是合法 JSON: {ex}")
        if pano_model not in PANO_MODEL_OPTIONS:
            raise ValueError(f"P1_360SceneGenerator: pano_model 只能是 {PANO_MODEL_OPTIONS}，收到 {pano_model!r}")

        ref_mode = REF_MODE_IDS.get(spec.get("reference_mode")) or spec.get("reference_mode")
        if ref_mode not in ("external_reference", "self_reference"):
            raise ValueError(
                f"P1_360SceneGenerator: scene_spec_json 的 reference_mode 无效：{spec.get('reference_mode')!r}"
            )
        project_name = str(spec.get("project_name") or "MyShortDrama")
        asset_name = _safe_name(spec.get("asset_name") or "")
        scene_prompt = spec.get("scene_prompt") or DEFAULT_SCENE_PROMPT
        seed_prompt = spec.get("seed_prompt") or build_seed_prompt(scene_prompt)
        pano_w = spec.get("pano_width")
        pano_h = spec.get("pano_height")
        if pano_w in (None, "") or pano_h in (None, ""):
            pano_w, pano_h = PANO_WIDTH, PANO_HEIGHT
        else:
            try:
                pano_w, pano_h = int(pano_w), int(pano_h)
            except Exception:
                raise ValueError(
                    "P1_360SceneGenerator: scene_spec_json 的 pano_width / pano_height 必须是整数，"
                    f"收到 {pano_w!r} / {pano_h!r}"
                )
        if pano_w <= 0 or pano_h <= 0:
            raise ValueError(
                f"P1_360SceneGenerator: pano_width / pano_height 必须大于 0，收到 {pano_w} / {pano_h}"
            )
        pano_prompt = spec.get("pano_prompt") or build_panorama_prompt(scene_prompt, pano_w, pano_h)
        try:
            seed = int(seed_value)
        except Exception:
            raise ValueError(f"P1_360SceneGenerator: seed_value 必须是整数，收到 {seed_value!r}")
        if seed < 0:
            raise ValueError(f"P1_360SceneGenerator: seed_value 不能为负数，收到 {seed_value!r}")

        p = _effective_params(pano_model, auto_model_params, steps, cfg, sampler_name, scheduler)
        warnings = []

        # 统一单接口：Qwen / H3 都必须接 model/clip/vae（与资产 #5 一致）
        if model is None or clip is None or vae is None:
            raise ValueError(
                f"P1_360SceneGenerator: 当前 pano_model={pano_model}，但模型加载器未接通；"
                "请把加载器组的 MODEL/CLIP/VAE 接到本节点的 model/clip/vae。"
                "（Qwen 与 H3-Image 共用这一套单接口；切 H3 时 #2 CLIPLoader 的 type 要选 minimax）"
            )
        active_model, active_clip, active_vae = model, clip, vae
        active_loader = "qwen" if pano_model in QWEN_PANO_MODELS else "h3"

        external_refs = [ref_image_1, ref_image_2, ref_image_3, ref_image_4]
        seed_info = None
        pano_refs = []
        ignored_external = 0

        try:
            if ref_mode == "self_reference":
                ignored_external = sum(1 for x in external_refs if x is not None)
                if ignored_external:
                    warnings.append(
                        f"无外部参考（自参考）模式已忽略 {ignored_external} 张外部参考图；只把本次生成的 seed 当参考。"
                    )
                t_seed = time.time()
                if pano_model in QWEN_PANO_MODELS:
                    seed_img = _qwen_seed_image(active_model, active_clip, active_vae, seed_prompt, seed, p)
                else:
                    seed_img = _h3_seed_image(active_model, active_clip, active_vae, seed_prompt, seed, p)
                # 自参考 seed 落盘到 CPU，并清掉 seed 阶段占用的中间显存，再进入全景采样
                seed_img = seed_img.detach().cpu()
                _soft_empty_cache()
                seed_elapsed = round(time.time() - t_seed, 1)
                seed_path = _save_seed_image(seed_img, project_name, asset_name)
                seed_info = {
                    "prompt": seed_prompt,
                    "width": SEED_WIDTH,
                    "height": SEED_HEIGHT,
                    "steps": p["steps"],
                    "cfg": p["cfg"],
                    "sampler_name": p["sampler_name"],
                    "scheduler": p["scheduler"],
                    "seed_value": seed,
                    "elapsed_s": seed_elapsed,
                    "path": seed_path,
                }
                pano_refs = [seed_img]
            else:
                pano_refs = _collect_external_refs(external_refs)
                if pano_model == PANO_MODEL_H3 and len(pano_refs) > 1:
                    warnings.append(
                        f"H3-Image 外部参考 2–4 张尚未实测（本次 {len(pano_refs)} 张）；"
                        "已按多参考传入，若跨格漂移请先用 1 张参考。"
                    )

            t_pano = time.time()
            if pano_model in QWEN_PANO_MODELS:
                pano = _qwen_pano_image(
                    active_model, active_clip, active_vae, pano_prompt, pano_refs, seed, p,
                    width=pano_w, height=pano_h, tiled_vae_decode=tiled_vae_decode,
                )
            else:
                pano = _h3_pano_image(
                    active_model, active_clip, active_vae, pano_prompt, pano_refs, seed, p,
                    width=pano_w, height=pano_h,
                )
            pano_elapsed = round(time.time() - t_pano, 1)
        except Exception:
            raise

        # 全景母版落盘（固定 panorama.png，便于以后免生成重新切机位）
        pano_path = _save_panorama_image(pano, project_name, asset_name)

        info = {
            "node": "P1_360SceneGenerator",
            "version": "3.0",
            "project_name": project_name,
            "asset_name": asset_name,
            "style_preset": spec.get("style_preset") or "",
            "resolved_style_preset": spec.get("resolved_style_preset") or spec.get("style_preset") or "",
            "style_inherited": bool(spec.get("style_inherited", False)),
            "style_inherit_reason": spec.get("style_inherit_reason") or "",
            "style_anchor": spec.get("style_anchor") or "",
            "reference_mode": ref_mode,
            "reference_mode_label": spec.get("reference_mode_label") or ref_mode,
            "pano_model": pano_model,
            "active_loader": active_loader,
            "scene_prompt": scene_prompt,
            "seed_prompt": seed_prompt,
            "pano_prompt": pano_prompt,
            "seed_value": seed,
            "width": pano_w,
            "height": pano_h,
            "steps": p["steps"],
            "cfg": p["cfg"],
            "sampler_name": p["sampler_name"],
            "scheduler": p["scheduler"],
            "denoise": 1.0,
            "encode_resolution": ENCODE_RESOLUTION,
            "auto_model_params": p["auto_model_params"],
            "lora": None,
            "reference_count": len(pano_refs),
            "reference_keys": [f"image_{i + 1}" for i in range(len(pano_refs))],
            "external_refs_ignored": ignored_external,
            "seed": seed_info,
            "panorama_path": pano_path,
            "panorama_saved": bool(pano_path),
            "warnings": warnings,
            "seed_elapsed_s": seed_info["elapsed_s"] if seed_info else None,
            "pano_elapsed_s": pano_elapsed,
            "elapsed_s": round(time.time() - t0, 1),
            "equirect": {
                "per_step_roll": {
                    "enabled": pano_model in QWEN_PANO_MODELS,
                    "mode": ROLL_MODE,
                    "seed": ROLL_SEED,
                    "feather_columns": ROLL_FEATHER_COLUMNS,
                    "start_percent": ROLL_START_PERCENT,
                },
                "circular_vae_decoder": pano_model in QWEN_PANO_MODELS,
                "h3_seamless_vae_decode": pano_model == PANO_MODEL_H3,
                "h3_blend_columns": H3_VAE_BLEND_COLUMNS if pano_model == PANO_MODEL_H3 else None,
                "tiled_vae_decode": bool(tiled_vae_decode and pano_model in QWEN_PANO_MODELS),
                "vae_restored_after_decode": True,
            },
        }
        print(
            f"[P1_360SceneGenerator] model={pano_model} mode={ref_mode} refs={len(pano_refs)} "
            f"{pano_w}x{pano_h} steps={p['steps']} seed={seed} elapsed={info['elapsed_s']}s",
            flush=True,
        )
        return (pano, json.dumps(info, ensure_ascii=False, indent=1))
