import json
import os
import re
import hashlib
import numpy as np
from PIL import Image
import torch

import nodes
import folder_paths
try:
    import comfy.model_management
except Exception:  # 离线测试
    comfy = None
from .adapters import (
    encode_conditioning, prepare_conditioning, NEW_REF_MODES, upsample_flux3_prompt,
    _run_v3_node,
)
from .prompt_hub import adapt_slot_prompt, adapt_slot_ref_source
try:
    from .scene_common import _safe_name
except Exception:
    def _safe_name(name, default=""):
        s = str(name or "").replace("..", "_")
        s = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", s).strip(" .")
        return s or default


def _soft_empty_cache():
    """清一次 CUDA 缓存（离线测试没有 ComfyUI 时静默跳过）。"""
    try:
        mm = getattr(comfy, "model_management", None) if comfy is not None else None
        fn = getattr(mm, "soft_empty_cache", None)
        if callable(fn):
            fn()
    except Exception:
        pass


def _tensor_to_pil(img_tensor):
    arr = img_tensor[0].detach().cpu().numpy()
    arr = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _pil_to_tensor(pil_img):
    arr = np.array(pil_img.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _hash_text(value):
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]


_BAD_PATH_CHARS = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def _safe_project_name(name):
    """Windows 路径安全清洗：非法字符与 `..` 统一替换为 `_`，去首尾点/空格，空则回退默认名。"""
    s = str(name or "").replace("..", "_")
    s = _BAD_PATH_CHARS.sub("_", s).strip(" .")
    return s or "MyShortDrama"


def _pil_to_ref_hash(pil_img):
    """固定 64x64 uint8 内容哈希（不看分辨率/浮点精度，存盘读回一致）。"""
    small = pil_img.convert("RGB").resize((64, 64), Image.BILINEAR)
    return hashlib.sha1(np.asarray(small, dtype=np.uint8).tobytes()).hexdigest()[:12]


def _image_content_hash(img_tensor):
    if img_tensor is None:
        return "none"
    return _pil_to_ref_hash(_tensor_to_pil(img_tensor))


def _module_sig(root, max_tensors=6, max_elems=1024):
    try:
        chunks = []
        it = iter(root.parameters())
        for _ in range(max_tensors):
            try:
                p = next(it)
            except StopIteration:
                break
            try:
                t = p.detach().flatten()[:max_elems].to("cpu", torch.float32)
                chunks.append(t.numpy().tobytes())
            except Exception:
                continue
        if not chunks:
            return "empty"
        return hashlib.sha1(b"".join(chunks)).hexdigest()[:12]
    except Exception:
        return "err"


def _model_identity(model, clip, vae):
    """UNET / CLIP / VAE 标识：ComfyUI 的 model 对象不带文件名，
    用结构类名 + 各模块前 6 个张量前 1024 数的指纹（换底模/换 CLIP/换 VAE 会改变）。"""
    targets = [
        ("unet", getattr(model, "model", None)),
        ("clip", getattr(clip, "cond_stage_model", None)),
        ("vae", getattr(vae, "first_stage_model", None)),
    ]
    parts = []
    for tag, base in targets:
        if base is None:
            parts.append(f"{tag}=none")
            continue
        name = type(base).__name__
        try:
            has_params = next(base.parameters(), None) is not None
        except Exception:
            has_params = False
        parts.append(f"{tag}={name}#{_module_sig(base)}" if has_params else f"{tag}={name}")
    return "|".join(parts)


def _empty_latent_for_model(model, w, h):
    """Build the empty latent with the sampler model's own latent format
    (channels + spatial downscale ratio) instead of assuming SD1.5 (4ch / 8x)."""
    latent_format = None
    if model is not None and hasattr(model, "get_model_object"):
        try:
            latent_format = model.get_model_object("latent_format")
        except Exception:
            latent_format = None
    if latent_format is None:
        latent_format = getattr(getattr(model, "model", None), "latent_format", None)
    channels = int(getattr(latent_format, "latent_channels", 4) or 4)
    ratio = int(getattr(latent_format, "spacial_downscale_ratio", 8) or 8)
    w = max(ratio * 2, (int(w) // ratio) * ratio)
    h = max(ratio * 2, (int(h) // ratio) * ratio)
    return torch.zeros([1, channels, h // ratio, w // ratio], device="cpu")


# 自动参数表（ref_mode → 官方推荐设置；auto_model_params=True 时生效）
# 注：3 个模型的 cfg 都是 1.0、采样器/调度器都是 euler/simple；flux_guidance 为兼容字段（不读取）。
AUTO_MODEL_PARAMS = {
    "qwen_image_2_1": {"steps": 40, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "flux_guidance": 3.5},
    "qwen_image_2_1_turbo": {"steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "flux_guidance": 3.5},
    "h3_image": {"steps": 6, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "flux_guidance": 3.5},
}


class P1_AssetGenerator:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "asset_spec_json": ("STRING", {"forceInput": True}),
                "negative_prompt": ("STRING", {"forceInput": True}),
                "ref_mode": (
                    ["qwen_image_2_1", "qwen_image_2_1_turbo", "h3_image"],
                    {"default": "qwen_image_2_1"},
                ),
                "auto_model_params": ("BOOLEAN", {"default": True}),  # 按 ref_mode 自动套步数/cfg/采样器/调度器（手填值仅在关闭时生效）
                "steps": ("INT", {"default": 20, "min": 1, "max": 80}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "sampler_name": (
                    ["euler", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "uni_pc"],
                    {"default": "euler"},
                ),
                "scheduler": (
                    ["simple", "normal", "karras", "sgm_uniform", "beta"],
                    {"default": "simple"},
                ),
                "flux_guidance": ("FLOAT", {"default": 3.5, "min": 1.0, "max": 10.0, "step": 0.1}),
                "global_seed": ("INT", {"default": 100, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "seed_slot_1": ("INT", {"default": -1, "min": -1, "max": 0xFFFFFFFFFFFFFFFF}),
                "seed_slot_2": ("INT", {"default": -1, "min": -1, "max": 0xFFFFFFFFFFFFFFFF}),
                "seed_slot_3": ("INT", {"default": -1, "min": -1, "max": 0xFFFFFFFFFFFFFFFF}),
                "seed_slot_4": ("INT", {"default": -1, "min": -1, "max": 0xFFFFFFFFFFFFFFFF}),
                "seed_slot_5": ("INT", {"default": -1, "min": -1, "max": 0xFFFFFFFFFFFFFFFF}),
                "use_disk_cache": ("BOOLEAN", {"default": True}),
                "save_to_output": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "external_ref_image": ("IMAGE",),
                "outfit_ref_image": ("IMAGE",),
                "upsampler_clip": ("CLIP",),  # 兼容保留：已无 flux3_klein 选项，当前 3 模型不读取
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("slot_1", "slot_2", "slot_3", "slot_4", "slot_5", "manifest_json")
    FUNCTION = "generate_assets"
    CATEGORY = "P1_时光"

    def _empty_placeholder(self, w=512, h=512):
        arr = np.full((1, h, w, 3), 0.78, dtype=np.float32)
        return torch.from_numpy(arr)

    def _sample_single(
        self,
        model,
        clip,
        vae,
        ref_mode,
        prompt_text,
        negative_text,
        w,
        h,
        steps,
        cfg,
        sampler_name,
        scheduler,
        seed,
        flux_guidance,
        ref_image=None,
        outfit_ref_image=None,
    ):
        w = max(64, (int(w) // 16) * 16)
        h = max(64, (int(h) // 16) * 16)

        prep = None
        if ref_mode in NEW_REF_MODES:
            if ref_mode in ("flux3_klein", "h3_image"):
                w = max(64, (int(w) // 32) * 32)
                h = max(64, (int(h) // 32) * 32)
            prep = prepare_conditioning(
                ref_mode, clip, vae, prompt_text, negative_text or "",
                ref_image=ref_image, ref_image2=outfit_ref_image,
                guidance=flux_guidance, width=w, height=h,
            )

        if prep is not None:
            # V1.2 多模型：条件/负向/latent 由模型专属节点给出（Fibo2 128ch latent、H3 24ch latent…）
            positive = prep["positive"]
            negative = prep["negative"]
            lat_t = prep.get("latent")
            latent = {"samples": lat_t if lat_t is not None else _empty_latent_for_model(model, w, h)}
        else:
            positive = encode_conditioning(
                ref_mode, clip, vae, prompt_text, ref_image=ref_image, guidance=flux_guidance,
                ref_image2=outfit_ref_image,
            )
            if float(cfg) <= 1.0:
                # cfg<=1 时负向不参与引导：用 ConditioningZeroOut(positive) 省掉一次 8B 文本编码
                try:
                    negative = _run_v3_node("ConditioningZeroOut", conditioning=positive)[0]
                except Exception:
                    negative = encode_conditioning(
                        ref_mode, clip, vae, "", ref_image=None, guidance=flux_guidance
                    )
            else:
                negative = encode_conditioning(
                    ref_mode, clip, vae, negative_text, ref_image=None, guidance=flux_guidance
                )
            latent = {"samples": _empty_latent_for_model(model, w, h)}

        samples = nodes.common_ksampler(
            model,
            seed,
            steps,
            cfg,
            sampler_name,
            scheduler,
            positive,
            negative,
            latent,
            denoise=1.0,
        )[0]
        del positive, negative, latent
        _soft_empty_cache()

        latent_samples = samples["samples"]
        out = None
        if w * h >= 1_800_000 and hasattr(vae, "decode_tiled"):
            try:
                out = vae.decode_tiled(
                    latent_samples, tile_x=64, tile_y=64, overlap=16
                )
            except Exception:
                out = None
        if out is None:
            out = vae.decode(latent_samples)
        # H3-Image 等视频 VAE 解码出 5 维 [B,T,H,W,C]：与官方 VAEDecode 节点一致，合并到 4 维 [B*T,H,W,C]
        if getattr(out, "dim", lambda: 0)() == 5:
            out = out.reshape(-1, out.shape[-3], out.shape[-2], out.shape[-1])
        out = out.detach().cpu()
        del samples
        _soft_empty_cache()
        return out

    def _resolve_ref(self, ref_source, external_ref, slot_map):
        if ref_source in (None, "", "external"):
            return external_ref
        if ref_source == "none":
            # 纯文生开局（hub ref_intent=text_only）：明确不吃参考图，即使外面接了 external_ref_image
            return None
        if ref_source in slot_map:
            return slot_map[ref_source]
        # 严格报错：不再静默退化成纯文生图
        raise ValueError(
            f"P1_资产引擎: 参考源 '{ref_source}' 尚未生成或不存在"
            f"（检查 spec 的 ref_source，已生成: {sorted(slot_map.keys())}）"
        )

    def generate_assets(
        self,
        model,
        clip,
        vae,
        asset_spec_json,
        negative_prompt,
        ref_mode,
        steps,
        cfg,
        sampler_name,
        scheduler,
        flux_guidance,
        seed_slot_1,
        seed_slot_2,
        seed_slot_3,
        seed_slot_4,
        seed_slot_5,
        use_disk_cache,
        save_to_output,
        external_ref_image=None,
        outfit_ref_image=None,
        upsampler_clip=None,
        auto_model_params=True,
        global_seed=100,
    ):
        spec = json.loads(asset_spec_json)
        project = _safe_project_name(spec.get("project_name", "MyShortDrama"))
        asset_name = _safe_name(spec.get("asset_name") or "")
        asset_mode = spec.get("asset_mode", "character_pack")
        slots = spec.get("slots", [])[:5]
        # V1.5 自动参数：选 ref_mode 即按官方表覆盖 steps/cfg/sampler/scheduler/flux_guidance
        auto_model_params = True if auto_model_params is None else bool(auto_model_params)
        _ap = AUTO_MODEL_PARAMS.get(ref_mode)
        if _ap is None:
            raise ValueError(
                f"P1_资产引擎: ref_mode='{ref_mode}' 不在支持列表（仅支持 "
                + " / ".join(AUTO_MODEL_PARAMS.keys())
                + "）；旧 flux_2 / generic_t2i / fibo2_edit / flux3_klein 已移除，请在 #5 ref_mode 重新选择"
            )
        if auto_model_params:
            steps = int(_ap["steps"])
            cfg = float(_ap["cfg"])
            sampler_name = _ap["sampler_name"]
            scheduler = _ap["scheduler"]
            flux_guidance = float(_ap.get("flux_guidance", flux_guidance))
        print(
            f"[P1] ref_mode={ref_mode} auto_model_params={auto_model_params} -> "
            f"steps={steps} cfg={cfg} sampler={sampler_name} scheduler={scheduler} guidance={flux_guidance}",
            flush=True,
        )
        raw_seeds = [seed_slot_1, seed_slot_2, seed_slot_3, seed_slot_4, seed_slot_5]
        # seed_slot_n >= 0 → 该槽独立种子；-1 → 跟随 global_seed（第 n 槽 = global_seed + n）
        seeds = [
            (int(s) if (s is not None and int(s) >= 0) else int((int(global_seed) + (i + 1)) & 0xFFFFFFFFFFFFFFFF))
            for i, s in enumerate(raw_seeds)
        ]

        # 校验 ref_source 引用合法性（none = 明确不吃参考图）
        slot_ids = {f"slot_{i+1}" for i in range(len(slots))}
        for i, slot in enumerate(slots):
            rs = slot.get("ref_source", "external")
            if rs not in (None, "", "external", "none") and rs not in slot_ids:
                raise ValueError(
                    f"P1_资产引擎: 槽 {slot.get('id', f'slot_{i+1}')} 的 ref_source='{rs}' 不存在"
                    f"（可用: external / none / {sorted(slot_ids)}）"
                )

        # 要求外部参考图却没有接 → 明确报错，不静默退化
        for i, slot in enumerate(slots):
            if slot.get("require_external") and external_ref_image is None:
                if asset_mode == "expression_pack":
                    _hint = (
                        "表情设定卡 的每个槽都必须接人物参考图（该模式不看 ref_intent）—— "
                        "请把人物照 LoadImage 接到 external_ref_image"
                    )
                elif asset_mode == "prop_pack":
                    _hint = (
                        "道具设定的「参考图·锁人锁衣」需要物件参考图——请把物件图 LoadImage 接到 external_ref_image；"
                        "要纯文生请把 ref_intent 改回「纯文生开局」"
                    )
                else:
                    _hint = (
                        "总控 ref_intent 为「参考图·锁人锁衣 / 参考图·文字换装 / 参考图·双图换装」之一—— "
                        "请把 LoadImage 接到 external_ref_image；要纯文生请把 ref_intent 改回「纯文生开局」"
                    )
                raise ValueError(f"P1_资产引擎: 槽 {slot.get('id', f'slot_{i+1}')} 需要参考图（{_hint}）")

        # 要求服装参考图（双图换装）却没有接 → 明确报错
        for i, slot in enumerate(slots):
            if slot.get("use_outfit_ref") and outfit_ref_image is None:
                raise ValueError(
                    f"P1_资产引擎: 槽 {slot.get('id', f'slot_{i+1}')} 需要服装参考图"
                    "（总控 ref_intent 为「参考图·双图换装」）—— 请把衣服图（平铺/挂拍/单件）的 LoadImage "
                    "接到 outfit_ref_image；只想用文字描述换装请改回「参考图·文字换装」"
                )

        # 按依赖顺序执行（被参考的槽必须先算；存在循环则报错）
        order = []
        done = set()
        pending = list(range(len(slots)))
        while pending:
            progressed = False
            for i in list(pending):
                rs = slots[i].get("ref_source", "external")
                if rs in (None, "", "external", "none") or rs in done:
                    order.append(i)
                    done.add(f"slot_{i+1}")
                    pending.remove(i)
                    progressed = True
            if not progressed:
                raise ValueError(
                    "P1_资产引擎: 参考链出现循环/死锁: "
                    + ", ".join(f"{slots[i].get('id', i)}<-{slots[i].get('ref_source')}" for i in pending)
                )

        outputs = [self._empty_placeholder() for _ in range(5)]
        slot_map = {}
        manifest_items = []

        # 换底模 / CLIP / VAE 必须使缓存失效（对象不带文件名，用权重指纹）
        model_id = _model_identity(model, clip, vae)

        # save_to_output=False 时缓存写 ComfyUI 的 temp/，不污染 output/
        base_dir = folder_paths.get_output_directory() if save_to_output else folder_paths.get_temp_directory()
        out_root = os.path.join(base_dir, "P1_Assets", project, asset_mode)
        if asset_name:
            out_root = os.path.join(out_root, asset_name)
        cache_root = os.path.join(out_root, "_cache")
        will_write = save_to_output or use_disk_cache
        if will_write:
            os.makedirs(out_root, exist_ok=True)
            os.makedirs(cache_root, exist_ok=True)

        for idx in order:
            slot = slots[idx]
            seed = seeds[idx]
            slot_id = slot.get("id", f"slot_{idx+1}")
            w = slot.get("w", 1024)
            h = slot.get("h", 1024)
            ref_source = slot.get("ref_source", "external")
            # V1.4 实测优化：01/05 特写直接参考原照（FLUX3 01 例外保 slot_2）
            ref_source = adapt_slot_ref_source(
                ref_mode, slot_id, ref_source, spec, external_ref_image is not None
            )
            ref_img = self._resolve_ref(ref_source, external_ref_image, slot_map)
            # V1.3 分模型提示词：Qwen 原样；Fibo2→VGL JSON、H3→<Picture 1> 官方口吻、FLUX3→caption/UpSampler 请求
            adapted = adapt_slot_prompt(ref_mode, slot_id, slot.get("prompt", ""), spec)
            prompt_text = adapted.get("prompt", slot.get("prompt", ""))
            prompt_tag = adapted.get("tag", "orig")
            upsample_err = ""
            upsample_on = bool(
                ref_mode == "flux3_klein" and upsampler_clip is not None
                and adapted.get("upsample_request")
            )

            # 缓存键：参考图用 64x64 内容哈希（不再用 seed 当上游版本号），
            # 并把模型指纹、negative、flux_guidance 一并纳入；V1.3 加 prompt_tag / upsampler 标记
            ref_hash = _image_content_hash(ref_img)
            outfit_img = outfit_ref_image if slot.get("use_outfit_ref") else None
            outfit_hash = _image_content_hash(outfit_img) if outfit_img is not None else "none"
            base_key_parts = [
                ref_mode, str(steps), f"{cfg}", sampler_name, scheduler, f"{flux_guidance}",
                str(seed), f"{w}x{h}", prompt_text, negative_prompt or "",
                f"ref={ref_source}:{ref_hash}",
                f"model={model_id}",
                f"padapt={prompt_tag}",
            ]
            if outfit_img is not None:
                base_key_parts.append(f"outfit={outfit_hash}")
            cache_key = _hash_text("|".join(base_key_parts + [f"up={int(upsample_on)}"]))
            # upsample 失败回退时写 up=0 缓存，绝不污染 up=1（否则修好放大器也一直命中回退图）
            fallback_cache_key = _hash_text("|".join(base_key_parts + ["up=0"]))
            # 缓存统一放 _cache/ 子目录（带内容哈希，多版本并存）；output/ 根目录只放干净文件名
            cache_path = os.path.join(cache_root, f"{slot_id}_{cache_key}.png")
            fallback_cache_path = os.path.join(cache_root, f"{slot_id}_{fallback_cache_key}.png")
            legacy_path = os.path.join(out_root, f"{slot_id}_{cache_key}.png")  # 旧版缓存位置（兼容命中）
            clean_path = os.path.join(out_root, f"{slot_id}.png")               # 给人看的干净文件名
            manifest_cache_path = cache_path if will_write else ""

            hit_path = None
            if use_disk_cache:
                if os.path.exists(cache_path):
                    hit_path = cache_path
                elif os.path.exists(legacy_path):
                    hit_path = legacy_path
            if hit_path is not None:
                img_tensor = _pil_to_tensor(Image.open(hit_path))
                status = "cached"
                if hit_path == legacy_path and will_write:
                    _tensor_to_pil(img_tensor).save(cache_path)  # 旧缓存搬进 _cache/
            else:
                final_prompt = prompt_text
                upsample_err = ""
                if upsample_on:
                    try:
                        up_text = upsample_flux3_prompt(upsampler_clip, adapted["upsample_request"], ref_img)
                        if up_text and len(up_text) > 20:
                            final_prompt = up_text
                            prompt_tag += "+upsampler"
                        else:
                            upsample_err = "empty"
                    except Exception as _up_ex:
                        upsample_err = str(_up_ex)[:160]
                        print(f"[P1] FLUX3 upsampler failed, fallback caption: {upsample_err}", flush=True)
                img_tensor = self._sample_single(
                    model=model,
                    clip=clip,
                    vae=vae,
                    ref_mode=ref_mode,
                    prompt_text=final_prompt,
                    negative_text=negative_prompt,
                    w=w,
                    h=h,
                    steps=steps,
                    cfg=cfg,
                    sampler_name=sampler_name,
                    scheduler=scheduler,
                    seed=seed,
                    flux_guidance=flux_guidance,
                    ref_image=ref_img,
                    outfit_ref_image=outfit_img,
                )
                close_path = fallback_cache_path if (upsample_on and upsample_err) else cache_path
                if will_write:
                    _tensor_to_pil(img_tensor).save(close_path)
                    manifest_cache_path = close_path
                status = "generated"

            # save_to_output=True：无论新算还是缓存命中，都把结果同步写一份干净文件名
            if save_to_output:
                _tensor_to_pil(img_tensor).save(clean_path)

            slot_map[f"slot_{idx+1}"] = img_tensor
            outputs[idx] = img_tensor
            manifest_items.append(
                {
                    "slot": idx + 1,
                    "id": slot_id,
                    "label": slot.get("label", slot_id),
                    "ref_source": ref_source,
                    "ref_hash": ref_hash,
                    "outfit_hash": outfit_hash,
                    "seed": seed,
                    "seed_setting": raw_seeds[idx],
                    "size": [w, h],
                    "status": status,
                    "prompt_tag": prompt_tag,
                    "upsampler": bool(upsample_on),
                    "upsampler_error": upsample_err,
                    "path": clean_path if save_to_output else "",
                    "cache_path": manifest_cache_path,
                }
            )

        manifest_items.sort(key=lambda m: m["slot"])
        manifest = {
            "project_name": project,
            "asset_name": asset_name,
            "asset_mode": asset_mode,
            "ref_mode": ref_mode,
            "output_resolution": str(spec.get("output_resolution") or "2K"),
            "background_tone": str(spec.get("background_tone") or ""),
            "resolution_scale": float(spec.get("resolution_scale") or 1.0),
            "style_preset": spec.get("resolved_style_preset") or spec.get("style_preset") or "",
            "resolved_style_preset": spec.get("resolved_style_preset") or spec.get("style_preset") or "",
            "style_inherited": bool(spec.get("style_inherited", False)),
            "model_id": model_id,
            "auto_model_params": bool(auto_model_params),
            "effective_params": {
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "flux_guidance": float(flux_guidance),
                "auto_model_params": bool(auto_model_params),
            },
            "items": manifest_items,
        }
        return (
            outputs[0],
            outputs[1],
            outputs[2],
            outputs[3],
            outputs[4],
            json.dumps(manifest, ensure_ascii=False, indent=2),
        )

