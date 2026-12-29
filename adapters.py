import os
import re
import importlib
import nodes


def _try_reference_latent(cond, vae, ref_image):
    """Attach a ReferenceLatent conditioning entry if available in current ComfyUI."""
    if ref_image is None or vae is None:
        return cond
    try:
        ref_latent = vae.encode(ref_image[:, :, :, :3])
    except Exception:
        return cond

    try:
        import node_helpers
        return node_helpers.conditioning_set_values(
            cond, {"reference_latents": [ref_latent]}, append=True
        )
    except Exception:
        return cond


def _encode_qwen_image_2_1(clip, vae, prompt_text, ref_image=None, ref_image2=None):
    """
    Adapter for Qwen-Image 2.1 (default).
    Uses ComfyUI's built-in Qwen edit encoder when available and falls back safely
    to standard CLIPTextEncode + ReferenceLatent if the host ComfyUI build differs.
    ref_image2 (可选第二张参考图) 只通过 TextEncodeQwenImageEditPlus 的 image2 传入
    （节点原生支持 image1..3，内部自动拼 "Picture 1/2: <vision>" 前缀并把各自 VAE 编码塞进 reference_latents）。
    """
    if ref_image is not None:
        # Try built-in TextEncodeQwenImageEditPlus / TextEncodeQwenImageEdit
        for cls_name in ("TextEncodeQwenImageEditPlus", "TextEncodeQwenImageEdit"):
            node_cls = nodes.NODE_CLASS_MAPPINGS.get(cls_name)
            if node_cls is not None:
                try:
                    encoder = node_cls()
                    fn = getattr(encoder, encoder.FUNCTION)
                    if cls_name == "TextEncodeQwenImageEditPlus":
                        kw = dict(clip=clip, prompt=prompt_text, vae=vae, image1=ref_image)
                        if ref_image2 is not None:
                            kw["image2"] = ref_image2
                        res = fn(**kw)
                    else:
                        res = fn(clip=clip, prompt=prompt_text, vae=vae, image=ref_image)
                    return res[0]
                except Exception:
                    continue

    # Safe fallback: standard encode + reference latent
    tokens = clip.tokenize(prompt_text)
    cond = clip.encode_from_tokens_scheduled(tokens)
    if ref_image is not None:
        cond = _try_reference_latent(cond, vae, ref_image)
    if ref_image2 is not None:
        cond = _try_reference_latent(cond, vae, ref_image2)
    return cond


def _encode_h3_image(clip, vae, prompt_text, ref_image=None, ref_image2=None):
    """
    [旧草稿，保留兼容] 仅标准 Qwen3-VL 编码 + ReferenceLatent 挂参考。
    真正的 MiniMax-H3-Image 走下方 prepare_conditioning() 的 "h3_image" 分支
    （MiniMaxH3ImageConditioning 自带 24 通道 latent + ConditioningZeroOut）。
    """
    tokens = clip.tokenize(prompt_text)
    cond = clip.encode_from_tokens_scheduled(tokens)
    if ref_image is not None:
        cond = _try_reference_latent(cond, vae, ref_image)
    if ref_image2 is not None:
        cond = _try_reference_latent(cond, vae, ref_image2)
    return cond


def encode_conditioning(ref_mode, clip, vae, prompt_text, ref_image=None, guidance=3.5, ref_image2=None):
    """仅覆盖 Qwen / 旧 h3_image 兼容分支；Fibo2/FLUX3/H3 主路径走 prepare_conditioning()。"""
    if ref_mode in ("qwen_image_2_1", "qwen_image_2_1_turbo"):
        return _encode_qwen_image_2_1(clip, vae, prompt_text, ref_image=ref_image, ref_image2=ref_image2)
    if ref_mode == "h3_image":
        return _encode_h3_image(clip, vae, prompt_text, ref_image=ref_image, ref_image2=ref_image2)
    raise ValueError(
        f"P1_adapters: encode_conditioning 不支持 ref_mode='{ref_mode}'"
        "（Fibo2/FLUX3/H3 走 prepare_conditioning；旧 flux_2 / generic_t2i 已移除）"
    )


# =============================================================================
# V1.2 多模型支持：Fibo 2.0 Edit / FLUX 3 Image Klein / MiniMax-H3-Image
# 这三个模型不能只用「CLIP 编码 + 空 latent」通用路径：
#   - fibo2_edit : TextEncodeFibo2 一个节点同时出 positive/negative/latent(128ch)
#   - flux3_klein: 文本编码后要把参考图 VAE latent 挂到 conditioning 的 reference_latents；
#                  latent 用模型自己的 latent_format(128ch, 16x)
#   - h3_image   : MiniMaxH3ImageConditioning 直接出 conditioning + 24 通道 latent，
#                  负向用 ConditioningZeroOut(positive)
# 节点均按名称从 nodes.NODE_CLASS_MAPPINGS 取；缺失时按模块 import 头补查。
# =============================================================================

NEW_REF_MODES = ("fibo2_edit", "flux3_klein", "h3_image")

_NODE_FALLBACK = {
    "TextEncodeFibo2": ("comfy_extras.nodes_fibo2", "TextEncodeFibo2"),
    "MiniMaxH3ImageConditioning": ("comfy_extras.nodes_minimax_h3", "MiniMaxH3ImageConditioning"),
    "ConditioningZeroOut": ("comfy_extras.nodes_cond", "ConditioningZeroOut"),
}


def _get_node_cls(node_id):
    cls = nodes.NODE_CLASS_MAPPINGS.get(node_id)
    if cls is not None:
        return cls
    hint = _NODE_FALLBACK.get(node_id)
    if hint:
        try:
            mod = importlib.import_module(hint[0])
            return getattr(mod, hint[1])
        except Exception:
            return None
    return None


def _run_v3_node(node_id, **kwargs):
    """调用 ComfyUI V3 core 节点（io.ComfyNode 子类，classmethod execute）。返回 NodeOutput（可下标取）。"""
    cls = _get_node_cls(node_id)
    if cls is None:
        raise RuntimeError(
            f"P1_适配器: 当前 ComfyUI 缺少核心节点 {node_id}，请更新 ComfyUI 到支持该模型的版本"
        )
    try:
        fn = getattr(cls, "execute")
        return fn(**kwargs)
    except AttributeError:
        inst = cls()
        fn = getattr(inst, getattr(inst, "FUNCTION", "execute"))
        return fn(**kwargs)


def _img_rgb(img):
    if img is None:
        return None
    try:
        if img.dim() == 4 and img.shape[-1] >= 3:
            return img[:, :, :, :3]
    except Exception:
        pass
    return img


def _resize_ref_mp(img, megapixels=1.0):
    """按 FLUX 3 / FLUX.2 官方模板（ReferenceMultiLatent resize）把参考图缩到约 1MP。"""
    try:
        import math
        if img is None:
            return None
        h, w = int(img.shape[1]), int(img.shape[2])
        scale = math.sqrt(megapixels * 1024 * 1024 / float(w * h))
        nw = max(1, round(w * scale))
        nh = max(1, round(h * scale))
        if nw == w and nh == h:
            return img
        import comfy.utils
        return comfy.utils.common_upscale(img.movedim(-1, 1), nw, nh, "lanczos", "disabled").movedim(1, -1)
    except Exception:
        return img


def _vae_encode(vae, img):
    if img is None or vae is None:
        return None
    try:
        return vae.encode(_img_rgb(img))
    except Exception:
        return None


def _cond_append_refs(cond, ref_latents):
    if not ref_latents:
        return cond
    try:
        import node_helpers
        return node_helpers.conditioning_set_values(cond, {"reference_latents": ref_latents}, append=True)
    except Exception:
        return cond


def _rewrite_refs(prompt_text, token1, token2, need_prefix=None):
    """把 hub 里的 'the reference image' / 'Picture 1/2' 改写成各模型认的参考占位符。"""
    t = prompt_text or ""
    t = t.replace("the reference image", token1).replace("reference image", token1)
    t = t.replace("the reference", token1)
    t = re.sub(r"(?<!<)Picture 1(?!>)", token1, t)
    t = re.sub(r"(?<!<)Picture 2(?!>)", token2, t)
    if need_prefix and token1 not in t:
        t = need_prefix + t
    return t


def _prep_fibo2(clip, vae, prompt_text, negative_text, ref_image, ref_image2, width, height):
    has_ref = ref_image is not None
    has_ref2 = ref_image2 is not None
    pt = _rewrite_refs(prompt_text, "<image_1>", "<image_2>")
    if has_ref and "<image_1>" not in pt:
        pt = "<image_1> is the reference image. " + pt
    images = {}
    if has_ref:
        images["image_1"] = _img_rgb(ref_image)
    if has_ref2:
        images["image_2"] = _img_rgb(ref_image2)
    out = _run_v3_node(
        "TextEncodeFibo2",
        clip=clip,
        prompt=pt,
        negative_prompt=negative_text or "",
        vae=vae,
        images=images,
        width=int(width),
        height=int(height),
        batch_size=1,
    )
    pos, neg, lat = out[0], out[1], out[2]
    lat_t = lat["samples"] if isinstance(lat, dict) and "samples" in lat else lat
    return {"positive": pos, "negative": neg, "latent": lat_t if hasattr(lat_t, "shape") else None}


def _prep_flux3(clip, vae, prompt_text, negative_text, ref_image, ref_image2, width, height):
    pt = (prompt_text or "").replace("Picture 1", "the first reference image").replace(
        "Picture 2", "the second reference image"
    )
    nt = (negative_text or "").replace("Picture 1", "the first reference image").replace(
        "Picture 2", "the second reference image"
    )
    pos = clip.encode_from_tokens_scheduled(clip.tokenize(pt))
    neg = clip.encode_from_tokens_scheduled(clip.tokenize(nt))
    refs = []
    for im in (ref_image, ref_image2):
        if im is not None:
            z = _vae_encode(vae, _resize_ref_mp(_img_rgb(im), 1.0))
            if z is not None:
                refs.append(z)
    pos = _cond_append_refs(pos, refs)
    neg = _cond_append_refs(neg, refs)
    return {"positive": pos, "negative": neg, "latent": None}


def _prep_h3_image(clip, vae, prompt_text, negative_text, ref_image, ref_image2, width, height):
    has_ref = ref_image is not None
    has_ref2 = ref_image2 is not None
    pt = _rewrite_refs(prompt_text, "<Picture 1>", "<Picture 2>")
    if has_ref and "<Picture 1>" not in pt:
        pt = "Based on <Picture 1>, " + pt
    images = {}
    if has_ref:
        images["image_1"] = _img_rgb(ref_image)
    if has_ref2:
        images["image_2"] = _img_rgb(ref_image2)
    out = _run_v3_node(
        "MiniMaxH3ImageConditioning",
        clip=clip,
        prompt=pt,
        width=int(width),
        height=int(height),
        vae=vae,
        images=images if images else None,
    )
    pos, lat = out[0], out[1]
    lat_t = lat["samples"] if isinstance(lat, dict) and "samples" in lat else lat
    # H3-Image：cfg=1 无负向；KSampler 的 negative 口照官方模板接 ConditioningZeroOut(positive)
    neg = pos
    try:
        neg = _run_v3_node("ConditioningZeroOut", conditioning=pos)[0]
    except Exception:
        neg = pos
    return {"positive": pos, "negative": neg, "latent": lat_t if hasattr(lat_t, "shape") else None}


def prepare_conditioning(
    ref_mode,
    clip,
    vae,
    prompt_text,
    negative_text="",
    ref_image=None,
    ref_image2=None,
    guidance=3.5,
    width=0,
    height=0,
):
    """V1.2 新增模型的完整条件准备。返回 {positive, negative, latent|None}；未覆盖的 ref_mode 返回 None。"""
    if ref_mode == "fibo2_edit":
        return _prep_fibo2(clip, vae, prompt_text, negative_text, ref_image, ref_image2, width, height)
    if ref_mode == "flux3_klein":
        return _prep_flux3(clip, vae, prompt_text, negative_text, ref_image, ref_image2, width, height)
    if ref_mode == "h3_image":
        return _prep_h3_image(clip, vae, prompt_text, negative_text, ref_image, ref_image2, width, height)
    return None


# ===========================================================================
# V1.3 FLUX 3 Image Klein 官方 Prompt Upsampler 调用
#   对应官方 f3i2i 子图：CLIPLoader(qwen3.5_9b_flux3_prompt_upsampler_w4a8, type=flux3)
#   + TextGenerate(system_prompt=<官方 2677 字 I2I system prompt>, image=参考图, max_length 3584,
#     do_sample=True, temperature 1.0, top_k 1, top_p 0.95, seed 758781618552631, mtp off)
# ===========================================================================
_UPSAMPLER_SYS = None


def _upsampler_system_prompt():
    global _UPSAMPLER_SYS
    if _UPSAMPLER_SYS is None:
        p = os.path.join(os.path.dirname(__file__), "flux3_upsampler_system_prompt.txt")
        with open(p, "r", encoding="utf-8") as f:
            _UPSAMPLER_SYS = f.read()
    return _UPSAMPLER_SYS


def upsample_flux3_prompt(clip, prompt_request, ref_image, max_length=3584):
    """用 FLUX3 官方 upsampler（9B W4A8 权重）把简短请求扩写成 FLUX3 的训练分布 caption。
    ref_image: 当前槽的参考图张量 [1,H,W,3]。失败由调用方捕获并回退到直接提示词。"""
    if clip is None or ref_image is None:
        raise RuntimeError("upsampler_clip / ref_image 为空")
    user = (
        "Reference images follow in order (the first image, the second image, ...).\n"
        f"User request: {(prompt_request or '').strip()}\nOutput the caption."
    )
    from comfy.text_encoders.token_stream import stream_generated_tokens  # noqa: F401  确认模块可用
    import comfy.model_state as _ms
    state = _ms.ModelState()
    try:
        import comfy.model_management as _mm
        _mm.register_ephemeral_model(state)
    except Exception:
        pass
    images = [ref_image[i:i + 1] for i in range(ref_image.shape[0])]
    tokens = clip.tokenize(
        user, image=None, images=images, skip_template=False, min_length=1, thinking=False,
        system_prompt=_upsampler_system_prompt(), is_continuation=False,
    )
    gen = clip.decode(clip.generate(
        tokens, do_sample=True, max_length=max_length, temperature=1.0, top_k=1, top_p=0.95,
        min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, seed=758781618552631,
        mtp=False, state=state,
    ))
    if isinstance(gen, tuple):
        gen = gen[0]
    gen = str(gen)
    if "</think>" in gen:
        gen = gen.split("</think>", 1)[1]
    gen = gen.strip()
    if not gen:
        raise RuntimeError("upsampler 返回空文本")
    return gen
