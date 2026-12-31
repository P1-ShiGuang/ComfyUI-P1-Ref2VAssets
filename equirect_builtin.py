# -*- coding: utf-8 -*-
"""P1 内置 360° equirectangular 接缝处理（纯 PyTorch，不依赖任何第三方插件）。

提供三类能力，接口与原第三方节点等价，但完全在 P1_Ref2VAssets 内部实现：
1. BuiltinPerStepRoll：采样阶段按 sigma 对 latent 做水平循环滚动（per-step roll）；
2. BuiltinCircularVAE：对 VAE decoder 卷积水平方向做 circular padding（可逆、就地）；
3. BuiltinH3VAEDecode：MiniMax H3 双旋转解码，接缝区余弦羽化融合。

许可证：MIT（与 P1_Ref2VAssets 相同）。本文件不 import 任何外部自定义节点。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_BUILD = "P1_Ref2VAssets.equirect_builtin v1.0.1"

# 标记属性：用于幂等 patch / unpatch
_CONV_STATE_ATTR = "_p1_circular_patch_state"

_FPAD_MODE = {
    "zeros": "constant",
    "constant": "constant",
    "reflect": "reflect",
    "replicate": "replicate",
    "circular": "circular",
}


def _log(msg):
    print(f"[P1_equirect_builtin] {msg}", flush=True)


# ===========================================================================
# 1) Per-step horizontal latent roll
# ===========================================================================
def _shift_for_sigma(sigma_val, width, seed, mode):
    """按 (sigma, seed) 计算单步水平位移（确定性；cond/uncond 同步）。"""
    if width <= 1:
        return 0
    if mode == "half_turn":
        return width // 2
    h = math.sin(float(sigma_val) * 12.9898 + (seed % 100000) * 0.6180339887) * 43758.5453
    frac = h - math.floor(h)
    return int(frac * width) % width


def _quantize_shift(shift, width, multiple):
    if width <= 1:
        return 0
    shift = int(shift) % width
    if multiple <= 1:
        return shift
    return int((round(shift / multiple) * multiple) % width)


def _shifts_for_sigma(sigma_val, width, seed, mode, multiple=1):
    """返回该 step 需要评估的位移列表（dual_average 为两个错位位移）。"""
    base_mode = "random_per_step" if mode == "dual_average" else mode
    raw_s = _shift_for_sigma(sigma_val, width, seed, base_mode)
    s = _quantize_shift(raw_s, width, multiple)
    if mode != "dual_average" or width <= 1:
        return [s]
    jitter_w = max(width // 4, 1)
    jitter = _shift_for_sigma(sigma_val, jitter_w, seed + 101, "random_per_step") - width // 8
    raw_s2 = (raw_s + width // 2 + jitter) % width
    s2 = _quantize_shift(raw_s2, width, multiple)
    if multiple > 1 and s2 == s:
        s2 = (s + multiple) % width
    return [s, s2]


def _run_percent(c, sigma_val):
    sched = (c or {}).get("transformer_options", {}).get("sample_sigmas", None)
    if sched is None or len(sched) < 2:
        return None
    sched = sched.detach().float().cpu()
    idx = int((sched - sigma_val).abs().argmin().item())
    return idx / (len(sched) - 1)


def _blend_last_dim(x, columns):
    """把张量最后一维的首尾 columns 列向两者均值羽化，减轻轻微接缝跳变。"""
    if columns <= 0:
        return x
    width = int(x.shape[-1])
    b = min(int(columns), width // 2)
    if b <= 0:
        return x
    out = x.clone()
    left = out[..., :1]
    right = out[..., -1:]
    target = 0.5 * (left + right)
    ramp = torch.linspace(1.0, 0.0, steps=b + 1, device=out.device, dtype=out.dtype)[:b]
    shape = [1] * (out.dim() - 1) + [b]
    w_l = ramp.view(*shape)
    w_r = ramp.flip(-1).view(*shape)
    out[..., :b] = out[..., :b] + (target - left) * w_l
    out[..., -b:] = out[..., -b:] + (target - right) * w_r
    return out


class BuiltinPerStepRoll:
    """内置等价于 per-step horizontal roll 的 MODEL 补丁（不依赖外部节点）。"""

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "enabled": ("BOOLEAN", {"default": True}),
                "mode": (
                    ["random_per_step", "dual_average", "half_turn"],
                    {"default": "random_per_step"},
                ),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
            },
            "optional": {
                "feather_columns": ("INT", {"default": 0, "min": 0, "max": 16}),
                "start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    def patch(self, model, enabled, mode, seed, feather_columns=0, start_percent=0.0):
        if not enabled:
            return (model,)
        if not hasattr(model, "clone") or not hasattr(model, "set_model_unet_function_wrapper"):
            # 离线占位模型 / 字符串桩：没有 ComfyUI ModelPatcher 接口时原样透传
            _log("PerStepRoll skipped: model 无 clone/set_model_unet_function_wrapper（离线占位模型）")
            return (model,)
        m = model.clone()
        if not hasattr(m, "set_model_unet_function_wrapper"):
            _log("PerStepRoll skipped: cloned model 无 set_model_unet_function_wrapper")
            return (m,)
        logged = {"done": False}

        def wrapper(apply_model, args):
            x = args.get("input", None)
            timestep = args.get("timestep", None)
            c = args.get("c", None) or {}
            if x is None or timestep is None or getattr(x, "ndim", 0) < 2:
                return apply_model(x, timestep, **c)
            width = int(x.shape[-1])
            if width <= 1:
                return apply_model(x, timestep, **c)
            if torch.is_tensor(timestep):
                sigma_val = float(timestep.detach().float().flatten()[0])
            else:
                sigma_val = float(timestep)
            if float(start_percent) > 0.0:
                pct = _run_percent(c, sigma_val)
                if pct is not None and pct < float(start_percent):
                    return apply_model(x, timestep, **c)
            shifts = _shifts_for_sigma(sigma_val, width, int(seed), str(mode))
            if not logged["done"]:
                _log(
                    f"PerStepRoll active (builtin): W={width}, mode={mode}, seed={seed}, "
                    f"feather={feather_columns}, start_percent={start_percent}"
                )
                logged["done"] = True
            mask = c.get("denoise_mask", None) if isinstance(c, dict) else None
            out_sum = None
            for shift in shifts:
                cs = c
                if shift != 0:
                    x_in = torch.roll(x, shifts=int(shift), dims=-1)
                    if isinstance(mask, torch.Tensor):
                        cs = dict(c)
                        cs["denoise_mask"] = torch.roll(mask, shifts=int(shift), dims=-1)
                else:
                    x_in = x
                out = apply_model(x_in, timestep, **cs)
                if int(feather_columns) > 0:
                    out = _blend_last_dim(out, int(feather_columns))
                if shift != 0:
                    out = torch.roll(out, shifts=-int(shift), dims=-1)
                out_sum = out if out_sum is None else out_sum + out
            if len(shifts) == 1:
                return out_sum
            return out_sum / float(len(shifts))

        m.set_model_unet_function_wrapper(wrapper)
        return (m,)


# ===========================================================================
# 2) Circular-W VAE decoder patch (Qwen 2.1 / Wan-style conv VAE)
# ===========================================================================
def _padding_tuple(module):
    raw = getattr(module, "padding", None)
    if raw is None or isinstance(raw, str):
        return None
    if isinstance(raw, int):
        return (raw, raw, raw) if isinstance(module, nn.Conv3d) else (raw, raw)
    try:
        vals = tuple(int(p) for p in raw)
    except Exception:
        return None
    if len(vals) == 1:
        return (vals[0], vals[0], vals[0]) if isinstance(module, nn.Conv3d) else (vals[0], vals[0])
    return vals


def _patch_conv_leaf(module):
    """给单个 Conv2d/Conv3d 加水平 circular padding（可逆）。返回是否新补丁。"""
    if not isinstance(module, (nn.Conv2d, nn.Conv3d)):
        return False
    if getattr(module, _CONV_STATE_ATTR, None) is not None:
        return False
    padding = _padding_tuple(module)
    if not padding:
        return False
    pw = padding[-1]
    if pw == 0:
        return False  # 1x1 conv 不需要横向补丁
    ph = padding[-2] if len(padding) >= 2 else 0
    pt = padding[-3] if len(padding) >= 3 else 0
    orig_mode = getattr(module, "padding_mode", "zeros")
    hmode = _FPAD_MODE.get(str(orig_mode), "constant")
    orig_forward = module.forward
    is_conv3d = isinstance(module, nn.Conv3d)

    def circular_forward(x, *args, **kwargs):
        if not torch.is_tensor(x):
            return orig_forward(x, *args, **kwargs)
        if is_conv3d and x.ndim == 5:
            # F.pad 顺序: (W_l, W_r, H_l, H_r, T_l, T_r)
            xp = F.pad(x, (pw, pw, 0, 0, 0, 0), mode="circular")
            if ph:
                xp = F.pad(xp, (0, 0, ph, ph, 0, 0), mode=hmode)
            if pt:
                xp = F.pad(xp, (0, 0, 0, 0, pt, pt), mode=hmode)
            return orig_forward(xp, *args, **kwargs)
        if (not is_conv3d) and x.ndim == 4:
            xp = F.pad(x, (pw, pw, 0, 0), mode="circular")
            if ph:
                xp = F.pad(xp, (0, 0, ph, ph), mode=hmode)
            return orig_forward(xp, *args, **kwargs)
        # 形状不符（如 4D 进 Conv3d）时直接走原路径，避免误处理
        return orig_forward(x, *args, **kwargs)

    state = {
        "padding": padding,
        "padding_mode": orig_mode,
        "forward": orig_forward,
    }
    module.padding = tuple(0 for _ in padding)
    module.padding_mode = "zeros"
    module.forward = circular_forward
    setattr(module, _CONV_STATE_ATTR, state)
    return True


def _unpatch_conv_leaf(module):
    state = getattr(module, _CONV_STATE_ATTR, None)
    if not state:
        return False
    module.padding = state["padding"]
    module.padding_mode = state["padding_mode"]
    if "forward" in module.__dict__:
        del module.__dict__["forward"]
    else:
        module.forward = state["forward"]
    try:
        delattr(module, _CONV_STATE_ATTR)
    except Exception:
        pass
    if hasattr(module, "_p1_origm"):
        try:
            delattr(module, "_p1_origm")
        except Exception:
            pass
    return True


def _in_vae_scope(name, encoder, decoder):
    if name == "encoder" or name.startswith("encoder."):
        return bool(encoder)
    if name == "decoder" or name.startswith("decoder."):
        return bool(decoder)
    return bool(encoder or decoder)


def _vae_root(vae):
    return getattr(vae, "first_stage_model", vae)


def patch_vae_circular(vae, encoder=False, decoder=True):
    """给已加载 VAE 的 Conv2d/Conv3d 增加水平 circular padding（可逆）。返回补丁数。"""
    root = _vae_root(vae)
    if not hasattr(root, "named_modules"):
        return 0
    count = 0
    for name, module in root.named_modules():
        if not _in_vae_scope(name, encoder, decoder):
            continue
        if _patch_conv_leaf(module):
            count += 1
    return count


def unpatch_vae_circular(vae):
    """撤销 patch_vae_circular 的全部修改；安全可重复调用。返回恢复数。"""
    root = _vae_root(vae)
    if not hasattr(root, "named_modules"):
        return 0
    restored = 0
    for _, module in root.named_modules():
        if _unpatch_conv_leaf(module):
            restored += 1
    return restored


class BuiltinCircularVAE:
    """内置等价于 circular-W VAE 补丁的可逆开关。"""

    RETURN_TYPES = ("VAE",)
    FUNCTION = "patch"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "patch_encoder": ("BOOLEAN", {"default": False}),
                "patch_decoder": ("BOOLEAN", {"default": True}),
                "enabled": ("BOOLEAN", {"default": True}),
            }
        }

    def patch(self, vae, patch_encoder=False, patch_decoder=True, enabled=True):
        if not enabled or (not patch_encoder and not patch_decoder):
            unpatch_vae_circular(vae)
            return (vae,)
        n = patch_vae_circular(vae, encoder=bool(patch_encoder), decoder=bool(patch_decoder))
        if n == 0:
            _log("CircularVAE patch: 未命中可补丁的 Conv 层（可能是 H3 tiled VAE 或 1x1 conv）")
        else:
            _log(f"CircularVAE active (builtin): patched {n} convs (encoder={patch_encoder}, decoder={patch_decoder})")
        return (vae,)


# ===========================================================================
# 3) MiniMax H3 dual-rotation VAE decode
# ===========================================================================
def _flatten_h3_output(images):
    if getattr(images, "ndim", 0) == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    return images


class BuiltinH3VAEDecode:
    """内置等价于 MiniMax H3 双旋转接缝 VAE 解码（0° 与 180° roll 融合）。"""

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "blend_columns": ("INT", {"default": 1, "min": 0, "max": 16}),
            }
        }

    def decode(self, samples, vae, blend_columns=1):
        s_tensor = samples["samples"] if isinstance(samples, dict) and "samples" in samples else samples
        if getattr(s_tensor, "is_nested", False):
            video = s_tensor.unbind()[0]
        else:
            video = s_tensor
        if getattr(video, "ndim", 0) != 5:
            return (_flatten_h3_output(vae.decode(video)),)
        if int(blend_columns) <= 0:
            return (_flatten_h3_output(vae.decode(video)),)

        first_stage = getattr(vae, "first_stage_model", vae)
        w_lat = int(video.shape[-1])
        patch_size = getattr(first_stage, "patch_size", (1, 2, 2))
        try:
            patch_w = int(patch_size[-1]) if patch_size is not None else 1
        except Exception:
            patch_w = 1
        patch_w = max(1, patch_w)
        shift_lat = _quantize_shift(w_lat // 2, w_lat, patch_w)

        stock = vae.decode(video)
        rolled = vae.decode(torch.roll(video, shifts=shift_lat, dims=-1))
        w_img = int(stock.shape[-2])
        pixel_shift = int(round(shift_lat * w_img / float(max(1, w_lat))))
        unrolled = torch.roll(rolled, shifts=-pixel_shift, dims=-2)

        band = int(round(int(blend_columns) * w_img / float(max(1, w_lat))))
        band = max(1, min(band, max(1, w_img // 2)))
        w_vec = torch.zeros(w_img, device=stock.device, dtype=stock.dtype)
        for x in range(band):
            if band <= 1:
                val = 0.5
            else:
                val = 0.5 * (1.0 + math.cos(math.pi * x / float(band - 1)))
            w_vec[x] = val
            w_vec[w_img - 1 - x] = val
        view_shape = [1] * stock.ndim
        view_shape[-2] = w_img
        w_tensor = w_vec.view(*view_shape)
        composite = stock * (1.0 - w_tensor) + unrolled * w_tensor
        _log(f"H3VAEDecode active (builtin): dual-rotation decode blend_columns={blend_columns}, band={band}px")
        return (_flatten_h3_output(composite),)


__all__ = [
    "BuiltinPerStepRoll",
    "BuiltinCircularVAE",
    "BuiltinH3VAEDecode",
    "patch_model_per_step_roll",
    "patch_vae_circular",
    "unpatch_vae_circular",
    "decode_h3_panorama",
]


def patch_model_per_step_roll(model, enabled=True, mode="random_per_step", seed=0,
                              feather_columns=0, start_percent=0.0):
    return BuiltinPerStepRoll().patch(
        model=model, enabled=enabled, mode=mode, seed=seed,
        feather_columns=feather_columns, start_percent=start_percent,
    )


def decode_h3_panorama(vae, samples, blend_columns=1):
    return BuiltinH3VAEDecode().decode(samples=samples, vae=vae, blend_columns=blend_columns)[0]