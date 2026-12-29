# -*- coding: utf-8 -*-
"""P1 可选高精度轮廓引擎（BiRefNet-Lite ONNX，纯 CPU 推理）。

- 仅由 card_composer 在用户选择「高精度轮廓」且槽位没有外部 MASK / RGBA 时懒加载。
- 默认「纯白快速」模式绝不会 import 本模块，更不会 import onnxruntime 或联网。
- 任何失败（缺 onnxruntime / 下载失败 / 模型损坏 / 推理异常）都由调用方捕获并回退纯白快速。
"""
import os
import time
import urllib.request

MODEL_DIR_NAME = "p1_ref2v"
MODEL_FILENAME = "birefnet_lite.onnx"
DOWNLOAD_URLS = (
    "https://hf-mirror.com/studioludens/birefnet-lite-512/resolve/main/onnx/model_fp16.onnx?download=true",
    "https://huggingface.co/studioludens/birefnet-lite-512/resolve/main/onnx/model_fp16.onnx?download=true",
)
_UPSTREAM_REL = "/studioludens/birefnet-lite-512/resolve/main/onnx/model_fp16.onnx?download=true"
SESSION_CACHE = {}
_LAST_FAILURE = {"ts": 0.0, "msg": ""}
_FAILURE_COOLDOWN = 120.0


def _models_dir():
    try:
        import folder_paths
        base = getattr(folder_paths, "models_dir", None)
        if base:
            return base
    except Exception:
        pass
    # P1_Ref2VAssets -> custom_nodes -> ComfyUI -> models
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))


def _model_matches(name):
    n = name.lower()
    return n.endswith(".onnx") and (
        "birefnet_lite" in n or "birefnet-lite" in n or "birefnetlite" in n
        or "bilite" in n
    )


def find_local_model():
    """优先 models/p1_ref2v/birefnet_lite.onnx；其次复用 RMBG/background_removal 下匹配的 ONNX。"""
    models = _models_dir()
    preferred = os.path.join(models, MODEL_DIR_NAME, MODEL_FILENAME)
    if os.path.isfile(preferred) and os.path.getsize(preferred) > 1_000_000:
        return preferred
    search_roots = [
        os.path.join(models, MODEL_DIR_NAME),
        os.path.join(models, "RMBG"),
        os.path.join(models, "rmbg"),
        os.path.join(models, "background_removal"),
    ]
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            for fn in filenames:
                if not _model_matches(fn):
                    continue
                p = os.path.join(dirpath, fn)
                try:
                    if os.path.isfile(p) and os.path.getsize(p) > 1_000_000:
                        return p
                except Exception:
                    continue
    # 最后再看同目录下是否有非标准命名的 birefnet*.onnx（仍然只接受 .onnx）
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            for fn in filenames:
                if fn.lower().endswith(".onnx") and "birefnet" in fn.lower():
                    p = os.path.join(dirpath, fn)
                    if os.path.isfile(p) and os.path.getsize(p) > 1_000_000:
                        return p
    return None


def _download_model(dest, timeout=60):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    urls = []
    ep = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if ep:
        urls.append(ep + _UPSTREAM_REL)
    for u in DOWNLOAD_URLS:
        if u not in urls:
            urls.append(u)
    last_err = None
    for url in urls:
        tmp = dest + ".tmp"
        try:
            print(f"[P1] 高精度轮廓: 正在下载 BiRefNet-Lite-512 ONNX（约 94MB 轻量模型）: {url}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "P1-Ref2VAssets/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            if os.path.getsize(tmp) < 1_000_000:
                raise RuntimeError("下载文件过小，疑似失败")
            os.replace(tmp, dest)
            print(f"[P1] 高精度轮廓: 模型已就绪 -> {dest}", flush=True)
            return dest
        except Exception as exc:
            last_err = exc
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except Exception:
                pass
    raise RuntimeError(
        f"BiRefNet-Lite ONNX 下载失败（{last_err}）。"
        f"可 pip install onnxruntime 后重试，或手动把 birefnet_lite.onnx 放到 {dest}"
    )


def ensure_model():
    path = find_local_model()
    if path:
        return path
    dest = os.path.join(_models_dir(), MODEL_DIR_NAME, MODEL_FILENAME)
    now = time.time()
    if _LAST_FAILURE["msg"] and (now - _LAST_FAILURE["ts"]) < _FAILURE_COOLDOWN:
        raise RuntimeError(_LAST_FAILURE["msg"])
    try:
        return _download_model(dest)
    except Exception as exc:
        _LAST_FAILURE["ts"] = now
        _LAST_FAILURE["msg"] = str(exc)
        raise


def _get_session(path):
    if path in SESSION_CACHE:
        return SESSION_CACHE[path]
    try:
        import onnxruntime as ort
    except Exception as exc:
        raise RuntimeError(
            "未安装 onnxruntime。请先在你使用的 Python 环境执行 `pip install onnxruntime`，"
            f"或把 birefnet_lite.onnx 手动放到 {os.path.join(_models_dir(), MODEL_DIR_NAME, MODEL_FILENAME)}"
            f"（原始错误: {exc}）"
        )
    try:
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise RuntimeError(
            f"BiRefNet-Lite ONNX 加载失败（模型可能损坏）: {exc}。"
            f"请删除损坏文件后重试，或手动放置模型到 {os.path.join(_models_dir(), MODEL_DIR_NAME, MODEL_FILENAME)}"
        )
    SESSION_CACHE[path] = sess
    return sess


def detect_alpha(pil_img):
    """返回与原图同尺寸的 float32 alpha [0,1]；任何失败抛 RuntimeError（由调用方回退）。"""
    import numpy as np
    from PIL import Image

    # 先检查 onnxruntime，避免未安装时还去下载模型
    try:
        import onnxruntime as _ort  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "未安装 onnxruntime。请先在你使用的 Python 环境执行 `pip install onnxruntime`，"
            f"或把 birefnet_lite.onnx 手动放到 {os.path.join(_models_dir(), MODEL_DIR_NAME, MODEL_FILENAME)}"
            f"（原始错误: {exc}）"
        )
    model_path = ensure_model()
    sess = _get_session(model_path)
    im = pil_img.convert("RGB")
    w, h = im.size
    if w < 8 or h < 8:
        raise RuntimeError("图像尺寸过小，无法进行轮廓检测")
    inp_meta = sess.get_inputs()[0]
    in_shape = list(inp_meta.shape) if inp_meta.shape is not None else []
    fixed_h = fixed_w = None
    if len(in_shape) == 4:
        if isinstance(in_shape[2], int) and in_shape[2] > 0:
            fixed_h = int(in_shape[2])
        if isinstance(in_shape[3], int) and in_shape[3] > 0:
            fixed_w = int(in_shape[3])
    if fixed_h and fixed_w:
        th, tw = fixed_h, fixed_w
    else:
        # dynamic 模型：保持比例，长边约 1024，宽/高取 64 倍数
        max_side = 1024.0
        scale = max_side / float(max(w, h))
        tw = max(64, int(round(w * scale / 64.0)) * 64)
        th = max(64, int(round(h * scale / 64.0)) * 64)
    im_in = im.resize((tw, th), Image.BILINEAR)
    arr = np.asarray(im_in, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    in_dtype = np.float16 if "float16" in str(getattr(inp_meta, "type", "")).lower() else np.float32
    inp = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=in_dtype)
    try:
        out = sess.run(None, {inp_meta.name: inp})[0]
    except Exception as exc:
        raise RuntimeError(f"BiRefNet-Lite CPU 推理失败: {exc}")
    out = np.asarray(out, dtype=np.float32).squeeze()
    if out.ndim != 2:
        raise RuntimeError(f"BiRefNet-Lite 输出形状异常: {out.shape}")
    alpha = 1.0 / (1.0 + np.exp(-np.clip(out, -40.0, 40.0)))
    if (tw, th) != (w, h):
        alpha_u8 = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        alpha = np.asarray(
            Image.fromarray(alpha_u8, mode="L").resize((w, h), Image.BILINEAR),
            dtype=np.float32,
        ) / 255.0
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)
