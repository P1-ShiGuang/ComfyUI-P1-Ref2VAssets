import json
import os

import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
import torch

try:
    from .scene_common import _safe_name
except ImportError:  # 离线脚本按文件加载
    from scene_common import _safe_name


LAYOUT_OPTIONS = [
    "1_横版无头主力卡 (左大脸+右三无头全身)",
    "2_竖版上4下6四格卡 (正侧双脸+前无头后带头)",
    "3_竖版经典无头卡 (上大脸+下三无头全身)",
    "4_双大脸+三视图电影卡 (正+90°侧脸+三全身)",
    "5_半身对话卡 (正脸+90°侧脸+背面半身+全身正面)",
    "6_角色表情设定卡 (5情绪特写横版拼图)",
    "7_道具四视图卡 (正面3/4+正侧+后3/4+正前)",
]
# 版式选择：第一项「自动（跟随总控）」由总控 asset_mode 决定：
#   character_pack → 版式1（横版无头主力卡；仍可在 #6 手选 1–5 改）
#   expression_pack → 只能版式6   prop_pack → 只能版式7
AUTO_LAYOUT = "自动（跟随总控）"
LAYOUT_CHOICES = [AUTO_LAYOUT] + LAYOUT_OPTIONS

CANVAS_BG = {
    "纯白无缝 (商业设定图推荐)": (255, 255, 255),
}

# 无头格留出的“头高”比例（≈1/7.5）：无头和带头混排时，无头格框高 ×(1-HEAD_FRAC)，
# 这样两种格子的“颈以下身体”才是同一尺度（否则无头格被放大 ~15%）。
HEAD_FRAC = 0.13

# 严格 16:9 / 9:16 画布尺寸（真 1K / 2K / 4K 三挡）；旧工作流无此参数时自动跟随 manifest。
CARD_RES_AUTO = "自动（跟随上游）"
CARD_RES_OPTIONS = [CARD_RES_AUTO, "1K (省显存/快速)", "2K (推荐默认)", "4K (真4K超清)"]
CARD_DIMS_16_9 = {"1K": (1280, 720), "2K": (2048, 1152), "4K": (3840, 2160)}
CARD_DIMS_9_16 = {"1K": (720, 1280), "2K": (1152, 2048), "4K": (2160, 3840)}


def _resolve_card_tier(output_resolution, manifest_json):
    """卡片分辨率档：显式 1K/2K/4K 优先，其次读 manifest.output_resolution，读不到回退 2K。"""
    s = str(output_resolution or "").strip()
    for key in ("1K", "2K", "4K"):
        if s.startswith(key):
            return key
    data = manifest_json
    if isinstance(manifest_json, str) and manifest_json.strip():
        try:
            data = json.loads(manifest_json)
        except Exception:
            data = None
    if isinstance(data, dict):
        m = str(data.get("output_resolution") or "").strip()
        for key in ("1K", "2K", "4K"):
            if m.startswith(key):
                return key
    return "2K"


def _tensor_to_pil(img_tensor):
    arr = img_tensor[0].detach().cpu().numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def _pil_to_tensor(pil_img):
    arr = np.array(pil_img.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _sample_corner_bg(arr):
    """背景色采样：只用上边两个角（胸像/半身图的下角常被肩膀/外套污染）。"""
    h, w, _ = arr.shape
    patch = max(8, min(h, w) // 18)
    samples = np.concatenate(
        [
            arr[:patch, :patch].reshape(-1, 3),
            arr[:patch, -patch:].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(samples, axis=0)


def _estimate_bg_rows(arr, tolerance=26.0):
    """逐行估计棚拍背景色（抗上下渐变 + 抗侧边阴影/肩膀污染）。

    用左右两条窄边带的逐行中位数，选更接近上一行背景的一侧（避免一侧阴影/手臂）；
    两行间变化超过收紧后的 step_tol、或相对顶角 seed 总漂移 >22、或中性灰白底上
    扫到带色相的浅色衣服时，拒绝更新，沿用上一行背景；最后 3 行中值平滑。
    返回 (row_bg[h,3], seed_bg[3])。
    """
    h, w, _ = arr.shape
    seed = _sample_corner_bg(arr).astype(np.float32)
    strip = max(4, min(24, w // 64))
    left = arr[:, :strip, :].astype(np.float32)
    right = arr[:, -strip:, :].astype(np.float32)
    rows = np.empty((h, 3), dtype=np.float32)
    prev = seed.copy()
    step_tol = min(14.0, max(6.0, float(tolerance) * 0.45))
    seed_neutral = float(seed.max() - seed.min()) <= 15.0
    for y in range(h):
        lmed = np.median(left[y], axis=0)
        rmed = np.median(right[y], axis=0)
        dl = float(np.linalg.norm(lmed - prev))
        dr = float(np.linalg.norm(rmed - prev))
        cand, d = (lmed, dl) if dl <= dr else (rmed, dr)
        cand_ok = d <= step_tol and float(np.linalg.norm(cand - seed)) <= 22.0
        if cand_ok and seed_neutral and float(cand.max() - cand.min()) > 18.0:
            cand_ok = False
        if cand_ok:
            prev = cand
        rows[y] = prev
    if h >= 3:
        ext = np.pad(rows, ((1, 1), (0, 0)), mode="edge")
        rows = np.median(np.stack([ext[:-2], ext[1:-1], ext[2:]], axis=0), axis=0)
    return rows, seed


def _outer_bg_mask(bg_cand):
    """只保留与顶边/左边/右边连通的候选背景（不种底边：胸像底边是衣服）。"""
    h, w = bg_cand.shape
    if not bg_cand.any():
        return np.zeros_like(bg_cand, dtype=bool)
    try:
        from scipy import ndimage as _ndi
        lab, n = _ndi.label(bg_cand)
        if n:
            edge_ids = np.unique(np.concatenate([
                lab[0, :].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel()
            ]))
            edge_ids = edge_ids[edge_ids > 0]
            if edge_ids.size:
                return np.isin(lab, edge_ids)
            return np.zeros_like(bg_cand, dtype=bool)
    except Exception:
        pass
    try:
        import cv2
        n, lab = cv2.connectedComponents(bg_cand.astype(np.uint8), connectivity=4)
        if n > 1:
            edge_ids = np.unique(np.concatenate([
                lab[0, :].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel()
            ]))
            edge_ids = edge_ids[edge_ids > 0]
            if edge_ids.size:
                return np.isin(lab, edge_ids)
        return np.zeros_like(bg_cand, dtype=bool)
    except Exception:
        pass
    # 纯 numpy/Python 4 邻域从顶/左/右边种子扩散（离线/无 scipy/cv2 兜底）
    from collections import deque
    out = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in np.where(bg_cand[0, :])[0]:
        q.append((0, int(x)))
    for y in np.where(bg_cand[:, 0])[0]:
        q.append((int(y), 0))
    for y in np.where(bg_cand[:, -1])[0]:
        q.append((int(y), w - 1))
    while q:
        y, x = q.popleft()
        if out[y, x] or not bg_cand[y, x]:
            continue
        out[y, x] = True
        if y > 0 and bg_cand[y - 1, x] and not out[y - 1, x]:
            q.append((y - 1, x))
        if y + 1 < h and bg_cand[y + 1, x] and not out[y + 1, x]:
            q.append((y + 1, x))
        if x > 0 and bg_cand[y, x - 1] and not out[y, x - 1]:
            q.append((y, x - 1))
        if x + 1 < w and bg_cand[y, x + 1] and not out[y, x + 1]:
            q.append((y, x + 1))
    return out


def _flatten_bg_to_canvas(pil_img, target_bg, tolerance=26):
    arr = np.array(pil_img.convert("RGB"), dtype=np.float32)
    row_bg, _ = _estimate_bg_rows(arr, tolerance)
    dist = np.linalg.norm(arr - row_bg[:, None, :], axis=2)

    low = max(4.0, float(tolerance) * 0.55)
    high = max(low + 6.0, float(tolerance) * 1.35)
    alpha = np.clip((dist - low) / (high - low), 0.0, 1.0)[..., None]

    # 只压平与顶/左/右边连通的外部背景；人物内部（哪怕纯白/浅黄衣服）强制 100% 保留原图
    bg_cand = dist <= high
    outer_bg = _outer_bg_mask(bg_cand)
    alpha = np.where(outer_bg[..., None], alpha, 1.0)

    fg_mask = dist > (high * 0.9)
    dst_bg = np.array(target_bg, dtype=np.float32)[None, None, :]
    blended = arr * alpha + dst_bg * (1.0 - alpha)
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8)), fg_mask


def _mask_quality(mask):
    """掩码质量闸：覆盖比例合理、边缘是背景、不是整幅全前景。

    全身图顶天立地（bh≈1）是正常的，不再因 bh>0.97 判死；只有「高度和宽度都
    几乎占满画幅」才判为整幅掩码失败（胸像/特写通常落这一类，会走兜底整幅排版）。
    """
    h, w = mask.shape
    ys, xs = np.where(mask)
    if ys.size < max(100, int(0.01 * mask.size)):
        return False
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    bh = (y1 - y0 + 1) / float(h)
    bw = (x1 - x0 + 1) / float(w)
    cover = float(mask.mean())
    side = max(2, min(h, w) // 50)
    edge = np.concatenate([
        mask[:side, :].ravel(),     # 顶边
        mask[:, :side].ravel(),     # 左边
        mask[:, -side:].ravel(),    # 右边（底边不算：胸像/半身本来会顶到画幅底）
    ])
    edge_fg = float(edge.mean()) if edge.size else 1.0
    whole_frame = bh > 0.97 and bw > 0.90 and cover > 0.65
    return (0.015 <= cover <= 0.75) and (not whole_frame) and edge_fg < 0.06


def _mask_suspect(mask):
    """高调白底渐变/地面阴影掩码：前景 bbox 横跨几乎整幅 → 背景或阴影被误判成主体。

    除了左右边缘本身是前景（掩码贴满画幅），还要抓「主体居中但零散阴影像素把 bbox
    拉到整幅宽」的情况：此时边缘均值可能很低（<0.02），但 side 等窄轮廓全身图会被
    contain 按整幅宽缩放，人物瞬间缩成一半。只要 bbox 宽 > 0.90W 就触发更高容差重试；
    如果高容差仍不合格，调用方保留原掩码，不会破坏宽幅主体/胸像的旧行为。
    """
    h, w = mask.shape
    ys, xs = np.where(mask)
    if ys.size == 0:
        return True
    bw = (int(xs.max()) - int(xs.min()) + 1) / float(w)
    return bw > 0.90


def _mask_to_alpha(mask, w, h):
    """外部 MASK（torch 张量，兼容 (B,H,W) / (H,W)）→ float32 alpha (h,w)，clamp 0..1；
    尺寸与图不一致时用双线性缩放到 (w,h)。不可用返回 None。"""
    m = mask
    if hasattr(m, "detach"):
        m = m.detach().cpu().numpy()
    m = np.asarray(m, dtype=np.float32)
    if m.ndim == 3:
        m = m[0]
    if m.ndim != 2 or m.size == 0:
        return None
    m = np.clip(m, 0.0, 1.0)
    if m.shape != (h, w):
        m = np.array(Image.fromarray(m, mode="F").resize((w, h), Image.BILINEAR), dtype=np.float32)
    return np.clip(m, 0.0, 1.0)


def _detect_neck_frac(mask, y0, y1):
    """在主体 bbox 顶部 8%~26% 高度里逐行量前景宽度，返回**最终裁切比例**（相对 bbox 高度）：
    ① 正常：找“头宽→颈收窄→肩骤宽”的谷底（颈最窄点），切在谷底下方约 1.5% 身高；
    ② 长发盖平颈部（无谷底）：退回“肩线起跳点”（窗口 15% 分位≈颈宽，宽度首次 > 颈宽×1.12 的行），
       切在该行下方约 0.5% 身高（肩线以上=头颈，保住肩膀不被削；领口上方会留一截脖颈断面）；
    ③ 两种都找不到 → None（调用方退回固定比例）。"""
    bh = int(y1 - y0)
    if bh < 60:
        return None
    lo = y0 + int(0.08 * bh)
    hi = y0 + int(0.26 * bh)
    if hi <= lo + 6:
        return None
    widths = np.zeros(hi - lo + 1, dtype=np.float32)
    for i, yy in enumerate(range(lo, hi + 1)):
        xs = np.where(mask[yy])[0]
        if xs.size:
            widths[i] = float(xs.max() - xs.min() + 1)
    if (widths <= 0).mean() > 0.2:
        return None
    k = max(3, int(0.012 * bh))
    if k % 2 == 0:
        k += 1
    sm = np.convolve(widths, np.ones(k) / k, mode="same")
    pad = k // 2
    if len(sm) <= 2 * pad + 2:
        return None
    core = sm[pad:len(sm) - pad]
    imin = int(np.argmin(core)) + pad
    wmin = float(sm[imin])
    cut = None
    if wmin > 0:
        head_max = float(sm[: max(1, imin + 1)].max())
        after_end = min(len(sm), imin + max(2, int(0.10 * bh)) + 1)
        shoulder = float(sm[imin:after_end].max())
        if head_max >= wmin * 1.06 and shoulder >= wmin * 1.15:
            cut = (lo - y0 + imin) / float(bh) + 0.015   # 颈部最窄点下方 1.5% 身高

    if cut is None:
        # 长发盖平颈部（没有谷底）→ 在“肩线起跳点”（宽度首次 > 颈宽×1.12 的行）下方 0.5% 身高处切：
        # 肩线以上都是头/颈，切在这里肩膀完整不被削；代价是领口上方会留一截脖颈断面（无头人台式）。
        win = sm[pad:len(sm) - pad]
        if win.size >= 4:
            w_head_base = float(np.percentile(win, 15))
            if w_head_base > 0:
                target = w_head_base * 1.12
                for i in range(pad, len(sm) - pad):
                    if sm[i] >= target:
                        cut = (lo - y0 + i) / float(bh) + 0.005
                        break
    if cut is None:
        return None
    # 最低 0.16：大脸/幼态比例或高调白底掩码下，颈部检测偶尔落到下巴/后脑勺，留头残片；
    # 旧图检测值约 0.17–0.19 不受影响。
    return max(0.16, min(0.30, cut))


def _gradient_x_bounds(pil_img, pad_x=0.06):
    """mask_ok=False 时的保守兜底：用灰度水平梯度能量投影裁掉左右大面积空白。

    只认显著高于边缘基线的梯度峰；核心宽度太窄/太宽（>0.85W）都退回整幅，避免误切。
    返回 (x0, x1, used)。
    """
    arr = np.asarray(pil_img.convert("L"), dtype=np.float32)
    h, w = arr.shape
    if w < 32 or h < 32:
        return 0, w, False
    g = np.abs(np.diff(arr, axis=1)).mean(axis=0)  # len w-1，每个列间边界的平均梯度
    edge = max(3, int(0.06 * w))
    base = float(np.median(np.concatenate([g[:edge], g[-edge:]])))
    peak = float(np.percentile(g, 99))
    if peak - base < 1.2:
        return 0, w, False
    thr = base + max(1.0, (peak - base) * 0.22)
    cols = np.where(g >= thr)[0]
    if cols.size < 2:
        return 0, w, False
    gap_tol = max(16, int(round(0.06 * w)))
    runs = []
    start = prev = int(cols[0])
    for cv in cols[1:]:
        cv = int(cv)
        if cv - prev <= gap_tol:
            prev = cv
        else:
            runs.append((start, prev))
            start = prev = cv
    runs.append((start, prev))
    r0, r1 = max(runs, key=lambda r: float(np.sum(g[r[0]:r[1] + 1])))
    x0, x1 = int(r0), int(r1) + 1
    core = x1 - x0
    if core < max(16, int(0.08 * w)) or core > int(0.85 * w):
        return 0, w, False
    px = int(round(core * pad_x))
    return max(0, x0 - px), min(w, x1 + px), True


def _crop_to_subject(
    pil_img, fg_mask, headless_ratio=0.0, neck_offset=0.0, mask_ok=True,
    pad_x=0.06, pad_top=0.02, pad_bot=0.02,
    use_grad_fallback=False, info=None,
):
    w, h = pil_img.size
    if not mask_ok:
        if use_grad_fallback:
            gx0, gx1, used = _gradient_x_bounds(pil_img, pad_x)
        else:
            gx0, gx1, used = 0, w, False
        if used:
            crop = pil_img.crop((gx0, 0, gx1, h))
            if info is not None:
                info["fallback"] = "gradient"
        else:
            # 掩码不可信且梯度兜底也不可靠：整幅，按固定比例裁顶
            crop = pil_img
            if info is not None:
                info["fallback"] = "mask_low_quality"
        if headless_ratio > 0.0:
            frac = max(0.02, min(0.32, headless_ratio + neck_offset))
            cut_y = int(crop.size[1] * frac)
            crop = crop.crop((0, cut_y, crop.size[0], crop.size[1]))
        return crop

    ys, xs = np.where(fg_mask)
    if len(ys) < 100 or len(xs) < 100:
        return pil_img
    # 抗噪水平投影：先按列统计前景像素数，只保留 >=1.5% 画高的列，
    # 取主连续区间（含最多前景像素）作为左右边界；过滤孤立噪点/淡阴影拉宽 bbox。
    col_counts = fg_mask.sum(axis=0)
    min_col = max(3, int(round(0.015 * h)))
    valid_cols = np.where(col_counts >= min_col)[0]
    y0, y1 = int(ys.min()), int(ys.max())
    if valid_cols.size >= 2:
        gap_tol = max(16, int(round(0.06 * w)))
        runs = []
        start = prev_x = int(valid_cols[0])
        for xv in valid_cols[1:]:
            xv = int(xv)
            if xv - prev_x <= gap_tol:
                prev_x = xv
            else:
                runs.append((start, prev_x))
                start = prev_x = xv
        runs.append((start, prev_x))
        x0, x1 = max(runs, key=lambda r: int(col_counts[r[0]:r[1] + 1].sum()))
        sub = fg_mask[:, x0:x1 + 1]
        ys_sub = np.where(sub.any(axis=1))[0]
        if ys_sub.size >= 100:
            y0, y1 = int(ys_sub.min()), int(ys_sub.max())
    else:
        x0, x1 = int(xs.min()), int(xs.max())
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    px = int(bw * pad_x)
    pt = int(bh * pad_top)
    pb = int(bh * pad_bot)
    crop = pil_img.crop((max(0, x0 - px), max(0, y0 - pt), min(w, x1 + px), min(h, y1 + pb)))

    if headless_ratio > 0.0:
        cw, ch = crop.size
        neck = _detect_neck_frac(fg_mask[:, x0:x1 + 1], y0, y1)
        if neck is None:
            frac = headless_ratio        # 颈部/肩线都找不到 → 退回固定比例
        else:
            frac = neck                  # _detect_neck_frac 返回的就是最终裁切比例
        frac = max(0.02, min(0.32, frac + neck_offset))
        # bbox 比例 → crop 比例（crop 顶在 bbox 上方 pad_top、底在下方 pad_bot）
        crop_frac = (frac + pad_top) / (1.0 + pad_top + pad_bot)
        cut_y = int(round(ch * min(0.32, max(0.0, crop_frac))))
        crop = crop.crop((0, cut_y, cw, ch))
    return crop


def _bust_from_fullbody(pil_img, fg_mask, neck_offset=0.0, mask_ok=True):
    """从全身图顶部自动裁出“半身特写”（胸像，零额外生图）；版式5 中下格用背面全身图裁。
    mask_ok=False（灰底/浅灰底导致掩码不可信）时不看掩码，直接安全裁顶部 45%。"""
    w, h = pil_img.size
    if not mask_ok:
        return pil_img.crop((0, 0, w, max(16, int(h * 0.45))))
    ys, xs = np.where(fg_mask)
    if len(ys) < 100 or len(xs) < 100:
        return pil_img
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bh = max(1, y1 - y0)
    bw = max(1, x1 - x0)
    neck = _detect_neck_frac(fg_mask, y0, y1)
    if neck is None:
        neck = 0.16
    bottom = int(min(h, y0 + (neck + 0.19 + neck_offset) * bh))   # 颈切点之下约 19% 身高 = 胸/上腹截断
    px = int(bw * 0.10)
    pt = int(bh * 0.01)
    return pil_img.crop((max(0, x0 - px), max(0, y0 - pt), min(w, x1 + px), bottom))


def _paste_aligned(canvas, img, box_x, box_y, box_w, box_h, bg_color, anchor="bottom", mode="contain"):
    if mode == "fit":
        fitted = ImageOps.fit(
            img, (max(16, box_w), max(16, box_h)), method=Image.LANCZOS, centering=(0.5, 0.25)
        )
        canvas.paste(fitted, (box_x, box_y))
        return
    if mode == "fit_top":
        # 满宽/满格裁切、顶对齐（保头顶、往下裁）——版式3 上大脸对标样张 0.788W 胸像用
        fitted = ImageOps.fit(
            img, (max(16, box_w), max(16, box_h)), method=Image.LANCZOS, centering=(0.5, 0.0)
        )
        canvas.paste(fitted, (box_x, box_y))
        return
    if mode == "natural":
        # 已按统一尺度缩放好的图，居中摆放不再缩放（版式7 道具四视图用）
        canvas.paste(img, (box_x + (box_w - img.size[0]) // 2, box_y + (box_h - img.size[1]) // 2))
        return
    if mode == "fixed_bottom":
        # 已按统一高度缩放好的三视图：水平居中、底部对齐，不再二次 contain 缩放
        canvas.paste(img, (box_x + (box_w - img.size[0]) // 2, box_y + box_h - img.size[1]))
        return
    fitted = ImageOps.contain(img, (max(16, box_w), max(16, box_h)), method=Image.LANCZOS)
    fw, fh = fitted.size
    dx = box_x + (box_w - fw) // 2
    if anchor == "bottom":
        dy = box_y + (box_h - fh)
    elif anchor == "top":
        dy = box_y
    else:
        dy = box_y + (box_h - fh) // 2
    canvas.paste(fitted, (dx, dy))


def _equalize_heights(imgs, box_w, box_h):
    """把同一排的三视图统一缩放到相同高度（各自保持宽高比、宽度不超 col_w）。

    先取三张图在 col_w × box_h 内能共同达到的最大高度 target_h =
    min(box_h, col_w * h_i / w_i)，再全部缩到 target_h；即使某张源图裁剪/宽高比异常，
    三张也不会再出现「一边大、中间小」。
    """
    box_w = max(16, int(box_w))
    box_h = max(16, int(box_h))
    if not imgs:
        return []
    target_h = min(box_h, min(max(16, int(box_w * im.size[1] / max(1, im.size[0]))) for im in imgs))
    target_h = max(16, int(target_h))
    out = []
    for im in imgs:
        w, h = im.size
        nw = max(16, min(box_w, int(round(w * target_h / float(max(1, h))))))
        out.append(im if (nw, target_h) == (w, h) else im.resize((nw, target_h), Image.LANCZOS))
    return out


def _pack_equalized_row(imgs, row_x, row_y, row_w, max_h, min_gap=16, valign="center"):
    """Flex 动态列宽：三图统一等高、按宽高比分配列宽，不裁切衣物。

    返回 (placed, actual_h)；placed 为 [(resized_img, x, y, w, h), ...]。
    - usable_w = row_w - min_gap*(n-1)，target_h = min(max_h, usable_w/sum_r)
    - 剩余水平空白按 (n-1) 个相邻间距均匀分配，保证相邻间距 >= min_gap、零重叠
    - valign="bottom" 贴底（版式3接缝用）；"center" 时若 target_h < max_h 则垂直居中
    """
    imgs = [im for im in imgs if im is not None]
    if not imgs:
        return [], 0
    n = len(imgs)
    row_x = int(round(row_x))
    row_y = int(round(row_y))
    row_w = max(48, int(round(row_w)))
    max_h = max(16, int(round(max_h)))
    min_gap = max(0, int(round(min_gap)))
    ratios = [im.size[0] / float(max(1, im.size[1])) for im in imgs]
    sum_r = float(sum(ratios))
    usable_w = max(48, row_w - min_gap * max(0, n - 1))
    target_h = max(16, min(max_h, int(usable_w / max(1e-6, sum_r))))

    def _widths(h):
        return [max(1, int(round(im.size[0] * h / float(max(1, im.size[1]))))) for im in imgs]

    nw = _widths(target_h)
    guard = 0
    while target_h > 16 and sum(nw) > usable_w and guard < 400:
        target_h -= 1
        nw = _widths(target_h)
        guard += 1
    resized = [
        im if (im.size == (wv, target_h)) else im.resize((wv, target_h), Image.LANCZOS)
        for im, wv in zip(imgs, nw)
    ]
    total_w = sum(nw)
    # 剩余水平空白：左右各留 20% 余量作外边距，其余按 (n-1) 个相邻间距均匀分配；
    # 宽衣 slack≈0 时 outer≈0 不浪费高度，窄衣时左右留白自然、不再紧贴左脸和右边框。
    slack = max(0.0, float(row_w - total_w - min_gap * max(0, n - 1)))
    outer = slack * 0.20 if n > 1 else 0.0
    inner = 0.0
    if n > 1:
        inner = float(min_gap) + (slack - 2.0 * outer) / float(n - 1)
    if valign == "bottom":
        py = row_y + (max_h - target_h)
    elif valign == "center":
        py = row_y + (max_h - target_h) // 2
    else:
        py = row_y
    placed = []
    if n == 1:
        for im, wv in zip(resized, nw):
            px = row_x + (row_w - wv) // 2
            px = max(row_x, min(px, row_x + row_w - wv))
            placed.append((im, px, py, wv, target_h))
        return placed, target_h
    x = float(row_x) + outer
    for i, (im, wv) in enumerate(zip(resized, nw)):
        if i > 0:
            x += inner
        px = int(round(x))
        px = max(row_x, min(px, row_x + row_w - wv))
        placed.append((im, px, py, wv, target_h))
        x += wv
    return placed, target_h


class P1_CharacterCardComposer:
    @classmethod
    def VALIDATE_INPUTS(cls, canvas_bg=None, subject_detect=None):
        # 兼容旧工作流 JSON 里已移除的 canvas_bg 选项（如 "自动（跟随上游）"/灰底值）：
        # 只对 canvas_bg 放行，其余输入仍走 ComfyUI 默认严格校验；compose 内统一回退纯白。
        # subject_detect 为新增可选下拉，旧 JSON 不携带也放行；未知值由 compose 回退纯白快速。
        return True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "face_closeup": ("IMAGE",),
                "fullbody_front": ("IMAGE",),
                "fullbody_side": ("IMAGE",),
                "fullbody_back": ("IMAGE",),
                "face_3q": ("IMAGE",),
                "layout": (LAYOUT_CHOICES, {"default": AUTO_LAYOUT}),
                "canvas_bg": (list(CANVAS_BG.keys()), {"default": "纯白无缝 (商业设定图推荐)"}),
                "flatten_bg": ("BOOLEAN", {"default": True}),
                "bg_tolerance": ("INT", {"default": 28, "min": 8, "max": 80}),
                "headless_crop_ratio": ("FLOAT", {"default": 0.14, "min": 0.0, "max": 0.30, "step": 0.01}),
                "neck_offset": ("FLOAT", {"default": 0.0, "min": -0.06, "max": 0.06, "step": 0.005}),
                "add_subtle_labels": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "asset_mode": ("STRING", {"default": ""}),
                "mask_face": ("MASK",),
                "mask_front": ("MASK",),
                "mask_side": ("MASK",),
                "mask_back": ("MASK",),
                "mask_3q": ("MASK",),
                "save_to_output": ("BOOLEAN", {"default": True}),
                "manifest_json": ("STRING", {"forceInput": True}),
                "output_resolution": (
                    CARD_RES_OPTIONS,
                    {"default": CARD_RES_AUTO},
                ),
                "subject_detect": (
                    ["纯白快速 (零依赖默认)", "高精度轮廓 (BiRefNet-Lite · 专治白衣/阴影)"],
                    {"default": "纯白快速 (零依赖默认)"},
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("character_card", "layout_notes")
    FUNCTION = "compose"
    CATEGORY = "P1_时光"

    def _draw_label(self, canvas, text, x, y, bg, font_size):
        lum = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
        color = (70, 70, 70) if lum > 150 else (230, 230, 230)
        try:
            font = ImageFont.load_default(size=font_size)
        except Exception:
            font = ImageFont.load_default()
        ImageDraw.Draw(canvas).text((x + 12, y + 10), text, fill=color, font=font)

    def _prepare_sources(self, images, bg, flatten_bg, bg_tol, ext_masks=None, retry_keys=None, asset_mode="", subject_detect="纯白快速 (零依赖默认)"):
        """5 张图各做 1 次压平/掩码预处理（旧版每张重复 2~3 次），并带掩码质量闸。
        返回 key -> (flat_pil, mask, mask_ok, bad_bg)。
        bad_bg=True 表示背景与画布色差 >55 或掩码质量不足 → 已跳过强行换底以防染坏浅色衣物。
        原始底色本来就≈画布色（差 <=48）时照常做轻量压平，不会误报。
        ext_masks：{key: MASK 张量}，接了外部抠图（如 RMBG）时优先用外部 alpha 合成（解锁灰底无缝）。
        retry_keys：仅这些槽位允许走高容差(1.25/1.6/2.0×)重试；None=全部（旧直接调用兼容）。
        subject_detect：默认「纯白快速」零依赖；仅选「高精度轮廓」且无外部 mask/RGBA 时才懒加载 BiRefNet-Lite。"""
        out = {}
        ext_masks = ext_masks or {}
        use_high_precision = str(subject_detect or "").startswith("高精度轮廓")
        matte_warned = False
        if retry_keys is None:
            _am = (asset_mode or "").strip()
            if _am == "expression_pack":
                retry_keys = set()
            elif _am == "prop_pack":
                retry_keys = set(images.keys())
            elif _am in ("character_pack", "creature_pack"):
                retry_keys = {"front", "side", "back"}
            else:
                retry_keys = set(images.keys())
        else:
            retry_keys = set(retry_keys)
        for key, tensor in images.items():
            em = ext_masks.get(key)
            rgba_alpha = None
            rgb_tensor = tensor
            # 原生 RGBA（4 通道）且没有外部 MASK：隐式提取第 4 通道作为 alpha
            if em is None:
                try:
                    dim = getattr(tensor, "dim", lambda: 0)()
                    if dim >= 3 and int(tensor.shape[-1]) == 4:
                        t4 = tensor.unsqueeze(0) if dim == 3 else tensor
                        rgba_alpha = t4[0, :, :, 3].detach().cpu().numpy().astype(np.float32)
                        if rgba_alpha.size and float(rgba_alpha.max()) > 1.0:
                            rgba_alpha = rgba_alpha / 255.0
                        rgba_alpha = np.clip(rgba_alpha, 0.0, 1.0)
                        rgb_tensor = t4[..., :3]
                except Exception:
                    rgba_alpha = None
                    rgb_tensor = tensor
            pil = _tensor_to_pil(rgb_tensor)
            arr = np.array(pil, dtype=np.float32)
            w_px, h_px = pil.size
            alpha = None
            if em is not None:
                alpha = _mask_to_alpha(em, w_px, h_px)
            elif rgba_alpha is not None:
                if rgba_alpha.shape != (h_px, w_px):
                    a8 = np.clip(rgba_alpha * 255.0, 0, 255).astype(np.uint8)
                    al = Image.fromarray(a8, mode="L").resize((w_px, h_px), Image.BILINEAR)
                    alpha = np.asarray(al, dtype=np.float32) / 255.0
                else:
                    alpha = rgba_alpha
            elif use_high_precision:
                try:
                    try:
                        from . import matte_helper
                    except Exception:
                        import matte_helper
                    alpha = matte_helper.detect_alpha(pil)
                except Exception as exc:
                    if not matte_warned:
                        print(
                            "[P1_CharacterCardComposer] 高精度轮廓不可用，已自动回退「纯白快速」模式："
                            f"{exc}（可在当前 Python 执行 pip install onnxruntime；"
                            "或手动放模型到 ComfyUI/models/p1_ref2v/birefnet_lite.onnx）",
                            flush=True,
                        )
                        matte_warned = True
                    alpha = None
            if alpha is not None:
                fg_ratio = float((alpha > 0.5).mean())
                if 0.01 <= fg_ratio <= 0.99:
                    dst_bg = np.array(bg, dtype=np.float32)[None, None, :]
                    blended = arr * alpha[..., None] + dst_bg * (1.0 - alpha[..., None])
                    out[key] = (
                        Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8)),
                        alpha > 0.5,
                        True,
                        False,
                    )
                    continue
            src_bg = _sample_corner_bg(arr)
            row_bg, _ = _estimate_bg_rows(arr, bg_tol)
            bg_diff = float(np.linalg.norm(np.median(row_bg, axis=0) - np.asarray(bg, dtype=np.float32)))
            bg_mismatch = bg_diff > 55.0
            if flatten_bg and not bg_mismatch:
                even = _flatten_bg_to_canvas(pil, bg, tolerance=bg_tol)
                blended, mask = even
                # 高调白底/柔和渐变底：首轮容差可能把背景边缘也判成前景（bbox 撑满全宽），
                # 此时逐步提高容差重试，直到掩码质量通过且不贴满左右两边；
                # 找到合格结果才替换，否则保持原行为（旧纯白底图完全不变）。
                if key in retry_keys and not (_mask_quality(mask) and not _mask_suspect(mask)):
                    for mult in (1.25, 1.6, 2.0):
                        tol2 = float(bg_tol) * mult
                        b2, m2 = _flatten_bg_to_canvas(pil, bg, tolerance=tol2)
                        if _mask_quality(m2) and not _mask_suspect(m2):
                            blended, mask = b2, m2
                            break
            else:
                blended = None
                mask = np.linalg.norm(arr - row_bg[:, None, :], axis=2) > (bg_tol * 1.1)
            ok = _mask_quality(mask)
            if flatten_bg:
                if bg_mismatch:
                    flat = pil
                    bad = True
                else:
                    near = bg_diff <= 48.0
                    flat = blended if (ok or near) else pil
                    bad = (not ok) and (not near)
            else:
                flat = pil
                bad = False
            out[key] = (flat, mask, ok, bad)
        return out

    def compose(
        self,
        face_closeup,
        fullbody_front,
        fullbody_side,
        fullbody_back,
        face_3q,
        layout,
        canvas_bg,
        flatten_bg,
        bg_tolerance,
        headless_crop_ratio,
        neck_offset,
        add_subtle_labels,
        asset_mode="",
        mask_face=None,
        mask_front=None,
        mask_side=None,
        mask_back=None,
        mask_3q=None,
        save_to_output=True,
        manifest_json="",
        output_resolution=CARD_RES_AUTO,
        subject_detect="纯白快速 (零依赖默认)",
    ):
        # 模式 → 版式 自动联动（总控 asset_mode 通过第 6 个输出接到这里）
        mode = (asset_mode or "").strip()
        LAY_CHAR, LAY_EXPR, LAY_PROP = LAYOUT_OPTIONS[0], LAYOUT_OPTIONS[5], LAYOUT_OPTIONS[6]
        LAY_CREATURE = LAYOUT_OPTIONS[3]  # 生物/怪兽/机甲设定 → 双大脸+三视图版式4
        mode_note = ""
        if layout == AUTO_LAYOUT:
            if mode == "expression_pack":
                layout = LAY_EXPR
            elif mode == "prop_pack":
                layout = LAY_PROP
            elif mode == "creature_pack":
                layout = LAY_CREATURE
            else:
                layout = LAY_CHAR          # 角色资产卡（或未接总控单独用）→ 版式1 兜底
        elif mode == "expression_pack" and layout != LAY_EXPR:
            mode_note = f" [提示: 总控=表情设定卡 → 版式已强制切到「{LAY_EXPR}」]"
            layout = LAY_EXPR
        elif mode == "prop_pack" and layout != LAY_PROP:
            mode_note = f" [提示: 总控=道具设定 → 版式已强制切到「{LAY_PROP}」]"
            layout = LAY_PROP
        elif mode == "creature_pack" and layout != LAY_CREATURE:
            mode_note = f" [提示: 总控=生物/怪兽/机甲设定 → 版式已强制切到「{LAY_CREATURE}」]"
            layout = LAY_CREATURE
        elif mode == "character_pack" and layout in (LAY_EXPR, LAY_PROP):
            mode_note = f" [提示: 总控=角色资产卡 → 表情/道具版式不适用，已切回「{LAY_CHAR}」]"
            layout = LAY_CHAR

        # 高容差重试只给全身/道具槽位；胸像/特写（character face/3q、expression 全部）不重试
        if layout == LAYOUT_OPTIONS[5]:
            retry_keys = set()
        elif layout == LAYOUT_OPTIONS[6]:
            retry_keys = {"face", "front", "side", "back", "3q"}
        else:
            retry_keys = {"front", "side", "back"}
        bg = CANVAS_BG.get(canvas_bg, (255, 255, 255))
        ext_masks_map = {
            "face": mask_face,
            "front": mask_front,
            "side": mask_side,
            "back": mask_back,
            "3q": mask_3q,
        }
        src = self._prepare_sources(
            {
                "face": face_closeup,
                "front": fullbody_front,
                "side": fullbody_side,
                "back": fullbody_back,
                "3q": face_3q,
            },
            bg,
            flatten_bg,
            bg_tolerance,
            ext_masks=ext_masks_map,
            retry_keys=retry_keys,
            asset_mode=mode,
            subject_detect=subject_detect,
        )

        cut_fallback = {}

        def cut(key, headless=0.0):
            flat, mask, ok, _bad = src[key]
            info = {}
            img = _crop_to_subject(
                flat, mask, headless_ratio=headless, neck_offset=neck_offset, mask_ok=ok,
                use_grad_fallback=key in ("front", "side", "back"), info=info,
            )
            if info.get("fallback") and key not in cut_fallback:
                cut_fallback[key] = info["fallback"]
            return img

        i_face = cut("face")
        i_3q = cut("3q")
        i_front_hl = cut("front", headless_crop_ratio)
        i_side_hl = cut("side", headless_crop_ratio)
        i_back_hl = cut("back", headless_crop_ratio)
        i_front_full = cut("front")
        i_back_full = cut("back")
        i_side_full = cut("side")
        i_back_bust = _bust_from_fullbody(src["back"][0], src["back"][1], neck_offset=neck_offset, mask_ok=src["back"][2])

        # 只用该版式真正用到的图判断掩码闸（道具版式忽略 slot_5 空占位，避免误报）
        used_keys = ("face", "front", "side", "back") if layout == LAYOUT_OPTIONS[6] else ("face", "front", "side", "back", "3q")
        warn = ""
        if flatten_bg and any(src[k][3] for k in used_keys):
            warn = " [提示: 源图底色与画布色差过大或掩码质量不足，已跳过强行换底以防染坏浅色衣物；白衣/浅色/阴影明显时，建议在 #6 将 subject_detect 切为「高精度轮廓」]"
        fb_views = [f"{k}:{cut_fallback[k]}" for k in ("front", "side", "back") if k in cut_fallback]
        if fb_views and any(k in used_keys for k in ("front", "side", "back")):
            fb_msg = ", ".join(fb_views)
            warn += f" [fallback_crop: {fb_msg}]"
            print(f"[P1_CharacterCardComposer] fallback_crop: {fb_msg}", flush=True)

        res_tier = _resolve_card_tier(output_resolution, manifest_json)
        W16, H16 = CARD_DIMS_16_9[res_tier]
        W9, H9 = CARD_DIMS_9_16[res_tier]
        pad16 = max(12, int(round(24 * W16 / 2048.0)))
        gap16 = max(8, int(round(16 * W16 / 2048.0)))
        pad9 = max(12, int(round(24 * H9 / 2048.0)))
        gap9 = max(8, int(round(16 * H9 / 2048.0)))

        if layout == LAYOUT_OPTIONS[0]:
            W, H, pad, gap = W16, H16, pad16, gap16
            canvas = Image.new("RGB", (W, H), color=bg)
            w_total = W - 2 * pad
            body_h = int((H - 2 * pad) * 0.94)
            body_y = H - pad - body_h
            views = [i_front_hl, i_side_hl, i_back_hl]
            sum_r = sum(im.size[0] / float(max(1, im.size[1])) for im in views)
            left_ratio = 0.322
            w_left = int(w_total * left_ratio)
            x_right = pad + w_left + gap
            w_right = W - pad - x_right
            if sum_r > (w_right - 2 * gap) / float(max(1, body_h)):
                # 宽袖汉服/蓬蓬裙/披风/武器：按需下调左侧大脸宽度（最低 0.27），把宽度让给三视图
                need_left = w_total - sum_r * body_h - 3 * gap
                left_ratio = max(0.27, min(0.322, need_left / float(max(1, w_total))))
                w_left = int(w_total * left_ratio)
                x_right = pad + w_left + gap
                w_right = W - pad - x_right
            placed, _actual_h = _pack_equalized_row(
                views, x_right, body_y, w_right, body_h, min_gap=gap, valign="center"
            )
            items = [
                (i_face, pad, pad, w_left, H - 2 * pad, "bottom", "FACE", "fit"),
            ]
            for (im, px, py, pw, ph), lbl in zip(placed, ("FRONT", "SIDE", "BACK")):
                items.append((im, px, py, pw, ph, "bottom", lbl, "natural"))
            note = f"版式1 (横版无头主力卡): 对标16:9无缝商业设定图，左大脸满格铺底 + 右正/侧/背无头全身（Flex 动态列宽，颈部自动定位裁切）。画布 {res_tier} {W}×{H}。"

        elif layout == LAYOUT_OPTIONS[1]:
            W, H, pad, gap = W9, H9, pad9, gap9
            canvas = Image.new("RGB", (W, H), color=bg)
            top_h = int((H - 2 * pad) * 0.40)
            bot_h = H - 2 * pad - top_h - gap
            col_w = (W - 2 * pad - gap) // 2
            x2 = pad + col_w + gap
            y_bot = pad + top_h + gap
            items = [
                (i_face, pad, pad, col_w, top_h, "bottom", "FACE FRONT", "fit"),
                (i_3q, x2, pad, col_w, top_h, "bottom", "FACE PROFILE", "fit"),
                (i_front_hl, pad, y_bot, col_w, bot_h, "bottom", "FRONT", "headless"),
                (i_back_full, x2, y_bot, col_w, bot_h, "bottom", "BACK", "contain"),
            ]
            note = f"版式2 (竖版上4下6四格卡): 严格 9:16 竖版，上排正脸+侧脸特写满格对齐占40%，下排正面无头+背面带头全身按同一含头体高对齐占60%。画布 {res_tier} {W}×{H}。"

        elif layout == LAYOUT_OPTIONS[2]:
            # 版式3 严格 9:16：先算下排三无头全身的实际身高，再把 y_seam 动态贴到人物肩线，消除上下白缝。
            W, H = W9, H9
            canvas = Image.new("RGB", (W, H), color=bg)
            pad_x = max(8, int(round(0.015 * W)))
            pad_top = max(10, int(round(0.014 * H)))
            pad_bottom = max(2, int(round(2.0 * H / 2048.0)))
            row_w = W - 2 * pad_x
            max_bot_h = int(round(0.542 * H)) - pad_bottom
            row_y = H - pad_bottom - max_bot_h
            placed, actual_bot_h = _pack_equalized_row(
                [i_front_hl, i_side_hl, i_back_hl], pad_x, row_y, row_w, max_bot_h,
                min_gap=gap9, valign="bottom",
            )
            y_seam = H - pad_bottom - actual_bot_h
            top_h = max(64, y_seam - pad_top)
            top_w = int(round(0.84 * W))
            top_x = (W - top_w) // 2
            items = [
                (i_face, top_x, pad_top, top_w, top_h, "bottom", "HERO FACE", "fit_top"),
            ]
            for (im, px, py, pw, ph), lbl in zip(placed, ("FRONT", "SIDE", "BACK")):
                items.append((im, px, py, pw, ph, "bottom", lbl, "natural"))
            note = f"版式3 (竖版经典无头卡 · 动态无缝贴合版): 严格 9:16 {W}×{H}；上大脸宽 0.84W 顶对齐铺满到动态 y_seam，下 54.2% 正/侧/背三无头全身实际身高回推接缝，0px 白缝、脚底贴底边。画布 {res_tier} {W}×{H}。"

        elif layout == LAYOUT_OPTIONS[3]:
            # 版式4 严格 16:9 真宽屏：左双大脸上下叠放，右三全身满高并排（不再分上下两排）。
            W, H, pad, gap = W16, H16, pad16, gap16
            canvas = Image.new("RGB", (W, H), color=bg)
            w_total = W - 2 * pad
            body_h = int((H - 2 * pad) * 0.96)
            body_y = H - pad - body_h
            views = [i_front_full, i_side_full, i_back_full]
            sum_r = sum(im.size[0] / float(max(1, im.size[1])) for im in views)
            left_ratio = 0.34
            w_left = int(w_total * left_ratio)
            half_h = (H - 2 * pad - gap) // 2
            x_right = pad + w_left + gap
            w_right = W - pad - x_right
            if sum_r > (w_right - 2 * gap) / float(max(1, body_h)):
                # 超宽服饰（汉服宽袖/蓬蓬裙/披风/武器）：按需让位给右侧三视图，最低 0.28
                need_left = w_total - sum_r * body_h - 3 * gap
                left_ratio = max(0.28, min(0.34, need_left / float(max(1, w_total))))
                w_left = int(w_total * left_ratio)
                x_right = pad + w_left + gap
                w_right = W - pad - x_right
            placed, _actual_h = _pack_equalized_row(
                views, x_right, body_y, w_right, body_h, min_gap=gap, valign="center"
            )
            items = [
                (i_face, pad, pad, w_left, half_h, "bottom", "FACE FRONT", "fit"),
                (i_3q, pad, pad + half_h + gap, w_left, H - 2 * pad - half_h - gap, "bottom", "FACE PROFILE", "fit"),
            ]
            for (im, px, py, pw, ph), lbl in zip(placed, ("BODY FRONT", "BODY SIDE", "BODY BACK")):
                items.append((im, px, py, pw, ph, "bottom", lbl, "natural"))
            note = f"版式4 (左双大脸+右三全身电影卡): 严格 16:9 {W}×{H}；左侧正脸+侧脸双大头上下叠放，右侧正/侧/背三全身 Flex 满高并排（较旧上下排构图放大近 70%），适合电影级长片制作。画布 {res_tier} {W}×{H}。"

        elif layout == LAYOUT_OPTIONS[4]:
            W, H, pad, gap = W16, H16, pad16, gap16
            canvas = Image.new("RGB", (W, H), color=bg)
            w_left = int((W - 2 * pad) * 0.40)
            w_mid = int((W - 2 * pad) * 0.30)
            w_right = W - 2 * pad - w_left - w_mid
            half_h = (H - 2 * pad - gap) // 2
            items = [
                (i_face, pad, pad, w_left, H - 2 * pad, "bottom", "HERO FACE", "contain"),
                (i_3q, pad + w_left, pad, w_mid, half_h, "bottom", "SIDE FACE", "contain"),
                (i_back_bust, pad + w_left, pad + half_h + gap, w_mid, H - 2 * pad - half_h - gap, "bottom", "BACK BUST", "contain"),
                (i_front_full, pad + w_left + w_mid, pad, w_right, H - 2 * pad, "bottom", "FULL FRONT", "contain"),
            ]
            note = f"版式5 (半身对话戏卡): 正脸大特写为主；中上格是 90°侧脸特写，中下格是从背面全身顶部自动裁出的背面半身（避免与侧脸重复），右侧正面全身定场。画布 {res_tier} {W}×{H}。"

        elif layout == LAYOUT_OPTIONS[5]:  # 版式6 角色表情设定卡
            W, H, pad = W16, H16, pad16
            canvas = Image.new("RGB", (W, H), color=bg)
            w_left = int((W - 2 * pad) * 0.38)
            gap = gap16
            x_right = pad + w_left + gap
            w_right = W - pad - x_right
            cell_w = (w_right - gap) // 2
            cell_h = (H - 2 * pad - gap) // 2
            items = [
                (i_face, pad, pad, w_left, H - 2 * pad, "bottom", "EXPR 1", "contain"),
                (i_front_full, x_right, pad, cell_w, cell_h, "bottom", "EXPR 2", "contain"),
                (i_side_full, x_right + cell_w + gap, pad, cell_w, cell_h, "bottom", "EXPR 3", "contain"),
                (i_back_full, x_right, pad + cell_h + gap, cell_w, cell_h, "bottom", "EXPR 4", "contain"),
                (i_3q, x_right + cell_w + gap, pad + cell_h + gap, cell_w, cell_h, "bottom", "EXPR 5", "contain"),
            ]
            note = f"版式6 (角色表情设定卡): 横版 {res_tier} {W}×{H}；左 38% 满高放表情 01，右 62% 为 2×2 网格放表情 02–05（全部不裁头、不预留头位）。"

        elif layout == LAYOUT_OPTIONS[6]:
            # 版式7 道具四视图卡（对标道具参考卡样张 16:9 四视图）：2048×1152，隐性 2×2 网格、无分隔线，
            # 每格 1024×576（≈16:9）；上排 = 左正面3/4主视 + 右正侧面，下排 = 左后3/4 + 右正前面；
            # 整件完整居中留边（contain，不裁切、不做去头）；道具模式 slot_5 为空占位 → 忽略。
            W, H = W16, H16
            canvas = Image.new("RGB", (W, H), color=bg)
            cell_w, cell_h = W // 2, H // 2
            pimgs = [
                cut("face"),    # slot_1 = 01_prop_front34
                cut("front"),   # slot_2 = 02_prop_side
                cut("side"),    # slot_3 = 03_prop_rear34
                cut("back"),    # slot_4 = 04_prop_front
            ]
            # 统一尺度：四张裁到主体后按同一个缩放系数摆放（取最“撑格子”那张的系数）→
            # 各视图相对大小保持模型生成时的原样，不再出现某格被 contain 放大/缩小造成的体量不均
            umin = min(min(cell_w / max(1, im.size[0]), cell_h / max(1, im.size[1])) for im in pimgs)
            sized = [
                im.resize(
                    (max(16, int(round(im.size[0] * umin))), max(16, int(round(im.size[1] * umin)))),
                    Image.LANCZOS,
                )
                for im in pimgs
            ]
            items = [
                (sized[0], 0, 0, cell_w, cell_h, "center", "PROP 3/4 FRONT", "natural"),
                (sized[1], cell_w, 0, cell_w, cell_h, "center", "PROP SIDE", "natural"),
                (sized[2], 0, cell_h, cell_w, cell_h, "center", "PROP REAR 3/4", "natural"),
                (sized[3], cell_w, cell_h, cell_w, cell_h, "center", "PROP FRONT", "natural"),
            ]
            note = f"版式7 (道具四视图卡): {res_tier} {W}×{H} 严格 16:9 隐性 2×2 网格、无分隔线；上排=正面3/4主视+正侧面，下排=后3/4+正前面；四视图统一缩放系数完整居中（不裁切、不去头），相对大小与生成一致。"

        else:
            raise ValueError(f"P1_排版器: 未知 layout '{layout}'")

        font_size = max(14, int(H / 55))
        for img, x, y, bw, bh, anchor, lbl, mode in items:
            if mode == "headless":
                # 无头格：框高 ×(1-HEAD_FRAC)、底对齐，给“头”留出同尺度空位
                eh = max(16, int(bh * (1.0 - HEAD_FRAC)))
                _paste_aligned(canvas, img, x, y + (bh - eh), bw, eh, bg, anchor="bottom", mode="contain")
            else:
                _paste_aligned(canvas, img, x, y, bw, bh, bg, anchor=anchor, mode=mode)
            if add_subtle_labels:
                self._draw_label(canvas, lbl, x, y, bg, font_size)

        if save_to_output:
            _save_asset_card(canvas, manifest_json, True)
        return (_pil_to_tensor(canvas), note + mode_note + warn)


def _save_asset_card(canvas, manifest_json, save_to_output=True):
    """从 #27 manifest_json 解析 project/asset_mode/asset_name，把成品卡存到同目录 asset_card.png。"""
    if not save_to_output or not manifest_json:
        return ""
    if isinstance(manifest_json, dict):
        data = manifest_json
    else:
        s = str(manifest_json or "").strip()
        if not s:
            return ""
        try:
            data = json.loads(s)
        except Exception:
            return ""
    if not isinstance(data, dict):
        return ""
    project = str(data.get("project_name") or "").strip()
    mode = str(data.get("asset_mode") or "").strip()
    if not project or not mode:
        return ""
    safe_project = _safe_name(project, "MyShortDrama")
    safe_mode = _safe_name(mode)
    if not safe_mode:
        return ""
    safe_asset = _safe_name(data.get("asset_name") or "")
    try:
        import folder_paths
        out_root = folder_paths.get_output_directory()
    except Exception:
        out_root = os.environ.get("P1_OUTPUT_DIR") or ""
    if not out_root:
        return ""
    folder = os.path.join(out_root, "P1_Assets", safe_project, safe_mode)
    if safe_asset:
        folder = os.path.join(folder, safe_asset)
    try:
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "asset_card.png")
        canvas.save(path)
        return path
    except Exception:
        return ""
