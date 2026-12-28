"""Native RAMP (Reference Attention Mass Partitioning) for MiniMax H3.

Adapted from WASasquatch/ramp-comfyui (MIT License, see LICENSES/RAMP-MIT.txt)
with pass-scoped gating, MiniMaxH3FastPatch Spark-keep integration, single-call
key-bias acceleration, and optional <Picture> border-backdrop suppression.
"""
import contextlib
import functools
import logging
import math

import torch
import torch.nn.functional as F
import comfy.ldm.modules.attention as comfy_attention
import comfy.patcher_extension
from comfy_api.latest import io

from .bypass_lora import _get_active_pass_context
from .helpers import CATEGORY

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
QWEN_FRAME_STRIDE = 12
MIN_LOG_STRENGTH = -30.0
REFERENCE_KINDS = ("Picture", "Video", "Audio")
TARGET_KINDS = ("audio", "video")
CHUNK_BYTES = 512 * 1024 * 1024
PATCH_CHUNK_BYTES = 4 * CHUNK_BYTES
INT32_SPAN = 2 ** 31 - 1
SPARK_BLOCK = 64
SPARK_MIN_TOKENS = 12288
SPARK_WIDTHS = (64, 96, 128, 256)

CONTEXT_KEY = "h3_ramp_ctx"
WRAPPER_KEY = "h3_ramp_wrapper"
SPARSE_KEY = "h3_ramp_sparse_block"

INT8_BACKENDS = ("attention_comfy_kitchen_int8", "attention_sage", "attention3_sage")
EXACT_BACKENDS = (
    "attention_pytorch",
    "attention_flash",
    "attention_xformers",
    "attention_basic",
    "attention_sub_quad",
    "attention_split",
)
SPARSE_BACKENDS = ("attention_comfy_kitchen_sol",)

_short_keys_refused = set()


class _AnchorLayoutError(ValueError):
    pass


def _outside_allocation_graph():
    try:
        import comfy.model_prefetch
        return comfy.model_prefetch.pause_malloc_graph()
    except (ImportError, AttributeError):
        return contextlib.nullcontext()


def _is_h3_model(model):
    try:
        from comfy.ldm.minimax.model import MiniMaxH3Model
    except ImportError:
        return False
    return isinstance(getattr(model.model, "diffusion_model", None), MiniMaxH3Model)


def _pass_scope_matches(pass_scope, pass_id):
    s = str(pass_scope or "all_passes")
    if s == "all_passes":
        return True
    if s == "pass1_only":
        return pass_id == 1
    if s == "pass1_and_pass2":
        return pass_id in (1, 2)
    if s == "pass3_only":
        return pass_id == 3
    return True


def _video_pixel_frames(latent_t):
    return sum(FRAME_PER_TOKEN[k % 5] for k in range(latent_t))


def _video_vision_runs(latent_t):
    qwen_frames = -(-_video_pixel_frames(latent_t) // QWEN_FRAME_STRIDE)
    return -(-qwen_frames // 2)


def _vision_runs(tags, text_len):
    if tags is None:
        return []
    values = tags.reshape(-1)[:text_len].tolist()
    runs = []
    start = None
    for i, value in enumerate(values):
        if value == 0 and start is None:
            start = i
        elif value != 0 and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(values)))
    return runs


def _text_query_rows(tags, text_len):
    if tags is None:
        return torch.ones(text_len, dtype=torch.bool)
    flat = tags.reshape(-1)[:text_len]
    rows = torch.zeros(text_len, dtype=torch.bool)
    rows[:flat.shape[0]] = flat != 0
    return rows


def _reference_groups(segments, refs, tags):
    text_len = next((b - a for a, b, kind in segments if kind == "text"), 0)
    ref_segments = [(a, b, kind) for a, b, kind in segments if kind in ("ref_img", "ref_audio")]
    groups = {}
    expected = []
    counters = {kind: 0 for kind in REFERENCE_KINDS}
    cursor = 0

    def take(kind):
        nonlocal cursor
        if cursor >= len(ref_segments) or ref_segments[cursor][2] != kind:
            raise _AnchorLayoutError("reference rows do not match conditioning references")
        a, b, _ = ref_segments[cursor]
        cursor += 1
        return (a, b)

    def add(kind, blk=None):
        counters[kind] += 1
        key = (kind, counters[kind])
        groups[key] = {"latent": [], "vision": [], "blk": blk}
        return key

    for blk in refs or ():
        kind = blk.get("kind")
        audio_t = int(blk.get("ref_audio_t", 0) or 0)
        if kind == "image":
            key = add("Picture", blk)
            groups[key]["latent"].append(take("ref_img"))
            expected.append((key, 1))
        elif kind == "audio":
            key = add("Audio", blk)
            if audio_t > 0:
                groups[key]["latent"].append(take("ref_audio"))
        elif kind in ("video", "video_audio"):
            if audio_t > 0:
                akey = add("Audio", blk)
                groups[akey]["latent"].append(take("ref_audio"))
            key = add("Video", blk)
            groups[key]["latent"].append(take("ref_img"))
            expected.append((key, _video_vision_runs(int(blk["latent_t"]))))
        else:
            raise _AnchorLayoutError(f"unknown reference kind {kind!r}")
    if cursor != len(ref_segments):
        raise _AnchorLayoutError("reference rows do not match conditioning references")

    runs = _vision_runs(tags, text_len)
    vision_ok = len(runs) == sum(n for _, n in expected)
    if vision_ok:
        i = 0
        for key, n in expected:
            groups[key]["vision"].extend(runs[i:i + n])
            i += n
    return groups, vision_ok


def _target_segment(segments, kind):
    return next(((a, b) for a, b, k in segments if k == kind), None)


def _conditioning_rows(segments):
    return min((a for a, _, kind in segments if kind in TARGET_KINDS), default=0)


def _frame_fractions(latent_t):
    spans = torch.tensor([FRAME_PER_TOKEN[k % 5] for k in range(latent_t)], dtype=torch.float32)
    starts = torch.cat([torch.zeros(1), spans.cumsum(0)[:-1]])
    return (starts + spans / 2.0) / spans.sum()


def _video_region(latent_t, lat_h, lat_w, mask):
    grid_h, grid_w = lat_h // 2, lat_w // 2
    if mask is None:
        return torch.ones(latent_t * grid_h * grid_w, dtype=torch.float32)
    m = mask.to(torch.float32)
    if m.dim() == 2:
        m = m[None]
    m = F.interpolate(m[:, None], size=(grid_h, grid_w), mode="area")[:, 0]
    fractions = _frame_fractions(latent_t)
    frame_idx = (fractions * (m.shape[0] - 1)).round().long().clamp(0, m.shape[0] - 1)
    return m[frame_idx].reshape(latent_t * grid_h * grid_w)


def _sampling_progress(transformer_options):
    sample_sigmas = transformer_options.get("sample_sigmas")
    sigmas = transformer_options.get("sigmas")
    if sample_sigmas is None or sigmas is None:
        return 0.0
    schedule = sample_sigmas.flatten().float().cpu()
    current = float(sigmas.flatten()[0])
    i = int((schedule - current).abs().argmin())
    return min(1.0, i / max(1, schedule.numel() - 2))


def _log_strength(values, full_at=1.0):
    values = torch.as_tensor(values, dtype=torch.float32)
    values = torch.where(values < 1.0, values * full_at, values)
    return torch.log(values.clamp_min(math.exp(MIN_LOG_STRENGTH)))


def _border_bg_weights(blk, seg_len):
    """Detect uniform/studio border-matched background patch cells in a <Picture> latent block.

    Returns a [seg_len] float tensor in [0, 1] where 1.0 = high-confidence border background
    and 0.0 = foreground subject. Runs in <1 ms on CPU with zero external models.
    """
    z = blk.get("latent") if isinstance(blk, dict) else None
    if not torch.is_tensor(z) or z.ndim != 5 or z.shape[2] != 1:
        return None
    gh, gw = z.shape[3] // 2, z.shape[4] // 2
    if gh < 3 or gw < 3:
        return None
    # Pack 2x2 latent cells matching MiniMax H3's patchifier order [gh, gw, 4*C].
    z2d = z[0, :, 0, :gh * 2, :gw * 2].detach().float().cpu()
    c = z2d.shape[0]
    cells = z2d.reshape(c, gh, 2, gw, 2).permute(1, 3, 0, 2, 4).reshape(gh, gw, c * 4)
    # Respect optional MiniMaxH3RefPrune keep_mask if active.
    keep_mask = blk.get("keep_mask")
    if torch.is_tensor(keep_mask) and keep_mask.dtype == torch.bool and keep_mask.numel() == gh * gw:
        km = keep_mask.detach().cpu().reshape(gh, gw)
        if int(km.sum().item()) != seg_len:
            return None
    else:
        km = None
        if gh * gw != seg_len:
            return None

    border = torch.zeros((gh, gw), dtype=torch.bool)
    border[0, :] = True
    border[-1, :] = True
    border[:, 0] = True
    border[:, -1] = True
    if km is not None:
        border = border & km
    if int(border.sum().item()) < 4:
        return None

    feats = F.normalize(cells, dim=-1)
    b_feats = feats[border]
    proto = F.normalize(b_feats.mean(dim=0, keepdim=True), dim=-1)
    # Only engage if border cells themselves are reasonably coherent (studio/flat backdrop).
    border_coherence = float((b_feats @ proto.T).mean().item())
    if border_coherence < 0.60:
        return None

    sim = (feats @ proto.T).squeeze(-1)  # [gh, gw]
    # Soft ramp above similarity 0.72, slightly weighted toward outer regions to protect center faces.
    ys = torch.linspace(-1.0, 1.0, gh).view(gh, 1)
    xs = torch.linspace(-1.0, 1.0, gw).view(1, gw)
    radial = (xs * xs + ys * ys).sqrt().clamp(0.0, 1.2)
    center_guard = (radial / 0.55).clamp(0.15, 1.0)
    bg_prob = ((sim - 0.72) / 0.20).clamp(0.0, 1.0) * center_guard
    if km is not None:
        bg_vec = bg_prob[km]
    else:
        bg_vec = bg_prob.reshape(-1)
    if float(bg_vec.max().item()) < 0.05:
        return None
    return bg_vec


def _build_bias(segments, signature, groups, vision_ok, tags, anchors, progress, uncond, full_at, ref_bg_suppress, scale_mode="multiplier"):
    seq_len = segments[-1][1]
    text_len, latent_t, lat_h, lat_w, audio_t = signature
    columns = []
    bg_columns = []

    for spec in anchors:
        if uncond and spec.get("branches", "both") == "positive":
            continue
        key = (spec["reference"], spec["index"])
        group = groups.get(key)
        if group is None:
            continue
        inside = spec["strength"] + (spec["late_strength"] - spec["strength"]) * progress
        outside = float(spec["outside_strength"])
        binding = float(spec["binding"])
        is_neutral = (
            abs(inside - 1.0) < 1e-6
            and abs(outside - 1.0) < 1e-6
            and abs(binding - 1.0) < 1e-6
        )
        if not is_neutral:
            keys = []
            if spec["body"] in ("both", "latent"):
                keys += group["latent"]
            if spec["body"] in ("both", "vision") and vision_ok:
                keys += group["vision"]
            if keys:
                columns.append((spec, keys, inside))

        if ref_bg_suppress > 1e-4 and spec["reference"] == "Picture" and group["latent"]:
            a, b = group["latent"][0]
            bg_vec = _border_bg_weights(group.get("blk"), b - a)
            if bg_vec is not None:
                bg_columns.append((a, b, bg_vec))

    if not columns and not bg_columns:
        return None

    total_cols = len(columns) + (1 if bg_columns else 0)
    qx = torch.zeros(seq_len, total_cols, dtype=torch.float32)
    kx = torch.zeros(seq_len, total_cols, dtype=torch.float32)
    text_rows = _text_query_rows(tags, text_len)
    video = _target_segment(segments, "video")
    audio = _target_segment(segments, "audio")

    for r, (spec, keys, inside) in enumerate(columns):
        for a, b in keys:
            kx[a:b, r] = 1.0
        # full_at perceptual scaling applies to 'share' mode; in 'multiplier' mode strength is already direct logit scaling.
        spec_full_at = full_at if (scale_mode == "share" and spec["reference"] == "Picture") else 1.0
        bind_val = float(spec["binding"]) * inside
        if abs(bind_val - 1.0) > 1e-6:
            qx[:text_len, r][text_rows] = _log_strength(bind_val, 1.0)
        outside = float(spec["outside_strength"])
        if video is not None:
            m = _video_region(latent_t, lat_h, lat_w, spec.get("mask"))
            qx[video[0]:video[1], r] = _log_strength(m * inside + (1.0 - m) * outside, spec_full_at)
        if audio is not None and audio_t:
            qx[audio[0]:audio[1], r] = _log_strength(inside, spec_full_at)

    if bg_columns:
        col_idx = len(columns)
        bg_strength = max(0.02, 1.0 - 0.92 * float(ref_bg_suppress))
        bg_log = math.log(bg_strength)
        for a, b, bg_vec in bg_columns:
            kx[a:b, col_idx] = bg_vec
        if video is not None:
            qx[video[0]:video[1], col_idx] = bg_log
        # Keep audio+video rows uniform on bg_suppress so fused single-call comfy-kitchen key_bias stays active.
        if audio is not None and audio_t:
            qx[audio[0]:audio[1], col_idx] = bg_log

    return qx, kx


def _backend_id(fn):
    base = getattr(fn, "func", fn)
    keywords = sorted(getattr(fn, "keywords", {}).items())
    return getattr(base, "__name__", repr(base)) + (f"({keywords})" if keywords else "")


def _backend_kind(fn):
    name = getattr(getattr(fn, "func", fn), "__name__", "")
    if name in INT8_BACKENDS:
        return "int8"
    if name in EXACT_BACKENDS:
        return "exact"
    if name in SPARSE_BACKENDS:
        return "sparse"
    return "other"


def _kernel_safe(t):
    span = sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
    return t.contiguous() if span > INT32_SPAN else t


def _head_chunk(heads, per_head):
    return max(1, min(heads, CHUNK_BYTES // max(1, per_head)))


def _prepare_plan(qx, kx, device, share=False):
    seq_len = qx.shape[0]
    qx_d = qx.to(device=device)
    kx_d = kx.to(device=device)
    # Check if kx is binary indicator (required for exact group decomposition) vs continuous (bg suppress).
    is_binary = bool(((kx_d == 0.0) | (kx_d == 1.0)).all().item())
    nonzero_k = (kx_d.abs() > 1e-6).any(dim=1)
    reach = int(nonzero_k.nonzero(as_tuple=False)[-1].item()) + 1 if bool(nonzero_k.any()) else 0
    # "pure" means logit bias only (no share<1 group holding) so single-call widened / key_bias is exact.
    pure = (not share) or bool((qx_d >= 0.0).all().item())

    groups = []
    biases = []
    free = None
    if is_binary:
        patterns, inv = torch.unique(kx_d, dim=0, return_inverse=True)
        for g in range(patterns.shape[0]):
            idx = (inv == g).nonzero(as_tuple=False).reshape(-1)
            groups.append(idx)
            if float(patterns[g].abs().sum().item()) < 1e-6:
                free = g
                biases.append(torch.zeros(seq_len, dtype=torch.float32, device=device))
            else:
                biases.append((qx_d * patterns[g].unsqueeze(0)).sum(dim=1))
        biases_t = torch.stack(biases, dim=0)
    else:
        # Continuous key weights (e.g. ref_bg_suppress): single-call widened / key_bias path!
        pure = True
        share = False
        biases_t = None

    active = (qx_d.abs() > 1e-6).any(dim=1).nonzero(as_tuple=False).reshape(-1)
    plain = (~(qx_d.abs() > 1e-6).any(dim=1)).nonzero(as_tuple=False).reshape(-1)
    return {
        "qx": qx_d,
        "kx": kx_d,
        "groups": groups,
        "biases": biases_t,
        "free": free,
        "active": active,
        "plain": plain,
        "share": share,
        "pure": pure,
        "is_binary": is_binary,
        "reach": reach,
    }


@functools.lru_cache(maxsize=None)
def _spark_available(device_str, head_dim):
    try:
        import inspect
        import comfy_kitchen as ck
    except ImportError:
        return False
    check = getattr(ck, "sol_attn_is_available", None)
    if check is None or "key_order_from" not in inspect.signature(ck.sol_attn).parameters:
        return False
    try:
        return bool(check(torch.device(device_str), head_dim=head_dim))
    except TypeError:
        return head_dim == 128 and bool(check(torch.device(device_str)))


def _spark_key_bias(plan, prefix, check_sink_reach=True):
    if "spark_key_bias_raw" not in plan:
        plan["spark_key_bias_raw"] = None
        qx, kx = plan["qx"], plan["kx"]
        seq = qx.shape[0]
        if 0 < prefix < seq and plan["pure"]:
            level = qx[prefix:prefix + 1]
            if torch.equal(qx[prefix:], level.expand(seq - prefix, -1)):
                plan["spark_key_bias_raw"] = (kx * level).sum(dim=1).to(torch.float32)
    key_bias = plan["spark_key_bias_raw"]
    if key_bias is None:
        return None
    if check_sink_reach:
        seq = plan["qx"].shape[0]
        if plan["reach"] > min(-(-prefix // SPARK_BLOCK), -(-seq // SPARK_BLOCK)) * SPARK_BLOCK:
            return None
    return key_bias


def _widened_attention(q, k, v, plan, scale):
    qx, kx = plan["qx"], plan["kx"]
    b, heads, seq_q, dim = q.shape
    seq_k = k.shape[2]
    r = qx.shape[1]
    extra = r + (-(dim + r)) % 8
    qe = torch.zeros(seq_q, extra, dtype=q.dtype, device=q.device)
    ke = torch.zeros(seq_k, extra, dtype=k.dtype, device=k.device)
    qe[:, :r] = qx[:seq_q].to(device=q.device, dtype=q.dtype)
    ke[:, :r] = (kx[:seq_k] / scale).to(device=k.device, dtype=k.dtype)
    width = dim + extra
    chunk = max(1, min(heads, CHUNK_BYTES // max(1, b * max(seq_q, seq_k) * width * q.element_size() * 4)))
    out = torch.empty(b, seq_q, heads, dim, dtype=v.dtype, device=v.device)
    for h0 in range(0, heads, chunk):
        h1 = min(heads, h0 + chunk)
        n = h1 - h0
        qc = torch.cat([q[:, h0:h1], qe.expand(b, n, seq_q, extra)], dim=-1)
        kc = torch.cat([k[:, h0:h1], ke.expand(b, n, seq_k, extra)], dim=-1)
        vc = F.pad(v[:, h0:h1], (0, extra))
        o = F.scaled_dot_product_attention(qc, kc, vc, scale=scale)
        out[:, :, h0:h1] = o[..., :dim].transpose(1, 2)
        del qc, kc, vc, o
    return out.reshape(b, seq_q, heads * dim)


def _native_call(native, q, k, v, scale):
    name = _backend_id(native)
    short = k.shape[2] < q.shape[2]
    if short and name in _short_keys_refused:
        return F.scaled_dot_product_attention(q, k, v, scale=scale)
    try:
        return native(q, k, v, q.shape[1], skip_reshape=True, skip_output_reshape=True, scale=scale)
    except torch.OutOfMemoryError:
        raise
    except Exception:
        if not short:
            raise
        _short_keys_refused.add(name)
        return F.scaled_dot_product_attention(q, k, v, scale=scale)


def _corrected_attention(q, k, v, plan, scale, stock, subset=None):
    b, heads, seq, dim = q.shape
    anchored = [g for g in range(len(plan["groups"])) if g != plan["free"]]
    if not anchored:
        return stock(q, k, v, scale).transpose(1, 2).reshape(b, seq, heads * dim)
    work = torch.promote_types(v.dtype, torch.float32)
    width = torch.finfo(work).bits // 8
    chunk = max(1, min(heads, PATCH_CHUNK_BYTES // max(1, b * seq * dim * (4 * v.element_size() + 3 * width))))
    bias = plan["biases"][anchored].to(work).T.reshape(1, 1, seq, len(anchored))
    gain = bias.exp()
    held_mask = bias < 0
    tiny = torch.finfo(work).tiny
    out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
    for h0 in range(0, heads, chunk):
        h1 = min(heads, h0 + chunk)
        qc, kc, vc = _kernel_safe(q[:, h0:h1]), _kernel_safe(k[:, h0:h1]), _kernel_safe(v[:, h0:h1])
        indicator = torch.zeros_like(vc)
        for j, g in enumerate(anchored):
            indicator[..., j].index_fill_(2, plan["groups"][g], 1.0)
        shares = stock(qc, kc, indicator, scale)[..., :len(anchored)].to(work).clamp_(0.0, 1.0)
        del indicator
        if plan.get("share", False):
            held = (shares * gain * held_mask).sum(-1, keepdim=True)
            free_total = (
                1.0
                - (shares * held_mask).sum(-1, keepdim=True)
                + (shares * (gain - 1.0) * ~held_mask).sum(-1, keepdim=True)
            )
            only_held = free_total <= tiny
            factor = torch.where(
                only_held,
                torch.zeros_like(free_total),
                (1.0 - held).clamp_min(0.0) / free_total.clamp_min(tiny),
            )
            coef = torch.where(
                held_mask,
                torch.where(only_held, gain * shares / held.clamp_min(tiny), (gain - factor) * shares),
                factor * shares * (gain - 1.0),
            )
        else:
            norm = 1.0 + (shares * (gain - 1.0)).sum(-1, keepdim=True)
            factor = 1.0 / norm
            coef = shares * (gain - 1.0) / norm
        del shares
        acc = stock(qc, kc, vc, scale).to(work).mul_(factor)
        for j, g in enumerate(anchored):
            idx = plan["groups"][g]
            kg, vg = kc.index_select(2, idx), vc.index_select(2, idx)
            group_out = subset(qc, kg, vg, scale) if subset is not None else F.scaled_dot_product_attention(qc, kg, vg, scale=scale)
            del kg, vg
            acc.addcmul_(group_out, coef[..., j:j + 1])
            del group_out
        out[:, :, h0:h1] = acc.transpose(1, 2)
        del acc, coef, factor, qc, kc, vc
    return out.reshape(b, seq, heads * dim)


def _spark_runner(prefix, keep):
    import comfy_kitchen as ck

    def sinks(seq):
        blocks = min(-(-prefix // SPARK_BLOCK), -(-seq // SPARK_BLOCK))
        return blocks, blocks * SPARK_BLOCK

    def run(qs, ks, vs, scale):
        seq = qs.shape[1]
        blocks, start = sinks(seq)
        return ck.sol_attn(
            qs, ks, vs, tau=1.3, scale=scale, sink_blocks=[0, blocks], sink_q=[0, blocks],
            topk_ratio=keep, key_order_from=start if start < seq else None,
        )

    def stock(q, k, v, scale):
        return run(*(_kernel_safe(t).transpose(1, 2) for t in (q, k, v)), scale).transpose(1, 2)

    def widened(q, k, v, plan, scale):
        b, heads, seq, dim = q.shape
        columns = plan["qx"].shape[1]
        width = next((w for w in SPARK_WIDTHS if w >= dim + columns and _spark_available(str(q.device), w)), None)
        if width is None or not plan["pure"] or plan["reach"] > sinks(seq)[1]:
            return None
        extra = width - dim
        qe = torch.zeros(seq, extra, dtype=q.dtype, device=q.device)
        ke = torch.zeros(seq, extra, dtype=k.dtype, device=k.device)
        qe[:, :columns] = plan["qx"]
        ke[:, :columns] = plan["kx"] / scale
        chunk = max(1, min(heads, PATCH_CHUNK_BYTES // max(1, b * seq * width * 4 * q.element_size())))
        out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
        for h0 in range(0, heads, chunk):
            h1 = min(heads, h0 + chunk)
            n = h1 - h0
            qs = torch.cat([q[:, h0:h1], qe.expand(b, n, seq, extra)], dim=-1).transpose(1, 2)
            ks = torch.cat([k[:, h0:h1], ke.expand(b, n, seq, extra)], dim=-1).transpose(1, 2)
            vs = F.pad(v[:, h0:h1], (0, extra)).transpose(1, 2)
            out[:, :, h0:h1] = run(qs, ks, vs, scale)[..., :dim]
            del qs, ks, vs
        return out.view(b, seq, heads * dim)

    def keyed(q, k, v, plan, scale, leading_fn):
        b, heads, seq, dim = q.shape
        key_bias = _spark_key_bias(plan, prefix)
        if key_bias is None:
            return None
        blocks = sinks(seq)[0]
        chunk = max(1, min(heads, PATCH_CHUNK_BYTES // max(1, b * seq * dim * 9 * q.element_size())))
        out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
        for h0 in range(0, heads, chunk):
            h1 = min(heads, h0 + chunk)
            qs, ks, vs = (_kernel_safe(t[:, h0:h1]).transpose(1, 2) for t in (q, k, v))
            out[:, :, h0:h1] = ck.sol_attn(
                qs, ks, vs, tau=1.3, scale=scale, sink_blocks=[0, blocks], sink_q=[0, blocks],
                key_bias=key_bias, topk_ratio=keep,
            )
            del qs, ks, vs
        out = out.view(b, seq, heads * dim)
        out[:, :prefix] = leading_fn(prefix)
        return out

    stock.widened = widened
    stock.keyed = keyed
    return stock


def _dense_ck_key_bias_attention(q, k, v, plan, scale, prefix, leading_fn):
    """100% exact dense fused TensorCore attention with per-key bias (~8x faster than widened D=136)."""
    import comfy_kitchen as ck

    key_bias = _spark_key_bias(plan, prefix, check_sink_reach=False)
    if key_bias is None:
        return None
    b, heads, seq, dim = q.shape
    if not _spark_available(str(q.device), dim):
        return None
    n_blocks = -(-seq // SPARK_BLOCK)
    chunk = max(1, min(heads, PATCH_CHUNK_BYTES // max(1, b * seq * dim * 9 * q.element_size())))
    out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
    for h0 in range(0, heads, chunk):
        h1 = min(heads, h0 + chunk)
        qs, ks, vs = (_kernel_safe(t[:, h0:h1]).transpose(1, 2) for t in (q, k, v))
        out[:, :, h0:h1] = ck.sol_attn(
            qs, ks, vs, tau=1.3, scale=scale,
            sink_blocks=[0, n_blocks], sink_q=[0, n_blocks],
            key_bias=key_bias, topk_ratio=0.0,
        )
        del qs, ks, vs
    out = out.reshape(b, seq, heads * dim)
    if prefix > 0:
        out[:, :prefix] = leading_fn(prefix)
    return out


def _dense_sdpa_key_bias_attention(q, k, v, plan, scale, prefix, leading_fn):
    """Exact dense SDPA with broadcast [1, 1, 1, S] key bias at native D=128 (~1.8x faster than widened)."""
    key_bias = _spark_key_bias(plan, prefix, check_sink_reach=False)
    if key_bias is None:
        return None
    b, heads, seq, dim = q.shape
    kb_mask = key_bias.to(device=q.device, dtype=q.dtype).view(1, 1, 1, seq)
    chunk = max(1, min(heads, CHUNK_BYTES // max(1, b * seq * dim * q.element_size() * 4)))
    out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
    for h0 in range(0, heads, chunk):
        h1 = min(heads, h0 + chunk)
        o = F.scaled_dot_product_attention(q[:, h0:h1], k[:, h0:h1], v[:, h0:h1], attn_mask=kb_mask, scale=scale)
        out[:, :, h0:h1] = o.transpose(1, 2)
        del o
    out = out.reshape(b, seq, heads * dim)
    if prefix > 0:
        out[:, :prefix] = leading_fn(prefix)
    return out


def _biased_attention(q, k, v, plan, native, kind, patch=None, fast=True, prefix=0):
    scale = 1.0 / math.sqrt(q.shape[-1])

    def _leading(stop):
        sub_plan = {
            **plan,
            "qx": plan["qx"][:stop],
            "biases": None if plan["biases"] is None else plan["biases"][:, :stop],
        }
        return _widened_attention(q[:, :, :stop], k, v, sub_plan, scale)

    if patch is not None:
        if fast:
            out = patch.keyed(q, k, v, plan, scale, _leading)
            if out is not None:
                plan["path"] = "spark_key_bias"
                return out
        out = patch.widened(q, k, v, plan, scale)
        if out is not None:
            plan["path"] = "spark_widened"
            return out
        if plan["is_binary"]:
            plan["path"] = "spark_corrected"
            return _corrected_attention(q, k, v, plan, scale, patch)

    # Dense path: prefer fused exact dense ck.sol_attn key_bias (~8x faster than widened D=136),
    # then broadcast SDPA key_bias (~1.8x faster), then widened fallback for spatially-masked queries.
    if plan["pure"]:
        if prefix > 0:
            try:
                out = _dense_ck_key_bias_attention(q, k, v, plan, scale, prefix, _leading)
                if out is not None:
                    plan["path"] = "dense_ck_key_bias"
                    return out
            except Exception as exc:
                logging.warning("[MiniMaxH3 RAMP] dense_ck_key_bias fallback: %s", exc)
            try:
                out = _dense_sdpa_key_bias_attention(q, k, v, plan, scale, prefix, _leading)
                if out is not None:
                    plan["path"] = "dense_sdpa_key_bias"
                    return out
            except Exception as exc:
                logging.warning("[MiniMaxH3 RAMP] dense_sdpa_key_bias fallback: %s", exc)
        plan["path"] = "dense_widened"
        return _widened_attention(q, k, v, plan, scale)

    def _stock_native(qs, ks, vs, sc):
        return _native_call(native, qs, ks, vs, sc)

    plan["path"] = f"dense_corrected({kind})"
    return _corrected_attention(q, k, v, plan, scale, _stock_native)


def _computes_own_attention(attn):
    forward = vars(attn).get("forward")
    return forward is not None and not getattr(forward, "_uses_optimized_attention", False)


def _stock_attention(attn):
    forward = type(attn).forward

    def run(h, rope_freqs=None, transformer_options={}):
        if isinstance(h, list):
            h = h.pop()
        return forward(attn, h, rope_freqs=rope_freqs, transformer_options=transformer_options)

    return run


class _H3RampAttention:
    def __init__(
        self,
        anchors,
        previous=None,
        scale_mode="share",
        full_at=0.25,
        sparse_mode="fast",
        pass_scope="all_passes",
        ref_bg_suppress=0.0,
        spark_keep_ref=None,
    ):
        self.anchors = list(anchors)
        self.previous = previous
        self.scale_mode = str(scale_mode)
        self.full_at = float(full_at)
        self.fast = str(sparse_mode) == "fast"
        self.pass_scope = str(pass_scope)
        self.ref_bg_suppress = float(ref_bg_suppress)
        self.spark_keep_ref = spark_keep_ref
        self._reported = set()

    def _report(self, key, msg, *args):
        if key not in self._reported:
            self._reported.add(key)
            logging.info(msg, *args)

    def wrapper(self, executor, x, timestep, context, transformer_options, *args, **kwargs):
        pass_id, _ = _get_active_pass_context()
        if not _pass_scope_matches(self.pass_scope, pass_id):
            return executor(x, timestep, context, transformer_options, *args, **kwargs)

        model = executor.class_obj
        state = {"payload": kwargs.get("minimax_payload") or {}, "model": model, "pass_id": pass_id}
        saved = {
            k: transformer_options[k]
            for k in ("optimized_attention_override", "patches_replace")
            if k in transformer_options
        }
        override = transformer_options.get("optimized_attention_override")
        if override is not self:
            if override is not None and getattr(override, "previous", None) is not self:
                state["previous"] = override
            transformer_options["optimized_attention_override"] = self

        blocks = getattr(model, "blocks", None)
        if blocks is not None:
            replace = dict(transformer_options.get("patches_replace") or {})
            dit = dict(replace.get("dit") or {})
            for idx, block in enumerate(blocks):
                dit[("double_block", idx)] = self._block_patch(block, dit.get(("double_block", idx)))
            replace["dit"] = dit
            transformer_options["patches_replace"] = replace

        transformer_options[CONTEXT_KEY] = state
        try:
            return executor(x, timestep, context, transformer_options, *args, **kwargs)
        finally:
            for k in ("optimized_attention_override", "patches_replace"):
                if k in saved:
                    transformer_options[k] = saved[k]
                else:
                    transformer_options.pop(k, None)
            st = transformer_options.pop(CONTEXT_KEY, None)
            if st is not None:
                with _outside_allocation_graph():
                    st.clear()
                    del st

    def _block_patch(self, block, previous):
        def patch(args, extra):
            options = args.get("transformer_options") or {}
            layout = args.get("layout") or options.get("minimax_h3_layout")
            if layout is None or self._plan(options, layout.seq_len, args["img"].device) is None:
                return previous(args, extra) if previous is not None else extra["original_block"](args)
            attention = _stock_attention(block.attn) if _computes_own_attention(block.attn) else None
            original = extra["original_block"]

            def run(inner):
                if inner.get("attention") is not None:
                    inner = {
                        **inner,
                        "transformer_options": {**(inner.get("transformer_options") or {}), SPARSE_KEY: True},
                    }
                return original({**inner, "attention": attention})

            return previous(args, {**extra, "original_block": run}) if previous is not None else run(args)

        patch._h3_ramp_wrapper = True
        return patch

    def _previous(self, kwargs):
        ctx = (kwargs.get("transformer_options") or {}).get(CONTEXT_KEY)
        if ctx is not None and "previous" in ctx:
            return ctx["previous"]
        return self.previous

    def _plan(self, transformer_options, seq_len, device):
        ctx = transformer_options.get(CONTEXT_KEY)
        layout = transformer_options.get("minimax_h3_layout")
        if ctx is None or layout is None or layout.seq_len != seq_len:
            return None
        cache = ctx.setdefault("plans", {})
        uncond = 1 in (transformer_options.get("cond_or_uncond") or ())
        progress = _sampling_progress(transformer_options)
        key = (id(layout), int(seq_len), round(progress, 4), uncond)
        if key in cache:
            return cache[key]
        payload = ctx["payload"]
        tags = payload.get("text_token_tags")
        try:
            groups, vision_ok = _reference_groups(layout.segments, payload.get("refs"), tags)
        except _AnchorLayoutError as err:
            self._report(("layout", layout.signature), "[MiniMaxH3 RAMP] %s; skipping.", err)
            cache[key] = None
            return None
        bias = _build_bias(
            layout.segments,
            layout.signature,
            groups,
            vision_ok,
            tags,
            self.anchors,
            progress,
            uncond,
            self.full_at,
            self.ref_bg_suppress,
            scale_mode=self.scale_mode,
        )
        plan = None
        if bias is not None:
            with _outside_allocation_graph():
                plan = _prepare_plan(bias[0], bias[1], device, share=self.scale_mode == "share")
                if self.fast:
                    _spark_key_bias(plan, _conditioning_rows(layout.segments))
        cache[key] = plan
        return plan

    def _preferred(self, transformer_options):
        ctx = transformer_options.get(CONTEXT_KEY)
        idx = transformer_options.get("block_index")
        if ctx is None or idx is None:
            return None
        blocks = getattr(ctx["model"], "blocks", None)
        if blocks is None or idx >= len(blocks):
            return None
        pref = getattr(getattr(blocks[idx], "attn", None), "comfy_attention", None)
        return getattr(pref, "function", None)

    def _passthrough(self, args, kwargs):
        previous = self._previous(kwargs)
        if previous is not None:
            if hasattr(previous, "container_function"):
                return previous.container_function(*args, **kwargs)
            tensors = tuple(c.take() for c in args[:3]) + tuple(args[3:])
            return previous(comfy_attention.optimized_attention, *tensors, **kwargs)
        pref = self._preferred(kwargs.get("transformer_options") or {})
        if pref is not None:
            return pref(*args, **kwargs)
        return comfy_attention.optimized_attention(*args, **kwargs)

    def _active_plan(self, q, kwargs):
        if q.dim() != 4 or not kwargs.get("skip_reshape") or kwargs.get("mask") is not None:
            return None
        return self._plan(kwargs.get("transformer_options") or {}, q.shape[-2], q.device)

    def _spark(self, native, kwargs, q):
        options = kwargs.get("transformer_options") or {}
        layout = options.get("minimax_h3_layout")
        sparse = options.get(SPARSE_KEY) or _backend_kind(native) == "sparse"
        if sparse and layout is not None and q.shape[2] >= SPARK_MIN_TOKENS and _spark_available(str(q.device), q.shape[-1]):
            keep = float(self.spark_keep_ref[0]) if self.spark_keep_ref else 0.20
            return _spark_runner(_conditioning_rows(layout.segments), keep=keep)
        return None

    def _biased(self, q, k, v, plan, native, kwargs):
        options = kwargs.get("transformer_options") or {}
        layout = options.get("minimax_h3_layout")
        prefix = _conditioning_rows(layout.segments) if layout is not None else 0
        patch = self._spark(native, kwargs, q)
        out = _biased_attention(q, k, v, plan, native=native, kind=_backend_kind(native), patch=patch, fast=self.fast, prefix=prefix)
        path = plan.get("path", "unknown")
        self._report(
            ("path", path, _backend_id(native)),
            "[MiniMaxH3 RAMP] Active path=%s (native=%s, scope=%s).",
            path,
            _backend_id(native),
            self.pass_scope,
        )
        return out

    def container_function(self, *args, **kwargs):
        plan = self._active_plan(args[0].peek(), kwargs)
        if plan is None:
            return self._passthrough(args, kwargs)
        q, k, v = (c.take() for c in args[:3])
        native = self._preferred(kwargs.get("transformer_options") or {}) or comfy_attention.optimized_attention
        return self._biased(q, k, v, plan, native, kwargs)

    def __call__(self, func, *args, **kwargs):
        plan = self._active_plan(args[0], kwargs)
        if plan is None:
            previous = self._previous(kwargs)
            if previous is not None:
                return previous(func, *args, **kwargs)
            return func(*args, **kwargs)
        return self._biased(args[0], args[1], args[2], plan, func, kwargs)


class MiniMaxH3RefAttention(io.ComfyNode):
    """Native RAMP per-reference attention control for MiniMax H3 (zero overhead when neutral)."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3RefAttention",
            display_name="MiniMax H3 Ref Attention (RAMP)",
            category=CATEGORY,
            description=(
                "Per-reference attention strength, early-to-late decay, and optional backdrop suppression "
                "for MiniMax H3 Ref2VA (adapted from WASasquatch/ramp-comfyui, MIT). Leaves stock 1.0 "
                "references at bit-identical 0.0s passthrough. Supports pass_scope gating and reads "
                "MiniMaxH3FastPatch's active Spark keep%."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Boolean.Input("enabled", default=True, tooltip="Enable RAMP modulation (False = exact zero-cost passthrough)."),
                io.Float.Input("pic1_strength", default=1.0, min=0.0, max=4.0, step=0.05, tooltip="<Picture 1> attention strength on early steps (1.0 = stock, <1 softens, 0 hides)."),
                io.Float.Input("pic1_late_strength", default=1.0, min=0.0, max=4.0, step=0.05, tooltip="<Picture 1> strength on late steps (e.g. 1.0 -> 0.45 locks identity early while letting scene lighting blend naturally)."),
                io.Float.Input("pic2_strength", default=1.0, min=0.0, max=4.0, step=0.05, tooltip="<Picture 2> attention strength on early steps."),
                io.Float.Input("pic2_late_strength", default=1.0, min=0.0, max=4.0, step=0.05, tooltip="<Picture 2> attention strength on late steps."),
                io.Float.Input("pic3_strength", default=1.0, min=0.0, max=4.0, step=0.05, tooltip="<Picture 3> attention strength on early steps (great for dialing a location/360 ref to 0.65-0.85 so camera motion stays fluid)."),
                io.Float.Input("pic3_late_strength", default=1.0, min=0.0, max=4.0, step=0.05, tooltip="<Picture 3> attention strength on late steps."),
                io.Float.Input("video1_strength", default=1.0, min=0.0, max=4.0, step=0.05, tooltip="<Video 1> attention strength on early steps."),
                io.Float.Input("video1_late_strength", default=1.0, min=0.0, max=4.0, step=0.05, tooltip="<Video 1> attention strength on late steps."),
                io.Float.Input("audio1_strength", default=1.0, min=0.0, max=4.0, step=0.05, tooltip="<Audio 1> attention strength."),
                io.Float.Input("binding", default=1.0, min=0.0, max=4.0, step=0.05, tooltip="Prompt-word attention link to each modulated reference (1.0 follows strength, 0.0 unlinks prompt words)."),
                io.Float.Input("full_at", default=0.25, min=0.05, max=1.0, step=0.05, tooltip="Perceptual saturation share for <Picture> refs (0.25 spreads character fade smoothly across 0..1; <Video>/<Audio> always use 1.0)."),
                io.Combo.Input(
                    "scale_mode",
                    options=["multiplier", "share"],
                    default="multiplier",
                    tooltip="'multiplier' runs in ONE single attention kernel call (near-zero speed loss via key_bias/widened); 'share' runs exact mass-share decomposition (higher accuracy below 1.0, ~1.5-2x attention cost).",
                ),
                io.Combo.Input(
                    "sparse_mode",
                    options=["fast", "accurate"],
                    default="fast",
                    tooltip="Under Spark-Attn: 'fast' uses native single-call key_bias; 'accurate' widens head dims.",
                ),
                io.Combo.Input(
                    "pass_scope",
                    options=["all_passes", "pass1_only", "pass1_and_pass2", "pass3_only"],
                    default="pass1_only",
                    tooltip="Which passes RAMP modulates. 'pass1_only' keeps Pass 2/3 at 0.0s overhead while controlling composition/lighting in Pass 1.",
                ),
                io.Float.Input(
                    "ref_bg_suppress",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    optional=True,
                    tooltip="Auto-suppress uniform studio backdrops inside <Picture> refs directly in DiT key space (0.0 = off, 0.4-0.8 = reduce backdrop bleed; zero extra models).",
                ),
                io.Combo.Input(
                    "body",
                    options=["both", "latent", "vision"],
                    default="both",
                    optional=True,
                    tooltip="Which token representation of each reference to modulate.",
                ),
                io.Float.Input(
                    "outside_strength",
                    default=1.0,
                    min=0.0,
                    max=4.0,
                    step=0.05,
                    optional=True,
                    tooltip="Strength outside optional pic1..3 spatial output masks.",
                ),
                io.Mask.Input("pic1_mask", optional=True, tooltip="Optional output-frame spatial mask for <Picture 1>."),
                io.Mask.Input("pic2_mask", optional=True, tooltip="Optional output-frame spatial mask for <Picture 2>."),
                io.Mask.Input("pic3_mask", optional=True, tooltip="Optional output-frame spatial mask for <Picture 3>."),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(
        cls,
        model,
        enabled=True,
        pic1_strength=1.0,
        pic1_late_strength=1.0,
        pic2_strength=1.0,
        pic2_late_strength=1.0,
        pic3_strength=1.0,
        pic3_late_strength=1.0,
        video1_strength=1.0,
        video1_late_strength=1.0,
        audio1_strength=1.0,
        binding=1.0,
        full_at=0.25,
        scale_mode="multiplier",
        sparse_mode="fast",
        pass_scope="pass1_only",
        ref_bg_suppress=0.0,
        body="both",
        outside_strength=1.0,
        pic1_mask=None,
        pic2_mask=None,
        pic3_mask=None,
    ) -> io.NodeOutput:
        if not enabled or not _is_h3_model(model):
            return io.NodeOutput(model)

        def _mk(ref_kind, idx, s, ls, mask=None):
            return {
                "reference": ref_kind,
                "index": idx,
                "strength": float(s),
                "late_strength": float(ls),
                "binding": float(binding),
                "body": str(body),
                "outside_strength": float(outside_strength),
                "branches": "both",
                "mask": None if mask is None else mask.detach().cpu(),
            }

        anchors = [
            _mk("Picture", 1, pic1_strength, pic1_late_strength, pic1_mask),
            _mk("Picture", 2, pic2_strength, pic2_late_strength, pic2_mask),
            _mk("Picture", 3, pic3_strength, pic3_late_strength, pic3_mask),
            _mk("Video", 1, video1_strength, video1_late_strength, None),
            _mk("Audio", 1, audio1_strength, audio1_strength, None),
        ]
        all_neutral = (
            float(ref_bg_suppress) <= 1e-4
            and all(
                abs(a["strength"] - 1.0) < 1e-6
                and abs(a["late_strength"] - 1.0) < 1e-6
                and abs(a["outside_strength"] - 1.0) < 1e-6
                and abs(a["binding"] - 1.0) < 1e-6
                for a in anchors
            )
        )
        if all_neutral:
            return io.NodeOutput(model)

        # Read active Spark topk_ratio from MiniMaxH3FastPatch if attached.
        from .fast_patch import _find_sparse_attn_patch
        sparse_patch = _find_sparse_attn_patch(model)
        keep_val = float(getattr(sparse_patch, "topk_ratio", 0.20)) if sparse_patch is not None else 0.20

        patched = model.clone()
        to = dict(patched.model_options.get("transformer_options", {}))
        prev = to.get("optimized_attention_override")
        if isinstance(prev, _H3RampAttention):
            prev = prev.previous
        ramp_attn = _H3RampAttention(
            anchors=anchors,
            previous=prev,
            scale_mode=scale_mode,
            full_at=full_at,
            sparse_mode=sparse_mode,
            pass_scope=pass_scope,
            ref_bg_suppress=ref_bg_suppress,
            spark_keep_ref=[keep_val],
        )
        to["optimized_attention_override"] = ramp_attn
        patched.model_options["transformer_options"] = to
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, ramp_attn.wrapper)
        return io.NodeOutput(patched)
