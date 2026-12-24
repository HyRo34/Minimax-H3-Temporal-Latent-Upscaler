"""MiniMax H3 Latent Temporal Upscaler (De-Smear / De-Rope) custom nodes for ComfyUI."""
import copy
import gc
from itertools import accumulate
import json
import logging
import math
import os
import types
from pathlib import Path

import folder_paths
import torch
import torch.nn.functional as F
from comfy import model_management
import comfy.lora
import comfy.lora_convert
import comfy.patcher_extension
import comfy.utils
import comfy.weight_adapter as _weight_adapter
import comfy.context_windows
from comfy.nested_tensor import NestedTensor
from comfy_api.latest import ComfyExtension, io

from . import timeline as _timeline

TEMPORAL_MODELS = "h3_temporal_models"
SPATIAL_MODELS = "latent_upscale_models"
CATEGORY = "MiniMax H3/Temporal Upscaler"

folder_paths.folder_names_and_paths.setdefault(TEMPORAL_MODELS, ([], {".safetensors"}))
folder_paths.add_model_folder_path(TEMPORAL_MODELS, str(Path(folder_paths.models_dir) / TEMPORAL_MODELS))


def _pick_default_temporal_checkpoint(models):
    """Prefer the V3 4x desmear checkpoint, then V2, then V1, then newest desmear checkpoint, then stock v2."""
    if not models:
        return "none"
    for preferred in (
        "minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors",
        "minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors",
        "minimax_h3_temporal_upscaler_4x_desmear_v1_bf16.safetensors",
    ):
        if preferred in models:
            return preferred
    desmear = sorted((m for m in models if "desmear" in m.lower()), reverse=True)
    if desmear:
        return desmear[0]
    if "h3_temporal_v2_bf16.safetensors" in models:
        return "h3_temporal_v2_bf16.safetensors"
    return models[0]


def _is_h3_spatial_upscaler(path):
    """Inspect only the safetensors JSON header (<1 ms) to confirm a pure H3 24-ch spatial upscaler."""
    try:
        with open(path, "rb") as handle:
            header_len = int.from_bytes(handle.read(8), "little")
            if header_len <= 0 or header_len > 16 * 1024 * 1024:
                return False
            header = json.loads(handle.read(header_len).decode("utf-8"))
    except Exception:
        return False

    def _strip(key):
        for prefix in ("model.", "upscaler.", "module."):
            if key.startswith(prefix):
                return key[len(prefix):]
        return key

    meta = {_strip(k): v for k, v in header.items() if k != "__metadata__" and isinstance(v, dict)}
    conv_in = meta.get("conv_in.weight")
    conv_out = meta.get("conv_out.weight")
    if not conv_in or not conv_out or "in_blocks.1.dwconv.weight" not in meta:
        return False
    if "t_embed.0.weight" in meta:
        return False
    in_shape = conv_in.get("shape") or ()
    out_shape = conv_out.get("shape") or ()
    return len(in_shape) == 5 and in_shape[1] == 24 and len(out_shape) == 5 and out_shape[0] == 24


def _spatial_checkpoint_options():
    names = folder_paths.get_filename_list(SPATIAL_MODELS) if SPATIAL_MODELS in folder_paths.folder_names_and_paths else []
    models = [name for name in names if name.lower().endswith(".safetensors")]
    return ["auto", *models, "same_as_temporal"]


def _resolve_folder_file(folder, filename):
    """Resolve a ComfyUI model/LoRA path across Windows/Linux separators and optional subfolders."""
    raw = str(filename or "").strip()
    if not raw or raw == "none":
        raise FileNotFoundError(f"No file selected for '{folder}'.")
    path = folder_paths.get_full_path(folder, raw)
    if path:
        return path
    norm_os = raw.replace("\\", os.sep).replace("/", os.sep)
    path = folder_paths.get_full_path(folder, norm_os)
    if path:
        return path
    target_norm = raw.replace("\\", "/").lower()
    target_base = target_norm.rsplit("/", 1)[-1]
    candidates = folder_paths.get_filename_list(folder) if folder in folder_paths.folder_names_and_paths else []
    for cand in candidates:
        if cand.replace("\\", "/").lower() == target_norm:
            found = folder_paths.get_full_path(folder, cand)
            if found:
                return found
    base_matches = [cand for cand in candidates if cand.replace("\\", "/").rsplit("/", 1)[-1].lower() == target_base]
    if base_matches:
        found = folder_paths.get_full_path(folder, base_matches[0])
        if found:
            return found
    return folder_paths.get_full_path_or_raise(folder, norm_os)


def _resolve_spatial_checkpoint(selection):
    """Resolve a dedicated H3 spatial upscaler path, or (None, None) to use the temporal checkpoint."""
    choice = (selection or "auto").strip()
    if choice == "same_as_temporal":
        return None, None
    if choice != "auto":
        return _resolve_folder_file(SPATIAL_MODELS, choice), choice

    def _rank(name):
        low = name.lower()
        if "taomate" in low and ("upscal" in low or "refvsr" in low):
            score = 6
        elif "minimax" in low and "h3" in low:
            score = 4
        elif "h3" in low or "minimax" in low:
            score = 2
        else:
            score = 0
        if "upscal" in low or "spatial" in low:
            score += 1
        if "temporal" in low:
            score -= 5
        return (-score, low)

    spatial_names = folder_paths.get_filename_list(SPATIAL_MODELS) if SPATIAL_MODELS in folder_paths.folder_names_and_paths else []
    temporal_names = folder_paths.get_filename_list(TEMPORAL_MODELS) if TEMPORAL_MODELS in folder_paths.folder_names_and_paths else []
    candidates = [(SPATIAL_MODELS, name) for name in sorted(spatial_names, key=_rank) if name.lower().endswith(".safetensors")]
    candidates.extend((TEMPORAL_MODELS, name) for name in sorted(temporal_names, key=_rank) if name.lower().endswith(".safetensors"))
    for folder, name in candidates:
        full_path = folder_paths.get_full_path(folder, name)
        if full_path and _is_h3_spatial_upscaler(full_path):
            return full_path, name
    return None, None


def _video(samples):
    video = samples["samples"]
    if getattr(video, "is_nested", False) and hasattr(video, "unbind"):
        video = video.unbind()[0]
    if video.ndim != 5 or video.shape[1] != 24:
        raise ValueError("Expected an H3 video latent shaped [batch, 24, time, height, width].")
    if video.shape[2] < 2 or (video.shape[2] - 2) % 5:
        raise ValueError("The H3 source latent must have 5k+2 time tokens (17k+5 pixel frames).")
    return video


def _audio(samples):
    raw = samples["samples"]
    if getattr(raw, "is_nested", False) and hasattr(raw, "unbind"):
        parts = raw.unbind()
        if len(parts) > 1:
            return parts[1]
    return None


def _estimate_pass2_tokens(video, audio):
    vid_tokens = int(video.shape[2]) * ((int(video.shape[3]) + 1) // 2) * ((int(video.shape[4]) + 1) // 2)
    aud_tokens = int(audio.shape[-1]) if audio is not None else 0
    return vid_tokens + aud_tokens


def _latent_norm_preserving_unsharp(video, strength=0.0):
    """Apply a norm-preserving 2D spatial unsharp mask to a 24-ch H3 video latent [B, C, T, H, W].

    Preserves each spatial-temporal token's 24-D L2 norm so latents stay strictly on the H3 VAE manifold.
    """
    amount = float(strength or 0.0)
    if amount <= 1e-6 or video.ndim != 5 or video.shape[3] < 3 or video.shape[4] < 3:
        return video
    b, c, t, h, w = video.shape
    v = video.float().permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    orig_norm = v.norm(dim=1, keepdim=True).clamp_min(1e-6)
    kernel = torch.tensor(
        [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
        dtype=torch.float32,
        device=v.device,
    ) / 16.0
    kernel = kernel.view(1, 1, 3, 3).expand(c, 1, 3, 3)
    blur = F.conv2d(F.pad(v, (1, 1, 1, 1), mode="reflect"), kernel, groups=c)
    sharp = v + amount * (v - blur)
    sharp = sharp * (orig_norm / sharp.norm(dim=1, keepdim=True).clamp_min(1e-6))
    return sharp.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).to(dtype=video.dtype)


def _stretch_audio_latent(src_audio, holds, target_len):
    """Map Pass-1 audio latent tokens onto the dilated video clock via the hold map."""
    world_len = len(holds)
    dilated_len = sum(holds)
    src_len = src_audio.shape[-1]
    if src_len == target_len and all(hold == 1 for hold in holds):
        return src_audio.clone()
    holds_t = torch.tensor(holds, dtype=torch.float64)
    cum = torch.zeros(world_len + 1, dtype=torch.float64)
    cum[1:] = torch.cumsum(holds_t, dim=0)
    dil_frames = (torch.arange(target_len, dtype=torch.float64) + 0.5) * (dilated_len / float(target_len))
    idx = torch.searchsorted(cum[1:].contiguous(), dil_frames, right=True).clamp(0, world_len - 1)
    frac = (dil_frames - cum[idx]) / holds_t[idx].clamp_min(1.0)
    src_frames = idx.to(torch.float64) + frac
    src_pos = (src_frames * (src_len / float(world_len)) - 0.5).clamp(0.0, float(src_len - 1))
    lo = torch.floor(src_pos).to(torch.long)
    hi = (lo + 1).clamp(max=src_len - 1)
    weight = (src_pos - lo.to(torch.float64)).to(device=src_audio.device, dtype=src_audio.dtype)
    lo_dev = lo.to(src_audio.device)
    hi_dev = hi.to(src_audio.device)
    return src_audio.index_select(-1, lo_dev).lerp(src_audio.index_select(-1, hi_dev), weight)


def _step_motion_scores(diff_map):
    """Return (sustained, burst, is_cut) motion scores from a spatial L2 latent-delta map."""
    flat = diff_map.flatten()
    q25 = float(torch.quantile(flat, 0.25))
    q50 = float(torch.quantile(flat, 0.50))
    q98 = float(torch.quantile(flat, 0.98))
    q995 = float(torch.quantile(flat, 0.995))
    is_cut = (q25 >= 0.72 and q50 >= 0.85 and q50 >= 0.68 * max(q98, 1e-6))
    floor = min(q50, 0.38)
    sustained = max(0.0, q98 - floor)
    burst = max(sustained, 0.80 * sustained + 0.20 * max(0.0, q995 - floor))
    return sustained, burst, is_cut


def _auto_block_metrics(video):
    """Measure per-block sustained foreground motion, peak burst, and global mean velocity."""
    vid = video.detach().float()
    token_count = vid.shape[2]
    world_len = (token_count - 2) // 5 * 17 + 5
    block_count = (token_count - 2) // 5 + 1
    sustained_lists = [[] for _ in range(block_count)]
    burst_lists = [[] for _ in range(block_count)]
    internal_gmeans = [0.0] * block_count
    seam_gmeans = [[] for _ in range(block_count)]

    for block_idx in range(block_count - 1):
        base = 5 * block_idx
        diff_4f = (vid[:, :, base + 2:base + 5] - vid[:, :, base + 1:base + 4]).pow(2).mean(dim=1).sqrt()
        step_means = []
        for step in range(3):
            sust, burst, is_cut = _step_motion_scores(diff_4f[:, step])
            if is_cut:
                continue
            sustained_lists[block_idx].append(sust)
            burst_lists[block_idx].append(burst)
            step_means.append(float(diff_4f[:, step].mean()))
        internal_gmeans[block_idx] = (sum(step_means) / len(step_means)) if step_means else 0.0

    for block_idx in range(1, block_count):
        base = 5 * block_idx
        diff_seam = (vid[:, :, base + 1:base + 2] - vid[:, :, base - 1:base]).pow(2).mean(dim=1).sqrt() * (4.0 / 5.0)
        seam_sust, seam_burst, seam_is_cut = _step_motion_scores(diff_seam)
        if seam_is_cut:
            continue
        seam_mean = float(diff_seam.mean())
        if block_idx < block_count - 1:
            prev_tail = sustained_lists[block_idx - 1][-1] if sustained_lists[block_idx - 1] else 0.0
            next_head = sustained_lists[block_idx][0] if sustained_lists[block_idx] else 0.0
            denom = max(prev_tail, next_head) + 0.08
            w_prev = min(1.0, (prev_tail + 0.08) / denom)
            w_next = min(1.0, (next_head + 0.08) / denom)
            sustained_lists[block_idx - 1].append(seam_sust * w_prev)
            burst_lists[block_idx - 1].append(seam_burst * w_prev)
            seam_gmeans[block_idx - 1].append(seam_mean * w_prev)
            sustained_lists[block_idx].append(seam_sust * w_next)
            burst_lists[block_idx].append(seam_burst * w_next)
            seam_gmeans[block_idx].append(seam_mean * w_next)
        else:
            sustained_lists[block_idx - 1].append(seam_sust)
            burst_lists[block_idx - 1].append(seam_burst)
            seam_gmeans[block_idx - 1].append(seam_mean)
            sustained_lists[block_idx].append(seam_sust)
            burst_lists[block_idx].append(seam_burst)
            internal_gmeans[block_idx] = seam_mean

    if block_count == 1:
        if token_count >= 2:
            diff_tail = (vid[:, :, 1:2] - vid[:, :, 0:1]).pow(2).mean(dim=1).sqrt() * (4.0 / 2.5)
            tail_sust, tail_burst, tail_is_cut = _step_motion_scores(diff_tail)
            if not tail_is_cut:
                sustained_lists[0].append(tail_sust)
                burst_lists[0].append(tail_burst)
                internal_gmeans[0] = float(diff_tail.mean())
        else:
            return world_len, [0.0], [0.0], [0.0]

    scores, peak_steps, global_means = [], [], []
    for block_idx in range(block_count):
        s_sorted = sorted(sustained_lists[block_idx], reverse=True)
        b_sorted = sorted(burst_lists[block_idx], reverse=True)
        if len(s_sorted) >= 2:
            scores.append(0.60 * s_sorted[0] + 0.40 * s_sorted[1])
        elif s_sorted:
            scores.append(s_sorted[0])
        else:
            scores.append(0.0)
        peak_steps.append(b_sorted[0] if b_sorted else 0.0)
        if seam_gmeans[block_idx]:
            seam_avg = sum(seam_gmeans[block_idx]) / len(seam_gmeans[block_idx])
            global_means.append(0.75 * internal_gmeans[block_idx] + 0.25 * seam_avg)
        else:
            global_means.append(internal_gmeans[block_idx])
    return world_len, scores, peak_steps, global_means


def _auto_motion_windows(video, abs_thresh=0.72, rel_ratio=0.65):
    """Detect high-motion 17-frame H3 blocks directly in latent space without VAE decode."""
    world_len, scores, peak_steps, global_means = _auto_block_metrics(video)
    clip_sust_peak = max(scores) if scores else 0.0
    gate = max(abs_thresh, clip_sust_peak * rel_ratio)
    burst_gate = max(0.84, gate + 0.10)
    windows = []
    last_block = len(scores) - 1
    for block_idx, (score, peak_step, gmean) in enumerate(zip(scores, peak_steps, global_means)):
        is_short_tail = block_idx == last_block and (world_len - block_idx * 17) <= 5
        score_gate = max(gate, 0.55) if is_short_tail else gate
        peak_gate = max(burst_gate, 0.85) if is_short_tail else burst_gate
        gmean_hit = gmean >= (1.05 if is_short_tail else 0.90)
        if score >= score_gate or peak_step >= peak_gate or gmean_hit:
            start = block_idx * 17
            end = min(world_len, (block_idx + 1) * 17)
            if windows and windows[-1][1] == start:
                windows[-1] = (windows[-1][0], end)
            else:
                windows.append((start, end))
    return windows, [round(s, 3) for s in scores], round(gate, 3)


def _auto_adaptive_block_dilations(
    video, low_thresh=0.72, high_thresh=0.87, rel_ratio=0.65, max_dilation=4, mid_thresh=0.82, max_avg_dilation=2.40
):
    """Assign 1x (calm), 2x (moderate), 3x (fast), and optionally 4x (extreme) per 17-frame block."""
    world_len, scores, peak_steps, global_means = _auto_block_metrics(video)
    clip_sust_peak = max(scores) if scores else 0.0
    low_gate = max(low_thresh, clip_sust_peak * rel_ratio)
    if max_dilation >= 4:
        mid_base = 0.82 if mid_thresh is None else mid_thresh
        mid_gate = max(mid_base, low_gate + 0.08)
        high_gate = max(high_thresh, mid_gate + 0.05)
    else:
        mid_gate = None
        high_gate = max(high_thresh, low_gate + 0.10)

    block_dilations, windows = [], []
    last_block = len(scores) - 1
    for block_idx, (score, peak_step, gmean) in enumerate(zip(scores, peak_steps, global_means)):
        is_short_tail = block_idx == last_block and (world_len - block_idx * 17) <= 5
        score_low = max(low_gate, 0.55) if is_short_tail else low_gate
        gmean_low = 1.05 if is_short_tail else 0.90
        if max_dilation >= 4:
            peak_mid = max(mid_gate, 0.75) if is_short_tail else mid_gate
            peak_high = max(high_gate, 0.92) if is_short_tail else high_gate
            gmean_mid = 1.18 if is_short_tail else 1.05
            gmean_high = 1.32 if is_short_tail else 1.20
            if peak_step >= peak_high or gmean >= gmean_high:
                dil = 4
            elif peak_step >= peak_mid or gmean >= gmean_mid:
                dil = 3
            elif score >= score_low or gmean >= gmean_low:
                dil = 2
            else:
                dil = 1
        else:
            peak_high = max(high_gate, 0.85) if is_short_tail else high_gate
            gmean_high = 1.25 if is_short_tail else 1.10
            if peak_step >= peak_high or gmean >= gmean_high:
                dil = 3
            elif score >= score_low or gmean >= gmean_low:
                dil = 2
            else:
                dil = 1
        block_dilations.append(dil)

    if max_avg_dilation is not None and len(block_dilations) >= 4:
        block_weights = [
            min(world_len, (idx + 1) * 17) - idx * 17
            for idx in range(len(block_dilations))
        ]
        max_dilated_frames = max(world_len, int(round(world_len * float(max_avg_dilation))))
        # Protect the top peak 4x bursts so budget trimming trims moderate blocks first
        ranked_4x = sorted(
            [idx for idx, d in enumerate(block_dilations) if d >= 4],
            key=lambda idx: (peak_steps[idx], scores[idx]),
            reverse=True,
        )
        protected = set(ranked_4x[:2])
        while sum(d * w for d, w in zip(block_dilations, block_weights)) > max_dilated_frames:
            chosen = None
            weak_2x = [
                idx for idx, d in enumerate(block_dilations)
                if d == 2 and idx not in protected and (mid_gate is None or peak_steps[idx] < mid_gate)
            ]
            if weak_2x:
                chosen = min(weak_2x, key=lambda idx: (peak_steps[idx], scores[idx]))
            else:
                high_cands = [idx for idx, d in enumerate(block_dilations) if d >= 3 and idx not in protected]
                if high_cands:
                    chosen = min(high_cands, key=lambda idx: (peak_steps[idx], scores[idx]))
                else:
                    rem_2x = [idx for idx, d in enumerate(block_dilations) if d == 2 and idx not in protected]
                    if rem_2x:
                        chosen = min(rem_2x, key=lambda idx: (peak_steps[idx], scores[idx]))
                    else:
                        any_dil = [idx for idx, d in enumerate(block_dilations) if d > 1]
                        if any_dil:
                            chosen = min(any_dil, key=lambda idx: (peak_steps[idx], scores[idx]))
            if chosen is None:
                break
            block_dilations[chosen] -= 1

    windows = []
    for block_idx, dil in enumerate(block_dilations):
        if dil > 1:
            start = block_idx * 17
            end = min(world_len, (block_idx + 1) * 17)
            if windows and windows[-1][1] == start:
                windows[-1] = (windows[-1][0], end)
            else:
                windows.append((start, end))

    gates = (
        (round(low_gate, 3), round(mid_gate, 3), round(high_gate, 3))
        if mid_gate is not None
        else (round(low_gate, 3), round(high_gate, 3))
    )
    return block_dilations, windows, [round(s, 3) for s in scores], gates


def _parse_manual_ranges(value, length):
    text = (value or "").strip()
    if not text:
        return []
    if text.lower() == "all":
        return [(0, length)]
    try:
        windows = sorted(tuple(int(part) for part in span.split("-")) for span in text.split(","))
    except ValueError as error:
        raise ValueError("manual_ranges must be comma-separated 'start-end' spans such as '17-51', or 'all'.") from error
    for window in windows:
        if len(window) != 2:
            raise ValueError("Each range in manual_ranges must be formatted as 'start-end'.")
        start, end = window
        if not 0 <= start < end <= length:
            raise ValueError(f"Range {start}-{end} is outside the {length}-frame source clip.")
    return windows


def _target_latent_hw(video, spatial_scale):
    scale = float(spatial_scale or 1.0)
    h, w = int(video.shape[-2]), int(video.shape[-1])
    if scale <= 1.0:
        return (h, w)
    # MiniMax H3 patches 2x2 latent cells (32px pixel multiple), so latent H/W must stay even.
    th = max(2, int(round(h * scale / 2.0)) * 2)
    tw = max(2, int(round(w * scale / 2.0)) * 2)
    return (th, tw)


def _block_holds(length, windows, dilation):
    holds = [1] * length
    for start, end in windows:
        first_block = start // 17 * 17
        last_block = min(length, ((end - 1) // 17 + 1) * 17)
        for frame in range(first_block, last_block):
            holds[frame] = dilation
    return holds


def _resolve_four_x_method(four_x_method, loaded_resizer=None, checkpoint_path=None):
    method = (four_x_method or "auto").strip().lower()
    if method in ("native_4x", "cascaded_2x2"):
        return method
    if loaded_resizer is not None and bool(getattr(loaded_resizer[0].model, "native_4x", False)):
        return "native_4x"
    if checkpoint_path and str(checkpoint_path).lower().endswith(".safetensors"):
        try:
            from safetensors import safe_open

            with safe_open(str(checkpoint_path), framework="pt", device="cpu") as sf:
                meta = sf.metadata() or {}
            if str(meta.get("native_4x", "")).strip().lower() in ("1", "true", "yes"):
                return "native_4x"
        except Exception:
            pass
    return "cascaded_2x2"


def _parse_rf_steps(rf_steps):
    """Normalize node rf_steps combo values into None (auto) or an integer step count."""
    if rf_steps is None:
        return None
    if isinstance(rf_steps, int):
        return max(0, rf_steps)
    raw = str(rf_steps).strip().lower()
    if not raw or raw == "auto":
        return None
    if raw.startswith("0"):
        return 0
    return max(0, int(raw.split()[0]))


def _block_initialize(source, latent, checkpoint_path, block_dilations, world_len,
                      spatial_scale=1.0, target_hw=None, loaded_resizer=None, four_x_method="auto", rf_steps=None):
    from .temporal_checkpoint import expand_video, load_resizer

    count = source.shape[2]
    device = model_management.get_torch_device()
    needed_dilations = sorted({dil for dil in block_dilations if dil > 1})
    needs_base_spatial = spatial_scale > 1.0 and target_hw is not None and any(dil == 1 for dil in block_dilations)
    owns_resizer = loaded_resizer is None and (bool(needed_dilations) or needs_base_spatial)
    if owns_resizer:
        loaded_resizer = load_resizer(checkpoint_path, device)
    eff_four_x = _resolve_four_x_method(four_x_method, loaded_resizer=loaded_resizer, checkpoint_path=checkpoint_path)

    uniform_by_dil = {}
    slice_offset_by_dil = {}
    block_count = len(block_dilations)
    for dil in needed_dilations:
        matching = [idx for idx, d in enumerate(block_dilations) if d == dil]
        s_blk = max(0, matching[0] - 1)
        e_blk = min(block_count - 1, matching[-1] + 1)
        if s_blk == 0 and e_blk == block_count - 1:
            sub_src = source
            sub_world_len = world_len
            tok_offset = 0
        else:
            t0 = 5 * s_blk
            t1 = count if e_blk == block_count - 1 else 5 * (e_blk + 1) + 2
            sub_src = source[:, :, t0:t1]
            sub_world_len = (sub_src.shape[2] - 2) // 5 * 17 + 5
            tok_offset = t0

        _, _, _, uniform_count, _ = _timeline.temporal_insert_map([dil] * sub_world_len)
        if dil == 4 and eff_four_x == "cascaded_2x2":
            _, _, _, half_count, _ = _timeline.temporal_insert_map([2] * sub_world_len)
            half = expand_video(sub_src, half_count, 2, checkpoint_path, device, _timeline, loaded=loaded_resizer)
            uniform_by_dil[dil] = expand_video(
                half, uniform_count, 2, checkpoint_path, device, _timeline,
                spatial_scale=spatial_scale, target_hw=target_hw, loaded=loaded_resizer,
                rf_steps=rf_steps,
            )
        elif dil == 4 and eff_four_x == "native_4x":
            uniform_by_dil[dil] = expand_video(
                sub_src, uniform_count, 4, checkpoint_path, device, _timeline,
                spatial_scale=spatial_scale, target_hw=target_hw, loaded=loaded_resizer,
                t_embed_max=3.0, rf_steps=rf_steps,
            )
        else:
            uniform_by_dil[dil] = expand_video(
                sub_src, uniform_count, dil, checkpoint_path, device, _timeline,
                spatial_scale=spatial_scale, target_hw=target_hw, loaded=loaded_resizer,
                rf_steps=rf_steps,
            )
        slice_offset_by_dil[dil] = tok_offset

    if needs_base_spatial:
        base_video = expand_video(
            source, count, 1.0, checkpoint_path, device, _timeline,
            spatial_scale=spatial_scale, target_hw=target_hw, loaded=loaded_resizer,
        )
    else:
        base_video = source

    pieces = []
    for block_idx, token in enumerate(range(0, count, 5)):
        dil = block_dilations[block_idx]
        if dil > 1:
            uniform_vid = uniform_by_dil[dil]
            local_tok = token - slice_offset_by_dil[dil]
            first = local_tok * dil
            end = first + 5 * dil if token + 5 < count else uniform_vid.shape[2]
            pieces.append(uniform_vid[:, :, first:end])
        else:
            pieces.append(base_video[:, :, token:token + 5])

    expanded, audio = latent["samples"].unbind()
    video = torch.cat(pieces, dim=2)
    if video.shape[2] != expanded.shape[2]:
        raise RuntimeError("The block timeline and checkpoint token count differ.")
    return NestedTensor((video, audio)), base_video, eff_four_x


def _apply_block_mask(base_video, latent, holds, spatial_scale=1.0):
    """Denoise every token inside dilated blocks; keep untouched 1x blocks frozen at 1.0x spatial."""
    _, audio_mask = latent["noise_mask"].unbind()
    video, audio = latent["samples"].unbind()
    video_mask = torch.zeros_like(video[:, :1])
    if spatial_scale > 1.0:
        video_mask.fill_(1.0)
    else:
        frame_map = [frame for frame, hold in enumerate(holds) for _ in range(hold)]
        for token, (first, last) in enumerate(_timeline._token_frame_spans(video.shape[2])):
            support = frame_map[first:last + 1]
            if any(holds[frame] > 1 for frame in support):
                video_mask[:, :, token] = 1.0
            if first == last and support[0] % 17 == 0:
                native = support[0] // 17 * 5
                video[:, :, token] = base_video[:, :, native]
                if (
                    support[0] == 0
                    or (support[0] > 0 and holds[support[0] - 1] == 1)
                    or holds[support[0]] == 1
                ):
                    video_mask[:, :, token] = 0.0
    latent["samples"] = NestedTensor((video, audio))
    latent["noise_mask"] = NestedTensor((video_mask, audio_mask))


class MiniMaxH3TemporalUpscaler(io.ComfyNode):
    """Adaptive 1x/2x/3x/4x MiniMax H3 latent temporal upscaler (de-smear) with optional spatial upscale."""

    MOTION_MODES = [
        "auto_adaptive_4x (1x/2x/3x/4x)",
        "auto_adaptive_4x_bursts (1x/2x/3x/4x, fast 10s)",
        "auto_adaptive (1x/2x/3x)",
        "auto_2x",
        "auto_3x",
        "auto_4x",
        "full_2x",
        "full_3x",
        "full_4x",
        "off (spatial only)",
        "manual",
    ]

    @classmethod
    def define_schema(cls):
        models = folder_paths.get_filename_list(TEMPORAL_MODELS)
        default_ckpt = _pick_default_temporal_checkpoint(models)
        return io.Schema(
            node_id="MiniMaxH3TemporalUpscaler",
            display_name="MiniMax H3 Temporal Upscaler (De-Smear)",
            category=CATEGORY,
            description=(
                "Detects fast-motion 17-frame MiniMax H3 blocks directly in latent space, applies adaptive "
                "1x/2x/3x/4x native temporal upscaling to eliminate 4x temporal compression smearing and roping, "
                "stretches Pass-1 audio to stay lip-sync locked, and optionally performs spatial upscaling."
            ),
            inputs=[
                io.Latent.Input("samples"),
                io.Conditioning.Input("conditioning"),
                io.Combo.Input(
                    "checkpoint",
                    options=models or ["none"],
                    default=default_ckpt,
                    tooltip="Temporal latent upscaler in models/h3_temporal_models/ (recommended: minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors).",
                ),
                io.Combo.Input(
                    "motion_mode",
                    options=cls.MOTION_MODES,
                    default="auto_adaptive_4x (1x/2x/3x/4x)",
                    tooltip=(
                        "auto_adaptive_4x: 1x calm (auto-skip) / 2x moderate / 3x fast / 4x extreme bursts. "
                        "auto_adaptive: 1x/2x/3x. auto_2x/3x/4x: uniform on hot blocks. "
                        "full_2x/3x/4x: whole clip (best for fast global camera pans). manual: use manual_ranges."
                    ),
                ),
                io.Float.Input(
                    "spatial_scale",
                    default=1.0,
                    min=1.0,
                    max=4.0,
                    step=0.05,
                    tooltip="1.0 = same-resolution temporal repair; 1.5 = 1.5x; 2.0 = 768p (1344x768 from 672x384); 2.85 = 1080p (1920x1088); up to 4.0 = 4x spatial (supported by TaoMate-RefVSR-upsampler).",
                ),
                io.Combo.Input(
                    "spatial_checkpoint",
                    options=_spatial_checkpoint_options(),
                    default="auto",
                    optional=True,
                    tooltip="Spatial upscaler used when spatial_scale > 1.0 (e.g. TaoMate-RefVSR-upsampler.safetensors or minimax_h3_latent_upscaler_3d_fp16.safetensors in models/latent_upscale_models/). 'auto' picks an installed H3 spatial upscaler and falls back to checkpoint.",
                ),
                io.String.Input(
                    "manual_ranges",
                    default="",
                    optional=True,
                    tooltip="Used when motion_mode='manual' (e.g. '4x:17-51' or '17-51'), or optional threshold override (e.g. '0.45,0.65,0.82' for auto_adaptive_4x).",
                ),
                io.Combo.Input(
                    "four_x_method",
                    options=["auto", "native_4x", "cascaded_2x2"],
                    default="auto",
                    optional=True,
                    tooltip="'auto' uses single-pass native_4x on V1/V2/V3 native-4x checkpoints and cascaded_2x2 on legacy 2x/3x checkpoints.",
                ),
                io.Float.Input(
                    "latent_sharpen",
                    default=0.0,
                    min=0.0,
                    max=0.6,
                    step=0.02,
                    optional=True,
                    tooltip="Norm-preserving 2D latent unsharp mask applied after upscaling (0.0 = off for Pass 2; 0.12-0.16 for 2-step Pass-3 polish; 0.20-0.22 for 1-step Pass-3 polish).",
                ),
                io.Vae.Input(
                    "vae",
                    optional=True,
                    tooltip="Optional video VAE used to re-encode full-resolution first_frame / last_frame keyframes directly at Pass-3 target resolution (gives +4 dB I2V/FL2V fidelity vs upscaling Pass-1 384p keyframe latents).",
                ),
                io.Image.Input(
                    "first_frame",
                    optional=True,
                    tooltip="Optional full-resolution I2V/FL2V first frame (or Ref2V <Picture 1>) to re-encode directly at Pass-3 HD resolution (requires vae).",
                ),
                io.Image.Input(
                    "last_frame",
                    optional=True,
                    tooltip="Optional full-resolution FL2V last frame (or Ref2V <Picture 2>) to re-encode directly at Pass-3 HD resolution (requires vae).",
                ),
                io.Latent.Input(
                    "guide_latent",
                    optional=True,
                    tooltip="Optional guide video (or AV) latent to dilate onto the exact same hold_map and spatial_scale as samples so latent guides stay frame-locked.",
                ),
                io.String.Input(
                    "hold_map_override",
                    default="",
                    optional=True,
                    tooltip="Optional hold_map JSON from another MiniMax H3 Temporal Upscaler to force the exact same dilation schedule on a separate latent.",
                ),
                io.Image.Input(
                    "ref_image_3",
                    optional=True,
                    tooltip="Optional full-resolution Ref2V <Picture 3> to re-encode directly at Pass-3 HD resolution (requires vae).",
                ),
                io.Combo.Input(
                    "rf_steps",
                    options=["auto", "0 (deterministic)", "1", "2"],
                    default="auto",
                    optional=True,
                    tooltip="Rectified-flow refinement steps for V3-B RF checkpoints ('auto' uses checkpoint metadata; ignored on deterministic stock/V1/V2/V3-A checkpoints).",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="samples"),
                io.Conditioning.Output(display_name="conditioning"),
                io.String.Output(display_name="hold_map"),
                io.Int.Output(display_name="expanded_frames"),
                io.String.Output(display_name="report"),
                io.Latent.Output(display_name="dilated_guide"),
            ],
        )

    @classmethod
    def _dilate_video_tensor(
        cls, vid, sub_holds, checkpoint_path, spatial_path, use_decoupled_spatial,
        spatial_scale, target_hw, device, four_x_method, shared_resizer, rf_steps=None,
    ):
        """Dilate an auxiliary/guide video latent tensor onto sub_holds and target_hw using the same resizer."""
        from .temporal_checkpoint import expand_video, load_resizer

        t_g = int(vid.shape[2])
        g_needs_temporal = any(int(h) > 1 for h in sub_holds) if sub_holds else False
        g_needs_spatial = target_hw is not None and tuple(vid.shape[3:]) != target_hw
        if not g_needs_temporal and not g_needs_spatial:
            return vid, shared_resizer

        if t_g == 1:
            if not g_needs_spatial:
                return vid, shared_resizer
            ckpt = spatial_path if use_decoupled_spatial else checkpoint_path
            if shared_resizer is None:
                shared_resizer = load_resizer(ckpt, device)
            has_t = bool(getattr(shared_resizer[0].model, "has_temporal", True))
            inp = vid.repeat(1, 1, 5, 1, 1) if has_t else vid
            up = expand_video(
                inp, inp.shape[2], 1.0, ckpt, device, _timeline,
                spatial_scale=spatial_scale, target_hw=target_hw, loaded=shared_resizer,
            )
            return (up[:, :, 2:3].contiguous() if has_t else up[:, :, :1].contiguous()), shared_resizer

        if (t_g - 2) % 5 == 0 and sub_holds:
            g_world_len = (t_g - 2) // 5 * 17 + 5
            if len(sub_holds) >= g_world_len:
                g_holds = [int(h) for h in sub_holds[:g_world_len]]
            else:
                g_holds = [int(h) for h in sub_holds] + [int(sub_holds[-1])] * (g_world_len - len(sub_holds))
            g_blocks = (t_g - 2) // 5 + 1
            g_block_dils = [g_holds[min(b * 17, g_world_len - 1)] for b in range(g_blocks)]
            g_out, _, _, _ = _timeline.insert_temporal_latent(
                {"samples": vid}, json.dumps({"world_len": g_world_len, "holds": g_holds})
            )
            cur_vid = vid
            if checkpoint_path is not None and (g_needs_temporal or (g_needs_spatial and not use_decoupled_spatial)):
                if use_decoupled_spatial:
                    g_res, _, _ = _block_initialize(
                        vid, g_out, checkpoint_path, g_block_dils, g_world_len,
                        spatial_scale=1.0, target_hw=None, loaded_resizer=None, four_x_method=four_x_method,
                        rf_steps=rf_steps,
                    )
                else:
                    if shared_resizer is None:
                        shared_resizer = load_resizer(checkpoint_path, device)
                    g_res, _, _ = _block_initialize(
                        vid, g_out, checkpoint_path, g_block_dils, g_world_len,
                        spatial_scale=spatial_scale if g_needs_spatial else 1.0,
                        target_hw=target_hw if g_needs_spatial else None,
                        loaded_resizer=shared_resizer, four_x_method=four_x_method,
                        rf_steps=rf_steps,
                    )
                cur_vid = g_res.unbind()[0] if isinstance(g_res, NestedTensor) else g_res
            elif not g_needs_temporal:
                cur_vid = vid
            else:
                cur_vid = _video(g_out)
            if g_needs_spatial and use_decoupled_spatial:
                if shared_resizer is None:
                    shared_resizer = load_resizer(spatial_path, device)
                cur_vid = expand_video(
                    cur_vid, cur_vid.shape[2], 1.0, spatial_path, device, _timeline,
                    spatial_scale=spatial_scale, target_hw=target_hw, loaded=shared_resizer,
                )
            return cur_vid, shared_resizer

        # Non-grid fallback: trilinearly align temporal length & spatial resolution safely
        tgt_t = t_g
        if g_needs_temporal and sub_holds:
            scale_t = float(sum(sub_holds)) / float(max(1, len(sub_holds)))
            tgt_t = max(2, int(round(t_g * scale_t)))
        tgt_h = target_hw[0] if g_needs_spatial else int(vid.shape[3])
        tgt_w = target_hw[1] if g_needs_spatial else int(vid.shape[4])
        aligned = F.interpolate(vid.float(), size=(tgt_t, tgt_h, tgt_w), mode="trilinear", align_corners=False).to(vid.dtype)
        return aligned, shared_resizer

    @classmethod
    def execute(cls, samples, conditioning, checkpoint, motion_mode="auto_adaptive_4x (1x/2x/3x/4x)",
                spatial_scale=1.0, spatial_checkpoint="auto", manual_ranges="", four_x_method="auto",
                latent_sharpen=0.0, vae=None, first_frame=None, last_frame=None,
                guide_latent=None, hold_map_override="", ref_image_3=None, rf_steps="auto"):
        parsed_rf_steps = _parse_rf_steps(rf_steps)
        video = _video(samples)
        src_audio = _audio(samples)
        world_len = (video.shape[2] - 2) // 5 * 17 + 5
        block_count = (video.shape[2] - 2) // 5 + 1
        extra = (manual_ranges or "").strip()

        detector_note = None
        block_dilations = None
        windows = []
        dilation = 1
        override_holds = None
        if isinstance(hold_map_override, str) and hold_map_override.strip().startswith("{"):
            try:
                ov_data = json.loads(hold_map_override)
                if isinstance(ov_data, dict) and ov_data.get("holds"):
                    ov_h = [max(1, int(h)) for h in ov_data["holds"]]
                    if len(ov_h) == world_len:
                        override_holds = ov_h
                        detector_note = f"Hold-map override ({len(ov_h)}f -> {sum(ov_h)}f)."
            except (json.JSONDecodeError, TypeError, ValueError):
                override_holds = None

        if override_holds is not None:
            block_dilations = [override_holds[min(b * 17, world_len - 1)] for b in range(block_count)]
            dilation = max(block_dilations) if block_dilations else 1
        elif motion_mode in (
            "auto_adaptive_4x (1x/2x/3x/4x)",
            "auto_adaptive_4x_bursts (1x/2x/3x/4x, fast 10s)",
            "auto_adaptive (1x/2x/3x)",
        ):
            max_dil = 4 if "4x" in motion_mode else 3
            is_bursts = "bursts" in motion_mode
            low_thresh = 0.76 if is_bursts else 0.72
            mid_thresh = (0.85 if is_bursts else 0.82) if max_dil >= 4 else None
            high_thresh = (0.88 if is_bursts else 0.87) if max_dil >= 4 else 0.84
            max_avg_dil = 1.85 if is_bursts else 2.40
            if extra:
                parts = [p.strip() for p in extra.split(",") if p.strip()]
                try:
                    if len(parts) >= 1:
                        low_thresh = float(parts[0])
                    if max_dil >= 4:
                        if len(parts) == 2:
                            high_thresh = float(parts[1])
                            mid_thresh = round(0.5 * (low_thresh + high_thresh), 3)
                        elif len(parts) >= 3:
                            mid_thresh = float(parts[1])
                            high_thresh = float(parts[2])
                    elif len(parts) >= 2:
                        high_thresh = float(parts[1])
                except ValueError as err:
                    raise ValueError("Threshold overrides must be numbers like '0.45,0.65,0.82'.") from err
            block_dilations, windows, block_scores, gates = _auto_adaptive_block_dilations(
                video,
                low_thresh=low_thresh,
                mid_thresh=mid_thresh,
                high_thresh=high_thresh,
                max_dilation=max_dil,
                max_avg_dilation=max_avg_dil,
            )
            dilation = max(block_dilations) if block_dilations else 1
            if max_dil >= 4:
                detector_note = (
                    f"Adaptive detector (2x>={gates[0]}, 3x>={gates[1]}, 4x>={gates[2]}, scores={block_scores}): "
                    f"per-block dilations={block_dilations}."
                )
            else:
                detector_note = (
                    f"Adaptive detector (2x>={gates[0]}, 3x>={gates[1]}, scores={block_scores}): "
                    f"per-block dilations={block_dilations}."
                )
        elif motion_mode in ("auto_2x", "auto_3x", "auto_4x"):
            dilation = int(motion_mode[-2])
            abs_thresh = 0.72
            if extra:
                try:
                    abs_thresh = float(extra)
                except ValueError as err:
                    raise ValueError("auto_2x/3x/4x threshold override must be a float such as '0.45'.") from err
            windows, block_scores, gate = _auto_motion_windows(video, abs_thresh=abs_thresh)
            detector_note = (
                f"Auto detector (gate={gate}, scores={block_scores}): "
                + (f"selected {windows}." if windows else "no high-motion blocks detected (1x passthrough).")
            )
        elif motion_mode in ("full_2x", "full_3x", "full_4x"):
            dilation = int(motion_mode[-2])
            windows = [(0, world_len)]
        elif motion_mode == "off (spatial only)":
            dilation = 1
            windows = []
        else:
            dilation = 4
            if extra.lower().startswith(("4x:", "4×:")):
                dilation = 4
                extra = extra.split(":", 1)[1].strip()
            elif extra.lower().startswith(("3x:", "3×:")):
                dilation = 3
                extra = extra.split(":", 1)[1].strip()
            elif extra.lower().startswith(("2x:", "2×:")):
                dilation = 2
                extra = extra.split(":", 1)[1].strip()
            windows = _parse_manual_ranges(extra or "all", world_len)

        if override_holds is not None:
            holds = override_holds
        elif block_dilations is not None:
            holds = []
            for block_idx, dil in enumerate(block_dilations):
                holds.extend([dil] * min(17, world_len - block_idx * 17))
        else:
            holds = _block_holds(world_len, windows, dilation) if dilation > 1 else [1] * world_len
            block_dilations = [holds[min(block_idx * 17, world_len - 1)] for block_idx in range(block_count)]

        needs_temporal = any(h > 1 for h in holds)
        spatial_scale = float(spatial_scale or 1.0)
        target_hw = _target_latent_hw(video, spatial_scale)
        if target_hw == (int(video.shape[-2]), int(video.shape[-1])):
            target_hw = None
        needs_spatial = spatial_scale > 1.0 and target_hw is not None
        spatial_path, spatial_name = _resolve_spatial_checkpoint(spatial_checkpoint) if needs_spatial else (None, None)

        # Fast-path 1x calm passthrough -> Pass 2 auto-skips in 0 steps
        if not needs_temporal and not needs_spatial:
            zero_v = torch.zeros_like(video[:, :1])
            if src_audio is not None:
                aud_out = src_audio
                zero_a = torch.zeros_like(src_audio)
            else:
                aud_out = torch.zeros(
                    video.shape[0], 32, 2, _timeline._audio_latent_t(world_len),
                    device=video.device, dtype=video.dtype,
                )
                zero_a = torch.zeros_like(aud_out)
            passthrough = dict(samples)
            passthrough["samples"] = NestedTensor((video, aud_out))
            passthrough["noise_mask"] = NestedTensor((zero_v, zero_a))
            est_tokens = _estimate_pass2_tokens(video, aud_out)
            used = json.dumps({"holds": holds, "world_len": world_len, "spatial_scale": 1.0})
            report = (
                (detector_note + "\n" if detector_note else "")
                + f"Calm 1x passthrough ({world_len}f, ~{est_tokens:,} AV tokens): Pass 2 auto-skips in 0 steps."
            )
            logging.info("[MiniMaxH3TemporalUpscaler] %s", report.splitlines()[0])
            return io.NodeOutput(passthrough, conditioning, used, world_len, report, guide_latent)

        if needs_temporal and checkpoint == "none":
            raise ValueError(
                "No temporal upscaler checkpoint found. Place minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors "
                "in ComfyUI/models/h3_temporal_models/ and refresh."
            )
        if needs_spatial and checkpoint == "none" and spatial_path is None:
            raise ValueError(
                "spatial_scale > 1.0 requires a spatial upscaler in ComfyUI/models/latent_upscale_models/ "
                "or a temporal+spatial checkpoint in ComfyUI/models/h3_temporal_models/."
            )

        holds_json = json.dumps({"world_len": world_len, "holds": holds})
        output, _, used, report = _timeline.insert_temporal_latent({"samples": video}, holds_json)
        holds = json.loads(used)["holds"]
        _, expanded, _, _, _ = _timeline.temporal_insert_map(holds)
        video_mask, audio_mask = output["noise_mask"].unbind()

        if src_audio is not None:
            exp_vid, exp_aud = output["samples"].unbind()
            stretched_audio = _stretch_audio_latent(src_audio, holds, exp_aud.shape[-1]).to(exp_aud)
            output["samples"] = NestedTensor((exp_vid, stretched_audio))
            report += "\nPass-1 audio latent time-stretched onto dilated clock (lip-sync locked)."
        output["noise_mask"] = NestedTensor((video_mask, torch.zeros_like(audio_mask)))

        checkpoint_path = _resolve_folder_file(TEMPORAL_MODELS, checkpoint) if checkpoint != "none" else None
        use_decoupled_spatial = (
            needs_spatial
            and spatial_path is not None
            and (checkpoint_path is None or Path(spatial_path).resolve() != Path(checkpoint_path).resolve())
        )

        from .temporal_checkpoint import expand_video, load_resizer

        base_video = video
        shared_resizer = None
        spatial_note = None
        device = model_management.get_torch_device()

        if checkpoint_path is not None and (needs_temporal or (needs_spatial and not use_decoupled_spatial)):
            if use_decoupled_spatial:
                output["samples"], base_video, eff_4x = _block_initialize(
                    video, output, checkpoint_path, block_dilations, world_len,
                    spatial_scale=1.0, target_hw=None, loaded_resizer=None, four_x_method=four_x_method,
                    rf_steps=parsed_rf_steps,
                )
            else:
                shared_resizer = load_resizer(checkpoint_path, device)
                output["samples"], base_video, eff_4x = _block_initialize(
                    video, output, checkpoint_path, block_dilations, world_len,
                    spatial_scale=spatial_scale if needs_spatial else 1.0,
                    target_hw=target_hw if needs_spatial else None,
                    loaded_resizer=shared_resizer, four_x_method=four_x_method,
                    rf_steps=parsed_rf_steps,
                )
            if 4 in block_dilations:
                mode_str = "native single-pass 4x" if eff_4x == "native_4x" else "cascaded 2x2"
                report += f"\n4x blocks initialized via {mode_str} ({checkpoint})."
            if needs_spatial and not use_decoupled_spatial:
                spatial_note = f"Joint {spatial_scale:g}x spatial ({target_hw[1]*16}x{target_hw[0]*16}) + temporal via {checkpoint}."
                report += f"\n{spatial_note}"

        if use_decoupled_spatial:
            shared_resizer = load_resizer(spatial_path, device)
            exp_vid, exp_aud = output["samples"].unbind()
            upscaled_vid = expand_video(
                exp_vid, exp_vid.shape[2], 1.0, spatial_path, device, _timeline,
                spatial_scale=spatial_scale, target_hw=target_hw, loaded=shared_resizer,
            )
            output["samples"] = NestedTensor((upscaled_vid, exp_aud))
            base_video = upscaled_vid
            spatial_note = f"Decoupled {spatial_scale:g}x spatial ({target_hw[1]*16}x{target_hw[0]*16}) via {spatial_name}."
            report += f"\n{spatial_note}"

        _apply_block_mask(base_video, output, holds, spatial_scale=spatial_scale if needs_spatial else 1.0)
        video_mask, _ = output["noise_mask"].unbind()
        full_tokens = int((video_mask[0, 0, :, 0, 0] >= 0.999).sum().item())
        report = "\n".join(line for line in report.splitlines() if not line.startswith(("copied verbatim", "inserted (mask")))
        report += f"\nPass-2 repaint mask: {full_tokens} of {video_mask.shape[2]} video tokens active."
        if detector_note:
            report = detector_note + "\n" + report

        # Remap I2V / FL2V / guide keyframes onto the dilated clock and upscale their latents if needed.
        starts = list(accumulate([0, *holds]))
        kf_ckpt_path = spatial_path if use_decoupled_spatial else checkpoint_path
        hi_res_kfs = {}
        hi_res_img_refs = {}
        has_kfs = any(bool(m.get("minimax_keyframes")) for _, m in conditioning)
        first_img_refs = []
        for _, m in conditioning:
            if m.get("minimax_refs"):
                first_img_refs = [
                    b for b in m["minimax_refs"] if isinstance(b, dict) and b.get("kind") == "image"
                ]
                if first_img_refs:
                    break
        has_img_refs = bool(first_img_refs)
        ref_imgs_provided = [img for img in (first_frame, last_frame, ref_image_3) if img is not None]
        if needs_spatial and vae is not None and (
            (has_kfs and (first_frame is not None or last_frame is not None))
            or (not has_kfs and has_img_refs and ref_imgs_provided)
        ):
            import comfy.utils as _comfy_utils
            tgt_px_h, tgt_px_w = int(target_hw[0]) * 16, int(target_hw[1]) * 16
            vae_used = False
            if has_kfs:
                if first_frame is not None:
                    img_f = _comfy_utils.common_upscale(
                        first_frame[:1].movedim(-1, 1), tgt_px_w, tgt_px_h, "lanczos", "disabled"
                    ).movedim(1, -1)
                    hi_res_kfs["first"] = vae.encode(img_f).cpu()
                    vae_used = True
                if last_frame is not None:
                    img_l = _comfy_utils.common_upscale(
                        last_frame[:1].movedim(-1, 1), tgt_px_w, tgt_px_h, "lanczos", "center"
                    ).movedim(1, -1)
                    hi_res_kfs["last"] = vae.encode(img_l).cpu()
                    vae_used = True
                if hi_res_kfs:
                    report += f"\nFull-res keyframe re-anchor ({tgt_px_w}x{tgt_px_h}): {', '.join(hi_res_kfs.keys())}."
                    logging.info(
                        "[MiniMaxH3TemporalUpscaler] Re-encoded true %dx%d keyframe(s): %s.",
                        tgt_px_w, tgt_px_h, ", ".join(hi_res_kfs.keys()),
                    )
            elif has_img_refs and ref_imgs_provided:
                # Cap HD Ref2V re-encode at ~1.05 MP (1344x768 equivalent): 4x sharper than 384p refs
                # while bounding static ref tokens (~1,008 tok/ref) so 960p/1088p Pass-3 windows stay in 8 GB VRAM.
                tgt_area = min(float(tgt_px_w * tgt_px_h), 1344.0 * 768.0)
                encoded_descs = []
                for r_idx, (img, orig_blk) in enumerate(zip(ref_imgs_provided, first_img_refs)):
                    ih, iw = int(img.shape[1]), int(img.shape[2])
                    scale = min(1.0, math.sqrt(tgt_area / max(1, iw * ih)))
                    tw = max(32, round(iw * scale / 32) * 32)
                    th = max(32, round(ih * scale / 32) * 32)
                    orig_cells = int(orig_blk.get("latent_h", 0)) * int(orig_blk.get("latent_w", 0))
                    if (th // 16) * (tw // 16) <= orig_cells:
                        continue
                    img_r = _comfy_utils.common_upscale(
                        img[:1].movedim(-1, 1), tw, th, "lanczos", "disabled"
                    ).movedim(1, -1)
                    hi_res_img_refs[r_idx] = (vae.encode(img_r).cpu(), th // 16, tw // 16)
                    encoded_descs.append(f"ref{r_idx + 1}={tw}x{th}")
                    vae_used = True
                if encoded_descs:
                    report += f"\nFull-res Ref2V re-encode: {', '.join(encoded_descs)}."
                    logging.info(
                        "[MiniMaxH3TemporalUpscaler] Re-encoded %d HD Ref2V reference image(s) for Pass 3: %s.",
                        len(encoded_descs), ", ".join(encoded_descs),
                    )
            if vae_used and hasattr(vae, "patcher"):
                model_management.unload_model_and_clones(vae.patcher)
                model_management.soft_empty_cache()
        adjusted = []
        upscaled_kf_cache = {}
        for embedding, metadata in conditioning:
            options = metadata.copy()
            kfs = metadata.get("minimax_keyframes")
            if kfs:
                remapped = []
                for keyframe in kfs:
                    if "resolved_frame_index" not in keyframe:
                        remapped.append(dict(keyframe))
                        continue
                    frame = keyframe["resolved_frame_index"]
                    first = math.floor(frame)
                    if not 0 <= first < world_len:
                        raise ValueError(f"H3 guide frame {frame} is outside the {world_len}-frame source clip.")
                    pos = starts[first] + (frame - first) * holds[first]
                    if isinstance(frame, int):
                        pos = int(pos)
                    updated = {**keyframe, "resolved_frame_index": pos}
                    kf_latent = keyframe.get("latent")
                    if needs_spatial and first == 0 and "first" in hi_res_kfs:
                        updated["latent"] = hi_res_kfs["first"]
                    elif needs_spatial and first >= world_len - 1 and "last" in hi_res_kfs:
                        updated["latent"] = hi_res_kfs["last"]
                    elif kf_latent is not None and kf_latent.shape[2] > 1 and (needs_temporal or (needs_spatial and tuple(kf_latent.shape[3:]) != target_hw)):
                        cache_key = (id(kf_latent), first)
                        if cache_key not in upscaled_kf_cache:
                            kf_wlen = (int(kf_latent.shape[2]) - 2) // 5 * 17 + 5 if (int(kf_latent.shape[2]) - 2) % 5 == 0 else world_len - first
                            sub_h = holds[first : min(world_len, first + max(1, kf_wlen))]
                            dil_kf, shared_resizer = cls._dilate_video_tensor(
                                kf_latent, sub_h, checkpoint_path, spatial_path, use_decoupled_spatial,
                                spatial_scale, target_hw if needs_spatial else None, device, four_x_method, shared_resizer,
                                rf_steps=parsed_rf_steps,
                            )
                            upscaled_kf_cache[cache_key] = dil_kf
                        updated["latent"] = upscaled_kf_cache[cache_key]
                        if keyframe.get("audio_latent") is not None and needs_temporal:
                            kf_aud = keyframe["audio_latent"]
                            kf_wlen = (int(kf_latent.shape[2]) - 2) // 5 * 17 + 5 if (int(kf_latent.shape[2]) - 2) % 5 == 0 else world_len - first
                            sub_h = holds[first : min(world_len, first + max(1, kf_wlen))]
                            tgt_a = _timeline._audio_latent_t(sum(sub_h))
                            updated["audio_latent"] = _stretch_audio_latent(kf_aud, sub_h, tgt_a).to(kf_aud)
                    elif needs_spatial and kf_latent is not None and tuple(kf_latent.shape[3:]) != target_hw:
                        cache_key = id(kf_latent)
                        if cache_key not in upscaled_kf_cache:
                            if shared_resizer is None:
                                shared_resizer = load_resizer(kf_ckpt_path, device)
                            kf_has_temporal = bool(getattr(shared_resizer[0].model, "has_temporal", True))
                            use_repeat_pad = kf_latent.shape[2] == 1 and kf_has_temporal
                            kf_input = kf_latent.repeat(1, 1, 5, 1, 1) if use_repeat_pad else kf_latent
                            kf_up = expand_video(
                                kf_input, kf_input.shape[2], 1.0, kf_ckpt_path, device, _timeline,
                                spatial_scale=spatial_scale, target_hw=target_hw, loaded=shared_resizer,
                            )
                            upscaled_kf_cache[cache_key] = (
                                kf_up[:, :, 2:3].contiguous() if use_repeat_pad else kf_up[:, :, :kf_latent.shape[2]].contiguous()
                            )
                        updated["latent"] = upscaled_kf_cache[cache_key]
                    remapped.append(updated)
                options["minimax_keyframes"] = sorted(
                    remapped, key=lambda item: item.get("resolved_frame_index", 0)
                )
            refs = metadata.get("minimax_refs")
            if refs and (needs_temporal or needs_spatial):
                new_refs = []
                img_ref_idx = 0
                for blk in refs:
                    if isinstance(blk, dict) and blk.get("kind") == "image":
                        if img_ref_idx in hi_res_img_refs:
                            r_lat, r_lh, r_lw = hi_res_img_refs[img_ref_idx]
                            new_refs.append({**blk, "latent": r_lat, "latent_h": r_lh, "latent_w": r_lw})
                        else:
                            new_refs.append(dict(blk))
                        img_ref_idx += 1
                        continue
                    if isinstance(blk, dict) and blk.get("kind") in ("video", "video_audio") and blk.get("latent") is not None:
                        rlat = blk["latent"]
                        if int(rlat.shape[2]) == int(video.shape[2]):
                            dil_r, shared_resizer = cls._dilate_video_tensor(
                                rlat, holds, checkpoint_path, spatial_path, use_decoupled_spatial,
                                spatial_scale, target_hw if needs_spatial else None, device, four_x_method, shared_resizer,
                            )
                            nb = {
                                **blk,
                                "latent": dil_r,
                                "latent_t": int(dil_r.shape[2]),
                                "latent_h": int(dil_r.shape[3]),
                                "latent_w": int(dil_r.shape[4]),
                            }
                            if nb.get("audio_latent") is not None and needs_temporal:
                                tgt_ra = _timeline._audio_latent_t(expanded)
                                nb["audio_latent"] = _stretch_audio_latent(nb["audio_latent"], holds, tgt_ra).to(nb["audio_latent"])
                                nb["ref_audio_t"] = int(nb["audio_latent"].shape[-1])
                            new_refs.append(nb)
                            continue
                    new_refs.append(dict(blk) if isinstance(blk, dict) else blk)
                options["minimax_refs"] = new_refs
            adjusted.append([embedding, options])

        dilated_guide_out = None
        if guide_latent is not None and isinstance(guide_latent, dict) and "samples" in guide_latent:
            g_vid = _video(guide_latent)
            g_aud = _audio(guide_latent)
            dil_g_vid, shared_resizer = cls._dilate_video_tensor(
                g_vid, holds, checkpoint_path, spatial_path, use_decoupled_spatial,
                spatial_scale, target_hw if needs_spatial else None, device, four_x_method, shared_resizer,
            )
            dilated_guide_out = dict(guide_latent)
            if g_aud is not None:
                tgt_ga = _timeline._audio_latent_t(expanded)
                dil_g_aud = _stretch_audio_latent(g_aud, holds, tgt_ga).to(g_aud) if needs_temporal else g_aud
                dilated_guide_out["samples"] = NestedTensor((dil_g_vid, dil_g_aud))
            else:
                dilated_guide_out["samples"] = dil_g_vid
            dilated_guide_out.pop("noise_mask", None)
            report += f"\nGuide latent dilated on identical hold_map: {tuple(g_vid.shape)} -> {tuple(dil_g_vid.shape)}."
            logging.info("[MiniMaxH3TemporalUpscaler] Dilated guide_latent %s -> %s on identical hold_map.", tuple(g_vid.shape), tuple(dil_g_vid.shape))

        out_vid, out_aud = output["samples"].unbind()
        if float(latent_sharpen or 0.0) > 1e-6:
            out_vid = _latent_norm_preserving_unsharp(out_vid, strength=float(latent_sharpen))
            output["samples"] = NestedTensor((out_vid, out_aud))
            report += f"\nLatent unsharp: strength={float(latent_sharpen):.2f} (norm-preserving)."
        est_tokens = _estimate_pass2_tokens(out_vid, out_aud)
        report += f"\nEstimated Pass-2 AV tokens: ~{est_tokens:,}."
        if detector_note:
            logging.info(
                "[MiniMaxH3TemporalUpscaler] %s Working: %df (~%s AV tokens) -> Final: %df.",
                detector_note, expanded, f"{est_tokens:,}", world_len,
            )
        if spatial_note:
            logging.info("[MiniMaxH3TemporalUpscaler] %s", spatial_note)

        used = json.dumps({
            **json.loads(used),
            "checkpoint": checkpoint,
            "spatial_scale": spatial_scale,
            **({"spatial_checkpoint": spatial_name if use_decoupled_spatial else checkpoint} if needs_spatial else {}),
        })
        return io.NodeOutput(output, adjusted, used, expanded, report, dilated_guide_out)


class MiniMaxH3UpscaleSchedule(io.ComfyNode):
    """Build the Pass-2 sigma tail, automatically returning 0 steps when the clip is calm (unmasked)."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3UpscaleSchedule",
            display_name="MiniMax H3 Pass-2 Schedule (Auto-Skip)",
            category=CATEGORY,
            description=(
                "Builds the Pass-2 denoising schedule (supports 2-step / 3-step distilled presets or classic beta tail) "
                "and automatically returns an empty 0-step schedule when noise_mask is all zero (calm 1x clips)."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Latent.Input("samples", optional=True),
                io.Combo.Input(
                    "scheduler",
                    options=[
                        "turbo_5step",
                        "turbo_6step",
                        "turbo_8step",
                        "piflow_4step",
                        "piflow_5step",
                        "flashgen_5step",
                        "flashgen_6step",
                        "flashgen_4step",
                        "dmad_6step",
                        "dmad_5step",
                        "dmad_4step",
                        "pika_flex_6step",
                        "two_phase_10step",
                        "two_phase_8step",
                        "kling_parity_12step",
                        "kling_parity_10step",
                        "kling_parity_8step",
                        "distilled_2step",
                        "distilled_3step",
                        "distilled_1step_desmear",
                        "distilled_2step_polish",
                        "distilled_1step_polish",
                        "turbo_1step_hd",
                        "turbo_2step_hd",
                        "taomate_1step",
                        "taomate_2step",
                        "flashgen_1step_hd",
                        "openregen_ic_2step",
                        "openregen_ic_up3",
                        "beta",
                        "simple",
                        "normal",
                        "sgm_uniform",
                        "karras",
                        "exponential",
                    ],
                    default="beta",
                    tooltip="Pass 1: beta 12 steps (res_multistep + block_cache=balanced) is the sharpest, lowest-flicker default across anime & live-action; beta 8 (cache=off) is uncached; dmad_6step + DMADReNoise is fastest draft. Pass 2: distilled_2step ([0.80, 0.42, 0.0]). Pass 3: distilled_2step_polish ([0.65, 0.32, 0.0], euler) for HD quality or distilled_1step_polish ([0.65, 0.0]) for fast draft.",
                ),
                io.Int.Input(
                    "total_steps",
                    default=12,
                    min=4,
                    max=100,
                    tooltip="Total steps before slicing the tail (12 @ inject 0.42 = 5 steps from sigma 0.883).",
                ),
                io.Float.Input(
                    "inject",
                    default=0.42,
                    min=0.05,
                    max=1.0,
                    step=0.01,
                    tooltip="Recommended sweet spot: 0.30-0.42 (4-5 steps on beta 12 with res_multistep).",
                ),
                io.Boolean.Input(
                    "skip_if_unmasked",
                    default=True,
                    tooltip="Skip Pass-2 sampling in 0 steps when noise_mask is all zero.",
                ),
            ],
            outputs=[
                io.Sigmas.Output(display_name="sigmas"),
            ],
        )

    @classmethod
    def execute(cls, model, samples=None, scheduler="beta", total_steps=12, inject=0.42, skip_if_unmasked=True):
        import comfy.samplers as comfy_samplers

        if skip_if_unmasked and isinstance(samples, dict) and "noise_mask" in samples:
            mask = samples["noise_mask"]
            if mask is not None:
                if getattr(mask, "is_nested", False):
                    active = any(float(t.max().item()) > 1e-6 for t in mask.unbind() if t.numel() > 0)
                else:
                    active = mask.numel() > 0 and float(mask.max().item()) > 1e-6
                if not active:
                    logging.info("[MiniMaxH3UpscaleSchedule] noise_mask is all zero -> skipping Pass 2 (0 steps).")
                    return io.NodeOutput(torch.empty((0,), dtype=torch.float32))

        if scheduler in ("turbo_5step", "turbo_6step", "turbo_8step"):
            steps_n = {"turbo_5step": 5, "turbo_6step": 6, "turbo_8step": 8}[scheduler]
            ms = model.get_model_object("model_sampling")
            tail = comfy_samplers.calculate_sigmas(ms, "simple", steps_n).cpu()
            logging.info("[MiniMaxH3UpscaleSchedule] %s -> %d steps, tail=%s", scheduler, steps_n, [round(float(x), 4) for x in tail])
            return io.NodeOutput(tail)
        if scheduler in ("piflow_4step", "piflow_5step"):
            steps_n = 4 if scheduler == "piflow_4step" else 5
            ms = model.get_model_object("model_sampling")
            shift = float(getattr(ms, "shift", 12.0) or 12.0)
            # Official Pi-H3 1.5 DX grid: linear t from 0.96 down to 0.16, then 0.0
            # At shift=12 (4-step): [0.99654, 0.96445, 0.89930, 0.69565, 0.0]
            t_knots = torch.linspace(0.96, 0.16, steps_n, dtype=torch.float32)
            t_raw = torch.cat([t_knots, torch.zeros(1, dtype=torch.float32)])
            tail = shift * t_raw / (1.0 + (shift - 1.0) * t_raw)
            logging.info("[MiniMaxH3UpscaleSchedule] %s (shift=%.1f) -> %d steps, tail=%s", scheduler, shift, steps_n, [round(float(x), 5) for x in tail])
            return io.NodeOutput(tail)
        if scheduler == "turbo_1step_hd":
            tail = torch.tensor([0.72, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] turbo_1step_hd -> 1 step, tail=[0.72, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "turbo_2step_hd":
            tail = torch.tensor([0.80, 0.632, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] turbo_2step_hd -> 2 steps, tail=[0.8, 0.632, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "flashgen_5step":
            tail = torch.tensor([1.0, 0.9770, 0.9385, 0.8608, 0.6614, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] flashgen_5step -> 5 steps, tail=%s", [round(float(x), 4) for x in tail])
            return io.NodeOutput(tail)
        if scheduler == "flashgen_6step":
            tail = torch.tensor([1.0, 0.9836, 0.9600, 0.9231, 0.8571, 0.6667, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] flashgen_6step -> 6 steps, tail=%s", [round(float(x), 4) for x in tail])
            return io.NodeOutput(tail)
        if scheduler == "flashgen_4step":
            tail = torch.tensor([1.0, 0.965517, 0.888889, 0.679245, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] flashgen_4step -> 4 steps, tail=%s", [round(float(x), 4) for x in tail])
            return io.NodeOutput(tail)
        if scheduler == "dmad_6step":
            # Anchored 6-step DMAD curve with a 0.425 mid-sigma step to preserve photorealistic
            # 35mm wet-skin speculars and cinematic lighting while staying 25% faster than beta 8.
            tail = torch.tensor([1.0, 0.978, 0.940, 0.875, 0.730, 0.425, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] dmad_6step -> 6 steps, tail=%s", [round(float(x), 4) for x in tail])
            return io.NodeOutput(tail)
        if scheduler == "pika_flex_6step":
            # Exact 6-step Pika-H3-Flex training knots mapped through H3's flow shift (default 12.0).
            ms = model.get_model_object("model_sampling")
            shift = float(getattr(ms, "shift", 12.0) or 12.0)
            t_knots = torch.tensor([1.0, 0.75, 0.50, 0.25, 0.10, 0.04, 0.0], dtype=torch.float32)
            tail = shift * t_knots / (1.0 + (shift - 1.0) * t_knots)
            logging.info(
                "[MiniMaxH3UpscaleSchedule] pika_flex_6step (shift=%.1f) -> 6 steps, tail=%s",
                shift, [round(float(x), 4) for x in tail],
            )
            return io.NodeOutput(tail)
        if scheduler == "two_phase_10step":
            # 3 high-sigma undistilled layout steps (>0.85) + 7 distilled finish steps (<=0.85).
            tail = torch.tensor([1.0, 0.96, 0.91, 0.84, 0.74, 0.62, 0.48, 0.34, 0.18, 0.08, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] two_phase_10step -> 10 steps, tail=%s", [round(float(x), 4) for x in tail])
            return io.NodeOutput(tail)
        if scheduler == "two_phase_8step":
            # Fast 3 high-sigma layout steps (>0.85) + 5 distilled finish steps (<=0.85).
            tail = torch.tensor([1.0, 0.955, 0.89, 0.82, 0.68, 0.50, 0.30, 0.14, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] two_phase_8step -> 8 steps, tail=%s", [round(float(x), 4) for x in tail])
            return io.NodeOutput(tail)
        if scheduler == "kling_parity_12step":
            # Smooth H3-shifted 12-step curve: rich undistilled layout/physics (0.997->0.916) + smooth cosine crossfade (0.862->0.785) + crisp finish.
            tail = torch.tensor(
                [1.0, 0.997, 0.990, 0.976, 0.952, 0.916, 0.862, 0.785, 0.672, 0.510, 0.305, 0.120, 0.0],
                dtype=torch.float32,
            )
            logging.info("[MiniMaxH3UpscaleSchedule] kling_parity_12step -> 12 steps, tail=%s", [round(float(x), 4) for x in tail])
            return io.NodeOutput(tail)
        if scheduler == "kling_parity_10step":
            # Smooth H3-shifted 10-step curve: dense physics/layout zone (0.995->0.912) + smooth crossfade (0.840) + crisp finish.
            tail = torch.tensor([1.0, 0.995, 0.982, 0.956, 0.912, 0.840, 0.725, 0.555, 0.310, 0.115, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] kling_parity_10step -> 10 steps, tail=%s", [round(float(x), 4) for x in tail])
            return io.NodeOutput(tail)
        if scheduler == "kling_parity_8step":
            # Fast H3-shifted 8-step curve for <=2.5 min 5s 480p Hero: 3 physics/layout steps + smooth crossfade + crisp finish.
            tail = torch.tensor([1.0, 0.992, 0.970, 0.925, 0.845, 0.700, 0.460, 0.190, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] kling_parity_8step -> 8 steps, tail=%s", [round(float(x), 4) for x in tail])
            return io.NodeOutput(tail)
        if scheduler in ("dmad_4step", "dmad_5step"):
            steps_n = int(scheduler.split("_")[1][0])
            ms = model.get_model_object("model_sampling")
            shift = float(getattr(ms, "shift", 12.0) or 12.0)
            t_lin = torch.linspace(1.0, 0.0, steps_n + 1, dtype=torch.float32)
            tail = shift * t_lin / (1.0 + (shift - 1.0) * t_lin)
            logging.info(
                "[MiniMaxH3UpscaleSchedule] %s (shift=%.1f) -> %d steps, tail=%s",
                scheduler, shift, steps_n, [round(float(x), 4) for x in tail],
            )
            return io.NodeOutput(tail)
        if scheduler == "distilled_2step":
            tail = torch.tensor([0.80, 0.42, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] distilled_2step -> 2 steps, tail=[0.8, 0.42, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "distilled_3step":
            tail = torch.tensor([0.835, 0.58, 0.28, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] distilled_3step -> 3 steps, tail=[0.835, 0.58, 0.28, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "distilled_1step_desmear":
            tail = torch.tensor([0.75, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] distilled_1step_desmear -> 1 step, tail=[0.75, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "distilled_1step_polish":
            tail = torch.tensor([0.65, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] distilled_1step_polish -> 1 step, tail=[0.65, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "distilled_2step_polish":
            tail = torch.tensor([0.65, 0.32, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] distilled_2step_polish -> 2 steps, tail=[0.65, 0.32, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "taomate_1step":
            tail = torch.tensor([0.45, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] taomate_1step -> 1 step, tail=[0.45, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "flashgen_1step_hd":
            tail = torch.tensor([0.45, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] flashgen_1step_hd -> 1 step, tail=[0.45, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "taomate_2step":
            tail = torch.tensor([0.50, 0.3243, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] taomate_2step -> 2 steps, tail=[0.5, 0.3243, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "openregen_ic_2step":
            tail = torch.tensor([0.72, 0.36, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] openregen_ic_2step -> 2 steps, tail=[0.72, 0.36, 0.0]")
            return io.NodeOutput(tail)
        if scheduler == "openregen_ic_up3":
            tail = torch.tensor([0.834942, 0.696852, 0.468753, 0.0], dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] openregen_ic_up3 -> 3 steps, tail=[0.834942, 0.696852, 0.468753, 0.0]")
            return io.NodeOutput(tail)

        ms = model.get_model_object("model_sampling")
        n_steps = int(total_steps)
        full = comfy_samplers.calculate_sigmas(ms, scheduler, n_steps).cpu()
        run = max(1, int(round(n_steps * float(inject))))
        tail = full[n_steps - run:]
        logging.info(
            "[MiniMaxH3UpscaleSchedule] scheduler=%s total=%d inject=%.2f -> %d steps, start_sigma=%.3f tail=%s",
            scheduler, n_steps, float(inject), run, float(tail[0]), [round(float(x), 3) for x in tail],
        )
        return io.NodeOutput(tail)


def _dmad_blend_renoise(denoised, noise, sigma_next, s_noise=1.0):
    w_den = 1.0 - float(sigma_next)
    w_noi = float(sigma_next) * float(s_noise)
    if isinstance(denoised, NestedTensor):
        return NestedTensor([d * w_den + n * w_noi for d, n in zip(denoised.unbind(), noise.unbind())])
    return denoised * w_den + noise * w_noi


def _dmad_euler_step(x, denoised, sigma, sigma_next):
    sig = float(sigma)
    if sig <= 1e-8:
        return denoised
    ratio = (float(sigma_next) - sig) / sig
    if isinstance(x, NestedTensor):
        return NestedTensor([xi + (xi - di) * ratio for xi, di in zip(x.unbind(), denoised.unbind())])
    return x + (x - denoised) * ratio


def _dmad_randn_like(x, generator):
    if isinstance(x, NestedTensor):
        return NestedTensor([
            torch.randn(p.shape, dtype=torch.float32, device="cpu", generator=generator).to(device=p.device, dtype=p.dtype)
            for p in x.unbind()
        ])
    return torch.randn(x.shape, dtype=torch.float32, device="cpu", generator=generator).to(device=x.device, dtype=x.dtype)


@torch.no_grad()
def _sample_dmad_renoise(model, x, sigmas, extra_args=None, callback=None, disable=None, s_noise=1.0, renoise_min_sigma=0.0):
    """Stochastic x0 re-noise sampler matching DMAD / DMD2 distilled MiniMax H3 training."""
    from comfy.utils import model_trange as trange

    extra_args = {} if extra_args is None else extra_args
    seed = extra_args.get("seed", None)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1337) if seed is not None else None
    s_in = x.new_ones([x.shape[0]]) if hasattr(x, "new_ones") else torch.ones((1,), device="cuda")
    total_steps = len(sigmas) - 1
    if total_steps <= 0:
        return x
    min_sig = float(renoise_min_sigma or 0.0)
    for i in trange(total_steps, disable=disable):
        sigma = sigmas[i]
        sigma_next = sigmas[i + 1]
        denoised = model(x, sigma * s_in, **extra_args)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": denoised})
        if float(sigma_next) == 0.0:
            x = denoised
        elif min_sig > 0.0 and float(sigma_next) < min_sig:
            x = _dmad_euler_step(x, denoised, sigma, sigma_next)
        else:
            eps = _dmad_randn_like(denoised, gen) if gen is not None else _dmad_randn_like(denoised, torch.Generator(device="cpu"))
            x = _dmad_blend_renoise(denoised, eps, float(sigma_next), s_noise=s_noise)
    return x


class MiniMaxH3DMADReNoiseSampler(io.ComfyNode):
    """Few-step stochastic x0 re-noise sampler for DMAD / DMD2 distilled MiniMax H3 models."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3DMADReNoiseSampler",
            display_name="MiniMax H3 DMAD Re-Noise Sampler",
            category=CATEGORY,
            description=(
                "Stochastic x0 re-noise sampler matching DMAD / DMD2 distillation training. "
                "Re-noises predicted x0 with fresh Gaussian noise between steps instead of ODE Euler, "
                "unlocking crisp 5-6 step Pass 1 (~40-50% faster than 8-step beta) and sharper 2-step Pass 2."
            ),
            inputs=[
                io.Float.Input(
                    "s_noise",
                    default=1.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    tooltip="Fresh re-noise scale between steps (1.0 matches DMAD/DMD2 training).",
                ),
                io.Float.Input(
                    "renoise_min_sigma",
                    default=0.0,
                    min=0.0,
                    max=0.98,
                    step=0.02,
                    optional=True,
                    tooltip="0.0 = pure stochastic DMAD re-noise (default for Pass 2 & Pika Flex). Set 0.78-0.85 for hybrid Pass 1 (stochastic layout energy early, clean deterministic Euler late).",
                ),
            ],
            outputs=[
                io.Sampler.Output(display_name="SAMPLER"),
            ],
        )

    @classmethod
    def execute(cls, s_noise=1.0, renoise_min_sigma=0.0):
        import comfy.samplers as comfy_samplers

        return io.NodeOutput(
            comfy_samplers.KSAMPLER(
                _sample_dmad_renoise,
                extra_options={"s_noise": float(s_noise), "renoise_min_sigma": float(renoise_min_sigma or 0.0)},
                inpaint_options={},
            )
        )


def _slice_h3_conditioning_for_crop(conditioning, f0, f1, a0, a1):
    """Rebase minimax_keyframes video/audio guides to [f0, f1) / [a0, a1) without mutating inputs."""
    out_cond = []
    for tensor, meta in conditioning:
        new_meta = dict(meta)
        kfs = meta.get("minimax_keyframes")
        if kfs:
            new_kfs = []
            for kf in kfs:
                if "resolved_frame_index" not in kf and "frame_index" not in kf:
                    new_kfs.append(dict(kf))
                    continue
                f_idx = float(kf.get("resolved_frame_index", kf.get("frame_index", 0)))
                vid_lat = kf.get("latent")
                aud_lat = kf.get("audio_latent")
                if vid_lat is not None:
                    t_guide = int(vid_lat.shape[2])
                    kept_chunks = []
                    for g in range(0, t_guide, 5):
                        c_start = f_idx + _timeline._tok_start_frame(g)
                        c_end = f_idx + _timeline._tok_start_frame(min(g + 5, t_guide))
                        if c_start < f1 and c_end > f0:
                            kept_chunks.append(g)
                    if kept_chunks:
                        g_first = kept_chunks[0]
                        g_last = min(t_guide, kept_chunks[-1] + 5)
                        v_entry = {k: v for k, v in kf.items() if k != "audio_latent"}
                        v_entry["latent"] = vid_lat[:, :, g_first:g_last].clone()
                        v_entry["resolved_frame_index"] = int(round(f_idx + _timeline._tok_start_frame(g_first) - f0))
                        new_kfs.append(v_entry)
                if aud_lat is not None:
                    a_guide = int(aud_lat.shape[-1])
                    s = 5.0 / 3.0
                    q = s * f_idx
                    j0 = max(0, int(math.ceil(a0 - q)))
                    j1 = min(a_guide, int(math.ceil(a1 - q)))
                    if j1 > j0:
                        a_entry = {k: v for k, v in kf.items() if k != "latent"}
                        a_entry["audio_latent"] = aud_lat[..., j0:j1].clone()
                        a_entry["resolved_frame_index"] = (q + j0 - a0) / s
                        new_kfs.append(a_entry)
            if new_kfs:
                new_meta["minimax_keyframes"] = new_kfs
            else:
                new_meta.pop("minimax_keyframes", None)
        out_cond.append([tensor, new_meta])
    return out_cond


class MiniMaxH3CropMotionWindow(io.ComfyNode):
    """Crop localized motion bursts + anchor handles onto a legal 17m+5 window for faster dense Pass 2."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3CropMotionWindow",
            display_name="MiniMax H3 Crop Motion Window",
            category=CATEGORY,
            description=(
                "Crops localized 1.0x temporal bursts plus untouched 17-frame anchor handles onto a legal 17m+5 "
                "window so Pass 2 runs 2x-4x faster and stays dense. Passes full clips through unchanged when the "
                "entire clip is masked (e.g. spatial_scale > 1.0 or full_4x)."
            ),
            inputs=[
                io.Latent.Input("samples"),
                io.Conditioning.Input("conditioning"),
                io.Int.Input(
                    "handle_blocks",
                    default=1,
                    min=0,
                    max=4,
                    tooltip="Number of untouched 17-frame anchor blocks kept on each side of the active burst.",
                ),
                io.Latent.Input(
                    "guide_latent",
                    optional=True,
                    tooltip="Optional dilated guide_latent from MiniMax H3 Temporal Upscaler to crop onto the exact same motion window.",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="cropped_samples"),
                io.Conditioning.Output(display_name="cropped_conditioning"),
                io.String.Output(display_name="stitch_plan"),
                io.Latent.Output(display_name="cropped_guide"),
            ],
        )

    @classmethod
    def execute(cls, samples, conditioning, handle_blocks=1, guide_latent=None):
        raw_samples = samples["samples"]
        raw_mask = samples.get("noise_mask")
        if not isinstance(raw_samples, NestedTensor) or not isinstance(raw_mask, NestedTensor):
            return io.NodeOutput(samples, conditioning, json.dumps({"cropped": False, "reason": "non_nested"}), guide_latent)

        full_vid, full_aud = raw_samples.unbind()
        full_vid_mask, full_aud_mask = raw_mask.unbind()
        t_full = int(full_vid.shape[2])
        if t_full < 7 or (t_full - 2) % 5 != 0:
            return io.NodeOutput(samples, conditioning, json.dumps({"cropped": False, "reason": "non_grid"}), guide_latent)
        if float(full_aud_mask.abs().max().item()) > 0.0:
            return io.NodeOutput(samples, conditioning, json.dumps({"cropped": False, "reason": "unfrozen_audio"}), guide_latent)

        active_tokens = (full_vid_mask.amax(dim=(0, 1, 3, 4)) > 0).nonzero(as_tuple=False).flatten().tolist()
        if not active_tokens:
            return io.NodeOutput(samples, conditioning, json.dumps({"cropped": False, "reason": "unmasked"}), guide_latent)

        num_complete_blocks = (t_full - 2) // 5
        active_blocks = sorted({tok // 5 for tok in active_tokens})
        merged_runs = []
        for blk in active_blocks:
            if merged_runs and merged_runs[-1][1] == blk:
                merged_runs[-1][1] = blk + 1
            else:
                merged_runs.append([blk, blk + 1])

        t0 = 5 * max(0, merged_runs[0][0] - int(handle_blocks))
        m_end = min(num_complete_blocks, merged_runs[-1][1] + int(handle_blocks))
        t1 = 5 * m_end + 2
        if t0 == 0 and t1 == t_full:
            return io.NodeOutput(samples, conditioning, json.dumps({"cropped": False, "reason": "full_span"}), guide_latent)

        f0 = _timeline._tok_start_frame(t0)
        f1 = _timeline._tok_start_frame(t1)
        f_full = _timeline._tok_start_frame(t_full)
        a_full = int(full_aud.shape[-1])
        a0 = int(round(f0 * a_full / f_full))
        crop_aud_len = _timeline._audio_latent_t(f1 - f0)
        a1 = min(a_full, a0 + crop_aud_len)
        a0 = max(0, a1 - crop_aud_len)
        if a1 <= a0:
            return io.NodeOutput(samples, conditioning, json.dumps({"cropped": False, "reason": "empty_audio_slice"}), guide_latent)

        cropped_samples = dict(samples)
        cropped_samples["samples"] = NestedTensor((full_vid[:, :, t0:t1].clone(), full_aud[..., a0:a1].clone()))
        cropped_samples["noise_mask"] = NestedTensor((full_vid_mask[:, :, t0:t1].clone(), full_aud_mask[..., a0:a1].clone()))
        cropped_cond = _slice_h3_conditioning_for_crop(conditioning, f0, f1, a0, a1)
        cropped_guide = guide_latent
        if guide_latent is not None and isinstance(guide_latent, dict) and "samples" in guide_latent:
            gv = _video(guide_latent)
            ga = _audio(guide_latent)
            if int(gv.shape[2]) == t_full:
                cropped_guide = dict(guide_latent)
                gv_slice = gv[:, :, t0:t1].clone()
                if ga is not None and int(ga.shape[-1]) >= a1:
                    cropped_guide["samples"] = NestedTensor((gv_slice, ga[..., a0:a1].clone()))
                else:
                    cropped_guide["samples"] = gv_slice

        plan = {
            "cropped": True,
            "t0": t0,
            "t1": t1,
            "t_full": t_full,
            "write_runs": merged_runs,
        }
        logging.info(
            "[MiniMaxH3CropMotionWindow] Cropped Pass 2: tokens [%d:%d]/%d (%df -> %df, audio [%d:%d]/%d), runs=%s",
            t0, t1, t_full, f_full, f1 - f0, a0, a1, a_full, merged_runs,
        )
        return io.NodeOutput(cropped_samples, cropped_cond, json.dumps(plan), cropped_guide)


class MiniMaxH3MergeMotionWindow(io.ComfyNode):
    """Merge repaired burst tokens from a cropped Pass-2 sample back into the full latent."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3MergeMotionWindow",
            display_name="MiniMax H3 Merge Motion Window",
            category=CATEGORY,
            description="Merges only the repaired tokens from MiniMaxH3CropMotionWindow + Pass-2 sampler back into the full latent while keeping untouched handles and full Pass-1 audio verbatim.",
            inputs=[
                io.Latent.Input("full_samples"),
                io.Latent.Input("sampled_crop"),
                io.String.Input("stitch_plan", force_input=True),
            ],
            outputs=[
                io.Latent.Output(display_name="samples"),
            ],
        )

    @classmethod
    def execute(cls, full_samples, sampled_crop, stitch_plan):
        plan = json.loads(stitch_plan) if stitch_plan else {"cropped": False}
        if not plan.get("cropped", False):
            return io.NodeOutput(sampled_crop)

        full_vid, full_aud = full_samples["samples"].unbind()
        full_vid_mask, _ = full_samples["noise_mask"].unbind()
        crop_raw = sampled_crop["samples"]
        crop_vid = crop_raw.unbind()[0] if isinstance(crop_raw, NestedTensor) else crop_raw

        t0 = int(plan["t0"])
        t1 = int(plan["t1"])
        t_full = int(plan["t_full"])
        if int(full_vid.shape[2]) != t_full or int(crop_vid.shape[2]) != (t1 - t0):
            raise RuntimeError(
                f"MiniMaxH3MergeMotionWindow shape mismatch: full={tuple(full_vid.shape)} crop={tuple(crop_vid.shape)} plan=[{t0}:{t1}]/{t_full}"
            )
        if tuple(full_vid.shape[:2]) != tuple(crop_vid.shape[:2]) or tuple(full_vid.shape[3:]) != tuple(crop_vid.shape[3:]):
            raise RuntimeError(
                f"MiniMaxH3MergeMotionWindow spatial/channel mismatch: full={tuple(full_vid.shape)} crop={tuple(crop_vid.shape)}"
            )

        stitched = full_vid.clone()
        for u, v in plan["write_runs"]:
            w0 = 5 * int(u)
            w1 = min(t_full, 5 * int(v))
            dst = stitched[:, :, w0:w1]
            src = crop_vid[:, :, w0 - t0:w1 - t0].to(device=dst.device, dtype=dst.dtype)
            mask = full_vid_mask[:, :, w0:w1].to(device=dst.device)
            stitched[:, :, w0:w1] = torch.where(mask > 0, src, dst)

        out = dict(full_samples)
        out["samples"] = NestedTensor((stitched, full_aud))
        out.pop("noise_mask", None)
        return io.NodeOutput(out)


class MiniMaxH3TemporalVAEDecode(io.ComfyNode):
    """Decode an H3 video latent on the exact hold-map frame clock and trim trailing pad chunks."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3TemporalVAEDecode",
            display_name="MiniMax H3 Temporal VAE Decode",
            category=CATEGORY,
            description="Decodes a MiniMax H3 video latent and recovers exact real-time frames on the hold map, skipping trailing snap-pad VAE chunks and freeing video VAE VRAM before audio decode.",
            inputs=[
                io.Latent.Input("samples"),
                io.Vae.Input("vae"),
                io.String.Input(
                    "hold_map",
                    default="",
                    optional=True,
                    tooltip="hold_map JSON from MiniMax H3 Temporal Upscaler. Leave blank for standard 1x VAE decode.",
                ),
                io.Boolean.Input(
                    "trim_tail_padding",
                    default=True,
                    optional=True,
                    tooltip="Skip trailing VAE temporal chunks that fall strictly after the last kept frame.",
                ),
                io.Boolean.Input(
                    "unload_models_first",
                    default=True,
                    optional=True,
                    tooltip="Unload finished diffusion models before loading the Video VAE so the VAE stays VRAM-resident (2x+ faster on 8-12 GB GPUs).",
                ),
                io.Float.Input(
                    "post_sharpen",
                    default=0.0,
                    min=0.0,
                    max=0.4,
                    step=0.02,
                    optional=True,
                    tooltip="Optional gentle norm-preserving 2D latent unsharp before VAE decode (0.04-0.08 recovers Sol-H3-VAE micro-detail with zero halos).",
                ),
            ],
            outputs=[
                io.Image.Output(display_name="IMAGE"),
            ],
        )

    @classmethod
    @torch.no_grad()
    def _decode_trimmed_temporal(cls, vae, video, starts):
        fsm = vae.first_stage_model
        vae.throw_exception_if_invalid()
        memory_used = vae.memory_used_decode(video.shape, vae.vae_dtype)
        model_management.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)

        with model_management.cuda_device_context(vae.device):
            z = video.to(vae.vae_dtype).to(vae.device)
            latents_mean = fsm.latents_mean.view(1, -1, 1, 1, 1).to(z)
            latents_std = fsm.latents_std.view(1, -1, 1, 1, 1).to(z)
            z = z * latents_std + latents_mean

            chunk_dec = fsm.tokens_chunk_size * fsm.vae_ratio_t
            split_count = int(fsm.token_drop > 0) + 1
            full_shape = fsm.decode_output_shape(z.shape)
            num_keep = len(starts)
            keep_len = min(int(starts[-1]) + 1, full_shape[2])
            output_buffer = torch.empty(
                (full_shape[0], full_shape[1], num_keep, full_shape[3], full_shape[4]),
                dtype=torch.float32,
                device=model_management.intermediate_device(),
            )

            pad_tokens, num_chunks = fsm._decode_temporal_chunks(z.shape[2])
            if pad_tokens > 0:
                pad_z = z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)
                z = torch.cat([z, pad_z], dim=2)

            dec_overlap = None
            write_pos = 0
            keep_cursor = 0

            def write_part(part):
                nonlocal write_pos, keep_cursor
                part_frames = part.shape[2]
                if part_frames <= 0 or write_pos >= keep_len or keep_cursor >= num_keep:
                    return
                copy_frames = min(part_frames, keep_len - write_pos)
                chunk_end = write_pos + copy_frames
                start_keep = keep_cursor
                local_idx = []
                while keep_cursor < num_keep and starts[keep_cursor] < chunk_end:
                    local_idx.append(starts[keep_cursor] - write_pos)
                    keep_cursor += 1
                if local_idx:
                    selected = part[:, :, local_idx, :, :]
                    output_buffer[:, :, start_keep:keep_cursor, :, :].copy_(fsm._finalize_pixels(selected))
                write_pos = chunk_end

            for i in range(num_chunks):
                if write_pos >= keep_len or keep_cursor >= num_keep:
                    break
                t_start_idx = i * fsm.tokens_chunk_size
                t_end_idx = t_start_idx + fsm.tokens_chunk_size + fsm.token_overlap
                clip_z = z[:, :, t_start_idx:t_end_idx, :, :]
                clip_dec = fsm._adaptive_decode(clip_z)

                for j in range(split_count):
                    f_start_idx = j * chunk_dec
                    f_end_idx = min(f_start_idx + chunk_dec, clip_dec.shape[2])
                    clip_dec_chunk = clip_dec[:, :, f_start_idx:f_end_idx, :, :]
                    clip_dec_chunk = clip_dec_chunk[:, :, fsm.frame_pre_padding:, :, :]
                    if j == 0:
                        if dec_overlap is not None:
                            clip_dec_chunk = fsm.blend(dec_overlap, clip_dec_chunk, fsm.frame_overlap, dim=-3)
                            dec_overlap = None
                        write_part(clip_dec_chunk)
                    else:
                        dec_overlap = clip_dec_chunk.contiguous()

                if i == num_chunks - 1 and dec_overlap is not None and write_pos < keep_len:
                    write_part(dec_overlap)
                    dec_overlap = None

                del clip_dec, clip_z, clip_dec_chunk

        if keep_cursor != num_keep:
            raise RuntimeError(f"MiniMaxH3TemporalVAEDecode recovered {keep_cursor} of {num_keep} frames.")
        images = output_buffer.movedim(1, -1)
        if images.ndim == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return images

    @classmethod
    @torch.no_grad()
    def _decode_chunked_noncausal(cls, vae, video, starts):
        """Decode Sol-H3-VAE (noncausal=True) in 5-latent block-aligned windows with a 1-block halo.

        Prevents 8 GB VRAM OOM and 10+ GB RAM spikes on long 10s+ 4x-expanded clips while matching
        NonCausalViT3DDecoder's exact local 2-block (block=5, time_shift=2) receptive field.
        """
        fsm = vae.first_stage_model
        vae.throw_exception_if_invalid()
        block_t = int(getattr(fsm.decoder, "block", 5))
        frames_per_block = block_t * int(fsm.vae_ratio_t) - int(fsm.decoder.frames_to_trim)
        total_t = int(video.shape[2])
        num_blocks = (total_t + block_t - 1) // block_t
        # Dynamically size Sol-H3-VAE windows from free VRAM (after UNET unload, 52t-65t at 1344x768
        # uses only ~2.8-3.4 GB peak VRAM and runs ~16% faster with zero chunk seam in a single pass).
        free_gb = 4.0
        if vae.device.type == "cuda" and torch.cuda.is_available():
            free_gb = model_management.get_free_memory(vae.device) / (1024 ** 3)
        px_area = (int(video.shape[3]) * 16) * (int(video.shape[4]) * 16)
        area_scale = max(0.5, px_area / float(1344 * 768))
        # Keep Sol-H3-VAE safely below WDDM spill on 8 GB GPUs at 1080p/2K
        # (~0.38 GB per 5-latent block * area_scale on top of ~1.9 GB VAE weights + display reserve).
        usable_act_gb = max(1.2, free_gb - 2.4)
        if free_gb >= 5.2 * area_scale:
            core_blocks = 13  # up to 65 latent tokens (~220 dilated frames) in one seam-free pass
        elif free_gb >= 3.8 * area_scale:
            core_blocks = 9   # up to 45 latent tokens
        else:
            max_total_blocks = max(3, int(usable_act_gb / (0.38 * area_scale)))
            if num_blocks <= max_total_blocks:
                core_blocks = num_blocks
            else:
                core_blocks = max(1, min(6, max_total_blocks - 2))
        halo_blocks = 0 if num_blocks <= core_blocks else 1

        chunk_max_t = min(total_t, (core_blocks + 2 * halo_blocks) * block_t)
        mem_shape = (video.shape[0], video.shape[1], chunk_max_t, video.shape[3], video.shape[4])
        memory_used = vae.memory_used_decode(mem_shape, vae.vae_dtype)
        model_management.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)

        full_shape = fsm.decode_output_shape(video.shape)
        num_keep = len(starts)
        output_buffer = torch.empty(
            (full_shape[0], full_shape[1], num_keep, full_shape[3], full_shape[4]),
            dtype=torch.float32,
            device=model_management.intermediate_device(),
        )
        keep_cursor = 0

        with model_management.cuda_device_context(vae.device):
            latents_mean = fsm.latents_mean.view(1, -1, 1, 1, 1).to(device=vae.device, dtype=vae.vae_dtype)
            latents_std = fsm.latents_std.view(1, -1, 1, 1, 1).to(device=vae.device, dtype=vae.vae_dtype)

            for core_b0 in range(0, num_blocks, core_blocks):
                if keep_cursor >= num_keep:
                    break
                core_b1 = min(num_blocks, core_b0 + core_blocks)
                core_f0 = core_b0 * frames_per_block
                core_f1 = min(full_shape[2], core_b1 * frames_per_block)
                if starts[keep_cursor] >= core_f1:
                    continue

                win_b0 = max(0, core_b0 - halo_blocks)
                win_b1 = min(num_blocks, core_b1 + halo_blocks)
                t0 = win_b0 * block_t
                t1 = min(total_t, win_b1 * block_t)
                win_f0 = win_b0 * frames_per_block

                chunk_z = video[:, :, t0:t1].to(device=vae.device, dtype=vae.vae_dtype)
                chunk_z = chunk_z * latents_std + latents_mean
                for b_idx in range(chunk_z.shape[0]):
                    for local_f0, part in fsm.decoder.iter_decode(fsm.post_quant_conv(chunk_z[b_idx:b_idx + 1])):
                        global_f0 = win_f0 + int(local_f0)
                        global_f1 = global_f0 + int(part.shape[2])
                        if global_f1 <= core_f0 or global_f0 >= core_f1:
                            continue
                        local_idx = []
                        start_keep = keep_cursor
                        while keep_cursor < num_keep and starts[keep_cursor] < min(global_f1, core_f1):
                            if starts[keep_cursor] >= max(global_f0, core_f0):
                                local_idx.append(starts[keep_cursor] - global_f0)
                                keep_cursor += 1
                            else:
                                break
                        if local_idx:
                            selected = part[:, :, local_idx, :, :]
                            output_buffer[b_idx:b_idx + 1, :, start_keep:keep_cursor, :, :].copy_(
                                fsm._finalize_pixels(selected)
                            )
                del chunk_z

        if keep_cursor != num_keep:
            raise RuntimeError(f"MiniMaxH3TemporalVAEDecode (Sol-VAE) recovered {keep_cursor} of {num_keep} frames.")
        images = output_buffer.movedim(1, -1)
        if images.ndim == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        return images

    @classmethod
    @torch.no_grad()
    def execute(cls, samples, vae, hold_map="", trim_tail_padding=True, unload_models_first=True, post_sharpen=0.0):
        if unload_models_first:
            model_management.unload_all_models()
        gc.collect()
        model_management.soft_empty_cache()
        video = _video(samples)
        if float(post_sharpen or 0.0) > 1e-6:
            video = _latent_norm_preserving_unsharp(video, strength=float(post_sharpen))
        holds = None
        if isinstance(hold_map, str) and hold_map.strip().startswith("{"):
            try:
                data = json.loads(hold_map)
                if isinstance(data, dict) and data.get("holds"):
                    holds = [int(h) for h in data["holds"]]
            except (json.JSONDecodeError, TypeError, ValueError):
                holds = None

        fsm = getattr(vae, "first_stage_model", None)
        is_noncausal_sol = (
            fsm is not None
            and bool(getattr(fsm, "noncausal", False))
            and hasattr(fsm, "decoder")
            and hasattr(fsm.decoder, "iter_decode")
            and video.shape[2] > 1
        )

        if not holds or all(h == 1 for h in holds):
            if is_noncausal_sol and video.shape[2] > 65:
                total_f = int(fsm.decode_output_shape(video.shape)[2])
                images = cls._decode_chunked_noncausal(vae, video, list(range(total_f)))
            else:
                images = vae.decode(video)
            if images.ndim == 5:
                images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
            result = images.cpu()
            del images
            model_management.unload_model_and_clones(vae.patcher)
            model_management.soft_empty_cache()
            return io.NodeOutput(result)

        starts, cur = [], 0
        for h in holds:
            starts.append(cur)
            cur += h

        if is_noncausal_sol:
            expected_total = int(fsm.decode_output_shape(video.shape)[2])
            if cur != expected_total:
                raise RuntimeError(f"Hold map sums to {cur} frames, expected {expected_total} from latent.")
            images = cls._decode_chunked_noncausal(vae, video, starts)
            result = images.cpu()
            del images
            model_management.unload_model_and_clones(vae.patcher)
            model_management.soft_empty_cache()
            return io.NodeOutput(result)

        can_trim = (
            trim_tail_padding
            and fsm is not None
            and not getattr(fsm, "noncausal", True)
            and hasattr(fsm, "_decode_temporal_chunks")
            and hasattr(fsm, "_adaptive_decode")
            and video.shape[2] > 1
        )
        if can_trim:
            expected_total = fsm.decode_output_shape(video.shape)[2]
            if cur != expected_total:
                raise RuntimeError(f"Hold map sums to {cur} frames, expected {expected_total} from latent.")
            images = cls._decode_trimmed_temporal(vae, video, starts)
            result = images.cpu()
            del images
            model_management.unload_model_and_clones(vae.patcher)
            model_management.soft_empty_cache()
            return io.NodeOutput(result)

        images = vae.decode(video)
        idx_t = torch.tensor(starts, dtype=torch.long)
        if images.ndim == 5:
            if cur != images.shape[1]:
                raise RuntimeError(f"Hold map sums to {cur} frames, decoded {images.shape[1]}.")
            images = images[:, idx_t].reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        else:
            if cur != images.shape[0]:
                raise RuntimeError(f"Hold map sums to {cur} frames, decoded {images.shape[0]}.")
            images = images[idx_t]
        result = images.cpu()
        del images
        model_management.unload_model_and_clones(vae.patcher)
        model_management.soft_empty_cache()
        return io.NodeOutput(result)


_BYPASS_LORA_STATE_CACHE = {}
_BYPASS_LORA_CACHE_MAX = 4


def _load_cached_lora_sd(lora_name):
    path = _resolve_folder_file("loras", lora_name)
    mtime = Path(path).stat().st_mtime
    cached = _BYPASS_LORA_STATE_CACHE.get(path)
    if cached is not None and cached[0] == mtime:
        # Refresh LRU order
        _BYPASS_LORA_STATE_CACHE[path] = _BYPASS_LORA_STATE_CACHE.pop(path)
        return cached[1]
    sd = comfy.utils.load_torch_file(path, safe_load=True)
    sd = comfy.lora_convert.convert_lora(sd)
    while len(_BYPASS_LORA_STATE_CACHE) >= _BYPASS_LORA_CACHE_MAX:
        _BYPASS_LORA_STATE_CACHE.pop(next(iter(_BYPASS_LORA_STATE_CACHE)))
    _BYPASS_LORA_STATE_CACHE[path] = (mtime, sd)
    return sd


class _H3DiffusionCache:
    """100%-Skip Sigma-Phase Diffusion Residual Cache with spatial-patch & temporal motion guard for MiniMax H3.

    Anchors reuse to unshifted H3 flow time t_base = sigma / (shift + sigma * (1 - shift)) so H3's
    sigma_shift=12.0 compression doesn't block skipping across mid-early steps, protects macro
    composition (top ~15%) and micro detail (bottom ~15%), guards localized fast limbs/weapons with
    3x3 spatial-patch max L1 plus worst-frame L1, maintains per-context-window state, and skips ALL
    50 DiT blocks (0% NVMe streaming, 0 GB VRAM, 0 malloc_graph breaks) in ~0.2s on cache hits.
    """

    PRESETS = {
        "safe": {
            "reuse_threshold": 0.10,
            "composition_cutoff": 0.85,
            "detail_protection": 0.18,
            "max_noise_span": 0.20,
            "max_consecutive": 1,
            "temporal_guard": True,
            "max_patch_l1": 0.18,
        },
        "balanced": {
            "reuse_threshold": 0.15,
            "composition_cutoff": 0.90,
            "detail_protection": 0.14,
            "max_noise_span": 0.24,
            "max_consecutive": 1,
            "temporal_guard": True,
            "max_patch_l1": 0.24,
        },
        "fast": {
            "reuse_threshold": 0.22,
            "composition_cutoff": 0.85,
            "detail_protection": 0.10,
            "max_noise_span": 0.32,
            "max_consecutive": 2,
            "temporal_guard": True,
            "max_patch_l1": 0.28,
        },
    }

    def __init__(self, preset="balanced"):
        cfg = self.PRESETS.get(preset, self.PRESETS["balanced"])
        self.reuse_threshold = float(cfg["reuse_threshold"])
        self.composition_cutoff = float(cfg["composition_cutoff"])
        self.detail_protection = float(cfg["detail_protection"])
        self.max_noise_span = float(cfg["max_noise_span"])
        self.max_consecutive = int(cfg["max_consecutive"])
        self.temporal_guard = bool(cfg["temporal_guard"])
        self.max_patch_l1 = float(cfg.get("max_patch_l1", 0.0))
        self.total_steps = 12
        self.enabled = False
        self.reset()

    def reset(self):
        self.windows = {}
        self.run_count = 0
        self.skip_count = 0

    @staticmethod
    def _pack_ranges(h, ranges):
        parts = [h[s:e] for s, e in ranges] if ranges else [h]
        return torch.cat(parts, dim=0).detach().cpu() if len(parts) > 1 else parts[0].detach().cpu()

    @staticmethod
    def _video_span(layout):
        off = 0
        for s, e, kind in layout.segments:
            if kind in ("audio", "video"):
                if kind == "video":
                    return off, off + (e - s)
                off += (e - s)
        return None

    def _window_key(self, transformer_options):
        cw = transformer_options.get("context_window")
        uuids = tuple(transformer_options.get("uuids", ()))
        if cw is not None and hasattr(cw, "index_list"):
            return (tuple(cw.index_list), uuids)
        return (None, uuids)

    def _get_state(self, key):
        st = self.windows.get(key)
        if st is None:
            st = {
                "prev_in": None,
                "prev_res": None,
                "cached_sigma": None,
                "prev2_res_cpu": None,
                "prev2_sigma": None,
                "accum_l1": 0.0,
                "consec": 0,
                "last_sigma": None,
                "layout_sig": None,
            }
            self.windows[key] = st
        return st

    def run_blocks(self, dm, run_core, h, t_emb, mod_segments, layout, transformer_options):
        import comfy.model_prefetch

        target_ranges = tuple((s, e) for s, e, kind in layout.segments if kind in ("audio", "video"))
        if not target_ranges:
            return run_core(dm, h, t_emb, mod_segments, layout, transformer_options)

        ts = transformer_options.get("sigmas")
        sigma = float(ts.flatten()[0].item()) if torch.is_tensor(ts) else (float(ts) if ts is not None else 1.0)
        shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", getattr(dm, "sigma_shift_video", 12.0)))
        t_base = sigma / max(1e-6, shift_v + sigma * (1.0 - shift_v))
        st = self._get_state(self._window_key(transformer_options))
        layout_sig = (tuple(h.shape), h.dtype, target_ranges)
        if st["layout_sig"] != layout_sig or (st["last_sigma"] is not None and sigma > st["last_sigma"] + 1e-4):
            st.update(
                prev_in=None, prev_res=None, cached_sigma=None, prev2_res_cpu=None,
                prev2_sigma=None, accum_l1=0.0, consec=0, last_sigma=None, layout_sig=layout_sig,
            )
        st["last_sigma"] = sigma

        with comfy.model_prefetch.pause_malloc_graph():
            cur_in = self._pack_ranges(h, target_ranges)

        in_phase = self.detail_protection <= t_base <= self.composition_cutoff
        if _H3_STEP_GATED_ACTIVE[0] and sigma > 0.78:
            in_phase = False
        lg_band = transformer_options.get("_h3_layout_guidance_band")
        if lg_band is not None and lg_band[0] <= sigma <= lg_band[1]:
            in_phase = False
        can_skip = False
        if (
            st["prev_in"] is not None
            and st["prev_res"] is not None
            and st["prev_in"].shape == cur_in.shape
            and in_phase
            and st["consec"] < self.max_consecutive
        ):
            noise_delta = abs((st["cached_sigma"] if st["cached_sigma"] is not None else t_base) - t_base)
            cur_f = cur_in.float()
            prev_f = st["prev_in"].float()
            rel_l1 = float((cur_f - prev_f).abs().mean().item() / (prev_f.abs().mean().item() + 1e-6))
            eff_l1 = rel_l1
            patch_rel = 0.0
            if self.temporal_guard:
                vspan = self._video_span(layout)
                latent_t = int(layout.signature[1]) if len(layout.signature) > 1 else 0
                if vspan is not None and latent_t > 1 and (vspan[1] - vspan[0]) % latent_t == 0:
                    rpf = (vspan[1] - vspan[0]) // latent_t
                    cv = cur_f[vspan[0]:vspan[1]].view(latent_t, rpf, -1)
                    pv = prev_f[vspan[0]:vspan[1]].view(latent_t, rpf, -1)
                    t_rel = float(
                        ((cv - pv).abs().mean(dim=(1, 2)) / pv.abs().mean(dim=(1, 2)).clamp(min=1e-6)).max().item()
                    )
                    eff_l1 = max(eff_l1, t_rel)
                    if self.max_patch_l1 > 0.0 and len(layout.signature) >= 4:
                        hp = (int(layout.signature[2]) + 1) // 2
                        wp = (int(layout.signature[3]) + 1) // 2
                        if hp * wp == rpf and hp >= 3 and wp >= 3:
                            tok_diff = (cv - pv).abs().mean(dim=-1).view(latent_t, 1, hp, wp)
                            tok_ref = pv.abs().mean(dim=-1).view(latent_t, 1, hp, wp)
                            f_ref = tok_ref.mean(dim=(2, 3), keepdim=True).clamp(min=1e-6)
                            p_diff = F.avg_pool2d(tok_diff, kernel_size=3, stride=2, padding=1)
                            p_ref = F.avg_pool2d(tok_ref, kernel_size=3, stride=2, padding=1).clamp(min=f_ref * 0.5)
                            patch_rel = float((p_diff / p_ref).amax().item())
            st["accum_l1"] += eff_l1
            eff_thresh = self.reuse_threshold
            patch_ok = (patch_rel <= self.max_patch_l1) if self.max_patch_l1 > 0.0 else True
            if (
                math.isfinite(st["accum_l1"])
                and noise_delta <= self.max_noise_span
                and st["accum_l1"] < eff_thresh
                and patch_ok
            ):
                can_skip = True
            if os.environ.get("H3_CACHE_DEBUG") == "1":
                logging.info(
                    "[H3CacheDbg] t=%.3f dt=%.3f rel=%.3f eff=%.3f acc=%.3f/%.3f patch=%.3f/%.3f -> %s",
                    t_base, noise_delta, rel_l1, eff_l1, st["accum_l1"], eff_thresh,
                    patch_rel, self.max_patch_l1, "SKIP" if can_skip else "RUN",
                )

        if can_skip:
            self.skip_count += 1
            st["consec"] += 1
            with comfy.model_prefetch.pause_malloc_graph():
                out = h.clone()
                pred_res = st["prev_res"]
                t1 = st["cached_sigma"]
                t2 = st["prev2_sigma"]
                r2_cpu = st["prev2_res_cpu"]
                if r2_cpu is not None and t1 is not None and t2 is not None and abs(t1 - t2) > 1e-5:
                    dt_ratio = max(0.0, min(0.85, (t_base - t1) / (t1 - t2)))
                    if dt_ratio > 1e-4:
                        r1_f = pred_res.float()
                        r2_f = r2_cpu.to(device=pred_res.device, dtype=torch.float32)
                        pred_res = (r1_f + (0.50 * dt_ratio) * (r1_f - r2_f)).to(dtype=pred_res.dtype)
                off = 0
                for s, e in target_ranges:
                    n = e - s
                    out[s:e] = out[s:e] + pred_res[off:off + n].to(device=h.device, dtype=h.dtype)
                    off += n
                return out

        self.run_count += 1
        st["consec"] = 0
        st["accum_l1"] = 0.0
        prev_res_old = st["prev_res"]
        prev_sig_old = st["cached_sigma"]
        st["cached_sigma"] = t_base
        h_out = run_core(dm, h, t_emb, mod_segments, layout, transformer_options)
        with comfy.model_prefetch.pause_malloc_graph():
            out_pack = self._pack_ranges(h_out, target_ranges)
            if prev_res_old is not None and prev_sig_old is not None and prev_sig_old > t_base + 1e-4:
                st["prev2_res_cpu"] = prev_res_old.detach().to(device="cpu", dtype=torch.bfloat16)
                st["prev2_sigma"] = prev_sig_old
            else:
                st["prev2_res_cpu"] = None
                st["prev2_sigma"] = None
            st["prev_in"] = cur_in
            st["prev_res"] = out_pack - cur_in
        return h_out


def _h3_cached_run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
    run_core = type(self)._run_blocks
    bl = transformer_options.get("patches_replace", {}).get("dit", {}).get(("block_loop", 0))
    if bl is None or not getattr(bl, "enabled", False) or len(self.blocks) < 2:
        return run_core(self, h, t_emb, mod_segments, layout, transformer_options)
    return bl.run_blocks(self, run_core, h, t_emb, mod_segments, layout, transformer_options)


def _find_sparse_attn_patch(model_patcher):
    """Locate the attached ComfyUI SparseAttnPatch instance (if any) without coupling to private internals."""
    for cb_store in (getattr(model_patcher, "callbacks", None), model_patcher.model_options.get("callbacks")):
        if not isinstance(cb_store, dict):
            continue
        cleanup_cbs = cb_store.get(comfy.patcher_extension.CallbacksMP.ON_CLEANUP, {})
        entry = cleanup_cbs.get("block_sparse_attention")
        fns = entry if isinstance(entry, (list, tuple)) else ([entry] if entry is not None else [])
        for fn in fns:
            for cell in (getattr(fn, "__closure__", None) or ()):
                obj = cell.cell_contents
                if hasattr(obj, "dense_blocks") and hasattr(obj, "min_tokens"):
                    return obj
    return None


def _estimate_h3_tokens(latent_image, latent_shapes, conds):
    """Return (video_t, video_h, video_w, video_tokens, static_ref_tokens, synced_ref_tok_per_t)."""
    vid_shape = None
    if latent_shapes and len(latent_shapes) >= 1 and len(latent_shapes[0]) == 5:
        vid_shape = latent_shapes[0]
    elif isinstance(latent_image, NestedTensor) and latent_image.tensors and latent_image.tensors[0].ndim == 5:
        vid_shape = tuple(latent_image.tensors[0].shape)
    elif torch.is_tensor(latent_image) and latent_image.ndim == 5:
        vid_shape = tuple(latent_image.shape)
    if vid_shape is None:
        return 0, 0, 0, 0, 0, 0
    t, h, w = int(vid_shape[2]), int(vid_shape[3]), int(vid_shape[4])
    tokens_per_t = max(1, (h // 2) * (w // 2))
    vid_tokens = t * tokens_per_t
    static_ref_tokens = 0
    synced_ref_tok_per_t = 0
    seen_ids = set()
    for cond_list in (conds or {}).values():
        if not isinstance(cond_list, (list, tuple)):
            continue
        for item in cond_list:
            refs = item.get("minimax_refs") if isinstance(item, dict) else None
            if not refs:
                continue
            for r in refs:
                rid = id(r)
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                km = r.get("keep_mask") if isinstance(r, dict) else None
                km_count = int(km.sum().item()) if (torch.is_tensor(km) and km.dtype == torch.bool) else None
                if r.get("kind") in ("video", "video_audio") and r.get("latent_t"):
                    rt = int(r["latent_t"])
                    r_per_t = (int(r["latent_h"]) // 2) * (int(r["latent_w"]) // 2)
                    if rt == t:
                        if km_count is not None:
                            synced_ref_tok_per_t += max(1, (km_count + rt - 1) // rt)
                        else:
                            synced_ref_tok_per_t += r_per_t
                    else:
                        static_ref_tokens += km_count if km_count is not None else (rt * r_per_t)
                elif r.get("kind") == "image" and r.get("latent_h"):
                    full_n = (int(r["latent_h"]) // 2) * (int(r["latent_w"]) // 2)
                    static_ref_tokens += km_count if km_count is not None else full_n
    return t, h, w, vid_tokens, static_ref_tokens, synced_ref_tok_per_t


_H3_ACTIVE_PASS_CONTEXT = []
_H3_LAST_PASS1_AREA = [0]
_H3_CURRENT_STEP_SIGMA = [1.0]
_H3_STEP_GATED_ACTIVE = [False]
_STEP_GATED_MODES = {"p1_gt", "p1_le", "after_p1_layout"}
_TWO_PHASE_RAMP_HALF_WIDTH = 0.0


def _get_active_pass_context():
    return _H3_ACTIVE_PASS_CONTEXT[-1] if _H3_ACTIVE_PASS_CONTEXT else (1, 1.0)


def _is_zero_noise_tensor(noise):
    if noise is None:
        return False
    if isinstance(noise, NestedTensor):
        parts = noise.unbind()
        return bool(parts) and all((part.numel() == 0 or not bool(part.any().item())) for part in parts if torch.is_tensor(part))
    if torch.is_tensor(noise):
        return noise.numel() == 0 or not bool(noise.any().item())
    return False


def _infer_h3_pass_id(start_sigma, h_lat, w_lat, synced_ref_per_t, is_p1_continuation=False):
    lat_area = int(h_lat) * int(w_lat)
    if start_sigma > 0.92:
        if lat_area > 0:
            _H3_LAST_PASS1_AREA[0] = lat_area
        return 1
    p1_area = _H3_LAST_PASS1_AREA[0]
    is_upscaled = (lat_area > int(p1_area * 1.25)) if p1_area > 0 else (lat_area > 2200)
    if is_p1_continuation and not is_upscaled:
        return 1
    return 3 if (is_upscaled or synced_ref_per_t > 0) else 2


def _estimate_active_bypass_lora_gb(model_patcher, pass_id, start_sigma):
    if model_patcher is None:
        return 0.0
    stack = getattr(model_patcher, "model_options", {}).get("_h3_bypass_lora_stack")
    if not stack:
        return 0.22 if getattr(model_patcher, "injections", None) else 0.0
    total_bytes = 0
    seen_adapters = set()
    for _, adapter, strength, gate_mode, split_sigma in stack:
        if abs(float(strength)) < 1e-6:
            continue
        if gate_mode is not None and not _bypass_gate_allows(gate_mode, split_sigma, pass_id, start_sigma):
            continue
        aid = id(adapter)
        if aid in seen_adapters:
            continue
        seen_adapters.add(aid)
        if isinstance(adapter, tuple) and len(adapter) == 2 and adapter[0] == "bias_diff":
            if torch.is_tensor(adapter[1]):
                total_bytes += int(adapter[1].numel()) * min(2, int(adapter[1].element_size()))
            continue
        ws = getattr(adapter, "weights", None)
        if isinstance(ws, (list, tuple)):
            for w in ws:
                if torch.is_tensor(w):
                    # Cast to bf16/fp16 (2 bytes/elem) at inject time on quantized models
                    total_bytes += int(w.numel()) * min(2, int(w.element_size()))
        elif torch.is_tensor(ws):
            total_bytes += int(ws.numel()) * min(2, int(ws.element_size()))
    return total_bytes / (1024 ** 3)


def _h3_bypass_gate_wrapper(sample_fn, *args, **kwargs):
    sigmas = kwargs.get("sigmas")
    if sigmas is None and len(args) > 3:
        sigmas = args[3]
    latent_image = kwargs.get("latent_image")
    if latent_image is None and len(args) > 1:
        latent_image = args[1]
    latent_shapes = kwargs.get("latent_shapes")
    guider = getattr(sample_fn, "class_obj", None)
    start_sigma = float(sigmas[0].item()) if (torch.is_tensor(sigmas) and sigmas.numel() > 0) else 1.0
    _, h_lat, w_lat, _, _, synced_ref_per_t = _estimate_h3_tokens(
        latent_image, latent_shapes, getattr(guider, "conds", None) if guider is not None else None
    )
    noise_in = kwargs.get("noise", args[0] if len(args) > 0 else None)
    mask_in = kwargs.get("denoise_mask", args[4] if len(args) > 4 else None)
    is_p1_cont = (start_sigma <= 0.92 and mask_in is None and _is_zero_noise_tensor(noise_in))
    pass_id = _infer_h3_pass_id(start_sigma, h_lat, w_lat, synced_ref_per_t, is_p1_continuation=is_p1_cont)
    hooks = None
    if guider is not None and getattr(guider, "model_patcher", None) is not None:
        hooks = guider.model_patcher.model_options.get("_h3_bypass_hooks")
    _H3_ACTIVE_PASS_CONTEXT.append((pass_id, start_sigma))
    try:
        if hooks:
            changed = False
            for hk in hooks:
                if hk.sync_for_pass(pass_id, start_sigma):
                    changed = True
            if changed:
                model_management.soft_empty_cache()
        return sample_fn(*args, **kwargs)
    finally:
        _H3_ACTIVE_PASS_CONTEXT.pop()


def _h3_track_step_sigma_wrapper(executor, x, timestep, *args, **kwargs):
    prev = _H3_CURRENT_STEP_SIGMA[0]
    prev_flag = _H3_STEP_GATED_ACTIVE[0]
    _H3_STEP_GATED_ACTIVE[0] = True
    try:
        if torch.is_tensor(timestep) and timestep.numel() > 0:
            _H3_CURRENT_STEP_SIGMA[0] = float(timestep.flatten()[0].item()) / 1000.0
    except Exception:
        pass
    try:
        return executor(x, timestep, *args, **kwargs)
    finally:
        _H3_CURRENT_STEP_SIGMA[0] = prev
        _H3_STEP_GATED_ACTIVE[0] = prev_flag


def _bypass_gate_allows(gate_mode, split_sigma, pass_id, start_sigma):
    if gate_mode is None or gate_mode == "all":
        return True
    if gate_mode == "p1":
        return pass_id == 1
    if gate_mode == "p2":
        return pass_id == 2
    if gate_mode == "p3":
        return pass_id == 3
    if gate_mode == "p12":
        return pass_id in (1, 2)
    if gate_mode == "p23":
        return pass_id in (2, 3)
    if gate_mode in ("p1_gt", "p1_le"):
        return pass_id == 1
    if gate_mode == "after_p1_layout":
        return True
    if gate_mode == "gt":
        return start_sigma > split_sigma
    if gate_mode == "le":
        return start_sigma <= split_sigma
    return True


def _step_gate_weight(gate_mode, split_sigma, pass_id, step_sigma, ramp_hw=_TWO_PHASE_RAMP_HALF_WIDTH):
    """Return smooth cosine blend weight in [0.0, 1.0] for Two-Phase Pass-1 sigma-band LoRAs."""
    if gate_mode not in _STEP_GATED_MODES:
        return 1.0
    if gate_mode == "after_p1_layout" and pass_id != 1:
        return 1.0
    if pass_id != 1:
        return 0.0
    hi = float(split_sigma) + float(ramp_hw)
    lo = float(split_sigma) - float(ramp_hw)
    if step_sigma >= hi:
        ramp_in = 0.0
    elif step_sigma <= lo:
        ramp_in = 1.0
    else:
        # Smooth cosine transition 0 -> 1 as sigma falls from hi -> lo
        u = (hi - step_sigma) / max(1e-6, hi - lo)
        ramp_in = 0.5 * (1.0 - math.cos(math.pi * u))
    if gate_mode == "p1_gt":
        return 1.0 - ramp_in
    return ramp_in


class _MultiBypassForwardHook:
    """Single per-module bypass hook supporting N stacked LoRAs with chunked in-place addmm_ and clean VRAM eject."""

    def __init__(self, module, entries):
        self.module = module
        # entries: list of (adapter, strength, gate_mode, split_sigma)
        self.entries = list(entries)
        self.has_gated = any(e[2] is not None for e in self.entries)
        self.has_step_gated = any(e[2] in _STEP_GATED_MODES for e in self.entries)
        self.injected = False
        self._compute_dtype = None
        self._active_key = None
        self.original_forward = None
        self.original_force_forward = False
        self.gpu_entries = None

    def inject(self, compute_dtype=None):
        if self.injected:
            return
        self.injected = True
        self._compute_dtype = compute_dtype
        pass_id, start_sigma = _get_active_pass_context()
        self.sync_for_pass(pass_id, start_sigma)

    def sync_for_pass(self, pass_id, start_sigma):
        if not self.injected:
            return False
        active_indices = tuple(
            idx
            for idx, (_, strength, gate_mode, split_sigma) in enumerate(self.entries)
            if abs(float(strength)) >= 1e-6
            and (gate_mode is None or _bypass_gate_allows(gate_mode, split_sigma, pass_id, start_sigma))
        )
        if active_indices == self._active_key:
            return False

        self.gpu_entries = None
        if not active_indices:
            if self.original_forward is not None:
                self.module.forward = self.original_forward
                self.module.comfy_force_forward = self.original_force_forward
                self.original_forward = None
            self._active_key = ()
            return True

        import comfy.weight_adapter.bypass as _bypass_mod
        import comfy.weight_adapter.lora as _lora_mod

        device = model_management.get_torch_device()
        dtype = None
        if hasattr(self.module, "weight") and self.module.weight is not None:
            w_dt = self.module.weight.dtype
            if w_dt in (torch.float32, torch.float16, torch.bfloat16):
                dtype = w_dt
        if dtype is None and self._compute_dtype in (torch.float16, torch.bfloat16):
            dtype = self._compute_dtype

        mod_info = _bypass_mod.get_module_type_info(self.module)
        prepared = []
        for idx in active_indices:
            adapter, strength, gate_mode, split_sigma = self.entries[idx]
            if isinstance(adapter, tuple) and len(adapter) == 2 and adapter[0] == "bias_diff":
                diff_b = adapter[1]
                scale = float(strength)
                if abs(scale) < 1e-12:
                    continue
                diff_g = diff_b.to(device=device, dtype=dtype) if dtype is not None else diff_b.to(device=device)
                prepared.append(["bias_diff", diff_g, scale, gate_mode, split_sigma])
            elif (
                isinstance(adapter, _lora_mod.LoRAAdapter)
                and not mod_info["is_conv"]
                and adapter.weights is not None
                and adapter.weights[3] is None
                and adapter.weights[4] is None
            ):
                up, down, alpha = adapter.weights[0], adapter.weights[1], adapter.weights[2]
                rank = down.shape[0]
                scale = (float(alpha) / float(rank) if alpha is not None else 1.0) * float(strength)
                if abs(scale) < 1e-12:
                    continue
                up_g = up.to(device=device, dtype=dtype) if dtype is not None else up.to(device=device)
                down_g = down.to(device=device, dtype=dtype) if dtype is not None else down.to(device=device)
                prepared.append(["linear_lora", up_g, down_g, scale, gate_mode, split_sigma])
            else:
                import copy as _copy

                adp = _copy.copy(adapter)
                adp.multiplier = float(strength)
                adp.is_conv = mod_info["is_conv"]
                adp.conv_dim = mod_info["conv_dim"]
                adp.kernel_size = mod_info["kernel_size"]
                adp.in_channels = mod_info["in_channels"]
                adp.out_channels = mod_info["out_channels"]
                adp.kw_dict = (
                    {
                        "stride": mod_info["stride"],
                        "padding": mod_info["padding"],
                        "dilation": mod_info["dilation"],
                        "groups": mod_info["groups"],
                    }
                    if mod_info["is_conv"]
                    else {}
                )
                if hasattr(adp, "weights") and adp.weights is not None:
                    ws = adp.weights
                    if isinstance(ws, (list, tuple)):
                        moved = [
                            (w.to(device=device, dtype=dtype) if dtype is not None else w.to(device=device))
                            if isinstance(w, torch.Tensor)
                            else w
                            for w in ws
                        ]
                        adp.weights = tuple(moved) if isinstance(ws, tuple) else moved
                    elif isinstance(ws, torch.Tensor):
                        adp.weights = ws.to(device=device, dtype=dtype) if dtype is not None else ws.to(device=device)
                prepared.append(["generic", adp, gate_mode, split_sigma])

        self.gpu_entries = prepared
        if self.original_forward is None:
            self.original_forward = self.module.forward
            self.original_force_forward = getattr(self.module, "comfy_force_forward", False)
            self.module.comfy_force_forward = True
            self.module.forward = self._forward
        self._active_key = active_indices
        return True

    def _forward(self, x, *args, **kwargs):
        base_out = self.original_forward(x, *args, **kwargs)
        entries = self.gpu_entries
        if not entries:
            return base_out
        check_step = self.has_step_gated
        if check_step:
            pass_id, _ = _get_active_pass_context()
            step_sigma = _H3_CURRENT_STEP_SIGMA[0]
        x2 = None
        o2 = None
        n = 0
        for entry in entries:
            kind = entry[0]
            step_w = 1.0
            if check_step:
                gm = entry[-2]
                if gm in _STEP_GATED_MODES:
                    step_w = _step_gate_weight(gm, entry[-1], pass_id, step_sigma)
                    if step_w <= 1e-4:
                        continue
            if kind == "bias_diff":
                diff_b, scale = entry[1], entry[2]
                eff_scale = scale * step_w
                if diff_b.dtype != base_out.dtype:
                    diff_b = diff_b.to(dtype=base_out.dtype)
                    entry[1] = diff_b
                if not base_out.is_contiguous():
                    base_out = base_out.contiguous()
                    o2 = None
                base_out.add_(diff_b, alpha=eff_scale)
                continue
            if kind == "linear_lora":
                up, down, scale = entry[1], entry[2], entry[3]
                eff_scale = scale * step_w
                if up.dtype != x.dtype:
                    up = up.to(dtype=x.dtype)
                    entry[1] = up
                if down.dtype != x.dtype:
                    down = down.to(dtype=x.dtype)
                    entry[2] = down
                if x2 is None:
                    x2 = x.reshape(-1, x.shape[-1])
                    if not base_out.is_contiguous():
                        base_out = base_out.contiguous()
                    o2 = base_out.reshape(-1, base_out.shape[-1])
                    n = x2.shape[0]
                for i in range(0, n, 16384):
                    h = F.linear(x2[i:i + 16384], down)
                    o2[i:i + 16384].addmm_(h, up.t(), alpha=eff_scale)
            else:
                adp = entry[1]
                delta = adp.h(x, base_out)
                if step_w < 0.9999:
                    delta = delta * step_w
                base_out = adp.g(base_out + delta)
                x2 = None
                o2 = None
        return base_out

    def eject(self):
        if self.original_forward is not None:
            self.module.forward = self.original_forward
            self.module.comfy_force_forward = self.original_force_forward
            self.original_forward = None
        self.gpu_entries = None
        self.injected = False
        self._active_key = None


def _get_submodule_by_key(model, key):
    module = model
    try:
        for part in key.split("."):
            module = module[int(part)] if part.isdigit() else getattr(module, part)
        return module
    except (AttributeError, IndexError, KeyError):
        return None


def _append_bypass_lora_stack(model, loaded_specs):
    """Stack one or more loaded bypass LoRA dicts onto model without overwriting previous bypass LoRAs.

    loaded_specs: list of (loaded_dict, strength, gate_mode, split_sigma)
      - gate_mode: None (all passes), 'gt' (start_sigma > split_sigma), or 'le' (start_sigma <= split_sigma).
    """
    m = model.clone()
    prev_stack = list(m.model_options.get("_h3_bypass_lora_stack", ()))
    model_sd = m.model.state_dict()
    model_sd_keys = set(model_sd.keys())
    added_hooks = 0
    matched_keys = set()
    skipped_shape_mismatch = 0

    for loaded, strength, gate_mode, split_sigma in loaded_specs:
        strength = float(strength)
        if abs(strength) < 1e-6 or not loaded:
            continue
        regular_patches = {}
        for key, patch_data in loaded.items():
            if isinstance(patch_data, _weight_adapter.WeightAdapterBase):
                if key in model_sd_keys:
                    base_w = model_sd.get(key)
                    ws = getattr(patch_data, "weights", None)
                    if (
                        torch.is_tensor(base_w)
                        and base_w.ndim == 2
                        and isinstance(ws, (list, tuple))
                        and len(ws) >= 2
                        and torch.is_tensor(ws[0])
                        and torch.is_tensor(ws[1])
                        and ws[0].ndim == 2
                        and ws[1].ndim == 2
                        and (ws[0].shape[0] != base_w.shape[0] or ws[1].shape[1] != base_w.shape[1])
                    ):
                        skipped_shape_mismatch += 1
                        continue
                    mod_key = key[:-7] if key.endswith(".weight") else key
                    prev_stack.append((mod_key, patch_data, strength, gate_mode, float(split_sigma)))
                    added_hooks += 1
                    matched_keys.add(key)
            elif (
                key.endswith(".bias")
                and key in model_sd_keys
                and isinstance(patch_data, tuple)
                and len(patch_data) >= 2
                and patch_data[0] == "diff"
                and isinstance(patch_data[1], (tuple, list))
                and len(patch_data[1]) >= 1
                and torch.is_tensor(patch_data[1][0])
            ):
                mod_key = key[:-5]
                prev_stack.append((mod_key, ("bias_diff", patch_data[1][0]), strength, gate_mode, float(split_sigma)))
                added_hooks += 1
                matched_keys.add(key)
            else:
                regular_patches[key] = patch_data
        if regular_patches:
            matched_keys.update(m.add_patches(regular_patches, strength))
    if skipped_shape_mismatch:
        logging.warning(
            "[MiniMaxH3MultiBypassLoRA] Skipped %d shape-mismatched LoRA tensor(s) (e.g. unpruned 2688-dim AdaLN LoRA on pruned 8-dim checkpoint).",
            skipped_shape_mismatch,
        )

    if not prev_stack:
        return m, matched_keys

    grouped = {}
    has_gated = False
    for mod_key, adapter, strength, gate_mode, split_sigma in prev_stack:
        grouped.setdefault(mod_key, []).append((adapter, strength, gate_mode, split_sigma))
        if gate_mode is not None:
            has_gated = True

    hooks = []
    for mod_key, entries in grouped.items():
        module = _get_submodule_by_key(m.model, mod_key)
        if module is not None and hasattr(module, "weight"):
            hooks.append(_MultiBypassForwardHook(module, entries))

    if hooks:
        def _inject_all(model_patcher):
            comp_dt = getattr(getattr(model_patcher, "model", None), "manual_cast_dtype", None)
            if comp_dt not in (torch.float16, torch.bfloat16):
                try:
                    md = model_patcher.model_dtype()
                    if md in (torch.float16, torch.bfloat16):
                        comp_dt = md
                except Exception:
                    comp_dt = None
            if comp_dt not in (torch.float16, torch.bfloat16):
                comp_dt = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
            for hk in hooks:
                hk.inject(compute_dtype=comp_dt)

        def _eject_all(model_patcher):
            for hk in hooks:
                hk.eject()

        m.set_injections(
            "bypass_lora",
            [comfy.patcher_extension.PatcherInjection(inject=_inject_all, eject=_eject_all)],
        )
        m.model_options["_h3_bypass_lora_stack"] = prev_stack
        m.model_options["_h3_bypass_hooks"] = hooks
        if has_gated:
            m.add_wrapper_with_key(
                comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
                "MiniMaxH3_bypass_lora_gate",
                _h3_bypass_gate_wrapper,
            )
            if any(e[3] in _STEP_GATED_MODES for e in prev_stack):
                m.add_wrapper_with_key(
                    comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
                    "MiniMaxH3_bypass_step_sigma_tracker",
                    _h3_track_step_sigma_wrapper,
                )
    return m, matched_keys


def _install_fast_bypass_lora_patch():
    """Enable chunked in-place addmm_ bypass LoRAs and true multi-LoRA stacking on native LoraLoaderBypassModelOnly."""
    try:
        import comfy.weight_adapter.bypass as _bypass_mod
        import comfy.weight_adapter.lora as _lora_mod
        import comfy.sd as _comfy_sd

        if not getattr(_comfy_sd, "_h3_multi_bypass_patched", False):
            _orig_load_bypass = _comfy_sd.load_bypass_lora_for_models

            def _h3_stacking_load_bypass(model, clip, lora, strength_model, strength_clip):
                if model is None:
                    return _orig_load_bypass(model, clip, lora, strength_model, strength_clip)
                key_map = comfy.lora.model_lora_keys_unet(model.model, {})
                conv_lora = comfy.lora_convert.convert_lora(lora)
                loaded = comfy.lora.load_lora(conv_lora, key_map)
                new_model, _ = _append_bypass_lora_stack(model, [(loaded, strength_model, None, 0.90)])
                new_clip = None
                if clip is not None:
                    _, new_clip = _orig_load_bypass(None, clip, lora, 0.0, strength_clip)
                return (new_model, new_clip)

            _comfy_sd.load_bypass_lora_for_models = _h3_stacking_load_bypass
            _comfy_sd._h3_multi_bypass_patched = True

        if getattr(_bypass_mod.BypassForwardHook, "_h3_fast_addmm_patched", False):
            return
        _orig_bypass_fwd = _bypass_mod.BypassForwardHook._bypass_forward

        def _h3_fast_bypass_forward(self, x, *args, **kwargs):
            adapter = self.adapter
            if (
                isinstance(adapter, _lora_mod.LoRAAdapter)
                and not getattr(adapter, "is_conv", False)
                and adapter.weights is not None
                and adapter.weights[3] is None
                and adapter.weights[4] is None
            ):
                base_out = self.original_forward(x, *args, **kwargs)
                up, down, alpha = adapter.weights[0], adapter.weights[1], adapter.weights[2]
                rank = down.shape[0]
                scale = (float(alpha) / float(rank) if alpha is not None else 1.0) * float(getattr(adapter, "multiplier", 1.0))
                if abs(scale) < 1e-12:
                    return base_out
                if up.dtype != x.dtype:
                    up = up.to(dtype=x.dtype)
                if down.dtype != x.dtype:
                    down = down.to(dtype=x.dtype)
                x2 = x.reshape(-1, x.shape[-1])
                o2 = base_out.reshape(-1, base_out.shape[-1])
                if not o2.is_contiguous():
                    base_out = base_out.contiguous()
                    o2 = base_out.reshape(-1, base_out.shape[-1])
                n = x2.shape[0]
                for i in range(0, n, 16384):
                    h = F.linear(x2[i:i + 16384], down)
                    o2[i:i + 16384].addmm_(h, up.t(), alpha=scale)
                return base_out
            return _orig_bypass_fwd(self, x, *args, **kwargs)

        _bypass_mod.BypassForwardHook._bypass_forward = _h3_fast_bypass_forward
        _bypass_mod.BypassForwardHook._h3_fast_addmm_patched = True
    except Exception:
        pass


_H3_PRUNED_LAYOUT_CACHE = {}


def _install_h3_ref_prune_patch():
    """Idempotently teach MiniMaxH3Model._cond_video_rows to apply optional per-ref keep_mask tensors."""
    try:
        from comfy.ldm.minimax.model import MiniMaxH3Model, patchify_video, VISUAL_COND_TIMESTEP
        if getattr(MiniMaxH3Model, "_h3_ref_prune_patched", False):
            return
        _orig_cond_video_rows = MiniMaxH3Model._cond_video_rows

        def _h3_pruned_cond_video_rows(self, payload, device):
            masks = payload.get("_h3_cond_video_keep_masks")
            if not masks or not any(m is not None for m in masks):
                return _orig_cond_video_rows(self, payload, device)
            rows = []
            aug = payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP)
            seed = int(payload.get("seed", 0))
            latents = payload.get("cond_video_latents", [])
            for idx, z in enumerate(latents):
                r = patchify_video(z.to(torch.float32), self.patch_size)
                if aug < 1.0:
                    gen = torch.Generator("cpu").manual_seed(seed)
                    noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
                    r = aug * r + (1.0 - aug) * noise.to(r.device)
                m = masks[idx] if idx < len(masks) else None
                if m is not None and m.numel() == r.shape[0]:
                    r = r[m.to(r.device)]
                rows.append(r.to(device))
            return torch.cat(rows, dim=0) if rows else None

        MiniMaxH3Model._cond_video_rows = _h3_pruned_cond_video_rows
        MiniMaxH3Model._h3_ref_prune_patched = True
    except Exception as exc:
        logging.warning("[MiniMaxH3RefPrune] Failed to install _cond_video_rows patch: %s", exc)


def _compact_h3_layout_with_masks(orig_layout, refs):
    """Return a compacted PackedLayout keeping exact 3D RoPE position_ids for surviving ref tokens."""
    ref_img_masks = []
    for blk in refs or ():
        if isinstance(blk, dict) and blk.get("kind") in ("image", "video", "video_audio"):
            km = blk.get("keep_mask")
            ref_img_masks.append(km if (torch.is_tensor(km) and km.dtype == torch.bool) else None)
    if not any(m is not None for m in ref_img_masks):
        return orig_layout

    cache_key = (
        orig_layout.signature,
        tuple(orig_layout.segments),
        tuple((id(m), int(m.numel()), int(m.sum().item())) if m is not None else None for m in ref_img_masks),
    )
    cached = _H3_PRUNED_LAYOUT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    keep_seq = torch.ones(orig_layout.seq_len, dtype=torch.bool)
    new_segments = []
    img_pos, img_update = [], []
    audio_pos, audio_update = [torch.zeros(0, dtype=torch.long)], [torch.zeros(0, dtype=torch.bool)]
    ref_idx = 0
    row = 0
    for a, b, kind in orig_layout.segments:
        n = b - a
        if kind == "ref_img":
            km = ref_img_masks[ref_idx] if ref_idx < len(ref_img_masks) else None
            ref_idx += 1
            if km is not None and km.numel() == n:
                keep_seq[a:b] = km.cpu()
                n = int(km.sum().item())
        if n <= 0:
            continue
        new_segments.append((row, row + n, kind))
        if kind in ("cond", "ref_img", "video"):
            img_pos.append(torch.arange(row, row + n, dtype=torch.long))
            img_update.append(torch.ones(n, dtype=torch.bool) if kind == "video" else torch.zeros(n, dtype=torch.bool))
        elif kind in ("cond_audio", "ref_audio", "audio"):
            audio_pos.append(torch.arange(row, row + n, dtype=torch.long))
            audio_update.append(torch.ones(n, dtype=torch.bool) if kind == "audio" else torch.zeros(n, dtype=torch.bool))
        row += n

    new_layout = copy.copy(orig_layout)
    new_layout.seq_len = row
    new_layout.position_ids = orig_layout.position_ids[keep_seq]
    new_layout.segments = new_segments
    new_layout.img_pos = torch.cat(img_pos) if img_pos else torch.zeros(0, dtype=torch.long)
    new_layout.img_update = torch.cat(img_update) if img_update else torch.zeros(0, dtype=torch.bool)
    new_layout.audio_pos = torch.cat(audio_pos)
    new_layout.audio_update = torch.cat(audio_update)
    if len(_H3_PRUNED_LAYOUT_CACHE) >= 8:
        _H3_PRUNED_LAYOUT_CACHE.pop(next(iter(_H3_PRUNED_LAYOUT_CACHE)))
    _H3_PRUNED_LAYOUT_CACHE[cache_key] = new_layout
    return new_layout


class MiniMaxH3FastPatch(io.ComfyNode):
    """All-in-one zero-reload acceleration patch for MiniMax H3 (Bypass LoRA + Pass-2 Gating + Spark-Attn + Block Cache)."""

    @classmethod
    def define_schema(cls):
        loras = ["none"] + folder_paths.get_filename_list("loras")
        return io.Schema(
            node_id="MiniMaxH3FastPatch",
            display_name="MiniMax H3 Fast Patch (Shared Pass 1 & 2)",
            category=CATEGORY,
            description=(
                "Connect ONE shared MODEL wire from this node to BOTH Pass 1 and Pass 2 to eliminate the 25-40s "
                "model-reload penalty between passes. Applies Comfy Kitchen dense attention (<12K tokens) with "
                "automatic Spark-Attn (>=12K tokens), 8.6x faster Bypass LoRA loading on INT8 ConvRot models, "
                "automatic Pass-2-only refiner LoRA gating, optional Pass-1 block caching, and FP16 accumulation."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "attention_mode",
                    options=["auto_spark", "sol_attn", "sla", "dense_comfy_kitchen", "spark_always"],
                    default="auto_spark",
                    tooltip="auto_spark runs dense Comfy Kitchen INT8 attention below spark_min_tokens and Spark-Attn above it; sol_attn uses adaptive Sol-Attn (extra_tokens=256); sla uses Sparse-Linear Attention (for SLA-distilled weights).",
                ),
                io.Float.Input(
                    "spark_keep_percent",
                    default=20.0,
                    min=5.0,
                    max=95.0,
                    step=1.0,
                    tooltip="Percent of key blocks Spark-Attn keeps exact (20% matches ComfyUI default for crisp detail; Pass 1 stays 100% dense up to 24K tokens under auto_spark).",
                ),
                io.Int.Input(
                    "spark_min_tokens",
                    default=16384,
                    min=0,
                    max=1 << 20,
                    step=512,
                    tooltip="Sequences shorter than this stay dense on Comfy Kitchen INT8 attention (under auto_spark, Pass 1 automatically stays dense up to 24K tokens to protect 5s-10s base quality).",
                ),
                io.Combo.Input(
                    "ref_sparsity",
                    options=["exact_kv_and_rows", "text_and_audio", "exact_kv"],
                    default="exact_kv_and_rows",
                    tooltip="exact_kv_and_rows protects all conditioning (FL2VA default); text_and_audio sparsifies visual references on Ref2VA (ComfyUI v0.48+).",
                ),
                io.Combo.Input(
                    "bypass_lora",
                    options=loras,
                    default="none",
                    tooltip="Optional Bypass LoRA applied to both passes (e.g. Pika H3 Flex). 8.6x faster and sharper than standard LoRA on INT8 ConvRot.",
                ),
                io.Float.Input("bypass_lora_strength", default=1.0, min=-2.0, max=2.0, step=0.05),
                io.Combo.Input(
                    "pass2_refiner_lora",
                    options=loras,
                    default="none",
                    tooltip="Optional Pass-2-only Bypass LoRA (e.g. open_regenerate_2k_refiner). Automatically OFF during Pass 1 and ON during Pass 2 with 0s reload.",
                ),
                io.Float.Input("pass2_refiner_strength", default=0.7, min=0.0, max=2.0, step=0.05),
                io.Float.Input(
                    "pass2_max_sigma",
                    default=0.90,
                    min=0.10,
                    max=0.99,
                    step=0.01,
                    tooltip="Sampling runs starting at or below this sigma are treated as Pass 2 (enables pass2_refiner_lora and disables block_cache).",
                ),
                io.Combo.Input(
                    "block_cache",
                    options=["off", "safe", "balanced", "fast"],
                    default="off",
                    tooltip="Pass-1 100%-skip Diffusion Cache with 3x3 spatial-patch & temporal guard (skips all 50 blocks in CPU RAM; 'balanced' runs 9/12 NFEs on beta 12 cleanly across anime & live-action; auto-off on Pass 2 or <=7 steps).",
                ),
                io.Boolean.Input(
                    "fp16_accumulation",
                    default=True,
                    tooltip="Enable CUDA FP16 matmul accumulation on Ada/Ampere GPUs (~1.25x-1.35x faster DiT + VAE).",
                ),
                io.String.Input(
                    "spark_dense_blocks",
                    default="39-42, 49",
                    optional=True,
                    tooltip="Comma-separated block indices/ranges kept dense under Spark-Attn ('39-42, 49' preserves fine detail and prevents color bleed at high res).",
                ),
                io.Boolean.Input(
                    "auto_oom_guard",
                    default=True,
                    optional=True,
                    tooltip="Automatically protects 5s-10s 4x-expanded clips and 1080p/1088p renders from VRAM OOM: keeps up to ~56K-60K tokens single-pass on 8 GB, evicts finished auxiliary models before Pass 3, and engages optimal MiniMaxH3ContextWindows above budget.",
                ),
                io.Float.Input(
                    "sparse_start_percent",
                    default=0.15,
                    min=0.0,
                    max=0.60,
                    step=0.05,
                    optional=True,
                    tooltip="Pass-1 fraction of steps kept dense before Sol-Attn/Spark-Attn starts (0.15 keeps the first 2-3 high-sigma layout steps dense for crisp composition & faces; Pass 2/3 always start sparse immediately).",
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        attention_mode="auto_spark",
        spark_keep_percent=20.0,
        spark_min_tokens=16384,
        ref_sparsity="exact_kv_and_rows",
        bypass_lora="none",
        bypass_lora_strength=1.0,
        pass2_refiner_lora="none",
        pass2_refiner_strength=0.7,
        pass2_max_sigma=0.90,
        block_cache="off",
        fp16_accumulation=True,
        spark_dense_blocks="39-42, 49",
        auto_oom_guard=True,
        sparse_start_percent=0.15,
    ):
        if torch.cuda.is_available() and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            torch.backends.cuda.matmul.allow_fp16_accumulation = bool(fp16_accumulation)

        _install_fast_bypass_lora_patch()
        _install_h3_ref_prune_patch()

        # Enable chunked SwiGLU MLP on long HD sequences (>8192 tokens) to cut peak activation VRAM by ~0.8-1.2 GB
        # with bit-identical math and zero malloc_graph breaks, keeping 3-5s dilated 768p clips full-context on 8 GB GPUs.
        try:
            from comfy.ldm.minimax.model import MLP as _H3MLP
            if not getattr(_H3MLP, "_h3_chunked_mlp_patched", False):
                _orig_mlp_fwd = _H3MLP.forward

                def _h3_chunked_mlp_forward(self, x):
                    n = x.shape[0]
                    if n <= 8192:
                        return _orig_mlp_fwd(self, x)
                    out = torch.empty_like(x)
                    for i in range(0, n, 4096):
                        out[i:i + 4096] = comfy.ops.linear_input_act(self.fc2, self.fc1(x[i:i + 4096]), "swiglu")
                    return out

                _H3MLP.forward = _h3_chunked_mlp_forward
                _H3MLP._h3_chunked_mlp_patched = True
        except Exception:
            pass

        from comfy_extras.nodes_model_advanced import ModelAttentionBackend
        from comfy_extras.nodes_sparse_attention import BlockSparseAttention

        m = ModelAttentionBackend.execute(model, "comfy kitchen attention").result[0]

        # Unified single BypassInjectionManager for both shared bypass_lora and Pass-2-gated refiner LoRA.
        use_main = bypass_lora and bypass_lora != "none" and abs(float(bypass_lora_strength)) > 1e-6
        use_p2 = pass2_refiner_lora and pass2_refiner_lora != "none" and float(pass2_refiner_strength) > 1e-6
        if use_main or use_p2:
            key_map = comfy.lora.model_lora_keys_unet(m.model, {})
            specs = []
            if use_main:
                specs.append((comfy.lora.load_lora(_load_cached_lora_sd(bypass_lora), key_map), float(bypass_lora_strength), None, 0.90))
            if use_p2:
                specs.append((comfy.lora.load_lora(_load_cached_lora_sd(pass2_refiner_lora), key_map), float(pass2_refiner_strength), "le", float(pass2_max_sigma)))
            m, _ = _append_bypass_lora_stack(m, specs)

        eff_min = 0 if attention_mode == "spark_always" else int(spark_min_tokens)
        if attention_mode in ("auto_spark", "spark_always", "sol_attn", "sla"):
            # Gracefully fall back if running an older ComfyUI without text_and_audio sink mode.
            eff_sink = ref_sparsity
            eff_dense = str(spark_dense_blocks or "").strip()
            eff_start_pct = float(sparse_start_percent) if attention_mode in ("sol_attn", "auto_spark") else 0.0
            if attention_mode == "sol_attn":
                sel = {"selection": "sol-attn", "tau": 1.3}
                eff_extra_tok = 256
            elif attention_mode == "sla":
                sel = {"selection": "sla", "keep_percent": float(spark_keep_percent)}
                eff_extra_tok = 64
            else:
                sel = {"selection": "spark-attn", "keep_percent": float(spark_keep_percent)}
                eff_extra_tok = 0
            try:
                m = BlockSparseAttention.execute(
                    m,
                    selection=sel,
                    start_percent=eff_start_pct,
                    end_percent=1.0,
                    dense_blocks=eff_dense,
                    min_tokens=eff_min,
                    extra_tokens=eff_extra_tok,
                    sink_conditioning=eff_sink,
                    verbose=False,
                ).result[0]
            except Exception:
                m = BlockSparseAttention.execute(
                    m,
                    selection=sel,
                    start_percent=eff_start_pct,
                    end_percent=1.0,
                    dense_blocks=eff_dense,
                    min_tokens=eff_min,
                    extra_tokens=eff_extra_tok,
                    sink_conditioning="exact_kv_and_rows",
                    verbose=False,
                ).result[0]

        cache_obj = None
        if block_cache in ("safe", "balanced", "fast"):
            dm = m.model.diffusion_model
            if callable(getattr(type(dm), "_run_blocks", None)):
                m = m.clone()
                cache_obj = _H3DiffusionCache(preset=block_cache)
                m.add_object_patch("diffusion_model._run_blocks", types.MethodType(_h3_cached_run_blocks, dm))
                m.set_model_patch_replace(cache_obj, "dit", "block_loop", 0)

        sparse_patch = _find_sparse_attn_patch(m)
        ctx_mem_scale = [1.0]
        if auto_oom_guard:
            comfy.context_windows.create_prepare_sampling_wrapper(m)

            def _h3_packed_prepare_sampling(executor, model_obj, noise_shape, conds, *p_args, **p_kwargs):
                scale = ctx_mem_scale[0]
                if scale < 0.999 and len(noise_shape) == 3 and noise_shape[1] == 1:
                    noise_shape = list(noise_shape)
                    noise_shape[2] = max(1, int(round(noise_shape[2] * scale)))
                return executor(model_obj, noise_shape, conds, *p_args, **p_kwargs)

            m.add_wrapper_with_key(
                comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING,
                "MiniMaxH3FastPatch_packed_ctx_clamp",
                _h3_packed_prepare_sampling,
            )

        if use_p2 or cache_obj is not None or auto_oom_guard:
            max_sig = float(pass2_max_sigma)
            oom_guard_on = bool(auto_oom_guard)

            def _outer_sample_gate(sample_fn, *args, **kwargs):
                sigmas = kwargs.get("sigmas")
                if sigmas is None and len(args) > 3:
                    sigmas = args[3]
                latent_image = kwargs.get("latent_image")
                if latent_image is None and len(args) > 1:
                    latent_image = args[1]
                latent_shapes = kwargs.get("latent_shapes")
                n_steps = max(0, len(sigmas) - 1) if torch.is_tensor(sigmas) else 0
                start_sigma = float(sigmas[0].item()) if (torch.is_tensor(sigmas) and sigmas.numel() > 0) else 1.0
                is_pass2 = start_sigma <= max_sig
                is_refine = start_sigma < 0.99
                if cache_obj is not None:
                    cache_obj.reset()
                    cache_obj.total_steps = max(1, n_steps)
                    cache_obj.enabled = (not is_refine) and (n_steps >= 8)

                guider = getattr(sample_fn, "class_obj", None)
                saved_dense_blocks = None
                saved_topk_ratio = None
                saved_sink_cond = None
                saved_min_tokens = None
                saved_sigma_start = None
                added_ctx_handler = False
                ctx_mem_scale[0] = 1.0
                if oom_guard_on and guider is not None:
                    t_lat, h_lat, w_lat, vid_tok, static_ref_tok, synced_ref_per_t = _estimate_h3_tokens(
                        latent_image, latent_shapes, getattr(guider, "conds", None)
                    )
                    ref_tok = static_ref_tok + synced_ref_per_t * t_lat
                    total_tok = vid_tok + ref_tok
                    if total_tok > 0 and t_lat > 0:
                        vram_gb = 8.0
                        dev = getattr(guider.model_patcher, "load_device", None)
                        if dev is not None and dev.type == "cuda" and torch.cuda.is_available():
                            vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
                        noise_in = kwargs.get("noise", args[0] if len(args) > 0 else None)
                        mask_in = kwargs.get("denoise_mask", args[4] if len(args) > 4 else None)
                        is_p1_cont = (start_sigma <= 0.92 and mask_in is None and _is_zero_noise_tensor(noise_in))
                        pass_id = _infer_h3_pass_id(start_sigma, h_lat, w_lat, synced_ref_per_t, is_p1_continuation=is_p1_cont)
                        active_lora_gb = _estimate_active_bypass_lora_gb(guider.model_patcher, pass_id, start_sigma)
                        excess_lora_gb = max(0.0, active_lora_gb - 0.20)
                        accum_gb = min(0.35, max(0.0, (vid_tok - 120_000) / 600_000.0))
                        extra_res_gb = max(0.0, (model_management.extra_reserved_memory() / (1024 ** 3)) - 2.0)
                        eff_topk = float(getattr(sparse_patch, "topk_ratio", 0.10)) if sparse_patch is not None else 0.10
                        if is_refine and n_steps == 1 and eff_topk > 0.16:
                            eff_topk = 0.16
                        spark_extra_gb = max(0.0, (eff_topk - 0.10) * 6.0) if (is_refine and total_tok > 50_000) else 0.0
                        eff_vram_gb = max(3.2, vram_gb - excess_lora_gb * 2.2 - accum_gb - extra_res_gb - spark_extra_gb)
                        vram_scale = max(0.35, eff_vram_gb / 8.0)
                        has_active_lora = (
                            use_main
                            or (use_p2 and is_pass2)
                            or active_lora_gb > 0.01
                        )
                        dense_budget = int(28_000 * vram_scale)
                        full_ctx_budget = int((56_000 if has_active_lora else 60_000) * vram_scale)
                        # Pass-1 Quality Guard: 5s-10s clips (10K-22K tokens) should never suffer 10% Spark-Attn
                        # from step 1 while forming global lighting, faces, and composition. Keep Pass 1 dense
                        # up to 24K tokens (under auto_spark), and if larger keep the first 25% of steps dense + >=20% Spark.
                        if is_refine and sparse_patch is not None and getattr(sparse_patch, "sigma_start", 1e9) < 1e8:
                            # Pass 2 / Pass 3 / Stage-1B refinements already have locked layout; start sparse immediately.
                            saved_sigma_start = sparse_patch.sigma_start
                            sparse_patch.sigma_start = 1e9
                        if (
                            not is_refine
                            and attention_mode == "sol_attn"
                            and sparse_patch is not None
                            and total_tok >= eff_min
                        ):
                            logging.info(
                                "[MiniMaxH3FastPatch] Pass-1 Sol-Attn (%s): %d visual+ref tokens -> dense first %.0f%% steps, Sol-Attn (tau=1.3, extra=256) afterward.",
                                getattr(sparse_patch, "sink_conditioning", "exact_kv_and_rows"),
                                total_tok,
                                float(sparse_start_percent) * 100.0,
                            )
                        if (
                            not is_refine
                            and attention_mode == "auto_spark"
                            and sparse_patch is not None
                            and getattr(sparse_patch, "spark_attn", False)
                        ):
                            p1_dense_cap = min(24_000, dense_budget)
                            if total_tok < p1_dense_cap and sparse_patch.min_tokens < p1_dense_cap:
                                saved_min_tokens = sparse_patch.min_tokens
                                sparse_patch.min_tokens = p1_dense_cap
                                logging.info(
                                    "[MiniMaxH3FastPatch] Pass-1 Quality Guard: %d tokens < %d -> keeping Pass 1 100%% dense.",
                                    total_tok, p1_dense_cap,
                                )
                            elif total_tok >= p1_dense_cap:
                                if getattr(sparse_patch, "topk_ratio", 0.0) < 0.20:
                                    saved_topk_ratio = sparse_patch.topk_ratio
                                    sparse_patch.topk_ratio = 0.20
                                try:
                                    ms_obj = guider.model_patcher.get_model_object("model_sampling")
                                    p1_sig_start = float(ms_obj.percent_to_sigma(0.25))
                                    if getattr(sparse_patch, "sigma_start", 1e9) > p1_sig_start:
                                        saved_sigma_start = sparse_patch.sigma_start
                                        sparse_patch.sigma_start = p1_sig_start
                                except Exception:
                                    pass
                                logging.info(
                                    "[MiniMaxH3FastPatch] Pass-1 Quality Guard: %d tokens >= %d -> dense first 25%% steps, >=20%% Spark afterward.",
                                    total_tok, p1_dense_cap,
                                )
                        drop_dense = (
                            total_tok > dense_budget
                            or (vram_gb <= 10.5 and is_refine and total_tok >= max(20_000, eff_min))
                        )
                        if drop_dense and sparse_patch is not None and sparse_patch.dense_blocks:
                            saved_dense_blocks = sparse_patch.dense_blocks
                            sparse_patch.dense_blocks = set()
                            logging.info(
                                "[MiniMaxH3FastPatch] Auto-OOM Guard: %d tokens (%.1f GB GPU); switching all blocks to sparse attention (saves ~1.2 GB VRAM & 0 graph breaks).",
                                total_tok, vram_gb,
                            )
                        # On full-length OpenRegenerate-IC video refs, text_and_audio routes IC ref tokens cleanly
                        # through Spark-Attn (both faster and +0.5 dB higher adherence than exact_kv/exact_kv_and_rows),
                        # while Pass-1 Ref2V image refs keep exact_kv_and_rows.
                        if (
                            synced_ref_per_t > 0
                            and sparse_patch is not None
                            and getattr(sparse_patch, "spark_attn", False)
                        ):
                            if getattr(sparse_patch, "sink_conditioning", "") != "text_and_audio":
                                saved_sink_cond = sparse_patch.sink_conditioning
                                sparse_patch.sink_conditioning = "text_and_audio"
                            if is_refine and total_tok > dense_budget and getattr(sparse_patch, "topk_ratio", 0.0) > 0.12:
                                saved_topk_ratio = sparse_patch.topk_ratio
                                sparse_patch.topk_ratio = 0.12
                        # On high-token 1-step Pass-3 spatial polish (no IC ref), spark 8% + exact_kv matches spark 12%
                        # while saving ~3-5s per clip.
                        elif (
                            is_refine
                            and n_steps == 1
                            and total_tok > dense_budget
                            and sparse_patch is not None
                            and getattr(sparse_patch, "spark_attn", False)
                        ):
                            if getattr(sparse_patch, "topk_ratio", 0.0) > 0.16:
                                saved_topk_ratio = sparse_patch.topk_ratio
                                sparse_patch.topk_ratio = 0.16
                            if ref_tok == 0 and getattr(sparse_patch, "sink_conditioning", "") in ("exact_kv_and_rows", "text_and_audio"):
                                saved_sink_cond = sparse_patch.sink_conditioning
                                sparse_patch.sink_conditioning = "exact_kv"
                        should_unload_aux = (not is_refine and vram_gb <= 16.5) or (is_refine and total_tok > dense_budget)
                        if should_unload_aux:
                            try:
                                cur_mp = guider.model_patcher
                                unloaded_aux = []
                                for idx_m in range(len(model_management.current_loaded_models) - 1, -1, -1):
                                    lm = model_management.current_loaded_models[idx_m]
                                    if lm.model is cur_mp or lm.model.is_clone(cur_mp):
                                        continue
                                    cls_name = lm.model.model.__class__.__name__ if getattr(lm.model, "model", None) is not None else ""
                                    if cls_name == "MiniMaxH3":
                                        continue
                                    is_te_or_aux = (not is_refine) or cls_name in ("MiniMaxH3LatentUpscaler", "TaoMateSpatialLatentUpscaler", "MiniMaxH3AudioVAE", "MiniMaxH3VideoVAE", "AutoencoderKL")
                                    if is_te_or_aux:
                                        lm.model_unload()
                                        model_management.current_loaded_models.pop(idx_m)
                                        unloaded_aux.append(cls_name or type(lm.model).__name__)
                                if unloaded_aux:
                                    stage_lbl = "Pass-3" if is_refine else "Pass-1"
                                    logging.info(
                                        "[MiniMaxH3FastPatch] Auto-OOM Guard: unloaded auxiliary model(s) before %s: %s.",
                                        stage_lbl, ", ".join(unloaded_aux),
                                    )
                                    gc.collect()
                                    model_management.soft_empty_cache()
                            except Exception:
                                pass
                        if total_tok > full_ctx_budget and "context_handler" not in guider.model_options:
                            tokens_per_t = max(1, (h_lat // 2) * (w_lat // 2))
                            eff_tokens_per_t = tokens_per_t + synced_ref_per_t
                            win_budget = int((52_000 if has_active_lora else 56_000) * vram_scale)
                            avail_tok = max(12_000, win_budget - static_ref_tok)
                            raw_t = max(7, avail_tok // eff_tokens_per_t)
                            # Snap window length down to MiniMax H3's 5*k + 2 chunk boundary
                            max_win_t = max(7, ((raw_t - 2) // 5) * 5 + 2)
                            if max_win_t < t_lat:
                                # Full-length IC video refs and short high-res Pass-3 refine windows (<=22t, e.g. 1088p+)
                                # are already anchored by Pass 1+2, so 2t (5f) pyramid overlap cuts window count ~40%
                                # while staying seam-free on 10s+ clips.
                                ov_t = 2 if (synced_ref_per_t > 0 or max_win_t < 17 or (is_refine and max_win_t <= 22)) else 7
                                # Shrink window to minimal 5*k+2 size keeping the same window count (avoids wasted overlap)
                                stride_max = max(1, max_win_t - ov_t)
                                n_wins = max(2, math.ceil((t_lat - ov_t) / stride_max))
                                min_win_raw = math.ceil((t_lat + (n_wins - 1) * ov_t) / n_wins)
                                win_t = min(max_win_t, max(ov_t + 5, ((min_win_raw - 2 + 4) // 5) * 5 + 2))
                                ctx_mem_scale[0] = float(win_t) / float(t_lat)
                                model_management.soft_empty_cache()
                                ctx_kwargs = dict(
                                    context_schedule=comfy.context_windows.get_matching_context_schedule(
                                        comfy.context_windows.ContextSchedules.STATIC_STANDARD
                                    ),
                                    fuse_method=comfy.context_windows.get_matching_fuse_method(
                                        comfy.context_windows.ContextFuseMethods.PYRAMID
                                    ),
                                    context_length=win_t,
                                    context_overlap=ov_t,
                                    context_stride=1,
                                    closed_loop=False,
                                    dim=2,
                                    freenoise=False,
                                    causal_window_fix=False,
                                )
                                if not is_refine and n_steps >= 4:
                                    try:
                                        guider.model_options["context_handler"] = comfy.context_windows.IndexListContextHandler(
                                            **ctx_kwargs, sequential_steps=2, sequential_carry=2,
                                        )
                                    except TypeError:
                                        guider.model_options["context_handler"] = comfy.context_windows.IndexListContextHandler(**ctx_kwargs)
                                else:
                                    guider.model_options["context_handler"] = comfy.context_windows.IndexListContextHandler(**ctx_kwargs)
                                added_ctx_handler = True
                                logging.info(
                                    "[MiniMaxH3FastPatch] Auto-OOM Guard: %d tokens (%dt x %dx%d) > %.1f GB budget (%d, active_lora=%.2f GB, eff_vram=%.1f GB); "
                                    "engaging MiniMaxH3ContextWindows (length=%dt/%df, overlap=%dt/%df).",
                                    total_tok, t_lat, w_lat * 16, h_lat * 16, vram_gb, full_ctx_budget, active_lora_gb, eff_vram_gb,
                                    win_t, ((win_t - 2) // 5) * 17 + 5, ov_t, ((ov_t - 2) // 5) * 17 + 5,
                                )
                try:
                    return sample_fn(*args, **kwargs)
                finally:
                    ctx_mem_scale[0] = 1.0
                    if saved_dense_blocks is not None and sparse_patch is not None:
                        sparse_patch.dense_blocks = saved_dense_blocks
                    if saved_topk_ratio is not None and sparse_patch is not None:
                        sparse_patch.topk_ratio = saved_topk_ratio
                    if saved_sink_cond is not None and sparse_patch is not None:
                        sparse_patch.sink_conditioning = saved_sink_cond
                    if saved_min_tokens is not None and sparse_patch is not None:
                        sparse_patch.min_tokens = saved_min_tokens
                    if saved_sigma_start is not None and sparse_patch is not None:
                        sparse_patch.sigma_start = saved_sigma_start
                    if added_ctx_handler and guider is not None:
                        guider.model_options.pop("context_handler", None)
                    if cache_obj is not None and cache_obj.enabled and (cache_obj.run_count + cache_obj.skip_count > 0):
                        logging.info(
                            "[MiniMaxH3FastPatch] DiffusionCache Pass 1: ran %d, skipped %d of %d steps.",
                            cache_obj.run_count, cache_obj.skip_count, cache_obj.run_count + cache_obj.skip_count,
                        )
                    if cache_obj is not None:
                        cache_obj.enabled = False
                        cache_obj.reset()

            m.add_wrapper(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, _outer_sample_gate)

        # Continuous-ODE step-gated ref drop + 3D-RoPE-preserving reference token pruning:
        # 1) Strips video refs tagged with ic_drop_sigma or ref_drop_sigma once sigma <= drop_at.
        # 2) Compacts layout & cond_video_latents for refs carrying keep_mask while preserving exact (t,h,w) RoPE.
        def _h3_ic_step_drop(executor, x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
            payload = minimax_payload
            if isinstance(payload, dict) and payload.get("refs"):
                sigma_v = float(timestep.flatten()[0].item()) / 1000.0
                vt = int(x[0].shape[2])
                kept = []
                dropped = False
                for blk in payload["refs"]:
                    if isinstance(blk, dict) and blk.get("kind") in ("video", "video_audio"):
                        ic_drop = float(blk.get("ic_drop_sigma", 0.0) or 0.0)
                        ref_drop = float(blk.get("ref_drop_sigma", 0.0) or 0.0)
                        if ic_drop > 0.0 and sigma_v <= ic_drop and int(blk.get("latent_t", -1)) == vt:
                            dropped = True
                            continue
                        if ref_drop > 0.0 and sigma_v <= ref_drop:
                            full_n = int(blk["latent_t"]) * (int(blk["latent_h"]) // 2) * (int(blk["latent_w"]) // 2)
                            nb = dict(blk)
                            nb["keep_mask"] = torch.zeros(full_n, dtype=torch.bool)
                            kept.append(nb)
                            continue
                    kept.append(blk)
                if dropped:
                    payload = {k: v for k, v in payload.items() if k != "layout"}
                    payload["refs"] = kept
                    kfs = payload.get("keyframes") or []
                    payload["cond_video_latents"] = (
                        [kf["latent"] for kf in kfs if kf.get("latent") is not None]
                        + [r["latent"] for r in kept if isinstance(r, dict) and "latent" in r]
                    )
                    payload["cond_audio_latents"] = (
                        [kf["audio_latent"] for kf in kfs if kf.get("audio_latent") is not None]
                        + [r["audio_latent"] for r in kept if isinstance(r, dict) and r.get("audio_latent") is not None]
                    )
                active_refs = payload.get("refs") or []
                has_masks = any(
                    isinstance(r, dict) and torch.is_tensor(r.get("keep_mask"))
                    for r in active_refs
                )
                if has_masks:
                    if payload is minimax_payload:
                        payload = dict(payload)
                    kfs = payload.get("keyframes") or []
                    vid_masks = [None for kf in kfs if kf.get("latent") is not None]
                    for r in active_refs:
                        if isinstance(r, dict) and "latent" in r:
                            vid_masks.append(r.get("keep_mask"))
                    payload["_h3_cond_video_keep_masks"] = vid_masks
                    orig_layout = payload.get("layout")
                    if orig_layout is None:
                        from comfy.ldm.minimax.model import PackedLayout
                        vs = x[0].shape
                        orig_layout = PackedLayout(
                            context.shape[1], int(vs[2]), (int(vs[3]) + 1) // 2 * 2, (int(vs[4]) + 1) // 2 * 2,
                            int(x[1].shape[-1]), keyframes=payload.get("keyframes"), refs=active_refs,
                        )
                    payload["layout"] = _compact_h3_layout_with_masks(orig_layout, active_refs)
            return executor(x, timestep, context, transformer_options, minimax_payload=payload, **kwargs)

        m.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            "MiniMaxH3FastPatch_ic_step_opt",
            _h3_ic_step_drop,
        )

        return io.NodeOutput(m)


class MiniMaxH3ICUpscaleCondition(io.ComfyNode):
    """Prepare OpenRegenerate-IC conditioning & audio-locked latent for native Pass-3 sampling."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ICUpscaleCondition",
            display_name="MiniMax H3 OpenRegenerate-IC Prep",
            category=CATEGORY,
            description=(
                "Attaches the clean pre-upscale (de-smeared) video latent into minimax_refs for Open-H3-Regenerate-2K-IC "
                "without a VAE/Qwen roundtrip, locks Pass-1 stereo audio at sigma 0, and optionally re-anchors crisp "
                "full-resolution I2V/FL2V keyframes at the target resolution. Pairs directly with native "
                "MiniMaxH3LatentUpscaleWithModel, LoraLoaderBypassModelOnly, ManualSigmas, and SamplerCustomAdvanced."
            ),
            inputs=[
                io.Conditioning.Input("conditioning"),
                io.Latent.Input("ref_latent", tooltip="Clean low-res (Pass-2 de-smeared) AV/video latent to inject as the In-Context reference."),
                io.Latent.Input("upscaled_latent", tooltip="Spatially upscaled target AV latent from native MiniMaxH3LatentUpscaleWithModel."),
                io.Combo.Input(
                    "ref_mode",
                    options=["append", "replace"],
                    default="append",
                    tooltip="'append' keeps existing Ref2V <Picture> refs alongside the IC video ref; 'replace' uses only the IC draft video ref.",
                ),
                io.Combo.Input(
                    "ref_downscale",
                    options=["1x (best)", "2x (faster 2K)"],
                    default="1x (best)",
                    tooltip="Keep '1x (best)' for 384p/480p drafts (downscaling 384p latents blurs text & identity). Use '2x' only if upscaling a 768p+ draft to 2K.",
                ),
                io.Combo.Input(
                    "ic_ref_schedule",
                    options=["fast_final_step (drop ref <=0.50)", "full_all_steps (max adherence)"],
                    default="fast_final_step (drop ref <=0.50)",
                    tooltip="'fast_final_step' keeps the IC video ref on Step 1 (locking identity/text) and drops only the ref tokens on the final low-sigma polish step (~39% faster final step, zero color shift); 'full_all_steps' keeps the IC ref on every step.",
                ),
                io.Boolean.Input(
                    "lock_audio",
                    default=True,
                    tooltip="Sets audio noise_mask=0 and video noise_mask=1 so Pass-3 IC sampling preserves Pass-1 stereo audio verbatim.",
                ),
                io.Float.Input(
                    "latent_sharpen",
                    default=0.0,
                    min=0.0,
                    max=0.4,
                    step=0.02,
                    optional=True,
                    tooltip="Optional norm-preserving latent unsharp before IC sampling. Keep 0.0 (default) to avoid over-baked skin/halos under OpenRegenerate-IC.",
                ),
                io.Vae.Input("vae", optional=True, tooltip="Optional Video VAE for true full-resolution I2V/FL2V keyframe re-anchoring at target resolution."),
                io.Image.Input("first_frame", optional=True, tooltip="Optional full-res I2V/FL2V first frame (or Ref2V <Picture 1>) to re-anchor at target resolution."),
                io.Image.Input("last_frame", optional=True, tooltip="Optional full-res FL2V last frame (or Ref2V <Picture 2>) to re-anchor at target resolution."),
                io.Image.Input("ref_image_3", optional=True, tooltip="Optional full-res Ref2V <Picture 3> to re-anchor at target resolution."),
            ],
            outputs=[
                io.Latent.Output(display_name="upscaled_latent"),
                io.Conditioning.Output(display_name="ic_conditioning"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        conditioning,
        ref_latent,
        upscaled_latent,
        ref_mode="append",
        ref_downscale="1x (best)",
        ic_ref_schedule="fast_final_step (drop ref <=0.50)",
        lock_audio=True,
        latent_sharpen=0.0,
        vae=None,
        first_frame=None,
        last_frame=None,
        ref_image_3=None,
    ):
        ref_vid = _video(ref_latent).clone()
        up_vid = _video(upscaled_latent)
        up_aud = _audio(upscaled_latent)
        if int(ref_vid.shape[2]) != int(up_vid.shape[2]):
            raise ValueError(
                f"MiniMaxH3ICUpscaleCondition: ref_latent temporal length ({ref_vid.shape[2]}) "
                f"must match upscaled_latent ({up_vid.shape[2]})."
            )

        if ref_downscale.startswith("2x") and ref_vid.shape[3] >= 16 and ref_vid.shape[4] >= 16:
            nh = max(4, (int(ref_vid.shape[3]) // 4) * 2)
            nw = max(4, (int(ref_vid.shape[4]) // 4) * 2)
            ref_vid = F.interpolate(
                ref_vid.float(), size=(int(ref_vid.shape[2]), nh, nw), mode="trilinear", align_corners=False
            ).to(ref_vid.dtype)

        out_vid = up_vid
        if float(latent_sharpen or 0.0) > 1e-6:
            out_vid = _latent_norm_preserving_unsharp(out_vid, strength=float(latent_sharpen))

        out_lat = dict(upscaled_latent)
        if up_aud is not None:
            out_lat["samples"] = NestedTensor((out_vid, up_aud))
        else:
            out_lat["samples"] = out_vid

        if lock_audio and up_aud is not None:
            v_mask = torch.ones((out_vid.shape[0], 1, out_vid.shape[2], out_vid.shape[3], out_vid.shape[4]), dtype=torch.float32)
            a_mask = torch.zeros((up_aud.shape[0], 1, up_aud.shape[2], up_aud.shape[3]), dtype=torch.float32)
            out_lat["noise_mask"] = NestedTensor((v_mask, a_mask))
        else:
            out_lat.pop("noise_mask", None)

        tgt_h, tgt_w = int(out_vid.shape[3]), int(out_vid.shape[4])
        tgt_px_h, tgt_px_w = tgt_h * 16, tgt_w * 16
        hi_res_kfs = {}
        hi_res_img_refs = {}
        has_kfs = any(bool(m.get("minimax_keyframes")) for _, m in conditioning)
        first_img_refs = []
        for _, m in conditioning:
            if m.get("minimax_refs"):
                first_img_refs = [
                    b for b in m["minimax_refs"] if isinstance(b, dict) and b.get("kind") == "image"
                ]
                if first_img_refs:
                    break
        has_img_refs = bool(first_img_refs) and ref_mode != "replace"
        ref_imgs_provided = [img for img in (first_frame, last_frame, ref_image_3) if img is not None]
        if vae is not None and (
            (has_kfs and (first_frame is not None or last_frame is not None))
            or (not has_kfs and has_img_refs and ref_imgs_provided)
        ):
            import comfy.utils as _comfy_utils
            vae_used = False
            if has_kfs:
                if first_frame is not None:
                    img_f = _comfy_utils.common_upscale(
                        first_frame[:1].movedim(-1, 1), tgt_px_w, tgt_px_h, "lanczos", "disabled"
                    ).movedim(1, -1)
                    hi_res_kfs["first"] = vae.encode(img_f).cpu()
                    vae_used = True
                if last_frame is not None:
                    img_l = _comfy_utils.common_upscale(
                        last_frame[:1].movedim(-1, 1), tgt_px_w, tgt_px_h, "lanczos", "center"
                    ).movedim(1, -1)
                    hi_res_kfs["last"] = vae.encode(img_l).cpu()
                    vae_used = True
            elif has_img_refs and ref_imgs_provided:
                tgt_area = min(float(tgt_px_w * tgt_px_h), 1344.0 * 768.0)
                for r_idx, (img, orig_blk) in enumerate(zip(ref_imgs_provided, first_img_refs)):
                    ih, iw = int(img.shape[1]), int(img.shape[2])
                    scale = min(1.0, math.sqrt(tgt_area / max(1, iw * ih)))
                    tw = max(32, round(iw * scale / 32) * 32)
                    th = max(32, round(ih * scale / 32) * 32)
                    orig_cells = int(orig_blk.get("latent_h", 0)) * int(orig_blk.get("latent_w", 0))
                    if (th // 16) * (tw // 16) <= orig_cells:
                        continue
                    img_r = _comfy_utils.common_upscale(
                        img[:1].movedim(-1, 1), tw, th, "lanczos", "disabled"
                    ).movedim(1, -1)
                    hi_res_img_refs[r_idx] = (vae.encode(img_r).cpu(), th // 16, tw // 16)
                    vae_used = True
            if vae_used and hasattr(vae, "patcher"):
                model_management.unload_model_and_clones(vae.patcher)
                model_management.soft_empty_cache()

        ic_drop_sigma = 0.50 if str(ic_ref_schedule).startswith("fast_final_step") else 0.0
        ref_block = {
            "kind": "video",
            "latent_t": int(ref_vid.shape[2]),
            "latent_h": int(ref_vid.shape[3]),
            "latent_w": int(ref_vid.shape[4]),
            "ref_audio_t": 0,
            "latent": ref_vid,
            "audio_latent": None,
            "ic_drop_sigma": ic_drop_sigma,
        }

        ic_cond = []
        dropped_lowres_kfs = 0
        for emb, meta in conditioning:
            opt = meta.copy()
            if ref_mode == "replace":
                opt["minimax_refs"] = [ref_block]
            else:
                existing = []
                img_ref_idx = 0
                for r in (opt.get("minimax_refs") or []):
                    if isinstance(r, dict) and r.get("kind") == "image":
                        if img_ref_idx in hi_res_img_refs:
                            r_lat, r_lh, r_lw = hi_res_img_refs[img_ref_idx]
                            existing.append({**r, "latent": r_lat, "latent_h": r_lh, "latent_w": r_lw})
                        else:
                            existing.append(dict(r))
                        img_ref_idx += 1
                    else:
                        existing.append(dict(r) if isinstance(r, dict) else r)
                existing.append(ref_block)
                opt["minimax_refs"] = existing

            kfs = opt.get("minimax_keyframes")
            if kfs:
                max_f_idx = max((int(k.get("resolved_frame_index", 0)) for k in kfs), default=0)
                kept_kfs = []
                for kf in kfs:
                    ukf = dict(kf)
                    klat = ukf.get("latent")
                    fidx = int(ukf.get("resolved_frame_index", 0))
                    if klat is not None and tuple(klat.shape[3:]) != (tgt_h, tgt_w):
                        if fidx == 0 and "first" in hi_res_kfs:
                            ukf["latent"] = hi_res_kfs["first"]
                        elif fidx > 0 and fidx >= max_f_idx and "last" in hi_res_kfs:
                            ukf["latent"] = hi_res_kfs["last"]
                        else:
                            dropped_lowres_kfs += 1
                            continue
                    kept_kfs.append(ukf)
                if kept_kfs:
                    opt["minimax_keyframes"] = kept_kfs
                else:
                    opt.pop("minimax_keyframes", None)
            ic_cond.append([emb, opt])

        vid_tok = int(out_vid.shape[2]) * (tgt_h // 2) * (tgt_w // 2)
        ref_tok = int(ref_vid.shape[2]) * (int(ref_vid.shape[3]) // 2) * (int(ref_vid.shape[4]) // 2)
        report_lines = [
            f"OpenRegenerate-IC Prep: target {tgt_px_w}x{tgt_px_h} ({out_vid.shape[2]}t, {vid_tok:,} tok) "
            f"+ IC ref {ref_vid.shape[4]*16}x{ref_vid.shape[3]*16} ({ref_tok:,} tok, mode={ref_mode}).",
            f"Audio lock: {'ON (noise_mask=0)' if (lock_audio and up_aud is not None) else 'OFF'}.",
        ]
        if hi_res_kfs:
            report_lines.append(f"Full-res keyframe re-anchor ({tgt_px_w}x{tgt_px_h}): {', '.join(hi_res_kfs.keys())}.")
        if hi_res_img_refs:
            report_lines.append(f"Full-res Ref2V re-encode: {len(hi_res_img_refs)} image ref(s) upgraded to HD.")
        if dropped_lowres_kfs:
            report_lines.append(f"Dropped {dropped_lowres_kfs} mismatched low-res keyframe(s) (wire vae + first/last_frame to re-anchor at HD).")
        report = "\n".join(report_lines)
        logging.info("[MiniMaxH3ICUpscaleCondition] %s", report_lines[0])
        return io.NodeOutput(out_lat, ic_cond, report)


class MiniMaxH3MultiBypassLoRA(io.ComfyNode):
    """Stack up to 4 Bypass LoRAs (chainable) with per-LoRA pass selection, fast in-place addmm_, and zero overwrite."""

    PASS_SCOPES = [
        "all_passes (Pass 1 + 2 + 3)",
        "pass1_only",
        "pass1_and_pass2",
        "pass2_only",
        "pass3_only",
        "pass2_and_pass3",
        "pass1_layout_only (sigma > split)",
        "pass1_finish_only (sigma <= split)",
        "after_pass1_layout (P1 finish + P2 + P3)",
    ]

    _SCOPE_TO_GATE = {
        "all_passes (Pass 1 + 2 + 3)": None,
        "pass1_only": "p1",
        "pass1_and_pass2": "p12",
        "pass2_only": "p2",
        "pass3_only": "p3",
        "pass2_and_pass3": "p23",
        "pass1_layout_only (sigma > split)": "p1_gt",
        "pass1_finish_only (sigma <= split)": "p1_le",
        "after_pass1_layout (P1 finish + P2 + P3)": "after_p1_layout",
    }

    @classmethod
    def define_schema(cls):
        loras = ["none"] + folder_paths.get_filename_list("loras")
        return io.Schema(
            node_id="MiniMaxH3MultiBypassLoRA",
            display_name="MiniMax H3 Multi-Bypass LoRA Stack",
            category=CATEGORY,
            description=(
                "Stacks up to 4 Bypass LoRAs cleanly with independent per-LoRA pass selection (All Passes, Pass 1 Only, "
                "Pass 1+2, Pass 2 Only, Pass 3 Only, or Pass 2+3). Chainable with additional Multi-Bypass LoRA nodes "
                "or native LoraLoaderBypassModelOnly without overwriting, using chunked in-place addmm_ (0s UNET reload)."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("lora_1", options=loras, default="none", tooltip="LoRA 1 (e.g. Singularity, Anime, Style, or Character LoRA)."),
                io.Float.Input("strength_1", default=1.0, min=-2.0, max=2.0, step=0.05),
                io.Combo.Input("passes_1", options=cls.PASS_SCOPES, default="all_passes (Pass 1 + 2 + 3)", tooltip="Which pass(es) LoRA 1 applies to (e.g. pass1_only for Singularity, all_passes for Anime)."),
                io.Combo.Input("lora_2", options=loras, default="none", tooltip="LoRA 2 stacked cleanly on top of LoRA 1."),
                io.Float.Input("strength_2", default=1.0, min=-2.0, max=2.0, step=0.05),
                io.Combo.Input("passes_2", options=cls.PASS_SCOPES, default="all_passes (Pass 1 + 2 + 3)", tooltip="Which pass(es) LoRA 2 applies to."),
                io.Combo.Input("lora_3", options=loras, default="none", tooltip="LoRA 3 stacked cleanly."),
                io.Float.Input("strength_3", default=1.0, min=-2.0, max=2.0, step=0.05),
                io.Combo.Input("passes_3", options=cls.PASS_SCOPES, default="all_passes (Pass 1 + 2 + 3)", tooltip="Which pass(es) LoRA 3 applies to."),
                io.Combo.Input("lora_4", options=loras, default="none", tooltip="LoRA 4 stacked cleanly."),
                io.Float.Input("strength_4", default=1.0, min=-2.0, max=2.0, step=0.05),
                io.Combo.Input("passes_4", options=cls.PASS_SCOPES, default="all_passes (Pass 1 + 2 + 3)", tooltip="Which pass(es) LoRA 4 applies to."),
                io.Boolean.Input(
                    "exclude_audio",
                    default=True,
                    optional=True,
                    tooltip="Skip audio_patch_proj / final_layer.audio_out LoRA weights so visual/anime style LoRAs (like Frieren) do not degrade H3 audio. Set False only for audio/voice LoRAs.",
                ),
                io.Float.Input(
                    "split_sigma",
                    default=0.85,
                    min=0.20,
                    max=0.99,
                    step=0.01,
                    optional=True,
                    tooltip="Sigma boundary for Two-Phase Pass-1 scopes (pass1_layout_only runs when sigma > split_sigma; pass1_finish_only & after_pass1_layout engage when sigma <= split_sigma).",
                ),
            ],
            outputs=[
                io.Model.Output(display_name="MODEL"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        lora_1="none",
        strength_1=1.0,
        passes_1="all_passes (Pass 1 + 2 + 3)",
        lora_2="none",
        strength_2=1.0,
        passes_2="all_passes (Pass 1 + 2 + 3)",
        lora_3="none",
        strength_3=1.0,
        passes_3="all_passes (Pass 1 + 2 + 3)",
        lora_4="none",
        strength_4=1.0,
        passes_4="all_passes (Pass 1 + 2 + 3)",
        exclude_audio=True,
        split_sigma=0.85,
    ):
        _install_fast_bypass_lora_patch()
        slots = [
            (lora_1, strength_1, passes_1),
            (lora_2, strength_2, passes_2),
            (lora_3, strength_3, passes_3),
            (lora_4, strength_4, passes_4),
        ]
        active = [
            (name, float(st), str(scope))
            for name, st, scope in slots
            if name and name != "none" and abs(float(st)) > 1e-6
        ]
        if not active:
            return io.NodeOutput(model)

        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        specs = []
        excluded_audio_keys = 0
        for name, st, scope in active:
            loaded = comfy.lora.load_lora(_load_cached_lora_sd(name), key_map)
            if exclude_audio and isinstance(loaded, dict):
                filtered = {}
                for mod_key, adapter in loaded.items():
                    if "audio" in str(mod_key).lower():
                        excluded_audio_keys += 1
                    else:
                        filtered[mod_key] = adapter
                loaded = filtered
            gate_mode = cls._SCOPE_TO_GATE.get(scope, None)
            specs.append((loaded, st, gate_mode, float(split_sigma)))
        out_model, matched = _append_bypass_lora_stack(model, specs)
        audio_note = f", excluded {excluded_audio_keys} audio weights" if excluded_audio_keys else ""
        logging.info(
            "[MiniMaxH3MultiBypassLoRA] Stacked %d LoRA(s) (%d matched weights%s): %s",
            len(active),
            len(matched),
            audio_note,
            ", ".join(f"{n}@{s:g}[{sc.split(' ')[0]}]" for n, s, sc in active),
        )
        return io.NodeOutput(out_model)


class MiniMaxH3TaoMateUpsamplerLoader(io.ComfyNode):
    """Load TaoMate-RefVSR-upsampler.safetensors (or standard LBH 3D) as a native LATENT_UPSCALE_MODEL."""

    @classmethod
    def define_schema(cls):
        names = folder_paths.get_filename_list(SPATIAL_MODELS) if SPATIAL_MODELS in folder_paths.folder_names_and_paths else []
        models = [name for name in names if name.lower().endswith(".safetensors")]
        default_name = next((m for m in models if "taomate" in m.lower()), models[0] if models else "none")
        return io.Schema(
            node_id="MiniMaxH3TaoMateUpsamplerLoader",
            display_name="MiniMax H3 Spatial Upsampler Loader (TaoMate / LBH)",
            category=CATEGORY,
            description=(
                "Loads TaoMate-RefVSR-upsampler.safetensors (with its 512-ch spatial residual block) or a standard "
                "MiniMax H3 3D latent upscaler as a LATENT_UPSCALE_MODEL compatible with native MiniMaxH3LatentUpscaleWithModel."
            ),
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=models or ["none"],
                    default=default_name,
                    tooltip="Spatial upscaler in models/latent_upscale_models/ (e.g. TaoMate-RefVSR-upsampler.safetensors or minimax_h3_latent_upscaler_3d_fp16.safetensors).",
                ),
            ],
            outputs=[
                io.LatentUpscaleModel.Output(display_name="upscale_model"),
            ],
        )

    @classmethod
    def execute(cls, model_name):
        from .temporal_checkpoint import load_resizer

        path = _resolve_folder_file(SPATIAL_MODELS, model_name)
        patcher, _, _ = load_resizer(path)
        return io.NodeOutput(patcher)


def _parse_block_indices(spec, max_blocks=50):
    out = set()
    for part in str(spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            if a.strip().isdigit() and b.strip().isdigit():
                lo, hi = int(a.strip()), int(b.strip())
                for idx in range(min(lo, hi), max(lo, hi) + 1):
                    if 0 <= idx < max_blocks:
                        out.add(idx)
        elif part.isdigit():
            idx = int(part)
            if 0 <= idx < max_blocks:
                out.add(idx)
    return sorted(out)


def _apply_video_apg_guidance(
    cond_v,
    uncond_v,
    scale,
    eta=0.35,
    norm_threshold=2.5,
    rescaling_scale=0.5,
    x_v=None,
    cfg_zero_star=False,
    log_tag=None,
    sigma_val=None,
):
    """Video-only CFG-Zero* + APG-projected guidance on [B, C, T, H, W] with per-frame RMS clipping & std rescaling."""
    base = cond_v.float()
    st_val = 1.0
    if cfg_zero_star and x_v is not None:
        xf = x_v.float()
        v_cond = xf - base
        v_uncond = xf - uncond_v.float()
        vc_flat = v_cond.reshape(v_cond.shape[0], -1)
        vu_flat = v_uncond.reshape(v_uncond.shape[0], -1)
        st_star = (vc_flat * vu_flat).sum(dim=1, keepdim=True) / (vu_flat.square().sum(dim=1, keepdim=True) + 1e-8)
        st_star = st_star.clamp(0.0, 2.0).reshape([v_cond.shape[0]] + [1] * (v_cond.ndim - 1))
        st_val = float(st_star.mean().item())
        diff = st_star * v_uncond - v_cond
    else:
        diff = (cond_v - uncond_v).float()
    frame_dims = (1, 3, 4) if diff.ndim == 5 else tuple(range(1, diff.ndim))
    raw_rms = diff.pow(2).mean(dim=frame_dims, keepdim=True).sqrt().clamp_min(1e-6)
    clip_mean = 1.0
    if norm_threshold > 0.0:
        clip = torch.minimum(torch.ones_like(raw_rms), float(norm_threshold) / raw_rms)
        clip_mean = float(clip.mean().item())
        diff = diff * clip
    if eta < 0.999:
        base_norm = base.pow(2).sum(dim=frame_dims, keepdim=True).sqrt().clamp_min(1e-6)
        base_unit = base / base_norm
        diff_par = (diff * base_unit).sum(dim=frame_dims, keepdim=True) * base_unit
        diff_orth = diff - diff_par
        diff = diff_orth + float(eta) * diff_par
    guided = base + diff * float(scale)
    if rescaling_scale > 0.0:
        base_std = base.std(dim=frame_dims, keepdim=True).clamp_min(1e-6)
        guided_std = guided.std(dim=frame_dims, keepdim=True).clamp_min(1e-6)
        factor = float(rescaling_scale) * (base_std / guided_std) + (1.0 - float(rescaling_scale))
        guided = guided * factor
    if log_tag is not None:
        logging.info(
            "[MiniMaxH3LayoutGuidance] %s sigma=%.4f scale=%.2f diff_rms=%.3f clip=%.2f st*=%.3f",
            log_tag,
            float(sigma_val) if sigma_val is not None else -1.0,
            float(scale),
            float(raw_rms.mean().item()),
            clip_mean,
            st_val,
        )
    return guided.to(dtype=cond_v.dtype)


class MiniMaxH3LayoutGuidance(io.ComfyNode):
    """Lightweight Pass-1-only high-sigma composition & dynamics guidance (Video-only SLG or Early APG-CFG)."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3LayoutGuidance",
            display_name="MiniMax H3 Layout Guidance (Early SLG / APG-CFG)",
            category=CATEGORY,
            description=(
                "Boosts staging, depth separation, camera dynamics, and lighting contrast strictly during Pass-1 "
                "high-sigma layout steps (sigma_end <= sigma <= sigma_start), costing only +2 to +3 NFEs while "
                "leaving late Pass-1 steps, Pass 2, Pass 3, and Pass-1 stereo audio untouched (1 NFE/step)."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "mode",
                    options=["slg_h3", "early_apg_cfg", "off"],
                    default="early_apg_cfg",
                    tooltip="slg_h3: skips middle DiT blocks (no negative prompt needed); early_apg_cfg: runs video-only APG-projected CFG using negative conditioning strictly on early Pass-1 layout steps.",
                ),
                io.Float.Input(
                    "guidance_scale",
                    default=0.5,
                    min=0.0,
                    max=8.0,
                    step=0.05,
                    tooltip="Additive guidance weight. Use 0.4-0.6 on distilled/Baked models (DopeRef+DMAD+PDMD+SingV2) for crisp lighting & detail with zero color bleed; use 1.2-2.0 only on undistilled base/Two-Phase models.",
                ),
                io.Float.Input(
                    "sigma_start",
                    default=0.98,
                    min=0.50,
                    max=1.0,
                    step=0.005,
                    tooltip="Highest sigma where layout guidance runs (keeping slightly below 1.0 skips step 0 noise-init for cleaner motion).",
                ),
                io.Float.Input(
                    "sigma_end",
                    default=0.90,
                    min=0.0,
                    max=0.99,
                    step=0.01,
                    tooltip="Lowest sigma where layout guidance runs; drops cleanly to 1 NFE/step below this.",
                ),
                io.String.Input(
                    "skip_blocks",
                    default="16-20",
                    optional=True,
                    tooltip="MiniMax H3 DiT block indices/ranges skipped during slg_h3 (e.g. '16-20' or '12-16').",
                ),
                io.Float.Input(
                    "apg_eta",
                    default=0.35,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    optional=True,
                    tooltip="Parallel guidance component kept by APG (0.0-0.35 prevents oversaturation/color burn while boosting framing & contrast; 1.0 disables APG projection).",
                ),
                io.Float.Input(
                    "norm_threshold",
                    default=2.5,
                    min=0.0,
                    max=20.0,
                    step=0.1,
                    optional=True,
                    tooltip="Per-frame RMS norm clamp on the guidance residual (resolution/duration invariant; 0.0 disables).",
                ),
                io.Float.Input(
                    "rescaling_scale",
                    default=0.5,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    optional=True,
                    tooltip="Variance rescaling toward the base prediction to prevent blown highlights (0.5 recommended).",
                ),
                io.Conditioning.Input(
                    "negative",
                    optional=True,
                    tooltip="Optional negative conditioning for mode='early_apg_cfg'. Leave disconnected to auto-synthesize zero-text guidance (preserves exact I2V/FL2V/Ref2V keyframes & refs with zero extra CLIP cost).",
                ),
                io.Boolean.Input(
                    "cfg_zero_star",
                    default=True,
                    optional=True,
                    tooltip="Use optimal flow-matching CFG-Zero* projection (s* = <v_cond, v_uncond>/||v_uncond||^2) during early_apg_cfg to boost physics & continuity without color drift.",
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        mode="early_apg_cfg",
        guidance_scale=0.5,
        sigma_start=0.98,
        sigma_end=0.90,
        skip_blocks="16-20",
        apg_eta=0.35,
        norm_threshold=2.5,
        rescaling_scale=0.5,
        negative=None,
        cfg_zero_star=True,
    ):
        if mode == "off" or float(guidance_scale) <= 1e-6:
            return io.NodeOutput(model)

        blocks = _parse_block_indices(skip_blocks, max_blocks=50)
        if mode == "slg_h3" and not blocks:
            return io.NodeOutput(model)

        s_hi = float(max(sigma_start, sigma_end))
        s_lo = float(min(sigma_start, sigma_end))
        g_scale = float(guidance_scale)
        eta = float(apg_eta)
        nthr = float(norm_threshold)
        rscale = float(rescaling_scale)
        use_czs = bool(cfg_zero_star) and (mode == "early_apg_cfg")
        neg_converted = comfy.sampler_helpers.convert_cond(negative) if negative is not None else None
        neg_encoded_cache = {}
        active_guard = [False]

        def _skip_block(args, extra_args):
            return {"img": args["img"]}

        def _zero_text_cond(cond_list):
            out = []
            for c in cond_list:
                nc = c.copy()
                if "model_conds" in c and isinstance(c["model_conds"], dict):
                    mc = c["model_conds"].copy()
                    if "c_crossattn" in mc:
                        cc = mc["c_crossattn"]
                        mc["c_crossattn"] = comfy.conds.CONDRegular(torch.zeros_like(cc.cond))
                    nc["model_conds"] = mc
                if "cross_attn" in nc and torch.is_tensor(nc["cross_attn"]):
                    nc["cross_attn"] = torch.zeros_like(nc["cross_attn"])
                out.append(nc)
            return out

        def _post_cfg(args):
            if active_guard[0]:
                return args["denoised"]
            pass_id, _ = _get_active_pass_context()
            if pass_id != 1:
                return args["denoised"]
            sigma_t = args["sigma"]
            sig_val = float(sigma_t.flatten()[0].item()) if torch.is_tensor(sigma_t) else float(sigma_t)
            if sig_val > s_hi or sig_val < s_lo:
                return args["denoised"]
            # Smoothly taper guidance scale across the bottom 25% of [s_lo, s_hi] so res_multistep never sees a shock.
            span = max(1e-4, s_hi - s_lo)
            taper_edge = s_lo + 0.25 * span
            if sig_val < taper_edge:
                u_t = (sig_val - s_lo) / max(1e-4, taper_edge - s_lo)
                eff_scale = g_scale * (0.5 * (1.0 - math.cos(math.pi * u_t)))
            else:
                eff_scale = g_scale
            if eff_scale <= 1e-4:
                return args["denoised"]

            cond_denoised = args["cond_denoised"]
            base_out = args["denoised"]
            m_obj = args["model"]
            x_in = args["input"]
            m_opts = args["model_options"].copy()
            to_copy = dict(m_opts.get("transformer_options", {}))
            pr_src = to_copy.get("patches_replace", {})
            pr_copy = {k: (dict(v) if isinstance(v, dict) else v) for k, v in pr_src.items()}
            dit_copy = dict(pr_copy.get("dit", {}))
            dit_copy.pop(("block_loop", 0), None)
            if mode == "slg_h3":
                for bi in blocks:
                    dit_copy[("double_block", bi)] = _skip_block
                target_cond = args["cond"]
            else:
                lat_shapes = getattr(m_obj, "latent_shapes", None)
                if neg_converted is not None:
                    ckey = ("ext", id(m_obj), tuple(x_in.shape), tuple(tuple(s) for s in lat_shapes) if lat_shapes else None)
                    if ckey not in neg_encoded_cache:
                        neg_encoded_cache.clear()
                        neg_encoded_cache[ckey] = comfy.samplers.process_conds(
                            m_obj, x_in, {"negative": neg_converted}, x_in.device, seed=0, latent_shapes=lat_shapes
                        )["negative"]
                    target_cond = neg_encoded_cache[ckey]
                else:
                    src_cond = args["cond"]
                    ckey = ("zero", id(src_cond))
                    if ckey not in neg_encoded_cache:
                        neg_encoded_cache.clear()
                        neg_encoded_cache[ckey] = _zero_text_cond(src_cond)
                    target_cond = neg_encoded_cache[ckey]
            pr_copy["dit"] = dit_copy
            to_copy["patches_replace"] = pr_copy
            m_opts["transformer_options"] = to_copy
            m_opts["sampler_post_cfg_function"] = []

            active_guard[0] = True
            try:
                (aux_denoised,) = comfy.samplers.calc_cond_batch(m_obj, [target_cond], x_in, sigma_t, m_opts)
            finally:
                active_guard[0] = False

            if isinstance(base_out, NestedTensor) and isinstance(aux_denoised, NestedTensor):
                bv, ba = base_out.unbind()
                cv, _ = cond_denoised.unbind() if isinstance(cond_denoised, NestedTensor) else (bv, ba)
                av, _ = aux_denoised.unbind()
                xv = x_in.unbind()[0] if isinstance(x_in, NestedTensor) else None
                gv = _apply_video_apg_guidance(
                    cv, av, eff_scale, eta=eta, norm_threshold=nthr, rescaling_scale=rscale,
                    x_v=xv, cfg_zero_star=use_czs, log_tag=mode, sigma_val=sig_val,
                )
                if bv is not cv:
                    gv = gv + (bv - cv)
                return NestedTensor((gv, ba))
            lat_shapes = getattr(m_obj, "latent_shapes", None)
            if (
                torch.is_tensor(base_out)
                and base_out.ndim == 3
                and lat_shapes
                and len(lat_shapes) >= 1
                and len(lat_shapes[0]) == 5
            ):
                v_shape = tuple(int(d) for d in lat_shapes[0])
                vid_n = math.prod(v_shape[1:])
                if base_out.shape[2] >= vid_n:
                    cv = cond_denoised[:, :, :vid_n].reshape(v_shape)
                    av = aux_denoised[:, :, :vid_n].reshape(v_shape)
                    xv = x_in[:, :, :vid_n].reshape(v_shape) if (torch.is_tensor(x_in) and x_in.shape[2] >= vid_n) else None
                    gv = _apply_video_apg_guidance(
                        cv, av, eff_scale, eta=eta, norm_threshold=nthr, rescaling_scale=rscale,
                        x_v=xv, cfg_zero_star=use_czs, log_tag=mode, sigma_val=sig_val,
                    )
                    out = base_out.clone()
                    bv = base_out[:, :, :vid_n].reshape(v_shape)
                    if bv.data_ptr() != cv.data_ptr():
                        gv = gv + (bv - cv)
                    out[:, :, :vid_n] = gv.reshape(base_out.shape[0], 1, vid_n)
                    return out
            if torch.is_tensor(base_out) and base_out.ndim == 5:
                return _apply_video_apg_guidance(
                    cond_denoised, aux_denoised, eff_scale, eta=eta, norm_threshold=nthr, rescaling_scale=rscale,
                    x_v=x_in if (torch.is_tensor(x_in) and x_in.ndim == 5) else None, cfg_zero_star=use_czs, log_tag=mode, sigma_val=sig_val,
                )
            return base_out

        m = model.clone()
        m.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
            "MiniMaxH3_bypass_lora_gate",
            _h3_bypass_gate_wrapper,
        )
        m.model_options.setdefault("transformer_options", {})["_h3_layout_guidance_band"] = (s_lo, s_hi)
        m.set_model_sampler_post_cfg_function(_post_cfg)
        return io.NodeOutput(m)


class MiniMaxH3RefPrune(io.ComfyNode):
    """Training-free 3D-RoPE-preserving reference token pruner for heavy multi-ref Pass-1 runs."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3RefPrune",
            display_name="MiniMax H3 Ref Token Prune (3D-RoPE Safe)",
            category=CATEGORY,
            description=(
                "Prunes redundant static background tokens from MiniMax H3 video and image references while keeping "
                "100% exact 3D RoPE coordinates, anchor keyframes, and high-motion/foreground detail. Zero extra LoRAs "
                "or weights required; works with DopeRef, Pika-Flex, character LoRAs, and Sol-Attn/Spark-Attn."
            ),
            inputs=[
                io.Conditioning.Input("conditioning"),
                io.Float.Input(
                    "video_ref_keep_ratio",
                    default=0.45,
                    min=0.15,
                    max=1.0,
                    step=0.05,
                    tooltip="Fraction of reference video tokens to keep on intermediate frames (frame 0 & last frame always stay 100% dense). 0.45 drops 55% of static background tokens.",
                ),
                io.Int.Input(
                    "video_anchor_stride",
                    default=0,
                    min=0,
                    max=32,
                    step=1,
                    tooltip="Optional extra full-density anchor frame every N latent frames (0 = only first & last frame 100% dense; 8 = also keep every 8th latent frame dense).",
                ),
                io.Float.Input(
                    "image_ref_keep_ratio",
                    default=0.70,
                    min=0.30,
                    max=1.0,
                    step=0.05,
                    tooltip="Fraction of reference image tokens to keep when total image-ref tokens >= image_prune_min_tokens (1.0 = untouched; 0.70 drops flat margins on 4-9 ref stacks).",
                ),
                io.Int.Input(
                    "image_prune_min_tokens",
                    default=1500,
                    min=0,
                    max=65536,
                    step=256,
                    tooltip="Only prune reference images when combined image-ref tokens exceed this threshold (leaves 1-3 standard 480p refs 100% intact).",
                ),
                io.Float.Input(
                    "stage1b_drop_video_ref_sigma",
                    default=0.0,
                    min=0.0,
                    max=0.85,
                    step=0.05,
                    tooltip="Optional late-step drop of heavy reference videos once sigma <= this value (e.g. 0.58 drops video refs on the final 2 Pika texture steps while keeping 100% of image refs; 0 = off).",
                ),
            ],
            outputs=[io.Conditioning.Output(display_name="conditioning")],
        )

    @staticmethod
    def _prune_video_latent(z, keep_ratio, anchor_stride):
        _, c, t, h, w = z.shape
        hp, wp = (h + 1) // 2, (w + 1) // 2
        if hp * 2 != h or wp * 2 != w:
            z = F.pad(z, (0, wp * 2 - w, 0, hp * 2 - h))
        zf = z[0].float().view(c, t, hp, 2, wp, 2).permute(1, 2, 4, 0, 3, 5).reshape(t, hp, wp, c * 4)
        n_per_t = hp * wp
        mask = torch.zeros((t, n_per_t), dtype=torch.bool)
        if t <= 2 or keep_ratio >= 0.999:
            mask[:] = True
            return mask.reshape(-1)

        anchors = {0, t - 1}
        if anchor_stride > 0:
            for i in range(anchor_stride, t - 1, anchor_stride):
                anchors.add(i)
        for i in anchors:
            mask[i] = True

        spatial_in = zf.permute(0, 3, 1, 2)
        local_avg = F.avg_pool2d(spatial_in, kernel_size=3, stride=1, padding=1)
        s_energy = (spatial_in - local_avg).norm(dim=1).reshape(t, n_per_t)

        m_energy = torch.zeros((t, n_per_t), dtype=torch.float32)
        m_energy[1:] = (zf[1:] - zf[:-1]).norm(dim=-1).reshape(t - 1, n_per_t)

        k_keep = max(1, min(n_per_t, int(round(n_per_t * keep_ratio))))
        for i in range(1, t - 1):
            if i in anchors:
                continue
            me = m_energy[i]
            se = s_energy[i]
            me = (me - me.min()) / (me.max() - me.min() + 1e-6)
            se = (se - se.min()) / (se.max() - se.min() + 1e-6)
            score = 0.65 * me + 0.35 * se
            topk_idx = torch.topk(score, k=k_keep, largest=True, sorted=False).indices
            mask[i, topk_idx] = True
        return mask.reshape(-1)

    @staticmethod
    def _prune_image_latent(z, keep_ratio):
        _, c, _, h, w = z.shape
        hp, wp = (h + 1) // 2, (w + 1) // 2
        if hp * 2 != h or wp * 2 != w:
            z = F.pad(z, (0, wp * 2 - w, 0, hp * 2 - h))
        zf = z[0, :, 0].float().view(c, hp, 2, wp, 2).permute(1, 3, 0, 2, 4).reshape(hp, wp, c * 4)
        n = hp * wp
        if keep_ratio >= 0.999 or n <= 16:
            return torch.ones(n, dtype=torch.bool)
        border = torch.cat([zf[0, :], zf[-1, :], zf[:, 0], zf[:, -1]], dim=0)
        bg_med = border.median(dim=0).values
        fg_dist = (zf - bg_med).norm(dim=-1).reshape(n)
        sp_in = zf.permute(2, 0, 1).unsqueeze(0)
        detail = (sp_in - F.avg_pool2d(sp_in, kernel_size=3, stride=1, padding=1)).norm(dim=1).reshape(n)
        fg_n = (fg_dist - fg_dist.min()) / (fg_dist.max() - fg_dist.min() + 1e-6)
        dt_n = (detail - detail.min()) / (detail.max() - detail.min() + 1e-6)
        score = 0.55 * fg_n + 0.45 * dt_n
        k_keep = max(16, min(n, int(round(n * keep_ratio))))
        mask = torch.zeros(n, dtype=torch.bool)
        mask[torch.topk(score, k=k_keep, largest=True, sorted=False).indices] = True
        return mask

    @classmethod
    def execute(
        cls,
        conditioning,
        video_ref_keep_ratio=0.45,
        video_anchor_stride=0,
        image_ref_keep_ratio=0.70,
        image_prune_min_tokens=1500,
        stage1b_drop_video_ref_sigma=0.0,
    ):
        _install_h3_ref_prune_patch()
        out = []
        total_before = 0
        total_after = 0
        for t_emb, meta in conditioning:
            new_meta = dict(meta)
            refs = meta.get("minimax_refs")
            if refs:
                img_tok_total = sum(
                    (int(r["latent_h"]) // 2) * (int(r["latent_w"]) // 2)
                    for r in refs if isinstance(r, dict) and r.get("kind") == "image"
                )
                do_img_prune = (float(image_ref_keep_ratio) < 0.999) and (img_tok_total >= int(image_prune_min_tokens))
                new_refs = []
                for r in refs:
                    if not isinstance(r, dict):
                        new_refs.append(r)
                        continue
                    nr = dict(r)
                    kind = nr.get("kind")
                    z = nr.get("latent")
                    if kind in ("video", "video_audio") and torch.is_tensor(z):
                        full_n = int(nr["latent_t"]) * (int(nr["latent_h"]) // 2) * (int(nr["latent_w"]) // 2)
                        total_before += full_n
                        if float(video_ref_keep_ratio) < 0.999:
                            km = cls._prune_video_latent(z, float(video_ref_keep_ratio), int(video_anchor_stride))
                            nr["keep_mask"] = km
                            total_after += int(km.sum().item())
                        else:
                            nr.pop("keep_mask", None)
                            total_after += full_n
                        if float(stage1b_drop_video_ref_sigma) > 0.0:
                            nr["ref_drop_sigma"] = float(stage1b_drop_video_ref_sigma)
                    elif kind == "image" and torch.is_tensor(z):
                        full_n = (int(nr["latent_h"]) // 2) * (int(nr["latent_w"]) // 2)
                        total_before += full_n
                        if do_img_prune:
                            km = cls._prune_image_latent(z, float(image_ref_keep_ratio))
                            nr["keep_mask"] = km
                            total_after += int(km.sum().item())
                        else:
                            nr.pop("keep_mask", None)
                            total_after += full_n
                    new_refs.append(nr)
                new_meta["minimax_refs"] = new_refs
            out.append([t_emb, new_meta])
        if total_before > 0:
            pct = 100.0 * (1.0 - float(total_after) / float(total_before))
            logging.info(
                "[MiniMaxH3RefPrune] Visual ref tokens: %d -> %d (-%.1f%%)%s.",
                total_before,
                total_after,
                pct,
                f", video ref drop<=sigma {stage1b_drop_video_ref_sigma:.2f}" if stage1b_drop_video_ref_sigma > 0 else "",
            )
        return io.NodeOutput(out)


class MiniMaxH3SelfLiftPrep(io.ComfyNode):
    """Prepares a low-resolution AV latent & keyframe-aligned conditioning for Pass-1 Self-Lift (0s extra Qwen encode)."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3SelfLiftPrep",
            display_name="MiniMax H3 Self-Lift Prep (Low-Res Stage 1A)",
            category=CATEGORY,
            description=(
                "Builds a reduced-resolution empty AV latent (e.g. 0.67x -> 576x320) and spatially resizes any "
                "I2V/FL2V keyframe latents while reusing the exact Qwen3-VL conditioning (0s extra text/ref encode)."
            ),
            inputs=[
                io.Conditioning.Input("conditioning"),
                io.Latent.Input("target_latent"),
                io.Float.Input(
                    "lift_scale",
                    default=0.67,
                    min=0.45,
                    max=0.90,
                    step=0.01,
                    tooltip="Spatial scale for the early high-sigma layout steps (0.67 = ~2.2x fewer video tokens, e.g. 832x480 -> 576x320).",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="low_res_conditioning"),
                io.Latent.Output(display_name="low_res_latent"),
            ],
        )

    @classmethod
    def execute(cls, conditioning, target_latent, lift_scale=0.67):
        samples = target_latent["samples"]
        if isinstance(samples, NestedTensor):
            streams = list(samples.unbind())
            vid, aud = streams[0], streams[1]
        else:
            vid, aud = samples, None
        b, c, t, h, w = vid.shape
        h_lo = max(4, int(round(h * float(lift_scale) / 2.0)) * 2)
        w_lo = max(4, int(round(w * float(lift_scale) / 2.0)) * 2)
        vid_lo = torch.zeros((b, c, t, h_lo, w_lo), dtype=vid.dtype, device=vid.device)
        if aud is not None:
            out_samples = NestedTensor((vid_lo, aud.clone()))
        else:
            out_samples = vid_lo

        out_cond = []
        for t_emb, meta in conditioning:
            new_meta = dict(meta)
            kfs = meta.get("minimax_keyframes")
            if kfs:
                new_kfs = []
                for kf in kfs:
                    nkf = dict(kf)
                    kz = nkf.get("latent")
                    if torch.is_tensor(kz) and kz.ndim == 5 and (kz.shape[-2] != h_lo or kz.shape[-1] != w_lo):
                        kb, kc, kt, kh, kw = kz.shape
                        k2d = kz.permute(0, 2, 1, 3, 4).reshape(kb * kt, kc, kh, kw).float()
                        k_rs = F.interpolate(k2d, size=(h_lo, w_lo), mode="bicubic", align_corners=False, antialias=True)
                        nkf["latent"] = k_rs.reshape(kb, kt, kc, h_lo, w_lo).permute(0, 2, 1, 3, 4).to(dtype=kz.dtype)
                    new_kfs.append(nkf)
                new_meta["minimax_keyframes"] = new_kfs
            out_cond.append([t_emb, new_meta])
        logging.info(
            "[MiniMaxH3SelfLiftPrep] Stage 1A-Low latent: %dx%d -> %dx%d (%.2fx video tokens).",
            w * 16, h * 16, w_lo * 16, h_lo * 16, float(h * w) / float(h_lo * w_lo),
        )
        return io.NodeOutput(out_cond, {"samples": out_samples})


class MiniMaxH3SelfLift(io.ComfyNode):
    """Variance-preserving Flow-Matching spatial lift from Stage 1A-Low to full Pass-1 resolution (audio untouched)."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3SelfLift",
            display_name="MiniMax H3 Self-Lift (Mid-Pass Upsample)",
            category=CATEGORY,
            description=(
                "Spatially lifts the Stage 1A-Low video state to target resolution at lift_sigma using exact "
                "flow-matching noise recalibration (preserving low-frequency residual structure + unit-variance "
                "high-frequency innovation) while carrying the audio stream through bit-identically. Feed into "
                "Stage 1A-High with DisableNoise."
            ),
            inputs=[
                io.Latent.Input("noisy_latent"),
                io.Latent.Input("denoised_latent"),
                io.Latent.Input("target_latent"),
                io.Float.Input(
                    "lift_sigma",
                    default=0.923077,
                    min=0.05,
                    max=0.995,
                    step=0.001,
                    tooltip="Exact handoff sigma where Stage 1A-Low ended and Stage 1A-High begins.",
                ),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Float.Input(
                    "noise_corr",
                    default=0.35,
                    min=0.0,
                    max=0.85,
                    step=0.05,
                    tooltip="Low-frequency noise correlation carried from Stage 1A-Low (0.0 = pure fresh Gaussian noise; 0.35 = balanced consistency + crisp texture).",
                ),
                io.Combo.Input("upscale_method", options=["bicubic", "bilinear"], default="bicubic"),
            ],
            outputs=[io.Latent.Output(display_name="lifted_latent")],
        )

    @classmethod
    def execute(cls, noisy_latent, denoised_latent, target_latent, lift_sigma=0.923077, seed=42, noise_corr=0.35, upscale_method="bicubic"):
        ns = noisy_latent["samples"]
        ds = denoised_latent["samples"]
        ts = target_latent["samples"]

        if isinstance(ns, NestedTensor):
            n_vid, n_aud = ns.unbind()[0], ns.unbind()[1]
        else:
            n_vid, n_aud = ns, None
        d_vid = ds.unbind()[0] if isinstance(ds, NestedTensor) else ds
        t_vid = ts.unbind()[0] if isinstance(ts, NestedTensor) else ts

        b, c, t, h_hi, w_hi = t_vid.shape
        _, _, _, h_lo, w_lo = d_vid.shape
        sig = float(lift_sigma)
        one_m_sig = max(1e-5, 1.0 - sig)

        x0_lo = d_vid.float()
        x0_2d = x0_lo.permute(0, 2, 1, 3, 4).reshape(b * t, c, h_lo, w_lo)
        if upscale_method == "bicubic":
            x0_hi_2d = F.interpolate(x0_2d, size=(h_hi, w_hi), mode="bicubic", align_corners=False, antialias=True)
        else:
            x0_hi_2d = F.interpolate(x0_2d, size=(h_hi, w_hi), mode="bilinear", align_corners=False)
        x0_hi = x0_hi_2d.reshape(b, t, c, h_hi, w_hi).permute(0, 2, 1, 3, 4)

        z_lo = n_vid.float() * one_m_sig
        eps_lo = (z_lo - one_m_sig * x0_lo) / max(1e-5, sig)

        gen = torch.Generator("cpu").manual_seed((int(seed) + 104729) & 0x7FFFFFFFFFFFFFFF)
        eps_fresh = torch.randn((b, c, t, h_hi, w_hi), generator=gen, dtype=torch.float32).to(x0_hi.device)

        corr = float(noise_corr)
        if corr > 1e-4:
            e_lo_2d = eps_lo.permute(0, 2, 1, 3, 4).reshape(b * t, c, h_lo, w_lo)
            e_up_2d = F.interpolate(e_lo_2d, size=(h_hi, w_hi), mode="bilinear", align_corners=False)
            e_up = e_up_2d.reshape(b, t, c, h_hi, w_hi).permute(0, 2, 1, 3, 4)
            e_up = (e_up - e_up.mean(dim=(2, 3, 4), keepdim=True)) / e_up.std(dim=(2, 3, 4), keepdim=True).clamp(min=1e-4)
            eps_hi = corr * e_up + math.sqrt(max(0.0, 1.0 - corr * corr)) * eps_fresh
        else:
            eps_hi = eps_fresh

        z_hi = one_m_sig * x0_hi + sig * eps_hi
        v_out = (z_hi / one_m_sig).to(dtype=n_vid.dtype)
        out_samples = NestedTensor((v_out, n_aud.clone())) if n_aud is not None else v_out
        _H3_LAST_PASS1_AREA[0] = int(h_hi) * int(w_hi)
        logging.info(
            "[MiniMaxH3SelfLift] Lifted video %dx%d -> %dx%d at sigma=%.4f (noise_corr=%.2f, audio untouched).",
            w_lo * 16, h_lo * 16, w_hi * 16, h_hi * 16, sig, corr,
        )
        return io.NodeOutput({"samples": out_samples})


class MiniMaxH3TemporalUpscalerExtension(ComfyExtension):
    async def get_node_list(self):
        _install_fast_bypass_lora_patch()
        _install_h3_ref_prune_patch()
        return [
            MiniMaxH3TemporalUpscaler,
            MiniMaxH3CropMotionWindow,
            MiniMaxH3UpscaleSchedule,
            MiniMaxH3DMADReNoiseSampler,
            MiniMaxH3MergeMotionWindow,
            MiniMaxH3TemporalVAEDecode,
            MiniMaxH3FastPatch,
            MiniMaxH3MultiBypassLoRA,
            MiniMaxH3ICUpscaleCondition,
            MiniMaxH3TaoMateUpsamplerLoader,
            MiniMaxH3LayoutGuidance,
            MiniMaxH3RefPrune,
            MiniMaxH3SelfLiftPrep,
            MiniMaxH3SelfLift,
        ]


async def comfy_entrypoint():
    return MiniMaxH3TemporalUpscalerExtension()
