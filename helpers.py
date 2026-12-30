"""Shared checkpoint resolution, latent tensor utilities, and HD keyframe/ref re-encoding for MiniMax H3."""
import logging
import math
import json
import os
from pathlib import Path

import folder_paths
import torch
import torch.nn.functional as F
from comfy import model_management
import comfy.utils

TEMPORAL_MODELS = "h3_temporal_models"
SPATIAL_MODELS = "latent_upscale_models"
PROBE_MODELS = "h3_probes"
CATEGORY = "MiniMax H3/Temporal Upscaler"

folder_paths.folder_names_and_paths.setdefault(TEMPORAL_MODELS, ([], {".safetensors"}))
folder_paths.add_model_folder_path(TEMPORAL_MODELS, str(Path(folder_paths.models_dir) / TEMPORAL_MODELS))
folder_paths.folder_names_and_paths.setdefault(PROBE_MODELS, ([], {".safetensors"}))
folder_paths.add_model_folder_path(PROBE_MODELS, str(Path(folder_paths.models_dir) / PROBE_MODELS))


def _probe_options():
    names = folder_paths.get_filename_list(PROBE_MODELS) if PROBE_MODELS in folder_paths.folder_names_and_paths else []
    files = [name for name in sorted(names) if name.lower().endswith(".safetensors")]
    return ["none", *files]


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
    # H3-Causal-Upsampler (yunfengWu/H3_Causal_Upsampler): 2D resizer + causal 3D temporal_blocks
    causal_in = meta.get("resizer.conv_in.weight")
    causal_out = meta.get("resizer.conv_out.weight")
    if causal_in and causal_out and "temporal_blocks.0.dwconv.weight" in meta:
        cin_s = causal_in.get("shape") or ()
        cout_s = causal_out.get("shape") or ()
        return len(cin_s) == 4 and cin_s[1] == 24 and len(cout_s) == 4 and cout_s[0] == 24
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


def _is_within_dirs(target_path, allowed_dirs):
    """Return True if `target_path` resolves inside at least one directory in `allowed_dirs`."""
    try:
        resolved = Path(target_path).resolve()
    except OSError:
        return False
    for base in allowed_dirs:
        try:
            if resolved.is_relative_to(Path(base).resolve()):
                return True
        except (OSError, ValueError):
            continue
    return False


def _resolve_folder_file(folder, filename):
    """Resolve a ComfyUI model/LoRA path across Windows/Linux separators and optional subfolders."""
    raw = str(filename or "").strip()
    if not raw or raw == "none":
        raise FileNotFoundError(f"No file selected for '{folder}'.")
    if "\x00" in raw or ".." in Path(raw.replace("\\", "/")).parts:
        raise ValueError(f"Unsafe path rejected for '{folder}': {raw!r}")
    allowed_dirs = folder_paths.get_folder_paths(folder) if folder in folder_paths.folder_names_and_paths else []

    def _accept(candidate):
        if not candidate:
            return False
        return (not allowed_dirs) or _is_within_dirs(candidate, allowed_dirs)

    path = folder_paths.get_full_path(folder, raw)
    if _accept(path):
        return path
    norm_os = raw.replace("\\", os.sep).replace("/", os.sep)
    path = folder_paths.get_full_path(folder, norm_os)
    if _accept(path):
        return path
    target_norm = raw.replace("\\", "/").lower()
    target_base = target_norm.rsplit("/", 1)[-1]
    candidates = folder_paths.get_filename_list(folder) if folder in folder_paths.folder_names_and_paths else []
    for cand in candidates:
        if cand.replace("\\", "/").lower() == target_norm:
            found = folder_paths.get_full_path(folder, cand)
            if _accept(found):
                return found
    base_matches = [cand for cand in candidates if cand.replace("\\", "/").rsplit("/", 1)[-1].lower() == target_base]
    if base_matches:
        found = folder_paths.get_full_path(folder, base_matches[0])
        if _accept(found):
            return found
    resolved = folder_paths.get_full_path_or_raise(folder, norm_os)
    if not _accept(resolved):
        raise ValueError(f"Resolved path escapes '{folder}' directory: {raw!r}")
    return resolved


def _resolve_spatial_checkpoint(selection, spatial_scale=1.0):
    """Resolve a dedicated H3 spatial upscaler path, or (None, None) to use the temporal checkpoint."""
    choice = (selection or "auto").strip()
    if choice == "same_as_temporal":
        return None, None
    if choice != "auto":
        return _resolve_folder_file(SPATIAL_MODELS, choice), choice

    high_scale = float(spatial_scale or 1.0) > 2.05

    def _rank(name):
        low = name.lower()
        if "causal" in low and ("h3" in low or "upsampl" in low or "upscal" in low):
            score = 9
        elif "taomate" in low and ("upscal" in low or "refvsr" in low):
            score = 8 if high_scale else 7
        elif ("2d_conv" in low or ("2d" in low and "upscal" in low)) and ("h3" in low or "minimax" in low):
            score = 7 if high_scale else 6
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
    if src_len == 0 or target_len == 0:
        return src_audio.new_zeros((*src_audio.shape[:-1], target_len))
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


def _remap_audio_latent_between_holds(src_audio, src_holds, dst_holds, target_len):
    """Remap a dilated Pass-2 audio latent from `src_holds` clock onto a decimated `dst_holds` clock."""
    world_len = len(src_holds)
    if len(dst_holds) != world_len:
        raise ValueError(f"Hold map world lengths differ ({world_len} vs {len(dst_holds)}).")
    src_dil = sum(int(h) for h in src_holds)
    dst_dil = sum(int(h) for h in dst_holds)
    src_len = int(src_audio.shape[-1])
    if src_len == target_len and src_holds == dst_holds:
        return src_audio.clone()
    if src_len == 0 or target_len == 0 or src_dil <= 0 or dst_dil <= 0:
        return src_audio.new_zeros((*src_audio.shape[:-1], target_len))
    src_h = torch.tensor(src_holds, dtype=torch.float64)
    dst_h = torch.tensor(dst_holds, dtype=torch.float64)
    src_cum = torch.zeros(world_len + 1, dtype=torch.float64)
    dst_cum = torch.zeros(world_len + 1, dtype=torch.float64)
    src_cum[1:] = torch.cumsum(src_h, dim=0)
    dst_cum[1:] = torch.cumsum(dst_h, dim=0)
    dst_frames = (torch.arange(target_len, dtype=torch.float64) + 0.5) * (dst_dil / float(target_len))
    idx = torch.searchsorted(dst_cum[1:].contiguous(), dst_frames, right=True).clamp(0, world_len - 1)
    frac = (dst_frames - dst_cum[idx]) / dst_h[idx].clamp_min(1.0)
    src_frames = src_cum[idx] + frac * src_h[idx]
    src_pos = (src_frames * (src_len / float(src_dil)) - 0.5).clamp(0.0, float(src_len - 1))
    lo = torch.floor(src_pos).to(torch.long)
    hi = (lo + 1).clamp(max=src_len - 1)
    weight = (src_pos - lo.to(torch.float64)).to(device=src_audio.device, dtype=src_audio.dtype)
    lo_dev = lo.to(src_audio.device)
    hi_dev = hi.to(src_audio.device)
    return src_audio.index_select(-1, lo_dev).lerp(src_audio.index_select(-1, hi_dev), weight)


def _resolve_decimator_checkpoint():
    """Return `(path, filename)` for the best available neural latent decimator in `h3_temporal_models`."""
    files = (
        folder_paths.get_filename_list(TEMPORAL_MODELS)
        if TEMPORAL_MODELS in folder_paths.folder_names_and_paths
        else []
    )
    preferred = [f for f in files if "decimator" in f.lower() and f.lower().endswith(".safetensors")]
    if not preferred:
        return None, None
    preferred.sort(key=lambda s: ("v4" not in s.lower(), "v3" not in s.lower(), "v2" not in s.lower(), "v1" not in s.lower(), s.lower()))
    name = preferred[0]
    return _resolve_folder_file(TEMPORAL_MODELS, name), name


def _target_latent_hw(video, spatial_scale):
    scale = float(spatial_scale or 1.0)
    h, w = int(video.shape[-2]), int(video.shape[-1])
    if scale <= 1.0:
        return (h, w)
    # MiniMax H3 patches 2x2 latent cells (32px pixel multiple), so latent H/W must stay even.
    th = max(2, int(round(h * scale / 2.0)) * 2)
    tw = max(2, int(round(w * scale / 2.0)) * 2)
    return (th, tw)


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


def _reencode_hd_refs_and_keyframes(
    conditioning,
    vae,
    tgt_px_w,
    tgt_px_h,
    *,
    first_frame=None,
    last_frame=None,
    ref_image_3=None,
    include_img_refs=True,
    log_prefix="[MiniMaxH3]",
):
    """Re-encode full-resolution I2V/FL2V keyframes or Ref2V image refs directly at Pass-3 HD resolution."""
    hi_res_kfs = {}
    hi_res_img_refs = {}
    notes = []

    # Fast-path: reuse pre-encoded Dual-Res HD RefPack latents with ZERO VAE load/encode!
    if include_img_refs:
        cached_hd = None
        for _, m in conditioning:
            if isinstance(m.get("minimax_hd_refs"), dict) and m["minimax_hd_refs"]:
                cached_hd = m["minimax_hd_refs"]
                break
        if cached_hd:
            descs = []
            for r_idx, item in sorted(cached_hd.items()):
                if isinstance(item, tuple) and len(item) == 3 and torch.is_tensor(item[0]):
                    hi_res_img_refs[int(r_idx)] = item
                    descs.append(f"ref{int(r_idx) + 1}={int(item[2]) * 16}x{int(item[1]) * 16}")
            if hi_res_img_refs:
                notes.append(f"Dual-Res RefPack HD cache hit (0.00s VAE): {', '.join(descs)}.")
                logging.info(
                    "%s Pass-3 Dual-Res RefPack HD cache hit (0 VAE calls): %s.",
                    log_prefix, ", ".join(descs),
                )
                has_kfs_check = any(bool(m.get("minimax_keyframes")) for _, m in conditioning)
                if not has_kfs_check:
                    return hi_res_kfs, hi_res_img_refs, notes

    if vae is None:
        return hi_res_kfs, hi_res_img_refs, notes

    has_kfs = any(bool(m.get("minimax_keyframes")) for _, m in conditioning)
    first_img_refs = []
    for _, m in conditioning:
        if m.get("minimax_refs"):
            first_img_refs = [
                b for b in m["minimax_refs"] if isinstance(b, dict) and b.get("kind") == "image"
            ]
            if first_img_refs:
                break

    if not include_img_refs:
        first_img_refs = []
    ref_slots = (first_frame, last_frame, ref_image_3)
    has_any_ref_img = any(img is not None for img in ref_slots)
    if not ((has_kfs and (first_frame is not None or last_frame is not None)) or (not has_kfs and first_img_refs and has_any_ref_img)):
        return hi_res_kfs, hi_res_img_refs, notes

    vae_used = False
    try:
        if has_kfs:
            if first_frame is not None:
                img_f = comfy.utils.common_upscale(
                    first_frame[:1, ..., :3].movedim(-1, 1), tgt_px_w, tgt_px_h, "lanczos", "disabled"
                ).movedim(1, -1)
                hi_res_kfs["first"] = vae.encode(img_f).cpu()
                vae_used = True
            if last_frame is not None:
                img_l = comfy.utils.common_upscale(
                    last_frame[:1, ..., :3].movedim(-1, 1), tgt_px_w, tgt_px_h, "lanczos", "center"
                ).movedim(1, -1)
                hi_res_kfs["last"] = vae.encode(img_l).cpu()
                vae_used = True
            if hi_res_kfs:
                notes.append(f"Full-res keyframe re-anchor ({tgt_px_w}x{tgt_px_h}): {', '.join(hi_res_kfs.keys())}.")
                logging.info(
                    "%s Re-encoded true %dx%d keyframe(s): %s.",
                    log_prefix, tgt_px_w, tgt_px_h, ", ".join(hi_res_kfs.keys()),
                )
        elif first_img_refs and has_any_ref_img:
            # Cap HD Ref2V re-encode at ~1.05 MP (1344x768 equivalent) to bound static ref tokens on 8 GB VRAM.
            tgt_area = min(float(tgt_px_w * tgt_px_h), 1344.0 * 768.0)
            encoded_descs = []
            for r_idx, img in enumerate(ref_slots):
                if img is None or r_idx >= len(first_img_refs):
                    continue
                orig_blk = first_img_refs[r_idx]
                ih, iw = int(img.shape[1]), int(img.shape[2])
                scale = min(1.0, math.sqrt(tgt_area / max(1, iw * ih)))
                tw = max(32, round(iw * scale / 32) * 32)
                th = max(32, round(ih * scale / 32) * 32)
                orig_cells = int(orig_blk.get("latent_h", 0)) * int(orig_blk.get("latent_w", 0))
                if (th // 16) * (tw // 16) <= orig_cells:
                    continue
                img_r = comfy.utils.common_upscale(
                    img[:1, ..., :3].movedim(-1, 1), tw, th, "lanczos", "disabled"
                ).movedim(1, -1)
                hi_res_img_refs[r_idx] = (vae.encode(img_r).cpu(), th // 16, tw // 16)
                encoded_descs.append(f"ref{r_idx + 1}={tw}x{th}")
                vae_used = True
            if encoded_descs:
                notes.append(f"Full-res Ref2V re-encode: {', '.join(encoded_descs)}.")
                logging.info(
                    "%s Re-encoded %d HD Ref2V reference image(s) for Pass 3: %s.",
                    log_prefix, len(encoded_descs), ", ".join(encoded_descs),
                )
    finally:
        if vae_used and hasattr(vae, "patcher"):
            model_management.unload_model_and_clones(vae.patcher)
            model_management.soft_empty_cache()

    return hi_res_kfs, hi_res_img_refs, notes
