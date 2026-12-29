"""Clean-room Block-28 linear semantic probes and shared spatiotemporal routing metadata.

All code in this module is original and MIT-compatible. Optional user-supplied or locally fitted
5,376-D linear probe directions live under `ComfyUI/models/h3_probes/*.safetensors`. When no probe
files are present, every downstream consumer falls back cleanly to latent motion/edge maps.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .helpers import PROBE_MODELS, _resolve_folder_file

PROBE_DEFAULT_BLOCK = 28
H3_HIDDEN_SIZE = 5376

_PROBE_CACHE_MAX = 8
_PROBE_VECTOR_CACHE: OrderedDict[str, tuple[float, torch.Tensor, int, float, float]] = OrderedDict()

_PASS1_PROBE_CACHE_MAX = 12
_PASS1_PROBE_MAPS: OrderedDict[str, dict[str, Any]] = OrderedDict()

_TEMPORAL_META_MAX = 32
_TEMPORAL_META_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()


def latent_fingerprint(video: torch.Tensor | None) -> str:
    """Compute a fast, deterministic content fingerprint for a 5D video latent `[B, C, T, H, W]`."""
    if video is None or not torch.is_tensor(video) or video.numel() == 0:
        return ""
    v = video.detach()
    h = hashlib.sha1()
    h.update(str(tuple(v.shape)).encode("ascii"))
    sample = v.reshape(-1)
    stride = max(1, sample.numel() // 512)
    sliced = sample[::stride][:512].to(device="cpu", dtype=torch.float32).contiguous()
    h.update(sliced.numpy().tobytes())
    return h.hexdigest()[:16]


def load_probe_calibrated(
    probe_name: str,
    expected_dim: int = H3_HIDDEN_SIZE,
    allow_direct_path: bool = False,
) -> tuple[torch.Tensor, int, float, float] | None:
    """Load a cached 1D linear probe `(direction, block_index, scale, bias)` from `models/h3_probes/`."""
    name = str(probe_name or "").strip()
    if not name or name.lower() in ("none", "(none)", "off"):
        return None
    path = None
    try:
        path = Path(_resolve_folder_file(PROBE_MODELS, name))
    except (FileNotFoundError, ValueError):
        if allow_direct_path:
            direct = Path(name)
            if direct.is_file():
                path = direct
        if path is None:
            logging.warning("[MiniMaxH3Probes] Probe file not found or rejected: %s (continuing without probe).", name)
            return None
    key = str(path.resolve())
    mtime = path.stat().st_mtime
    cached = _PROBE_VECTOR_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        _PROBE_VECTOR_CACHE.move_to_end(key)
        vec, blk, scale, bias = cached[1], cached[2], cached[3], cached[4]
    else:
        tensors = load_file(key, device="cpu")
        vec = None
        for candidate in ("direction", "weight", "vector", "probe"):
            if candidate in tensors:
                vec = tensors[candidate]
                break
        if vec is None and tensors:
            vec = next(iter(tensors.values()))
        if vec is None:
            logging.warning("[MiniMaxH3Probes] Empty probe safetensors: %s", path.name)
            return None
        vec = vec.detach().float().reshape(-1).contiguous()
        blk = PROBE_DEFAULT_BLOCK
        scale = 1.0
        bias = 0.0
        try:
            from safetensors import safe_open

            with safe_open(key, framework="pt", device="cpu") as sf:
                meta = sf.metadata() or {}
                if "block_index" in meta:
                    blk = int(meta["block_index"])
                if "scale" in meta:
                    scale = float(meta["scale"])
                if "bias" in meta:
                    bias = float(meta["bias"])
        except Exception:
            pass
        _PROBE_VECTOR_CACHE[key] = (mtime, vec, blk, scale, bias)
        while len(_PROBE_VECTOR_CACHE) > _PROBE_CACHE_MAX:
            _PROBE_VECTOR_CACHE.popitem(last=False)
    if expected_dim and vec.numel() != expected_dim:
        logging.warning(
            "[MiniMaxH3Probes] Probe %s has dim %d != expected %d; skipping.",
            path.name,
            vec.numel(),
            expected_dim,
        )
        return None
    return vec, blk, scale, bias


def load_probe_direction(
    probe_name: str,
    expected_dim: int = H3_HIDDEN_SIZE,
    allow_direct_path: bool = False,
) -> tuple[torch.Tensor, int] | None:
    """Load a cached 1D linear probe direction tensor and target block index from `models/h3_probes/`."""
    loaded = load_probe_calibrated(probe_name, expected_dim=expected_dim, allow_direct_path=allow_direct_path)
    if loaded is None:
        return None
    return loaded[0], loaded[1]


@torch.no_grad()
def score_hidden_tokens(
    hidden: torch.Tensor,
    direction: torch.Tensor,
    chunk_size: int = 8192,
    scale: float = 1.0,
    bias: float = 0.0,
) -> torch.Tensor:
    """Calibrated RMS-normalized linear readout `scale * (dot(h * mask, dir) / rms(h * mask)) + bias`."""
    d_vec = direction.to(device=hidden.device, dtype=torch.float32)
    active = (d_vec != 0).float()
    has_sparsity = not bool(active.all())
    parts = []
    for piece in hidden.split(int(max(256, chunk_size)), dim=0):
        p = torch.nan_to_num(piece.float(), nan=0.0, posinf=65504.0, neginf=-65504.0)
        if has_sparsity:
            p = p * active
        denom = p.square().mean(dim=-1).sqrt().clamp_min(1e-6)
        raw = (p @ d_vec) / denom
        if scale != 1.0 or bias != 0.0:
            raw = raw * float(scale) + float(bias)
        parts.append(raw)
    return torch.cat(parts, dim=0) if parts else hidden.new_zeros((0,), dtype=torch.float32)


def score_video_grid_from_hidden(
    video_hidden: torch.Tensor,
    direction: torch.Tensor,
    t_steps: int,
    rows: int,
    cols: int,
    groups: list[torch.Tensor] | None = None,
    scale: float = 1.0,
    bias: float = 0.0,
) -> torch.Tensor:
    """Project native or merged video hidden tokens onto a `[T, rows, cols]` patch-grid score map."""
    total = int(t_steps) * int(rows) * int(cols)
    if groups is None:
        scores = score_hidden_tokens(video_hidden[:total], direction, scale=scale, bias=bias)
        return scores.reshape(int(t_steps), int(rows), int(cols))

    flat = video_hidden.new_zeros((total,), dtype=torch.float32)
    counts = video_hidden.new_zeros((total,), dtype=torch.float32)
    lengths = [int(g.shape[0]) for g in groups]
    chunks = video_hidden.split(lengths, dim=0)
    for g_idx, h_chunk in zip(groups, chunks):
        s = score_hidden_tokens(h_chunk, direction, scale=scale, bias=bias)
        g_dev = g_idx.to(device=video_hidden.device)
        for col_i in range(g_dev.shape[1]):
            flat.index_add_(0, g_dev[:, col_i], s)
            counts.index_add_(0, g_dev[:, col_i], torch.ones_like(s))
    flat = flat / counts.clamp_min(1.0)
    return flat.reshape(int(t_steps), int(rows), int(cols))


def store_pass1_probes(
    key: str,
    face_map: torch.Tensor | None = None,
    smear_map: torch.Tensor | None = None,
    t_steps: int | None = None,
    rows: int | None = None,
    cols: int | None = None,
    sigma: float = 0.0,
) -> None:
    """Store captured Pass-1 Block-28 probe maps on CPU fp16 in the shared LRU cache."""
    if face_map is None and smear_map is None:
        return
    entry: dict[str, Any] = {
        "sigma": float(sigma),
        "t_steps": int(t_steps) if t_steps is not None else int((face_map if face_map is not None else smear_map).shape[0]),
        "rows": int(rows) if rows is not None else int((face_map if face_map is not None else smear_map).shape[1]),
        "cols": int(cols) if cols is not None else int((face_map if face_map is not None else smear_map).shape[2]),
    }
    if face_map is not None:
        entry["face_map"] = face_map.detach().to(device="cpu", dtype=torch.float16).contiguous()
    if smear_map is not None:
        entry["smear_map"] = smear_map.detach().to(device="cpu", dtype=torch.float16).contiguous()
    keys = [k for k in (key, "latest") if k]
    for k in keys:
        _PASS1_PROBE_MAPS[k] = entry
        _PASS1_PROBE_MAPS.move_to_end(k)
    while len(_PASS1_PROBE_MAPS) > _PASS1_PROBE_CACHE_MAX:
        oldest = next(iter(_PASS1_PROBE_MAPS))
        if oldest == "latest" and len(_PASS1_PROBE_MAPS) > 1:
            _PASS1_PROBE_MAPS.move_to_end(oldest)
            oldest = next(iter(_PASS1_PROBE_MAPS))
        _PASS1_PROBE_MAPS.pop(oldest, None)


def get_pass1_probes(video: torch.Tensor | None = None, key: str = "") -> dict[str, Any] | None:
    """Retrieve captured Pass-1 probe maps by key, latent fingerprint, or compatible `latest` entry."""
    candidates = []
    if key:
        candidates.append(key)
    if video is not None:
        fp = latent_fingerprint(video)
        if fp:
            candidates.append(fp)
    candidates.append("latest")
    for k in candidates:
        entry = _PASS1_PROBE_MAPS.get(k)
        if entry is None:
            continue
        if video is not None and k == "latest":
            # Match temporal token count on Pass-1 -> Pass-2 handoff when using `latest`.
            if int(video.shape[2]) != int(entry["t_steps"]):
                continue
        _PASS1_PROBE_MAPS.move_to_end(k)
        return entry
    return None


def store_temporal_metadata(
    key: str,
    *,
    block_dilations: list[int],
    holds: list[int],
    diff_map: torch.Tensor | None,
    global_means: list[float],
    pan_flags: list[bool],
    t_base: int,
    t_dil: int,
    rows: int,
    cols: int,
    spatial_scale: float = 1.0,
    crop_t0: int = 0,
    crop_t1: int | None = None,
    face_map: torch.Tensor | None = None,
    smear_map: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Register temporal dilation and motion maps for downstream Pass-2/Pass-3 Hourglass routing."""
    meta: dict[str, Any] = {
        "block_dilations": [int(d) for d in block_dilations],
        "holds": [int(h) for h in holds],
        "diff_map": diff_map.detach().to(device="cpu", dtype=torch.float16).contiguous() if diff_map is not None else None,
        "global_means": [float(g) for g in global_means],
        "pan_flags": [bool(p) for p in pan_flags],
        "t_base": int(t_base),
        "t_dil": int(t_dil),
        "rows": int(rows),
        "cols": int(cols),
        "spatial_scale": float(spatial_scale),
        "crop_t0": int(crop_t0),
        "crop_t1": int(t_dil if crop_t1 is None else crop_t1),
        "face_map": face_map.detach().to(device="cpu", dtype=torch.float16).contiguous() if face_map is not None else None,
        "smear_map": smear_map.detach().to(device="cpu", dtype=torch.float16).contiguous() if smear_map is not None else None,
    }
    crop_len = int(meta["crop_t1"]) - int(meta["crop_t0"])
    keys = [
        k
        for k in (key, f"shape:{crop_len}:{int(rows)}:{int(cols)}", f"spatial:{int(rows)}:{int(cols)}", "latest")
        if k
    ]
    for k in keys:
        _TEMPORAL_META_CACHE[k] = meta
        _TEMPORAL_META_CACHE.move_to_end(k)
    while len(_TEMPORAL_META_CACHE) > _TEMPORAL_META_MAX:
        oldest = next(iter(_TEMPORAL_META_CACHE))
        if oldest == "latest" and len(_TEMPORAL_META_CACHE) > 1:
            _TEMPORAL_META_CACHE.move_to_end(oldest)
            oldest = next(iter(_TEMPORAL_META_CACHE))
        _TEMPORAL_META_CACHE.pop(oldest, None)
    return meta


def get_temporal_metadata(
    video: torch.Tensor | None = None,
    t_steps: int | None = None,
    rows: int | None = None,
    cols: int | None = None,
    key: str = "",
) -> dict[str, Any] | None:
    """Retrieve temporal routing metadata matching the current dilated/cropped video sequence."""
    if video is not None and torch.is_tensor(video) and video.ndim == 5:
        if t_steps is None:
            t_steps = int(video.shape[2])
        if rows is None:
            rows = int(video.shape[3]) // 2
        if cols is None:
            cols = int(video.shape[4]) // 2
    candidates = []
    if key:
        candidates.append(key)
    if video is not None:
        fp = latent_fingerprint(video)
        if fp:
            candidates.append(fp)
    if t_steps is not None and rows is not None and cols is not None:
        candidates.append(f"shape:{int(t_steps)}:{int(rows)}:{int(cols)}")
    if rows is not None and cols is not None:
        candidates.append(f"spatial:{int(rows)}:{int(cols)}")
    candidates.append("latest")
    for k in candidates:
        meta = _TEMPORAL_META_CACHE.get(k)
        if meta is None:
            continue
        if t_steps is not None and k == "latest":
            crop_len = int(meta["crop_t1"]) - int(meta["crop_t0"])
            if int(t_steps) not in (int(meta["t_dil"]), crop_len) and int(t_steps) > int(meta["t_dil"]):
                continue
        _TEMPORAL_META_CACHE.move_to_end(k)
        return meta
    return None


def _resize_3d_map(
    grid: torch.Tensor | None,
    t_indices: list[int],
    target_rows: int,
    target_cols: int,
    total_dil_t: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Map a `[T_src, R_src, C_src]` score tensor onto `[len(t_indices), target_rows, target_cols]`."""
    if grid is None or grid.numel() == 0:
        return None
    g = grid.float()
    src_t = int(g.shape[0])
    if src_t != total_dil_t and total_dil_t > 0:
        # Resample along time from base or dilated grid onto `total_dil_t`
        g_5d = g.unsqueeze(0).unsqueeze(0)
        g = F.interpolate(g_5d, size=(int(total_dil_t), int(g.shape[1]), int(g.shape[2])), mode="trilinear", align_corners=False)[0, 0]
    idx_t = torch.tensor([max(0, min(int(g.shape[0]) - 1, int(i))) for i in t_indices], dtype=torch.long)
    sliced = g.index_select(0, idx_t)
    if int(sliced.shape[1]) != int(target_rows) or int(sliced.shape[2]) != int(target_cols):
        sliced = F.interpolate(
            sliced.unsqueeze(1),
            size=(int(target_rows), int(target_cols)),
            mode="bilinear",
            align_corners=False,
        )[:, 0]
    return sliced.to(device=device)


def build_token_dilation_vector(block_dilations: list[int], t_dil: int) -> list[int]:
    """Expand per-17f-block dilations onto per-dilated-token dilation factors `[t_dil]`."""
    out: list[int] = []
    for idx, dil in enumerate(block_dilations):
        d = max(1, int(dil))
        n_tok = 5 * d if idx < len(block_dilations) - 1 else max(2, int(t_dil) - len(out))
        out.extend([d] * n_tok)
    if len(out) < t_dil:
        out.extend([1] * (t_dil - len(out)))
    return out[:t_dil]


def build_token_pan_vector(block_dilations: list[int], pan_flags: list[bool], t_dil: int) -> list[bool]:
    """Expand per-17f-block camera-pan flags onto per-dilated-token booleans `[t_dil]`."""
    out: list[bool] = []
    for idx, (dil, pan) in enumerate(zip(block_dilations, pan_flags)):
        d = max(1, int(dil))
        n_tok = 5 * d if idx < len(block_dilations) - 1 else max(2, int(t_dil) - len(out))
        out.extend([bool(pan)] * n_tok)
    if len(out) < t_dil:
        out.extend([False] * (t_dil - len(out)))
    return out[:t_dil]


def slice_temporal_metadata(
    meta: dict[str, Any] | None,
    t_steps: int,
    rows: int,
    cols: int,
    device: torch.device,
    window_indices: list[int] | None = None,
) -> dict[str, Any]:
    """Align cached temporal dilation, pan flags, motion diff, and probe maps to the active window."""
    if meta is None:
        return {
            "token_dilations": [1] * int(t_steps),
            "token_pan": [False] * int(t_steps),
            "global_t_indices": list(window_indices) if window_indices is not None else list(range(int(t_steps))),
            "diff_map": None,
            "face_map": None,
            "smear_map": None,
        }
    t_dil = int(meta["t_dil"])
    crop_t0 = int(meta.get("crop_t0", 0))
    if window_indices is not None and len(window_indices) == int(t_steps):
        global_t = [crop_t0 + int(i) for i in window_indices]
    else:
        global_t = [crop_t0 + i for i in range(int(t_steps))]
    full_dils = build_token_dilation_vector(meta["block_dilations"], t_dil)
    full_pans = build_token_pan_vector(meta["block_dilations"], meta["pan_flags"], t_dil)
    tok_dils = [full_dils[max(0, min(t_dil - 1, g))] for g in global_t]
    tok_pans = [full_pans[max(0, min(t_dil - 1, g))] for g in global_t]
    return {
        "token_dilations": tok_dils,
        "token_pan": tok_pans,
        "global_t_indices": global_t,
        "diff_map": _resize_3d_map(meta.get("diff_map"), global_t, rows, cols, t_dil, device),
        "face_map": _resize_3d_map(meta.get("face_map"), global_t, rows, cols, t_dil, device),
        "smear_map": _resize_3d_map(meta.get("smear_map"), global_t, rows, cols, t_dil, device),
    }


def clear_caches() -> None:
    """Reset in-memory probe and temporal metadata caches (used in unit tests)."""
    _PASS1_PROBE_MAPS.clear()
    _TEMPORAL_META_CACHE.clear()
