"""Zero-VAE neural latent temporal decimator (`d× -> 1×`, d in {2, 3, 4}) for MiniMax H3.

Compresses Pass-2 dilated slow-motion H3 video latents back onto the 1× real-time 5k+2 grid
directly in latent space before Pass-3 spatial upscaling, without any VAE decode/re-encode.

Architecture:
  - `k0` (`t % 5 == 0`) is copied verbatim (empirically 0.0000 MSE across dilations).
  - `k1..k4` are predicted as zero-initialized residuals on top of the exact phase-pure
    center-slice tokens (`d=2:[2,4,6,8]`, `d=3:[2,6,9,13]`, `d=4:[3,8,13,17]`).
  - Per-rate 3x3 spatiotemporal stems ingest all `(5*d + 2)` block+halo tokens simultaneously
    into a shared 3-level spatial Residual U-Net (`192 -> 256 -> 320` with multi-dilation
    bottleneck `1, 2, 4, 1`), giving a ±64 latent-cell (±1024 px) receptive field while keeping
    1-cell local cel lines & textures razor-sharp via skip connections.
"""
from __future__ import annotations

from collections import OrderedDict
import math
from pathlib import Path
import logging

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file

from . import timeline as _timeline

LATENT_CH = 24
SUPPORTED_RATES = (2, 3, 4)
CENTER_PICKS = {
    2: (2, 4, 6, 8),
    3: (2, 6, 9, 13),
    4: (3, 8, 13, 17),
}
RATE_TO_IDX = {2: 0, 3: 1, 4: 2}

_DECIMATOR_CACHE: OrderedDict[tuple[str, str], "MiniMaxH3LatentDecimator"] = OrderedDict()
_MAX_CACHED_DECIMATORS = 1


class _ResBlock2D(nn.Module):
    def __init__(self, channels: int, emb_dim: int, dilation: int = 1, groups: int = 16):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.emb_proj = nn.Linear(emb_dim, channels * 2)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb_proj(F.silu(emb)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return x + h


class MiniMaxH3LatentDecimator(nn.Module):
    """Multi-scale spatial-temporal U-Net that packs `5*d + 2` dilated H3 tokens into `5` real-time tokens."""

    def __init__(self, base_ch: int = 192, mid_ch: int = 256, bot_ch: int = 320, emb_dim: int = 128):
        super().__init__()
        self.base_ch = int(base_ch)
        self.mid_ch = int(mid_ch)
        self.bot_ch = int(bot_ch)
        self.emb_dim = int(emb_dim)

        self.rate_emb = nn.Embedding(len(SUPPORTED_RATES), 64)
        self.emb_mlp = nn.Sequential(
            nn.Linear(64, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

        self.in_projs = nn.ModuleDict({
            str(d): nn.Conv2d((5 * d + 2) * LATENT_CH, base_ch, 3, padding=1)
            for d in SUPPORTED_RATES
        })

        self.enc0 = nn.ModuleList([_ResBlock2D(base_ch, emb_dim) for _ in range(3)])
        self.down1 = nn.Conv2d(base_ch, mid_ch, 3, stride=2, padding=1)
        self.enc1 = nn.ModuleList([_ResBlock2D(mid_ch, emb_dim) for _ in range(3)])
        self.down2 = nn.Conv2d(mid_ch, bot_ch, 3, stride=2, padding=1)
        self.mid = nn.ModuleList([
            _ResBlock2D(bot_ch, emb_dim, dilation=dil) for dil in (1, 2, 4, 1)
        ])

        self.up1_conv = nn.Conv2d(bot_ch, mid_ch, 3, padding=1)
        self.up1_fuse = nn.Conv2d(mid_ch * 2, mid_ch, 1)
        self.dec1 = nn.ModuleList([_ResBlock2D(mid_ch, emb_dim) for _ in range(3)])

        self.up0_conv = nn.Conv2d(mid_ch, base_ch, 3, padding=1)
        self.up0_fuse = nn.Conv2d(base_ch * 2, base_ch, 1)
        self.dec0 = nn.ModuleList([_ResBlock2D(base_ch, emb_dim) for _ in range(3)])

        self.out_norm = nn.GroupNorm(16, base_ch)
        self.out_projs = nn.ModuleDict()
        for d in SUPPORTED_RATES:
            proj = nn.Conv2d(base_ch, 4 * LATENT_CH, 3, padding=1)
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)
            self.out_projs[str(d)] = proj

    def forward_block(self, x_win: torch.Tensor, d: int) -> torch.Tensor:
        """Map `[B, 24, 5*d + 2, H, W]` (1 left halo + 5*d block + 1 right k0) -> `[B, 24, 5, H, W]`."""
        if d not in RATE_TO_IDX:
            raise ValueError(f"Unsupported decimation rate d={d}; expected one of {SUPPORTED_RATES}.")
        b_sz, ch, t_in, h_orig, w_orig = x_win.shape
        expected_t = 5 * d + 2
        if ch != LATENT_CH or t_in != expected_t:
            raise ValueError(f"Expected [B, {LATENT_CH}, {expected_t}, H, W], got {tuple(x_win.shape)}.")

        k0 = x_win[:, :, 1:2]
        picks = [p + 1 for p in CENTER_PICKS[d]]
        anchor_k14 = x_win[:, :, picks]

        x2d = x_win.permute(0, 2, 1, 3, 4).reshape(b_sz, expected_t * LATENT_CH, h_orig, w_orig)

        pad_h = (4 - (h_orig % 4)) % 4
        pad_w = (4 - (w_orig % 4)) % 4
        if pad_h > 0 or pad_w > 0:
            x2d = F.pad(x2d, (0, pad_w, 0, pad_h), mode="replicate")

        r_idx = torch.full((b_sz,), RATE_TO_IDX[d], dtype=torch.long, device=x_win.device)
        emb = self.emb_mlp(self.rate_emb(r_idx))

        h = self.in_projs[str(d)](x2d)
        for blk in self.enc0:
            h = blk(h, emb)
        s0 = h

        h = self.down1(h)
        for blk in self.enc1:
            h = blk(h, emb)
        s1 = h

        h = self.down2(h)
        for blk in self.mid:
            h = blk(h, emb)

        h = F.interpolate(h, size=s1.shape[-2:], mode="nearest")
        h = self.up1_conv(h)
        h = self.up1_fuse(torch.cat((h, s1), dim=1))
        for blk in self.dec1:
            h = blk(h, emb)

        h = F.interpolate(h, size=s0.shape[-2:], mode="nearest")
        h = self.up0_conv(h)
        h = self.up0_fuse(torch.cat((h, s0), dim=1))
        for blk in self.dec0:
            h = blk(h, emb)

        delta = self.out_projs[str(d)](F.silu(self.out_norm(h)))
        if pad_h > 0 or pad_w > 0:
            delta = delta[:, :, :h_orig, :w_orig]
        delta = delta.reshape(b_sz, 4, LATENT_CH, h_orig, w_orig).permute(0, 2, 1, 3, 4)
        k14 = anchor_k14 + delta
        return torch.cat((k0, k14), dim=2)

    @torch.no_grad()
    def decimate_clip(
        self,
        video: torch.Tensor,
        src_holds: list[int],
        max_dilation: int = 1,
        run_device: torch.device | None = None,
        offload_to_cpu: bool = False,
    ) -> tuple[torch.Tensor, list[int]]:
        """Decimate a full mixed-dilation H3 video latent `[B, 24, T_dil, H, W]` cleanly in latent space."""
        src_holds = _timeline._snap_holds(src_holds)
        n_base = len(src_holds)
        if (n_base - 5) % _timeline.LEGAL_STEP != 0 or n_base < 5:
            raise ValueError(f"Invalid base frame count {n_base} for H3 17k+5 grid.")
        src_dil = sum(src_holds)
        t_src = (src_dil - 5) // _timeline.LEGAL_STEP * 5 + 2
        if int(video.shape[2]) != t_src:
            raise ValueError(f"Video latent has {video.shape[2]} tokens, expected {t_src} from hold_map.")

        param = next(self.parameters())
        dt = param.dtype
        dev = run_device if run_device is not None else param.device
        orig_dev, orig_dt = video.device, video.dtype
        moved_to_run = (param.device != dev)
        if moved_to_run:
            self.to(device=dev)
        try:
            v = video.to(device=dev, dtype=dt)

            n_full_blocks = (n_base - 5) // _timeline.LEGAL_STEP
            cap = max(1, int(max_dilation))
            dst_holds: list[int] = []
            pieces: list[torch.Tensor] = []

            def _extract_win(t0: int, rate: int) -> torch.Tensor:
                idxs = [max(0, min(t_src - 1, t)) for t in range(t0 - 1, t0 + 5 * rate + 1)]
                return v[:, :, idxs]

            cursor = 0
            for blk in range(n_full_blocks):
                d_src = int(src_holds[blk * _timeline.LEGAL_STEP])
                if d_src <= 1:
                    pieces.append(v[:, :, cursor : cursor + 5])
                    dst_holds.extend([1] * _timeline.LEGAL_STEP)
                    cursor += 5
                elif cap >= 2 and d_src == 4:
                    p0 = self.forward_block(_extract_win(cursor, 2), d=2)
                    p1 = self.forward_block(_extract_win(cursor + 10, 2), d=2)
                    pieces.append(p0)
                    pieces.append(p1)
                    dst_holds.extend([2] * _timeline.LEGAL_STEP)
                    cursor += 20
                elif d_src in RATE_TO_IDX:
                    pieces.append(self.forward_block(_extract_win(cursor, d_src), d=d_src))
                    dst_holds.extend([1] * _timeline.LEGAL_STEP)
                    cursor += 5 * d_src
                else:
                    raise ValueError(f"Unsupported block dilation {d_src} in hold_map.")

            d_tail = int(src_holds[n_full_blocks * _timeline.LEGAL_STEP])
            if d_tail <= 1:
                pieces.append(v[:, :, cursor : cursor + 2])
                dst_holds.extend([1] * 5)
            elif d_tail in RATE_TO_IDX:
                tail_pred = self.forward_block(_extract_win(cursor, d_tail), d=d_tail)
                pieces.append(tail_pred[:, :, :2])
                dst_holds.extend([1] * 5)
            else:
                pieces.append(v[:, :, cursor : cursor + 2])
                dst_holds.extend([1] * 5)

            dst_holds = _timeline._snap_holds(dst_holds)
            out = torch.cat(pieces, dim=2).contiguous().to(device=orig_dev, dtype=orig_dt)
        finally:
            if offload_to_cpu and dev.type != "cpu":
                self.to(device="cpu")
        return out, dst_holds

    @torch.no_grad()
    def decimate_clip_smart_budget(
        self,
        video: torch.Tensor,
        src_holds: list[int],
        t_budget: int,
        run_device: torch.device | None = None,
        offload_to_cpu: bool = False,
        target_dils_override: list[int] | None = None,
    ) -> tuple[torch.Tensor, list[int], list[int]]:
        """Selectively decimate ONLY the lowest-motion dilated blocks until `T <= t_budget`.

        Keeps the hottest fast-motion bursts (`4x` slashes, `3x` leaps, extreme foreground motion)
        100% native dilated through Pass 3 while fitting cleanly inside the target Pass-3 window
        budget (zero extra context windows, zero VAE decode).
        """
        src_holds = _timeline._snap_holds(src_holds)
        n_base = len(src_holds)
        if (n_base - 5) % _timeline.LEGAL_STEP != 0 or n_base < 5:
            raise ValueError(f"Invalid base frame count {n_base} for H3 17k+5 grid.")
        src_dil = sum(src_holds)
        t_src = (src_dil - 5) // _timeline.LEGAL_STEP * 5 + 2
        if int(video.shape[2]) != t_src:
            raise ValueError(f"Video latent has {video.shape[2]} tokens, expected {t_src} from hold_map.")

        n_full_blocks = (n_base - 5) // _timeline.LEGAL_STEP
        src_dils = [int(src_holds[b * _timeline.LEGAL_STEP]) for b in range(n_full_blocks)]
        d_tail = int(src_holds[n_full_blocks * _timeline.LEGAL_STEP])

        if target_dils_override is not None:
            target_dils = [int(d) for d in target_dils_override]
            if len(target_dils) != n_full_blocks:
                raise ValueError(f"target_dils_override length {len(target_dils)} != {n_full_blocks}.")
        else:
            if t_src <= int(t_budget) or all(d <= 1 for d in src_dils):
                return video, src_holds, list(src_dils)
            target_dils = None

        if target_dils is None:
            # Score every dilated block by its 1x real-time stride velocity in latent space
            # so 2x, 3x, and 4x blocks sit on the exact same motion scale.
            block_scores: list[float] = []
            cursor = 0
            for d in src_dils:
                span = 5 * max(1, d)
                if d <= 1:
                    block_scores.append(0.0)
                else:
                    seg = video[0, :, cursor : cursor + span].float()
                    if seg.shape[1] > d:
                        rt_map = (seg[:, d:] - seg[:, :-d]).pow(2).mean(dim=0).sqrt()
                        per_step_q95 = torch.quantile(rt_map.flatten(1), 0.95, dim=1)
                        peak_burst = float(per_step_q95.max().item())
                        global_q98 = float(torch.quantile(rt_map.flatten(), 0.98).item())
                        mean_vel = float(rt_map.mean().item())
                        score = 0.55 * peak_burst + 0.30 * global_q98 + 0.15 * mean_vel
                    else:
                        score = 0.0
                    block_scores.append(score)
                cursor += span

            target_dils = list(src_dils)
            t_cur = t_src
            budget = max((n_base - 5) // _timeline.LEGAL_STEP * 5 + 2, int(t_budget))

            # Stage 1: Compress lowest-motion 2x blocks -> 1x (-5t each)
            cands_2x = sorted((b for b, d in enumerate(target_dils) if d == 2), key=lambda b: block_scores[b])
            for b in cands_2x:
                if t_cur <= budget:
                    break
                target_dils[b] = 1
                t_cur -= 5

            # Stage 2: Compress lowest-motion 4x -> 2x (-10t) or 3x -> 1x (-10t).
            # Halving 4x -> 2x still retains 2x slow-motion protection through Pass 3, whereas
            # dropping 3x -> 1x removes all slow-motion protection for the same -10t savings,
            # so prefer 4x -> 2x first unless the 4x peak is substantially faster (>1.35x).
            if t_cur > budget:
                cands_34 = sorted(
                    (b for b, d in enumerate(target_dils) if d in (3, 4)),
                    key=lambda b: block_scores[b] * (0.74 if target_dils[b] == 4 else 1.0),
                )
                for b in cands_34:
                    if t_cur <= budget:
                        break
                    if target_dils[b] == 4:
                        target_dils[b] = 2
                        t_cur -= 10
                    elif target_dils[b] == 3:
                        target_dils[b] = 1
                        t_cur -= 10

            # Stage 3: Extreme fallback only if still over budget — compress remaining 2x (halved 4x) -> 1x (-5t)
            if t_cur > budget:
                cands_rem = sorted((b for b, d in enumerate(target_dils) if d > 1), key=lambda b: block_scores[b])
                for b in cands_rem:
                    if t_cur <= budget:
                        break
                    delta_t = 5 * (target_dils[b] - 1)
                    target_dils[b] = 1
                    t_cur -= delta_t

            # Stage 4 (Zero-waste packing): if Stage 2 overshot below budget (e.g. -10t left +5t spare),
            # restore the highest-motion compressed 2x block(s) back to native 2x to fill the exact window budget.
            if t_cur + 5 <= budget:
                restorable = sorted(
                    (b for b, (ds, dd) in enumerate(zip(src_dils, target_dils)) if ds == 2 and dd == 1),
                    key=lambda b: block_scores[b],
                    reverse=True,
                )
                for b in restorable:
                    if t_cur + 5 > budget:
                        break
                    target_dils[b] = 2
                    t_cur += 5

        if target_dils == src_dils and d_tail <= 1:
            return video, src_holds, target_dils

        param = next(self.parameters())
        dt = param.dtype
        dev = run_device if run_device is not None else param.device
        orig_dev, orig_dt = video.device, video.dtype
        if param.device != dev:
            self.to(device=dev)
        try:
            v = video.to(device=dev, dtype=dt)
            dst_holds: list[int] = []
            pieces: list[torch.Tensor] = []

            def _extract_win(t0: int, rate: int) -> torch.Tensor:
                idxs = [max(0, min(t_src - 1, t)) for t in range(t0 - 1, t0 + 5 * rate + 1)]
                return v[:, :, idxs]

            cursor = 0
            for blk, (d_src, d_dst) in enumerate(zip(src_dils, target_dils)):
                if d_src == d_dst:
                    span = 5 * max(1, d_src)
                    pieces.append(v[:, :, cursor : cursor + span])
                    dst_holds.extend([d_dst] * _timeline.LEGAL_STEP)
                    cursor += span
                elif d_src == 4 and d_dst == 2:
                    pieces.append(self.forward_block(_extract_win(cursor, 2), d=2))
                    pieces.append(self.forward_block(_extract_win(cursor + 10, 2), d=2))
                    dst_holds.extend([2] * _timeline.LEGAL_STEP)
                    cursor += 20
                elif d_dst == 1 and d_src in RATE_TO_IDX:
                    pieces.append(self.forward_block(_extract_win(cursor, d_src), d=d_src))
                    dst_holds.extend([1] * _timeline.LEGAL_STEP)
                    cursor += 5 * d_src
                else:
                    raise ValueError(f"Unsupported selective transition {d_src}x -> {d_dst}x on block {blk}.")

            if d_tail <= 1:
                pieces.append(v[:, :, cursor : cursor + 2])
                dst_holds.extend([1] * 5)
            elif d_tail in RATE_TO_IDX:
                tail_pred = self.forward_block(_extract_win(cursor, d_tail), d=d_tail)
                pieces.append(tail_pred[:, :, :2])
                dst_holds.extend([1] * 5)
            else:
                pieces.append(v[:, :, cursor : cursor + 2])
                dst_holds.extend([1] * 5)

            dst_holds = _timeline._snap_holds(dst_holds)
            out = torch.cat(pieces, dim=2).contiguous().to(device=orig_dev, dtype=orig_dt)
        finally:
            if offload_to_cpu and dev.type != "cpu":
                self.to(device="cpu")
        return out, dst_holds, target_dils


def compute_pass3_token_budget(
    n_base_frames: int,
    target_hw: tuple[int, int],
    vram_gb: float = 8.0,
    has_active_lora: bool = True,
    stream_mult: float = 1.28,
    extra_reserved_gb: float = 0.0,
) -> int:
    """Compute the maximum Pass-3 token count that stays within the base 1x clip's Pass-3 window count.

    Mirrors `fast_patch.py`'s Pass-3 Auto-OOM Guard budget calculation so `neural_smart_budget`
    packs high-motion bursts right up to the base window ceiling without spilling into an extra window.
    """
    tokens_per_t = max(1, (int(target_hw[0]) // 2) * (int(target_hw[1]) // 2))
    active_lora_gb = 0.38 if has_active_lora else 0.0
    excess_lora_gb = max(0.0, active_lora_gb - 0.20)
    spark_extra_gb = 0.36
    eff_vram_gb = max(
        3.2,
        float(vram_gb) - excess_lora_gb * 2.2 - max(0.0, float(extra_reserved_gb)) - spark_extra_gb,
    )
    vram_scale = max(0.35, eff_vram_gb / 8.0)
    mult = max(1.0, float(stream_mult))
    full_ctx_budget = int(int((56_000 if has_active_lora else 60_000) * vram_scale) * mult)
    win_budget = int(int((52_000 if has_active_lora else 56_000) * vram_scale) * mult)
    raw_t = max(7, win_budget // tokens_per_t)
    max_win_t = max(7, ((raw_t - 2) // 5) * 5 + 2)
    full_ctx_t = max(7, ((max(7, full_ctx_budget // tokens_per_t) - 2) // 5) * 5 + 2)
    ov_t = 7 if max_win_t >= 17 else 2
    t_base = (int(n_base_frames) - 5) // _timeline.LEGAL_STEP * 5 + 2
    if t_base <= full_ctx_t:
        return full_ctx_t
    base_wins = max(2, math.ceil((t_base - ov_t) / max(1, max_win_t - ov_t)))
    return base_wins * max_win_t - (base_wins - 1) * ov_t

def load_latent_decimator(
    checkpoint_path: str | Path,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> MiniMaxH3LatentDecimator:
    """Load and LRU-cache a `MiniMaxH3LatentDecimator` checkpoint safely from `.safetensors`."""
    resolved = str(Path(checkpoint_path).resolve())
    key = (resolved, str(dtype))
    cached = _DECIMATOR_CACHE.get(key)
    if cached is not None:
        _DECIMATOR_CACHE.move_to_end(key)
        if next(cached.parameters()).device != device:
            cached.to(device=device)
        return cached

    sd = load_file(resolved, device="cpu")
    base_ch = int(sd["in_projs.2.weight"].shape[0])
    mid_ch = int(sd["down1.weight"].shape[0])
    bot_ch = int(sd["down2.weight"].shape[0])
    emb_dim = int(sd["emb_mlp.2.weight"].shape[0])
    model = MiniMaxH3LatentDecimator(base_ch=base_ch, mid_ch=mid_ch, bot_ch=bot_ch, emb_dim=emb_dim)
    model.load_state_dict(sd, strict=True)
    model.eval().to(device=device, dtype=dtype)
    for param in model.parameters():
        param.requires_grad_(False)

    _DECIMATOR_CACHE[key] = model
    while len(_DECIMATOR_CACHE) > _MAX_CACHED_DECIMATORS:
        _, evicted = _DECIMATOR_CACHE.popitem(last=False)
        evicted.to("cpu")
    logging.info(
        "[MiniMaxH3LatentDecimator] Loaded %s (%d/%d/%d ch, %.1f MB %s).",
        Path(resolved).name,
        base_ch,
        mid_ch,
        bot_ch,
        sum(p.numel() for p in model.parameters()) * 2 / (1024 * 1024),
        dtype,
    )
    return model
