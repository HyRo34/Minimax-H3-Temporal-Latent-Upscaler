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
    """Multi-scale spatial-temporal U-Net that packs dilated H3 tokens (`d× -> 1×`, `3× -> 2×`, `4× -> 2×`) in latent space."""

    def __init__(
        self,
        base_ch: int = 192,
        mid_ch: int = 256,
        bot_ch: int = 320,
        emb_dim: int = 128,
        has_3to2: bool = True,
        has_4to2: bool = True,
        has_fullres_dil: bool = True,
    ):
        super().__init__()
        self.base_ch = int(base_ch)
        self.mid_ch = int(mid_ch)
        self.bot_ch = int(bot_ch)
        self.emb_dim = int(emb_dim)
        self.has_3to2 = bool(has_3to2)
        self.has_4to2 = bool(has_4to2)
        self.has_fullres_dil = bool(has_fullres_dil)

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
        if self.has_fullres_dil:
            self.enc0_dil = nn.ModuleList([
                _ResBlock2D(base_ch, emb_dim, dilation=2),
                _ResBlock2D(base_ch, emb_dim, dilation=4),
            ])
            for blk in self.enc0_dil:
                nn.init.zeros_(blk.conv2.weight)
                nn.init.zeros_(blk.conv2.bias)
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

        if self.has_3to2:
            self.rate_emb_3to2 = nn.Parameter(torch.zeros(1, 64))
            self.in_proj_3to2 = nn.Conv2d(17 * LATENT_CH, base_ch, 3, padding=1)
            self.out_proj_3to2 = nn.Conv2d(base_ch, 9 * LATENT_CH, 3, padding=1)
            nn.init.zeros_(self.out_proj_3to2.weight)
            nn.init.zeros_(self.out_proj_3to2.bias)

        if self.has_4to2:
            self.rate_emb_4to2 = nn.Parameter(torch.zeros(1, 64))
            self.in_proj_4to2 = nn.Conv2d(22 * LATENT_CH, base_ch, 3, padding=1)
            self.out_proj_4to2 = nn.Conv2d(base_ch, 8 * LATENT_CH, 3, padding=1)
            nn.init.zeros_(self.out_proj_4to2.weight)
            nn.init.zeros_(self.out_proj_4to2.bias)

    def _forward_backbone(
        self,
        x2d: torch.Tensor,
        in_proj: nn.Conv2d,
        emb_raw: torch.Tensor,
        h_orig: int,
        w_orig: int,
    ) -> torch.Tensor:
        pad_h = (4 - (h_orig % 4)) % 4
        pad_w = (4 - (w_orig % 4)) % 4
        if pad_h > 0 or pad_w > 0:
            x2d = F.pad(x2d, (0, pad_w, 0, pad_h), mode="replicate")

        emb = self.emb_mlp(emb_raw)
        h = in_proj(x2d)
        for blk in self.enc0:
            h = blk(h, emb)
        if self.has_fullres_dil:
            for blk in self.enc0_dil:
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

        h = F.silu(self.out_norm(h))
        if pad_h > 0 or pad_w > 0:
            h = h[:, :, :h_orig, :w_orig]
        return h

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
        r_idx = torch.full((b_sz,), RATE_TO_IDX[d], dtype=torch.long, device=x_win.device)
        feat = self._forward_backbone(x2d, self.in_projs[str(d)], self.rate_emb(r_idx), h_orig, w_orig)
        delta = self.out_projs[str(d)](feat)
        delta = delta.reshape(b_sz, 4, LATENT_CH, h_orig, w_orig).permute(0, 2, 1, 3, 4)
        k14 = anchor_k14 + delta
        return torch.cat((k0, k14), dim=2)

    def forward_block_3to2(self, x_win: torch.Tensor) -> torch.Tensor:
        """Map `[B, 24, 17, H, W]` (3x block + halos) -> `[B, 24, 10, H, W]` (2x slow-mo block)."""
        if not self.has_3to2:
            raise RuntimeError("This decimator checkpoint does not include the 3x->2x bridge head.")
        b_sz, ch, t_in, h_orig, w_orig = x_win.shape
        if ch != LATENT_CH or t_in != 17:
            raise ValueError(f"Expected [B, {LATENT_CH}, 17, H, W], got {tuple(x_win.shape)}.")

        k0 = x_win[:, :, 1:2]
        # Exact phase-aligned 1.5*u (u=1..9) linear anchors inside x_win (where index 1 is t=0)
        anchors = [
            0.5 * (x_win[:, :, 2] + x_win[:, :, 3]),    # u=1 -> t=1.5
            x_win[:, :, 4],                              # u=2 -> t=3.0
            0.5 * (x_win[:, :, 5] + x_win[:, :, 6]),    # u=3 -> t=4.5
            x_win[:, :, 7],                              # u=4 -> t=6.0
            0.5 * (x_win[:, :, 8] + x_win[:, :, 9]),    # u=5 -> t=7.5 (2x chunk-1 k0)
            x_win[:, :, 10],                             # u=6 -> t=9.0
            0.5 * (x_win[:, :, 11] + x_win[:, :, 12]),  # u=7 -> t=10.5
            x_win[:, :, 13],                             # u=8 -> t=12.0
            0.5 * (x_win[:, :, 14] + x_win[:, :, 15]),  # u=9 -> t=13.5
        ]
        anchor_u19 = torch.stack(anchors, dim=2)

        x2d = x_win.permute(0, 2, 1, 3, 4).reshape(b_sz, 17 * LATENT_CH, h_orig, w_orig)
        emb_raw = self.rate_emb_3to2.expand(b_sz, -1)
        feat = self._forward_backbone(x2d, self.in_proj_3to2, emb_raw, h_orig, w_orig)
        delta = self.out_proj_3to2(feat)
        delta = delta.reshape(b_sz, 9, LATENT_CH, h_orig, w_orig).permute(0, 2, 1, 3, 4)
        return torch.cat((k0, anchor_u19 + delta), dim=2)

    def forward_block_4to2(self, x_win: torch.Tensor) -> torch.Tensor:
        """Map `[B, 24, 22, H, W]` (4x block + halos) -> `[B, 24, 10, H, W]` (2x slow-mo block).

        Copies BOTH chunk-0 keyframe (`u=0` from `t=0`) AND chunk-1 keyframe (`u=5` from `t=10`)
        verbatim (empirically 0.0000 MSE), predicting residuals only for the 8 non-keyframe slots.
        """
        if not self.has_4to2:
            raise RuntimeError("This decimator checkpoint does not include the native 4x->2x head.")
        b_sz, ch, t_in, h_orig, w_orig = x_win.shape
        if ch != LATENT_CH or t_in != 22:
            raise ValueError(f"Expected [B, {LATENT_CH}, 22, H, W], got {tuple(x_win.shape)}.")

        k0_c0 = x_win[:, :, 1:2]     # t=0  -> u=0 (exact)
        k0_c1 = x_win[:, :, 11:12]   # t=10 -> u=5 (exact)
        anc_c0 = x_win[:, :, [3, 5, 7, 9]]       # t=2,4,6,8   -> u=1..4
        anc_c1 = x_win[:, :, [13, 15, 17, 19]]   # t=12,14,16,18 -> u=6..9

        x2d = x_win.permute(0, 2, 1, 3, 4).reshape(b_sz, 22 * LATENT_CH, h_orig, w_orig)
        emb_raw = self.rate_emb_4to2.expand(b_sz, -1)
        feat = self._forward_backbone(x2d, self.in_proj_4to2, emb_raw, h_orig, w_orig)
        delta = self.out_proj_4to2(feat)
        delta = delta.reshape(b_sz, 8, LATENT_CH, h_orig, w_orig).permute(0, 2, 1, 3, 4)
        u14 = anc_c0 + delta[:, :, :4]
        u69 = anc_c1 + delta[:, :, 4:]
        return torch.cat((k0_c0, u14, k0_c1, u69), dim=2)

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
                    # Dual 2x->1x calls beat single-pass 4to2 by ~2x MSE (full U-Net capacity per
                    # half + 4x more training pairs, with exact k0 at both t=0 and t=10).
                    p0 = self.forward_block(_extract_win(cursor, 2), d=2)
                    p1 = self.forward_block(_extract_win(cursor + 10, 2), d=2)
                    pieces.append(p0)
                    pieces.append(p1)
                    dst_holds.extend([2] * _timeline.LEGAL_STEP)
                    cursor += 20
                elif cap >= 2 and d_src == 3 and self.has_3to2:
                    pieces.append(self.forward_block_3to2(_extract_win(cursor, 3)))
                    dst_holds.extend([2] * _timeline.LEGAL_STEP)
                    cursor += 15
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
        block_priority_mult: list[float] | None = None,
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
            # Score every dilated block by its scene-cut-resistant 1x real-time motion speed in
            # latent space (subtracting per-step spatial median prevents 1-frame hard cuts from
            # stealing slow-mo slots from fast localized foreground objects) plus optional Pass-1
            # Block-28 smear/face probe priority multipliers.
            block_scores: list[float] = []
            cursor = 0
            for blk_i, d in enumerate(src_dils):
                span = 5 * max(1, d)
                if d <= 1:
                    block_scores.append(0.0)
                else:
                    seg = video[0, :, cursor : cursor + span].float()
                    if seg.shape[1] > d:
                        rt_map = (seg[:, d:] - seg[:, :-d]).pow(2).mean(dim=0).sqrt()
                        rt_flat = rt_map.flatten(1)
                        step_q95 = torch.quantile(rt_flat, 0.95, dim=1)
                        step_med = torch.quantile(rt_flat, 0.50, dim=1)
                        loc_steps = (step_q95 - 0.65 * step_med).clamp_min(0.0)
                        # Use 80th-percentile step (not single-step max) so a 1-frame hard scene
                        # cut cannot inflate block priority over sustained localized foreground motion.
                        loc_peak = float(torch.quantile(loc_steps, 0.80).item()) if loc_steps.numel() >= 3 else float(loc_steps.max().item())
                        sustained_q95 = float(torch.median(step_q95).item())
                        global_q95 = float(torch.quantile(rt_flat.flatten(), 0.95).item())
                        score = 0.55 * loc_peak + 0.30 * sustained_q95 + 0.15 * global_q95
                        # Preserve extreme Pass-1 4x flash/slash bursts (whose full-frame brightness
                        # spikes raise step_med) relative to moderate 2x blocks.
                        if d >= 4:
                            score *= 1.18
                        if block_priority_mult is not None and blk_i < len(block_priority_mult):
                            score *= max(0.5, float(block_priority_mult[blk_i]))
                    else:
                        score = 0.0
                    block_scores.append(score)
                cursor += span

            target_dils = list(src_dils)
            t_cur = t_src
            budget = max((n_base - 5) // _timeline.LEGAL_STEP * 5 + 2, int(t_budget))

            # Minimax optimal greedy step-down: minimize worst apparent Pass-3 speed `score[b] / d_new`.
            # Naturally compresses mild 2x->1x and halves moderate 4x->2x / 3x->2x (keeping 2x slow-mo
            # protection!) before touching extreme localized 2x bursts or peak 4x slashes.
            while t_cur > budget:
                best_choice = None
                for b, d_cur in enumerate(target_dils):
                    if d_cur <= 1:
                        continue
                    if d_cur == 4:
                        d_new, save_t = 2, 10
                    elif d_cur == 3:
                        if self.has_3to2:
                            d_new, save_t = 2, 5
                        else:
                            d_new, save_t = 1, 10
                    else:  # d_cur == 2
                        d_new, save_t = 1, 5
                    # Sublinear d_new**0.55 accounts for the neural approximation tax of touching
                    # a high-dilation block, preventing calm 2x blocks from halving peak 4x bursts.
                    new_risk = block_scores[b] / (float(d_new) ** 0.55)
                    cand_key = (new_risk, d_cur, save_t, b)
                    if best_choice is None or cand_key < best_choice[0]:
                        best_choice = (cand_key, b, d_new, save_t)
                if best_choice is None:
                    break
                _, b_sel, d_new, save_t = best_choice
                target_dils[b_sel] = d_new
                t_cur -= save_t

            # Zero-waste packing: if a -10t step overshot below budget, restore the highest-risk
            # compressed block(s) that fit cleanly inside the remaining budget.
            while t_cur + 5 <= budget:
                best_restore = None
                for b, (ds, dd) in enumerate(zip(src_dils, target_dils)):
                    if dd >= ds:
                        continue
                    if dd == 1 and ds >= 2:
                        if ds == 3 and not self.has_3to2:
                            d_up, cost_t = 3, 10
                        else:
                            d_up, cost_t = 2, 5
                    elif dd == 2 and ds == 3:
                        d_up, cost_t = 3, 5
                    elif dd == 2 and ds == 4:
                        d_up, cost_t = 4, 10
                    else:
                        continue
                    if t_cur + cost_t > budget:
                        continue
                    cur_risk = block_scores[b] / (float(dd) ** 0.55)
                    if best_restore is None or cur_risk > best_restore[0]:
                        best_restore = (cur_risk, b, d_up, cost_t)
                if best_restore is None:
                    break
                _, b_up, d_up, cost_t = best_restore
                target_dils[b_up] = d_up
                t_cur += cost_t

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
                elif d_src == 3 and d_dst == 2 and self.has_3to2:
                    pieces.append(self.forward_block_3to2(_extract_win(cursor, 3)))
                    dst_holds.extend([2] * _timeline.LEGAL_STEP)
                    cursor += 15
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
    has_3to2 = "in_proj_3to2.weight" in sd
    has_4to2 = "in_proj_4to2.weight" in sd
    has_fullres_dil = "enc0_dil.0.conv1.weight" in sd
    model = MiniMaxH3LatentDecimator(
        base_ch=base_ch,
        mid_ch=mid_ch,
        bot_ch=bot_ch,
        emb_dim=emb_dim,
        has_3to2=has_3to2,
        has_4to2=has_4to2,
        has_fullres_dil=has_fullres_dil,
    )
    model.load_state_dict(sd, strict=True)
    model.eval().to(device=device, dtype=dtype)
    for param in model.parameters():
        param.requires_grad_(False)

    _DECIMATOR_CACHE[key] = model
    while len(_DECIMATOR_CACHE) > _MAX_CACHED_DECIMATORS:
        _, evicted = _DECIMATOR_CACHE.popitem(last=False)
        evicted.to("cpu")
    logging.info(
        "[MiniMaxH3LatentDecimator] Loaded %s (%d/%d/%d ch, 3to2=%s, 4to2=%s, fullres_dil=%s, %.1f MB %s).",
        Path(resolved).name,
        base_ch,
        mid_ch,
        bot_ch,
        has_3to2,
        has_4to2,
        has_fullres_dil,
        sum(p.numel() for p in model.parameters()) * 2 / (1024 * 1024),
        dtype,
    )
    return model
