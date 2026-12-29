"""Clean-room 3D spatiotemporal token grouping, RoPE averaging, and padded-SDPA proportional attention.

All algorithms and code in this file are written clean-room for MiniMax H3 temporal upscaling
(MIT-compatible). Supports:
  - Phase-pure Temporal Hourglass (Mode A intra-5-token k1..k4 merge, Mode B cross-sub-block merge)
  - Frozen-Context Hourglass (asymmetric compression of read-only mask=0 tokens with seam protection)
  - 4-Regime 3D Anisotropic Hourglass (with automatic non-mod-64 fallback to pure temporal merging)
  - Temporal light_blocks (rotating 1-of-d time-slice K/V with 100% native Q and MLP)
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import logging
import math
from typing import Sequence

import torch
import torch.nn.functional as F

SDPA_PAD = 8


@dataclass
class TokenGroupPlan:
    """Partition of `[0 .. T*rows*cols - 1]` into buckets of `(num_groups, group_size)` index tensors."""

    buckets: list[torch.Tensor]
    native_count: int
    merged_count: int
    t_steps: int
    rows: int
    cols: int
    mode: str
    spatial_merged: bool = False
    frozen_compressed: int = 0

    def to(self, device: torch.device) -> "TokenGroupPlan":
        return TokenGroupPlan(
            buckets=[b.to(device=device) for b in self.buckets],
            native_count=self.native_count,
            merged_count=self.merged_count,
            t_steps=self.t_steps,
            rows=self.rows,
            cols=self.cols,
            mode=self.mode,
            spatial_merged=self.spatial_merged,
            frozen_compressed=self.frozen_compressed,
        )

    def merge_tokens(self, fine: torch.Tensor) -> torch.Tensor:
        """Average each group's native rows `[N, D]` -> `[M, D]`."""
        parts = []
        for g in self.buckets:
            if g.shape[0] == 0:
                continue
            if g.shape[1] == 1:
                parts.append(fine.index_select(0, g[:, 0]))
            else:
                acc = fine.index_select(0, g[:, 0]).clone()
                for col in range(1, g.shape[1]):
                    acc.add_(fine.index_select(0, g[:, col]))
                acc.div_(float(g.shape[1]))
                parts.append(acc)
        return torch.cat(parts, dim=0) if parts else fine.new_empty((0, fine.shape[-1]))

    def merge_positions(self, native_pos: torch.Tensor) -> torch.Tensor:
        """Average 3D RoPE coordinates `[N, 3]` -> `[M, 3]`."""
        parts = []
        for g in self.buckets:
            if g.shape[0] == 0:
                continue
            g_dev = g.to(device=native_pos.device)
            if g_dev.shape[1] == 1:
                parts.append(native_pos.index_select(0, g_dev[:, 0]))
            else:
                parts.append(native_pos[g_dev].mean(dim=1))
        return torch.cat(parts, dim=0) if parts else native_pos.new_empty((0, native_pos.shape[-1]))

    def merge_mask_rows(self, mask_rows: torch.Tensor) -> torch.Tensor:
        """Map mask-homogeneous groups onto `[M]` modulation row indices."""
        parts = []
        for g in self.buckets:
            if g.shape[0] == 0:
                continue
            parts.append(mask_rows.index_select(0, g[:, 0].to(device=mask_rows.device)))
        return torch.cat(parts, dim=0) if parts else mask_rows.new_empty((0,))

    def split_residual(self, fine: torch.Tensor, merged_in: torch.Tensor, merged_out: torch.Tensor) -> torch.Tensor:
        """Apply residual delta `fine[i] += (merged_out - merged_in)` to each group's native tokens."""
        delta = merged_out - merged_in
        lengths = [int(g.shape[0]) for g in self.buckets if g.shape[0] > 0]
        chunks = delta.split(lengths, dim=0)
        out = fine.clone()
        c_idx = 0
        for g in self.buckets:
            if g.shape[0] == 0:
                continue
            d = chunks[c_idx]
            c_idx += 1
            for col in range(g.shape[1]):
                out.index_add_(0, g[:, col], d)
        return out

    def rotating_kv_selection(self, block_index: int, prefix_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Build `(key_indices, log_sizes)` for rotating 1-of-P K/V decimation in `light_blocks`."""
        keys = [torch.arange(prefix_len, dtype=torch.long, device=device)]
        log_sizes = [torch.zeros(prefix_len, dtype=torch.float32, device=device)]
        for g in self.buckets:
            if g.shape[0] == 0:
                continue
            p = int(g.shape[1])
            chosen = g[:, int(block_index) % p].to(device=device) + int(prefix_len)
            keys.append(chosen)
            log_sizes.append(torch.full((g.shape[0],), math.log(float(p)), dtype=torch.float32, device=device))
        return torch.cat(keys, dim=0), torch.cat(log_sizes, dim=0)


def proportional_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_size: torch.Tensor,
) -> torch.Tensor:
    """Compute `softmax(QK^T / sqrt(d) + log_size) V` via 8-dim padded fused SDPA without an explicit 2D mask."""
    head_dim = int(q.shape[-1])
    scale = 1.0 / math.sqrt(float(head_dim))
    sqrt_d = math.sqrt(float(head_dim))

    q_pad = q.new_zeros((*q.shape[:-1], SDPA_PAD))
    q_pad[..., 0] = 1.0
    k_pad = k.new_zeros((*k.shape[:-1], SDPA_PAD))
    bias_col = (log_size.to(device=k.device, dtype=torch.float32) * sqrt_d).to(dtype=k.dtype)
    k_pad[..., 0] = bias_col.view(1, 1, -1)

    q_cat = torch.cat((q, q_pad), dim=-1)
    k_cat = torch.cat((k, k_pad), dim=-1)
    v_cat = F.pad(v, (0, SDPA_PAD))

    ctx = contextlib.nullcontext()
    if q.is_cuda:
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
            if int(q.shape[2]) * int(k.shape[2]) <= 4_000_000:
                backends.append(SDPBackend.MATH)
            ctx = sdpa_kernel(backends)
        except Exception:
            ctx = contextlib.nullcontext()
    with ctx:
        out = F.scaled_dot_product_attention(q_cat, k_cat, v_cat, scale=scale)
    return out[..., :head_dim]


def make_light_kv_attention_override(key_indices: torch.Tensor, log_sizes: torch.Tensor):
    """Build a ComfyUI `optimized_attention_override` that subsamples K/V keys and applies `log_sizes` bias."""
    def _override(func, q, k, v, heads, *args, **kwargs):
        skip_reshape = bool(kwargs.get("skip_reshape", False))
        skip_output_reshape = bool(kwargs.get("skip_output_reshape", False))
        if not skip_reshape:
            b, s_q, _ = q.shape
            dim_h = q.shape[-1] // heads
            q4 = q.view(b, s_q, heads, dim_h).transpose(1, 2)
            k4 = k.view(b, -1, heads, dim_h).transpose(1, 2)
            v4 = v.view(b, -1, heads, dim_h).transpose(1, 2)
        else:
            q4, k4, v4 = q, k, v
        if q4.shape[0] != 1 or int(k4.shape[2]) < int(key_indices.max().item()) + 1:
            return func(q, k, v, heads, *args, **kwargs)
        k_sel = k4.index_select(2, key_indices.to(device=k4.device))
        v_sel = v4.index_select(2, key_indices.to(device=v4.device))
        try:
            out = proportional_sdpa(q4, k_sel, v_sel, log_sizes)
        except RuntimeError:
            return func(q, k, v, heads, *args, **kwargs)
        if skip_output_reshape:
            return out
        return out.transpose(1, 2).reshape(out.shape[0], -1, heads * out.shape[-1])

    return _override


def _dilate_bool_2d(mask: torch.Tensor, pad: int) -> torch.Tensor:
    """Spatially dilate a `[T, R, C]` boolean mask by `pad` patch cells (for moving-limb disocclusion)."""
    p = int(max(0, pad))
    if p <= 0 or not bool(mask.any()):
        return mask
    k = 2 * p + 1
    return F.max_pool2d(mask.float().unsqueeze(1), kernel_size=k, stride=1, padding=p)[:, 0] > 0.5


def _topk_mask_per_frame(
    score: torch.Tensor | None,
    percent: float,
    min_score: float | None = None,
) -> torch.Tensor | None:
    """Select up to the top `percent` spatial cells per frame of `[T, R, C]`, optionally gated by `score > min_score`."""
    if score is None or percent <= 0.0:
        return None
    t_n, r_n, c_n = int(score.shape[0]), int(score.shape[1]), int(score.shape[2])
    rc = r_n * c_n
    k = max(0, min(rc, int(round(rc * float(percent) / 100.0))))
    out = torch.zeros((t_n, rc), dtype=torch.bool, device=score.device)
    if k <= 0:
        return out.view(t_n, r_n, c_n)
    flat = score.float().reshape(t_n, rc)
    if k >= rc:
        out = torch.ones((t_n, rc), dtype=torch.bool, device=score.device)
    else:
        idx = torch.topk(flat, k=k, dim=1).indices
        out.scatter_(1, idx, True)
    if min_score is not None:
        out &= flat > float(min_score)
    return out.view(t_n, r_n, c_n)


def _spatial_detail_score(fine: torch.Tensor, t_steps: int, rows: int, cols: int) -> torch.Tensor:
    """Estimate per-cell local spatial detail `[T, rows, cols]` directly from Block-3 hidden features."""
    feat = fine.detach().view(t_steps, rows, cols, -1)
    score = torch.zeros((t_steps, rows, cols), dtype=torch.float32, device=fine.device)
    for ti in range(t_steps):
        fr = feat[ti].float()
        if cols > 1:
            dx = (fr[:, 1:, :] - fr[:, :-1, :]).pow(2).mean(dim=-1).sqrt()
            score[ti, :, :-1] += dx
            score[ti, :, 1:] += dx
        if rows > 1:
            dy = (fr[1:, :, :] - fr[:-1, :, :]).pow(2).mean(dim=-1).sqrt()
            score[ti, :-1, :] += dy
            score[ti, 1:, :] += dy
    return score


def _spatial_quad_min_cosine(fine_hidden: torch.Tensor, t_steps: int, rows: int, cols: int) -> torch.Tensor:
    """Compute per-2x2-quad minimum cosine similarity to quad mean `[T, R//2, C//2]` in streamed per-frame chunks."""
    r2, c2 = rows // 2, cols // 2
    out = torch.empty((t_steps, r2, c2), dtype=torch.float32, device=fine_hidden.device)
    h_grid = fine_hidden.detach().view(t_steps, rows, cols, -1)
    for ti in range(t_steps):
        fr = h_grid[ti].float().view(r2, 2, c2, 2, -1)
        u = F.normalize(fr, dim=-1, eps=1e-6)
        mean_dir = F.normalize(u.mean(dim=(1, 3), keepdim=True), dim=-1, eps=1e-6)
        out[ti] = (u * mean_dir).sum(dim=-1).amin(dim=(1, 3))
    return out


def _identify_frozen_tokens(
    mask_rows: torch.Tensor | None,
    t_steps: int,
    rows: int,
    cols: int,
    seam_protect_frames: int = 2,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return `(frozen_mask[T,R,C], compressible_frozen[T,R,C])` from H3's per-token modulation row tensor."""
    if mask_rows is None or not torch.is_tensor(mask_rows):
        return None, None
    mr = mask_rows.reshape(t_steps, rows, cols)
    uniq = mr.unique()
    if uniq.numel() <= 1:
        return None, None
    # In H3, `rows_t = clamp(1 - m * sigma_v, max=t_pin_v)` sorted ascending -> largest row id is m==0 (frozen).
    frozen_row = int(uniq.max().item())
    frozen = mr == frozen_row
    active = ~frozen
    if not bool(frozen.any()) or not bool(active.any()):
        return frozen, torch.zeros_like(frozen)
    # Protect `seam_protect_frames` frozen frames directly touching any active frame along time.
    active_t = active.any(dim=(1, 2))
    protected_t = active_t.clone()
    sp = int(max(0, seam_protect_frames))
    for shift in range(1, sp + 1):
        if shift < t_steps:
            protected_t[shift:] |= active_t[:-shift]
            protected_t[:-shift] |= active_t[shift:]
    # Frame-level frozen blocks outside the seam halo are safe to compress; per-cell static M=0 inside active
    # frames (3D spatiotemporal mask) is also safe to compress where spatially away from active cells.
    frame_frozen = frozen.all(dim=(1, 2))
    compressible_frame_frozen = (frame_frozen & (~protected_t)).view(t_steps, 1, 1).expand(t_steps, rows, cols)
    # For per-cell frozen pixels inside partially active frames, keep a 1-cell border around active pixels native.
    active_halo = _dilate_bool_2d(active, pad=1)
    compressible_cell_frozen = frozen & (~frame_frozen.view(t_steps, 1, 1)) & (~active_halo)
    compressible = compressible_frame_frozen | compressible_cell_frozen
    return frozen, compressible


def _finalize_buckets(group_lists: dict[int, list[torch.Tensor]], assigned: torch.Tensor, device: torch.device) -> list[torch.Tensor]:
    """Add all unassigned native tokens as `(K, 1)` and return sorted buckets."""
    unassigned = (~assigned.reshape(-1)).nonzero(as_tuple=False)
    buckets: list[torch.Tensor] = []
    if unassigned.numel() > 0:
        buckets.append(unassigned.to(dtype=torch.long, device=device))
    for size in sorted(group_lists.keys()):
        items = group_lists[size]
        if not items:
            continue
        cat = torch.cat(items, dim=0).to(dtype=torch.long, device=device)
        if cat.shape[0] > 0:
            buckets.append(cat)
    return buckets


def _append_homogeneous_groups(
    group_lists: dict[int, list[torch.Tensor]],
    assigned: torch.Tensor,
    cand_indices: torch.Tensor,
    mask_rows_flat: torch.Tensor | None,
) -> int:
    """Commit candidate groups `(G, P)` whose tokens are all unassigned and share identical `mask_row`."""
    if cand_indices.numel() == 0:
        return 0
    p = int(cand_indices.shape[1])
    if p <= 1:
        return 0
    flat_assigned = assigned.reshape(-1)
    valid = ~flat_assigned[cand_indices].any(dim=1)
    if mask_rows_flat is not None:
        mr = mask_rows_flat[cand_indices]
        valid &= (mr == mr[:, :1]).all(dim=1)
    kept = cand_indices[valid]
    if kept.shape[0] == 0:
        return 0
    flat_assigned[kept.reshape(-1)] = True
    group_lists.setdefault(p, []).append(kept)
    return int(kept.shape[0])


def _spatial_cell_indices(t_idx: int, r_idx: torch.Tensor, c_idx: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Return `(G, 4)` native indices for 2x2 spatial cells `(2*r, 2*c)` at frame `t_idx`."""
    base = int(t_idx) * rows * cols
    r0 = 2 * r_idx
    c0 = 2 * c_idx
    i00 = base + r0 * cols + c0
    i01 = i00 + 1
    i10 = i00 + cols
    i11 = i10 + 1
    return torch.stack((i00, i01, i10, i11), dim=1)


def build_spatiotemporal_plan(
    *,
    t_steps: int,
    rows: int,
    cols: int,
    mode: str,
    token_dilations: Sequence[int],
    token_pan: Sequence[bool],
    global_t_indices: Sequence[int],
    device: torch.device,
    diff_map: torch.Tensor | None = None,
    face_map: torch.Tensor | None = None,
    smear_map: torch.Tensor | None = None,
    fine_hidden: torch.Tensor | None = None,
    mask_rows: torch.Tensor | None = None,
    motion_keep_percent: float = 25.0,
    face_keep_percent: float = 15.0,
    smear_keep_percent: float = 10.0,
    disocclusion_pad: int = 2,
    compress_frozen_context: bool = True,
    frozen_only: bool = False,
    seam_protect_frames: int = 2,
) -> TokenGroupPlan:
    """Construct a complete, exact partition of `[0 .. T*rows*cols - 1]` for the selected Hourglass mode."""
    t_n, r_n, c_n = int(t_steps), int(rows), int(cols)
    rc = r_n * c_n
    total = t_n * rc
    assigned = torch.zeros((t_n, r_n, c_n), dtype=torch.bool, device=device)
    group_lists: dict[int, list[torch.Tensor]] = {}
    mask_rows_flat = mask_rows.to(device=device).reshape(-1) if (mask_rows is not None and torch.is_tensor(mask_rows)) else None

    frozen_mask, compressible_frozen = (
        _identify_frozen_tokens(mask_rows_flat, t_n, r_n, c_n, seam_protect_frames=seam_protect_frames)
        if compress_frozen_context
        else (None, None)
    )

    # Build per-cell protection mask `keep_native[T, R, C]` for active (non-frozen) tokens.
    keep_native = torch.zeros((t_n, r_n, c_n), dtype=torch.bool, device=device)
    if diff_map is not None:
        m_mask = _topk_mask_per_frame(diff_map.to(device=device), motion_keep_percent)
        if m_mask is not None:
            keep_native |= _dilate_bool_2d(m_mask, disocclusion_pad)
    if face_map is not None:
        f_mask = _topk_mask_per_frame(face_map.to(device=device), face_keep_percent, min_score=0.0)
        if f_mask is not None:
            keep_native |= _dilate_bool_2d(f_mask, 1)
    if smear_map is not None:
        s_mask = _topk_mask_per_frame(smear_map.to(device=device), smear_keep_percent, min_score=0.0)
        if s_mask is not None:
            keep_native |= _dilate_bool_2d(s_mask, 1)

    pan_t = torch.tensor([bool(p) for p in token_pan], dtype=torch.bool, device=device)
    dil_t = [max(1, int(d)) for d in token_dilations]
    glob_t = [int(g) for g in global_t_indices]

    can_spatial = (r_n >= 2 and c_n >= 2 and (r_n % 2 == 0) and (c_n % 2 == 0))
    spatial_used = False
    frozen_groups_added = 0

    # 1. Frozen-Context Hourglass: aggressively compress read-only `mask == 0` tokens away from burst seams.
    if compress_frozen_context and compressible_frozen is not None and bool(compressible_frozen.any()):
        # First try phase-pure temporal pairs/quads + optional 2x2 spatial on frozen cells.
        if can_spatial:
            # Pair consecutive homogeneous frozen frames of the same phase class (k0 stays with k0, k1..k4 with k1..k4).
            t = 0
            while t < t_n:
                if t + 1 < t_n and (glob_t[t] % 5 != 0) and (glob_t[t + 1] % 5 != 0) and (glob_t[t + 1] == glob_t[t] + 1):
                    # 2x2x2 frozen cell -> 8 native tokens into 1 super-token!
                    f_pair = compressible_frozen[t] & compressible_frozen[t + 1]
                    f_2x2 = f_pair.view(r_n // 2, 2, c_n // 2, 2).all(dim=(1, 3))
                    if bool(f_2x2.any()):
                        rr, cc = f_2x2.nonzero(as_tuple=True)
                        g0 = _spatial_cell_indices(t, rr, cc, r_n, c_n)
                        g1 = _spatial_cell_indices(t + 1, rr, cc, r_n, c_n)
                        added = _append_homogeneous_groups(group_lists, assigned, torch.cat((g0, g1), dim=1), mask_rows_flat)
                        if added > 0:
                            frozen_groups_added += added
                            spatial_used = True
                    t += 2
                else:
                    t += 1
            # Remaining single-frame frozen 2x2 spatial cells (including distant k0 anchors).
            for t in range(t_n):
                rem_f = compressible_frozen[t] & (~assigned[t])
                f_2x2 = rem_f.view(r_n // 2, 2, c_n // 2, 2).all(dim=(1, 3))
                if bool(f_2x2.any()):
                    rr, cc = f_2x2.nonzero(as_tuple=True)
                    g = _spatial_cell_indices(t, rr, cc, r_n, c_n)
                    added = _append_homogeneous_groups(group_lists, assigned, g, mask_rows_flat)
                    if added > 0:
                        frozen_groups_added += added
                        spatial_used = True
        # Non-mod-64 fallback (or leftover frozen cells): greedy phase-pure runs of 2..4 frozen k1..k4 tokens.
        t = 0
        while t < t_n:
            if glob_t[t] % 5 != 0 and bool((compressible_frozen[t] & (~assigned[t])).any()):
                run = [t]
                while (
                    len(run) < 4
                    and (run[-1] + 1) < t_n
                    and (glob_t[run[-1] + 1] % 5 != 0)
                    and (glob_t[run[-1] + 1] == glob_t[run[-1]] + 1)
                    and bool((compressible_frozen[run[-1] + 1] & (~assigned[run[-1] + 1])).any())
                ):
                    run.append(run[-1] + 1)
                if len(run) >= 2:
                    ok = compressible_frozen[run].all(dim=0) & (~assigned[run].any(dim=0))
                    if bool(ok.any()):
                        cells = ok.reshape(-1).nonzero(as_tuple=False).squeeze(1)
                        cand = torch.stack([cells + ti * rc for ti in run], dim=1)
                        frozen_groups_added += _append_homogeneous_groups(group_lists, assigned, cand, mask_rows_flat)
                    t = run[-1] + 1
                    continue
            t += 1

    if frozen_only or mode == "off":
        buckets = _finalize_buckets(group_lists, assigned, device)
        merged_count = sum(int(b.shape[0]) for b in buckets)
        return TokenGroupPlan(
            buckets=buckets,
            native_count=total,
            merged_count=merged_count,
            t_steps=t_n,
            rows=r_n,
            cols=c_n,
            mode="frozen_only" if frozen_only else mode,
            spatial_merged=spatial_used,
            frozen_compressed=frozen_groups_added,
        )

    # 2. Active-token temporal & 3D anisotropic merging.
    if mode == "temporal_cross_block":
        # Mode B: merge matching phase offsets (b0.k_m .. b_{d-1}.k_m) across consecutive dilated sub-blocks.
        t = 0
        while t < t_n:
            d = dil_t[t]
            if d >= 2 and (glob_t[t] % 5 == 0):
                span = 5 * d
                if t + span <= t_n and all(dil_t[t + k] == d and not bool(pan_t[t + k]) for k in range(span)):
                    contiguous = all(glob_t[t + k] == glob_t[t] + k for k in range(span))
                    if contiguous:
                        for phase in range(5):
                            ts = [t + 5 * b + phase for b in range(d)]
                            prot = keep_native[ts].any(dim=0) | assigned[ts].any(dim=0)
                            ok = ~prot
                            if bool(ok.any()):
                                cells = ok.reshape(-1).nonzero(as_tuple=False).squeeze(1)
                                cand = torch.stack([cells + ti * rc for ti in ts], dim=1)
                                _append_homogeneous_groups(group_lists, assigned, cand, mask_rows_flat)
                        t += span
                        continue
            t += 1

    elif mode == "anisotropic_3d":
        # 4-Regime 3D Anisotropic Hourglass:
        #   Regime 1: moving foreground + face/smear -> 1x1x1 (native space + native time)
        #   Regime 2: static detailed/edges -> d x 1 x 1 (native space + phase-pure temporal merge)
        #   Regime 3: fast motion-blurred background (non-face, low detail) -> 1 x 2 x 2 (if % 64)
        #   Regime 4: static smooth bokeh background (non-face, low detail) -> d x 2 x 2 (if % 64)
        detail_mask = None
        if fine_hidden is not None:
            d_score = _spatial_detail_score(fine_hidden, t_n, r_n, c_n)
            detail_mask = _topk_mask_per_frame(d_score, 35.0)
        else:
            detail_mask = torch.zeros((t_n, r_n, c_n), dtype=torch.bool, device=device)

        face_or_smear = torch.zeros((t_n, r_n, c_n), dtype=torch.bool, device=device)
        if face_map is not None:
            fm = _topk_mask_per_frame(face_map.to(device=device), face_keep_percent, min_score=0.0)
            if fm is not None:
                face_or_smear |= _dilate_bool_2d(fm, 1)
        if smear_map is not None:
            sm = _topk_mask_per_frame(smear_map.to(device=device), smear_keep_percent, min_score=0.0)
            if sm is not None:
                face_or_smear |= _dilate_bool_2d(sm, 1)

        # Pass A: Regime 4 (static smooth bokeh -> d x 2 x 2) and Regime 2 (static detailed -> d x 1 x 1) on k1..k4.
        t = 0
        while t < t_n:
            if (glob_t[t] % 5 == 1) and (t + 3 < t_n) and all(glob_t[t + k] == glob_t[t] + k for k in range(4)):
                d_min = min(dil_t[t + k] for k in range(4))
                no_pan = not bool(pan_t[t:t + 4].any())
                if d_min >= 2 and no_pan:
                    step_groups = [[t, t + 1, t + 2, t + 3]] if d_min >= 3 else [[t, t + 1], [t + 2, t + 3]]
                    for ts in step_groups:
                        static_ok = (~keep_native[ts].any(dim=0)) & (~assigned[ts].any(dim=0))
                        if can_spatial:
                            smooth_ok = static_ok & (~detail_mask[ts].any(dim=0)) & (~face_or_smear[ts].any(dim=0))
                            s_2x2 = smooth_ok.view(r_n // 2, 2, c_n // 2, 2).all(dim=(1, 3))
                            if bool(s_2x2.any()):
                                rr, cc = s_2x2.nonzero(as_tuple=True)
                                cand = torch.cat([_spatial_cell_indices(ti, rr, cc, r_n, c_n) for ti in ts], dim=1)
                                if _append_homogeneous_groups(group_lists, assigned, cand, mask_rows_flat) > 0:
                                    spatial_used = True
                        # Remaining static detailed cells stay native in space and merge temporally (Regime 2).
                        rem_static = static_ok & (~assigned[ts].any(dim=0))
                        if bool(rem_static.any()):
                            cells = rem_static.reshape(-1).nonzero(as_tuple=False).squeeze(1)
                            cand = torch.stack([cells + ti * rc for ti in ts], dim=1)
                            _append_homogeneous_groups(group_lists, assigned, cand, mask_rows_flat)
                    t += 4
                    continue
            t += 1

        # Pass B: Regime 3 (low-detail non-face background on pan frames or 1x frames -> 1 x 2 x 2 if % 64).
        if can_spatial:
            for t in range(t_n):
                bg_ok = (~face_or_smear[t]) & (~detail_mask[t]) & (~assigned[t])
                if not bool(pan_t[t]):
                    bg_ok &= ~keep_native[t]
                b_2x2 = bg_ok.view(r_n // 2, 2, c_n // 2, 2).all(dim=(1, 3))
                if bool(b_2x2.any()):
                    rr, cc = b_2x2.nonzero(as_tuple=True)
                    cand = _spatial_cell_indices(t, rr, cc, r_n, c_n)
                    if _append_homogeneous_groups(group_lists, assigned, cand, mask_rows_flat) > 0:
                        spatial_used = True

    elif mode in ("sim_spatial_3d", "sim_spatial_3d_strong"):
        # Cosine-similarity-gated 2x2 spatial merging + phase-pure temporal merge:
        # Merges smooth homogeneous 2x2 quads (bokeh, shadow, flat cel fill, sky) even on moving cameras
        # while keeping faces, smear cells, and top-35% high-edge cells 100% native 1:1.
        # Because Pass-3 Block-4 features contain sigma=0.64 Gaussian noise, use an adaptive
        # frame-relative cosine quantile capped by a clean-feature ceiling (0.95 / 0.92) and floor.
        sim_ceil = 0.92 if mode == "sim_spatial_3d_strong" else 0.95
        sim_floor = 0.45 if mode == "sim_spatial_3d_strong" else 0.55
        sim_q = 0.55 if mode == "sim_spatial_3d_strong" else 0.72
        face_or_smear = torch.zeros((t_n, r_n, c_n), dtype=torch.bool, device=device)
        if face_map is not None:
            fm = _topk_mask_per_frame(face_map.to(device=device), face_keep_percent, min_score=0.0)
            if fm is not None:
                face_or_smear |= _dilate_bool_2d(fm, 1)
        if smear_map is not None:
            sm = _topk_mask_per_frame(smear_map.to(device=device), smear_keep_percent, min_score=0.0)
            if sm is not None:
                face_or_smear |= _dilate_bool_2d(sm, 1)

        if can_spatial and fine_hidden is not None:
            d_score = _spatial_detail_score(fine_hidden, t_n, r_n, c_n)
            detail_mask = _topk_mask_per_frame(d_score, 35.0)
            quad_cos = _spatial_quad_min_cosine(fine_hidden, t_n, r_n, c_n)
            q_flat = quad_cos.reshape(-1)
            if q_flat.numel() > 0:
                p50 = float(torch.quantile(q_flat, 0.50).item())
                p75 = float(torch.quantile(q_flat, 0.75).item())
                p90 = float(torch.quantile(q_flat, 0.90).item())
                logging.info(
                    "[MiniMaxH3TemporalHourglass] %s quad_cos stats: p50=%.3f p75=%.3f p90=%.3f (q=%.2f floor=%.2f ceil=%.2f)",
                    mode, p50, p75, p90, sim_q, sim_floor, sim_ceil,
                )
            for t in range(t_n):
                ok_cell = (~face_or_smear[t]) & (~detail_mask[t]) & (~assigned[t])
                cand_quad = ok_cell.view(r_n // 2, 2, c_n // 2, 2).all(dim=(1, 3))
                if bool(cand_quad.any()):
                    frame_q = float(torch.quantile(quad_cos[t].reshape(-1), sim_q).item())
                    eff_thresh = min(sim_ceil, max(sim_floor, frame_q))
                    ok_quad = cand_quad & (quad_cos[t] >= eff_thresh)
                else:
                    ok_quad = cand_quad
                if bool(ok_quad.any()):
                    rr, cc = ok_quad.nonzero(as_tuple=True)
                    cand = _spatial_cell_indices(t, rr, cc, r_n, c_n)
                    if _append_homogeneous_groups(group_lists, assigned, cand, mask_rows_flat) > 0:
                        spatial_used = True

        # Also run phase-pure temporal merge on remaining static dilated k1..k4 cells.
        t = 0
        while t < t_n:
            if (glob_t[t] % 5 == 1) and (t + 3 < t_n) and all(glob_t[t + k] == glob_t[t] + k for k in range(4)):
                d_min = min(dil_t[t + k] for k in range(4))
                no_pan = not bool(pan_t[t:t + 4].any())
                if d_min >= 2 and no_pan:
                    step_groups = [[t, t + 1, t + 2, t + 3]] if d_min >= 3 else [[t, t + 1], [t + 2, t + 3]]
                    for ts in step_groups:
                        ok = (~keep_native[ts].any(dim=0)) & (~assigned[ts].any(dim=0))
                        if bool(ok.any()):
                            cells = ok.reshape(-1).nonzero(as_tuple=False).squeeze(1)
                            cand = torch.stack([cells + ti * rc for ti in ts], dim=1)
                            _append_homogeneous_groups(group_lists, assigned, cand, mask_rows_flat)
                    t += 4
                    continue
            t += 1

    else:
        # Default Mode A (`temporal_phase_pure` and `temporal_light_kv`):
        # Strictly intra-5-token-group phase-pure temporal grouping: k0 stays pure, k1..k4 merge on static dilated cells.
        t = 0
        while t < t_n:
            if (glob_t[t] % 5 == 1) and (t + 3 < t_n) and all(glob_t[t + k] == glob_t[t] + k for k in range(4)):
                d_min = min(dil_t[t + k] for k in range(4))
                no_pan = not bool(pan_t[t:t + 4].any())
                if d_min >= 2 and no_pan:
                    step_groups = [[t, t + 1, t + 2, t + 3]] if d_min >= 3 else [[t, t + 1], [t + 2, t + 3]]
                    for ts in step_groups:
                        ok = (~keep_native[ts].any(dim=0)) & (~assigned[ts].any(dim=0))
                        if bool(ok.any()):
                            cells = ok.reshape(-1).nonzero(as_tuple=False).squeeze(1)
                            cand = torch.stack([cells + ti * rc for ti in ts], dim=1)
                            _append_homogeneous_groups(group_lists, assigned, cand, mask_rows_flat)
                    t += 4
                    continue
            t += 1

    buckets = _finalize_buckets(group_lists, assigned, device)
    merged_count = sum(int(b.shape[0]) for b in buckets)
    return TokenGroupPlan(
        buckets=buckets,
        native_count=total,
        merged_count=merged_count,
        t_steps=t_n,
        rows=r_n,
        cols=c_n,
        mode=mode,
        spatial_merged=spatial_used,
        frozen_compressed=frozen_groups_added,
    )
