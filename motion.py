"""Latent-space motion scoring, adaptive 1x/2x/3x/4x dilation planning, and block initialization."""
import json
import os
from pathlib import Path

import torch
from comfy import model_management
from comfy.nested_tensor import NestedTensor

from . import timeline as _timeline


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
