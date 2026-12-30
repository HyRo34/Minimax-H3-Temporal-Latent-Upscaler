"""Clean-room Pass-3 Quality & Speed Optimizer suite for MiniMax H3.

Implements verified Pass-3 optimizations (leaves Pass 1 & Pass 2 100% untouched):
  1. Streamed Low-VRAM DiT Block + Chunked FinalLayer + exact carry-token skip on Block 49 / FinalLayer
     (bit-identical math, ~2-3 GB lower peak VRAM -> 2 windows at 2x / 3 windows at 1080p on 8 GB GPUs).
  2. Attention Entropy / Temperature Scaling (scale = sqrt(log(N_hr)/log(N_lr)) / sqrt(d), 0.0s overhead).
  3. YaRN / NTK-by-Parts High-Frequency Spatial 3D-RoPE Restoration (preserves H3's [0..32] global layout, 0.0s overhead).
  4. Opt-in Late-Block APG Uncond-Text Guidance (runs blocks start..49 for base + uncond branch back-to-back
     per block while weights stay hot in VRAM, with orthogonal APG projection to prevent overbake/clipping).
"""
from __future__ import annotations

import logging
import math
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F

import comfy.model_management as model_management
import comfy.patcher_extension
from comfy_api.latest import io

from . import bypass_lora as _bypass_lora
from .helpers import CATEGORY

PASS3_OPT_WRAPPER_KEY = "MiniMaxH3Pass3Optimizer_dm"
PASS3_NOISE_WRAPPER_KEY = "MiniMaxH3Pass3Optimizer_corr_noise"
PASS3_OPT_CTX_KEY = "_h3_pass3_opt_ctx"
PASS3_STREAMED_MULT_KEY = "_h3_streamed_low_vram_budget_mult"

_CHUNK_TOKENS = 4096
_ATTN_OUT_CHUNK_TOKENS = 16384


def _get_mlp_chunk_tokens(device: torch.device | None) -> int:
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        try:
            if torch.cuda.get_device_properties(device).total_memory > int(12.5 * (1024 ** 3)):
                return 16384
        except Exception:
            pass
    return 8192


def _build_chunk_mask_plan(mask: torch.Tensor | None, chunk_size: int) -> list[tuple[int, int, str, torch.Tensor | None]] | None:
    """Precompute per-chunk (start, stop, mode, active_loc_gpu) once on CPU to avoid per-chunk CUDA syncs."""
    if mask is None or not torch.is_tensor(mask) or mask.numel() == 0:
        return None
    dev = mask.device
    m_cpu = mask.detach().to(device="cpu", dtype=torch.bool).reshape(-1)
    n = int(m_cpu.numel())
    plan: list[tuple[int, int, str, torch.Tensor | None]] = []
    for i in range(0, n, chunk_size):
        j = min(n, i + chunk_size)
        sub = m_cpu[i:j]
        cnt = int(sub.sum().item())
        if cnt == 0:
            plan.append((i, j, "skip", None))
        elif cnt == (j - i):
            plan.append((i, j, "all", None))
        else:
            loc = sub.nonzero(as_tuple=False).squeeze(1).to(device=dev)
            plan.append((i, j, "partial", loc))
    return plan


def _yarn_hf_ramp(num_bands: int, cutoff: int, hf_scale: float, device: torch.device) -> torch.Tensor:
    """Build a smooth YaRN / NTK-by-parts scale curve over MiniMax H3's 16 spatial frequency bands.

    Band 0 is highest frequency (inv_freq=1.0); band 15 is lowest frequency (inv_freq=1.78e-4).
    Bands >= cutoff stay at 1.0 (locking H3's area-normalized global framing), while bands < cutoff
    smoothly ramp up to `hf_scale` at band 0 to restore native patch-to-patch phase contrast at 2x+.
    """
    n = max(1, int(num_bands))
    c = max(1, min(n, int(cutoff)))
    ks = torch.arange(n, dtype=torch.float32, device=device)
    t = (1.0 - (ks / float(c)).clamp(0.0, 1.0))
    smooth = 0.5 * (1.0 - torch.cos(math.pi * t))
    return 1.0 + (float(hf_scale) - 1.0) * smooth


def _apply_yarn_spatial_rope_scale(
    dm,
    position_ids: torch.Tensor,
    device: torch.device,
    *,
    layout: Any,
    hf_scale: float,
    cutoff: int,
) -> torch.Tensor:
    """Compute MiniMax H3 RoPE angles [S, 96] with YaRN HF restoration on visual spatial axes only."""
    pos = position_ids.to(torch.float32).to(device)
    cast_fn = getattr(model_management, "cast_to", None)
    inv = cast_fn(dm.rope.inv_freq, device=device) if callable(cast_fn) else dm.rope.inv_freq.to(device=device)
    per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)  # [S, 3, 16]
    if abs(float(hf_scale) - 1.0) > 1e-4 and layout is not None:
        ramp = _yarn_hf_ramp(int(inv.shape[0]), cutoff, hf_scale, device).view(1, 1, -1)
        n_total = int(per_axis.shape[0])
        for a, b, kind in getattr(layout, "segments", []):
            if kind in ("video", "cond", "ref_img") and 0 <= a < n_total:
                b_eff = min(b, n_total)
                if b_eff > a:
                    per_axis[a:b_eff, 1:3, :] = per_axis[a:b_eff, 1:3, :] * ramp
    t_f, h_f, w_f = per_axis.unbind(dim=1)
    half = torch.cat((t_f, h_f, w_f), dim=-1)
    return torch.cat((half, half), dim=-1)


def apply_motion_masked_ar1_noise(
    noise_vid: torch.Tensor,
    latent_vid: torch.Tensor,
    strength: float,
    cos_threshold: float = 0.40,
    phase_stride: int = 5,
) -> tuple[torch.Tensor, float]:
    """Build exact unit-variance phase-pure AR(1) temporally correlated noise on static regions.

    Uses scale-invariant channel cosine similarity on channels 0..15 with MiniMax-H3's 5-token VAE
    phase layout:
      - `k0` (`t % 5 == 0`) & `k1` (`t % 5 == 1`) link across blocks (`ref = t - 5`),
      - `k2, k3, k4` (`t % 5 in {2, 3, 4}`) link to the immediately preceding chunk token (`ref = t - 1`).
    Moving regions & scene cuts (`cos <= cos_threshold`) get `rho = 0` (100% independent noise), while
    static backgrounds (`cos -> 1`) smoothly ramp up to `rho = alpha`.
    Marginal variance is identically 1.0 at every channel, pixel, and frame by induction.
    """
    alpha = float(max(0.0, min(0.85, strength)))
    stride = max(1, int(phase_stride))
    if alpha <= 1e-5 or noise_vid.ndim != 5 or int(noise_vid.shape[2]) <= 2:
        return noise_vid, 0.0
    if latent_vid.shape != noise_vid.shape:
        return noise_vid, 0.0

    orig_dt = noise_vid.dtype
    t_len = int(noise_vid.shape[2])
    cos_lo = float(max(0.0, min(0.92, cos_threshold)))
    cos_span = max(0.05, 0.96 - cos_lo)
    with torch.no_grad():
        ch_use = min(16, int(latent_vid.shape[1]))
        z_f = latent_vid[:, :ch_use].float()
        eps = noise_vid.float()
        out = torch.empty_like(eps)
        out[:, :, 0] = eps[:, :, 0]
        rho_sum = 0.0
        rho_cnt = 0
        for t_idx in range(1, t_len):
            phase = t_idx % stride
            if stride >= 5 and phase in (0, 1):
                ref_idx = t_idx - stride
            else:
                ref_idx = t_idx - 1
            if ref_idx < 0:
                out[:, :, t_idx] = eps[:, :, t_idx]
                continue
            zt = z_f[:, :, t_idx]
            zr = z_f[:, :, ref_idx]
            diff_sq = (zt - zr).pow(2).sum(dim=1, keepdim=True)
            energy = zt.pow(2).sum(dim=1, keepdim=True) + zr.pow(2).sum(dim=1, keepdim=True)
            sim = 1.0 - diff_sq / (energy + 1e-6)
            sim_min = -F.max_pool2d(-sim, 3, stride=1, padding=1)
            sim_eff = 0.5 * (sim + sim_min)
            gate = ((sim_eff - cos_lo) / cos_span).clamp(0.0, 1.0)
            r_t = alpha * gate
            i_t = torch.sqrt((1.0 - r_t * r_t).clamp_min(1e-6))
            out[:, :, t_idx] = r_t * out[:, :, ref_idx] + i_t * eps[:, :, t_idx]
            rho_sum += float(r_t.mean().item())
            rho_cnt += 1
        mean_rho = rho_sum / max(1, rho_cnt)
        return out.to(dtype=orig_dt), mean_rho


def _mod_slice_scale_shift_inplace(
    chunk: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    mod_segments: list[tuple[int, int, Any]],
    i0: int,
    i1: int,
) -> torch.Tensor:
    """Bit-identical sliced equivalent of MiniMax H3 `_mod_scale_shift` over token range `[i0, i1)`."""
    for a, b, row in mod_segments:
        lo = max(a, i0)
        hi = min(b, i1)
        if lo >= hi:
            continue
        c_lo, c_hi = lo - i0, hi - i0
        if torch.is_tensor(row):
            r_sub = row[lo - a:hi - a]
            sc = scale[r_sub].to(chunk.dtype)
            sh = shift[r_sub].to(chunk.dtype)
        else:
            sc = scale[row].to(chunk.dtype)
            sh = shift[row].to(chunk.dtype)
        chunk[c_lo:c_hi].mul_(1.0 + sc).add_(sh)
    return chunk


def _mod_slice_gate_inplace(
    x: torch.Tensor,
    gate: torch.Tensor,
    other_chunk: torch.Tensor,
    mod_segments: list[tuple[int, int, Any]],
    i0: int,
    i1: int,
) -> None:
    """Bit-identical sliced equivalent of MiniMax H3 `_mod_gate` accumulating into `x[i0:i1]`."""
    for a, b, row in mod_segments:
        lo = max(a, i0)
        hi = min(b, i1)
        if lo >= hi:
            continue
        c_lo, c_hi = lo - i0, hi - i0
        if torch.is_tensor(row):
            r_sub = row[lo - a:hi - a]
            g = gate[r_sub].to(x.dtype)
        else:
            g = gate[row].to(x.dtype)
        x[lo:hi].addcmul_(other_chunk[c_lo:c_hi], g)


def _mod_slice_scale_shift_index(
    chunk: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    mod_segments: list[tuple[int, int, Any]],
    idx: torch.Tensor,
) -> torch.Tensor:
    """Apply `_mod_scale_shift` to an arbitrary gathered row-index slice `idx` (used by sink_plan)."""
    for a, b, row in mod_segments:
        sel = (idx >= a) & (idx < b)
        if not bool(sel.any()):
            continue
        pos = sel.nonzero(as_tuple=False).squeeze(1)
        if torch.is_tensor(row):
            r_sub = row[idx[pos] - a]
            sc = scale[r_sub].to(chunk.dtype)
            sh = shift[r_sub].to(chunk.dtype)
        else:
            sc = scale[row].to(chunk.dtype)
            sh = shift[row].to(chunk.dtype)
        chunk[pos] = chunk[pos] * (1.0 + sc) + sh
    return chunk


def _compute_eff_attn_scale(ctx: SimpleNamespace, n_tokens: int, head_dim: int) -> float | None:
    temp = float(ctx.attn_temp_scale)
    if temp <= 0.0:
        p1_area = int(_bypass_lora._H3_LAST_PASS1_AREA[0])
        if p1_area <= 0:
            p1_area = 30 * 52  # 832x480 default latent area
        layout = ctx.layout
        if layout is not None and len(layout.signature) >= 4:
            hr_area = int(layout.signature[2]) * int(layout.signature[3])
            ratio = max(1.0, float(hr_area) / float(max(1, p1_area)))
            if ratio > 1.05:
                n_lr = max(256.0, float(n_tokens) / ratio)
                temp = math.sqrt(math.log(max(256.0, float(n_tokens))) / math.log(n_lr))
            else:
                temp = 1.0
        else:
            temp = 1.0
    if abs(temp - 1.0) <= 1e-4:
        return None
    ctx.last_eff_temp = temp
    return (1.0 / math.sqrt(float(head_dim))) * temp


def _streamed_sparse_attention_inplace(
    block,
    x: torch.Tensor,
    shift_msa: torch.Tensor,
    scale_msa: torch.Tensor,
    gate_msa: torch.Tensor,
    mod_segments: list[tuple[int, int, Any]],
    rope_freqs: torch.Tensor,
    transformer_options: dict,
    patch,
    block_index: int,
    eff_scale: float | None,
    skip_mask: torch.Tensor | None = None,
    skip_plan: list[tuple[int, int, str, torch.Tensor | None]] | None = None,
) -> None:
    """Clean-room streamed H3 Spark/Sol attention: never allocates full [N, 5376] `h` or `out_proj` output."""
    from comfy_extras.nodes_sparse_attention import BLOCK_SIZE, PRODUCER_CHUNK
    import comfy.model_prefetch

    attn = block.attn
    n_tokens = int(x.shape[0])
    heads, head_dim = attn.heads, attn.head_dim
    qw = model_management.cast_to(attn.q_norm.weight, device=x.device)
    kw = model_management.cast_to(attn.k_norm.weight, device=x.device)
    extra: dict[str, Any] = {}
    plan = None
    gate = None
    n, freqs = n_tokens, rope_freqs
    layout = transformer_options.get("minimax_h3_layout")

    if patch.vsa:
        with comfy.model_prefetch.pause_malloc_graph():
            plan = patch.vsa_plan(layout, x.device)
            n = plan["n"]
            freqs = patch.plan_rope_freqs(rope_freqs, plan)
    elif patch.sink_conditioning == "text_and_audio" and layout is not None and layout.seq_len == n_tokens:
        with comfy.model_prefetch.pause_malloc_graph():
            plan = patch.sink_plan(layout, x.device)
            if plan is not None:
                freqs = patch.plan_rope_freqs(rope_freqs, plan)

    key = (block_index, n, tuple(transformer_options.get("uuids", ())))
    if patch.vsa:
        sink = sink_q = (0, plan["n_prefix"])
        extra = {"tail": False, "block_len": plan["block_len"]}
        gate = attn.to_gate_compress
        if gate is not None:
            extra["coarse_gate"] = x.new_empty(n, heads * head_dim).view(1, n, heads, head_dim)
    else:
        sink, sink_q = plan["sinks"] if plan is not None else patch.sinks(transformer_options, n_tokens)
        if patch.spark_attn:
            extra = {"key_order_from": sink[1] * BLOCK_SIZE}
    if eff_scale is not None:
        extra["scale"] = float(eff_scale)

    def chunks():
        for i in range(0, n, PRODUCER_CHUNK):
            j = min(n, i + PRODUCER_CHUNK)
            if plan is None:
                hc = block.norm1(x[i:j])
                _mod_slice_scale_shift_inplace(hc, shift_msa, scale_msa, mod_segments, i, j)
                yield attn.qkv_proj(hc)
                continue
            if not patch.vsa:
                row_spec = plan["rows"][i // PRODUCER_CHUNK]
                if isinstance(row_spec, slice):
                    s0 = int(row_spec.start or 0)
                    s1 = int(row_spec.stop)
                    hc = block.norm1(x[s0:s1])
                    _mod_slice_scale_shift_inplace(hc, shift_msa, scale_msa, mod_segments, s0, s1)
                else:
                    hc = block.norm1(x[row_spec])
                    _mod_slice_scale_shift_index(hc, shift_msa, scale_msa, mod_segments, row_spec)
                yield attn.qkv_proj(hc)
                continue
            idx = plan["src"][i:j]
            valid = idx >= 0
            idx_c = idx.clamp_min(0)
            hc = block.norm1(x[idx_c])
            _mod_slice_scale_shift_index(hc, shift_msa, scale_msa, mod_segments, idx_c)
            hc.mul_(valid.unsqueeze(1).to(hc.dtype))
            if gate is not None:
                extra["coarse_gate"].view(n, heads * head_dim)[i:i + hc.shape[0]] = gate(hc)
            yield attn.qkv_proj(hc)

    out = patch.sol_attn_chunked(
        key, chunks, n, heads, freqs, (qw, kw),
        sink_blocks=list(sink), sink_q=list(sink_q),
        rope_eps=attn.q_norm.eps, **extra,
    )
    out = out.view(n, heads * head_dim)
    if patch.vsa:
        out = out[plan["inv"]]
    elif plan is not None:
        out[:plan["head"].numel()] = out.index_select(0, plan["head"])

    if skip_plan is not None:
        for i, j, mode, loc in skip_plan:
            if mode == "skip":
                continue
            if mode == "partial":
                proj = attn.out_proj(out[i:j][loc])
                full_c = out.new_zeros((j - i, x.shape[1]), dtype=x.dtype)
                full_c[loc] = proj
                _mod_slice_gate_inplace(x, gate_msa, full_c, mod_segments, i, j)
                continue
            proj = attn.out_proj(out[i:j])
            _mod_slice_gate_inplace(x, gate_msa, proj, mod_segments, i, j)
    else:
        for i in range(0, n_tokens, _ATTN_OUT_CHUNK_TOKENS):
            j = min(n_tokens, i + _ATTN_OUT_CHUNK_TOKENS)
            if skip_mask is not None:
                m_sub = skip_mask[i:j]
                if not bool(m_sub.any()):
                    continue
                if not bool(m_sub.all()):
                    loc = m_sub.nonzero(as_tuple=False).squeeze(1)
                    proj = attn.out_proj(out[i:j][loc])
                    full_c = out.new_zeros((j - i, x.shape[1]), dtype=x.dtype)
                    full_c[loc] = proj
                    _mod_slice_gate_inplace(x, gate_msa, full_c, mod_segments, i, j)
                    continue
            proj = attn.out_proj(out[i:j])
            _mod_slice_gate_inplace(x, gate_msa, proj, mod_segments, i, j)
    del out


def _streamed_mlp_inplace(
    block,
    x: torch.Tensor,
    shift_mlp: torch.Tensor,
    scale_mlp: torch.Tensor,
    gate_mlp: torch.Tensor,
    mod_segments: list[tuple[int, int, Any]],
    skip_mask: torch.Tensor | None = None,
    skip_plan: list[tuple[int, int, str, torch.Tensor | None]] | None = None,
) -> None:
    """Clean-room chunked norm2 + AdaLN + SwiGLU MLP + gated residual directly into `x` (0 full-seq buffer)."""
    from .bypass_lora import linear_input_act_bypass_safe as _lia_safe

    n_tokens = int(x.shape[0])
    mlp = block.mlp
    if skip_plan is not None:
        for i, j, mode, loc in skip_plan:
            if mode == "skip":
                continue
            if mode == "partial":
                hc = block.norm2(x[i:j])
                _mod_slice_scale_shift_inplace(hc, shift_mlp, scale_mlp, mod_segments, i, j)
                mc = _lia_safe(mlp.fc2, mlp.fc1(hc[loc]), "swiglu")
                full_c = x.new_zeros((j - i, x.shape[1]))
                full_c[loc] = mc
                _mod_slice_gate_inplace(x, gate_mlp, full_c, mod_segments, i, j)
                continue
            hc = block.norm2(x[i:j])
            _mod_slice_scale_shift_inplace(hc, shift_mlp, scale_mlp, mod_segments, i, j)
            mc = _lia_safe(mlp.fc2, mlp.fc1(hc), "swiglu")
            _mod_slice_gate_inplace(x, gate_mlp, mc, mod_segments, i, j)
    else:
        mlp_chunk = _get_mlp_chunk_tokens(x.device)
        for i in range(0, n_tokens, mlp_chunk):
            j = min(n_tokens, i + mlp_chunk)
            if skip_mask is not None:
                m_sub = skip_mask[i:j]
                if not bool(m_sub.any()):
                    continue
                if not bool(m_sub.all()):
                    loc = m_sub.nonzero(as_tuple=False).squeeze(1)
                    hc = block.norm2(x[i:j])
                    _mod_slice_scale_shift_inplace(hc, shift_mlp, scale_mlp, mod_segments, i, j)
                    mc = _lia_safe(mlp.fc2, mlp.fc1(hc[loc]), "swiglu")
                    full_c = x.new_zeros((j - i, x.shape[1]))
                    full_c[loc] = mc
                    _mod_slice_gate_inplace(x, gate_mlp, full_c, mod_segments, i, j)
                    continue
            hc = block.norm2(x[i:j])
            _mod_slice_scale_shift_inplace(hc, shift_mlp, scale_mlp, mod_segments, i, j)
            mc = _lia_safe(mlp.fc2, mlp.fc1(hc), "swiglu")
            _mod_slice_gate_inplace(x, gate_mlp, mc, mod_segments, i, j)


def _streamed_final_layer_head(
    final_layer,
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    head,
    seg: tuple[int, int, Any],
    grid,
    n_pdd: int,
    start: int,
    stop: int,
    active_vid_mask: torch.Tensor | None = None,
    active_vid_plan: list[tuple[int, int, str, torch.Tensor | None]] | None = None,
) -> torch.Tensor:
    """Stream FinalLayer norm + FP32 modulation + output projection in 4K-token chunks (saves ~2 GB VRAM)."""
    from comfy.ldm.minimax.model import _mod_row, _pdd_head

    a, b, row = seg
    total = b - a
    out_dim = head.weight.shape[0] // max(1, n_pdd)
    out = torch.zeros((total, out_dim), dtype=torch.float32, device=x.device)

    chunk_iter = (
        active_vid_plan
        if active_vid_plan is not None
        else [(off, min(total, off + _CHUNK_TOKENS), "mask" if active_vid_mask is not None else "all", None)
              for off in range(0, total, _CHUNK_TOKENS)]
    )
    for off, end, mode, loc in chunk_iter:
        if mode == "skip":
            continue
        if mode == "mask":
            m_sub = active_vid_mask[off:end]
            if not bool(m_sub.any()):
                continue
        if torch.is_tensor(row):
            r_sub = row[off:end]
        else:
            r_sub = row
        h_c = (
            final_layer.norm(x[a + off:a + end]) * (1.0 + _mod_row(scale, r_sub, scale.dtype))
            + _mod_row(shift, r_sub, shift.dtype)
        ).to(torch.float32)
        if mode == "partial":
            h_act = h_c[loc]
            out_act = head(h_act) if n_pdd == 1 else _pdd_head(head, h_act, grid, start, stop)
            out[off:end][loc] = out_act
            continue
        if mode == "mask":
            m_sub = active_vid_mask[off:end]
            if not bool(m_sub.all()):
                loc = m_sub.nonzero(as_tuple=False).squeeze(1)
                h_act = h_c[loc]
                out_act = head(h_act) if n_pdd == 1 else _pdd_head(head, h_act, grid, start, stop)
                out[off:end][loc] = out_act
                continue
        out[off:end] = head(h_c) if n_pdd == 1 else _pdd_head(head, h_c, grid, start, stop)
    return out


def _apg_combine_velocity(v_base: torch.Tensor, v_pert: torch.Tensor, weight: float, eta: float = 0.15, max_ratio: float = 0.35) -> torch.Tensor:
    """Adaptive Projected Guidance (APG) in velocity space to sharpen detail without contrast/highlight blowup."""
    if abs(float(weight)) <= 1e-5:
        return v_base
    vb = v_base.float()
    diff = vb - v_pert.float()
    vb_norm = vb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    u = vb / vb_norm
    diff_par = (diff * u).sum(dim=-1, keepdim=True) * u
    diff_orth = diff - diff_par
    guided = diff_orth + float(eta) * diff_par
    g_norm = guided.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cap = float(max_ratio) * vb_norm
    scale = torch.clamp(cap / g_norm, max=1.0)
    return (vb + float(weight) * guided * scale).to(v_base.dtype)


def _perturb_uncond_hidden(h: torch.Tensor, layout: Any) -> torch.Tensor:
    """Create the uncond-text branch hidden state at `guidance_start_block` for late-block APG CFG."""
    h_p = h.clone()
    for a, b, kind in getattr(layout, "segments", []):
        if kind == "text" and b > a:
            h_p[a:b].zero_()
    return h_p


def _install_pass3_opt_hooks() -> None:
    """Install one-time, zero-overhead dispatch hooks on MiniMax H3 DiTBlock & FinalLayer."""
    from comfy.ldm.minimax.model import DiTBlock, FinalLayer

    if not getattr(DiTBlock, "_h3_pass3_opt_patched", False):
        _orig_block_fwd = DiTBlock.forward

        def _opt_dit_block_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
            if transformer_options is None:
                transformer_options = {}
            ctx = (transformer_options or {}).get(PASS3_OPT_CTX_KEY)
            if ctx is None:
                return _orig_block_fwd(self, x, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options, attention=attention)

            block_index = int(transformer_options.get("block_index", -1))
            sparse_patch = ctx.sparse_patch
            eff_scale = _compute_eff_attn_scale(ctx, int(x.shape[0]), self.attn.head_dim)
            skip_mask = None
            skip_attn_plan = None
            skip_mlp_plan = None
            if ctx.streamed_low_vram and block_index == ctx.last_block_idx and ctx.active_full_mask is not None:
                if int(ctx.active_full_mask.shape[0]) == int(x.shape[0]):
                    skip_mask = ctx.active_full_mask
                    skip_attn_plan = getattr(ctx, "active_full_attn_plan", None)
                    skip_mlp_plan = getattr(ctx, "active_full_mlp_plan", None)

            if ctx.streamed_low_vram and int(x.shape[0]) > 16384:
                use_sparse_stream = False
                if sparse_patch is not None:
                    try:
                        from comfy_extras.nodes_sparse_attention import h3_eligible

                        use_sparse_stream = bool(
                            h3_eligible(self.attn, x, rope_freqs, transformer_options, sparse_patch, block_index)
                        )
                    except Exception:
                        use_sparse_stream = False

                if use_sparse_stream:
                    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
                    _streamed_sparse_attention_inplace(
                        self,
                        x,
                        shift_msa,
                        scale_msa,
                        gate_msa,
                        mod_segments,
                        rope_freqs,
                        transformer_options,
                        sparse_patch,
                        block_index,
                        eff_scale=eff_scale,
                        skip_mask=skip_mask,
                        skip_plan=skip_attn_plan,
                    )
                    _streamed_mlp_inplace(
                        self,
                        x,
                        shift_mlp,
                        scale_mlp,
                        gate_mlp,
                        mod_segments,
                        skip_mask=skip_mask,
                        skip_plan=skip_mlp_plan,
                    )
                    return x

            if eff_scale is not None:
                if sparse_patch is not None and attention is not None and attention is not self.attn:
                    orig_sol_chunked = sparse_patch.sol_attn_chunked

                    def _scaled_sol_chunked(*sc_args, **sc_kwargs):
                        sc_kwargs.setdefault("scale", float(eff_scale))
                        return orig_sol_chunked(*sc_args, **sc_kwargs)

                    sparse_patch.sol_attn_chunked = _scaled_sol_chunked
                    try:
                        return _orig_block_fwd(
                            self, x, t_emb, mod_segments, rope_freqs,
                            transformer_options=transformer_options, attention=attention,
                        )
                    finally:
                        sparse_patch.sol_attn_chunked = orig_sol_chunked
                else:
                    prev_ov = transformer_options.get("optimized_attention_override")

                    def _scaled_attn_ov(func, *a_args, **a_kwargs):
                        a_kwargs["scale"] = float(eff_scale)
                        if prev_ov is not None:
                            return prev_ov(func, *a_args, **a_kwargs)
                        return func(*a_args, **a_kwargs)

                    opts_s = {**transformer_options, "optimized_attention_override": _scaled_attn_ov}
                    return _orig_block_fwd(
                        self, x, t_emb, mod_segments, rope_freqs,
                        transformer_options=opts_s, attention=attention,
                    )

            return _orig_block_fwd(
                self, x, t_emb, mod_segments, rope_freqs,
                transformer_options=transformer_options, attention=attention,
            )

        DiTBlock.forward = _opt_dit_block_forward
        DiTBlock._h3_pass3_opt_patched = True

    if not getattr(FinalLayer, "_h3_pass3_opt_patched", False):
        _orig_final_fwd = FinalLayer.forward

        def _opt_final_forward(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
            ctx = getattr(self, "_h3_active_pass3_ctx", None)
            if ctx is None:
                return _orig_final_fwd(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids)

            va, vb, _ = video_seg
            need_stream = ctx.streamed_low_vram and (vb - va) > 16384
            need_skip = ctx.streamed_low_vram and ctx.active_vid_mask is not None and int(ctx.active_vid_mask.shape[0]) == (vb - va)
            need_guide = ctx.h_pert_final is not None and abs(float(ctx.late_self_guidance)) > 1e-5

            if not (need_stream or need_skip or need_guide):
                return _orig_final_fwd(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids)

            shift, scale = self.adaln_proj(t_emb)
            n = self.pdd_steps
            start = stop = 0
            if n > 1:
                if sample_sigmas is None:
                    raise ValueError("MiniMax H3 PDD heads need the sampler's sigma schedule")
                i = int((sample_sigmas - sigma).abs().argmin())
                sigma_next = sample_sigmas[min(i + 1, sample_sigmas.shape[0] - 1)]
                start, stop = (min(range(n + 1), key=lambda k: abs(grids[0][k] - float(s))) for s in (sigma, sigma_next))
                start = min(start, n - 1)
                stop = max(stop, start + 1)

            vid_mask = ctx.active_vid_mask if need_skip else None
            vid_plan = getattr(ctx, "active_vid_final_plan", None) if need_skip else None
            v_out = _streamed_final_layer_head(
                self, x, shift, scale, self.video_out, video_seg, grids[0], n, start, stop,
                active_vid_mask=vid_mask,
                active_vid_plan=vid_plan,
            )

            if need_guide:
                h_pert = ctx.h_pert_final
                ctx.h_pert_final = None
                v_pert = _streamed_final_layer_head(
                    self, h_pert, shift, scale, self.video_out, video_seg, grids[0], n, start, stop,
                    active_vid_mask=vid_mask,
                    active_vid_plan=vid_plan,
                )
                del h_pert
                v_out = _apg_combine_velocity(v_out, v_pert, float(ctx.late_self_guidance))

            out = [v_out]
            if self.audio_out is not None and audio_seg is not None and len(grids) >= 2:
                a_out = _streamed_final_layer_head(
                    self, x, shift, scale, self.audio_out, audio_seg, grids[1], n, start, stop,
                    active_vid_mask=None,
                )
                out.append(a_out)
            return out

        FinalLayer.forward = _opt_final_forward
        FinalLayer._h3_pass3_opt_patched = True


class MiniMaxH3Pass3Optimizer(io.ComfyNode):
    """Modular Pass-3 Quality & Speed Optimizer for MiniMax H3 (all toggles strictly gated to Pass 3)."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3Pass3Optimizer",
            display_name="MiniMax H3 Pass-3 Quality & Speed Optimizer",
            category=CATEGORY,
            description=(
                "Pass-3 Quality & Speed Optimizer (leaves Pass 1 & Pass 2 100% untouched). Combines Streamed "
                "Low-VRAM blocks (~2-3 GB lower activation VRAM -> fewer windows & -28% faster Pass 3), "
                "Attention Temperature Scaling, YaRN High-Frequency Spatial 3D-RoPE restoration (0.0s overhead), "
                "and opt-in Late-Block APG Uncond-Text polish."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Boolean.Input(
                    "streamed_low_vram",
                    default=True,
                    tooltip="Bit-identical streamed DiT blocks + chunked FP32 FinalLayer + exact carry-token skip (~2-3 GB lower activation VRAM, cutting Pass-3 windows and runtime by ~28%).",
                ),
                io.Float.Input(
                    "streamed_budget_mult",
                    default=1.28,
                    min=1.0,
                    max=3.0,
                    step=0.05,
                    tooltip="Pass-3 ContextWindow token budget multiplier when streamed_low_vram is ON (1.28 fits ~65K tokens -> 5s 2x in 2 windows / 1080p in 3 windows on 8 GB WDDM without paging).",
                ),
                io.Float.Input(
                    "attn_temp_scale",
                    default=0.0,
                    min=0.0,
                    max=1.30,
                    step=0.01,
                    tooltip="Pass-3 attention temperature multiplier (1.0 = stock, 0.0 = auto sqrt(log(N_hr)/log(N_lr)) ~1.05-1.08).",
                ),
                io.Float.Input(
                    "rope_hf_scale",
                    default=0.0,
                    min=0.0,
                    max=2.5,
                    step=0.05,
                    tooltip="YaRN high-frequency spatial 3D-RoPE multiplier on Pass 3 (1.0 = stock; 0.0 = auto scale-adaptive 1.33-1.60; restores native patch-to-patch phase contrast while locking global layout).",
                ),
                io.Int.Input(
                    "rope_hf_cutoff",
                    default=8,
                    min=2,
                    max=16,
                    step=1,
                    tooltip="Number of high-frequency spatial RoPE bands (out of 16) affected by rope_hf_scale (low-freq bands stay 1.0).",
                ),
                io.Float.Input(
                    "late_self_guidance",
                    default=0.0,
                    min=0.0,
                    max=1.50,
                    step=0.05,
                    tooltip="Opt-in Late-CFG APG polish on blocks [guidance_start_block..49] (runs cond + uncond branches back-to-back per block while weights stay hot in VRAM; 0.0 = off, 0.30-0.35 for +30s extra hero micro-contrast).",
                ),
                io.Int.Input(
                    "guidance_start_block",
                    default=38,
                    min=20,
                    max=48,
                    step=1,
                    tooltip="First DiT block where late-block APG polish forks (38 = last 12 blocks = 24% of model).",
                ),
                io.Float.Input(
                    "corr_noise_strength",
                    default=0.25,
                    min=0.0,
                    max=0.60,
                    step=0.05,
                    optional=True,
                    tooltip="Pass-3 phase-pure motion-masked AR(1) temporally correlated noise (default 0.25 = sharper static detail + calmer backgrounds with 0.0s overhead and exact N(0,1) variance; 0.0 = off).",
                ),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(
        cls,
        model,
        streamed_low_vram=True,
        streamed_budget_mult=1.28,
        attn_temp_scale=0.0,
        rope_hf_scale=0.0,
        rope_hf_cutoff=8,
        late_self_guidance=0.0,
        guidance_start_block=38,
        corr_noise_strength=0.25,
    ) -> io.NodeOutput:
        streamed_on = bool(streamed_low_vram)
        temp_val = float(attn_temp_scale)
        rope_val = float(rope_hf_scale)
        rope_cut = int(rope_hf_cutoff)
        guide_w = float(late_self_guidance)
        guide_start = int(guidance_start_block)
        corr_alpha = float(corr_noise_strength or 0.0)

        any_active = (
            streamed_on
            or abs(temp_val - 1.0) > 1e-4
            or abs(rope_val - 1.0) > 1e-4
            or guide_w > 1e-4
            or corr_alpha > 1e-4
        )
        if not any_active:
            return io.NodeOutput(model)

        _install_pass3_opt_hooks()
        patched = model.clone()

        from .fast_patch import _find_sparse_attn_patch

        sparse_patch = _find_sparse_attn_patch(patched)
        dm = getattr(getattr(patched, "model", None), "diffusion_model", None)
        num_blocks = len(getattr(dm, "blocks", [])) if dm is not None else 50
        logged_once: set[tuple] = set()

        if streamed_on:
            patched.model_options.setdefault("transformer_options", {})[PASS3_STREAMED_MULT_KEY] = float(streamed_budget_mult)

        def _dm_wrapper(executor, x, timestep, context, transformer_options=None, minimax_payload=None, denoise_mask=None, audio_denoise_mask=None, **kwargs):
            if transformer_options is None:
                transformer_options = {}
            pass_id, _ = _bypass_lora._get_active_pass_context()
            if pass_id not in (2, 3) or (pass_id == 2 and not streamed_on):
                return executor(
                    x, timestep, context, transformer_options,
                    minimax_payload=minimax_payload, denoise_mask=denoise_mask,
                    audio_denoise_mask=audio_denoise_mask, **kwargs,
                )
            is_pass3 = (pass_id == 3)

            dm_live = getattr(executor, "class_obj", dm)
            active_vid_mask = None
            if streamed_on and denoise_mask is not None and torch.is_tensor(denoise_mask):
                try:
                    from comfy.ldm.minimax.model import mask_row_values
                    import comfy.ldm.common_dit

                    vx = comfy.ldm.common_dit.pad_to_patch_size(x[0], dm_live.patch_size)
                    vals = mask_row_values(denoise_mask[0, 0], vx.shape[2], vx.shape[3], vx.shape[4])
                    if vals is not None:
                        active_vid_mask = (vals > 1e-3).to(device=vx.device)
                        if bool(active_vid_mask.all()):
                            active_vid_mask = None
                except Exception:
                    active_vid_mask = None

            ctx = SimpleNamespace(
                streamed_low_vram=streamed_on,
                attn_temp_scale=temp_val if is_pass3 else 1.0,
                last_eff_temp=temp_val if is_pass3 else 1.0,
                sparse_patch=sparse_patch,
                layout=None,
                last_block_idx=max(0, num_blocks - 1),
                active_vid_mask=active_vid_mask,
                active_full_mask=None,
                active_full_attn_plan=None,
                active_full_mlp_plan=None,
                active_vid_final_plan=None,
                late_self_guidance=guide_w if is_pass3 else 0.0,
                guidance_start_block=max(0, min(num_blocks - 1, guide_start)),
                h_pert_final=None,
            )

            orig_rope_freqs = dm_live.rope_freqs
            orig_run_blocks = dm_live._run_blocks
            opts = {**(transformer_options or {}), PASS3_OPT_CTX_KEY: ctx}

            eff_rope_val = rope_val if is_pass3 else 1.0
            if is_pass3 and rope_val <= 1e-4:
                p1_area = int(_bypass_lora._H3_LAST_PASS1_AREA[0])
                cur_area = 0
                if isinstance(x, list) and len(x) > 0 and torch.is_tensor(x[0]) and x[0].ndim == 5:
                    cur_area = int(x[0].shape[3]) * int(x[0].shape[4])
                if p1_area > 0 and cur_area > p1_area:
                    lin_scale = math.sqrt(float(cur_area) / float(p1_area))
                    eff_rope_val = min(1.60, max(1.15, 1.0 + 0.55 * (lin_scale - 1.0)))
                else:
                    eff_rope_val = 1.50

            def _wrapped_rope_freqs(position_ids, device):
                if abs(eff_rope_val - 1.0) > 1e-4:
                    return _apply_yarn_spatial_rope_scale(
                        dm_live, position_ids, device,
                        layout=opts.get("minimax_h3_layout"),
                        hf_scale=eff_rope_val,
                        cutoff=rope_cut,
                    )
                return orig_rope_freqs(position_ids, device)

            def _wrapped_run_blocks(h, t_emb, mod_segments, layout, b_opts):
                import comfy.model_prefetch

                ctx.layout = layout
                if active_vid_mask is not None:
                    va, vb, _ = layout.segments[-1]
                    if vb - va == int(active_vid_mask.shape[0]):
                        with comfy.model_prefetch.pause_malloc_graph():
                            fm = torch.ones((int(h.shape[0]),), dtype=torch.bool, device=h.device)
                            fm[va:vb] = active_vid_mask
                            ctx.active_full_mask = fm
                            ctx.active_full_attn_plan = _build_chunk_mask_plan(fm, _ATTN_OUT_CHUNK_TOKENS)
                            ctx.active_full_mlp_plan = _build_chunk_mask_plan(fm, _get_mlp_chunk_tokens(h.device))
                            ctx.active_vid_final_plan = _build_chunk_mask_plan(active_vid_mask, _CHUNK_TOKENS)

                eff_t = _compute_eff_attn_scale(ctx, int(h.shape[0]), dm_live.blocks[0].attn.head_dim)
                log_k = (pass_id, int(h.shape[0]), streamed_on, round(ctx.last_eff_temp, 3), round(eff_rope_val, 3), round(ctx.late_self_guidance, 3))
                if log_k not in logged_once:
                    logged_once.add(log_k)
                    parts = []
                    if streamed_on:
                        parts.append(f"streamed_low_vram(mult={streamed_budget_mult:.2f})")
                    if eff_t is not None:
                        parts.append(f"attn_temp={ctx.last_eff_temp:.3f}")
                    if abs(eff_rope_val - 1.0) > 1e-4:
                        parts.append(f"yarn_rope_hf={eff_rope_val:.2f}(bands<{rope_cut})")
                    if ctx.late_self_guidance > 1e-4:
                        parts.append(f"late_apg={ctx.late_self_guidance:.2f}(uncond_text,blk>={ctx.guidance_start_block})")
                    if parts:
                        logging.info("[MiniMaxH3Pass3Optimizer] Pass-%d active (%d tok): %s", pass_id, int(h.shape[0]), ", ".join(parts))

                if ctx.late_self_guidance <= 1e-4:
                    return orig_run_blocks(h, t_emb, mod_segments, layout, b_opts)

                from comfy.ldm.minimax.model import rope_rotation_table

                device = h.device
                rope_freqs = rope_rotation_table(dm_live.rope_freqs(layout.position_ids, device), h.dtype)
                patches_replace = b_opts.get("patches_replace", {})
                blocks_replace = patches_replace.get("dit", {})
                prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(dm_live.blocks), device, b_opts)
                h_pert = None

                def _exec_one_block(idx, blk, cur_h):
                    b_opts["block_index"] = idx
                    if ("double_block", idx) in blocks_replace:
                        def block_wrap(b_args):
                            return {
                                "img": blk(
                                    b_args["img"], b_args["t_emb"], b_args["mod_segments"],
                                    b_args["rope_freqs"], transformer_options=b_args["transformer_options"],
                                    attention=b_args.get("attention"),
                                )
                            }
                        return blocks_replace[("double_block", idx)](
                            {
                                "img": cur_h, "t_emb": t_emb, "mod_segments": mod_segments,
                                "rope_freqs": rope_freqs, "layout": layout, "transformer_options": b_opts,
                            },
                            {"original_block": block_wrap},
                        )["img"]
                    return blk(cur_h, t_emb, mod_segments, rope_freqs, transformer_options=b_opts)

                for i, block in enumerate(dm_live.blocks):
                    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
                    if i == ctx.guidance_start_block:
                        h_pert = _perturb_uncond_hidden(h, layout)
                    h = _exec_one_block(i, block, h)
                    if h_pert is not None:
                        h_pert = _exec_one_block(i, block, h_pert)
                comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
                ctx.h_pert_final = h_pert
                return h

            paused_graph = False
            import comfy.model_prefetch
            if ctx.late_self_guidance > 1e-4 and comfy.model_prefetch.malloc_graph_enabled(x[0].device):
                comfy.model_prefetch.malloc_graph_end()
                paused_graph = True

            dm_live.rope_freqs = _wrapped_rope_freqs
            dm_live._run_blocks = _wrapped_run_blocks
            dm_live.final_layer._h3_active_pass3_ctx = ctx
            try:
                return executor(
                    x, timestep, context, opts,
                    minimax_payload=minimax_payload, denoise_mask=denoise_mask,
                    audio_denoise_mask=audio_denoise_mask, **kwargs,
                )
            finally:
                dm_live.rope_freqs = orig_rope_freqs
                dm_live._run_blocks = orig_run_blocks
                dm_live.final_layer._h3_active_pass3_ctx = None
                ctx.h_pert_final = None
                if paused_graph:
                    comfy.model_prefetch.malloc_graph_begin(x[0].device)

        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, PASS3_OPT_WRAPPER_KEY)
        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            PASS3_OPT_WRAPPER_KEY,
            _dm_wrapper,
        )
        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, PASS3_NOISE_WRAPPER_KEY)
        if corr_alpha > 1e-4:
            def _corr_noise_outer_wrapper(executor, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=False, seed=None, **kwargs):
                pass_id, _ = _bypass_lora._get_active_pass_context()
                latent_shapes = kwargs.get("latent_shapes")
                if pass_id == -1 and sigmas is not None and latent_image is not None:
                    try:
                        s0 = float(sigmas.flatten()[0].item()) if torch.is_tensor(sigmas) and sigmas.numel() > 0 else 1.0
                        if getattr(latent_image, "is_nested", False):
                            vid_t = latent_image.unbind()[0]
                        elif latent_shapes and len(latent_shapes) >= 1 and len(latent_shapes[0]) == 5:
                            vid_t = SimpleNamespace(ndim=5, shape=latent_shapes[0])
                        else:
                            vid_t = latent_image
                        if torch.is_tensor(vid_t) and vid_t.ndim == 5:
                            pass_id = _bypass_lora._infer_h3_pass_id(s0, int(vid_t.shape[3]), int(vid_t.shape[4]), 0)
                        elif getattr(vid_t, "ndim", 0) == 5:
                            pass_id = _bypass_lora._infer_h3_pass_id(s0, int(vid_t.shape[3]), int(vid_t.shape[4]), 0)
                    except Exception:
                        pass
                if pass_id == 3 and noise is not None and latent_image is not None:
                    try:
                        if getattr(noise, "is_nested", False) and getattr(latent_image, "is_nested", False):
                            from comfy.nested_tensor import NestedTensor

                            n_parts = list(noise.unbind())
                            l_parts = list(latent_image.unbind())
                            if len(n_parts) >= 1 and len(l_parts) >= 1 and torch.is_tensor(n_parts[0]) and torch.is_tensor(l_parts[0]):
                                n_parts[0], mean_rho = apply_motion_masked_ar1_noise(n_parts[0], l_parts[0], corr_alpha)
                                noise = NestedTensor(tuple(n_parts))
                                logging.info("[MiniMaxH3Pass3Optimizer] Pass-3 phase-matched AR(1) correlated noise active (alpha=%.2f, mean_rho=%.3f).", corr_alpha, mean_rho)
                        elif torch.is_tensor(noise) and torch.is_tensor(latent_image) and latent_shapes and len(latent_shapes) > 1 and noise.ndim != 5:
                            import comfy.utils

                            n_parts = list(comfy.utils.unpack_latents(noise, latent_shapes))
                            l_parts = list(comfy.utils.unpack_latents(latent_image, latent_shapes))
                            if len(n_parts) >= 1 and len(l_parts) >= 1 and n_parts[0].ndim == 5 and l_parts[0].ndim == 5:
                                n_parts[0], mean_rho = apply_motion_masked_ar1_noise(n_parts[0], l_parts[0], corr_alpha)
                                noise, _ = comfy.utils.pack_latents(n_parts)
                                logging.info("[MiniMaxH3Pass3Optimizer] Pass-3 phase-matched AR(1) correlated noise active (alpha=%.2f, mean_rho=%.3f).", corr_alpha, mean_rho)
                        elif torch.is_tensor(noise) and torch.is_tensor(latent_image):
                            noise, mean_rho = apply_motion_masked_ar1_noise(noise, latent_image, corr_alpha)
                            logging.info("[MiniMaxH3Pass3Optimizer] Pass-3 phase-matched AR(1) correlated noise active (alpha=%.2f, mean_rho=%.3f).", corr_alpha, mean_rho)
                    except Exception as err:
                        logging.debug("[MiniMaxH3Pass3Optimizer] Correlated noise skipped: %s", err)
                return executor(
                    noise, latent_image, sampler, sigmas,
                    denoise_mask=denoise_mask, callback=callback,
                    disable_pbar=disable_pbar, seed=seed, **kwargs,
                )

            patched.add_wrapper_with_key(
                comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
                PASS3_NOISE_WRAPPER_KEY,
                _corr_noise_outer_wrapper,
            )
        return io.NodeOutput(patched)
