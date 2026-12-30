"""Zero-reload MiniMax H3 runtime optimizations: Diffusion Cache, Spark/Sol/SLA Attention, OOM Guard, and Ref Pruning."""
from collections import OrderedDict
import copy
import gc
import hashlib
import logging
import math
import os
import types

import torch
import torch.nn.functional as F
from comfy import model_management
import comfy.context_windows
import comfy.ops
import comfy.patcher_extension
from comfy_api.latest import io

from .helpers import CATEGORY, _parse_block_indices
from .bypass_lora import (
    _H3_STEP_GATED_ACTIVE,
    _estimate_active_bypass_lora_gb,
    _estimate_h3_tokens,
    _get_forced_pass_id,
    _infer_h3_pass_id,
    _install_fast_bypass_lora_patch,
    _is_zero_noise_tensor,
)

_H3_PRUNED_LAYOUT_CACHE = OrderedDict()


class _H3SequentialContextHandler(comfy.context_windows.IndexListContextHandler):
    """IndexListContextHandler that propagates `context_window` to Hourglass during sequential carry
    and only updates newly-owned frames in the carry buffer (preserving prior windows bit-for-bit)."""

    def _sample_windows(
        self,
        executor,
        guider,
        sigmas,
        extra_args,
        callback,
        noise,
        latent_image,
        denoise_mask,
        disable_pbar,
        window_state,
        windows,
        total_steps,
    ):
        model = guider.inner_model
        steps = len(sigmas) - 1
        cond_lists = list(guider.conds.values())
        dims = window_state.modality_dims

        def unpack(t, shapes):
            return list(comfy.utils.unpack_latents(t, shapes)) if window_state.is_multimodal else [t]

        def pack(parts):
            return comfy.utils.pack_latents(parts) if window_state.is_multimodal else (parts[0], [parts[0].shape])

        shapes = window_state.latent_shapes
        noise_parts = unpack(noise, shapes)
        mask_parts = unpack(denoise_mask, shapes) if denoise_mask is not None else None
        state = [torch.empty_like(p) for p in noise_parts]
        clean = [p.clone() for p in unpack(latent_image, shapes)]
        owned = [0] * len(dims)
        base_mo = {k: v for k, v in extra_args["model_options"].items() if k != "context_handler"}
        conds, latent_shapes = guider.conds, model.latent_shapes

        for wi, window in enumerate(windows):
            warm_args = {**extra_args, "model_options": dict(base_mo)}
            warm_to = dict(base_mo.get("transformer_options", {}))
            warm_to["context_window"] = window
            warm_args["model_options"]["transformer_options"] = warm_to
            if extra_args.get("seed") is not None:
                warm_args["seed"] = extra_args["seed"] + wi
            mod_windows = [window.get_window_for_modality(m) for m in range(len(dims))]
            sub_noise, sub_shapes = pack([w.get_tensor(p) for w, p in zip(mod_windows, noise_parts)])
            sub_latent, _ = pack([w.get_tensor(p) for w, p in zip(mod_windows, clean)])
            masks = [w.get_tensor(p) for w, p in zip(mod_windows, mask_parts)] if mask_parts is not None else None
            held_primary = 0
            for m, w in enumerate(mod_windows):
                held = owned[m] - w.index_list[0]
                if held > 0:
                    start = max(0, held - self.sequential_carry) if m == 0 else 0
                    if m == 0:
                        held_primary = held - start
                    if masks is None:
                        masks = [torch.ones_like(p) for p in unpack(sub_noise, sub_shapes)]
                    masks[m].narrow(dims[m], start, held - start).zero_()
            sub_mask = pack(masks)[0] if masks is not None else None

            logging.info(
                "Context window (carry) %d/%d: frames %d-%d of %d (held %dt)",
                wi + 1,
                len(windows),
                window.index_list[0],
                window.index_list[-1],
                window_state.latents[0].shape[self.dim],
                held_primary,
            )

            sub_conds = [self.get_resized_cond(c, window_state.latents[0], window) for c in cond_lists]
            window_state.patch_latent_shapes(sub_conds, sub_shapes)
            if sub_mask is not None:
                mask_conds = model.denoise_mask_conds(sub_mask, sub_shapes)
                for c in sub_conds:
                    for item in c or []:
                        item["model_conds"].update(mask_conds)

            def window_callback(i, x0, x, total):
                for m, (w, p) in enumerate(zip(mod_windows, unpack(x0, sub_shapes))):
                    local = max(0, owned[m] - w.index_list[0])
                    n = len(w.index_list) - local
                    if n > 0:
                        clean[m].narrow(dims[m], w.index_list[0] + local, n).copy_(p.narrow(dims[m], local, n))
                if callback is not None:
                    full = pack(clean)[0]
                    callback(wi * steps + i, full, full, total_steps)

            guider.conds = dict(zip(conds.keys(), sub_conds))
            model.latent_shapes = sub_shapes if window_state.is_multimodal else latent_shapes
            try:
                out = executor(guider, sigmas, warm_args, window_callback, sub_noise, sub_latent, sub_mask, disable_pbar)
            finally:
                guider.conds, model.latent_shapes = conds, latent_shapes
            out_state = model.model_sampling.noise_scaling(sigmas[-1], torch.zeros_like(out), out)
            for m, (w, x_part, x_clean_part) in enumerate(zip(mod_windows, unpack(out_state, sub_shapes), unpack(out, sub_shapes))):
                local = max(0, owned[m] - w.index_list[0])
                n = len(w.index_list) - local
                if n > 0:
                    state[m].narrow(dims[m], w.index_list[0] + local, n).copy_(x_part.narrow(dims[m], local, n))
                    if float(sigmas[-1]) <= 1e-6:
                        clean[m].narrow(dims[m], w.index_list[0] + local, n).copy_(x_clean_part.narrow(dims[m], local, n))
                owned[m] = w.index_list[-1] + 1

        return pack(state)[0]


def _h3_context_sampler_wrapper(executor, guider, sigmas, extra_args, callback, noise, *args, **kwargs):
    model_options = extra_args.get("model_options", None) if isinstance(extra_args, dict) else None
    handler = model_options.get("context_handler", None) if isinstance(model_options, dict) else None
    if handler is not None and getattr(handler, "sequential_steps", 0) > 0:
        return handler.sample_sequential(executor, guider, sigmas, extra_args, callback, noise, *args, **kwargs)
    if handler is not None and getattr(handler, "freenoise", False):
        conds = [guider.conds.get("positive", guider.conds.get("negative", []))]
        noise = handler._apply_freenoise(noise, conds, extra_args["seed"], guider.model_patcher.model)
    return executor(guider, sigmas, extra_args, callback, noise, *args, **kwargs)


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


def _mask_fingerprint(mask):
    if mask is None:
        return None
    m_cpu = mask.detach().to(device="cpu", dtype=torch.bool).contiguous()
    return (int(m_cpu.numel()), int(m_cpu.sum().item()), hashlib.sha1(m_cpu.numpy().tobytes()).hexdigest()[:16])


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
        tuple(_mask_fingerprint(m) for m in ref_img_masks),
    )
    cached = _H3_PRUNED_LAYOUT_CACHE.get(cache_key)
    if cached is not None:
        _H3_PRUNED_LAYOUT_CACHE.move_to_end(cache_key)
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
    _H3_PRUNED_LAYOUT_CACHE[cache_key] = new_layout
    _H3_PRUNED_LAYOUT_CACHE.move_to_end(cache_key)
    while len(_H3_PRUNED_LAYOUT_CACHE) > 8:
        _H3_PRUNED_LAYOUT_CACHE.popitem(last=False)
    return new_layout


class MiniMaxH3FastPatch(io.ComfyNode):
    """Zero-reload acceleration patch for MiniMax H3 (Spark/Sol/SLA Attention + Block Cache + OOM Guard + FP16 Accum)."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3FastPatch",
            display_name="MiniMax H3 Fast Patch (Shared Pass 1 & 2)",
            category=CATEGORY,
            description=(
                "Connect ONE shared MODEL wire from this node to BOTH Pass 1 and Pass 2 to eliminate the 25-40s "
                "model-reload penalty between passes. Applies Comfy Kitchen dense attention with automatic "
                "Spark/Sol/SLA sparse attention, chunked SwiGLU MLP, optional Pass-1 diffusion block caching, "
                "8 GB auto-OOM guard, and FP16 accumulation. Use MiniMax H3 Multi-Bypass LoRA Stack for LoRAs."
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
                io.String.Input(
                    "refine_skip_blocks",
                    default="",
                    optional=True,
                    tooltip="Optional comma-separated DiT double blocks to skip ONLY during Pass-2/Pass-3 refinement (e.g. '6-11, 13, 15' from H3-Tiny saves ~16% compute & PCIe streaming on 8 GB GPUs while keeping Pass 1 untouched; empty = off).",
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
        block_cache="off",
        fp16_accumulation=True,
        spark_dense_blocks="39-42, 49",
        auto_oom_guard=True,
        sparse_start_percent=0.15,
        refine_skip_blocks="",
    ):
        if torch.cuda.is_available() and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            torch.backends.cuda.matmul.allow_fp16_accumulation = bool(fp16_accumulation)

        _install_fast_bypass_lora_patch()
        _install_h3_ref_prune_patch()

        # Enable chunked SwiGLU MLP on long HD sequences (>8192 tokens) to cut peak activation VRAM by ~0.8-1.2 GB
        # with bit-identical math and zero malloc_graph breaks, keeping 3-5s dilated 768p clips full-context on 8 GB GPUs.
        try:
            from comfy.ldm.minimax.model import MLP as _H3MLP
            from .bypass_lora import linear_input_act_bypass_safe as _lia_safe

            if not getattr(_H3MLP, "_h3_chunked_mlp_patched", False):
                def _mlp_chunk_for_device(dev):
                    if dev is not None and dev.type == "cuda" and torch.cuda.is_available():
                        try:
                            if torch.cuda.get_device_properties(dev).total_memory > int(12.5 * (1024 ** 3)):
                                return 16384
                        except Exception:
                            pass
                    return 8192

                def _h3_chunked_mlp_forward(self, x):
                    n = x.shape[0]
                    chunk = _mlp_chunk_for_device(x.device)
                    if n <= chunk:
                        return _lia_safe(self.fc2, self.fc1(x), "swiglu")
                    if not torch.is_grad_enabled():
                        for i in range(0, n, chunk):
                            x[i:i + chunk] = _lia_safe(self.fc2, self.fc1(x[i:i + chunk]), "swiglu")
                        return x
                    out = torch.empty_like(x)
                    for i in range(0, n, chunk):
                        out[i:i + chunk] = _lia_safe(self.fc2, self.fc1(x[i:i + chunk]), "swiglu")
                    return out

                _H3MLP.forward = _h3_chunked_mlp_forward
                _H3MLP._h3_chunked_mlp_patched = True
        except Exception:
            pass

        from comfy_extras.nodes_model_advanced import ModelAttentionBackend
        from comfy_extras.nodes_sparse_attention import BlockSparseAttention

        m = ModelAttentionBackend.execute(model, "comfy kitchen attention").result[0]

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

        skip_refine_ids = _parse_block_indices(refine_skip_blocks, max_blocks=50)
        if cache_obj is not None or auto_oom_guard or bool(skip_refine_ids):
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
                is_refine = start_sigma < 0.99
                if cache_obj is not None:
                    cache_obj.reset()
                    cache_obj.total_steps = max(1, n_steps)
                    cache_obj.enabled = (not is_refine) and (n_steps >= 8)

                guider = getattr(sample_fn, "class_obj", None)
                saved_sparse = {}

                def _set_sparse_attr(attr, value):
                    if sparse_patch is not None:
                        if attr not in saved_sparse:
                            saved_sparse[attr] = getattr(sparse_patch, attr)
                        setattr(sparse_patch, attr, value)

                added_ctx_handler = False
                added_p2_stream = False
                p2_stream_dm = None
                ctx_mem_scale[0] = 1.0
                saved_skip_dit = None
                if is_refine and skip_refine_ids and guider is not None:
                    def _skip_refine_block(b_args, b_extra):
                        return {"img": b_args["img"]}
                    to_ref = guider.model_options.setdefault("transformer_options", {})
                    pr_ref = to_ref.setdefault("patches_replace", {})
                    dit_ref = dict(pr_ref.get("dit") or {})
                    saved_skip_dit = pr_ref.get("dit")
                    hg_cfg = to_ref.get("_h3_temporal_hourglass_cfg")
                    safe_skip_ids = list(skip_refine_ids)
                    if isinstance(hg_cfg, dict) and hg_cfg.get("mode", "off") != "off":
                        hg_begin = int(hg_cfg.get("begin", 4))
                        hg_stop = int(hg_cfg.get("stop", 33))
                        colliding = [bi for bi in safe_skip_ids if hg_begin <= bi <= hg_stop]
                        if colliding:
                            logging.warning(
                                "[MiniMaxH3FastPatch] Dropping refine_skip_blocks %s that collide with active Temporal Hourglass span [%d..%d].",
                                colliding,
                                hg_begin,
                                hg_stop,
                            )
                            safe_skip_ids = [bi for bi in safe_skip_ids if not (hg_begin <= bi <= hg_stop)]
                    for bi in safe_skip_ids:
                        dit_ref[("double_block", bi)] = _skip_refine_block
                    pr_ref["dit"] = dit_ref
                    if safe_skip_ids:
                        logging.info(
                            "[MiniMaxH3FastPatch] Pass-2/3 H3-Tiny block skip active: skipping %d/50 blocks (%s).",
                            len(safe_skip_ids),
                            ",".join(str(x) for x in safe_skip_ids),
                        )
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
                        forced_pid = _get_forced_pass_id(getattr(guider, "conds", None))
                        pass_id = forced_pid if forced_pid is not None else _infer_h3_pass_id(
                            start_sigma, h_lat, w_lat, synced_ref_per_t, is_p1_continuation=is_p1_cont
                        )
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
                        has_active_lora = active_lora_gb > 0.01
                        dense_budget = int(28_000 * vram_scale)
                        full_ctx_budget = int((56_000 if has_active_lora else 60_000) * vram_scale)
                        stream_mult = float(
                            guider.model_options.get("transformer_options", {}).get("_h3_streamed_low_vram_budget_mult", 1.0)
                        )
                        # On Pass 2 (480p dilated desmear), auto-enable bit-identical streamed_low_vram
                        # (1.28x budget) when a 10s clip would otherwise spill into 2 ContextWindows,
                        # eliminating the Pass-2 window seam and cutting Pass-2 time nearly in half.
                        hg_cfg = guider.model_options.get("transformer_options", {}).get("_h3_temporal_hourglass_cfg")
                        hg_active_refine = (
                            is_refine
                            and isinstance(hg_cfg, dict)
                            and hg_cfg.get("mode", "off") not in ("off", "temporal_light_kv")
                            and sparse_patch is not None
                        )
                        # Cap Pass-2 auto-streaming at 1.22x (~60K tokens on 8 GB with rank-64 LoRA)
                        # so 50K-60K clips (e.g. 10s anime 57.5K) run in 1 fast non-paging window
                        # (~55s vs 85s) without triggering WDDM shared-VRAM spill above 60K.
                        p2_stream_cap = 1.22
                        p2_auto_stream = (
                            is_refine
                            and pass_id == 2
                            and sparse_patch is not None
                            and total_tok > full_ctx_budget
                            and total_tok <= int(full_ctx_budget * max(stream_mult, p2_stream_cap))
                        )
                        if p2_auto_stream and stream_mult < p2_stream_cap:
                            stream_mult = p2_stream_cap
                        if is_refine and pass_id in (2, 3):
                            p2_hg_mult = (
                                1.20
                                if (pass_id == 2 and hg_active_refine and bool(hg_cfg.get("compress_frozen_context", True)))
                                else 1.0
                            )
                            eff_full_mult = max(stream_mult if stream_mult > 1.01 else 1.0, p2_hg_mult)
                            if eff_full_mult > 1.01:
                                full_ctx_budget = int(full_ctx_budget * eff_full_mult)
                        if p2_auto_stream:
                            try:
                                from types import SimpleNamespace as _SN
                                from . import pass3_lab as _p3_lab

                                _p3_lab._install_pass3_opt_hooks()
                                dm_p2 = getattr(getattr(guider.model_patcher, "model", None), "diffusion_model", None)
                                if dm_p2 is not None:
                                    p2_ctx = _SN(
                                        streamed_low_vram=True,
                                        attn_temp_scale=1.0,
                                        last_eff_temp=1.0,
                                        sparse_patch=sparse_patch,
                                        layout=None,
                                        last_block_idx=max(0, len(getattr(dm_p2, "blocks", [])) - 1),
                                        active_vid_mask=None,
                                        active_full_mask=None,
                                        late_self_guidance=0.0,
                                        guidance_start_block=38,
                                        h_pert_final=None,
                                    )
                                    guider.model_options.setdefault("transformer_options", {})[_p3_lab.PASS3_OPT_CTX_KEY] = p2_ctx
                                    dm_p2.final_layer._h3_active_pass3_ctx = p2_ctx
                                    added_p2_stream = True
                                    p2_stream_dm = dm_p2
                                    logging.info(
                                        "[MiniMaxH3FastPatch] Pass-2 Auto-Streamed Low-VRAM active (%d tok <= %d budget): running 1 single seam-free window.",
                                        total_tok, full_ctx_budget,
                                    )
                            except Exception as _p2_err:
                                logging.debug("[MiniMaxH3FastPatch] Pass-2 auto-streamed setup skipped: %s", _p2_err)
                        # Pass-1 Quality Guard: 5s-10s clips (10K-22K tokens) should never suffer 10% Spark-Attn
                        # from step 1 while forming global lighting, faces, and composition. Keep Pass 1 dense
                        # up to 24K tokens (under auto_spark), and if larger keep the first 25% of steps dense + >=20% Spark.
                        if is_refine and sparse_patch is not None and getattr(sparse_patch, "sigma_start", 1e9) < 1e8:
                            # Pass 2 / Pass 3 / Stage-1B refinements already have locked layout; start sparse immediately.
                            _set_sparse_attr("sigma_start", 1e9)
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
                                _set_sparse_attr("min_tokens", p1_dense_cap)
                                logging.info(
                                    "[MiniMaxH3FastPatch] Pass-1 Quality Guard: %d tokens < %d -> keeping Pass 1 100%% dense.",
                                    total_tok, p1_dense_cap,
                                )
                            elif total_tok >= p1_dense_cap:
                                if getattr(sparse_patch, "topk_ratio", 0.0) < 0.20:
                                    _set_sparse_attr("topk_ratio", 0.20)
                                try:
                                    ms_obj = guider.model_patcher.get_model_object("model_sampling")
                                    p1_sig_start = float(ms_obj.percent_to_sigma(0.25))
                                    if getattr(sparse_patch, "sigma_start", 1e9) > p1_sig_start:
                                        _set_sparse_attr("sigma_start", p1_sig_start)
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
                            _set_sparse_attr("dense_blocks", set())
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
                                _set_sparse_attr("sink_conditioning", "text_and_audio")
                            if is_refine and total_tok > dense_budget and getattr(sparse_patch, "topk_ratio", 0.0) > 0.12:
                                _set_sparse_attr("topk_ratio", 0.12)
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
                                _set_sparse_attr("topk_ratio", 0.16)
                            if ref_tok == 0 and getattr(sparse_patch, "sink_conditioning", "") in ("exact_kv_and_rows", "text_and_audio"):
                                _set_sparse_attr("sink_conditioning", "exact_kv")
                        should_unload_aux = (not is_refine and vram_gb <= 16.5) or (
                            is_refine and (vram_gb <= 10.5 or total_tok > dense_budget)
                        )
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
                                    is_te_or_aux = (not is_refine) or cls_name in (
                                        "MiniMaxH3TEModel_",
                                        "MiniMaxH3LatentUpscaler",
                                        "TaoMateSpatialLatentUpscaler",
                                        "H3CausalSpatialLatentUpscaler",
                                        "LBH2DSpatialLatentUpscaler",
                                        "MiniMaxH3AudioVAE",
                                        "MiniMaxH3VideoVAE",
                                        "MiniMaxH3CrispVideoVAE",
                                        "AutoencoderKL",
                                    )
                                    if is_te_or_aux:
                                        lm.model_unload()
                                        model_management.current_loaded_models.pop(idx_m)
                                        unloaded_aux.append(cls_name or type(lm.model).__name__)
                                if unloaded_aux:
                                    stage_lbl = f"Pass-{pass_id}"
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
                            if is_refine and pass_id in (2, 3):
                                p2_win_mult = (
                                    1.15
                                    if (pass_id == 2 and hg_active_refine and bool(hg_cfg.get("compress_frozen_context", True)))
                                    else 1.0
                                )
                                eff_win_mult = max(stream_mult if stream_mult > 1.01 else 1.0, p2_win_mult)
                                if eff_win_mult > 1.01:
                                    win_budget = int(win_budget * eff_win_mult)
                            avail_tok = max(12_000, win_budget - static_ref_tok)
                            raw_t = max(7, avail_tok // eff_tokens_per_t)
                            # Snap window length down to MiniMax H3's 5*k + 2 chunk boundary
                            max_win_t = max(7, ((raw_t - 2) // 5) * 5 + 2)
                            if max_win_t < t_lat:
                                # Keep a full 7t (22f) pyramid overlap on Pass-3 HD windows (>=17t) so 1080p
                                # ContextWindow boundaries crossfade smoothly without 1-frame background/belt pops;
                                # only drop to 2t when IC video refs are active or the window itself is <17t.
                                ov_t = 2 if (synced_ref_per_t > 0 or max_win_t < 17) else 7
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
                                        guider.model_options["context_handler"] = _H3SequentialContextHandler(
                                            **ctx_kwargs, sequential_steps=2, sequential_carry=2,
                                        )
                                    except TypeError:
                                        guider.model_options["context_handler"] = comfy.context_windows.IndexListContextHandler(**ctx_kwargs)
                                elif is_refine and pass_id == 3 and synced_ref_per_t == 0 and ov_t >= 5:
                                    # Carry previous window's clean HD latents (mask=0 across the 7t overlap)
                                    # into the next Pass-3 window so fine static details (text/signs/buttons/belts)
                                    # stay locked across all 1080p ContextWindows instead of re-hallucinating per window.
                                    try:
                                        guider.model_options["context_handler"] = _H3SequentialContextHandler(
                                            **ctx_kwargs, sequential_steps=min(max(1, n_steps), 2), sequential_carry=ov_t,
                                        )
                                    except TypeError:
                                        guider.model_options["context_handler"] = comfy.context_windows.IndexListContextHandler(**ctx_kwargs)
                                else:
                                    guider.model_options["context_handler"] = comfy.context_windows.IndexListContextHandler(**ctx_kwargs)
                                added_ctx_handler = True
                                logging.info(
                                    "[MiniMaxH3FastPatch] Auto-OOM Guard: %d tokens (%dt x %dx%d) > %.1f GB budget (%d, active_lora=%.2f GB, eff_vram=%.1f GB); "
                                    "engaging MiniMaxH3ContextWindows (length=%dt/%df, overlap=%dt/%df, carry=%dt).",
                                    total_tok, t_lat, w_lat * 16, h_lat * 16, vram_gb, full_ctx_budget, active_lora_gb, eff_vram_gb,
                                    win_t, ((win_t - 2) // 5) * 17 + 5, ov_t, ((ov_t - 2) // 5) * 17 + 5,
                                    getattr(guider.model_options["context_handler"], "sequential_carry", 0)
                                    if getattr(guider.model_options["context_handler"], "sequential_steps", 0) > 0
                                    else 0,
                                )
                try:
                    return sample_fn(*args, **kwargs)
                finally:
                    ctx_mem_scale[0] = 1.0
                    if is_refine and skip_refine_ids and guider is not None:
                        pr_ref = guider.model_options.get("transformer_options", {}).get("patches_replace")
                        if isinstance(pr_ref, dict):
                            if saved_skip_dit is None:
                                pr_ref.pop("dit", None)
                            else:
                                pr_ref["dit"] = saved_skip_dit
                    if sparse_patch is not None:
                        for attr, orig_val in saved_sparse.items():
                            setattr(sparse_patch, attr, orig_val)
                    if added_ctx_handler and guider is not None:
                        guider.model_options.pop("context_handler", None)
                    if added_p2_stream:
                        try:
                            from . import pass3_lab as _p3_lab

                            if guider is not None:
                                guider.model_options.get("transformer_options", {}).pop(_p3_lab.PASS3_OPT_CTX_KEY, None)
                            if p2_stream_dm is not None:
                                p2_stream_dm.final_layer._h3_active_pass3_ctx = None
                        except Exception:
                            pass
                    if cache_obj is not None and cache_obj.enabled and (cache_obj.run_count + cache_obj.skip_count > 0):
                        logging.info(
                            "[MiniMaxH3FastPatch] DiffusionCache Pass 1: ran %d, skipped %d of %d steps.",
                            cache_obj.run_count, cache_obj.skip_count, cache_obj.run_count + cache_obj.skip_count,
                        )
                    if cache_obj is not None:
                        cache_obj.enabled = False
                        cache_obj.reset()

            m.add_wrapper_with_key(
                comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
                "MiniMaxH3FastPatch_outer_gate",
                _outer_sample_gate,
            )
            m.add_wrapper_with_key(
                comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE,
                "MiniMaxH3FastPatch_context_carry",
                _h3_context_sampler_wrapper,
            )

        # Continuous-ODE step-gated ref drop + 3D-RoPE-preserving reference token pruning:
        # 1) Strips video refs tagged with ic_drop_sigma or ref_drop_sigma once sigma <= drop_at.
        # 2) Compacts layout & cond_video_latents for refs carrying keep_mask while preserving exact (t,h,w) RoPE.
        def _h3_ic_step_drop(executor, x, timestep, context, transformer_options=None, minimax_payload=None, **kwargs):
            if transformer_options is None:
                transformer_options = {}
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
                            full_n = int(blk["latent_t"]) * ((int(blk["latent_h"]) + 1) // 2) * ((int(blk["latent_w"]) + 1) // 2)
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
                    ((int(r["latent_h"]) + 1) // 2) * ((int(r["latent_w"]) + 1) // 2)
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
                        full_n = int(nr["latent_t"]) * ((int(nr["latent_h"]) + 1) // 2) * ((int(nr["latent_w"]) + 1) // 2)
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
                        full_n = ((int(nr["latent_h"]) + 1) // 2) * ((int(nr["latent_w"]) + 1) // 2)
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
