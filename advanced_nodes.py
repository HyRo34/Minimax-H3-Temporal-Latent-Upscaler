"""Optional/advanced MiniMax H3 nodes: OpenRegenerate-IC Prep, Layout Guidance (SLG/APG-CFG), and Self-Lift."""
import logging
import math

import torch
import torch.nn.functional as F
from comfy import model_management
import comfy.conds
import comfy.patcher_extension
from comfy.nested_tensor import NestedTensor
from comfy_api.latest import io

from .helpers import (
    CATEGORY,
    _audio,
    _latent_norm_preserving_unsharp,
    _parse_block_indices,
    _reencode_hd_refs_and_keyframes,
    _video,
)
from .bypass_lora import (
    _H3_LAST_PASS1_AREA,
    _get_active_pass_context,
    _h3_bypass_gate_wrapper,
)
from . import probes as _probes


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
        hi_res_kfs, hi_res_img_refs, _ = _reencode_hd_refs_and_keyframes(
            conditioning,
            vae,
            tgt_px_w,
            tgt_px_h,
            first_frame=first_frame,
            last_frame=last_frame,
            ref_image_3=ref_image_3,
            include_img_refs=(ref_mode != "replace"),
            log_prefix="[MiniMaxH3ICUpscaleCondition]",
        )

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

        import comfy.sampler_helpers
        import comfy.samplers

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
        to = dict(m.model_options.get("transformer_options") or {})
        to["_h3_layout_guidance_band"] = (s_lo, s_hi)
        m.model_options["transformer_options"] = to
        m.set_model_sampler_post_cfg_function(_post_cfg)
        return io.NodeOutput(m)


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


def _resize_face_prob_to_latent(
    face_map: torch.Tensor | None,
    t_len: int,
    h_lat: int,
    w_lat: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Resize Pass-1 Block-28 face logits `[T_p, R, C]` -> `[1, 1, t_len, h_lat, w_lat]` prob in `[0, 1]`."""
    if face_map is None or not torch.is_tensor(face_map) or face_map.ndim != 3:
        return None
    probs = torch.sigmoid(face_map.detach().to(device=device, dtype=torch.float32))
    probs_5d = probs.unsqueeze(0).unsqueeze(0)
    if probs_5d.shape[2:] != (t_len, h_lat, w_lat):
        probs_5d = F.interpolate(probs_5d, size=(t_len, h_lat, w_lat), mode="trilinear", align_corners=False)
    return probs_5d.clamp(0.0, 1.0)


def _build_spatial_sigma_mask(
    ref_v: torch.Tensor,
    *,
    bg_sigma_scale: float = 0.85,
    face_map: torch.Tensor | None = None,
    existing_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build a 3-level `2x2`-patch-aligned spatial sigma multiplier `[1, 1, T, H, W]` for Pass 3.

    Hero tokens (Block-28 faces + active foreground motion) -> `1.0`, 1-patch transition ring -> midpoint,
    calm static background -> `bg_sigma_scale`. Carried `existing_mask == 0` frames stay `0.0` bit-for-bit.
    """
    dev = ref_v.device
    ref_f = ref_v.detach().float()
    _, _, t_len, h_lat, w_lat = ref_f.shape
    bg_s = float(max(0.50, min(1.0, bg_sigma_scale)))
    ph, pw = max(1, (h_lat + 1) // 2), max(1, (w_lat + 1) // 2)

    hero_patch = torch.zeros((1, 1, t_len, ph, pw), device=dev, dtype=torch.float32)
    if t_len >= 2:
        ref_std = ref_f.std().clamp_min(1e-4)
        diff_t = torch.zeros((1, 1, t_len, h_lat, w_lat), device=dev, dtype=torch.float32)
        step_d = (ref_f[:, :, 1:] - ref_f[:, :, :-1]).pow(2).mean(dim=1, keepdim=True).sqrt() / ref_std
        diff_t[:, :, 1:] = torch.maximum(diff_t[:, :, 1:], step_d)
        diff_t[:, :, :-1] = torch.maximum(diff_t[:, :, :-1], step_d)
        pad_h, pad_w = ph * 2 - h_lat, pw * 2 - w_lat
        if pad_h > 0 or pad_w > 0:
            diff_t = F.pad(diff_t, (0, pad_w, 0, pad_h), mode="replicate")
        d_patch = F.avg_pool2d(diff_t.reshape(t_len, 1, ph * 2, pw * 2), kernel_size=2, stride=2).reshape(1, 1, t_len, ph, pw)
        med = d_patch.median().clamp_min(0.06)
        thr = torch.maximum(med * 2.0, torch.tensor(0.20, device=dev, dtype=torch.float32))
        hero_patch = torch.maximum(hero_patch, (d_patch >= thr).float())

    f_prob = _resize_face_prob_to_latent(face_map, t_len, ph, pw, dev)
    if f_prob is not None:
        hero_patch = torch.maximum(hero_patch, (f_prob >= 0.40).float())

    hp_2d = hero_patch.reshape(t_len, 1, ph, pw)
    core_2d = F.max_pool2d(hp_2d, kernel_size=3, stride=1, padding=1)
    ring_2d = F.max_pool2d(core_2d, kernel_size=3, stride=1, padding=1)
    mid_s = round(0.5 * (1.0 + bg_s), 4)
    m_patch = torch.full_like(core_2d, bg_s)
    m_patch = torch.where(ring_2d > 0.5, torch.full_like(m_patch, mid_s), m_patch)
    m_patch = torch.where(core_2d > 0.5, torch.ones_like(m_patch), m_patch)
    m_lat = m_patch.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)[..., :h_lat, :w_lat]
    m_lat = m_lat.reshape(1, 1, t_len, h_lat, w_lat)

    if existing_mask is not None and torch.is_tensor(existing_mask):
        em = existing_mask.to(device=dev, dtype=torch.float32)
        while em.ndim < 5:
            em = em.unsqueeze(0)
        if em.shape[2] == t_len:
            if em.shape[-2:] != (h_lat, w_lat):
                em = F.interpolate(em[:, :1], size=(t_len, h_lat, w_lat), mode="nearest")
            else:
                em = em[:, :1]
            m_lat = m_lat * em.clamp(0.0, 1.0)
    return m_lat


def _apply_freq_split_anchor(
    x0_v: torch.Tensor,
    x_ref_v: torch.Tensor,
    *,
    low_scale: float = 0.50,
    high_scale: float = 1.15,
    cutoff: float = 0.25,
    order: int = 2,
    preserve_norm: bool = True,
    mask_v: torch.Tensor | None = None,
    temporal_stab: float = 0.0,
    face_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Guidance-free FreSca for Pass 3: split `x0_hat - x_ref` in 2D spatial FFT with a smooth radial Butterworth filter.

    Damps low-frequency layout/wall/color drift (`low_scale`) while preserving or boosting high-frequency
    micro-detail (`high_scale`), optionally applies motion- & face-gated bilateral temporal stabilization on
    the residual (`temporal_stab`), restores per-token 24-D L2 norm to stay on H3's VAE manifold, and keeps
    carried `mask == 0` frames bit-for-bit untouched.
    """
    t_stab = float(max(0.0, min(0.75, temporal_stab)))
    if abs(float(low_scale) - 1.0) < 1e-6 and abs(float(high_scale) - 1.0) < 1e-6 and t_stab <= 1e-4:
        return x0_v
    if x0_v.ndim != 5 or x_ref_v.shape != x0_v.shape:
        return x0_v

    dev = x0_v.device
    t_len, h_lat, w_lat = int(x0_v.shape[2]), int(x0_v.shape[-2]), int(x0_v.shape[-1])
    x0_f = x0_v.float()
    ref_f = x_ref_v.to(device=dev, dtype=torch.float32)
    delta = x0_f - ref_f

    if abs(float(low_scale) - 1.0) >= 1e-6 or abs(float(high_scale) - 1.0) >= 1e-6:
        fy = torch.fft.fftfreq(h_lat, device=dev, dtype=torch.float32)
        fx = torch.fft.rfftfreq(w_lat, device=dev, dtype=torch.float32)
        radius = torch.sqrt(fy[:, None].square() + fx[None, :].square())
        r_cut = max(1e-4, float(cutoff))
        lp = 1.0 / (1.0 + (radius / r_cut).pow(2.0 * max(1, int(order))))
        gain = float(low_scale) * lp + float(high_scale) * (1.0 - lp)
        gain = gain.view(1, 1, 1, h_lat, fx.shape[0])
        delta_fft = torch.fft.rfft2(delta, dim=(-2, -1))
        delta_filt = torch.fft.irfft2(delta_fft * gain, s=(h_lat, w_lat), dim=(-2, -1))
    else:
        delta_filt = delta

    if t_stab > 1e-4 and t_len >= 3:
        ref_std = ref_f.std().clamp_min(1e-4)
        face_gate = None
        f_prob = _resize_face_prob_to_latent(face_map, t_len, h_lat, w_lat, dev)
        if f_prob is not None:
            face_gate = (1.0 - ((f_prob - 0.30) / 0.30).clamp(0.0, 1.0))

        acc_num = delta_filt.clone()
        acc_den = torch.ones((1, 1, t_len, h_lat, w_lat), device=dev, dtype=torch.float32)
        neighbors = [(-1, 1.0, 0.16), (1, 1.0, 0.16)]
        if t_len >= 7:
            neighbors.extend([(-5, 0.85, 0.20), (5, 0.85, 0.20)])
        for off, rel_w, tau in neighbors:
            if abs(off) >= t_len:
                continue
            if off < 0:
                src_s = slice(0, t_len + off)
                dst_s = slice(-off, t_len)
            else:
                src_s = slice(off, t_len)
                dst_s = slice(0, t_len - off)
            diff_k = (ref_f[:, :, dst_s] - ref_f[:, :, src_s]).pow(2).mean(dim=1, keepdim=True).sqrt() / ref_std
            w_k = torch.exp(-0.5 * (diff_k / tau).square())
            w_k = torch.where(diff_k > (tau * 1.75), torch.zeros_like(w_k), w_k)
            w_k = w_k * (t_stab * rel_w)
            if face_gate is not None:
                w_k = w_k * face_gate[:, :, dst_s]
            acc_num[:, :, dst_s] = acc_num[:, :, dst_s] + w_k * delta_filt[:, :, src_s]
            acc_den[:, :, dst_s] = acc_den[:, :, dst_s] + w_k
        delta_filt = acc_num / acc_den.clamp_min(1e-6)

    out = ref_f + delta_filt

    if preserve_norm:
        tgt_norm = x0_f.pow(2).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
        cur_norm = out.pow(2).sum(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
        ratio = (tgt_norm / cur_norm).clamp(0.90, 1.12)
        out = out * ratio

    if mask_v is not None:
        m = mask_v.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
        while m.ndim < out.ndim:
            m = m.unsqueeze(0)
        if m.shape[2] == out.shape[2]:
            out = out * m + x0_f * (1.0 - m)

    return out.to(dtype=x0_v.dtype)


class MiniMaxH3Pass3FreqAnchor(io.ComfyNode):
    """Zero-NFE Guidance-Free FreSca: Frequency-Split Pass-3 Anchor locking low-freq geometry while boosting detail."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3Pass3FreqAnchor",
            display_name="MiniMax H3 Pass-3 Frequency Anchor (FreSca)",
            category=CATEGORY,
            description=(
                "Splits Pass-3 predicted update (x0_hat - x_in) into spatial low/high frequencies via 2D radial "
                "Butterworth FFT. Damps low-frequency wall/sign/color drift while preserving or boosting micro-detail "
                "with 24-D per-token norm preservation. Zero extra NFEs (<10 ms/step), CFG=1 & ContextWindow safe."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "mode",
                    options=["off", "freq_split"],
                    default="off",
                    tooltip="off: bypass bit-for-bit; freq_split: apply radial Butterworth low/high anchoring on Pass 3.",
                ),
                io.Float.Input(
                    "low_scale",
                    default=0.50,
                    min=0.0,
                    max=1.5,
                    step=0.05,
                    tooltip="Multiplier on low-frequency spatial delta (< cutoff). 0.45-0.60 locks background geometry/color to the upscaled Pass-2 latent.",
                ),
                io.Float.Input(
                    "high_scale",
                    default=1.15,
                    min=0.5,
                    max=2.0,
                    step=0.05,
                    tooltip="Multiplier on high-frequency spatial delta (> cutoff). 1.10-1.30 preserves/boosts fine skin, hair, fabric, and edge micro-detail.",
                ),
                io.Float.Input(
                    "cutoff",
                    default=0.25,
                    min=0.05,
                    max=0.50,
                    step=0.01,
                    tooltip="Normalized 2D spatial frequency cutoff (Nyquist = 0.50). 0.22-0.28 cleanly separates macro layout from micro-texture.",
                ),
                io.Int.Input(
                    "butterworth_order",
                    default=2,
                    min=1,
                    max=6,
                    step=1,
                    optional=True,
                    tooltip="Butterworth filter steepness (2 = smooth roll-off with zero spatial ringing).",
                ),
                io.Boolean.Input(
                    "preserve_norm",
                    default=True,
                    optional=True,
                    tooltip="Restore per-token 24-D L2 norm toward x0_hat (clamped [0.90, 1.12]) to prevent H3 VAE off-manifold string/hair artifacts.",
                ),
                io.Float.Input(
                    "min_sigma",
                    default=0.20,
                    min=0.0,
                    max=0.95,
                    step=0.01,
                    optional=True,
                    tooltip="Skip frequency anchoring below this sigma (keeps very low-sigma refinement steps untouched if desired).",
                ),
                io.Float.Input(
                    "temporal_stab",
                    default=0.25,
                    min=0.0,
                    max=0.60,
                    step=0.05,
                    optional=True,
                    tooltip="3D bilateral temporal stabilization on calm Pass-3 residual delta (same-VAE-phase t+/-5 + static t+/-1, zero on moving/face tokens; 0.0 = off, 0.25-0.35 = anti-boil).",
                ),
                io.Float.Input(
                    "bg_sigma_scale",
                    default=0.84,
                    min=0.50,
                    max=1.00,
                    step=0.02,
                    optional=True,
                    tooltip="Per-token spatial sigma multiplier for calm backgrounds via MiniMax-H3 native AdaLN rows_t (1.0 = uniform; 0.84 at s=0.64 runs faces/motion at s=0.64 and calm signs/walls at s=0.538 with zero raw-upscaler blur).",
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
        mode="off",
        low_scale=0.50,
        high_scale=1.15,
        cutoff=0.25,
        butterworth_order=2,
        preserve_norm=True,
        min_sigma=0.20,
        temporal_stab=0.25,
        bg_sigma_scale=0.84,
    ):
        t_stab = float(max(0.0, min(0.60, temporal_stab)))
        bg_scale = float(max(0.50, min(1.00, bg_sigma_scale)))
        spatial_active = (abs(float(low_scale) - 1.0) >= 1e-6 or abs(float(high_scale) - 1.0) >= 1e-6)
        if mode == "off" or (not spatial_active and t_stab <= 1e-4 and bg_scale >= 0.999):
            return io.NodeOutput(model)

        lo_s = float(low_scale)
        hi_s = float(high_scale)
        r_cut = float(cutoff)
        bw_ord = int(butterworth_order)
        keep_norm = bool(preserve_norm)
        s_min = float(min_sigma)

        ref_stack = []
        logged_steps = set()
        logged_spatial = set()

        def _extract_vid_tensor(obj, lat_shapes=None):
            if obj is None:
                return None
            if isinstance(obj, NestedTensor):
                parts = obj.unbind()
                return parts[0] if parts and torch.is_tensor(parts[0]) and parts[0].ndim == 5 else None
            if torch.is_tensor(obj) and obj.ndim == 5:
                return obj
            if (
                torch.is_tensor(obj)
                and obj.ndim == 3
                and lat_shapes
                and len(lat_shapes) >= 1
                and len(lat_shapes[0]) == 5
            ):
                v_shape = tuple(int(d) for d in lat_shapes[0])
                vid_n = math.prod(v_shape[1:])
                if obj.shape[2] >= vid_n:
                    return obj[:, :, :vid_n].reshape(v_shape)
            return None

        def _outer_ref_capture(sample_fn, *args, **kwargs):
            latent_image = kwargs.get("latent_image")
            if latent_image is None and len(args) > 1:
                latent_image = args[1]
            sigmas = kwargs.get("sigmas")
            if sigmas is None and len(args) > 3:
                sigmas = args[3]
            denoise_mask = kwargs.get("denoise_mask")
            if denoise_mask is None and len(args) > 4:
                denoise_mask = args[4]
            lat_shapes = kwargs.get("latent_shapes")
            ref_v = _extract_vid_tensor(latent_image, lat_shapes)
            mask_v = _extract_vid_tensor(denoise_mask, lat_shapes)

            p_entry = _probes.get_pass1_probes()
            face_full = p_entry.get("face_map") if isinstance(p_entry, dict) else None
            if torch.is_tensor(face_full) and face_full.ndim == 3:
                face_full = face_full.detach().to(device="cpu", dtype=torch.float32).contiguous()
            else:
                face_full = None

            first_sigma = None
            if torch.is_tensor(sigmas) and sigmas.numel() > 0:
                first_sigma = float(sigmas.flatten()[0].item())

            entry = (
                ref_v.detach().to(device="cpu", dtype=torch.float16).contiguous() if ref_v is not None else None,
                mask_v.detach().to(device="cpu", dtype=torch.float16).contiguous() if mask_v is not None else None,
                face_full,
                first_sigma,
            )
            ref_stack.append(entry)
            logged_steps.clear()
            logged_spatial.clear()
            try:
                return sample_fn(*args, **kwargs)
            finally:
                ref_stack.pop()

        def _slice_for_window(tensor_5d, target_t, context_window):
            if tensor_5d is None:
                return None
            if int(tensor_5d.shape[2]) == int(target_t):
                return tensor_5d
            idx_list = getattr(context_window, "index_list", None) if context_window is not None else None
            if idx_list and len(idx_list) == int(target_t):
                idx_t = torch.tensor(idx_list, dtype=torch.long, device=tensor_5d.device)
                return tensor_5d.index_select(2, idx_t)
            return None

        def _slice_face_for_window(face_3d, full_t, target_t, context_window):
            if face_3d is None or full_t <= 0 or target_t <= 0:
                return None
            f_full = F.interpolate(
                face_3d.unsqueeze(0).unsqueeze(0),
                size=(full_t, int(face_3d.shape[1]), int(face_3d.shape[2])),
                mode="trilinear",
                align_corners=False,
            )[0, 0]
            if full_t == target_t:
                return f_full
            idx_list = getattr(context_window, "index_list", None) if context_window is not None else None
            if idx_list and len(idx_list) == int(target_t):
                idx_t = torch.tensor(idx_list, dtype=torch.long, device=f_full.device)
                return f_full.index_select(0, idx_t)
            return None

        def _apply_model_spatial_sigma(executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options={}, **kwargs):
            if bg_scale >= 0.999 or not ref_stack:
                return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
            pass_id, _ = _get_active_pass_context()
            if pass_id != 3:
                return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
            sig_val = float(t.flatten()[0].item()) if torch.is_tensor(t) else float(t)
            ref_full, mask_full, face_full, first_sigma = ref_stack[-1]
            if ref_full is None or sig_val < max(s_min, 0.35):
                return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
            if first_sigma is not None and abs(sig_val - first_sigma) > 1e-3:
                return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)

            lat_shapes = kwargs.get("latent_shapes")
            ctx_win = (transformer_options or {}).get("context_window")
            x_vid = _extract_vid_tensor(x, lat_shapes)
            if x_vid is None:
                return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
            ref_win = _slice_for_window(ref_full, x_vid.shape[2], ctx_win)
            if ref_win is None or ref_win.shape != x_vid.shape:
                return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)

            ref_win_dev = ref_win.to(device=x_vid.device, dtype=x_vid.dtype)
            exist_dm = kwargs.get("denoise_mask")
            exist_vid_dm = _extract_vid_tensor(exist_dm, lat_shapes) if exist_dm is not None else None
            if exist_vid_dm is None and mask_full is not None:
                exist_vid_dm = _slice_for_window(mask_full, x_vid.shape[2], ctx_win)
            face_win = _slice_face_for_window(face_full, int(ref_full.shape[2]), int(x_vid.shape[2]), ctx_win)

            m_eff = _build_spatial_sigma_mask(
                ref_win_dev,
                bg_sigma_scale=bg_scale,
                face_map=face_win,
                existing_mask=exist_vid_dm,
            )
            if exist_vid_dm is not None:
                em = exist_vid_dm.to(device=x_vid.device, dtype=torch.float32)
                while em.ndim < 5:
                    em = em.unsqueeze(0)
                non_carry = (em[:, :1] > 0.5).to(dtype=torch.float32)
                mix_w = torch.where(non_carry > 0.5, m_eff, torch.ones_like(m_eff))
            else:
                mix_w = m_eff
            x_vid_mixed = (mix_w * x_vid.float() + (1.0 - mix_w) * ref_win_dev.float()).to(dtype=x_vid.dtype)

            x_new = x
            if isinstance(x, NestedTensor):
                x_parts = list(x.unbind())
                x_parts[0] = x_vid_mixed
                x_new = NestedTensor(tuple(x_parts))
            elif torch.is_tensor(x) and x.ndim == 3 and lat_shapes and len(lat_shapes[0]) == 5:
                vid_n = math.prod(int(d) for d in lat_shapes[0][1:])
                x_new = x.clone()
                x_new[:, :, :vid_n] = x_vid_mixed.reshape(x.shape[0], 1, vid_n)
            elif torch.is_tensor(x) and x.ndim == 5:
                x_new = x_vid_mixed

            new_kw = dict(kwargs)
            new_kw["denoise_mask"] = m_eff.to(device=x_vid.device, dtype=torch.float32)
            s_key = (round(sig_val, 3), int(x_vid.shape[2]))
            if s_key not in logged_spatial:
                logged_spatial.add(s_key)
                hero_pct = float((m_eff >= 0.99).float().mean().item() * 100.0)
                logging.info(
                    "[MiniMaxH3Pass3FreqAnchor] Spatial per-token sigma active: hero=%.3f (%.1f%% tokens), bg=%.3f (scale=%.2f, zero raw-upscaler blend).",
                    sig_val, hero_pct, sig_val * bg_scale, bg_scale,
                )
            return executor(x_new, t, c_concat, c_crossattn, control, transformer_options, **new_kw)

        def _post_cfg(args):
            if not ref_stack:
                return args["denoised"]
            pass_id, _ = _get_active_pass_context()
            if pass_id != 3:
                return args["denoised"]
            sigma_t = args["sigma"]
            sig_val = float(sigma_t.flatten()[0].item()) if torch.is_tensor(sigma_t) else float(sigma_t)
            if sig_val < s_min:
                return args["denoised"]

            ref_full, mask_full, face_full, _ = ref_stack[-1]
            if ref_full is None:
                return args["denoised"]

            base_out = args["denoised"]
            m_opts = args.get("model_options") or {}
            ctx_win = (m_opts.get("transformer_options") or {}).get("context_window")
            m_obj = args.get("model")
            lat_shapes = getattr(m_obj, "latent_shapes", None)

            # Check if sequential carry attached a per-window mask in model_conds
            active_mask = None
            cond_list = args.get("cond")
            if isinstance(cond_list, (list, tuple)):
                for c_item in cond_list:
                    mc = c_item.get("model_conds") if isinstance(c_item, dict) else None
                    if isinstance(mc, dict) and "denoise_mask" in mc:
                        dm_obj = mc["denoise_mask"]
                        dm_t = getattr(dm_obj, "cond", None)
                        if torch.is_tensor(dm_t):
                            active_mask = _extract_vid_tensor(dm_t, lat_shapes)
                            break

            def _process_vid(x0_v):
                ref_win = _slice_for_window(ref_full, x0_v.shape[2], ctx_win)
                if ref_win is None or ref_win.shape != x0_v.shape:
                    return x0_v
                m_win = active_mask
                if m_win is None and mask_full is not None:
                    m_win = _slice_for_window(mask_full, x0_v.shape[2], ctx_win)
                elif m_win is not None and int(m_win.shape[2]) != int(x0_v.shape[2]):
                    m_win = _slice_for_window(m_win, x0_v.shape[2], ctx_win)
                face_win = _slice_face_for_window(face_full, int(ref_full.shape[2]), int(x0_v.shape[2]), ctx_win)
                out_v = _apply_freq_split_anchor(
                    x0_v,
                    ref_win,
                    low_scale=lo_s,
                    high_scale=hi_s,
                    cutoff=r_cut,
                    order=bw_ord,
                    preserve_norm=keep_norm,
                    mask_v=m_win,
                    temporal_stab=t_stab,
                    face_map=face_win,
                )
                step_key = round(sig_val, 3)
                if step_key not in logged_steps:
                    logged_steps.add(step_key)
                    d_rms = float((x0_v.float() - ref_win.to(x0_v.device, torch.float32)).pow(2).mean().sqrt().item())
                    logging.info(
                        "[MiniMaxH3Pass3FreqAnchor] Pass-3 FreSca sigma=%.3f low=%.2f high=%.2f cut=%.2f t_stab=%.2f norm=%s delta_rms=%.3f (T=%d).",
                        sig_val, lo_s, hi_s, r_cut, t_stab, keep_norm, d_rms, int(x0_v.shape[2]),
                    )
                return out_v

            if isinstance(base_out, NestedTensor):
                parts = list(base_out.unbind())
                if parts and torch.is_tensor(parts[0]) and parts[0].ndim == 5:
                    parts[0] = _process_vid(parts[0])
                    return NestedTensor(tuple(parts))
                return base_out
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
                    x0_v = base_out[:, :, :vid_n].reshape(v_shape)
                    out_v = _process_vid(x0_v)
                    out = base_out.clone()
                    out[:, :, :vid_n] = out_v.reshape(base_out.shape[0], 1, vid_n)
                    return out
            if torch.is_tensor(base_out) and base_out.ndim == 5:
                return _process_vid(base_out)
            return base_out

        m = model.clone()
        m.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
            "MiniMaxH3_bypass_lora_gate",
            _h3_bypass_gate_wrapper,
        )
        m.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
            "MiniMaxH3Pass3FreqAnchor_ref",
            _outer_ref_capture,
        )
        if bg_scale < 0.999:
            m.add_wrapper_with_key(
                comfy.patcher_extension.WrappersMP.APPLY_MODEL,
                "MiniMaxH3Pass3FreqAnchor_spatial_sigma",
                _apply_model_spatial_sigma,
            )
        m.set_model_sampler_post_cfg_function(_post_cfg)
        return io.NodeOutput(m)
