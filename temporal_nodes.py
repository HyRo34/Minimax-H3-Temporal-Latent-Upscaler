"""Core MiniMax H3 temporal upscaling, motion window crop/merge, schedule, DMAD sampler, VAE decode, and spatial loader nodes."""
import gc
from itertools import accumulate
import json
import logging
import math
from pathlib import Path

import folder_paths
import torch
import torch.nn.functional as F
from comfy import model_management
from comfy.nested_tensor import NestedTensor
from comfy_api.latest import io

from . import timeline as _timeline
from .helpers import (
    CATEGORY,
    TEMPORAL_MODELS,
    _audio,
    _estimate_pass2_tokens,
    _latent_norm_preserving_unsharp,
    _pick_default_temporal_checkpoint,
    _reencode_hd_refs_and_keyframes,
    _remap_audio_latent_between_holds,
    _resolve_decimator_checkpoint,
    _resolve_folder_file,
    _resolve_spatial_checkpoint,
    _spatial_checkpoint_options,
    _stretch_audio_latent,
    _target_latent_hw,
    _video,
)
from .motion import (
    _apply_block_mask,
    _auto_adaptive_block_dilations,
    _auto_block_metrics,
    _auto_motion_windows,
    _block_holds,
    _block_initialize,
    _parse_manual_ranges,
    _parse_rf_steps,
    compute_spatial_motion_grid,
)
from . import probes as _probes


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
        models = [
            name for name in folder_paths.get_filename_list(TEMPORAL_MODELS)
            if "decimator" not in name.lower()
        ]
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
                    tooltip="Spatial upscaler used when spatial_scale > 1.0 (e.g. H3-Causal-Upsampler/model.safetensors, TaoMate-RefVSR-upsampler.safetensors, or minimax_h3_latent_upscaler_3d_fp16.safetensors in models/latent_upscale_models/). 'auto' prefers H3-Causal > TaoMate > LBH 3D and falls back to checkpoint.",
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
                io.Combo.Input(
                    "spatial_motion_mask",
                    options=["off", "soft_lock", "hard_lock"],
                    default="off",
                    optional=True,
                    tooltip=(
                        "Optional per-cell 3D repaint mask M(t,h,w) inside dilated Pass-2 bursts: "
                        "'off' repaints full dilated frames; 'soft_lock'/'hard_lock' lock static background cells "
                        "(0.15/0.0) while repainting moving foreground + disocclusion halo + faces at 1.0 "
                        "(auto-disabled on camera pans). Pairs with MiniMaxH3TemporalHourglass Frozen-Context compression."
                    ),
                ),
                io.Combo.Input(
                    "pre_decimate",
                    options=[
                        "off",
                        "neural_smart_budget (fast + max quality)",
                        "neural_1x (zero-VAE fast Pass 3)",
                        "neural_cap_2x (balanced)",
                    ],
                    default="off",
                    optional=True,
                    tooltip=(
                        "Zero-VAE neural latent temporal decimation before Pass-3 spatial upscaling "
                        "(uses minimax_h3_latent_decimator_v2_bf16.safetensors in models/h3_temporal_models/). "
                        "'neural_smart_budget' selectively compresses only the lowest-motion dilated blocks so Pass 3 "
                        "never adds extra context windows while keeping the hottest 4x/3x/2x bursts 100% native dilated; "
                        "'neural_cap_2x' caps all bursts at 2x; 'neural_1x' compresses everything to 1x real-time."
                    ),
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
                guide_latent=None, hold_map_override="", ref_image_3=None, rf_steps="auto",
                spatial_motion_mask="off", pre_decimate="off"):
        parsed_rf_steps = _parse_rf_steps(rf_steps)
        video = _video(samples)
        src_audio = _audio(samples)
        world_len = (video.shape[2] - 2) // 5 * 17 + 5
        block_count = (video.shape[2] - 2) // 5 + 1
        extra = (manual_ranges or "").strip()
        p1_probes = _probes.get_pass1_probes(video=video)
        face_map_p1 = p1_probes.get("face_map") if p1_probes is not None else None
        smear_map_p1 = p1_probes.get("smear_map") if p1_probes is not None else None
        upstream_meta = _probes.get_temporal_metadata(video=video, t_steps=int(video.shape[2]))
        global_means = None
        spatial_diff_map = compute_spatial_motion_grid(video)

        detector_note = None
        block_dilations = None
        windows = []
        dilation = 1
        override_holds = None
        passthrough_dilated_holds = None
        pre_dec_note = None
        if isinstance(hold_map_override, str) and hold_map_override.strip().startswith("{"):
            try:
                ov_data = json.loads(hold_map_override)
                if isinstance(ov_data, dict) and ov_data.get("holds"):
                    ov_h = [max(1, int(h)) for h in ov_data["holds"]]
                    if len(ov_h) == world_len:
                        override_holds = ov_h
                        detector_note = f"Hold-map override ({len(ov_h)}f -> {sum(ov_h)}f)."
                    elif sum(ov_h) == world_len and len(ov_h) < world_len and any(h > 1 for h in ov_h):
                        passthrough_dilated_holds = ov_h
            except (json.JSONDecodeError, TypeError, ValueError):
                override_holds = None

        pre_spatial_applied = None  # tuple (target_hw, spatial_name) when H3-Causal runs before decimation
        if (
            passthrough_dilated_holds is not None
            and motion_mode == "off (spatial only)"
            and pre_decimate in (
                "neural_smart_budget (fast + max quality)",
                "neural_1x (zero-VAE fast Pass 3)",
                "neural_cap_2x (balanced)",
            )
        ):
            dec_path, dec_name = _resolve_decimator_checkpoint()
            if dec_path is None:
                logging.warning(
                    "[MiniMaxH3TemporalUpscaler] pre_decimate='%s' requested but no *decimator*.safetensors "
                    "found in ComfyUI/models/h3_temporal_models/; keeping dilated latent.",
                    pre_decimate,
                )
            else:
                from .decimator import compute_pass3_token_budget, load_latent_decimator

                is_smart_budget = "smart_budget" in pre_decimate
                max_dil_keep = 1 if "1x" in pre_decimate else 2
                src_t_before = int(video.shape[2])
                src_f_before = world_len
                dec_dev = model_management.get_torch_device()
                budget_note = ""
                kept_dils = None
                t_budget = None
                dec_model = None
                dst_holds = passthrough_dilated_holds
                sp_scale_pre = float(spatial_scale or 1.0)
                tgt_hw_est = _target_latent_hw(video, sp_scale_pre)
                pre_sp_path, pre_sp_name = (
                    _resolve_spatial_checkpoint(spatial_checkpoint, spatial_scale=sp_scale_pre)
                    if (sp_scale_pre > 1.0 and tgt_hw_est != (int(video.shape[-2]), int(video.shape[-1])))
                    else (None, None)
                )

                def _maybe_pre_upscale_video(vid_in: torch.Tensor) -> torch.Tensor:
                    nonlocal pre_spatial_applied
                    if pre_sp_path is None:
                        return vid_in
                    from .temporal_checkpoint import expand_video, load_resizer

                    sp_resizer = load_resizer(pre_sp_path, dec_dev)
                    vid_up = expand_video(
                        vid_in, vid_in.shape[2], 1.0, pre_sp_path, dec_dev, _timeline,
                        spatial_scale=sp_scale_pre, target_hw=tgt_hw_est, loaded=sp_resizer,
                    )
                    del sp_resizer
                    pre_spatial_applied = (tgt_hw_est, pre_sp_name)
                    return vid_up

                if is_smart_budget:
                    vram_gb = 8.0
                    if dec_dev.type == "cuda" and torch.cuda.is_available():
                        vram_gb = float(torch.cuda.get_device_properties(dec_dev).total_memory) / (1024.0 ** 3)
                    extra_res_gb = 0.0
                    try:
                        extra_res_gb = max(0.0, (float(model_management.extra_reserved_memory()) / (1024.0 ** 3)) - 2.0)
                    except Exception:
                        pass
                    t_budget = compute_pass3_token_budget(
                        len(passthrough_dilated_holds), tgt_hw_est, vram_gb=vram_gb,
                        has_active_lora=True, stream_mult=1.28, extra_reserved_gb=extra_res_gb,
                    )
                    if src_t_before <= t_budget:
                        pre_dec_note = (
                            f"Zero-VAE neural pre-decimate skipped ({src_t_before}t already <= Pass-3 budget {t_budget}t)."
                        )
                        logging.info("[MiniMaxH3TemporalUpscaler] %s", pre_dec_note)
                    else:
                        probe_mults = None
                        n_dec_blks = (len(passthrough_dilated_holds) - 5) // 17
                        sm_map = upstream_meta.get("smear_map") if isinstance(upstream_meta, dict) else None
                        fc_map = upstream_meta.get("face_map") if isinstance(upstream_meta, dict) else None
                        if sm_map is None and fc_map is None:
                            p1_probes = _probes.get_pass1_probes()
                            if isinstance(p1_probes, dict):
                                sm_map = p1_probes.get("smear_map")
                                fc_map = p1_probes.get("face_map")
                        if (sm_map is not None or fc_map is not None) and n_dec_blks > 0:
                            probe_mults = []
                            for pb in range(n_dec_blks):
                                mult_b = 1.0
                                t_a, t_b = pb * 5, (pb + 1) * 5
                                if sm_map is not None and int(sm_map.shape[0]) >= t_b:
                                    sm_q95 = float(torch.quantile(sm_map[t_a:t_b].float().flatten(), 0.95).item())
                                    mult_b += 0.25 * float(torch.sigmoid(torch.tensor(sm_q95 - 1.5)).item())
                                if fc_map is not None and int(fc_map.shape[0]) >= t_b:
                                    fc_q95 = float(torch.quantile(fc_map[t_a:t_b].float().flatten(), 0.95).item())
                                    mult_b += 0.18 * float(torch.sigmoid(torch.tensor(fc_q95 - 1.5)).item())
                                probe_mults.append(mult_b)
                        video_for_dec = _maybe_pre_upscale_video(video)
                        dec_model = load_latent_decimator(dec_path, dec_dev)
                        video, dst_holds, kept_dils = dec_model.decimate_clip_smart_budget(
                            video_for_dec, passthrough_dilated_holds, t_budget=t_budget,
                            run_device=dec_dev, block_priority_mult=probe_mults,
                        )
                        budget_note = f", budget<={t_budget}t, dils={kept_dils}"
                else:
                    video_for_dec = _maybe_pre_upscale_video(video)
                    dec_model = load_latent_decimator(dec_path, dec_dev)
                    video, dst_holds = dec_model.decimate_clip(
                        video_for_dec, passthrough_dilated_holds, max_dilation=max_dil_keep, run_device=dec_dev
                    )
                if dec_model is not None and src_audio is not None:
                    tgt_aud_t = _timeline._audio_latent_t(sum(dst_holds))
                    src_audio = _remap_audio_latent_between_holds(
                        src_audio, passthrough_dilated_holds, dst_holds, tgt_aud_t
                    ).to(src_audio)
                if dec_model is not None and guide_latent is not None and isinstance(guide_latent, dict) and "samples" in guide_latent:
                    g_vid_in = _video(guide_latent)
                    if int(g_vid_in.shape[2]) == src_t_before:
                        if kept_dils is not None:
                            g_vid_dec, _, _ = dec_model.decimate_clip_smart_budget(
                                g_vid_in, passthrough_dilated_holds, t_budget=src_t_before,
                                run_device=dec_dev, target_dils_override=kept_dils,
                            )
                        else:
                            g_vid_dec, _ = dec_model.decimate_clip(
                                g_vid_in, passthrough_dilated_holds, max_dilation=max_dil_keep, run_device=dec_dev
                            )
                        g_aud_in = _audio(guide_latent)
                        guide_latent = dict(guide_latent)
                        if g_aud_in is not None:
                            tgt_ga = _timeline._audio_latent_t(sum(dst_holds))
                            g_aud_dec = _remap_audio_latent_between_holds(
                                g_aud_in, passthrough_dilated_holds, dst_holds, tgt_ga
                            ).to(g_aud_in)
                            guide_latent["samples"] = NestedTensor((g_vid_dec, g_aud_dec))
                        else:
                            guide_latent["samples"] = g_vid_dec
                if dec_model is not None and conditioning:
                    src_f_map = [wf for wf, h in enumerate(passthrough_dilated_holds) for _ in range(int(h))]

                    def _decimate_sub_kf(kf_lat_in, sub_snapped_in, start_base_f):
                        if kept_dils is not None:
                            n_sub_blks = (len(sub_snapped_in) - 5) // 17
                            sub_target = []
                            valid_sub = True
                            for sb in range(n_sub_blks):
                                d_s = int(sub_snapped_in[sb * 17])
                                idx_b = min(len(dst_holds) - 1, start_base_f + sb * 17)
                                d_d = int(dst_holds[idx_b])
                                if d_d > d_s or (
                                    d_d != d_s
                                    and d_d != 1
                                    and not (d_s == 4 and d_d == 2)
                                    and not (d_s == 3 and d_d == 2 and dec_model.has_3to2)
                                ):
                                    valid_sub = False
                                    break
                                sub_target.append(d_d)
                            if valid_sub:
                                sub_lat, sub_dst_h, _ = dec_model.decimate_clip_smart_budget(
                                    kf_lat_in, sub_snapped_in, t_budget=int(kf_lat_in.shape[2]),
                                    run_device=dec_dev, target_dils_override=sub_target,
                                )
                                return sub_lat, sub_dst_h
                        return dec_model.decimate_clip(
                            kf_lat_in, sub_snapped_in, max_dilation=max_dil_keep, run_device=dec_dev
                        )

                    remapped_cond = []
                    for emb, meta in conditioning:
                        opts = dict(meta)
                        kfs = meta.get("minimax_keyframes")
                        if kfs:
                            new_kfs = []
                            for kf in kfs:
                                upd = dict(kf)
                                r_idx = kf.get("resolved_frame_index")
                                wf_start = 0
                                if r_idx is not None:
                                    wf_start = src_f_map[max(0, min(len(src_f_map) - 1, int(r_idx)))] if src_f_map else 0
                                    mapped_f = _timeline.remap_frame_index_between_holds(
                                        int(r_idx), passthrough_dilated_holds, dst_holds
                                    )
                                    upd["resolved_frame_index"] = mapped_f
                                    if isinstance(kf.get("frame_index"), int) and int(kf["frame_index"]) >= 0:
                                        upd["frame_index"] = mapped_f
                                kf_lat = kf.get("latent")
                                if kf_lat is not None and int(kf_lat.shape[2]) > 1:
                                    kf_t = int(kf_lat.shape[2])
                                    if kf_t == src_t_before:
                                        if kept_dils is not None:
                                            upd["latent"], _, _ = dec_model.decimate_clip_smart_budget(
                                                kf_lat, passthrough_dilated_holds, t_budget=src_t_before,
                                                run_device=dec_dev, target_dils_override=kept_dils,
                                            )
                                        else:
                                            upd["latent"], _ = dec_model.decimate_clip(
                                                kf_lat, passthrough_dilated_holds, max_dilation=max_dil_keep, run_device=dec_dev
                                            )
                                    elif isinstance(kf.get("hd_sub_holds"), list) and len(kf["hd_sub_holds"]) >= 5:
                                        sub_h = [max(1, int(hv)) for hv in kf["hd_sub_holds"]]
                                        sub_snapped = _timeline._snap_holds(sub_h)
                                        if (sum(sub_snapped) - 5) // 17 * 5 + 2 == kf_t:
                                            upd["latent"], sub_dst = _decimate_sub_kf(kf_lat, sub_snapped, wf_start)
                                            upd["hd_sub_holds"] = sub_dst
                                            if kf.get("audio_latent") is not None:
                                                kf_aud = kf["audio_latent"]
                                                upd["audio_latent"] = _remap_audio_latent_between_holds(
                                                    kf_aud, sub_snapped, sub_dst, _timeline._audio_latent_t(sum(sub_dst))
                                                ).to(kf_aud)
                                    elif (kf_t - 2) % 5 == 0:
                                        # Fallback: locate matching sub-hold slice starting at wf_start
                                        kf_dil_f = (kf_t - 2) // 5 * 17 + 5
                                        sub_slice, acc_f = [], 0
                                        for hv in passthrough_dilated_holds[wf_start:]:
                                            sub_slice.append(int(hv))
                                            acc_f += int(hv)
                                            if acc_f >= kf_dil_f and len(sub_slice) >= 5 and (len(sub_slice) - 5) % 17 == 0:
                                                break
                                        if sub_slice and (len(sub_slice) - 5) % 17 == 0:
                                            sub_snapped = _timeline._snap_holds(sub_slice)
                                            if (sum(sub_snapped) - 5) // 17 * 5 + 2 == kf_t:
                                                upd["latent"], sub_dst = _decimate_sub_kf(kf_lat, sub_snapped, wf_start)
                                                if kf.get("audio_latent") is not None:
                                                    kf_aud = kf["audio_latent"]
                                                    upd["audio_latent"] = _remap_audio_latent_between_holds(
                                                        kf_aud, sub_snapped, sub_dst, _timeline._audio_latent_t(sum(sub_dst))
                                                    ).to(kf_aud)
                                new_kfs.append(upd)
                            opts["minimax_keyframes"] = sorted(
                                new_kfs, key=lambda item: item.get("resolved_frame_index", 0)
                            )
                        remapped_cond.append([emb, opts])
                    conditioning = remapped_cond
                if dec_model is not None and dec_dev.type != "cpu":
                    dec_model.to(device="cpu")
                if dec_model is not None:
                    world_len = (int(video.shape[2]) - 2) // 5 * 17 + 5
                    block_count = (int(video.shape[2]) - 2) // 5 + 1
                    spatial_diff_map = compute_spatial_motion_grid(video)
                    passthrough_dilated_holds = dst_holds
                    pre_dec_note = (
                        f"Zero-VAE neural pre-decimate ({pre_decimate}, {dec_name}{budget_note}): "
                        f"{src_t_before}t ({src_f_before}f) -> {int(video.shape[2])}t ({world_len}f)."
                    )
                    logging.info("[MiniMaxH3TemporalUpscaler] %s", pre_dec_note)
                    if upstream_meta is not None:
                        dec_block_dils = [
                            int(dst_holds[min(b * 17, len(dst_holds) - 1)])
                            for b in range((len(dst_holds) - 5) // 17 + 1)
                        ]
                        upstream_meta = {
                            **upstream_meta,
                            "block_dilations": dec_block_dils,
                            "holds": dst_holds,
                            "t_dil": int(video.shape[2]),
                            "diff_map": spatial_diff_map,
                        }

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
            block_dilations, windows, block_scores, gates, global_means = _auto_adaptive_block_dilations(
                video,
                low_thresh=low_thresh,
                mid_thresh=mid_thresh,
                high_thresh=high_thresh,
                max_dilation=max_dil,
                max_avg_dilation=max_avg_dil,
                face_map=face_map_p1,
                smear_map=smear_map_p1,
                return_details=True,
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
            windows, block_scores, gate = _auto_motion_windows(
                video, abs_thresh=abs_thresh, face_map=face_map_p1, smear_map=smear_map_p1
            )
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

        if global_means is None:
            _, _, _, global_means = _auto_block_metrics(video, face_map=face_map_p1, smear_map=smear_map_p1)

        needs_temporal = any(h > 1 for h in holds)
        spatial_scale = float(spatial_scale or 1.0)
        if pre_spatial_applied is not None:
            target_hw = pre_spatial_applied[0]
        else:
            target_hw = _target_latent_hw(video, spatial_scale)
            if target_hw == (int(video.shape[-2]), int(video.shape[-1])):
                target_hw = None
        needs_spatial = spatial_scale > 1.0 and target_hw is not None
        spatial_path, spatial_name = (
            _resolve_spatial_checkpoint(spatial_checkpoint, spatial_scale=spatial_scale)
            if needs_spatial
            else (None, None)
        )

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
            out_holds = passthrough_dilated_holds if passthrough_dilated_holds is not None else holds
            used = json.dumps({"holds": out_holds, "world_len": len(out_holds), "spatial_scale": 1.0})
            report = (
                (pre_dec_note + "\n" if pre_dec_note else "")
                + (detector_note + "\n" if detector_note else "")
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
            if pre_spatial_applied is not None:
                spatial_note = (
                    f"Decoupled {spatial_scale:g}x spatial ({target_hw[1]*16}x{target_hw[0]*16}) "
                    f"via {pre_spatial_applied[1]} (pre-decimate)."
                )
            else:
                exp_vid, exp_aud = output["samples"].unbind()
                shared_resizer = load_resizer(spatial_path, device)
                upscaled_vid = expand_video(
                    exp_vid, exp_vid.shape[2], 1.0, spatial_path, device, _timeline,
                    spatial_scale=spatial_scale, target_hw=target_hw, loaded=shared_resizer,
                )
                output["samples"] = NestedTensor((upscaled_vid, exp_aud))
                base_video = upscaled_vid
                spatial_note = f"Decoupled {spatial_scale:g}x spatial ({target_hw[1]*16}x{target_hw[0]*16}) via {spatial_name}."
            report += f"\n{spatial_note}"

        _apply_block_mask(
            base_video,
            output,
            holds,
            spatial_scale=spatial_scale if needs_spatial else 1.0,
            spatial_motion_mask=spatial_motion_mask,
            diff_map=spatial_diff_map,
            global_means=global_means,
            face_map=face_map_p1,
            smear_map=smear_map_p1,
        )
        video_mask, _ = output["noise_mask"].unbind()
        full_tokens = int((video_mask.amax(dim=(0, 1, 3, 4)) > 1e-6).sum().item())
        report = "\n".join(line for line in report.splitlines() if not line.startswith(("copied verbatim", "inserted (mask")))
        report += f"\nPass-2 repaint mask: {full_tokens} of {video_mask.shape[2]} video tokens active."
        if detector_note:
            report = detector_note + "\n" + report

        # Remap I2V / FL2V / guide keyframes onto the dilated clock and upscale their latents if needed.
        starts = list(accumulate([0, *holds]))
        kf_ckpt_path = spatial_path if use_decoupled_spatial else checkpoint_path
        hi_res_kfs = {}
        hi_res_img_refs = {}
        if needs_spatial:
            hi_res_kfs, hi_res_img_refs, hd_notes = _reencode_hd_refs_and_keyframes(
                conditioning,
                vae,
                int(target_hw[1]) * 16,
                int(target_hw[0]) * 16,
                first_frame=first_frame,
                last_frame=last_frame,
                ref_image_3=ref_image_3,
                log_prefix="[MiniMaxH3TemporalUpscaler]",
            )
            for note in hd_notes:
                report += f"\n{note}"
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
                    if needs_spatial and first == 0 and "first" in hi_res_kfs and (kf_latent is None or kf_latent.shape[2] == 1):
                        updated["latent"] = hi_res_kfs["first"]
                    elif needs_spatial and first >= world_len - 1 and "last" in hi_res_kfs:
                        updated["latent"] = hi_res_kfs["last"]
                    elif kf_latent is not None and kf_latent.shape[2] > 1 and (needs_temporal or (needs_spatial and tuple(kf_latent.shape[3:]) != target_hw)):
                        cache_key = (id(kf_latent), first)
                        if cache_key not in upscaled_kf_cache:
                            kf_wlen = (int(kf_latent.shape[2]) - 2) // 5 * 17 + 5 if (int(kf_latent.shape[2]) - 2) % 5 == 0 else world_len - first
                            sub_h = holds[first : min(world_len, first + max(1, kf_wlen))]
                            hd_src = keyframe.get("hd_source_frames")
                            prev_sub_h = keyframe.get("hd_sub_holds")
                            can_native_hd = (
                                needs_spatial
                                and not needs_temporal
                                and vae is not None
                                and target_hw is not None
                                and torch.is_tensor(hd_src)
                                and int(hd_src.shape[0]) >= 5
                                and int(hd_src.shape[1]) >= int(target_hw[0] * 16 * 0.85)
                                and int(hd_src.shape[2]) >= int(target_hw[1] * 16 * 0.85)
                                and (not prev_sub_h or all(int(hv) == 1 for hv in prev_sub_h))
                            )
                            dil_kf = None
                            if can_native_hd:
                                try:
                                    tgt_px_h = int(target_hw[0]) * 16
                                    tgt_px_w = int(target_hw[1]) * 16
                                    n_use = int(hd_src.shape[0])
                                    while n_use > 5 and (n_use % 17 != 5):
                                        n_use -= 1
                                    hd_pix = hd_src[:n_use].float()
                                    if int(hd_pix.shape[1]) != tgt_px_h or int(hd_pix.shape[2]) != tgt_px_w:
                                        hd_pix = F.interpolate(
                                            hd_pix.permute(0, 3, 1, 2),
                                            size=(tgt_px_h, tgt_px_w),
                                            mode="bilinear",
                                            align_corners=False,
                                        ).permute(0, 2, 3, 1).clamp(0.0, 1.0)
                                    enc_hd = vae.encode(hd_pix)
                                    if int(enc_hd.shape[2]) == int(kf_latent.shape[2]) and tuple(enc_hd.shape[3:]) == target_hw:
                                        dil_kf = enc_hd
                                        logging.info(
                                            "[MiniMaxH3TemporalUpscaler] Re-encoded %df HD extension guide natively at %dx%d (0 480p upscale blur).",
                                            n_use, tgt_px_w, tgt_px_h,
                                        )
                                except Exception as exc:
                                    logging.warning("[MiniMaxH3TemporalUpscaler] Native HD extension guide encode fallback: %s", exc)
                            if dil_kf is None:
                                dil_kf, shared_resizer = cls._dilate_video_tensor(
                                    kf_latent, sub_h, checkpoint_path, spatial_path, use_decoupled_spatial,
                                    spatial_scale, target_hw if needs_spatial else None, device, four_x_method, shared_resizer,
                                    rf_steps=parsed_rf_steps,
                                )
                            upscaled_kf_cache[cache_key] = dil_kf
                        updated["latent"] = upscaled_kf_cache[cache_key]
                        if needs_temporal and "hd_source_frames" in keyframe:
                            kf_wlen = (int(kf_latent.shape[2]) - 2) // 5 * 17 + 5 if (int(kf_latent.shape[2]) - 2) % 5 == 0 else world_len - first
                            updated["hd_sub_holds"] = [int(hv) for hv in holds[first : min(world_len, first + max(1, kf_wlen))]]
                        if needs_spatial:
                            updated.pop("hd_source_frames", None)
                            updated.pop("hd_sub_holds", None)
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
                                rf_steps=parsed_rf_steps,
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
                rf_steps=parsed_rf_steps,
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

        out_fp = _probes.latent_fingerprint(out_vid)
        if motion_mode == "off (spatial only)" and upstream_meta is not None and int(upstream_meta["t_dil"]) == int(out_vid.shape[2]):
            _probes.store_temporal_metadata(
                out_fp,
                block_dilations=upstream_meta["block_dilations"],
                holds=upstream_meta["holds"],
                diff_map=upstream_meta.get("diff_map"),
                global_means=upstream_meta["global_means"],
                pan_flags=upstream_meta["pan_flags"],
                t_base=upstream_meta["t_base"],
                t_dil=int(out_vid.shape[2]),
                rows=max(1, (int(out_vid.shape[3]) + 1) // 2),
                cols=max(1, (int(out_vid.shape[4]) + 1) // 2),
                spatial_scale=spatial_scale,
                crop_t0=0,
                crop_t1=int(out_vid.shape[2]),
                face_map=upstream_meta.get("face_map") if face_map_p1 is None else face_map_p1,
                smear_map=upstream_meta.get("smear_map") if smear_map_p1 is None else smear_map_p1,
            )
        else:
            pan_flags = [float(g) >= 0.90 for g in (global_means or [])]
            _probes.store_temporal_metadata(
                out_fp,
                block_dilations=block_dilations,
                holds=holds,
                diff_map=spatial_diff_map,
                global_means=global_means or [0.0] * len(block_dilations),
                pan_flags=pan_flags,
                t_base=int(video.shape[2]),
                t_dil=int(out_vid.shape[2]),
                rows=max(1, (int(out_vid.shape[3]) + 1) // 2),
                cols=max(1, (int(out_vid.shape[4]) + 1) // 2),
                spatial_scale=spatial_scale,
                crop_t0=0,
                crop_t1=int(out_vid.shape[2]),
                face_map=face_map_p1,
                smear_map=smear_map_p1,
            )
        est_tokens = _estimate_pass2_tokens(out_vid, out_aud)
        report += f"\nEstimated Pass-2 AV tokens: ~{est_tokens:,}."
        if detector_note:
            logging.info(
                "[MiniMaxH3TemporalUpscaler] %s Working: %df (~%s AV tokens) -> Final: %df.",
                detector_note, expanded, f"{est_tokens:,}", world_len,
            )
        if spatial_note:
            logging.info("[MiniMaxH3TemporalUpscaler] %s", spatial_note)
        if pre_dec_note:
            report = pre_dec_note + "\n" + report

        used_obj = json.loads(used)
        if passthrough_dilated_holds is not None and not needs_temporal:
            used_obj["holds"] = passthrough_dilated_holds
            used_obj["world_len"] = len(passthrough_dilated_holds)
        used = json.dumps({
            **used_obj,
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
                        "two_phase_piflow_5step",
                        "two_phase_clean_6step",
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
                        "turbo_1step_hd_hero",
                        "turbo_1step_hd_strong",
                        "turbo_2step_hd",
                        "turbo_2step_hd_stable",
                        "turbo_2step_hd_graft",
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

    _SIMPLE_STEP_SCHEDULES = {
        "turbo_5step": 5,
        "turbo_6step": 6,
        "turbo_8step": 8,
    }

    _STATIC_SCHEDULES = {
        "turbo_1step_hd": [0.58, 0.0],
        "turbo_1step_hd_hero": [0.64, 0.0],
        "turbo_1step_hd_strong": [0.72, 0.0],
        "turbo_2step_hd": [0.80, 0.632, 0.0],
        "turbo_2step_hd_stable": [0.58, 0.30, 0.0],
        "turbo_2step_hd_graft": [0.66, 0.30, 0.0],
        "flashgen_5step": [1.0, 0.9770, 0.9385, 0.8608, 0.6614, 0.0],
        "flashgen_6step": [1.0, 0.9836, 0.9600, 0.9231, 0.8571, 0.6667, 0.0],
        "flashgen_4step": [1.0, 0.965517, 0.888889, 0.679245, 0.0],
        "dmad_6step": [1.0, 0.978, 0.940, 0.875, 0.730, 0.425, 0.0],
        "two_phase_10step": [1.0, 0.96, 0.91, 0.84, 0.74, 0.62, 0.48, 0.34, 0.18, 0.08, 0.0],
        "two_phase_8step": [1.0, 0.955, 0.89, 0.82, 0.68, 0.50, 0.30, 0.14, 0.0],
        "two_phase_piflow_5step": [1.0, 0.985, 0.960, 0.8993, 0.6667, 0.0],
        "two_phase_clean_6step": [1.0, 0.985, 0.955, 0.890, 0.760, 0.520, 0.0],
        "kling_parity_12step": [1.0, 0.997, 0.990, 0.976, 0.952, 0.916, 0.862, 0.785, 0.672, 0.510, 0.305, 0.120, 0.0],
        "kling_parity_10step": [1.0, 0.995, 0.982, 0.956, 0.912, 0.840, 0.725, 0.555, 0.310, 0.115, 0.0],
        "kling_parity_8step": [1.0, 0.992, 0.970, 0.925, 0.845, 0.700, 0.460, 0.190, 0.0],
        "distilled_2step": [0.80, 0.42, 0.0],
        "distilled_3step": [0.835, 0.58, 0.28, 0.0],
        "distilled_1step_desmear": [0.75, 0.0],
        "distilled_1step_polish": [0.65, 0.0],
        "distilled_2step_polish": [0.65, 0.32, 0.0],
        "taomate_1step": [0.45, 0.0],
        "flashgen_1step_hd": [0.45, 0.0],
        "taomate_2step": [0.50, 0.3243, 0.0],
        "openregen_ic_2step": [0.72, 0.36, 0.0],
        "openregen_ic_up3": [0.834942, 0.696852, 0.468753, 0.0],
    }

    @staticmethod
    def _shift_knots(model, t_raw):
        ms = model.get_model_object("model_sampling")
        shift = float(getattr(ms, "shift", 12.0) or 12.0)
        return shift, shift * t_raw / (1.0 + (shift - 1.0) * t_raw)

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

        if scheduler in cls._SIMPLE_STEP_SCHEDULES:
            steps_n = cls._SIMPLE_STEP_SCHEDULES[scheduler]
            ms = model.get_model_object("model_sampling")
            tail = comfy_samplers.calculate_sigmas(ms, "simple", steps_n).cpu()
            logging.info("[MiniMaxH3UpscaleSchedule] %s -> %d steps, tail=%s", scheduler, steps_n, [round(float(x), 4) for x in tail])
            return io.NodeOutput(tail)

        if scheduler in ("piflow_4step", "piflow_5step"):
            steps_n = 4 if scheduler == "piflow_4step" else 5
            # Official pi-H3 1.5 schedule (Lakonik/ComfyUI-piFlow): max_raw_t=1.0, min_raw_t=0.0, final_step_size_scale=0.5
            final_t = 0.5 / (steps_n - 1 + 0.5)
            t_raw = torch.cat([torch.linspace(1.0, final_t, steps_n, dtype=torch.float32), torch.zeros(1, dtype=torch.float32)])
            shift, tail = cls._shift_knots(model, t_raw)
            logging.info("[MiniMaxH3UpscaleSchedule] %s (shift=%.1f) -> %d steps, tail=%s", scheduler, shift, steps_n, [round(float(x), 5) for x in tail])
            return io.NodeOutput(tail)

        if scheduler == "pika_flex_6step":
            t_knots = torch.tensor([1.0, 0.75, 0.50, 0.25, 0.10, 0.04, 0.0], dtype=torch.float32)
            shift, tail = cls._shift_knots(model, t_knots)
            logging.info("[MiniMaxH3UpscaleSchedule] pika_flex_6step (shift=%.1f) -> 6 steps, tail=%s", shift, [round(float(x), 4) for x in tail])
            return io.NodeOutput(tail)

        if scheduler in ("dmad_4step", "dmad_5step"):
            steps_n = int(scheduler.split("_")[1][0])
            t_lin = torch.linspace(1.0, 0.0, steps_n + 1, dtype=torch.float32)
            shift, tail = cls._shift_knots(model, t_lin)
            logging.info("[MiniMaxH3UpscaleSchedule] %s (shift=%.1f) -> %d steps, tail=%s", scheduler, shift, steps_n, [round(float(x), 4) for x in tail])
            return io.NodeOutput(tail)

        if scheduler in cls._STATIC_SCHEDULES:
            vals = cls._STATIC_SCHEDULES[scheduler]
            tail = torch.tensor(vals, dtype=torch.float32)
            logging.info("[MiniMaxH3UpscaleSchedule] %s -> %d step(s), tail=%s", scheduler, len(vals) - 1, vals)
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
        crop_vid = full_vid[:, :, t0:t1].clone()
        cropped_samples["samples"] = NestedTensor((crop_vid, full_aud[..., a0:a1].clone()))
        cropped_samples["noise_mask"] = NestedTensor((full_vid_mask[:, :, t0:t1].clone(), full_aud_mask[..., a0:a1].clone()))
        full_meta = _probes.get_temporal_metadata(video=full_vid, t_steps=t_full)
        if full_meta is not None:
            _probes.store_temporal_metadata(
                _probes.latent_fingerprint(crop_vid),
                block_dilations=full_meta["block_dilations"],
                holds=full_meta["holds"],
                diff_map=full_meta.get("diff_map"),
                global_means=full_meta["global_means"],
                pan_flags=full_meta["pan_flags"],
                t_base=full_meta["t_base"],
                t_dil=full_meta["t_dil"],
                rows=full_meta["rows"],
                cols=full_meta["cols"],
                spatial_scale=full_meta["spatial_scale"],
                crop_t0=t0,
                crop_t1=t1,
                face_map=full_meta.get("face_map"),
                smear_map=full_meta.get("smear_map"),
            )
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
        prev_meta = _probes.get_temporal_metadata(video=full_vid, t_steps=t_full)
        if prev_meta is not None:
            _probes.store_temporal_metadata(
                _probes.latent_fingerprint(stitched),
                block_dilations=prev_meta["block_dilations"],
                holds=prev_meta["holds"],
                diff_map=prev_meta.get("diff_map"),
                global_means=prev_meta["global_means"],
                pan_flags=prev_meta["pan_flags"],
                t_base=prev_meta["t_base"],
                t_dil=t_full,
                rows=prev_meta["rows"],
                cols=prev_meta["cols"],
                spatial_scale=prev_meta["spatial_scale"],
                crop_t0=0,
                crop_t1=t_full,
                face_map=prev_meta.get("face_map"),
                smear_map=prev_meta.get("smear_map"),
            )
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
        """Decode Sol-H3-VAE / CrispVAE (noncausal=True) in 5-latent block-aligned windows with a 1-block halo.

        Prevents 8 GB VRAM OOM and 10+ GB RAM spikes on long 10s+ 4x-expanded clips while matching
        NonCausalViT3DDecoder's exact local 2-block (block=5, time_shift=2) receptive field and preserving
        CrispVAE's clip-wide ContentAnchor2D and causal DetailHead state across chunks.
        """
        fsm = vae.first_stage_model
        vae.throw_exception_if_invalid()
        block_t = int(getattr(fsm.decoder, "block", 5))
        frames_per_block = block_t * int(fsm.vae_ratio_t) - int(fsm.decoder.frames_to_trim)
        last_keep_f = int(starts[-1]) if len(starts) > 0 else 0
        needed_blocks = (last_keep_f // frames_per_block) + 1
        total_t = min(int(video.shape[2]), needed_blocks * block_t)
        if total_t < int(video.shape[2]):
            video = video[:, :, :total_t]
        num_blocks = (total_t + block_t - 1) // block_t
        is_crisp = bool(getattr(fsm.decoder, "use_anchor", False) or getattr(fsm.decoder, "use_detail", False))
        has_crisp_ring = is_crisp and hasattr(fsm.decoder, "ring")
        free_gb = 4.0
        if vae.device.type == "cuda" and torch.cuda.is_available():
            free_gb = model_management.get_free_memory(vae.device) / (1024 ** 3)
        px_area = (int(video.shape[3]) * 16) * (int(video.shape[4]) * 16)
        area_scale = max(0.5, px_area / float(1344 * 768))
        if has_crisp_ring:
            usable_x_gb = max(0.6, free_gb - 2.6 - 0.65 * area_scale)
            max_ring_blocks = max(3, int(usable_x_gb / max(0.06, 0.11 * area_scale)))
            if num_blocks <= max_ring_blocks:
                core_blocks = num_blocks
            else:
                core_blocks = max(2, min(16, max_ring_blocks - 2))
        else:
            gb_per_block = (0.46 if is_crisp else 0.38) * area_scale
            usable_act_gb = max(1.2, free_gb - (2.6 if is_crisp else 2.4))
            if free_gb >= (5.8 if is_crisp else 5.2) * area_scale:
                core_blocks = 13  # up to 65 latent tokens (~220 dilated frames) in one seam-free pass
            elif free_gb >= (4.3 if is_crisp else 3.8) * area_scale:
                core_blocks = 9   # up to 45 latent tokens
            else:
                max_total_blocks = max(3, int(usable_act_gb / max(0.15, gb_per_block)))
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
            orig_detail_frames = getattr(fsm.decoder, "detail_frames", None)
            if has_crisp_ring and orig_detail_frames is not None and free_gb >= 4.5 * area_scale:
                fsm.decoder.detail_frames = max(int(orig_detail_frames), 6)
            latents_mean = fsm.latents_mean.view(1, -1, 1, 1, 1).to(device=vae.device, dtype=vae.vae_dtype)
            latents_std = fsm.latents_std.view(1, -1, 1, 1, 1).to(device=vae.device, dtype=vae.vae_dtype)

            # When chunking CrispVAE on long 1080p clips, precompute the exact clip-wide ContentAnchor2D
            # once across all frames (time-chunked) so every window shares identical stationary detail anchors.
            orig_anchor_fwd = None
            clip_anchors = None
            if (
                halo_blocks > 0
                and getattr(fsm.decoder, "use_anchor", False)
                and hasattr(fsm.decoder, "anchor")
            ):
                clip_anchors = []
                for b_idx in range(video.shape[0]):
                    pqc_parts = []
                    for t_i in range(0, total_t, 15):
                        z_seg = video[b_idx:b_idx + 1, :, t_i:t_i + 15].to(device=vae.device, dtype=vae.vae_dtype)
                        z_seg = z_seg * latents_std + latents_mean
                        pqc_parts.append(fsm.post_quant_conv(z_seg))
                    z_pqc_full = torch.cat(pqc_parts, dim=2)
                    del pqc_parts
                    clip_anchors.append(fsm.decoder.anchor(z_pqc_full, fsm.decoder.x_embedder))
                    del z_pqc_full
                orig_anchor_fwd = fsm.decoder.anchor.forward

            try:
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
                        if clip_anchors is not None:
                            _a_cached = clip_anchors[b_idx]
                            fsm.decoder.anchor.forward = lambda _z, _emb, _a=_a_cached: _a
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
            finally:
                if orig_anchor_fwd is not None:
                    fsm.decoder.anchor.forward = orig_anchor_fwd
                if orig_detail_frames is not None:
                    fsm.decoder.detail_frames = orig_detail_frames
                clip_anchors = None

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

        # Unwrap CrispVAEWrapper (whose __getattr__ delegates to _enc_vae first) so decode uses _dec_vae!
        dec_vae = getattr(vae, "_dec_vae", None) or vae
        fsm = getattr(dec_vae, "first_stage_model", None)
        is_noncausal_sol = (
            fsm is not None
            and bool(getattr(fsm, "noncausal", False))
            and hasattr(fsm, "decoder")
            and hasattr(fsm.decoder, "iter_decode")
            and video.shape[2] > 1
        )
        is_crisp_dec = bool(
            is_noncausal_sol
            and (getattr(fsm.decoder, "use_anchor", False) or getattr(fsm.decoder, "use_detail", False))
        )
        try:
            if not holds or all(h == 1 for h in holds):
                chunk_thresh = 45 if (is_crisp_dec and int(video.shape[3]) * int(video.shape[4]) > 48 * 84) else 65
                if is_noncausal_sol and video.shape[2] > chunk_thresh:
                    total_f = int(fsm.decode_output_shape(video.shape)[2])
                    images = cls._decode_chunked_noncausal(dec_vae, video, list(range(total_f)))
                else:
                    images = dec_vae.decode(video)
                if images.ndim == 5:
                    images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
            else:
                if any(h <= 0 for h in holds):
                    raise ValueError("hold_map entries must be positive integers.")
                starts = list(accumulate(holds, initial=0))[:-1]
                cur = sum(holds)
                if is_noncausal_sol:
                    expected_total = int(fsm.decode_output_shape(video.shape)[2])
                    if cur != expected_total:
                        raise RuntimeError(f"Hold map sums to {cur} frames, expected {expected_total} from latent.")
                    images = cls._decode_chunked_noncausal(dec_vae, video, starts)
                else:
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
                        images = cls._decode_trimmed_temporal(dec_vae, video, starts)
                    else:
                        images = dec_vae.decode(video)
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
            return io.NodeOutput(result)
        finally:
            seen_p = set()
            for _v in (dec_vae, vae):
                _p = getattr(_v, "patcher", None)
                if _p is not None and id(_p) not in seen_p:
                    seen_p.add(id(_p))
                    model_management.unload_model_and_clones(_p)
            model_management.soft_empty_cache()

