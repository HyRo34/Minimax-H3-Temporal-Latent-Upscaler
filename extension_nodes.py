"""Native MiniMax H3 Seamless Extension nodes (multi-frame + audio overlap guide & seam-matched stitch)."""
import logging
import math

import torch
import torch.nn.functional as F

import comfy.nested_tensor
import comfy.patcher_extension
import comfy.utils
from comfy_api.latest import io

from .helpers import CATEGORY
from .latent_cache_nodes import _cache_dir, _sanitize_key


_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
_H3_BLOCK = 17
_H3_FPS = 24.0
_H3_AUDIO_HZ = 40.0
_H3_FRAME_RESCALE = _H3_AUDIO_HZ / _H3_FPS


_OVERLAP_CHOICES = [
    "22 (0.92s · Smooth Motion + Audio)",
    "5 (0.21s · Fast Momentum)",
    "39 (1.63s · Deep Context + Audio)",
]


def _parse_overlap_choice(choice):
    s = str(choice or "22").strip()
    if s.startswith("5"):
        return 5
    if s.startswith("39"):
        return 39
    return 22


def _h3_frames_of(n_latents: int) -> int:
    return sum(_FRAME_PER_TOKEN[k % 5] for k in range(int(n_latents)))


def _h3_latents_in(frames: int) -> int:
    full, rem = divmod(int(frames), _H3_BLOCK)
    return 5 * full + (0 if rem == 0 else 1 + (rem - 1) // 4)


def _h3_aligned_overlap(overlap: int, clip_frames: int) -> int:
    f = int(overlap) - ((int(overlap) - int(clip_frames)) % _H3_BLOCK)
    return max(0, min(f, int(clip_frames)))


def _h3_audio_steps(frames: int) -> int:
    return int(round(float(frames) * _H3_FRAME_RESCALE))


def _feather_audio_mask(mask: torch.Tensor, start: int, length: int, ticks: int):
    """Half-cosine release over `ticks` 40 Hz audio steps at the free end of a held audio run."""
    t_n = max(0, min(int(ticks), int(length)))
    if t_n <= 0:
        return
    for k in range(t_n):
        phase = (t_n - k) / float(t_n + 1)
        val = 0.5 - 0.5 * math.cos(math.pi * phase)
        mask[..., start + length - 1 - k] = val


def _load_cached_av_streams(cache_key: str):
    safe = _sanitize_key(cache_key)
    if not safe:
        return None
    path = _cache_dir() / f"{safe}.safetensors"
    if not path.exists():
        return None
    from safetensors.torch import load_file
    tensors = load_file(str(path), device="cpu")
    keys = sorted(
        (k for k in tensors.keys() if k.startswith("stream_")),
        key=lambda k: int(k.split("_")[-1]),
    )
    return [tensors[k].to(dtype=torch.float32) for k in keys]


def _build_latent_restore_wrapper(originals: dict, who: str):
    """OUTER_SAMPLE wrapper: restore exact held video latents after sampling (for Context Noise / Keystone)."""
    def wrapper(executor, *args, **kwargs):
        out = executor(*args, **kwargs)
        try:
            shapes = kwargs.get("latent_shapes", None)
            multi = shapes is not None and len(shapes) > 1
            parts = [p.clone() for p in comfy.utils.unpack_latents(out, shapes)] if multi else [out.clone()]
            vid = parts[0]
            restored = 0
            if vid.ndim == 5:
                for slot, orig_t in originals.items():
                    if 0 <= slot < vid.shape[2] and orig_t.shape[1] == vid.shape[1] and orig_t.shape[3:] == vid.shape[3:]:
                        vid[:, :, slot : slot + 1] = orig_t.to(device=vid.device, dtype=vid.dtype)
                        restored += 1
            parts[0] = vid
            out = comfy.utils.pack_latents(parts)[0] if multi else parts[0]
            if restored:
                logging.info("[%s] Restored %d held video latent slot(s) post-sampling.", who, restored)
        except Exception as exc:
            logging.warning("[%s] Post-sample latent restore skipped: %s", who, exc)
        return out
    return wrapper


class MiniMaxH3LatentContextExtend(io.ComfyNode):
    """Geiru-inspired bit-exact AV latent tail continuation with Context Noise & Clip-1 Keystone protection."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3LatentContextExtend",
            display_name="MiniMax H3 Latent Context Extend (Geiru-Style)",
            category=CATEGORY,
            description=(
                "Slices the previous clip's raw Pass-1 AV latent tail directly onto MiniMax H3's 17-frame block grid "
                "with zero VAE pixel round-trip, holds matching 40 Hz audio with half-cosine feathering, and applies "
                "optional decaying Context Noise + Clip-1 Keystone anchor to eliminate seam jumps and chain drift."
            ),
            inputs=[
                io.Latent.Input("latent", tooltip="Empty target H3 AV latent from ImageToVideo / RefPackCondition."),
                io.Model.Input("model", optional=True, tooltip="Pass-1 model (cloned with OUTER_SAMPLE restore wrapper when Context Noise or Keystone is active)."),
                io.String.Input("prev_cache_key", default="", tooltip="Cached Pass-1 AV latent key of the previous clip in temp/h3_latent_cache."),
                io.String.Input("keystone_cache_key", default="", tooltip="Optional Clip-1 Pass-1 AV latent key for Keystone slot-0 anti-drift protection."),
                io.Combo.Input("overlap_frames", options=_OVERLAP_CHOICES, default=_OVERLAP_CHOICES[0]),
                io.Int.Input("drop_last_frames", default=0, min=0, max=68, step=17, tooltip="Optional whole 17f blocks freed at the end of the overlap (e.g. overlap=39, drop_last=17 -> 22f held + 17f audio-guided remake)."),
                io.Boolean.Input("hold_audio", default=True, tooltip="Copy matching 40 Hz audio latent tail directly from the previous clip."),
                io.Int.Input("audio_feather_ticks", default=6, min=0, max=32, step=1, tooltip="Half-cosine release over N 40 Hz audio steps at the free edge (6 = 0.15s) to prevent audio clicks/drones."),
                io.Float.Input("context_noise", default=0.35, min=0.0, max=1.0, step=0.05, tooltip="Decaying partial noise_mask on held frames (0.0=hard lock; 0.30-0.45 recommended on 4-step Pi-H3 so motion flows cleanly without freezing)."),
                io.Boolean.Input("keystone_enabled", default=True, tooltip="Lock Clip 1's clean latent 0 into slot 0 during sampling (then restore the real held latent 0 afterward) to prevent brightness/color drift across chains."),
                io.Boolean.Input("enabled", default=True),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.Model.Output(display_name="model"),
                io.Int.Output(display_name="trim_frames"),
                io.Boolean.Output(display_name="active"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        latent,
        model=None,
        prev_cache_key="",
        keystone_cache_key="",
        overlap_frames=_OVERLAP_CHOICES[0],
        drop_last_frames=0,
        hold_audio=True,
        audio_feather_ticks=6,
        context_noise=0.35,
        keystone_enabled=True,
        enabled=True,
    ) -> io.NodeOutput:
        who = "MiniMaxH3LatentContextExtend"
        if not enabled or not str(prev_cache_key or "").strip():
            return io.NodeOutput(latent, model, 0, False, "LatentContextExtend inactive (passthrough).")

        src_streams = _load_cached_av_streams(prev_cache_key)
        if not src_streams:
            msg = f"Cached Pass-1 latent '{prev_cache_key}' not found -> passthrough."
            logging.warning("[%s] %s", who, msg)
            return io.NodeOutput(latent, model, 0, False, msg)

        samples = latent["samples"]
        packed = getattr(samples, "is_nested", False)
        parts = list(samples.unbind()) if packed else [samples]
        vi = max(range(len(parts)), key=lambda i: parts[i].ndim)
        vid = parts[vi]
        src_vid = sorted(src_streams, key=lambda t: t.ndim, reverse=True)[0]
        if vid.ndim != 5 or src_vid.ndim != 5 or src_vid.shape[1] != vid.shape[1] or src_vid.shape[3:] != vid.shape[3:]:
            msg = f"Source latent shape {tuple(src_vid.shape)} != target {tuple(vid.shape)} -> passthrough."
            logging.warning("[%s] %s", who, msg)
            return io.NodeOutput(latent, model, 0, False, msg)

        req_ov = _parse_overlap_choice(overlap_frames)
        lt = _h3_frames_of(int(vid.shape[2]))
        ls = _h3_frames_of(int(src_vid.shape[2]))
        f_all = min(_h3_aligned_overlap(req_ov, ls), lt, ls)
        drop_blocks = max(0, int(drop_last_frames or 0)) // _H3_BLOCK
        f_held = f_all - _H3_BLOCK * drop_blocks
        n_held = _h3_latents_in(f_all) - 5 * drop_blocks
        if f_held <= 0 or n_held <= 0:
            return io.NodeOutput(latent, model, 0, False, f"Overlap too small ({f_all}f, drop_last={drop_last_frames}) -> passthrough.")

        s0 = 5 * ((ls - f_all) // _H3_BLOCK)
        vid_new = vid.clone()
        held_slice = src_vid[:, :, s0 : s0 + n_held].to(device=vid.device, dtype=vid.dtype)
        vid_new[:, :, 0:n_held] = held_slice
        parts[vi] = vid_new

        masks = [torch.ones_like(p) for p in parts]
        vmask = masks[vi].clone()
        vmask[:, :, 0:n_held] = 0.0

        # Track exact held latents to restore after sampling if Context Noise or Keystone modifies them
        originals = {}
        cn_strength = float(max(0.0, min(1.0, context_noise or 0.0)))
        ks_applied = False

        # Optional Clip-1 Keystone on latent slot 0 (anti-drift brightness/color anchor)
        ks_key = str(keystone_cache_key or "").strip()
        if keystone_enabled and ks_key and ks_key != str(prev_cache_key).strip() and n_held >= 2:
            ks_streams = _load_cached_av_streams(ks_key)
            if ks_streams:
                ks_vid = sorted(ks_streams, key=lambda t: t.ndim, reverse=True)[0]
                if ks_vid.ndim == 5 and ks_vid.shape[1] == vid.shape[1] and ks_vid.shape[3:] == vid.shape[3:]:
                    originals[0] = held_slice[:, :, 0:1].detach().clone()
                    vid_new[:, :, 0:1] = ks_vid[:, :, 0:1].to(device=vid.device, dtype=vid.dtype)
                    vmask[:, :, 0:1] = 0.0
                    ks_applied = True

        # Optional ethanfel Context Noise ramp across held slots (noisiest at start -> 0.0 at join)
        cn_slots = 0
        if cn_strength > 1e-4 and n_held >= 2:
            start_slot = 1 if ks_applied else 0
            ramp_slots = list(range(start_slot, n_held))
            nr = len(ramp_slots)
            if nr >= 2:
                for i, slot in enumerate(ramp_slots):
                    pos = i / float(nr - 1)  # 0 at start, 1 at join edge
                    m_val = cn_strength * (1.0 - pos)
                    if m_val > 1e-4:
                        vmask[:, :, slot : slot + 1] = m_val
                        if slot not in originals:
                            originals[slot] = held_slice[:, :, slot : slot + 1].detach().clone()
                        cn_slots += 1
        masks[vi] = vmask

        # Direct 40 Hz audio latent continuation
        held_audio_steps = 0
        ai = next((i for i, p in enumerate(parts) if i != vi and p.ndim in (3, 4)), None)
        si = next((i for i, p in enumerate(src_streams) if p.ndim in (3, 4)), None)
        if hold_audio and ai is not None and si is not None:
            ta = parts[ai]
            sa = src_streams[si]
            ta_unbatched = ta.ndim == 3
            if ta_unbatched:
                ta = ta.unsqueeze(0)
            if sa.ndim == 3:
                sa = sa.unsqueeze(0)
            if ta.shape[1:-1] == sa.shape[1:-1]:
                src_a0 = _h3_audio_steps(ls - f_all)
                at = min(_h3_audio_steps(f_all), int(ta.shape[-1]), max(0, int(sa.shape[-1]) - src_a0))
                if at > 0:
                    ta = ta.clone()
                    ta[..., 0:at] = sa[..., src_a0 : src_a0 + at].to(device=ta.device, dtype=ta.dtype)
                    amask = masks[ai]
                    if amask.ndim == 3:
                        amask = amask.unsqueeze(0)
                    amask = amask.clone()
                    amask[..., 0:at] = 0.0
                    _feather_audio_mask(amask, 0, at, int(audio_feather_ticks or 0))
                    parts[ai] = ta.squeeze(0) if ta_unbatched else ta
                    masks[ai] = amask.squeeze(0) if ta_unbatched else amask
                    held_audio_steps = at

        out_lat = {k: v for k, v in latent.items() if k not in ("samples", "noise_mask")}
        if packed or len(parts) > 1:
            out_lat["samples"] = comfy.nested_tensor.NestedTensor(tuple(parts))
            out_lat["noise_mask"] = comfy.nested_tensor.NestedTensor(tuple(masks))
        else:
            out_lat["samples"] = parts[0]
            out_lat["noise_mask"] = masks[0]

        out_model = model
        if model is not None and originals:
            out_model = model.clone()
            out_model.add_wrapper_with_key(
                comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
                "MiniMaxH3LatentContextExtend_restore",
                _build_latent_restore_wrapper(originals, who),
            )

        report = (
            f"LatentContextExtend: held {f_held}f ({n_held}v latents, src [{ls - f_all}:{ls - f_all + f_held}])"
            f" + {held_audio_steps} audio steps ({held_audio_steps / _H3_AUDIO_HZ:.2f}s, feather={int(audio_feather_ticks or 0)})"
            f" | context_noise={cn_strength:.2f} ({cn_slots} slots)"
            f" | keystone={'ON (' + ks_key + ')' if ks_applied else 'off'}"
        )
        logging.info("[%s] %s", who, report)
        return io.NodeOutput(out_lat, out_model, int(f_all), True, report)


def _slice_tail_audio(audio_dict, duration_sec):
    if not isinstance(audio_dict, dict) or not torch.is_tensor(audio_dict.get("waveform")):
        return None
    wf = audio_dict["waveform"]
    sr = int(audio_dict.get("sample_rate", 48000))
    need = max(1, int(round(float(duration_sec) * sr)))
    cur = int(wf.shape[-1])
    if cur >= need:
        tail = wf[..., cur - need :].clone()
    else:
        pad = need - cur
        tail = F.pad(wf, (pad, 0), mode="constant", value=0.0)
    return {"waveform": tail, "sample_rate": sr}


class MiniMaxH3SeamlessExtendPrepare(io.ComfyNode):
    """Extract tail video + matching tail audio from a previous clip and anchor at frame 0 via native MiniMaxH3AddGuide."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3SeamlessExtendPrepare",
            display_name="MiniMax H3 Seamless Extend Prepare",
            category=CATEGORY,
            description=(
                "Extracts the last 22 (0.92s) or 5 (0.21s) video frames and matching tail audio from a previous clip, "
                "and anchors them at frame 0 via native MiniMaxH3AddGuide so motion velocity, lighting, and soundscape "
                "continue seamlessly into the new clip. Works with both T2V/I2V and Ref2V/RefPack conditioning."
            ),
            inputs=[
                io.Conditioning.Input("conditioning"),
                io.Latent.Input("latent", tooltip="Empty target H3 AV latent from ImageToVideo / RefPackCondition."),
                io.Vae.Input("vae", tooltip="MiniMax H3 Video VAE."),
                io.Vae.Input("audio_vae", optional=True, tooltip="MiniMax H3 Audio VAE (required to anchor tail audio)."),
                io.Image.Input("prev_images", optional=True, tooltip="Frames of the previous clip to seamlessly continue."),
                io.Audio.Input("prev_audio", optional=True, tooltip="Soundtrack of the previous clip to continue seamlessly."),
                io.Boolean.Input("enabled", default=True, tooltip="When False (or when prev_images is unconnected), passes conditioning through untouched."),
                io.Combo.Input("overlap_frames", options=_OVERLAP_CHOICES, default=_OVERLAP_CHOICES[0]),
                io.Boolean.Input("anchor_audio", default=True, tooltip="Also anchor matching tail audio at frame 0 for seamless audio continuation."),
                io.Float.Input("fps", default=24.0, min=1.0, max=120.0, step=0.5),
            ],
            outputs=[
                io.Conditioning.Output(display_name="conditioning"),
                io.Int.Output(display_name="overlap_count"),
                io.Image.Output(display_name="tail_images"),
                io.Audio.Output(display_name="tail_audio"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        conditioning,
        latent,
        vae,
        audio_vae=None,
        prev_images=None,
        prev_audio=None,
        enabled=True,
        overlap_frames=_OVERLAP_CHOICES[0],
        anchor_audio=True,
        fps=24.0,
    ) -> io.NodeOutput:
        if not enabled or prev_images is None or not torch.is_tensor(prev_images) or prev_images.shape[0] == 0:
            dummy_img = prev_images if torch.is_tensor(prev_images) else torch.zeros((1, 64, 64, 3), dtype=torch.float32)
            dummy_aud = prev_audio if isinstance(prev_audio, dict) else {"waveform": torch.zeros((1, 2, 1), dtype=torch.float32), "sample_rate": 48000}
            return io.NodeOutput(conditioning, 0, dummy_img, dummy_aud, "Seamless extend inactive (passthrough).")

        want = _parse_overlap_choice(overlap_frames)
        avail = int(prev_images.shape[0])
        if avail >= want:
            actual = want
        elif avail >= 5:
            actual = 5
        else:
            actual = 1

        tail_imgs = prev_images[-actual:].contiguous()
        tail_dur = float(actual) / max(1.0, float(fps))
        tail_aud = _slice_tail_audio(prev_audio, tail_dur) if (anchor_audio and prev_audio is not None) else None

        from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide

        # Match Pass-1 target spatial resolution via exact resize (no aspect center-crop!)
        # so 1344x768 (1.75) -> 832x480 (1.733) -> 1344x768 never shifts/zooms left/right edges at the seam.
        guide_imgs = tail_imgs
        try:
            samples_nt = latent["samples"]
            vid_lat = samples_nt.tensors[0] if getattr(samples_nt, "is_nested", False) else samples_nt
            tgt_h = int(vid_lat.shape[3]) * 16
            tgt_w = int(vid_lat.shape[4]) * 16
            if int(tail_imgs.shape[1]) != tgt_h or int(tail_imgs.shape[2]) != tgt_w:
                guide_imgs = F.interpolate(
                    tail_imgs.permute(0, 3, 1, 2).float(),
                    size=(tgt_h, tgt_w),
                    mode="area" if int(tail_imgs.shape[1]) > tgt_h else "bilinear",
                ).permute(0, 2, 3, 1).to(tail_imgs.dtype).clamp(0.0, 1.0).contiguous()
        except Exception:
            guide_imgs = tail_imgs

        use_aud = tail_aud if (tail_aud is not None and audio_vae is not None) else None
        guided = MiniMaxH3AddGuide.execute(
            positive=conditioning,
            latent=latent,
            frame_idx=0,
            vae=vae,
            audio_vae=audio_vae if use_aud is not None else None,
            image=guide_imgs,
            audio=use_aud,
        )
        out_cond = guided[0]
        # Carry full-resolution tail frames on the keyframe so Pass-3 HD TemporalUpscaler
        # can re-encode crisp native HD guide latents instead of upscaling a 480p latent.
        if tail_imgs is not None and torch.is_tensor(tail_imgs) and int(tail_imgs.shape[0]) >= 5:
            hd_frames_cpu = tail_imgs.detach().to("cpu", dtype=torch.float16).contiguous()
            patched_cond = []
            for emb, meta in out_cond:
                opt = dict(meta)
                kfs = opt.get("minimax_keyframes")
                if kfs:
                    new_kfs = [dict(k) for k in kfs]
                    new_kfs[-1]["hd_source_frames"] = hd_frames_cpu
                    opt["minimax_keyframes"] = new_kfs
                patched_cond.append([emb, opt])
            out_cond = patched_cond
        aud_out = use_aud if use_aud is not None else {"waveform": torch.zeros((1, 2, 1), dtype=torch.float32), "sample_rate": 48000}
        report = (
            f"SeamlessExtend anchored {actual} tail frames ({tail_dur:.2f}s)"
            f"{' + matching tail audio' if use_aud is not None else ''} at frame 0."
        )
        logging.info("[MiniMaxH3SeamlessExtend] %s", report)
        return io.NodeOutput(out_cond, int(actual), tail_imgs, aud_out, report)


def _resize_images_bhwc(imgs, tgt_h, tgt_w):
    if int(imgs.shape[1]) == int(tgt_h) and int(imgs.shape[2]) == int(tgt_w):
        return imgs
    nchw = imgs.permute(0, 3, 1, 2).float()
    out = F.interpolate(nchw, size=(int(tgt_h), int(tgt_w)), mode="bilinear", align_corners=False)
    return out.permute(0, 2, 3, 1).to(imgs.dtype).clamp(0.0, 1.0)


def _match_seam_color(new_tail, ref_prev_tail, ref_new_overlap):
    """Apply gentle exponentially decaying per-channel mean/std alignment across first ~18 continuation frames."""
    if new_tail.shape[0] == 0 or ref_prev_tail.shape[0] == 0 or ref_new_overlap.shape[0] == 0:
        return new_tail
    h, w = int(new_tail.shape[1]), int(new_tail.shape[2])
    prev_h, prev_w = int(ref_prev_tail.shape[1]), int(ref_prev_tail.shape[2])
    prev_r = _resize_images_bhwc(ref_prev_tail, h, w).float()
    ov_r = ref_new_overlap.float()

    p_mean = prev_r.mean(dim=(0, 1, 2))
    p_std = prev_r.std(dim=(0, 1, 2)).clamp(min=1e-4)
    n_mean = ov_r.mean(dim=(0, 1, 2))
    n_std = ov_r.std(dim=(0, 1, 2)).clamp(min=1e-4)

    # Never crush HD contrast to match a lower-resolution 480p draft tail clip.
    if prev_h < int(h * 0.85) or prev_w < int(w * 0.85):
        gain = torch.ones_like(p_std)
        shift = (p_mean - n_mean).clamp(-0.03, 0.03)
    else:
        gain = (p_std / n_std).clamp(0.94, 1.06)
        shift = (p_mean - n_mean * gain).clamp(-0.04, 0.04)

    out = new_tail.clone().float()
    decay_len = min(18, int(out.shape[0]))
    for i in range(decay_len):
        alpha = math.exp(-float(i) / 6.0)
        g_i = 1.0 + alpha * (gain - 1.0)
        s_i = alpha * shift
        out[i] = (out[i] * g_i + s_i).clamp(0.0, 1.0)
    return out.to(new_tail.dtype)


def _trim_and_stitch_audio(new_audio, prev_audio, overlap_frames, fps, output_mode, crossfade_ms):
    if not isinstance(new_audio, dict) or not torch.is_tensor(new_audio.get("waveform")):
        return new_audio
    wf_new = new_audio["waveform"].float()
    sr = int(new_audio.get("sample_rate", 48000))
    ov_samples = max(0, int(round((float(overlap_frames) / max(1.0, float(fps))) * sr)))

    if output_mode == "full_stitched_clip" and isinstance(prev_audio, dict) and torch.is_tensor(prev_audio.get("waveform")):
        wf_prev = prev_audio["waveform"].float()
        prev_sr = int(prev_audio.get("sample_rate", sr))
        if prev_sr != sr and wf_prev.shape[-1] > 1:
            new_len = max(1, int(round(wf_prev.shape[-1] * (float(sr) / float(prev_sr)))))
            wf_prev = F.interpolate(wf_prev, size=new_len, mode="linear", align_corners=False)
        if wf_prev.shape[1] != wf_new.shape[1]:
            if wf_prev.shape[1] == 1 and wf_new.shape[1] == 2:
                wf_prev = wf_prev.repeat(1, 2, 1)
            else:
                wf_prev = wf_prev[:, : wf_new.shape[1], :]

        cf = max(0, int(round((float(crossfade_ms) / 1000.0) * sr)))
        cf = min(cf, int(wf_prev.shape[-1]), max(0, int(wf_new.shape[-1]) - max(0, ov_samples - cf)))
        if cf > 16 and ov_samples >= cf:
            head = wf_prev[..., :-cf]
            a_end = wf_prev[..., -cf:]
            b_start = wf_new[..., ov_samples - cf : ov_samples]
            tail = wf_new[..., ov_samples:]
            t = torch.linspace(0.0, math.pi * 0.5, cf, device=wf_new.device, dtype=torch.float32)
            blended = a_end * torch.cos(t) + b_start * torch.sin(t)
            stitched = torch.cat([head, blended, tail], dim=-1)
        else:
            tail = wf_new[..., min(ov_samples, max(0, wf_new.shape[-1] - 1)) :]
            stitched = torch.cat([wf_prev, tail], dim=-1)
        return {"waveform": stitched.to(new_audio["waveform"].dtype), "sample_rate": sr}

    # extension_only (trimmed): exact sample-aligned trim with micro 3ms de-click (preserves continuous music)
    trimmed = wf_new[..., min(ov_samples, max(0, wf_new.shape[-1] - 1)) :].clone()
    fade = min(int(round(0.003 * sr)), int(trimmed.shape[-1]))
    if fade > 8:
        ramp = torch.linspace(0.0, 1.0, fade, device=trimmed.device, dtype=torch.float32)
        trimmed[..., :fade] = trimmed[..., :fade] * ramp
    return {"waveform": trimmed.to(new_audio["waveform"].dtype), "sample_rate": sr}


class MiniMaxH3SeamlessExtendStitch(io.ComfyNode):
    """Trim or cross-blend overlap frames & audio with gentle seam color matching after a seamless extension."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3SeamlessExtendStitch",
            display_name="MiniMax H3 Seamless Extend Stitch",
            category=CATEGORY,
            description=(
                "Cleans up the overlap boundary after SeamlessExtendPrepare: aligns boundary exposure/color gently, "
                "and either trims the overlap cleanly ('extension_only' for timeline clips) or cross-blends onto the "
                "previous clip ('full_stitched_clip' for one continuous output MP4)."
            ),
            inputs=[
                io.Image.Input("new_images", tooltip="Decoded frames of the newly generated extension clip."),
                io.Int.Input("overlap_frames", default=0, min=0, max=120, step=1, tooltip="Wire from MiniMaxH3SeamlessExtendPrepare.overlap_count."),
                io.Audio.Input("new_audio", optional=True),
                io.Image.Input("prev_images", optional=True, tooltip="Previous clip frames (or tail_images) for seam color matching / full stitching."),
                io.Audio.Input("prev_audio", optional=True),
                io.Combo.Input(
                    "output_mode",
                    options=["extension_only (trimmed)", "full_stitched_clip"],
                    default="extension_only (trimmed)",
                    tooltip="'extension_only' outputs only the new continuation frames (ideal for H3 Studio timeline); 'full_stitched_clip' outputs prev + blended extension.",
                ),
                io.Boolean.Input("color_match_seam", default=True, tooltip="Apply exponentially decaying per-channel color/exposure matching across the first ~18 continuation frames."),
                io.Int.Input("blend_frames", default=4, min=0, max=12, step=1, tooltip="Raised-cosine visual cross-dissolve frames at the seam in full_stitched_clip mode."),
                io.Int.Input("audio_crossfade_ms", default=60, min=0, max=250, step=10, tooltip="Equal-power cosine audio crossfade in full_stitched_clip mode."),
                io.Float.Input("fps", default=24.0, min=1.0, max=120.0, step=0.5),
            ],
            outputs=[
                io.Image.Output(display_name="images"),
                io.Audio.Output(display_name="audio"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        new_images,
        overlap_frames=0,
        new_audio=None,
        prev_images=None,
        prev_audio=None,
        output_mode="extension_only (trimmed)",
        color_match_seam=True,
        blend_frames=4,
        audio_crossfade_ms=60,
        fps=24.0,
    ) -> io.NodeOutput:
        ov = int(overlap_frames or 0)
        if ov <= 0 or ov >= int(new_images.shape[0]):
            return io.NodeOutput(new_images, new_audio, "No overlap trim applied (overlap_frames=0).")

        new_tail = new_images[ov:].contiguous()
        has_prev = prev_images is not None and torch.is_tensor(prev_images) and int(prev_images.shape[0]) > 0

        if color_match_seam and has_prev:
            win = min(3, ov, int(prev_images.shape[0]))
            new_tail = _match_seam_color(new_tail, prev_images[-win:], new_images[ov - win : ov])

        if output_mode == "full_stitched_clip" and has_prev:
            tgt_h, tgt_w = int(new_tail.shape[1]), int(new_tail.shape[2])
            prev_resized = _resize_images_bhwc(prev_images, tgt_h, tgt_w)
            bf = min(int(blend_frames), ov, int(prev_resized.shape[0]))
            if bf > 0:
                head = prev_resized[:-bf]
                p_end = prev_resized[-bf:].float()
                n_ov = new_images[ov - bf : ov].float()
                if color_match_seam:
                    n_ov = _match_seam_color(n_ov, prev_resized[-bf:], n_ov)
                w_ramp = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, bf + 2, device=p_end.device)[1:-1]))
                w_ramp = w_ramp.view(bf, 1, 1, 1)
                blended = (p_end * (1.0 - w_ramp) + n_ov * w_ramp).clamp(0.0, 1.0).to(new_tail.dtype)
                out_imgs = torch.cat([head, blended, new_tail], dim=0)
            else:
                out_imgs = torch.cat([prev_resized, new_tail], dim=0)
        else:
            out_imgs = new_tail

        out_aud = _trim_and_stitch_audio(new_audio, prev_audio, ov, fps, output_mode, audio_crossfade_ms)
        report = (
            f"SeamlessStitch ({output_mode}): trimmed {ov} overlap frames -> {int(out_imgs.shape[0])}f "
            f"(color_match={bool(color_match_seam)})"
        )
        logging.info("[MiniMaxH3SeamlessExtend] %s", report)
        return io.NodeOutput(out_imgs, out_aud, report)
