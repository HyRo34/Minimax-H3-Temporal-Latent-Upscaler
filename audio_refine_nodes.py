"""Native MiniMax H3 AudioRefine nodes (freeze video stream, refine audio in full video context)."""
import hashlib
import logging
import time

import torch

import comfy.model_management as model_management
import comfy.model_sampling
import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import comfy.utils
from comfy_api.latest import io

from .helpers import CATEGORY


def _build_audio_refine_mask(samples_tensor, audio_denoise_strength=1.0, preserve_head_frames=0, fps=24.0):
    if not getattr(samples_tensor, "is_nested", False):
        raise ValueError("MiniMaxH3AudioRefine expects a packed MiniMax H3 AV NestedTensor latent.")
    streams = samples_tensor.unbind()
    if len(streams) < 2:
        raise ValueError("MiniMaxH3AudioRefine requires both video and audio streams in the AV latent.")
    vid_z, aud_z = streams[0], streams[1]
    video_mask = torch.zeros_like(vid_z, dtype=torch.float32)
    audio_mask = torch.full_like(aud_z, float(audio_denoise_strength), dtype=torch.float32)

    if int(preserve_head_frames) > 0:
        from comfy.ldm.minimax.model import FRAME_RESCALE

        scaled_frames = float(preserve_head_frames) * (24.0 / max(1.0, float(fps)))
        head_t = int(round(scaled_frames * float(FRAME_RESCALE)))
        head_t = max(0, min(head_t, int(audio_mask.shape[-1]) - 1))
        if head_t > 0:
            audio_mask[..., :head_t] = 0.0
            ramp = min(4, int(audio_mask.shape[-1]) - head_t)
            if ramp > 0:
                weights = torch.linspace(0.2, 1.0, ramp, device=audio_mask.device, dtype=torch.float32)
                audio_mask[..., head_t : head_t + ramp] = weights * float(audio_denoise_strength)

    return comfy.nested_tensor.NestedTensor([video_mask, audio_mask]), vid_z, aud_z


def _derive_audio_seed(vid_z, seed):
    if int(seed) > 0:
        return int(seed)
    h = hashlib.sha1()
    sample = vid_z.detach().float().cpu().reshape(-1)
    step = max(1, sample.numel() // 256)
    h.update(sample[::step].numpy().tobytes())
    return (int.from_bytes(h.digest()[:4], "little") % 2_147_483_000) + 77


class MiniMaxH3AudioRefineMask(io.ComfyNode):
    """Attach a freeze-video / denoise-audio NestedTensor noise_mask to an H3 AV latent."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AudioRefineMask",
            display_name="MiniMax H3 Audio Refine Mask",
            category=CATEGORY,
            description=(
                "Locks the video latent stream (mask=0.0) while exposing only the audio stream (mask=1.0) "
                "for secondary audio-only refinement in the full context of the finished video."
            ),
            inputs=[
                io.Latent.Input("samples"),
                io.Float.Input(
                    "audio_denoise_strength",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip="Audio mask value (1.0 = full audio refinement).",
                ),
                io.Int.Input(
                    "preserve_head_frames",
                    default=0,
                    min=0,
                    max=300,
                    step=1,
                    tooltip="Optional pixel-frame count at the clip head whose audio stays locked (e.g. 22 for seamless extensions).",
                ),
            ],
            outputs=[io.Latent.Output(display_name="masked_samples")],
        )

    @classmethod
    def execute(cls, samples, audio_denoise_strength=1.0, preserve_head_frames=0) -> io.NodeOutput:
        mask_nested, _, _ = _build_audio_refine_mask(
            samples["samples"],
            audio_denoise_strength=audio_denoise_strength,
            preserve_head_frames=preserve_head_frames,
        )
        out = samples.copy()
        out["noise_mask"] = mask_nested
        return io.NodeOutput(out)


class MiniMaxH3AudioRefine(io.ComfyNode):
    """All-in-one pure-base AudioRefine pass: freezes Pass-1 video bit-identically and refines audio in video context."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AudioRefine",
            display_name="MiniMax H3 Audio Refine",
            category=CATEGORY,
            description=(
                "Runs an audio-only pure-base refinement pass (CFG=1.0) on a sampled MiniMax H3 AV latent. "
                "Fixes muddy/droning 4-step turbo audio while keeping the Pass-1 video stream 100% bit-identical."
            ),
            inputs=[
                io.Model.Input("model", tooltip="MiniMax H3 model (connect base shifted model or turbo model with bypass_turbo_loras=True)."),
                io.Conditioning.Input("conditioning", tooltip="Pass-1 conditioning."),
                io.Latent.Input("samples", tooltip="Pass-1 sampled AV latent."),
                io.Boolean.Input("enabled", default=True, tooltip="When False, passes samples through in 0.0ms."),
                io.Int.Input("steps", default=12, min=4, max=24, step=1, tooltip="Pure-base audio denoising steps (10-16 gives crisp undistilled H3 audio)."),
                io.Float.Input(
                    "denoise",
                    default=1.0,
                    min=0.15,
                    max=1.0,
                    step=0.05,
                    tooltip="1.0 re-synthesizes crisp audio from scratch in video context; 0.65-0.85 polishes Pass-1 audio timing.",
                ),
                io.Float.Input(
                    "shift_audio",
                    default=3.0,
                    min=1.0,
                    max=10.0,
                    step=0.25,
                    tooltip="Flow shift for the audio refinement trajectory (3.0 matches native MiniMax H3 audio).",
                ),
                io.Combo.Input("sampler_name", options=["euler", "er_sde", "dpmpp_2m"], default="euler"),
                io.Combo.Input("scheduler", options=["beta", "simple"], default="beta"),
                io.Int.Input("seed", default=0, min=0, max=2147483647, step=1, tooltip="0 = auto-derive fresh offset seed from latent."),
                io.Int.Input(
                    "preserve_head_frames",
                    default=0,
                    min=0,
                    max=300,
                    step=1,
                    optional=True,
                    tooltip="Optional pixel-frame count at the start whose audio stays locked (wire from SeamlessExtendPrepare.overlap_count).",
                ),
                io.Boolean.Input(
                    "bypass_turbo_loras",
                    default=True,
                    optional=True,
                    tooltip="Temporarily disable MiniMaxH3MultiBypassLoRA hooks during AudioRefine so audio uses pure undistilled base weights.",
                ),
            ],
            outputs=[
                io.Latent.Output(display_name="samples"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        conditioning,
        samples,
        enabled=True,
        steps=8,
        denoise=1.0,
        shift_audio=3.0,
        sampler_name="euler",
        scheduler="beta",
        seed=0,
        preserve_head_frames=0,
        bypass_turbo_loras=True,
    ) -> io.NodeOutput:
        if not enabled:
            return io.NodeOutput(samples, "AudioRefine bypassed (enabled=False).")

        t0 = time.perf_counter()
        samples_tensor = samples["samples"]
        mask_nested, orig_vid, orig_aud = _build_audio_refine_mask(
            samples_tensor,
            audio_denoise_strength=1.0,
            preserve_head_frames=int(preserve_head_frames or 0),
        )

        # Clone model and align video & audio shifts to shift_audio so audio_scale == 1.0 and every step hits audio flow cleanly
        m = model.clone()

        class _AudioRefineSampling(comfy.model_sampling.ModelSamplingAV, comfy.model_sampling.CONST):
            pass

        shift_v = max(6.0, float(shift_audio))
        orig_ms = m.get_model_object("model_sampling")
        ms = _AudioRefineSampling(model.model.model_config)
        ms.set_parameters(shift=shift_v, audio_shift=float(shift_audio))
        if hasattr(orig_ms, "noise_scale"):
            ms.set_noise_scale(orig_ms.noise_scale)
        m.add_object_patch("model_sampling", ms)
        m.model_options = m.model_options.copy()
        to = dict(m.model_options.get("transformer_options", {}))
        to["minimax_h3_sigma_shift_video"] = shift_v
        to["minimax_h3_sigma_shift_audio"] = float(shift_audio)
        m.model_options["transformer_options"] = to
        if bypass_turbo_loras:
            # Keep _h3_bypass_hooks and injections intact so _h3_bypass_gate_wrapper cleanly
            # restores module.forward = original_forward (pass_id=-1) without stranding hooks.
            m.model_options["_h3_audio_refine_bypass_loras"] = True

        steps_i = max(2, int(steps))
        denoise_f = max(0.10, min(1.0, float(denoise)))
        if denoise_f < 0.999:
            full_steps = max(steps_i + 1, int(round(steps_i / denoise_f)))
            full_sigmas = comfy.samplers.calculate_sigmas(ms, str(scheduler), full_steps)
            sigmas = full_sigmas[-(steps_i + 1) :].clone()
        else:
            sigmas = comfy.samplers.calculate_sigmas(ms, str(scheduler), steps_i)

        run_seed = _derive_audio_seed(orig_vid, seed)
        latent_image = comfy.sample.fix_empty_latent_channels(m, samples_tensor)
        noise = comfy.sample.prepare_noise(latent_image, run_seed, samples.get("batch_index"))

        from comfy_extras.nodes_custom_sampler import Guider_Basic

        guider = Guider_Basic(m)
        guider.set_conds(conditioning)
        guider.set_cfg(1.0)
        sampler = comfy.samplers.sampler_object(str(sampler_name))

        import latent_preview

        callback = latent_preview.prepare_callback(m, max(1, sigmas.shape[-1] - 1))
        disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED

        out_samples = guider.sample(
            noise,
            latent_image,
            sampler,
            sigmas,
            denoise_mask=mask_nested,
            callback=callback,
            disable_pbar=disable_pbar,
            seed=run_seed,
        )

        # Guarantee bit-identical original video stream + newly refined audio stream
        out_streams = out_samples.unbind()
        refined_aud = out_streams[1].to(device=orig_aud.device, dtype=orig_aud.dtype)
        repacked = comfy.nested_tensor.NestedTensor([orig_vid.clone(), refined_aud])

        out = samples.copy()
        out["samples"] = repacked
        out.pop("noise_mask", None)

        dt = time.perf_counter() - t0
        report = (
            f"AudioRefine OK in {dt:.1f}s | steps={steps_i} denoise={denoise_f:.2f} "
            f"shift={shift_audio:.1f} {sampler_name}/{scheduler} bypass_loras={bool(bypass_turbo_loras)} "
            f"head_lock={int(preserve_head_frames or 0)}f (video bit-identical)"
        )
        logging.info("[MiniMaxH3AudioRefine] %s", report)
        model_management.soft_empty_cache()
        return io.NodeOutput(out, report)
