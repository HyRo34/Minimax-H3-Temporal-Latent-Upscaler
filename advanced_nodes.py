"""Pass-3 frequency-split detail anchor & temporal stabilization node for MiniMax H3."""
import logging
import math

import torch
import torch.nn.functional as F
import comfy.patcher_extension
from comfy.nested_tensor import NestedTensor
from comfy_api.latest import io

from .helpers import CATEGORY
from .bypass_lora import _get_active_pass_context
from . import probes as _probes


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

        def _apply_model_spatial_sigma(executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options=None, **kwargs):
            if transformer_options is None:
                transformer_options = {}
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
