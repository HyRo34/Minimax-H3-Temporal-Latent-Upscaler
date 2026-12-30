"""Multi-Bypass LoRA stacking engine, pass-context tracking, and MiniMaxH3MultiBypassLoRA node."""
import contextlib
import logging
import math
from pathlib import Path

import folder_paths
import torch
import torch.nn.functional as F
from comfy import model_management
import comfy.lora
import comfy.lora_convert
import comfy.patcher_extension
import comfy.utils
import comfy.weight_adapter as _weight_adapter
from comfy.nested_tensor import NestedTensor
from comfy_api.latest import io

from .helpers import CATEGORY, _resolve_folder_file


def _pause_malloc_graph():
    try:
        import comfy.model_prefetch as _mp

        return _mp.pause_malloc_graph()
    except Exception:
        return contextlib.nullcontext()


def linear_input_act_bypass_safe(linear, x, input_act="swiglu", act_weight=None, act_eps=0.0,
                                 residual=None, residual_scale=None):
    """Run `comfy.ops.linear_input_act` while preserving fused SwiGLU+ConvRot+INT8 when step-gated LoRA is off."""
    import comfy.ops

    hk = getattr(linear, "_h3_bypass_hook", None)
    if hk is not None and getattr(linear, "comfy_force_forward", False) and not hk.has_active_step_entries():
        linear.comfy_force_forward = False
        try:
            return comfy.ops.linear_input_act(
                linear, x, input_act, act_weight=act_weight, act_eps=act_eps,
                residual=residual, residual_scale=residual_scale,
            )
        finally:
            linear.comfy_force_forward = True
    return comfy.ops.linear_input_act(
        linear, x, input_act, act_weight=act_weight, act_eps=act_eps,
        residual=residual, residual_scale=residual_scale,
    )

_BYPASS_LORA_STATE_CACHE = {}
_BYPASS_LORA_CACHE_MAX = 4

_H3_ACTIVE_PASS_CONTEXT = []
_H3_LAST_PASS1_AREA = [0]
_H3_CURRENT_STEP_SIGMA = [1.0]
_H3_STEP_GATED_ACTIVE = [False]
_STEP_GATED_MODES = {"p1_gt", "p1_le", "p1_le_and_p2", "after_p1_layout", "p3_gt", "p3_le"}
_TWO_PHASE_RAMP_HALF_WIDTH = 0.0


def _load_cached_lora_sd(lora_name):
    path = _resolve_folder_file("loras", lora_name)
    mtime = Path(path).stat().st_mtime
    cached = _BYPASS_LORA_STATE_CACHE.get(path)
    if cached is not None and cached[0] == mtime:
        # Refresh LRU order
        _BYPASS_LORA_STATE_CACHE[path] = _BYPASS_LORA_STATE_CACHE.pop(path)
        return cached[1]
    sd = comfy.utils.load_torch_file(path, safe_load=True)
    sd = comfy.lora_convert.convert_lora(sd)
    while len(_BYPASS_LORA_STATE_CACHE) >= _BYPASS_LORA_CACHE_MAX:
        _BYPASS_LORA_STATE_CACHE.pop(next(iter(_BYPASS_LORA_STATE_CACHE)))
    _BYPASS_LORA_STATE_CACHE[path] = (mtime, sd)
    return sd


def _estimate_h3_tokens(latent_image, latent_shapes, conds):
    """Return (video_t, video_h, video_w, video_tokens, static_ref_tokens, synced_ref_tok_per_t)."""
    vid_shape = None
    if latent_shapes and len(latent_shapes) >= 1 and len(latent_shapes[0]) == 5:
        vid_shape = latent_shapes[0]
    elif isinstance(latent_image, NestedTensor) and latent_image.tensors and latent_image.tensors[0].ndim == 5:
        vid_shape = tuple(latent_image.tensors[0].shape)
    elif torch.is_tensor(latent_image) and latent_image.ndim == 5:
        vid_shape = tuple(latent_image.shape)
    if vid_shape is None:
        return 0, 0, 0, 0, 0, 0
    t, h, w = int(vid_shape[2]), int(vid_shape[3]), int(vid_shape[4])
    tokens_per_t = max(1, ((h + 1) // 2) * ((w + 1) // 2))
    vid_tokens = t * tokens_per_t
    static_ref_tokens = 0
    synced_ref_tok_per_t = 0
    seen_ids = set()
    for cond_list in (conds or {}).values():
        if not isinstance(cond_list, (list, tuple)):
            continue
        for item in cond_list:
            if not isinstance(item, dict):
                continue
            model_conds = item.get("model_conds") if isinstance(item.get("model_conds"), dict) else {}
            payload_obj = model_conds.get("minimax_payload")
            payload = getattr(payload_obj, "cond", None) if payload_obj is not None else None
            refs = item.get("minimax_refs") or (payload.get("refs") if isinstance(payload, dict) else None)
            for r in (refs or ()):
                rid = id(r)
                if rid in seen_ids:
                    continue
                seen_ids.add(rid)
                km = r.get("keep_mask") if isinstance(r, dict) else None
                km_count = int(km.sum().item()) if (torch.is_tensor(km) and km.dtype == torch.bool) else None
                if r.get("kind") in ("video", "video_audio") and r.get("latent_t"):
                    rt = int(r["latent_t"])
                    r_per_t = ((int(r["latent_h"]) + 1) // 2) * ((int(r["latent_w"]) + 1) // 2)
                    if rt == t:
                        if km_count is not None:
                            synced_ref_tok_per_t += max(1, (km_count + rt - 1) // rt)
                        else:
                            synced_ref_tok_per_t += r_per_t
                    else:
                        static_ref_tokens += km_count if km_count is not None else (rt * r_per_t)
                elif r.get("kind") == "image" and r.get("latent_h"):
                    full_n = ((int(r["latent_h"]) + 1) // 2) * ((int(r["latent_w"]) + 1) // 2)
                    static_ref_tokens += km_count if km_count is not None else full_n
            kfs = item.get("minimax_keyframes") or (payload.get("keyframes") if isinstance(payload, dict) else None)
            for kf in (kfs or ()):
                if not isinstance(kf, dict):
                    continue
                kid = id(kf)
                if kid in seen_ids:
                    continue
                seen_ids.add(kid)
                klat = kf.get("latent")
                if torch.is_tensor(klat) and klat.ndim == 5:
                    kt, kh, kw = int(klat.shape[2]), int(klat.shape[3]), int(klat.shape[4])
                    k_per_t = max(1, ((kh + 1) // 2) * ((kw + 1) // 2))
                    if kt >= max(5, t // 2):
                        synced_ref_tok_per_t += k_per_t
                    else:
                        static_ref_tokens += kt * k_per_t
    return t, h, w, vid_tokens, static_ref_tokens, synced_ref_tok_per_t


def _get_active_pass_context():
    return _H3_ACTIVE_PASS_CONTEXT[-1] if _H3_ACTIVE_PASS_CONTEXT else (1, 1.0)


def _is_zero_noise_tensor(noise):
    if noise is None:
        return False
    if isinstance(noise, NestedTensor):
        parts = noise.unbind()
        return bool(parts) and all((part.numel() == 0 or not bool(part.any().item())) for part in parts if torch.is_tensor(part))
    if torch.is_tensor(noise):
        return noise.numel() == 0 or not bool(noise.any().item())
    return False


def _infer_h3_pass_id(start_sigma, h_lat, w_lat, synced_ref_per_t, is_p1_continuation=False):
    lat_area = int(h_lat) * int(w_lat)
    if start_sigma > 0.92:
        if lat_area > 0:
            _H3_LAST_PASS1_AREA[0] = lat_area
        return 1
    p1_area = _H3_LAST_PASS1_AREA[0]
    is_upscaled = (lat_area > int(p1_area * 1.25)) if p1_area > 0 else (lat_area > 2200)
    if is_p1_continuation and not is_upscaled:
        return 1
    return 3 if (is_upscaled or synced_ref_per_t > 0) else 2


def _get_forced_pass_id(conds):
    for cond_list in (conds or {}).values():
        if not isinstance(cond_list, (list, tuple)):
            continue
        for item in cond_list:
            if isinstance(item, dict) and item.get("_h3_force_pass_id") is not None:
                try:
                    return int(item["_h3_force_pass_id"])
                except (TypeError, ValueError):
                    pass
    return None


def _estimate_active_bypass_lora_gb(model_patcher, pass_id, start_sigma):
    if model_patcher is None:
        return 0.0
    stack = getattr(model_patcher, "model_options", {}).get("_h3_bypass_lora_stack")
    if not stack:
        return 0.22 if getattr(model_patcher, "injections", None) else 0.0
    total_bytes = 0
    seen_adapters = set()
    for _, adapter, strength, gate_mode, split_sigma in stack:
        if abs(float(strength)) < 1e-6:
            continue
        if gate_mode is not None and not _bypass_gate_allows(gate_mode, split_sigma, pass_id, start_sigma):
            continue
        aid = id(adapter)
        if aid in seen_adapters:
            continue
        seen_adapters.add(aid)
        if isinstance(adapter, tuple) and len(adapter) == 2 and adapter[0] in ("bias_diff", "weight_diff"):
            if torch.is_tensor(adapter[1]):
                total_bytes += int(adapter[1].numel()) * min(2, int(adapter[1].element_size()))
            continue
        ws = getattr(adapter, "weights", None)
        if isinstance(ws, (list, tuple)):
            for w in ws:
                if torch.is_tensor(w):
                    # Cast to bf16/fp16 (2 bytes/elem) at inject time on quantized models
                    total_bytes += int(w.numel()) * min(2, int(w.element_size()))
        elif torch.is_tensor(ws):
            total_bytes += int(ws.numel()) * min(2, int(ws.element_size()))
    return total_bytes / (1024 ** 3)


def _h3_bypass_gate_wrapper(sample_fn, *args, **kwargs):
    sigmas = kwargs.get("sigmas")
    if sigmas is None and len(args) > 3:
        sigmas = args[3]
    latent_image = kwargs.get("latent_image")
    if latent_image is None and len(args) > 1:
        latent_image = args[1]
    latent_shapes = kwargs.get("latent_shapes")
    guider = getattr(sample_fn, "class_obj", None)
    start_sigma = float(sigmas[0].item()) if (torch.is_tensor(sigmas) and sigmas.numel() > 0) else 1.0
    _, h_lat, w_lat, _, _, synced_ref_per_t = _estimate_h3_tokens(
        latent_image, latent_shapes, getattr(guider, "conds", None) if guider is not None else None
    )
    noise_in = kwargs.get("noise", args[0] if len(args) > 0 else None)
    mask_in = kwargs.get("denoise_mask", args[4] if len(args) > 4 else None)
    is_p1_cont = (start_sigma <= 0.92 and mask_in is None and _is_zero_noise_tensor(noise_in))
    forced_pid = _get_forced_pass_id(getattr(guider, "conds", None) if guider is not None else None)
    pass_id = forced_pid if forced_pid is not None else _infer_h3_pass_id(
        start_sigma, h_lat, w_lat, synced_ref_per_t, is_p1_continuation=is_p1_cont
    )
    hooks = None
    force_disable = False
    if guider is not None and getattr(guider, "model_patcher", None) is not None:
        hooks = guider.model_patcher.model_options.get("_h3_bypass_hooks")
        force_disable = bool(guider.model_patcher.model_options.get("_h3_audio_refine_bypass_loras", False))
    if force_disable:
        pass_id = -1
    _H3_ACTIVE_PASS_CONTEXT.append((pass_id, start_sigma))
    try:
        if hooks:
            changed = False
            for hk in hooks:
                if hk.sync_for_pass(pass_id, start_sigma):
                    changed = True
            if changed:
                model_management.soft_empty_cache()
        return sample_fn(*args, **kwargs)
    finally:
        _H3_ACTIVE_PASS_CONTEXT.pop()


def _h3_track_step_sigma_wrapper(executor, x, timestep, *args, **kwargs):
    prev = _H3_CURRENT_STEP_SIGMA[0]
    prev_flag = _H3_STEP_GATED_ACTIVE[0]
    _H3_STEP_GATED_ACTIVE[0] = True
    cur_sigma = None
    try:
        if torch.is_tensor(timestep) and timestep.numel() > 0:
            cur_sigma = float(timestep.flatten()[0].item()) / 1000.0
            _H3_CURRENT_STEP_SIGMA[0] = cur_sigma
    except Exception:
        pass
    # On Pass 1's dense layout steps (sigma >= 0.972, covering both Step 1 layout and Step 2
    # before 25% Pass-1 Quality Guard switches to Spark-Attn), drop the temporary dense graph
    # so the remaining Spark+LoRA finish steps share one unbroken prefetch graph (0 graph breaks).
    pass_id, _ = _get_active_pass_context()
    is_p1_layout_step = (pass_id == 1 and cur_sigma is not None and cur_sigma >= 0.972)
    if is_p1_layout_step:
        try:
            import comfy.model_prefetch

            comfy.model_prefetch.malloc_graph_end()
        except Exception:
            pass
    try:
        return executor(x, timestep, *args, **kwargs)
    finally:
        _H3_CURRENT_STEP_SIGMA[0] = prev
        _H3_STEP_GATED_ACTIVE[0] = prev_flag
        if is_p1_layout_step:
            try:
                import comfy.model_prefetch

                # Drop Step-1's empty/dense graph before Step-2 begins so Steps 2..N record
                # one clean Spark+LoRA prefetch graph with 0 graph breaks / 0 rogues.
                comfy.model_prefetch.cleanup_malloc_graph()
            except Exception:
                pass


def _bypass_gate_allows(gate_mode, split_sigma, pass_id, start_sigma):
    if gate_mode is None or gate_mode == "all":
        return True
    if gate_mode == "p1":
        return pass_id == 1
    if gate_mode == "p2":
        return pass_id == 2
    if gate_mode == "p3":
        return pass_id == 3
    if gate_mode == "p12":
        return pass_id in (1, 2)
    if gate_mode == "p23":
        return pass_id in (2, 3)
    if gate_mode in ("p1_gt", "p1_le"):
        return pass_id == 1
    if gate_mode == "p1_le_and_p2":
        return pass_id in (1, 2)
    if gate_mode in ("p3_gt", "p3_le"):
        return pass_id == 3
    if gate_mode == "after_p1_layout":
        return True
    if gate_mode == "gt":
        return start_sigma > split_sigma
    if gate_mode == "le":
        return start_sigma <= split_sigma
    return True


def _step_gate_weight(gate_mode, split_sigma, pass_id, step_sigma, ramp_hw=_TWO_PHASE_RAMP_HALF_WIDTH):
    """Return smooth cosine blend weight in [0.0, 1.0] for Pass-1 / Pass-3 sigma-band LoRAs."""
    if gate_mode not in _STEP_GATED_MODES:
        return 1.0
    if gate_mode == "after_p1_layout" and pass_id != 1:
        return 1.0
    if gate_mode == "p1_le_and_p2" and pass_id == 2:
        return 1.0
    if gate_mode in ("p3_gt", "p3_le"):
        if pass_id != 3:
            return 0.0
        hi = float(split_sigma) + float(ramp_hw)
        lo = float(split_sigma) - float(ramp_hw)
        if step_sigma >= hi:
            ramp_in = 0.0
        elif step_sigma <= lo:
            ramp_in = 1.0
        else:
            u = (hi - step_sigma) / max(1e-6, hi - lo)
            ramp_in = 0.5 * (1.0 - math.cos(math.pi * u))
        return (1.0 - ramp_in) if gate_mode == "p3_gt" else ramp_in
    if pass_id != 1:
        return 0.0
    hi = float(split_sigma) + float(ramp_hw)
    lo = float(split_sigma) - float(ramp_hw)
    if step_sigma >= hi:
        ramp_in = 0.0
    elif step_sigma <= lo:
        ramp_in = 1.0
    else:
        # Smooth cosine transition 0 -> 1 as sigma falls from hi -> lo
        u = (hi - step_sigma) / max(1e-6, hi - lo)
        ramp_in = 0.5 * (1.0 - math.cos(math.pi * u))
    if gate_mode == "p1_gt":
        return 1.0 - ramp_in
    return ramp_in


class _MultiBypassForwardHook:
    """Single per-module bypass hook supporting N stacked LoRAs with chunked in-place addmm_ and clean VRAM eject."""

    def __init__(self, module, entries, mod_key=""):
        self.module = module
        self.mod_key = str(mod_key or "")
        # entries: list of (adapter, strength, gate_mode, split_sigma)
        self.entries = list(entries)
        self.has_gated = any(e[2] is not None for e in self.entries)
        self.has_step_gated = any(e[2] in _STEP_GATED_MODES for e in self.entries)
        self.injected = False
        self._compute_dtype = None
        self._adaln_dtype = None
        self._active_key = None
        self.original_forward = None
        self.original_force_forward = False
        self.gpu_entries = None

    def inject(self, compute_dtype=None, adaln_dtype=None):
        if self.injected:
            return
        self.injected = True
        self._compute_dtype = compute_dtype
        self._adaln_dtype = adaln_dtype
        pass_id, start_sigma = _get_active_pass_context()
        self.sync_for_pass(pass_id, start_sigma)

    def _resolve_upload_dtype(self):
        mk = self.mod_key
        if mk.endswith(".adaln_proj.linear"):
            if self._adaln_dtype in (torch.float32, torch.float16, torch.bfloat16):
                return self._adaln_dtype
            if self._compute_dtype in (torch.float32, torch.float16, torch.bfloat16):
                return self._compute_dtype
        if mk.endswith((".video_out", ".audio_out", ".video_patch_proj", ".audio_patch_proj")):
            return torch.float32
        if self._compute_dtype in (torch.float32, torch.float16, torch.bfloat16):
            return self._compute_dtype
        if hasattr(self.module, "weight") and self.module.weight is not None:
            w_dt = self.module.weight.dtype
            if w_dt in (torch.float32, torch.float16, torch.bfloat16):
                return w_dt
        return None

    def sync_for_pass(self, pass_id, start_sigma):
        if not self.injected:
            return False
        if pass_id == -1:
            active_indices = ()
        else:
            active_indices = tuple(
                idx
                for idx, (_, strength, gate_mode, split_sigma) in enumerate(self.entries)
                if abs(float(strength)) >= 1e-6
                and (gate_mode is None or _bypass_gate_allows(gate_mode, split_sigma, pass_id, start_sigma))
            )
        if active_indices == self._active_key:
            return False

        self.gpu_entries = None
        if not active_indices:
            if self.original_forward is not None:
                self.module.forward = self.original_forward
                self.module.comfy_force_forward = self.original_force_forward
                if getattr(self.module, "_h3_bypass_hook", None) is self:
                    self.module._h3_bypass_hook = None
                self.original_forward = None
            self._active_key = ()
            return True

        import comfy.weight_adapter.bypass as _bypass_mod
        import comfy.weight_adapter.lora as _lora_mod

        device = model_management.get_torch_device()
        dtype = self._resolve_upload_dtype()

        mod_info = _bypass_mod.get_module_type_info(self.module)
        prepared = []
        for idx in active_indices:
            adapter, strength, gate_mode, split_sigma = self.entries[idx]
            if isinstance(adapter, tuple) and len(adapter) == 2 and adapter[0] == "bias_diff":
                diff_b = adapter[1]
                scale = float(strength)
                if abs(scale) < 1e-12:
                    continue
                diff_g = diff_b.to(device=device, dtype=dtype) if dtype is not None else diff_b.to(device=device)
                prepared.append(["bias_diff", diff_g, scale, gate_mode, split_sigma])
            elif isinstance(adapter, tuple) and len(adapter) == 2 and adapter[0] == "weight_diff":
                diff_w = adapter[1]
                scale = float(strength)
                if abs(scale) < 1e-12:
                    continue
                diff_g = diff_w.to(device=device, dtype=dtype) if dtype is not None else diff_w.to(device=device)
                prepared.append(["weight_diff", diff_g, scale, gate_mode, split_sigma])
            elif (
                isinstance(adapter, _lora_mod.LoRAAdapter)
                and not mod_info["is_conv"]
                and adapter.weights is not None
                and adapter.weights[3] is None
                and adapter.weights[4] is None
            ):
                up, down, alpha = adapter.weights[0], adapter.weights[1], adapter.weights[2]
                rank = down.shape[0]
                scale = (float(alpha) / float(rank) if alpha is not None else 1.0) * float(strength)
                if abs(scale) < 1e-12:
                    continue
                up_g = up.to(device=device, dtype=dtype) if dtype is not None else up.to(device=device)
                down_g = down.to(device=device, dtype=dtype) if dtype is not None else down.to(device=device)
                prepared.append(["linear_lora", up_g, down_g, scale, gate_mode, split_sigma])
            else:
                import copy as _copy

                adp = _copy.copy(adapter)
                adp.multiplier = float(strength)
                adp.is_conv = mod_info["is_conv"]
                adp.conv_dim = mod_info["conv_dim"]
                adp.kernel_size = mod_info["kernel_size"]
                adp.in_channels = mod_info["in_channels"]
                adp.out_channels = mod_info["out_channels"]
                adp.kw_dict = (
                    {
                        "stride": mod_info["stride"],
                        "padding": mod_info["padding"],
                        "dilation": mod_info["dilation"],
                        "groups": mod_info["groups"],
                    }
                    if mod_info["is_conv"]
                    else {}
                )
                if hasattr(adp, "weights") and adp.weights is not None:
                    ws = adp.weights
                    if isinstance(ws, (list, tuple)):
                        moved = [
                            (w.to(device=device, dtype=dtype) if dtype is not None else w.to(device=device))
                            if isinstance(w, torch.Tensor)
                            else w
                            for w in ws
                        ]
                        adp.weights = tuple(moved) if isinstance(ws, tuple) else moved
                    elif isinstance(ws, torch.Tensor):
                        adp.weights = ws.to(device=device, dtype=dtype) if dtype is not None else ws.to(device=device)
                prepared.append(["generic", adp, gate_mode, split_sigma])

        self.gpu_entries = prepared
        if self.original_forward is None:
            self.original_forward = self.module.forward
            self.original_force_forward = getattr(self.module, "comfy_force_forward", False)
            self.module.comfy_force_forward = True
            self.module._h3_bypass_hook = self
            self.module.forward = self._forward
        self._active_key = active_indices
        return True

    def has_active_step_entries(self) -> bool:
        entries = self.gpu_entries
        if not entries:
            return False
        if not self.has_step_gated:
            return True
        pass_id, _ = _get_active_pass_context()
        step_sigma = _H3_CURRENT_STEP_SIGMA[0]
        for entry in entries:
            gm = entry[-2]
            if gm not in _STEP_GATED_MODES:
                return True
            if _step_gate_weight(gm, entry[-1], pass_id, step_sigma) > 1e-4:
                return True
        return False

    def _forward(self, x, *args, **kwargs):
        base_out = self.original_forward(x, *args, **kwargs)
        entries = self.gpu_entries
        if not entries:
            return base_out
        check_step = self.has_step_gated
        if check_step:
            pass_id, _ = _get_active_pass_context()
            step_sigma = _H3_CURRENT_STEP_SIGMA[0]
        x2 = None
        o2 = None
        n = 0
        for entry in entries:
            kind = entry[0]
            step_w = 1.0
            if check_step:
                gm = entry[-2]
                if gm in _STEP_GATED_MODES:
                    step_w = _step_gate_weight(gm, entry[-1], pass_id, step_sigma)
                    if step_w <= 1e-4:
                        continue
            if kind == "bias_diff":
                diff_b, scale = entry[1], entry[2]
                eff_scale = scale * step_w
                if diff_b.device != base_out.device or diff_b.dtype != base_out.dtype:
                    with _pause_malloc_graph():
                        diff_b = diff_b.to(device=base_out.device, dtype=base_out.dtype)
                    entry[1] = diff_b
                if not base_out.is_contiguous():
                    base_out = base_out.contiguous()
                    o2 = None
                base_out.add_(diff_b, alpha=eff_scale)
                continue
            if kind == "weight_diff":
                diff_w, scale = entry[1], entry[2]
                eff_scale = scale * step_w
                if diff_w.device != x.device or diff_w.dtype != x.dtype:
                    with _pause_malloc_graph():
                        diff_w = diff_w.to(device=x.device, dtype=x.dtype)
                    entry[1] = diff_w
                if x2 is None:
                    x2 = x.reshape(-1, x.shape[-1])
                    n = x2.shape[0]
                if o2 is None:
                    if not base_out.is_contiguous():
                        base_out = base_out.contiguous()
                    o2 = base_out.reshape(-1, base_out.shape[-1])
                for i in range(0, n, 16384):
                    o2[i:i + 16384].addmm_(x2[i:i + 16384], diff_w.t(), alpha=eff_scale)
                continue
            if kind == "linear_lora":
                up, down, scale = entry[1], entry[2], entry[3]
                eff_scale = scale * step_w
                if up.device != x.device or up.dtype != x.dtype:
                    with _pause_malloc_graph():
                        up = up.to(device=x.device, dtype=x.dtype)
                    entry[1] = up
                if down.device != x.device or down.dtype != x.dtype:
                    with _pause_malloc_graph():
                        down = down.to(device=x.device, dtype=x.dtype)
                    entry[2] = down
                if x2 is None:
                    x2 = x.reshape(-1, x.shape[-1])
                    n = x2.shape[0]
                if o2 is None:
                    if not base_out.is_contiguous():
                        base_out = base_out.contiguous()
                    o2 = base_out.reshape(-1, base_out.shape[-1])
                with _pause_malloc_graph():
                    for i in range(0, n, 16384):
                        h = F.linear(x2[i:i + 16384], down)
                        o2[i:i + 16384].addmm_(h, up.t(), alpha=eff_scale)
                        del h
            else:
                adp = entry[1]
                with _pause_malloc_graph():
                    delta = adp.h(x, base_out)
                    if step_w < 0.9999:
                        delta = delta * step_w
                    out_g = adp.g(base_out + delta)
                    if out_g.shape == base_out.shape and out_g.dtype == base_out.dtype:
                        base_out.copy_(out_g)
                    else:
                        base_out = out_g
                    del delta, out_g
                x2 = None
                o2 = None
        return base_out

    def eject(self):
        if self.original_forward is not None:
            self.module.forward = self.original_forward
            self.module.comfy_force_forward = self.original_force_forward
            if getattr(self.module, "_h3_bypass_hook", None) is self:
                self.module._h3_bypass_hook = None
            self.original_forward = None
        self.gpu_entries = None
        self.injected = False
        self._active_key = None


def _get_submodule_by_key(model, key):
    module = model
    try:
        for part in key.split("."):
            module = module[int(part)] if part.isdigit() else getattr(module, part)
        return module
    except (AttributeError, IndexError, KeyError):
        return None


def _append_bypass_lora_stack(model, loaded_specs):
    """Stack one or more loaded bypass LoRA dicts onto model without overwriting previous bypass LoRAs.

    loaded_specs: list of (loaded_dict, strength, gate_mode, split_sigma)
      - gate_mode: None (all passes), 'gt' (start_sigma > split_sigma), or 'le' (start_sigma <= split_sigma).
    """
    m = model.clone()
    prev_stack = list(m.model_options.get("_h3_bypass_lora_stack", ()))
    model_sd = m.model.state_dict()
    model_sd_keys = set(model_sd.keys())
    added_hooks = 0
    matched_keys = set()
    skipped_shape_mismatch = 0

    for loaded, strength, gate_mode, split_sigma in loaded_specs:
        strength = float(strength)
        if abs(strength) < 1e-6 or not loaded:
            continue
        regular_patches = {}
        for key, patch_data in loaded.items():
            if isinstance(patch_data, _weight_adapter.WeightAdapterBase):
                if key in model_sd_keys:
                    mod_key = key[:-7] if key.endswith(".weight") else key
                    mod = _get_submodule_by_key(m.model, mod_key)
                    base_w = model_sd.get(key)
                    if mod is not None and hasattr(mod, "out_features") and hasattr(mod, "in_features"):
                        logical_out, logical_in = int(mod.out_features), int(mod.in_features)
                    elif torch.is_tensor(base_w) and base_w.ndim == 2:
                        logical_out, logical_in = int(base_w.shape[0]), int(base_w.shape[1])
                    else:
                        logical_out = logical_in = None
                    ws = getattr(patch_data, "weights", None)
                    if (
                        logical_out is not None
                        and isinstance(ws, (list, tuple))
                        and len(ws) >= 2
                        and torch.is_tensor(ws[0])
                        and torch.is_tensor(ws[1])
                        and ws[0].ndim == 2
                        and ws[1].ndim == 2
                        and (ws[0].shape[0] != logical_out or ws[1].shape[1] != logical_in)
                    ):
                        skipped_shape_mismatch += 1
                        continue
                    prev_stack.append((mod_key, patch_data, strength, gate_mode, float(split_sigma)))
                    added_hooks += 1
                    matched_keys.add(key)
            elif (
                key.endswith(".weight")
                and key in model_sd_keys
                and isinstance(patch_data, tuple)
                and len(patch_data) >= 2
                and patch_data[0] == "diff"
                and isinstance(patch_data[1], (tuple, list))
                and len(patch_data[1]) >= 1
                and torch.is_tensor(patch_data[1][0])
                and patch_data[1][0].ndim == 2
            ):
                mod_key = key[:-7]
                mod = _get_submodule_by_key(m.model, mod_key)
                diff_w = patch_data[1][0]
                if mod is not None and hasattr(mod, "out_features") and hasattr(mod, "in_features"):
                    if diff_w.shape[0] != int(mod.out_features) or diff_w.shape[1] != int(mod.in_features):
                        skipped_shape_mismatch += 1
                        continue
                    prev_stack.append((mod_key, ("weight_diff", diff_w), strength, gate_mode, float(split_sigma)))
                    added_hooks += 1
                    matched_keys.add(key)
                else:
                    regular_patches[key] = patch_data
            elif (
                key.endswith(".bias")
                and key in model_sd_keys
                and isinstance(patch_data, tuple)
                and len(patch_data) >= 2
                and patch_data[0] == "diff"
                and isinstance(patch_data[1], (tuple, list))
                and len(patch_data[1]) >= 1
                and torch.is_tensor(patch_data[1][0])
            ):
                mod_key = key[:-5]
                prev_stack.append((mod_key, ("bias_diff", patch_data[1][0]), strength, gate_mode, float(split_sigma)))
                added_hooks += 1
                matched_keys.add(key)
            else:
                regular_patches[key] = patch_data
        if regular_patches:
            matched_keys.update(m.add_patches(regular_patches, strength))
    if skipped_shape_mismatch:
        logging.warning(
            "[MiniMaxH3MultiBypassLoRA] Skipped %d shape-mismatched LoRA tensor(s) (e.g. unpruned 2688-dim AdaLN LoRA on pruned 8-dim checkpoint).",
            skipped_shape_mismatch,
        )

    if not prev_stack:
        return m, matched_keys

    grouped = {}
    has_gated = False
    for mod_key, adapter, strength, gate_mode, split_sigma in prev_stack:
        grouped.setdefault(mod_key, []).append((adapter, strength, gate_mode, split_sigma))
        if gate_mode is not None:
            has_gated = True

    hooks = []
    for mod_key, entries in grouped.items():
        module = _get_submodule_by_key(m.model, mod_key)
        if module is not None and hasattr(module, "weight"):
            hooks.append(_MultiBypassForwardHook(module, entries, mod_key=mod_key))

    if hooks:
        def _inject_all(model_patcher):
            comp_dt = getattr(getattr(model_patcher, "model", None), "manual_cast_dtype", None)
            if comp_dt not in (torch.float16, torch.bfloat16):
                try:
                    md = model_patcher.model_dtype()
                    if md in (torch.float16, torch.bfloat16):
                        comp_dt = md
                except Exception:
                    comp_dt = None
            if comp_dt not in (torch.float16, torch.bfloat16):
                load_dev = getattr(model_patcher, "load_device", None)
                if load_dev is not None and load_dev.type == "cpu":
                    comp_dt = torch.float32
                else:
                    comp_dt = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
            adaln_dt = comp_dt
            dm_obj = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
            if getattr(dm_obj, "use_adaln_curves", False):
                tbl = getattr(dm_obj, "adaln_t_table", None)
                if torch.is_tensor(tbl) and tbl.dtype in (torch.float32, torch.float16, torch.bfloat16):
                    adaln_dt = tbl.dtype
            for hk in hooks:
                hk.inject(compute_dtype=comp_dt, adaln_dtype=adaln_dt)

        def _eject_all(model_patcher):
            for hk in hooks:
                hk.eject()

        m.set_injections(
            "bypass_lora",
            [comfy.patcher_extension.PatcherInjection(inject=_inject_all, eject=_eject_all)],
        )
        m.model_options["_h3_bypass_lora_stack"] = prev_stack
        m.model_options["_h3_bypass_hooks"] = hooks
        if has_gated:
            m.add_wrapper_with_key(
                comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
                "MiniMaxH3_bypass_lora_gate",
                _h3_bypass_gate_wrapper,
            )
            if any(e[3] in _STEP_GATED_MODES for e in prev_stack):
                m.add_wrapper_with_key(
                    comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
                    "MiniMaxH3_bypass_step_sigma_tracker",
                    _h3_track_step_sigma_wrapper,
                )
    return m, matched_keys


def _install_fast_bypass_lora_patch():
    """Enable chunked in-place addmm_ bypass LoRAs and true multi-LoRA stacking on native LoraLoaderBypassModelOnly."""
    try:
        import comfy.weight_adapter.bypass as _bypass_mod
        import comfy.weight_adapter.lora as _lora_mod
        import comfy.sd as _comfy_sd

        if not getattr(_comfy_sd, "_h3_multi_bypass_patched", False):
            _orig_load_bypass = _comfy_sd.load_bypass_lora_for_models

            def _h3_stacking_load_bypass(model, clip, lora, strength_model, strength_clip):
                if model is None:
                    return _orig_load_bypass(model, clip, lora, strength_model, strength_clip)
                key_map = comfy.lora.model_lora_keys_unet(model.model, {})
                conv_lora = comfy.lora_convert.convert_lora(lora)
                loaded = comfy.lora.load_lora(conv_lora, key_map)
                new_model, _ = _append_bypass_lora_stack(model, [(loaded, strength_model, None, 0.90)])
                new_clip = None
                if clip is not None:
                    _, new_clip = _orig_load_bypass(None, clip, lora, 0.0, strength_clip)
                return (new_model, new_clip)

            _comfy_sd.load_bypass_lora_for_models = _h3_stacking_load_bypass
            _comfy_sd._h3_multi_bypass_patched = True

        if getattr(_bypass_mod.BypassForwardHook, "_h3_fast_addmm_patched", False):
            return
        _orig_bypass_fwd = _bypass_mod.BypassForwardHook._bypass_forward

        def _h3_fast_bypass_forward(self, x, *args, **kwargs):
            adapter = self.adapter
            if (
                isinstance(adapter, _lora_mod.LoRAAdapter)
                and not getattr(adapter, "is_conv", False)
                and adapter.weights is not None
                and adapter.weights[3] is None
                and adapter.weights[4] is None
            ):
                base_out = self.original_forward(x, *args, **kwargs)
                up, down, alpha = adapter.weights[0], adapter.weights[1], adapter.weights[2]
                rank = down.shape[0]
                scale = (float(alpha) / float(rank) if alpha is not None else 1.0) * float(getattr(adapter, "multiplier", 1.0))
                if abs(scale) < 1e-12:
                    return base_out
                if up.device != x.device or up.dtype != x.dtype:
                    up = up.to(device=x.device, dtype=x.dtype)
                if down.device != x.device or down.dtype != x.dtype:
                    down = down.to(device=x.device, dtype=x.dtype)
                x2 = x.reshape(-1, x.shape[-1])
                o2 = base_out.reshape(-1, base_out.shape[-1])
                if not o2.is_contiguous():
                    base_out = base_out.contiguous()
                    o2 = base_out.reshape(-1, base_out.shape[-1])
                n = x2.shape[0]
                for i in range(0, n, 16384):
                    h = F.linear(x2[i:i + 16384], down)
                    o2[i:i + 16384].addmm_(h, up.t(), alpha=scale)
                return base_out
            return _orig_bypass_fwd(self, x, *args, **kwargs)

        _bypass_mod.BypassForwardHook._bypass_forward = _h3_fast_bypass_forward
        _bypass_mod.BypassForwardHook._h3_fast_addmm_patched = True
    except Exception:
        pass


class MiniMaxH3MultiBypassLoRA(io.ComfyNode):
    """Stack up to 4 Bypass LoRAs (chainable) with per-LoRA pass selection, fast in-place addmm_, and zero overwrite."""

    PASS_SCOPES = [
        "all_passes (Pass 1 + 2 + 3)",
        "pass1_only",
        "pass1_and_pass2",
        "pass2_only",
        "pass3_only",
        "pass2_and_pass3",
        "pass1_layout_only (sigma > split)",
        "pass1_finish_only (sigma <= split)",
        "pass1_finish_and_pass2 (P1 sigma <= split + P2)",
        "after_pass1_layout (P1 finish + P2 + P3)",
        "pass3_high_sigma (sigma > p3_split)",
        "pass3_low_sigma (sigma <= p3_split)",
    ]

    _SCOPE_TO_GATE = {
        "all_passes (Pass 1 + 2 + 3)": None,
        "pass1_only": "p1",
        "pass1_and_pass2": "p12",
        "pass2_only": "p2",
        "pass3_only": "p3",
        "pass2_and_pass3": "p23",
        "pass1_layout_only (sigma > split)": "p1_gt",
        "pass1_finish_only (sigma <= split)": "p1_le",
        "pass1_finish_and_pass2 (P1 sigma <= split + P2)": "p1_le_and_p2",
        "after_pass1_layout (P1 finish + P2 + P3)": "after_p1_layout",
        "pass3_high_sigma (sigma > p3_split)": "p3_gt",
        "pass3_low_sigma (sigma <= p3_split)": "p3_le",
    }

    @classmethod
    def define_schema(cls):
        loras = ["none"] + folder_paths.get_filename_list("loras")
        return io.Schema(
            node_id="MiniMaxH3MultiBypassLoRA",
            display_name="MiniMax H3 Multi-Bypass LoRA Stack",
            category=CATEGORY,
            description=(
                "Stacks up to 4 Bypass LoRAs cleanly with independent per-LoRA pass selection (All Passes, Pass 1 Only, "
                "Pass 1+2, Pass 2 Only, Pass 3 Only, or Pass 2+3). Chainable with additional Multi-Bypass LoRA nodes "
                "or native LoraLoaderBypassModelOnly without overwriting, using chunked in-place addmm_ (0s UNET reload)."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("lora_1", options=loras, default="none", tooltip="LoRA 1 (e.g. Singularity, Anime, Style, or Character LoRA)."),
                io.Float.Input("strength_1", default=1.0, min=-2.0, max=2.0, step=0.05),
                io.Combo.Input("passes_1", options=cls.PASS_SCOPES, default="all_passes (Pass 1 + 2 + 3)", tooltip="Which pass(es) LoRA 1 applies to (e.g. pass1_only for Singularity, all_passes for Anime)."),
                io.Combo.Input("lora_2", options=loras, default="none", tooltip="LoRA 2 stacked cleanly on top of LoRA 1."),
                io.Float.Input("strength_2", default=1.0, min=-2.0, max=2.0, step=0.05),
                io.Combo.Input("passes_2", options=cls.PASS_SCOPES, default="all_passes (Pass 1 + 2 + 3)", tooltip="Which pass(es) LoRA 2 applies to."),
                io.Combo.Input("lora_3", options=loras, default="none", tooltip="LoRA 3 stacked cleanly."),
                io.Float.Input("strength_3", default=1.0, min=-2.0, max=2.0, step=0.05),
                io.Combo.Input("passes_3", options=cls.PASS_SCOPES, default="all_passes (Pass 1 + 2 + 3)", tooltip="Which pass(es) LoRA 3 applies to."),
                io.Combo.Input("lora_4", options=loras, default="none", tooltip="LoRA 4 stacked cleanly."),
                io.Float.Input("strength_4", default=1.0, min=-2.0, max=2.0, step=0.05),
                io.Combo.Input("passes_4", options=cls.PASS_SCOPES, default="all_passes (Pass 1 + 2 + 3)", tooltip="Which pass(es) LoRA 4 applies to."),
                io.Boolean.Input(
                    "exclude_audio",
                    default=True,
                    optional=True,
                    tooltip="Skip audio_patch_proj / final_layer.audio_out LoRA weights so visual/anime style LoRAs (like Frieren) do not degrade H3 audio. Set False only for audio/voice LoRAs.",
                ),
                io.Float.Input(
                    "split_sigma",
                    default=0.85,
                    min=0.20,
                    max=0.99,
                    step=0.01,
                    optional=True,
                    tooltip="Sigma boundary for Two-Phase Pass-1 scopes (pass1_layout_only runs when sigma > split_sigma; pass1_finish_only & after_pass1_layout engage when sigma <= split_sigma).",
                ),
                io.Float.Input(
                    "pass3_split_sigma",
                    default=0.42,
                    min=0.15,
                    max=0.85,
                    step=0.01,
                    optional=True,
                    tooltip="Sigma boundary for 2-step Pass-3 Native/Refiner Graft scopes (pass3_high_sigma runs on Step 1 when sigma > pass3_split_sigma; pass3_low_sigma engages on Step 2 when sigma <= pass3_split_sigma).",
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
        lora_1="none",
        strength_1=1.0,
        passes_1="all_passes (Pass 1 + 2 + 3)",
        lora_2="none",
        strength_2=1.0,
        passes_2="all_passes (Pass 1 + 2 + 3)",
        lora_3="none",
        strength_3=1.0,
        passes_3="all_passes (Pass 1 + 2 + 3)",
        lora_4="none",
        strength_4=1.0,
        passes_4="all_passes (Pass 1 + 2 + 3)",
        exclude_audio=True,
        split_sigma=0.85,
        pass3_split_sigma=0.42,
    ):
        _install_fast_bypass_lora_patch()
        slots = [
            (lora_1, strength_1, passes_1),
            (lora_2, strength_2, passes_2),
            (lora_3, strength_3, passes_3),
            (lora_4, strength_4, passes_4),
        ]
        active = [
            (name, float(st), str(scope))
            for name, st, scope in slots
            if name and name != "none" and abs(float(st)) > 1e-6
        ]
        if not active:
            return io.NodeOutput(model)

        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        specs = []
        excluded_audio_keys = 0
        for name, st, scope in active:
            loaded = comfy.lora.load_lora(_load_cached_lora_sd(name), key_map)
            if exclude_audio and isinstance(loaded, dict):
                filtered = {}
                for mod_key, adapter in loaded.items():
                    if "audio" in str(mod_key).lower():
                        excluded_audio_keys += 1
                    else:
                        filtered[mod_key] = adapter
                loaded = filtered
            gate_mode = cls._SCOPE_TO_GATE.get(scope, None)
            eff_split = float(pass3_split_sigma) if gate_mode in ("p3_gt", "p3_le") else float(split_sigma)
            specs.append((loaded, st, gate_mode, eff_split))
        out_model, matched = _append_bypass_lora_stack(model, specs)
        audio_note = f", excluded {excluded_audio_keys} audio weights" if excluded_audio_keys else ""
        logging.info(
            "[MiniMaxH3MultiBypassLoRA] Stacked %d LoRA(s) (%d matched weights%s): %s",
            len(active),
            len(matched),
            audio_note,
            ", ".join(f"{n}@{s:g}[{sc.split(' ')[0]}]" for n, s, sc in active),
        )
        return io.NodeOutput(out_model)
