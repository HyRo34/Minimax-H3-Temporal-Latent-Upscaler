"""Training-free Text Encoder Looping (TEL) and Qwen3-VL Vision Caching for MiniMax H3."""
from collections import OrderedDict
import contextlib
import hashlib
import logging
import threading
import time

import torch
import comfy.model_prefetch
from comfy_api.latest import io

from .helpers import CATEGORY

_TEL_LOCAL = threading.local()
_VISION_CACHE_MAX = 64
_VISION_CACHE = OrderedDict()
_VISION_CACHE_LOCK = threading.Lock()


def _tensor_fingerprint(tensor, extra_tag=""):
    """Fast, collision-resistant content fingerprint for image/video reference tensors."""
    t = tensor.detach()
    if t.is_cuda:
        t = t.cpu()
    t = t.contiguous()
    h = hashlib.sha1()
    h.update(str(tuple(t.shape)).encode("ascii"))
    h.update(str(t.dtype).encode("ascii"))
    h.update(str(extra_tag).encode("ascii"))
    n = t.numel()
    if n <= 65536:
        h.update(t.view(torch.uint8).numpy().tobytes())
    else:
        flat = t.reshape(-1)
        step = max(1, n // 4096)
        sample = flat[::step].contiguous().view(torch.uint8).numpy().tobytes()
        h.update(sample)
        h.update(flat[-1024:].contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _install_qwen_tel_hooks():
    """Install non-invasive, thread-local-gated TEL + vision-cache hooks on ComfyUI's Llama2_ and MiniMaxQwen3VL."""
    try:
        from comfy.text_encoders import llama as comfy_llama
        from comfy.text_encoders import minimax as comfy_minimax
    except Exception as exc:
        logging.warning("[MiniMaxH3 TEL] Could not import ComfyUI text encoder modules: %s", exc)
        return False

    if not getattr(comfy_llama.Llama2_, "_h3_tel_patched", False):
        orig_forward = comfy_llama.Llama2_.forward

        def _tel_llama_forward(
            self,
            x,
            attention_mask=None,
            embeds=None,
            num_tokens=None,
            intermediate_output=None,
            final_layer_norm_intermediate=True,
            dtype=None,
            position_ids=None,
            embeds_info=None,
            past_key_values=None,
            input_ids=None,
            deepstack_embeds=None,
            visual_pos_masks=None,
            decode_buffers=None,
            freqs_cis=None,
        ):
            if embeds_info is None:
                embeds_info = []
            cfg = getattr(_TEL_LOCAL, "cfg", None)
            if (
                cfg is None
                or not cfg.get("enabled", False)
                or int(cfg.get("extra_loops", 0)) <= 0
                or past_key_values is not None
                or len(self.layers) < 4
            ):
                return orig_forward(
                    self,
                    x,
                    attention_mask=attention_mask,
                    embeds=embeds,
                    num_tokens=num_tokens,
                    intermediate_output=intermediate_output,
                    final_layer_norm_intermediate=final_layer_norm_intermediate,
                    dtype=dtype,
                    position_ids=position_ids,
                    embeds_info=embeds_info,
                    past_key_values=past_key_values,
                    input_ids=input_ids,
                    deepstack_embeds=deepstack_embeds,
                    visual_pos_masks=visual_pos_masks,
                    decode_buffers=decode_buffers,
                    freqs_cis=freqs_cis,
                )

            num_layers = len(self.layers)
            start_layer = max(0, min(int(cfg["start_layer"]), num_layers - 1))
            end_layer = max(start_layer, min(int(cfg["end_layer"]), num_layers - 1))
            extra_loops = max(0, int(cfg["extra_loops"]))
            blend_alpha = float(cfg.get("blend_alpha", 1.0))
            preserve_rms = bool(cfg.get("preserve_rms", True))
            token_scope = str(cfg.get("token_scope", "all_tokens"))

            t0 = time.perf_counter()
            if embeds is not None:
                x = embeds
            else:
                x = self.embed_tokens(x, out_dtype=dtype)

            seq_len = x.shape[1]
            if freqs_cis is None:
                if position_ids is None:
                    position_ids = torch.arange(0, seq_len, device=x.device).unsqueeze(0)
                freqs_cis = self.compute_freqs_cis(position_ids, x.device)

            mask = None
            if attention_mask is not None:
                mask = 1.0 - attention_mask.to(x.dtype).reshape(
                    (attention_mask.shape[0], 1, -1, attention_mask.shape[-1])
                ).expand(attention_mask.shape[0], 1, seq_len, attention_mask.shape[-1])
                mask = mask.masked_fill(mask.to(torch.bool), torch.finfo(x.dtype).min / 4)

            if seq_len > 1:
                causal_mask = (
                    torch.empty(seq_len, seq_len, dtype=x.dtype, device=x.device)
                    .fill_(torch.finfo(x.dtype).min / 4)
                    .triu_(1)
                )
                mask = (mask + causal_mask) if mask is not None else causal_mask

            optimized_attention = comfy_llama.optimized_attention_for_device(
                x.device, mask=mask is not None, small_input=True
            )

            intermediate = None
            all_intermediate = None
            only_layers = None
            if intermediate_output is not None:
                if isinstance(intermediate_output, list):
                    all_intermediate = []
                    only_layers = set(intermediate_output)
                elif intermediate_output == "all":
                    all_intermediate = []
                    intermediate_output = None
                elif intermediate_output < 0:
                    intermediate_output = num_layers + intermediate_output

            # Build expanded execution sequence so comfy.model_prefetch streams layers cleanly on 8 GB VRAM.
            exec_plan = []
            for idx in range(0, end_layer + 1):
                exec_plan.append((idx, self.layers[idx], 0))
            for loop_idx in range(1, extra_loops + 1):
                for idx in range(start_layer, end_layer + 1):
                    exec_plan.append((idx, self.layers[idx], loop_idx))
            for idx in range(end_layer + 1, num_layers):
                exec_plan.append((idx, self.layers[idx], 0))

            prefetch_modules = [layer for _, layer, _ in exec_plan]
            prefetch_queue = comfy.model_prefetch.make_prefetch_queue(
                prefetch_modules, x.device, {"prefetch_dynamic_vbars": False}
            )

            x_pre_loop = None
            pre_rms = None
            rms_ratio_val = 1.0
            last_i = num_layers - 1

            for step_pos, (i, layer, loop_idx) in enumerate(exec_plan):
                if loop_idx == 0 and all_intermediate is not None:
                    if only_layers is None or (i in only_layers):
                        all_intermediate.append(x.unsqueeze(1).clone())

                def core():
                    nonlocal x
                    output, _ = layer(
                        x=x,
                        attention_mask=mask,
                        freqs_cis=freqs_cis,
                        optimized_attention=optimized_attention,
                        past_key_value=None,
                    )
                    x = output

                comfy.model_prefetch.prefetch_queue_pop(
                    prefetch_queue,
                    x.device,
                    layer,
                    x.dtype,
                    core=core,
                    enable_graph=False,
                    malloc_scope="block",
                )

                # DeepStack visual features inject only on the initial pass (never double-added on loops).
                if loop_idx == 0 and deepstack_embeds is not None and i < len(deepstack_embeds):
                    x[visual_pos_masks] = x[visual_pos_masks] + deepstack_embeds[i].to(x)

                if loop_idx == 0 and i == end_layer:
                    x_pre_loop = x.clone()
                    if preserve_rms:
                        pre_rms = x_pre_loop.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                elif loop_idx == extra_loops and i == end_layer and x_pre_loop is not None:
                    if preserve_rms and pre_rms is not None:
                        post_rms = x.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                        rms_ratio_val = float((post_rms / pre_rms).mean().item())
                        x = (x.float() * (pre_rms / post_rms)).to(x.dtype)
                    if blend_alpha < 1.0:
                        x = (x_pre_loop.float() + blend_alpha * (x.float() - x_pre_loop.float())).to(x.dtype)
                    if token_scope == "text_only" and visual_pos_masks is not None and bool(visual_pos_masks.any()):
                        x[visual_pos_masks] = x_pre_loop[visual_pos_masks]
                    del x_pre_loop
                    x_pre_loop = None

                if loop_idx == 0 and i == intermediate_output:
                    intermediate = x.clone()
                if loop_idx == 0:
                    last_i = i

            comfy.model_prefetch.prefetch_queue_pop(
                prefetch_queue, x.device, None, malloc_scope="block"
            )

            if only_layers is not None and (last_i + 1) in only_layers:
                all_intermediate.append(x.unsqueeze(1).clone())
            if self.norm is not None:
                x = self.norm(x)
            if all_intermediate is not None and only_layers is None:
                all_intermediate.append(x.unsqueeze(1).clone())
            if all_intermediate is not None:
                intermediate = torch.cat(all_intermediate, dim=1)
            if intermediate is not None and final_layer_norm_intermediate and self.norm is not None:
                intermediate = self.norm(intermediate)

            dt = time.perf_counter() - t0
            logging.info(
                "[MiniMaxH3 TEL] layers=%d..%d extra_loops=%d (%dx) alpha=%.2f preserve_rms=%s (raw_rms_ratio=%.3f) scope=%s seq=%d in %.2fs",
                start_layer,
                end_layer,
                extra_loops,
                extra_loops + 1,
                blend_alpha,
                preserve_rms,
                rms_ratio_val,
                token_scope,
                seq_len,
                dt,
            )
            return x, intermediate

        comfy_llama.Llama2_.forward = _tel_llama_forward
        comfy_llama.Llama2_._h3_tel_patched = True

    if not getattr(comfy_minimax.MiniMaxQwen3VL, "_h3_vcache_patched", False):
        orig_preprocess = comfy_minimax.MiniMaxQwen3VL.preprocess_embed

        def _cached_preprocess_embed(self, embed, device):
            cfg = getattr(_TEL_LOCAL, "cfg", None)
            use_cache = bool(cfg.get("vision_cache", True)) if cfg is not None else False
            if not use_cache or not isinstance(embed, dict) or embed.get("type") != "image" or not torch.is_tensor(embed.get("data")):
                return orig_preprocess(self, embed, device)

            # Key by encoder class/model_type (not object id) so Vision Cache survives 8 GB VRAM TE unload/reload!
            tag = f"{type(self).__name__}:{getattr(self, 'model_type', '')}:{int(bool(embed.get('minimax_video_block', False)))}"
            key = _tensor_fingerprint(embed["data"], tag)
            with _VISION_CACHE_LOCK:
                hit = _VISION_CACHE.get(key)
                if hit is not None:
                    _VISION_CACHE.move_to_end(key)
                    merged_cpu, grid_cpu, ds_cpu = hit
                    stats = cfg.setdefault("_vcache_stats", {"hits": 0, "misses": 0})
                    stats["hits"] += 1
                    return merged_cpu.to(device=device), {
                        "grid": grid_cpu.to(device=device),
                        "deepstack": [d.to(device=device) for d in ds_cpu],
                    }

            merged, extra = orig_preprocess(self, embed, device)
            if merged is not None and isinstance(extra, dict) and "grid" in extra and "deepstack" in extra:
                entry = (
                    merged.detach().cpu(),
                    extra["grid"].detach().cpu(),
                    [d.detach().cpu() for d in extra["deepstack"]],
                )
                with _VISION_CACHE_LOCK:
                    _VISION_CACHE[key] = entry
                    _VISION_CACHE.move_to_end(key)
                    while len(_VISION_CACHE) > _VISION_CACHE_MAX:
                        _VISION_CACHE.popitem(last=False)
                stats = cfg.setdefault("_vcache_stats", {"hits": 0, "misses": 0})
                stats["misses"] += 1
            return merged, extra

        comfy_minimax.MiniMaxQwen3VL.preprocess_embed = _cached_preprocess_embed
        comfy_minimax.MiniMaxQwen3VL._h3_vcache_patched = True

    return True


class _TELClipWrapper:
    """Thin proxy around a cloned ComfyUI CLIP that activates TEL/vision-cache only during its own encode calls."""

    def __init__(self, inner_clip, cfg):
        self._inner = inner_clip
        self._cfg = dict(cfg)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def clone(self):
        return _TELClipWrapper(self._inner.clone(), self._cfg)

    @contextlib.contextmanager
    def _active(self):
        prev = getattr(_TEL_LOCAL, "cfg", None)
        local_cfg = dict(self._cfg)
        local_cfg["_vcache_stats"] = {"hits": 0, "misses": 0}
        _TEL_LOCAL.cfg = local_cfg
        try:
            yield local_cfg
        finally:
            _TEL_LOCAL.cfg = prev
            stats = local_cfg.get("_vcache_stats") or {}
            if stats.get("hits", 0) or stats.get("misses", 0):
                logging.info(
                    "[MiniMaxH3 TEL] Vision cache: %d hit(s), %d miss(es).",
                    stats.get("hits", 0),
                    stats.get("misses", 0),
                )

    def encode_from_tokens(self, *args, **kwargs):
        with self._active():
            return self._inner.encode_from_tokens(*args, **kwargs)

    def encode_from_tokens_scheduled(self, *args, **kwargs):
        with self._active():
            return self._inner.encode_from_tokens_scheduled(*args, **kwargs)

    def encode(self, *args, **kwargs):
        with self._active():
            return self._inner.encode(*args, **kwargs)


class MiniMaxH3TextEncoderLoop(io.ComfyNode):
    """Training-free Text Encoder Looping (TEL) + Qwen3-VL Vision Cache for MiniMax H3."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3TextEncoderLoop",
            display_name="MiniMax H3 Text Encoder Loop (TEL)",
            category=CATEGORY,
            description=(
                "Training-free Text Encoder Looping (TEL) for MiniMax H3's Qwen3-VL-32B encoder. "
                "Re-runs a middle block of transformer layers during text encoding (0% DiT slowdown, "
                "0 extra VRAM via comfy.model_prefetch) to sharpen prompt comprehension, physics, and "
                "reduce morphing. Also caches Qwen3-VL vision features in CPU RAM so prompt tweaks on "
                "Ref2V/FL2V inputs skip redundant Vision Transformer passes."
            ),
            inputs=[
                io.Clip.Input("clip"),
                io.Boolean.Input("enabled", default=True, tooltip="Enable Text Encoder Looping (set False for bit-identical passthrough)."),
                io.Int.Input("start_layer", default=27, min=0, max=49, step=1, tooltip="First Qwen3-VL layer in the looped block (inclusive; 50 total layers 0..49)."),
                io.Int.Input("end_layer", default=30, min=0, max=49, step=1, tooltip="Last Qwen3-VL layer in the looped block (inclusive)."),
                io.Int.Input("extra_loops", default=2, min=0, max=8, step=1, tooltip="Extra passes over [start_layer..end_layer] (0=stock, 1=2x, 2=3x, 3=4x)."),
                io.Float.Input("blend_alpha", default=1.0, min=0.0, max=1.0, step=0.05, tooltip="Residual blend between pre-loop and post-loop hidden states (1.0=full looped state, 0.5=damped blend)."),
                io.Boolean.Input("preserve_rms", default=True, tooltip="Rescale per-token RMS back to pre-loop magnitude after extra loops to prevent Layer-50 norm drift."),
                io.Combo.Input(
                    "token_scope",
                    options=["all_tokens", "text_only"],
                    default="text_only",
                    tooltip="'text_only' (recommended) keeps <Picture>/<Video> vision-pad embeddings untouched during extra loops (identical to all_tokens on T2V).",
                ),
                io.Boolean.Input("vision_cache", default=True, tooltip="Cache Qwen3-VL vision encoder outputs in CPU RAM (bit-identical speedup when tweaking prompts with the same refs)."),
            ],
            outputs=[
                io.Clip.Output(display_name="clip"),
            ],
        )

    @classmethod
    def execute(
        cls,
        clip,
        enabled=True,
        start_layer=27,
        end_layer=30,
        extra_loops=2,
        blend_alpha=1.0,
        preserve_rms=True,
        token_scope="all_tokens",
        vision_cache=True,
    ) -> io.NodeOutput:
        _install_qwen_tel_hooks()
        if not enabled and not vision_cache:
            return io.NodeOutput(clip)
        cfg = {
            "enabled": bool(enabled),
            "start_layer": int(start_layer),
            "end_layer": int(end_layer),
            "extra_loops": int(extra_loops) if enabled else 0,
            "blend_alpha": float(blend_alpha),
            "preserve_rms": bool(preserve_rms),
            "token_scope": str(token_scope),
            "vision_cache": bool(vision_cache),
        }
        base_clip = clip._inner if isinstance(clip, _TELClipWrapper) else clip
        return io.NodeOutput(_TELClipWrapper(base_clip.clone(), cfg))
