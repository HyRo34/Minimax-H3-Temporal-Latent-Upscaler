"""Dedicated clean-room MiniMax H3 Temporal Hourglass node and stateless per-invocation engine.

Wired after `MiniMaxH3FastPatch` (and compatible with `MiniMaxH3RefAttention` / RAMP,
`_H3DiffusionCache`, `Auto-OOM Guard` context windows, and per-token video denoise masks).
"""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import comfy.model_prefetch
import comfy.patcher_extension
import folder_paths
from comfy.ldm.minimax.model import rope_rotation_table
from comfy_api.latest import io

from .bypass_lora import _H3_ACTIVE_PASS_CONTEXT, _H3_LAST_PASS1_AREA, _get_active_pass_context
from .helpers import CATEGORY, _probe_options
from .hourglass_groups import (
    TokenGroupPlan,
    build_spatiotemporal_plan,
    make_light_kv_attention_override,
)
from . import probes as _probes

HOURGLASS_WRAPPER_KEY = "minimax_h3_temporal_hourglass"
HOURGLASS_STATE_KEY = "_h3_temporal_hourglass_call_state"
HOURGLASS_HINT_KEY = "_h3_temporal_hourglass_cfg"
AUTO_PASS2_MIN_TOKENS = 24000


def _make_merged_layout(layout: Any, va: int, merged_len: int) -> Any:
    """Build a lightweight layout proxy with updated trailing video segment length for RAMP coexistence."""
    segs = list(layout.segments)
    segs[-1] = (va, va + merged_len, segs[-1][2])
    return SimpleNamespace(
        segments=segs,
        seq_len=va + merged_len,
        signature=layout.signature,
        position_ids=layout.position_ids,
    )


class TemporalHourglassEngine:
    """Stateless-per-forward spatiotemporal hourglass patch for MiniMax H3's 50 DiT blocks."""

    def __init__(
        self,
        dm: Any,
        *,
        mode: str = "temporal_phase_pure",
        pass_scope: str = "auto_pass2_and_3",
        first_blocks: int = 4,
        last_blocks: int = 20,
        motion_keep_percent: float = 35.0,
        face_keep_percent: float = 15.0,
        smear_keep_percent: float = 10.0,
        disocclusion_pad: int = 2,
        compress_frozen_context: bool = True,
        pan_guard_threshold: float = 0.90,
        face_probe_name: str = "none",
        smear_probe_name: str = "none",
        temporal_light_blocks: int = 0,
        start_sigma: float = 1.0,
        end_sigma: float = 0.0,
    ) -> None:
        self.dm = dm
        self.num_blocks = len(dm.blocks)
        self.mode = str(mode)
        self.pass_scope = str(pass_scope)
        self.first_blocks = max(0, min(self.num_blocks - 1, int(first_blocks)))
        self.last_blocks = max(0, min(self.num_blocks - 1, int(last_blocks)))
        self.begin = self.first_blocks
        self.stop = self.num_blocks - self.last_blocks - 1
        self.motion_keep_percent = float(motion_keep_percent)
        self.face_keep_percent = float(face_keep_percent)
        self.smear_keep_percent = float(smear_keep_percent)
        self.disocclusion_pad = int(disocclusion_pad)
        self.compress_frozen_context = bool(compress_frozen_context)
        self.pan_guard_threshold = float(pan_guard_threshold)
        self.temporal_light_blocks = max(0, min(self.last_blocks, int(temporal_light_blocks)))
        self.start_sigma = float(start_sigma)
        self.end_sigma = float(end_sigma)

        hidden_dim = int(getattr(dm, "hidden_size", _probes.H3_HIDDEN_SIZE))
        self.face_probe = _probes.load_probe_calibrated(face_probe_name, expected_dim=hidden_dim)
        self.smear_probe = _probes.load_probe_calibrated(smear_probe_name, expected_dim=hidden_dim)
        self._logged_once: set[tuple] = set()

    def _log_once(self, key: tuple, msg: str, *args) -> None:
        if key not in self._logged_once:
            self._logged_once.add(key)
            logging.info(msg, *args)

    def _pass_allows_hourglass(
        self,
        pass_id: int,
        sigma: float,
        *,
        cur_vid_tokens: int = 0,
        has_context_window: bool = False,
    ) -> bool:
        if self.mode == "off":
            return False
        if not (self.end_sigma - 1e-6 <= sigma <= self.start_sigma + 1e-6):
            return False
        if self.pass_scope == "auto_pass2_and_3":
            if pass_id == 3:
                return True
            if pass_id == 2:
                return bool(has_context_window) or int(cur_vid_tokens) >= AUTO_PASS2_MIN_TOKENS
            return False
        if self.pass_scope == "pass2_only":
            return pass_id == 2
        if self.pass_scope == "pass3_only":
            return pass_id == 3
        if self.pass_scope == "joint_pass23":
            return pass_id in (2, 3)
        if self.pass_scope == "all_passes":
            return True
        return pass_id in (2, 3)

    def _infer_pass_id(
        self,
        transformer_options: dict,
        sigma: float,
        meta: dict[str, Any] | None = None,
        cur_area: int = 0,
    ) -> int:
        sigmas = transformer_options.get("sample_sigmas")
        s0 = float(sigmas.flatten()[0].item()) if (torch.is_tensor(sigmas) and sigmas.numel() > 0) else sigma
        if s0 >= 0.99:
            return 1
        p1_area = int(_H3_LAST_PASS1_AREA[0]) if _H3_LAST_PASS1_AREA else 0
        if p1_area > 0 and cur_area > 0:
            return 3 if cur_area > int(p1_area * 1.15) else 2
        # Trust temporal metadata spatial_scale when available (immune to Pass-1 cache skip).
        if meta is not None:
            return 3 if float(meta.get("spatial_scale", 1.0)) > 1.001 else 2
        if _H3_ACTIVE_PASS_CONTEXT:
            ctx = _get_active_pass_context()
            if isinstance(ctx, (tuple, list)) and len(ctx) >= 1:
                return int(ctx[0])
            if isinstance(ctx, dict):
                return int(ctx.get("pass_id", 1))
        return 2

    def _is_final_pass1_step(self, transformer_options: dict, sigma: float) -> bool:
        sigmas = transformer_options.get("sample_sigmas")
        if torch.is_tensor(sigmas) and sigmas.numel() >= 2:
            nonzero = sigmas[sigmas > 1e-5]
            if nonzero.numel() > 0:
                last_sigma = float(nonzero[-1].item())
                return abs(sigma - last_sigma) <= max(0.02, last_sigma * 0.05)
        return sigma <= 0.45

    def _window_indices(self, transformer_options: dict, t_steps: int) -> list[int] | None:
        win = transformer_options.get("context_window")
        if win is not None and hasattr(win, "index_list") and len(win.index_list) == t_steps:
            return [int(i) for i in win.index_list]
        return None

    def diffusion_wrapper(self, executor, x, timestep, context, transformer_options=None, **kwargs):
        """Per-forward stateless coordinator: prepares fresh call state and persists Pass-1 probes."""
        opts = dict(transformer_options) if isinstance(transformer_options, dict) else {}
        sigma = float(timestep.flatten()[0].item()) / 1000.0 if torch.is_tensor(timestep) else 0.0
        vid_x = x[0] if isinstance(x, (list, tuple)) and len(x) > 0 else x
        t_steps = int(vid_x.shape[2]) if torch.is_tensor(vid_x) and vid_x.ndim == 5 else 0
        lat_h = int(vid_x.shape[3]) if torch.is_tensor(vid_x) and vid_x.ndim == 5 else 0
        lat_w = int(vid_x.shape[4]) if torch.is_tensor(vid_x) and vid_x.ndim == 5 else 0
        rows, cols = lat_h // 2, lat_w // 2
        sigmas = opts.get("sample_sigmas")
        s0 = float(sigmas.flatten()[0].item()) if (torch.is_tensor(sigmas) and sigmas.numel() > 0) else sigma
        if s0 >= 0.99 and lat_h > 0 and lat_w > 0:
            _H3_LAST_PASS1_AREA[0] = lat_h * lat_w
        meta = _probes.get_temporal_metadata(
            video=vid_x if torch.is_tensor(vid_x) else None,
            t_steps=t_steps,
            rows=rows if rows > 0 else None,
            cols=cols if cols > 0 else None,
        )
        pass_id = self._infer_pass_id(opts, sigma, meta=meta, cur_area=lat_h * lat_w)
        cur_vid_tokens = int(t_steps) * int(rows) * int(cols)
        has_context_window = self._window_indices(opts, t_steps) is not None
        allow_merge = self._pass_allows_hourglass(
            pass_id,
            sigma,
            cur_vid_tokens=cur_vid_tokens,
            has_context_window=has_context_window,
        )
        if (
            not allow_merge
            and self.mode != "off"
            and self.pass_scope == "auto_pass2_and_3"
            and pass_id == 2
            and cur_vid_tokens > 0
            and (self.end_sigma - 1e-6 <= sigma <= self.start_sigma + 1e-6)
        ):
            self._log_once(
                f"auto_p2_skip:{cur_vid_tokens}",
                "[MiniMaxH3TemporalHourglass] Auto-skipping Pass-2 merge (%d video tokens < %d PCIe-bound floor; keeping Pass 2 native).",
                cur_vid_tokens,
                AUTO_PASS2_MIN_TOKENS,
            )

        call_state = SimpleNamespace(
            pass_id=pass_id,
            sigma=sigma,
            capture_probes=(
                pass_id == 1
                and (
                    self.face_probe is not None
                    or self.smear_probe is not None
                    or self._dump_capture_flag().is_file()
                )
                and self._is_final_pass1_step(opts, sigma)
            ),
            allow_merge=allow_merge,
            video_fp=_probes.latent_fingerprint(vid_x) if torch.is_tensor(vid_x) else "",
            meta=meta,
            active_plan=None,
            fine=None,
            merged_in=None,
            va=0,
            mod_segments=None,
            rope_freqs=None,
            merged_layout=None,
            light_plan=None,
            captured_face=None,
            captured_smear=None,
            rows=0,
            cols=0,
            t_steps=t_steps,
        )
        opts[HOURGLASS_STATE_KEY] = call_state

        out = executor(x, timestep, context, opts, **kwargs)

        if call_state.capture_probes and (call_state.captured_face is not None or call_state.captured_smear is not None):
            out_vid = out[0] if isinstance(out, (list, tuple)) and len(out) > 0 else out
            # Estimate clean x0 fingerprint for Pass-1 -> Pass-2/LatentCache lookup, plus store under `latest`.
            x0_fp = call_state.video_fp
            if torch.is_tensor(vid_x) and torch.is_tensor(out_vid) and vid_x.shape == out_vid.shape:
                try:
                    # Sample the exact 512 fingerprint elements before moving to CPU (avoids full-tensor copy).
                    import hashlib as _hl

                    v_flat = vid_x.detach().reshape(-1)
                    o_flat = out_vid.detach().reshape(-1)
                    stride = max(1, v_flat.numel() // 512)
                    s_vec = (v_flat[::stride][:512].float() - sigma * o_flat[::stride][:512].float()).to("cpu").contiguous()
                    fh = _hl.sha1()
                    fh.update(str(tuple(vid_x.shape)).encode("ascii"))
                    fh.update(s_vec.numpy().tobytes())
                    x0_fp = fh.hexdigest()[:16] or x0_fp
                except Exception as exc:
                    logging.debug("[MiniMaxH3TemporalHourglass] x0 fingerprint fallback: %s", exc)
            _probes.store_pass1_probes(
                x0_fp,
                face_map=call_state.captured_face,
                smear_map=call_state.captured_smear,
                t_steps=call_state.t_steps,
                rows=call_state.rows,
                cols=call_state.cols,
                sigma=sigma,
            )
            self._log_once(
                ("probe_capture", call_state.t_steps, call_state.rows, call_state.cols),
                "[MiniMaxH3TemporalHourglass] Captured Pass-1 Block-28 probe map(s) (%dt x %dx%d, sigma=%.3f).",
                call_state.t_steps,
                call_state.rows,
                call_state.cols,
                sigma,
            )
        return out

    def _build_plan_for_call(self, state: SimpleNamespace, args: dict) -> TokenGroupPlan | None:
        h = args["img"]
        layout = args["layout"]
        opts = args["transformer_options"]
        _, t_steps, lat_h, lat_w, _ = layout.signature
        va, vb, _ = layout.segments[-1]
        rows, cols = int(lat_h) // 2, int(lat_w) // 2
        if vb - va != int(t_steps) * rows * cols:
            return None
        state.t_steps, state.rows, state.cols, state.va = int(t_steps), rows, cols, int(va)

        mask_rows = args["mod_segments"][-1][2]
        mask_rows = mask_rows if torch.is_tensor(mask_rows) else None
        win_idx = self._window_indices(opts, int(t_steps))
        sliced = _probes.slice_temporal_metadata(
            state.meta,
            int(t_steps),
            rows,
            cols,
            device=h.device,
            window_indices=win_idx,
        )
        # Re-evaluate camera pan flags using node's pan_guard_threshold when global_means are available.
        if state.meta is not None and state.meta.get("global_means"):
            dyn_pans = [float(g) >= self.pan_guard_threshold for g in state.meta["global_means"]]
            full_pans = _probes.build_token_pan_vector(state.meta["block_dilations"], dyn_pans, int(state.meta["t_dil"]))
            sliced["token_pan"] = [full_pans[max(0, min(len(full_pans) - 1, g))] for g in sliced["global_t_indices"]]

        # Fallback to latest Pass-1 probes if metadata didn't carry them directly.
        face_map = sliced["face_map"]
        smear_map = sliced["smear_map"]
        if face_map is None or smear_map is None:
            p1 = _probes.get_pass1_probes()
            if p1 is not None:
                total_t = int(state.meta["t_dil"]) if state.meta is not None else int(t_steps)
                if face_map is None and p1.get("face_map") is not None:
                    face_map = _probes._resize_3d_map(
                        p1["face_map"], sliced["global_t_indices"], rows, cols, total_t, h.device
                    )
                if smear_map is None and p1.get("smear_map") is not None:
                    smear_map = _probes._resize_3d_map(
                        p1["smear_map"], sliced["global_t_indices"], rows, cols, total_t, h.device
                    )

        plan = build_spatiotemporal_plan(
            t_steps=int(t_steps),
            rows=rows,
            cols=cols,
            mode=self.mode,
            token_dilations=sliced["token_dilations"],
            token_pan=sliced["token_pan"],
            global_t_indices=sliced["global_t_indices"],
            device=h.device,
            diff_map=sliced["diff_map"],
            face_map=face_map,
            smear_map=smear_map,
            fine_hidden=h[va:vb] if self.mode in ("anisotropic_3d", "sim_spatial_3d", "sim_spatial_3d_strong") else None,
            mask_rows=mask_rows,
            motion_keep_percent=self.motion_keep_percent,
            face_keep_percent=self.face_keep_percent,
            smear_keep_percent=self.smear_keep_percent,
            disocclusion_pad=self.disocclusion_pad,
            # Keep Pass-3 sequential-carry anchor frames (mask=0) 100% native so every HD window attends
            # directly to uncompressed fine details (signs/buttons/belts) from the prior window.
            compress_frozen_context=(self.compress_frozen_context and state.pass_id != 3),
        )
        if plan.merged_count >= plan.native_count:
            return None
        return plan

    def _maybe_capture_probes(self, state: SimpleNamespace, block_index: int, args: dict) -> None:
        if not state.capture_probes:
            return
        need_dump = block_index == _probes.PROBE_DEFAULT_BLOCK and self._dump_capture_flag().is_file()
        need_face = self.face_probe is not None and block_index == self.face_probe[1]
        need_smear = self.smear_probe is not None and block_index == self.smear_probe[1]
        if not (need_dump or need_face or need_smear):
            return
        h = args["img"]
        layout = args["layout"]
        _, t_steps, lat_h, lat_w, _ = layout.signature
        va, vb, _ = layout.segments[-1]
        rows, cols = int(lat_h) // 2, int(lat_w) // 2
        state.t_steps, state.rows, state.cols = int(t_steps), rows, cols
        if vb - va != int(t_steps) * rows * cols:
            return
        with comfy.model_prefetch.pause_malloc_graph():
            if need_dump:
                try:
                    from safetensors.torch import save_file

                    dump_dir = Path(folder_paths.get_temp_directory()) / "h3_block28_dumps"
                    dump_dir.mkdir(parents=True, exist_ok=True)
                    grid_h = h[va:vb].detach().to(device="cpu", dtype=torch.bfloat16).reshape(int(t_steps), rows, cols, -1).contiguous()
                    out_path = dump_dir / "latest.safetensors"
                    save_file({"hidden": grid_h}, str(out_path))
                    logging.info("[MiniMaxH3TemporalHourglass] Saved Block-28 dump %s -> %s", tuple(grid_h.shape), out_path.name)
                except Exception as err:
                    logging.warning("[MiniMaxH3TemporalHourglass] Block-28 dump failed: %s", err)
            if need_face:
                f_dir, _, f_scale, f_bias = self.face_probe
                state.captured_face = _probes.score_video_grid_from_hidden(
                    h[va:vb], f_dir, int(t_steps), rows, cols, scale=f_scale, bias=f_bias
                )
            if need_smear:
                s_dir, _, s_scale, s_bias = self.smear_probe
                state.captured_smear = _probes.score_video_grid_from_hidden(
                    h[va:vb], s_dir, int(t_steps), rows, cols, scale=s_scale, bias=s_bias
                )

    @staticmethod
    def _dump_capture_flag() -> Path:
        return Path(folder_paths.get_temp_directory()) / "h3_block28_capture.flag"

    def make_block_patch(self, block_index: int, previous=None):
        """Create a chained `double_block` replacement for block `block_index`."""
        def _call_prev(b_args, b_extra):
            if previous is not None:
                return previous(b_args, b_extra)
            return b_extra["original_block"](b_args)

        def _patch(args, extra):
            opts = args.get("transformer_options") or {}
            state = opts.get(HOURGLASS_STATE_KEY)
            if state is None:
                return _call_prev(args, extra)

            # Pass-1 probe capture (zero token merging, full native path).
            if state.capture_probes:
                self._maybe_capture_probes(state, block_index, args)
                return _call_prev(args, extra)

            if not state.allow_merge:
                return _call_prev(args, extra)

            # Mode `temporal_light_kv`: native Q & MLP everywhere; rotating time-slice K/V on middle blocks.
            if self.mode == "temporal_light_kv":
                if block_index == self.begin:
                    with comfy.model_prefetch.pause_malloc_graph():
                        state.light_plan = self._build_plan_for_call(state, args)
                    if state.light_plan is not None:
                        self._log_once(
                            ("light_kv", state.pass_id, state.light_plan.native_count, state.light_plan.merged_count),
                            "[MiniMaxH3TemporalHourglass] Pass-%d Temporal light_kv active: %d -> %d K/V video tokens (blocks %d..%d).",
                            state.pass_id,
                            state.light_plan.native_count,
                            state.light_plan.merged_count,
                            self.begin,
                            self.stop,
                        )
                if state.light_plan is not None and self.begin <= block_index <= self.stop:
                    with comfy.model_prefetch.pause_malloc_graph():
                        keys, log_sizes = state.light_plan.rotating_kv_selection(block_index, state.va, args["img"].device)
                    inner_opts = {
                        **opts,
                        "optimized_attention_override": make_light_kv_attention_override(keys, log_sizes),
                    }
                    light_args = {**args, "transformer_options": inner_opts}
                    if previous is not None and getattr(previous, "_h3_ramp_wrapper", False):
                        out = previous(light_args, extra)
                    else:
                        out = extra["original_block"](light_args)
                    if block_index == self.stop:
                        with comfy.model_prefetch.pause_malloc_graph():
                            state.light_plan = None
                    return out
                return _call_prev(args, extra)

            # Standard Hourglass merge at `self.begin`, run merged blocks `begin..stop`, residual split at `self.stop`.
            if block_index == self.begin and self.begin <= self.stop:
                with comfy.model_prefetch.pause_malloc_graph():
                    plan = self._build_plan_for_call(state, args)
                if plan is not None:
                    with comfy.model_prefetch.pause_malloc_graph():
                        h = args["img"]
                        layout = args["layout"]
                        va, vb, _ = layout.segments[-1]
                        fine = h[va:vb].clone()
                        merged_in = plan.merge_tokens(fine)
                        merged_pos = torch.cat((layout.position_ids[:va], plan.merge_positions(layout.position_ids[va:vb])), dim=0)
                        rope_freqs = rope_rotation_table(self.dm.rope_freqs(merged_pos, h.device), h.dtype)
                        seg_a, _, row = args["mod_segments"][-1]
                        if torch.is_tensor(row):
                            row = plan.merge_mask_rows(row)
                        mod_segments = [*args["mod_segments"][:-1], (seg_a, seg_a + int(merged_in.shape[0]), row)]
                        merged_layout = _make_merged_layout(layout, va, int(merged_in.shape[0]))
                        h_in = torch.cat((h[:va], merged_in), dim=0)

                        state.active_plan = plan
                        # Offload residual anchors to CPU RAM on >50K single-window sequences to free ~1.85 GB GPU VRAM.
                        offload_res = int(fine.shape[0]) > 50_000 and fine.device.type == "cuda"
                        state.fine = fine.to("cpu") if offload_res else fine
                        state.merged_in = merged_in.to("cpu") if offload_res else merged_in
                        state.va = int(va)
                        state.mod_segments = mod_segments
                        state.rope_freqs = rope_freqs
                        state.merged_layout = merged_layout
                        if self.temporal_light_blocks > 0:
                            state.light_plan = plan
                    self._log_once(
                        ("merge", state.pass_id, self.mode, plan.native_count, plan.merged_count, plan.frozen_compressed),
                        "[MiniMaxH3TemporalHourglass] Pass-%d %s: %d -> %d video tokens (%.2fx fewer, frozen_groups=%d) across blocks %d..%d.",
                        state.pass_id,
                        self.mode,
                        plan.native_count,
                        plan.merged_count,
                        float(plan.native_count) / float(max(1, plan.merged_count)),
                        plan.frozen_compressed,
                        self.begin,
                        self.stop,
                    )
                else:
                    return _call_prev(args, extra)
            elif state.active_plan is not None and self.begin < block_index <= self.stop:
                h_in = args["img"]
            elif (
                state.light_plan is not None
                and self.temporal_light_blocks > 0
                and self.stop < block_index <= self.stop + self.temporal_light_blocks
            ):
                with comfy.model_prefetch.pause_malloc_graph():
                    keys, log_sizes = state.light_plan.rotating_kv_selection(block_index, state.va, args["img"].device)
                inner_opts = {
                    **opts,
                    "optimized_attention_override": make_light_kv_attention_override(keys, log_sizes),
                }
                light_args = {**args, "transformer_options": inner_opts}
                if previous is not None and getattr(previous, "_h3_ramp_wrapper", False):
                    out = previous(light_args, extra)
                else:
                    out = extra["original_block"](light_args)
                if block_index == self.stop + self.temporal_light_blocks:
                    with comfy.model_prefetch.pause_malloc_graph():
                        state.light_plan = None
                return out
            else:
                return _call_prev(args, extra)

            # Execute middle block on shrunk sequence (preserve RAMP by updating layout proxy).
            inner_opts = {**opts, "minimax_h3_layout": state.merged_layout}
            inner_args = {
                **args,
                "img": h_in,
                "layout": state.merged_layout,
                "mod_segments": state.mod_segments,
                "rope_freqs": state.rope_freqs,
                "transformer_options": inner_opts,
            }
            # Use dense original_block inside middle blocks when Spark/Sol was on `previous`,
            # while preserving RAMP if `previous` is a RAMP block wrapper.
            # Chain `previous` (Spark-Attn / Sol-Attn / RAMP) on the shrunk sequence so sparse attention
            # stacks multiplicatively with Hourglass token reduction instead of reverting to dense attention.
            if previous is not None:
                h_out = previous(inner_args, extra)["img"]
            else:
                h_out = extra["original_block"](inner_args)["img"]

            if block_index == self.stop:
                with comfy.model_prefetch.pause_malloc_graph():
                    va = state.va
                    fine_dev = state.fine.to(h_out.device) if state.fine.device != h_out.device else state.fine
                    merged_in_dev = state.merged_in.to(h_out.device) if state.merged_in.device != h_out.device else state.merged_in
                    restored = state.active_plan.split_residual(fine_dev, merged_in_dev, h_out[va:])
                    h_out = torch.cat((h_out[:va], restored), dim=0)
                    state.active_plan = None
                    state.fine = None
                    state.merged_in = None
                    state.mod_segments = None
                    state.rope_freqs = None
                    state.merged_layout = None
                    del fine_dev, merged_in_dev, restored
            return {"img": h_out}

        return _patch


class MiniMaxH3TemporalHourglass(io.ComfyNode):
    """Clean-room Temporal & 3D Spatiotemporal Hourglass for MiniMax H3 Pass 2, Pass 3, and Joint HD."""

    MODES = [
        "off",
        "temporal_phase_pure",
        "temporal_cross_block",
        "anisotropic_3d",
        "sim_spatial_3d",
        "sim_spatial_3d_strong",
        "temporal_light_kv",
    ]
    PASS_SCOPES = [
        "auto_pass2_and_3",
        "pass2_only",
        "pass3_only",
        "joint_pass23",
        "all_passes",
    ]

    @classmethod
    def define_schema(cls):
        probe_opts = _probe_options()
        return io.Schema(
            node_id="MiniMaxH3TemporalHourglass",
            display_name="MiniMax H3 Temporal Hourglass (T-Hourglass)",
            category=CATEGORY,
            description=(
                "Clean-room Temporal & 3D Spatiotemporal Hourglass for MiniMax H3. Wire directly AFTER "
                "MiniMaxH3FastPatch (keeps Spark/Sol active on native outer blocks 0..3 and 34..49). "
                "Merges static background tokens along the over-sampled time axis inside dilated Pass-2/Pass-3 "
                "blocks while keeping moving foreground, faces, and 32x32 px spatial ink lines 100% native. "
                "Also compresses read-only mask=0 context blocks and captures optional Block-28 probes on Pass 1."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "mode",
                    options=cls.MODES,
                    default="off",
                    tooltip=(
                        "off: zero-overhead bypass. temporal_phase_pure: Mode A intra-group k1..k4 merge (100% native space, any res, stacks with Spark-Attn — recommended for Pass 3). "
                        "temporal_cross_block: Mode B cross-sub-block phase merge (strongest on locked shots). "
                        "anisotropic_3d: 4-regime space+time merge for Joint HD / 1088p (auto-falls back to pure temporal if non-mod-64). "
                        "temporal_light_kv: 100% native Q & MLP with rotating 1-of-d time-slice K/V (uses dense head_dim=136 SDPA — use only when Spark-Attn is disabled)."
                    ),
                ),
                io.Combo.Input(
                    "pass_scope",
                    options=cls.PASS_SCOPES,
                    default="auto_pass2_and_3",
                    tooltip=(
                        "Passes where Hourglass merges tokens. Under 'auto_pass2_and_3' (recommended), "
                        "Pass 1 never merges (probe capture only), Pass 3 always merges, and Pass 2 "
                        "auto-engages only when >=24K video tokens or multi-window ContextWindows is active "
                        "(auto-skipping small PCIe-bound 5s Pass-2 crops)."
                    ),
                ),
                io.Int.Input("first_blocks", default=4, min=0, max=49, step=1),
                io.Int.Input("last_blocks", default=20, min=0, max=49, step=1),
                io.Float.Input(
                    "motion_keep_percent",
                    default=35.0,
                    min=0.0,
                    max=100.0,
                    step=1.0,
                    tooltip="Top percentage of spatial cells per dilated frame kept 100% native in time based on motion.py diff_4f.",
                ),
                io.Float.Input(
                    "face_keep_percent",
                    default=15.0,
                    min=0.0,
                    max=100.0,
                    step=1.0,
                    tooltip="Top percentage of spatial cells kept 100% native when a Block-28 face probe is active.",
                ),
                io.Float.Input(
                    "smear_keep_percent",
                    default=10.0,
                    min=0.0,
                    max=100.0,
                    step=1.0,
                    tooltip="Top percentage of spatial cells kept 100% native when a Block-28 smear probe is active.",
                ),
                io.Int.Input(
                    "disocclusion_pad",
                    default=2,
                    min=0,
                    max=5,
                    step=1,
                    tooltip="Spatial dilation (in 32px patch cells) around moving foreground so revealed background behind fast limbs stays native.",
                ),
                io.Boolean.Input(
                    "compress_frozen_context",
                    default=True,
                    tooltip="Asymmetrically compress read-only mask=0 tokens (Pass-2 handles, between-burst 1x spans, Geiru tails) while keeping 2 seam-adjacent frames native.",
                ),
                io.Float.Input(
                    "pan_guard_threshold",
                    default=0.90,
                    min=0.05,
                    max=2.0,
                    step=0.05,
                    tooltip="Disable temporal merging on any block whose global_means exceeds this threshold (protects full-frame camera pans).",
                ),
                io.Combo.Input(
                    "face_probe",
                    options=probe_opts,
                    default="none",
                    optional=True,
                    tooltip="Optional 5376-D Block-28 face probe in ComfyUI/models/h3_probes/. Leave 'none' for pure motion/edge routing.",
                ),
                io.Combo.Input(
                    "smear_probe",
                    options=probe_opts,
                    default="none",
                    optional=True,
                    tooltip="Optional 5376-D Block-28 smear probe in ComfyUI/models/h3_probes/ (fitted via tools/fit_h3_block28_probes.py).",
                ),
                io.Int.Input(
                    "temporal_light_blocks",
                    default=0,
                    min=0,
                    max=30,
                    step=1,
                    optional=True,
                    tooltip="Optional trailing native blocks after split that use rotating 1-of-d time-slice K/V (0 = off).",
                ),
                io.Float.Input("start_sigma", default=1.0, min=0.0, max=1.0, step=0.01, optional=True),
                io.Float.Input("end_sigma", default=0.0, min=0.0, max=1.0, step=0.01, optional=True),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(
        cls,
        model,
        mode="off",
        pass_scope="auto_pass2_and_3",
        first_blocks=4,
        last_blocks=20,
        motion_keep_percent=35.0,
        face_keep_percent=15.0,
        smear_keep_percent=10.0,
        disocclusion_pad=2,
        compress_frozen_context=True,
        pan_guard_threshold=0.90,
        face_probe="none",
        smear_probe="none",
        temporal_light_blocks=0,
        start_sigma=1.0,
        end_sigma=0.0,
    ) -> io.NodeOutput:
        has_probes = (str(face_probe or "none").lower() not in ("none", "(none)", "off", "")) or (
            str(smear_probe or "none").lower() not in ("none", "(none)", "off", "")
        )
        capture_dump = TemporalHourglassEngine._dump_capture_flag().is_file()
        if mode == "off" and not has_probes and not capture_dump:
            return io.NodeOutput(model)

        dm = model.get_model_object("diffusion_model")
        if dm is None or not hasattr(dm, "blocks"):
            raise ValueError(f"MiniMaxH3TemporalHourglass requires a MiniMax-H3 model, got {type(dm).__name__}.")
        num_blocks = len(dm.blocks)
        if mode != "off" and int(first_blocks) + int(last_blocks) >= num_blocks and not has_probes:
            return io.NodeOutput(model)

        patched = model.clone()
        engine = TemporalHourglassEngine(
            dm,
            mode=mode,
            pass_scope=pass_scope,
            first_blocks=first_blocks,
            last_blocks=last_blocks,
            motion_keep_percent=motion_keep_percent,
            face_keep_percent=face_keep_percent,
            smear_keep_percent=smear_keep_percent,
            disocclusion_pad=disocclusion_pad,
            compress_frozen_context=compress_frozen_context,
            pan_guard_threshold=pan_guard_threshold,
            face_probe_name=face_probe,
            smear_probe_name=smear_probe,
            temporal_light_blocks=temporal_light_blocks,
            start_sigma=start_sigma,
            end_sigma=end_sigma,
        )

        # Determine which blocks need hooks: middle merge span + trailing light blocks + probe capture block(s).
        hook_indices: set[int] = set()
        if mode != "off" and engine.begin <= engine.stop:
            hook_indices.update(range(engine.begin, engine.stop + 1))
            if engine.temporal_light_blocks > 0:
                hook_indices.update(range(engine.stop + 1, min(num_blocks, engine.stop + 1 + engine.temporal_light_blocks)))
        if engine.face_probe is not None and 0 <= engine.face_probe[1] < num_blocks:
            hook_indices.add(engine.face_probe[1])
        if engine.smear_probe is not None and 0 <= engine.smear_probe[1] < num_blocks:
            hook_indices.add(engine.smear_probe[1])
        if capture_dump and 0 <= _probes.PROBE_DEFAULT_BLOCK < num_blocks:
            hook_indices.add(_probes.PROBE_DEFAULT_BLOCK)

        existing_dit = (
            patched.model_options.get("transformer_options", {})
            .get("patches_replace", {})
            .get("dit", {})
        )
        for bi in sorted(hook_indices):
            prev = existing_dit.get(("double_block", bi))
            patched.set_model_patch_replace(engine.make_block_patch(bi, previous=prev), "dit", "double_block", bi)

        patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, HOURGLASS_WRAPPER_KEY)
        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            HOURGLASS_WRAPPER_KEY,
            engine.diffusion_wrapper,
        )
        # Store non-invasive config hint for FastPatch (`refine_skip_blocks` guard & OOM windowing cooperation).
        patched.model_options.setdefault("transformer_options", {})[HOURGLASS_HINT_KEY] = {
            "mode": mode,
            "begin": engine.begin,
            "stop": engine.stop,
            "pass_scope": pass_scope,
            "compress_frozen_context": bool(compress_frozen_context),
        }
        return io.NodeOutput(patched)
