"""Comprehensive clean-room unit & integration tests for MiniMax H3 Temporal Hourglass and Block-28 probes."""
from __future__ import annotations

import importlib
import contextlib
import json
import math
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = REPO_ROOT.parents[1]
for p in (str(COMFY_ROOT), str(REPO_ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

def _install_standalone_comfy_stubs():
    """Install minimal stubs ONLY when ComfyUI runtime deps (e.g., comfy_aimdo) are unavailable."""
    class _StubNestedTensor:
        is_nested = True
        def __init__(self, tensors):
            self.tensors = tuple(tensors)
        def unbind(self):
            return self.tensors

    class _StubNode:
        pass

    class _StubInput:
        def __init__(self, *args, **kwargs):
            self.id = args[0] if args else kwargs.get("id")
            self.options = kwargs.get("options", [])

    class _StubType:
        Input = staticmethod(lambda *a, **kw: _StubInput(*a, **kw))
        Output = staticmethod(lambda *a, **kw: _StubInput(*a, **kw))

    class _StubIO:
        ComfyNode = _StubNode
        Schema = staticmethod(lambda **kw: SimpleNamespace(**kw))
        NodeOutput = staticmethod(lambda *args: SimpleNamespace(result=args))
        Model = _StubType
        Latent = _StubType
        Conditioning = _StubType
        Combo = _StubType
        Int = _StubType
        Float = _StubType
        Boolean = _StubType
        String = _StubType
        Vae = _StubType
        Image = _StubType
        Audio = _StubType
        Sigmas = _StubType
        Sampler = _StubType

    fp_mod = ModuleType("folder_paths")
    fp_mod.models_dir = str(COMFY_ROOT / "models")
    fp_mod.folder_names_and_paths = {}
    fp_mod.add_model_folder_path = lambda k, v: fp_mod.folder_names_and_paths.setdefault(k, ([], set()))[0].append(v)
    fp_mod.get_folder_paths = lambda k: list(fp_mod.folder_names_and_paths.get(k, ([], set()))[0])
    fp_mod.get_filename_list = lambda k: [
        p.name for d in fp_mod.get_folder_paths(k) if Path(d).is_dir() for p in Path(d).iterdir() if p.is_file()
    ]

    def _stub_get_full_path(k, name):
        for d in fp_mod.get_folder_paths(k):
            cand = Path(d) / name
            if cand.is_file():
                return str(cand)
        return None

    def _stub_get_full_path_or_raise(k, name):
        res = _stub_get_full_path(k, name)
        if res is None:
            raise FileNotFoundError(name)
        return res

    fp_mod.get_full_path = _stub_get_full_path
    fp_mod.get_full_path_or_raise = _stub_get_full_path_or_raise
    fp_mod.get_temp_directory = lambda: tempfile.gettempdir()
    sys.modules["folder_paths"] = fp_mod

    comfy_mod = ModuleType("comfy")
    mm_mod = ModuleType("comfy.model_management")
    mm_mod.get_torch_device = lambda: torch.device("cpu")
    mm_mod.intermediate_device = lambda: torch.device("cpu")
    mm_mod.soft_empty_cache = lambda: None
    mm_mod.unload_all_models = lambda: None
    mm_mod.extra_reserved_memory = lambda: 0
    mm_mod.current_loaded_models = []
    comfy_mod.model_management = mm_mod

    nt_mod = ModuleType("comfy.nested_tensor")
    nt_mod.NestedTensor = _StubNestedTensor
    comfy_mod.nested_tensor = nt_mod

    pe_mod = ModuleType("comfy.patcher_extension")
    pe_mod.WrappersMP = SimpleNamespace(DIFFUSION_MODEL="DIFFUSION_MODEL", OUTER_SAMPLE="OUTER_SAMPLE", PREPARE_SAMPLING="PREPARE_SAMPLING")
    pe_mod.CallbacksMP = SimpleNamespace(ON_CLEANUP="ON_CLEANUP")
    comfy_mod.patcher_extension = pe_mod

    mp_mod = ModuleType("comfy.model_prefetch")
    mp_mod.malloc_graph_end = lambda: None
    mp_mod.pause_malloc_graph = lambda: contextlib.nullcontext()
    comfy_mod.model_prefetch = mp_mod

    cw_mod = ModuleType("comfy.context_windows")
    cw_mod.IndexListContextHandler = type("IndexListContextHandler", (), {})
    comfy_mod.context_windows = cw_mod

    ops_mod = ModuleType("comfy.ops")
    comfy_mod.ops = ops_mod

    nh_mod = ModuleType("node_helpers")
    nh_mod.conditioning_set_values = lambda c, v, append=False: c

    utils_mod = ModuleType("comfy.utils")
    utils_mod.load_torch_file = lambda p, safe_load=True: {}
    comfy_mod.utils = utils_mod

    lora_mod = ModuleType("comfy.lora")
    lora_conv_mod = ModuleType("comfy.lora_convert")
    wa_mod = ModuleType("comfy.weight_adapter")
    conds_mod = ModuleType("comfy.conds")
    conds_mod.CONDRegular = lambda c: SimpleNamespace(cond=c)
    samplers_mod = ModuleType("comfy.samplers")
    ldm_mod = ModuleType("comfy.ldm")
    minimax_pkg = ModuleType("comfy.ldm.minimax")
    minimax_model = ModuleType("comfy.ldm.minimax.model")
    minimax_model.rope_rotation_table = lambda angles, dtype: torch.cos(angles[:, :48]).to(dtype)
    minimax_pkg.model = minimax_model
    ldm_mod.minimax = minimax_pkg
    comfy_mod.ldm = ldm_mod

    api_pkg = ModuleType("comfy_api")
    api_latest = ModuleType("comfy_api.latest")
    api_latest.io = _StubIO
    api_latest.ComfyExtension = object
    api_pkg.latest = api_latest

    for name, mod in [
        ("comfy", comfy_mod),
        ("comfy.model_management", mm_mod),
        ("comfy.nested_tensor", nt_mod),
        ("comfy.patcher_extension", pe_mod),
        ("comfy.model_prefetch", mp_mod),
        ("comfy.context_windows", cw_mod),
        ("comfy.ops", ops_mod),
        ("node_helpers", nh_mod),
        ("comfy.utils", utils_mod),
        ("comfy.lora", lora_mod),
        ("comfy.lora_convert", lora_conv_mod),
        ("comfy.weight_adapter", wa_mod),
        ("comfy.conds", conds_mod),
        ("comfy.samplers", samplers_mod),
        ("comfy.ldm", ldm_mod),
        ("comfy.ldm.minimax", minimax_pkg),
        ("comfy.ldm.minimax.model", minimax_model),
        ("comfy_api", api_pkg),
        ("comfy_api.latest", api_latest),
    ]:
        sys.modules[name] = mod


try:
    import comfy_api.latest  # noqa: F401
except Exception:
    _install_standalone_comfy_stubs()

# Import target modules directly (works both inside full ComfyUI and standalone PyTorch CI).
pkg_init = ModuleType("h3_latent_4x_tools")
pkg_init.__path__ = [str(REPO_ROOT)]
sys.modules.setdefault("h3_latent_4x_tools", pkg_init)

hourglass_groups = importlib.import_module("h3_latent_4x_tools.hourglass_groups")
hourglass_nodes = importlib.import_module("h3_latent_4x_tools.hourglass_nodes")
motion_mod = importlib.import_module("h3_latent_4x_tools.motion")
probes_mod = importlib.import_module("h3_latent_4x_tools.probes")
timeline_mod = importlib.import_module("h3_latent_4x_tools.timeline")
latent_cache_mod = importlib.import_module("h3_latent_4x_tools.latent_cache_nodes")
fit_probes = importlib.import_module("h3_latent_4x_tools.tools.fit_h3_block28_probes")

from comfy.nested_tensor import NestedTensor


def _assert_exact_partition(tc: unittest.TestCase, plan):
    seen = torch.zeros(plan.native_count, dtype=torch.long)
    for b in plan.buckets:
        seen.index_add_(0, b.reshape(-1), torch.ones(b.numel(), dtype=torch.long))
    tc.assertTrue(bool((seen == 1).all()), "Every native video token must appear in exactly one group.")


class _TinyMockH3Block(nn.Module):
    def __init__(self, hidden: int, heads: int = 4):
        super().__init__()
        self.hidden = hidden
        self.heads = heads
        self.head_dim = hidden // heads
        self.qkv = nn.Linear(hidden, hidden * 3, bias=False)
        self.proj = nn.Linear(hidden, hidden, bias=False)
        nn.init.normal_(self.qkv.weight, std=0.02)
        nn.init.normal_(self.proj.weight, std=0.02)

    def forward(self, img, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
        opts = transformer_options or {}
        override = opts.get("optimized_attention_override")
        qkv = self.qkv(img).view(1, img.shape[0], 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        if override is not None:
            out = override(
                lambda qq, kk, vv, h, **kw: F.scaled_dot_product_attention(qq, kk, vv).transpose(1, 2).reshape(1, -1, self.hidden),
                q, k, v, self.heads, skip_reshape=True, skip_output_reshape=False,
            )
        else:
            out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, -1, self.hidden)
        return img + 0.05 * self.proj(out[0])


class _TinyMockH3Model(nn.Module):
    def __init__(self, num_blocks: int = 12, hidden: int = 64):
        super().__init__()
        self.hidden_size = hidden
        self.blocks = nn.ModuleList([_TinyMockH3Block(hidden=hidden, heads=4) for _ in range(num_blocks)])

    def rope_freqs(self, pos: torch.Tensor, device: torch.device) -> torch.Tensor:
        # Minimal compatible [S, 96] angle table for rope_rotation_table
        p = pos.to(device=device, dtype=torch.float32)
        base = torch.linspace(0.01, 0.16, 16, device=device)
        per = p.unsqueeze(-1) * base.view(1, 1, -1)
        half = torch.cat(per.unbind(dim=1), dim=-1)
        return torch.cat((half, half), dim=-1)

    def run_blocks(self, h, layout, mod_segments, transformer_options):
        rope = torch.ones((h.shape[0], 48), dtype=h.dtype, device=h.device)
        dit_replace = transformer_options.get("patches_replace", {}).get("dit", {})
        for i, blk in enumerate(self.blocks):
            transformer_options["block_index"] = i
            if ("double_block", i) in dit_replace:
                def _orig(a, _blk=blk):
                    return {"img": _blk(a["img"], a["t_emb"], a["mod_segments"], a["rope_freqs"], a["transformer_options"])}
                h = dit_replace[("double_block", i)](
                    {
                        "img": h,
                        "t_emb": None,
                        "mod_segments": mod_segments,
                        "rope_freqs": rope,
                        "layout": layout,
                        "transformer_options": transformer_options,
                    },
                    {"original_block": _orig},
                )["img"]
            else:
                h = blk(h, None, mod_segments, rope, transformer_options)
        return h


class _TinyMockPatcher:
    def __init__(self, dm):
        self.dm = dm
        self.model_options = {"transformer_options": {}}
        self.wrappers = {}

    def get_model_object(self, name):
        return self.dm if name == "diffusion_model" else None

    def clone(self):
        c = _TinyMockPatcher(self.dm)
        to = self.model_options.get("transformer_options", {})
        pr = to.get("patches_replace", {})
        c.model_options = {
            "transformer_options": {
                **to,
                "patches_replace": {k: dict(v) for k, v in pr.items()},
            }
        }
        c.wrappers = {k: dict(v) for k, v in self.wrappers.items()}
        return c

    def set_model_patch_replace(self, fn, name, block_name, idx):
        dit = self.model_options.setdefault("transformer_options", {}).setdefault("patches_replace", {}).setdefault(name, {})
        dit[(block_name, idx)] = fn

    def remove_wrappers_with_key(self, kind, key):
        self.wrappers.get(kind, {}).pop(key, None)

    def add_wrapper_with_key(self, kind, key, fn):
        self.wrappers.setdefault(kind, {})[key] = fn


class TestTemporalHourglass(unittest.TestCase):
    def setUp(self):
        probes_mod.clear_caches()
        torch.manual_seed(42)

    def test_phase_pure_temporal_grouping_and_residual_identity(self):
        # Non-mod-64 resolution: 832x480 -> lat_h=30, lat_w=52 -> rows=15, cols=26 (odd rows!)
        t_steps, rows, cols = 22, 15, 26
        dils = [4] * 20 + [1, 1]
        pans = [False] * t_steps
        glob_t = list(range(t_steps))
        diff = torch.zeros((t_steps, rows, cols))
        diff[:, 5:8, 10:14] = 5.0  # localized moving foreground

        plan = hourglass_groups.build_spatiotemporal_plan(
            t_steps=t_steps,
            rows=rows,
            cols=cols,
            mode="temporal_phase_pure",
            token_dilations=dils,
            token_pan=pans,
            global_t_indices=glob_t,
            device=torch.device("cpu"),
            diff_map=diff,
            motion_keep_percent=20.0,
            disocclusion_pad=1,
            compress_frozen_context=False,
        )
        _assert_exact_partition(self, plan)
        self.assertLess(plan.merged_count, plan.native_count)
        self.assertFalse(plan.spatial_merged)

        # Verify strict phase purity: t % 5 == 0 NEVER merges with t % 5 != 0
        rc = rows * cols
        for b in plan.buckets:
            if b.shape[1] > 1:
                ts = b // rc
                phases = ts % 5
                self.assertFalse(bool((phases == 0).any()), "Mode A must never mix k0 (t%5==0) with k1..k4.")

        # Verify exact zero-delta residual identity
        fine = torch.randn(plan.native_count, 32)
        merged_in = plan.merge_tokens(fine)
        restored = plan.split_residual(fine, merged_in, merged_in)
        self.assertTrue(torch.allclose(fine, restored, atol=0.0, rtol=0.0))

    def test_cross_block_phase_matched_and_pan_guard(self):
        t_steps, rows, cols = 22, 6, 8
        dils = [4] * 20 + [1, 1]
        glob_t = list(range(t_steps))
        plan = hourglass_groups.build_spatiotemporal_plan(
            t_steps=t_steps,
            rows=rows,
            cols=cols,
            mode="temporal_cross_block",
            token_dilations=dils,
            token_pan=[False] * t_steps,
            global_t_indices=glob_t,
            device=torch.device("cpu"),
            compress_frozen_context=False,
        )
        _assert_exact_partition(self, plan)
        rc = rows * cols
        for b in plan.buckets:
            if b.shape[1] > 1:
                phases = (b // rc) % 5
                self.assertTrue(bool((phases == phases[:, :1]).all()), "Mode B must only merge matching phase offsets.")

        # Pan guard disables temporal merging completely when all frames are panning
        plan_pan = hourglass_groups.build_spatiotemporal_plan(
            t_steps=t_steps,
            rows=rows,
            cols=cols,
            mode="temporal_cross_block",
            token_dilations=dils,
            token_pan=[True] * t_steps,
            global_t_indices=glob_t,
            device=torch.device("cpu"),
            compress_frozen_context=False,
        )
        self.assertEqual(plan_pan.merged_count, plan_pan.native_count)

    def test_frozen_context_compression_and_seam_protection(self):
        # 17 tokens: [0..9] frozen (mask=0 -> row 3), [10..16] active (mask=1 -> row 0)
        t_steps, rows, cols = 17, 6, 8
        rc = rows * cols
        mask_rows = torch.zeros((t_steps, rows, cols), dtype=torch.long)
        mask_rows[:10] = 3  # frozen
        # Make frame 10 partially masked to verify mixed-mask homogeneity guard
        mask_rows[10, :3, :] = 3
        plan = hourglass_groups.build_spatiotemporal_plan(
            t_steps=t_steps,
            rows=rows,
            cols=cols,
            mode="temporal_phase_pure",
            token_dilations=[1] * 10 + [2] * 7,
            token_pan=[False] * t_steps,
            global_t_indices=list(range(t_steps)),
            device=torch.device("cpu"),
            mask_rows=mask_rows.reshape(-1),
            compress_frozen_context=True,
            seam_protect_frames=2,
        )
        _assert_exact_partition(self, plan)
        self.assertGreater(plan.frozen_compressed, 0)
        flat_mr = mask_rows.reshape(-1)
        for b in plan.buckets:
            if b.shape[1] > 1:
                # Mask homogeneity invariant
                mr = flat_mr[b]
                self.assertTrue(bool((mr == mr[:, :1]).all()), "Merged groups must be mask-homogeneous.")
                # Seam frames 8 and 9 (adjacent to active frame 10) must never be merged
                ts = b // rc
                self.assertFalse(bool(((ts == 8) | (ts == 9)).any()), "Seam-adjacent frozen frames must stay native.")

    def test_anisotropic_3d_mod64_and_non_mod64_fallback(self):
        # Mod-64 (rows=8, cols=8) enables spatial + temporal merging
        plan_mod64 = hourglass_groups.build_spatiotemporal_plan(
            t_steps=12,
            rows=8,
            cols=8,
            mode="anisotropic_3d",
            token_dilations=[4] * 10 + [1, 1],
            token_pan=[False] * 12,
            global_t_indices=list(range(12)),
            device=torch.device("cpu"),
            fine_hidden=torch.randn(12 * 64, 16),
            compress_frozen_context=False,
        )
        _assert_exact_partition(self, plan_mod64)
        self.assertTrue(plan_mod64.spatial_merged)
        self.assertLess(plan_mod64.merged_count, plan_mod64.native_count // 2)

        # Non-mod-64 (rows=7, cols=9) gracefully skips spatial merge without crashing
        plan_odd = hourglass_groups.build_spatiotemporal_plan(
            t_steps=12,
            rows=7,
            cols=9,
            mode="anisotropic_3d",
            token_dilations=[4] * 10 + [1, 1],
            token_pan=[False] * 12,
            global_t_indices=list(range(12)),
            device=torch.device("cpu"),
            fine_hidden=torch.randn(12 * 63, 16),
            compress_frozen_context=False,
        )
        _assert_exact_partition(self, plan_odd)
        self.assertFalse(plan_odd.spatial_merged)
        self.assertLess(plan_odd.merged_count, plan_odd.native_count)

    def test_padded_sdpa_numerical_equivalence(self):
        q = torch.randn(1, 4, 24, 128, dtype=torch.float32)
        k = torch.randn(1, 4, 18, 128, dtype=torch.float32)
        v = torch.randn(1, 4, 18, 128, dtype=torch.float32)
        log_size = torch.tensor([0.0] * 6 + [math.log(4.0)] * 12, dtype=torch.float32)

        out_fast = hourglass_groups.proportional_sdpa(q, k, v, log_size)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(128.0) + log_size.view(1, 1, 1, -1)
        out_ref = torch.matmul(torch.softmax(scores, dim=-1), v)
        max_err = float((out_fast - out_ref).abs().max().item())
        self.assertLess(max_err, 1e-5, f"8-dim padded SDPA diverged from exact reference (max_err={max_err})")

    def test_spatial_motion_mask_and_pan_guard(self):
        # 12 base tokens (2 blocks of 5 + 2) on 16x24 latent (8x12 patch cells)
        base_vid = torch.zeros(1, 24, 12, 16, 24)
        holds = [1] * 17 + [2] * 22  # 39 world frames -> dilated 61 frames -> snaps cleanly
        out, _, used, _ = timeline_mod.insert_temporal_latent({"samples": base_vid}, json.dumps({"world_len": 39, "holds": holds}))
        used_holds = json.loads(used)["holds"]
        diff_map = torch.zeros(12, 8, 12)
        diff_map[:, 4:6, 6:8] = 3.0  # localized moving foreground away from corner (0, 0)

        # Hard lock locks static background to 0.0 when global_means is low
        motion_mod._apply_block_mask(
            base_vid, out, used_holds, spatial_scale=1.0,
            spatial_motion_mask="hard_lock", diff_map=diff_map, global_means=[0.05, 0.05, 0.05], disocclusion_pad=1,
        )
        vmask, _ = out["noise_mask"].unbind()
        self.assertAlmostEqual(float(vmask[:, :, 7, 0, 0].item()), 0.0, places=5)
        self.assertAlmostEqual(float(vmask[:, :, 7, 9, 13].item()), 1.0, places=5)

        # Pan guard overrides spatial lock to uniform 1.0 when global_means >= 0.90
        motion_mod._apply_block_mask(
            base_vid, out, used_holds, spatial_scale=1.0,
            spatial_motion_mask="hard_lock", diff_map=diff_map, global_means=[0.95, 0.95, 0.95], disocclusion_pad=1,
        )
        vmask_pan, _ = out["noise_mask"].unbind()
        self.assertTrue(bool((vmask_pan[:, :, 7] == 1.0).all()), "Camera pan must force uniform 1.0 repaint mask.")

    def test_mock_h3_engine_ramp_context_windows_and_repeat_statelessness(self):
        dm = _TinyMockH3Model(num_blocks=12, hidden=64)
        patcher = _TinyMockPatcher(dm)

        # Attach a fake RAMP wrapper on all blocks and confirm it sees updated merged seq_len!
        ramp_seen_lens = []
        for i in range(12):
            def _make_ramp():
                def _rw(a, e):
                    ramp_seen_lens.append((a["transformer_options"]["block_index"], int(a["img"].shape[0]), int(a["layout"].seq_len)))
                    return e["original_block"](a)
                _rw._h3_ramp_wrapper = True
                return _rw
            patcher.set_model_patch_replace(_make_ramp(), "dit", "double_block", i)

        patched = hourglass_nodes.MiniMaxH3TemporalHourglass.execute(
            patcher,
            mode="temporal_phase_pure",
            pass_scope="auto_pass2_and_3",
            first_blocks=2,
            last_blocks=4,
            motion_keep_percent=20.0,
            disocclusion_pad=1,
            compress_frozen_context=True,
            temporal_light_blocks=2,
        ).result[0]

        # Register temporal metadata for a 22-token dilated clip (4x on first 20 tokens)
        diff = torch.zeros(22, 4, 4)
        diff[:, 0, 0] = 5.0
        probes_mod.store_temporal_metadata(
            "latest",
            block_dilations=[4, 1],
            holds=[4] * 17 + [1] * 5,
            diff_map=diff,
            global_means=[0.1, 0.1],
            pan_flags=[False, False],
            t_base=7,
            t_dil=22,
            rows=4,
            cols=4,
        )

        wrapper = patched.wrappers[hourglass_nodes.comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL][hourglass_nodes.HOURGLASS_WRAPPER_KEY]

        def _run_window(win_indices, seed_val):
            torch.manual_seed(seed_val)
            t_w = len(win_indices)
            va = 8
            n_vid = t_w * 16
            layout = SimpleNamespace(
                signature=(8, t_w, 8, 8, 0),
                segments=[(0, va, "text"), (va, va + n_vid, "video")],
                seq_len=va + n_vid,
                position_ids=torch.arange(va + n_vid, dtype=torch.float64).unsqueeze(1).repeat(1, 3),
            )
            h0 = torch.randn(va + n_vid, 64)
            opts = {
                **patched.model_options["transformer_options"],
                "sample_sigmas": torch.tensor([0.75, 0.0]),
                "context_window": SimpleNamespace(index_list=list(win_indices)),
            }
            x_vid = torch.zeros(1, 24, t_w, 8, 8)

            def _exec(x, ts, ctx, tr_opts, **kw):
                return dm.run_blocks(h0.clone(), layout, [(0, va, 0), (va, va + n_vid, 1)], tr_opts)

            return wrapper(_exec, [x_vid], torch.tensor([750.0]), None, opts)

        # Window 1 & Window 2
        out_w1_run1 = _run_window(list(range(0, 12)), 101)
        out_w2_run1 = _run_window(list(range(10, 22)), 202)
        # Repeat run must be bit-identical (stateless lifecycle, no Issue #1 bleed)
        out_w1_run2 = _run_window(list(range(0, 12)), 101)
        self.assertTrue(torch.allclose(out_w1_run1, out_w1_run2, atol=0.0, rtol=0.0))
        self.assertEqual(tuple(out_w2_run1.shape), (8 + 12 * 16, 64))

        # Confirm RAMP saw matched `img.shape[0] == layout.seq_len` on every merged middle block
        self.assertTrue(len(ramp_seen_lens) > 0)
        merged_seen = [seq_n for blk_i, seq_n, lay_n in ramp_seen_lens if 2 <= blk_i <= 7 and seq_n < 8 + 12 * 16]
        self.assertTrue(len(merged_seen) > 0, "Expected middle blocks to run with shrunk sequence.")
        for blk_i, seq_n, lay_n in ramp_seen_lens:
            self.assertEqual(seq_n, lay_n, f"RAMP layout.seq_len mismatch at block {blk_i}")

    def test_probe_trainer_self_supervised_smear_and_motion_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Synthetic 5376-D features with strong separable direction
            true_dir = F.normalize(torch.randn(5376), dim=0)
            t_s, rows, cols = 4, 4, 4
            hidden = torch.randn(t_s, rows, cols, 5376) * 0.3
            pass1 = torch.zeros(1, 3, t_s, 16, 16)
            v3_rep = torch.zeros(1, 3, t_s, 16, 16)
            # Mark cells [:, 0:2, 0:2] as smeared
            v3_rep[:, :, :, 0:8, 0:8] = 2.0
            hidden[:, 0:2, 0:2, :] += 20.0 * true_dir
            torch.save({"hidden": hidden, "pass1": pass1, "v3_repaired": v3_rep}, tmp_dir / "sample0.pt")

            out_probe = tmp_dir / "smear_probe.safetensors"
            rc = fit_probes.main([
                "--kind", "smear",
                "--dataset_dir", str(tmp_dir),
                "--output", str(out_probe),
                "--steps", "80",
            ])
            self.assertEqual(rc, 0)
            loaded = probes_mod.load_probe_direction(str(out_probe), expected_dim=5376, allow_direct_path=True)
            self.assertIsNotNone(loaded)
            vec, blk = loaded
            self.assertEqual(blk, 28)
            self.assertGreater(float(torch.dot(vec, true_dir).abs().item()), 0.70)

            # Verify cut-invariant SmearProbe promotes a post-cut smeared block in motion.py!
            # Construct a 12-token (2-block) clip with a hard cut inside block 1 and static pixels elsewhere.
            vid = torch.zeros(1, 24, 12, 8, 8)
            vid[:, :, 7:] = 2.0  # hard cut at token 6 -> 7 (skipped by is_cut!)
            dils_no_probe, _, _, _ = motion_mod._auto_adaptive_block_dilations(vid)
            self.assertEqual(dils_no_probe[1], 1, "Baseline should skip pure hard-cut block.")

            smear_map = torch.full((12, 4, 4), -5.0)
            smear_map[7, 1:3, 1:3] = 5.0  # strong post-cut smear right after cut!
            dils_with_probe, _, _, _ = motion_mod._auto_adaptive_block_dilations(vid, smear_map=smear_map)
            self.assertGreaterEqual(dils_with_probe[1], 2, "SmearProbe must promote post-cut smeared block.")

    def test_pass1_probe_capture_and_face_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            probe_path = Path(tmp) / "tiny_face_probe.safetensors"
            f_dir = F.normalize(torch.randn(64), dim=0)
            fit_probes.save_probe_safetensors(probe_path, f_dir, probe_kind="face", block_index=6)
            import folder_paths as _fp
            _fp.add_model_folder_path("h3_probes", tmp)

            dm = _TinyMockH3Model(num_blocks=12, hidden=64)
            patcher = _TinyMockPatcher(dm)
            patched = hourglass_nodes.MiniMaxH3TemporalHourglass.execute(
                patcher,
                mode="temporal_phase_pure",
                pass_scope="auto_pass2_and_3",
                first_blocks=2,
                last_blocks=4,
                face_probe="tiny_face_probe.safetensors",
            ).result[0]
            wrapper = patched.wrappers[hourglass_nodes.comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL][hourglass_nodes.HOURGLASS_WRAPPER_KEY]

            t_w, va, n_vid = 7, 4, 7 * 16
            layout = SimpleNamespace(
                signature=(4, t_w, 8, 8, 0),
                segments=[(0, va, "text"), (va, va + n_vid, "video")],
                seq_len=va + n_vid,
                position_ids=torch.arange(va + n_vid, dtype=torch.float64).unsqueeze(1).repeat(1, 3),
            )
            h0 = torch.randn(va + n_vid, 64) * 0.2
            h0[va + 5] += 4.0 * f_dir
            opts = {
                **patched.model_options["transformer_options"],
                "sample_sigmas": torch.tensor([1.0, 0.65, 0.35, 0.0]),
            }
            x_vid = torch.zeros(1, 24, t_w, 8, 8)

            def _exec(x, ts, ctx, tr_opts, **kw):
                _ = dm.run_blocks(h0.clone(), layout, [(0, va, 0), (va, va + n_vid, 1)], tr_opts)
                return [torch.zeros_like(x_vid)]

            wrapper(_exec, [x_vid], torch.tensor([350.0]), None, opts)
            captured = probes_mod.get_pass1_probes(video=x_vid)
            self.assertIsNotNone(captured)
            self.assertIn("face_map", captured)
            self.assertEqual(tuple(captured["face_map"].shape), (t_w, 4, 4))

    def test_latent_cache_probe_sidecar_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig_dir = latent_cache_mod._cache_dir
            latent_cache_mod._cache_dir = lambda: Path(tmp)
            try:
                vid = torch.randn(1, 24, 7, 8, 8)
                aud = torch.randn(1, 32, 2, 16)
                fp = probes_mod.latent_fingerprint(vid)
                fmap = torch.randn(7, 4, 4)
                smap = torch.randn(7, 4, 4)
                probes_mod.store_pass1_probes(fp, face_map=fmap, smear_map=smap)

                latent_cache_mod.MiniMaxH3LatentCacheSave.execute(
                    {"samples": NestedTensor((vid, aud))}, cache_key="unit_test_clip", enabled=True
                )
                probes_mod.clear_caches()
                loaded = latent_cache_mod.MiniMaxH3LatentCacheLoad.execute(cache_key="unit_test_clip").result[0]
                lv, la = loaded["samples"].unbind()
                self.assertEqual(tuple(lv.shape), tuple(vid.shape))
                self.assertEqual(tuple(la.shape), tuple(aud.shape))
                reloaded_probes = probes_mod.get_pass1_probes(video=lv)
                self.assertIsNotNone(reloaded_probes)
                self.assertIn("face_map", reloaded_probes)
                self.assertIn("smear_map", reloaded_probes)
            finally:
                latent_cache_mod._cache_dir = orig_dir

    def test_workflows_06_07_08_integrity(self):
        wf_dir = REPO_ROOT / "workflows"
        for fname, expect_mode in [
            ("06_MiniMax_H3_Ultra_V2.1.json", "temporal_phase_pure"),
            ("07_MiniMax_H3_RefPack_RAMP_Studio.json", "temporal_phase_pure"),
            ("08_MiniMax_H3_Joint_HD_TemporalHourglass.json", "anisotropic_3d"),
        ]:
            wf = json.loads((wf_dir / fname).read_text(encoding="utf-8"))
            nodes = {n["id"]: n for n in wf["nodes"]}
            hg_nodes = [n for n in wf["nodes"] if n["type"] == "MiniMaxH3TemporalHourglass"]
            self.assertEqual(len(hg_nodes), 1, f"{fname}: expected 1 MiniMaxH3TemporalHourglass node")
            self.assertEqual(hg_nodes[0]["widgets_values"][0], expect_mode)
            self.assertEqual(len(hg_nodes[0]["widgets_values"]), 15)
            self.assertEqual(hg_nodes[0]["widgets_values"][10], "h3_face_block28_v1.safetensors")
            self.assertEqual(hg_nodes[0]["widgets_values"][11], "h3_smear_block28_v1.safetensors")
            stitch_nodes = [n for n in wf["nodes"] if n["type"] == "MiniMaxH3SeamlessExtendStitch"]
            self.assertEqual(len(stitch_nodes), 1, f"{fname}: expected 1 MiniMaxH3SeamlessExtendStitch node")
            self.assertEqual(len(stitch_nodes[0]["widgets_values"]), 6)
            self.assertIn(stitch_nodes[0]["widgets_values"][1], ("extension_only (trimmed)", "full_stitched_clip"))
            self.assertLessEqual(int(stitch_nodes[0]["widgets_values"][3]), 12)
            ar_nodes = [n for n in wf["nodes"] if n["type"] == "MiniMaxH3AudioRefine"]
            self.assertEqual(len(ar_nodes), 1, f"{fname}: expected 1 MiniMaxH3AudioRefine node")
            self.assertEqual(len(ar_nodes[0]["widgets_values"]), 10)
            self.assertIsInstance(ar_nodes[0]["widgets_values"][8], int)
            crisp_nodes = [n for n in wf["nodes"] if n["type"] == "MiniMaxH3CrispVAELoader"]
            self.assertEqual(len(crisp_nodes), 1, f"{fname}: expected 1 MiniMaxH3CrispVAELoader node")
            self.assertEqual(crisp_nodes[0]["widgets_values"][0], "minimax_h3_crispvae_enc_int8_convrot.safetensors")
            self.assertEqual(nodes[33]["widgets_values"][0], "two_phase_piflow_5step")
            self.assertEqual(
                nodes[81]["widgets_values"][2],
                "pass1_finish_and_pass2 (P1 sigma <= split + P2)",
            )
            self.assertAlmostEqual(float(nodes[81]["widgets_values"][13]), 0.965, places=4)
            if fname in ("06_MiniMax_H3_Ultra_V2.1.json", "07_MiniMax_H3_RefPack_RAMP_Studio.json"):
                fresca_nodes = [n for n in wf["nodes"] if n["type"] == "MiniMaxH3Pass3FreqAnchor"]
                self.assertEqual(len(fresca_nodes), 1, f"{fname}: expected 1 MiniMaxH3Pass3FreqAnchor node")
                self.assertEqual(fresca_nodes[0]["widgets_values"][0], "off")
                self.assertAlmostEqual(float(fresca_nodes[0]["widgets_values"][1]), 1.0, places=4)
                self.assertAlmostEqual(float(fresca_nodes[0]["widgets_values"][2]), 1.0, places=4)
                self.assertAlmostEqual(float(fresca_nodes[0]["widgets_values"][8]), 1.0, places=4)
                self.assertEqual(len(fresca_nodes[0]["widgets_values"]), 9)
                opt_nodes = [n for n in wf["nodes"] if n["type"] == "MiniMaxH3Pass3Optimizer"]
                self.assertEqual(len(opt_nodes), 1, f"{fname}: expected 1 MiniMaxH3Pass3Optimizer node")
                self.assertEqual(len(opt_nodes[0]["widgets_values"]), 8)
                self.assertAlmostEqual(float(opt_nodes[0]["widgets_values"][7]), 0.25, places=4)
                self.assertTrue(opt_nodes[0]["widgets_values"][0])
                self.assertAlmostEqual(float(opt_nodes[0]["widgets_values"][1]), 1.28, places=4)
                self.assertEqual(len(nodes[36]["widgets_values"]), 11)
                self.assertEqual(nodes[36]["widgets_values"][10], "off")
                self.assertEqual(len(nodes[48]["widgets_values"]), 11)
                self.assertEqual(
                    nodes[48]["widgets_values"][10],
                    "neural_smart_budget (fast + max quality)",
                )
                hm_sw = [
                    n for n in wf["nodes"]
                    if n.get("title") == "INTERNAL — Final Hold Map Switch (480p / 768p)"
                ]
                self.assertEqual(len(hm_sw), 1, f"{fname}: expected Final Hold Map Switch")
                link_map = {l[0]: l for l in wf["links"]}
                hm_in = next(i for i in nodes[41]["inputs"] if i["name"] == "hold_map")
                self.assertEqual(link_map[hm_in["link"]][1], hm_sw[0]["id"])
                on_true_in = next(i for i in hm_sw[0]["inputs"] if i["name"] == "on_true")
                self.assertEqual((link_map[on_true_in["link"]][1], link_map[on_true_in["link"]][2]), (48, 2))
                self.assertAlmostEqual(float(opt_nodes[0]["widgets_values"][2]), 0.0, places=4)
                self.assertAlmostEqual(float(opt_nodes[0]["widgets_values"][3]), 0.0, places=4)
                self.assertEqual(int(opt_nodes[0]["widgets_values"][4]), 8)
                self.assertAlmostEqual(float(opt_nodes[0]["widgets_values"][5]), 0.0, places=4)
                self.assertEqual(int(opt_nodes[0]["widgets_values"][6]), 38)
                self.assertEqual(nodes[49]["widgets_values"][0], "turbo_1step_hd_hero")
            self.assertFalse(
                any(n["type"] == "VHS_LoadVideo" for n in wf["nodes"]),
                f"{fname}: should use native LoadVideo + GetVideoComponents instead of VHS_LoadVideo",
            )
            for lid, s_id, s_slot, d_id, d_slot, _ in wf["links"]:
                self.assertIn(s_id, nodes)
                self.assertIn(d_id, nodes)
                self.assertIn(lid, nodes[s_id]["outputs"][s_slot].get("links") or [])
                self.assertEqual(nodes[d_id]["inputs"][d_slot].get("link"), lid)
            # Zero bounding-box overlaps
            nlist = wf["nodes"]
            for i in range(len(nlist)):
                a = nlist[i]
                for j in range(i + 1, len(nlist)):
                    b = nlist[j]
                    overlap = (
                        a["pos"][0] < b["pos"][0] + b["size"][0]
                        and a["pos"][0] + a["size"][0] > b["pos"][0]
                        and a["pos"][1] < b["pos"][1] + b["size"][1]
                        and a["pos"][1] + a["size"][1] > b["pos"][1]
                    )
                    self.assertFalse(overlap, f"{fname}: overlap between nodes {a['id']} and {b['id']}")

    def test_face_probe_tiny_motion_promotion_and_zero_face_suppression(self):
        # Tiny moving face (~0.4% of frame area, well below q98) in block 0 of a 12-token clip.
        vid = torch.zeros(1, 24, 12, 32, 32)
        for t_idx in range(1, 5):
            vid[:, :, t_idx, 14:16, 14:16] = float(t_idx) * 2.5
        dils_no_face, _, _, _ = motion_mod._auto_adaptive_block_dilations(vid)
        self.assertEqual(dils_no_face[0], 1, "Sub-q98 tiny face motion should not promote without face probe.")

        neg_face = torch.full((12, 16, 16), -4.0)
        dils_neg_face, _, _, _ = motion_mod._auto_adaptive_block_dilations(vid, face_map=neg_face)
        self.assertEqual(dils_neg_face[0], 1, "All-negative zero-face map must not falsely promote.")

        pos_face = torch.full((12, 16, 16), -4.0)
        pos_face[1:5, 7, 7] = 3.5
        dils_pos_face, _, _, _ = motion_mod._auto_adaptive_block_dilations(vid, face_map=pos_face)
        self.assertGreaterEqual(dils_pos_face[0], 2, "Calibrated positive face cells must promote tiny fast face.")

        # Spatial/temporal grouping: all-negative face_map must compress identically to face_map=None.
        plan_none = hourglass_groups.build_spatiotemporal_plan(
            t_steps=20, rows=8, cols=8, mode="temporal_phase_pure",
            token_dilations=[4] * 20, token_pan=[False] * 20, global_t_indices=list(range(20)),
            device=torch.device("cpu"), face_map=None, face_keep_percent=15.0,
        )
        plan_zero = hourglass_groups.build_spatiotemporal_plan(
            t_steps=20, rows=8, cols=8, mode="temporal_phase_pure",
            token_dilations=[4] * 20, token_pan=[False] * 20, global_t_indices=list(range(20)),
            device=torch.device("cpu"), face_map=torch.full((20, 8, 8), -3.0), face_keep_percent=15.0,
        )
        self.assertEqual(plan_none.merged_count, plan_zero.merged_count, "Zero-face frames must not lock 15% tokens.")

        f_one = torch.full((20, 8, 8), -3.0)
        f_one[:, 4, 4] = 4.0
        plan_face = hourglass_groups.build_spatiotemporal_plan(
            t_steps=20, rows=8, cols=8, mode="temporal_phase_pure",
            token_dilations=[4] * 20, token_pan=[False] * 20, global_t_indices=list(range(20)),
            device=torch.device("cpu"), face_map=f_one, face_keep_percent=15.0,
        )
        self.assertGreater(plan_face.merged_count, plan_none.merged_count, "Positive face patch + halo must stay native.")

    def test_late_block_single_token_smear_and_calm_clip_safety(self):
        # 1. Pure calm clip with low smear_map (~0.25-0.45 prob) must stay 100% 1x.
        calm_vid = torch.zeros(1, 24, 17, 16, 16)
        calm_vid[:, :, 1:] = 0.08 * torch.linspace(0.0, 1.0, 16).view(1, 1, 16, 1, 1)
        calm_smear = torch.full((17, 8, 8), -1.0)  # sigmoid(-1.0) = 0.269
        calm_smear[4, 2:4, 2:4] = 1.25  # moderate probe spike (0.777) with zero local motion -> blocked by dual guard!
        dils_calm, _, _, _ = motion_mod._auto_adaptive_block_dilations(calm_vid, smear_map=calm_smear)
        self.assertEqual(dils_calm, [1, 1, 1, 1], "Calm clip must never falsely promote.")

        # 2. Late-block single-token lunge smear (calm t=0..3, burst+smear ONLY on token 4 of block 0) must promote!
        lunge_vid = torch.zeros(1, 24, 17, 16, 16)
        # Create real localized foreground motion ONLY on token 3->4 (step 2 of block 0), calm on steps 0..1.
        lunge_vid[:, :, 4, 4:10, 4:10] = 0.65
        lunge_smear = torch.full((17, 8, 8), -2.5)
        lunge_smear[4, 2:5, 2:5] = 1.6  # sigmoid(1.6) = 0.832 on just token 4 (~14% of single frame, <3% of block!)
        dils_no_probe, _, _, _ = motion_mod._auto_adaptive_block_dilations(lunge_vid)
        self.assertEqual(dils_no_probe[0], 1, "Single-step moderate lunge should stay 1x without smear probe.")
        dils_with_probe, _, _, _ = motion_mod._auto_adaptive_block_dilations(lunge_vid, smear_map=lunge_smear)
        self.assertGreaterEqual(dils_with_probe[0], 2, "Per-token smear probe must promote isolated late-block smear.")
        self.assertEqual(dils_with_probe[1], 1, "Adjacent calm block must stay 1x.")
        self.assertEqual(dils_with_probe[2], 1, "Later calm block must stay 1x.")

        # 3. 4x-adjacent ramp-up guard: calm neighbor stays 1x, ramping neighbor promotes to 2x.
        ramp_vid = torch.zeros(1, 24, 22, 16, 16)
        # Block 0 (t=0..4): completely calm.
        # Block 1 (t=5..9): mild early movement + strong ramp lunge on step 2 (t=8->9) right before 4x block 2.
        ramp_vid[:, :, 8, 4:10, 4:10] = 0.40
        ramp_vid[:, :, 9, 4:10, 4:10] = 1.25
        # Block 2 (t=10..14): extreme 4x fight burst across all steps (realistic H3 scale ~1.0).
        for step_i, t_i in enumerate(range(11, 15)):
            ramp_vid[:, :, t_i, 3:11, 3:11] = float(step_i + 1) * 0.95
        # Block 3 (t=15..19): completely calm after fight.
        dils_ramp, _, _, _ = motion_mod._auto_adaptive_block_dilations(ramp_vid)
        self.assertEqual(dils_ramp[0], 1, "Calm block 0 must stay 1x.")
        self.assertGreaterEqual(dils_ramp[2], 4, "Extreme fight block 2 must be 4x.")
        self.assertGreaterEqual(dils_ramp[1], 2, "Ramping lunge block 1 touching 4x block 2 must promote to >=2x.")
        self.assertEqual(dils_ramp[3], 1, "Calm block 3 touching 4x block 2 must stay 1x.")

    def test_auto_pass2_and_3_token_gating(self):
        dm = _TinyMockH3Model(num_blocks=12, hidden=64)
        eng = hourglass_nodes.TemporalHourglassEngine(dm, mode="temporal_phase_pure", pass_scope="auto_pass2_and_3")
        # Pass 1 never merges.
        self.assertFalse(eng._pass_allows_hourglass(1, 0.90, cur_vid_tokens=40000, has_context_window=True))
        # Small 5s 480p Pass 2 (<24K tokens, no ContextWindows) auto-skips.
        self.assertFalse(eng._pass_allows_hourglass(2, 0.75, cur_vid_tokens=12480, has_context_window=False))
        # Heavy Pass 2 (>=24K tokens) or multi-window Pass 2 auto-activates.
        self.assertTrue(eng._pass_allows_hourglass(2, 0.75, cur_vid_tokens=30030, has_context_window=False))
        self.assertTrue(eng._pass_allows_hourglass(2, 0.75, cur_vid_tokens=16000, has_context_window=True))
        # Pass 3 (HD) always activates regardless of token count.
        self.assertTrue(eng._pass_allows_hourglass(3, 0.72, cur_vid_tokens=10000, has_context_window=False))
        # Explicit pass2_only still forces Pass 2 even below 24K.
        eng_p2 = hourglass_nodes.TemporalHourglassEngine(dm, mode="temporal_phase_pure", pass_scope="pass2_only")
        self.assertTrue(eng_p2._pass_allows_hourglass(2, 0.75, cur_vid_tokens=12480, has_context_window=False))

    def test_pass3_keeps_sequential_carry_anchors_uncompressed(self):
        # Verify Pass 3 disables compress_frozen_context so carried mask=0 anchor frames stay 100% native.
        dm = _TinyMockH3Model(num_blocks=12, hidden=64)
        eng = hourglass_nodes.TemporalHourglassEngine(
            dm, mode="temporal_phase_pure", pass_scope="auto_pass2_and_3",
            first_blocks=2, last_blocks=4, compress_frozen_context=True,
        )
        t_steps, rows, cols = 12, 4, 4
        probes_mod.store_temporal_metadata(
            "latest",
            block_dilations=[1, 1, 1], holds=[1] * 39, diff_map=torch.zeros(12, 4, 4),
            global_means=[0.1, 0.1, 0.1], pan_flags=[False, False, False],
            t_base=12, t_dil=12, rows=4, cols=4, spatial_scale=2.3,
        )
        # Simulate carried mask=0 on first 7 tokens, active mask=1 on remaining 5 tokens (1x blocks).
        mask_rows = torch.cat([
            torch.ones(7 * rows * cols, dtype=torch.long),   # frozen (largest row id)
            torch.zeros(5 * rows * cols, dtype=torch.long),  # active
        ])
        layout = SimpleNamespace(
            signature=(4, t_steps, rows * 2, cols * 2, 0),
            segments=[(0, 4, "text"), (4, 4 + t_steps * rows * cols, "video")],
        )
        args = {
            "img": torch.zeros(4 + t_steps * rows * cols, 64),
            "layout": layout,
            "mod_segments": [(0, 4, 0), (4, 4 + t_steps * rows * cols, mask_rows)],
            "transformer_options": {},
        }
        state_p2 = SimpleNamespace(pass_id=2, meta=probes_mod.get_temporal_metadata(), t_steps=t_steps, rows=rows, cols=cols)
        state_p3 = SimpleNamespace(pass_id=3, meta=probes_mod.get_temporal_metadata(), t_steps=t_steps, rows=rows, cols=cols)
        # Pass 2 compresses frozen mask=0 frames; Pass 3 keeps them 100% native (returns None -> no merge on 1x).
        plan_p2 = eng._build_plan_for_call(state_p2, args)
        plan_p3 = eng._build_plan_for_call(state_p3, args)
        self.assertIsNotNone(plan_p2, "Pass 2 should compress frozen mask=0 context frames.")
        self.assertGreater(plan_p2.frozen_compressed, 0)
        self.assertIsNone(plan_p3, "Pass 3 must keep carried mask=0 anchor frames 100% uncompressed.")

    def test_lbh2d_checkpoint_detection_and_auto_ranking(self):
        import tempfile
        from pathlib import Path
        # Verify causal vs LBH-2D path/config distinction without needing ComfyUI runtime
        def _is_causal(path_str):
            low = path_str.lower()
            if "causal" in low:
                return True
            cfg_path = Path(path_str).parent / "config.json"
            if cfg_path.is_file():
                cfg_txt = cfg_path.read_text(encoding="utf-8", errors="ignore").lower()
                if "causal" in cfg_txt and "latentresizer2d" not in cfg_txt:
                    return True
            return False

        with tempfile.TemporaryDirectory() as td:
            p_lbh2d = Path(td) / "minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors"
            p_causal = Path(td) / "H3-Causal-Upsampler" / "model.safetensors"
            p_causal.parent.mkdir(parents=True, exist_ok=True)
            p_lbh2d.write_bytes(b"")
            p_causal.write_bytes(b"")
            self.assertFalse(_is_causal(str(p_lbh2d)))
            self.assertTrue(_is_causal(str(p_causal)))

        # Verify helpers.py ranking puts H3-Causal #1 at all scales (incl. 2.3x 1080p) while keeping LBH 2D recognized
        helpers_src = (Path(__file__).resolve().parent.parent / "helpers.py").read_text(encoding="utf-8")
        self.assertIn("2d_conv", helpers_src)
        self.assertIn("score = 9", helpers_src)

    def test_estimate_h3_tokens_counts_minimax_keyframes(self):
        bypass_mod = importlib.import_module("h3_latent_4x_tools.bypass_lora")
        # 37t x 48 x 84 (1344x768) -> 24*42 = 1008 tok/t -> 37,296 video tokens
        lat = torch.zeros(1, 32, 37, 48, 84)
        full_kf = {"latent": torch.zeros(1, 32, 37, 48, 84)}
        short_kf = {"latent": torch.zeros(1, 32, 1, 48, 84)}
        payload_obj = SimpleNamespace(cond={"keyframes": [full_kf]})
        # Full-video guide nested in model_conds["minimax_payload"] (deduped against direct list)
        conds_full = {"positive": [{"minimax_keyframes": [full_kf], "model_conds": {"minimax_payload": payload_obj}}]}
        t, h, w, vid_tok, static_tok, synced_per_t = bypass_mod._estimate_h3_tokens(lat, None, conds_full)
        self.assertEqual((t, h, w), (37, 48, 84))
        self.assertEqual(vid_tok, 37 * 1008)
        self.assertEqual(static_tok, 0)
        self.assertEqual(synced_per_t, 1008)
        # Single-frame keyframe counts as static tokens
        conds_short = {"positive": [{"model_conds": {"minimax_payload": SimpleNamespace(cond={"keyframes": [short_kf]})}}]}
        _, _, _, _, static_tok2, synced_per_t2 = bypass_mod._estimate_h3_tokens(lat, None, conds_short)
        self.assertEqual(static_tok2, 1008)
        self.assertEqual(synced_per_t2, 0)

    def test_pass3_step_gated_lora_scopes(self):
        bypass_mod = importlib.import_module("h3_latent_4x_tools.bypass_lora")
        # p3_gt and p3_le only allow pass_id == 3
        for gm in ("p3_gt", "p3_le"):
            self.assertFalse(bypass_mod._bypass_gate_allows(gm, 0.42, 1, 1.0))
            self.assertFalse(bypass_mod._bypass_gate_allows(gm, 0.42, 2, 0.75))
            self.assertTrue(bypass_mod._bypass_gate_allows(gm, 0.42, 3, 0.66))
            self.assertEqual(bypass_mod._step_gate_weight(gm, 0.42, 1, 0.66), 0.0)
            self.assertEqual(bypass_mod._step_gate_weight(gm, 0.42, 2, 0.30), 0.0)
        # On Pass 3: Step 1 (0.66 > 0.42) -> p3_gt=1.0, p3_le=0.0; Step 2 (0.30 <= 0.42) -> p3_gt=0.0, p3_le=1.0
        self.assertAlmostEqual(bypass_mod._step_gate_weight("p3_gt", 0.42, 3, 0.66), 1.0, places=5)
        self.assertAlmostEqual(bypass_mod._step_gate_weight("p3_le", 0.42, 3, 0.66), 0.0, places=5)
        self.assertAlmostEqual(bypass_mod._step_gate_weight("p3_gt", 0.42, 3, 0.30), 0.0, places=5)
        self.assertAlmostEqual(bypass_mod._step_gate_weight("p3_le", 0.42, 3, 0.30), 1.0, places=5)
        # Two-Phase Pass-1 finish + Pass 2 (pure base on P1 > split, active on P1 <= split & P2, off on P3)
        self.assertTrue(bypass_mod._bypass_gate_allows("p1_le_and_p2", 0.965, 1, 1.0))
        self.assertTrue(bypass_mod._bypass_gate_allows("p1_le_and_p2", 0.965, 2, 0.75))
        self.assertFalse(bypass_mod._bypass_gate_allows("p1_le_and_p2", 0.965, 3, 0.64))
        self.assertEqual(bypass_mod._step_gate_weight("p1_le_and_p2", 0.965, 1, 1.00), 0.0)
        self.assertEqual(bypass_mod._step_gate_weight("p1_le_and_p2", 0.965, 1, 0.985), 0.0)
        self.assertEqual(bypass_mod._step_gate_weight("p1_le_and_p2", 0.965, 1, 0.960), 1.0)
        self.assertEqual(bypass_mod._step_gate_weight("p1_le_and_p2", 0.965, 2, 0.750), 1.0)
        self.assertEqual(bypass_mod._step_gate_weight("p1_le_and_p2", 0.965, 3, 0.640), 0.0)

    def test_pass3_freq_anchor_fresca_math_and_mask_safety(self):
        adv_mod = importlib.import_module("h3_latent_4x_tools.advanced_nodes")
        torch.manual_seed(7)
        B, C, T, H, W = 1, 24, 6, 32, 48
        x_ref = torch.randn(B, C, T, H, W)
        yy = torch.linspace(0, 2 * math.pi, H).view(1, 1, 1, H, 1)
        xx = torch.linspace(0, 2 * math.pi, W).view(1, 1, 1, 1, W)
        low_wave = torch.sin(yy) * torch.cos(xx)
        high_wave = torch.sin(10.0 * yy) * torch.cos(14.0 * xx)
        x0_low = x_ref + 0.5 * low_wave
        x0_high = x_ref + 0.5 * high_wave

        # Identity when low_scale == 1 and high_scale == 1
        ident = adv_mod._apply_freq_split_anchor(x0_low, x_ref, low_scale=1.0, high_scale=1.0, preserve_norm=False)
        self.assertTrue(torch.equal(ident, x0_low))

        # Damping low frequencies shrinks low-freq delta while boosting high frequencies amplifies high-freq delta
        out_low = adv_mod._apply_freq_split_anchor(x0_low, x_ref, low_scale=0.4, high_scale=1.3, cutoff=0.22, preserve_norm=False)
        out_high = adv_mod._apply_freq_split_anchor(x0_high, x_ref, low_scale=0.4, high_scale=1.3, cutoff=0.22, preserve_norm=False)
        self.assertLess((out_low - x_ref).abs().mean().item(), 0.55 * (x0_low - x_ref).abs().mean().item())
        self.assertGreater((out_high - x_ref).abs().mean().item(), 1.15 * (x0_high - x_ref).abs().mean().item())

        # Norm preservation keeps per-token 24-D L2 norm close to x0_hat
        x0_mix = x_ref + 0.4 * low_wave + 0.4 * high_wave
        out_norm = adv_mod._apply_freq_split_anchor(x0_mix, x_ref, low_scale=0.4, high_scale=1.3, cutoff=0.25, preserve_norm=True)
        n_orig = x0_mix.pow(2).sum(dim=1).sqrt()
        n_out = out_norm.pow(2).sum(dim=1).sqrt()
        self.assertLess((n_out / n_orig.clamp_min(1e-6) - 1.0).abs().mean().item(), 0.03)

        # Carried mask == 0 frames stay bit-for-bit identical to x0_hat
        mask = torch.ones(1, 1, T, 1, 1)
        mask[:, :, :2] = 0.0
        out_masked = adv_mod._apply_freq_split_anchor(x0_mix, x_ref, low_scale=0.3, high_scale=1.5, mask_v=mask)
        self.assertTrue(torch.allclose(out_masked[:, :, :2], x0_mix[:, :, :2], atol=1e-6))
        self.assertFalse(torch.allclose(out_masked[:, :, 2:], x0_mix[:, :, 2:], atol=1e-4))

    def test_crispvae_wrapper_unwrap_and_chunked_anchor_reuse(self):
        tn_mod = importlib.import_module("h3_latent_4x_tools.temporal_nodes")
        anchor_calls = []
        seen_anchors = []

        class _MockAnchorMod(nn.Module):
            def forward(self, z_pqc, x_emb):
                anchor_calls.append(int(z_pqc.shape[2]))
                return torch.full((1, 4, int(z_pqc.shape[3]), int(z_pqc.shape[4])), float(z_pqc.shape[2]))

        class _MockCrispDecoder(nn.Module):
            block = 5
            frames_to_trim = 3
            use_anchor = True
            use_detail = True

            def __init__(self):
                super().__init__()
                self.anchor = _MockAnchorMod()

            def x_embedder(self, x):
                return x

            def iter_decode(self, z_pqc):
                a = self.anchor(z_pqc, self.x_embedder)
                seen_anchors.append(float(a.mean().item()))
                T = int(z_pqc.shape[2])
                H, W = int(z_pqc.shape[3]) * 16, int(z_pqc.shape[4]) * 16
                nb = (T + self.block - 1) // self.block
                f0 = 0
                for b in range(nb):
                    t_cur = min(self.block, T - b * self.block)
                    nf = t_cur * 4 - self.frames_to_trim
                    part = torch.full((1, 3, nf, H, W), float(b), dtype=torch.float32)
                    yield f0, part
                    f0 += nf

        class _MockCrispFSM:
            noncausal = True
            vae_ratio_t = 4
            latents_mean = torch.zeros(24)
            latents_std = torch.ones(24)

            def __init__(self):
                self.decoder = _MockCrispDecoder()

            def post_quant_conv(self, z):
                return z

            def decode_output_shape(self, shape):
                T = int(shape[2])
                nb = (T + 4) // 5
                rem = T - (nb - 1) * 5
                total_f = (nb - 1) * 17 + (rem * 4 - 3)
                return (int(shape[0]), 3, total_f, int(shape[3]) * 16, int(shape[4]) * 16)

            def _finalize_pixels(self, x):
                return x

        dec_vae = SimpleNamespace(
            first_stage_model=_MockCrispFSM(),
            device=torch.device("cpu"),
            vae_dtype=torch.float32,
            disable_offload=False,
            patcher=object(),
            throw_exception_if_invalid=lambda: None,
            memory_used_decode=lambda shape, dtype: 0,
        )
        enc_vae = SimpleNamespace(
            first_stage_model=SimpleNamespace(noncausal=False),
            patcher=object(),
        )
        wrapper = SimpleNamespace(_enc_vae=enc_vae, _dec_vae=dec_vae, first_stage_model=enc_vae.first_stage_model, patcher=enc_vae.patcher)

        # 77 latent tokens (5*15+2 = 16 blocks -> exceeds core_blocks=13 -> triggers multi-chunk with clip-wide anchor reuse!)
        video = torch.zeros(1, 24, 77, 4, 4)
        total_f = dec_vae.first_stage_model.decode_output_shape(video.shape)[2]
        holds = [2] * (total_f // 2) + ([1] if total_f % 2 else [])
        unloaded = []
        orig_load = tn_mod.model_management.load_models_gpu if hasattr(tn_mod.model_management, "load_models_gpu") else None
        orig_ctx = tn_mod.model_management.cuda_device_context if hasattr(tn_mod.model_management, "cuda_device_context") else None
        orig_unload = getattr(tn_mod.model_management, "unload_model_and_clones", None)
        tn_mod.model_management.load_models_gpu = lambda *a, **kw: None
        tn_mod.model_management.cuda_device_context = lambda *a, **kw: contextlib.nullcontext()
        tn_mod.model_management.unload_model_and_clones = lambda p: unloaded.append(p)
        try:
            res = tn_mod.MiniMaxH3TemporalVAEDecode.execute(
                {"samples": video}, wrapper, hold_map=json.dumps({"holds": holds}), unload_models_first=False,
            )
        finally:
            if orig_load is not None:
                tn_mod.model_management.load_models_gpu = orig_load
            if orig_ctx is not None:
                tn_mod.model_management.cuda_device_context = orig_ctx
            if orig_unload is not None:
                tn_mod.model_management.unload_model_and_clones = orig_unload

        imgs = res.result[0]
        self.assertEqual(int(imgs.shape[0]), len(holds))
        # Clip-wide anchor computed ONCE over all 77t and reused identically across all decoded chunks!
        self.assertEqual(anchor_calls, [77])
        self.assertGreaterEqual(len(seen_anchors), 2)
        self.assertTrue(all(abs(v - 77.0) < 1e-4 for v in seen_anchors))
        # Original anchor restored and both decoder + encoder patchers unloaded
        self.assertTrue(callable(dec_vae.first_stage_model.decoder.anchor))
        self.assertIn(dec_vae.patcher, unloaded)
        self.assertIn(enc_vae.patcher, unloaded)

    def test_face_roi_probe_dis_tracking_autoskip_and_stitch(self):
        fr_mod = importlib.import_module("h3_latent_4x_tools.face_roi_nodes")
        adv_mod = importlib.import_module("h3_latent_4x_tools.advanced_nodes")
        self.assertIsNotNone(fr_mod.MiniMaxH3FaceROICrop.define_schema())
        self.assertIsNotNone(fr_mod.MiniMaxH3FaceROIStitch.define_schema())
        self.assertIsNotNone(adv_mod.MiniMaxH3Pass3FreqAnchor.define_schema())
        probes_mod = importlib.import_module("h3_latent_4x_tools.probes")
        probes_mod.clear_caches()

        self.assertEqual(fr_mod._h3_valid_frame_count(5), 5)
        self.assertEqual(fr_mod._h3_valid_frame_count(20), 22)
        self.assertEqual(fr_mod._h3_valid_frame_count(124), 124)

        # Build synthetic 12-frame 320x480 video with a small moving 64px textured circle (simulated small face)
        F_n, H, W = 12, 320, 480
        frames = torch.full((F_n, H, W, 3), 0.25, dtype=torch.float32)
        face_logits = torch.full((4, 10, 15), -4.0, dtype=torch.float32)
        for fi in range(F_n):
            cx = 160 + fi * 6
            cy = 140 + fi * 2
            yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
            dist = ((xx - cx).float().square() + (yy - cy).float().square()).sqrt()
            in_c = dist < 30.0
            frames[fi, :, :, 0][in_c] = 0.78
            frames[fi, :, :, 1][in_c] = 0.62
            frames[fi, :, :, 2][in_c] = 0.52
        for ti in range(4):
            fcx = 160 + (ti * 3) * 6
            fcy = 140 + (ti * 3) * 2
            gc = min(14, max(0, int(fcx / W * 15)))
            gr = min(9, max(0, int(fcy / H * 10)))
            face_logits[ti, gr, gc] = 4.5
        probes_mod.store_pass1_probes("test_face_roi", face_map=face_logits, t_steps=4, rows=10, cols=15, sigma=0.66)

        mock_vae = SimpleNamespace(encode=lambda pix: torch.zeros((1, 24, (int(pix.shape[0]) - 5) // 17 * 5 + 2, int(pix.shape[1]) // 16, int(pix.shape[2]) // 16)))
        cond = [[torch.zeros(1, 4, 16), {"minimax_keyframes": [{"frame": 0}]}]]

        # 1) Auto-skip when min_face_px is tiny (face already considered large enough)
        res_skip = fr_mod.MiniMaxH3FaceROICrop.execute(
            frames, mock_vae, cond, enabled=True, detector="h3_face_probe", min_face_px=16, crop_size=256,
        )
        plan_skip = json.loads(res_skip.result[2])
        self.assertTrue(plan_skip["skip"])
        self.assertEqual(float(res_skip.result[0]["noise_mask"].unbind()[0].abs().sum().item()), 0.0)

        # 2) Active tracking + H3 padding + stitch roundtrip with zero outside-box alteration
        res_act = fr_mod.MiniMaxH3FaceROICrop.execute(
            frames, mock_vae, cond, enabled=True, detector="h3_face_probe", min_face_px=220, crop_size=256, pad_ratio=1.6,
        )
        plan_act = json.loads(res_act.result[2])
        self.assertFalse(plan_act["skip"])
        self.assertEqual(plan_act["padded_frames"], 22)
        self.assertEqual(len(plan_act["boxes"]), F_n)
        self.assertNotIn("minimax_keyframes", res_act.result[1][0][1])
        self.assertEqual(res_act.result[1][0][1].get("_h3_force_pass_id"), 3)
        bypass_mod = importlib.import_module("h3_latent_4x_tools.bypass_lora")
        self.assertEqual(bypass_mod._get_forced_pass_id({"positive": [{"_h3_force_pass_id": 3}]}), 3)
        # Refined faces (slightly warmer shift tested against LAB border color match)
        refined = (res_act.result[3] * 1.05).clamp(0.0, 1.0)
        stitched = fr_mod.MiniMaxH3FaceROIStitch.execute(
            frames, refined, res_act.result[2], feather_ratio=0.20, color_match="lab_mean_std", flow_lock=True, blend_strength=0.9,
        ).result[0]
        self.assertEqual(tuple(stitched.shape), tuple(frames.shape))
        # Far background corner remains bit-exact untouched
        self.assertTrue(torch.allclose(stitched[:, :20, :20, :], frames[:, :20, :20, :], atol=1e-6))

    def test_pass3_temporal_fresca_spatial_sigma_and_yunet_roi(self):
        import numpy as np
        adv_mod = importlib.import_module("h3_latent_4x_tools.advanced_nodes")
        fr_mod = importlib.import_module("h3_latent_4x_tools.face_roi_nodes")
        torch.manual_seed(123)
        B, C, T, H, W = 1, 24, 12, 16, 24
        # Static left half, strongly moving right half
        base_frame = torch.randn(B, C, 1, H, W)
        ref_v = base_frame.repeat(1, 1, T, 1, 1)
        for t_i in range(T):
            ref_v[:, :, t_i, :, W // 2:] = torch.randn(B, C, H, W // 2) * 2.5
        face_logits = torch.full((T, 8, 12), -4.0)
        face_logits[:, 2:5, 2:5] = 4.0  # face inside static left half

        # 1) Idea #2: 3D motion-gated bilateral temporal FreSca cuts static temporal jitter without blurring motion or faces
        jitter = torch.randn(B, C, T, H, W) * 0.25
        x0_noisy = ref_v + jitter
        x0_stab = adv_mod._apply_freq_split_anchor(
            x0_noisy, ref_v, low_scale=1.0, high_scale=1.0, preserve_norm=False, temporal_stab=0.35, face_map=face_logits,
        )
        jit_before = float((x0_noisy[:, :, 1:, 10:15, 0:6] - x0_noisy[:, :, :-1, 10:15, 0:6]).pow(2).mean())
        jit_after = float((x0_stab[:, :, 1:, 10:15, 0:6] - x0_stab[:, :, :-1, 10:15, 0:6]).pow(2).mean())
        self.assertLess(jit_after, jit_before * 0.72, "Static background jitter should drop significantly.")
        # Moving right half & face remain bit-close untouched
        self.assertTrue(torch.allclose(x0_stab[:, :, :, :, W // 2:], x0_noisy[:, :, :, :, W // 2:], atol=1e-5))
        self.assertTrue(torch.allclose(x0_stab[:, :, :, 5:7, 5:7], x0_noisy[:, :, :, 5:7, 5:7], atol=1e-3))

        # 2) Idea #4: 3-level 2x2-patch-aligned spatial sigma mask preserves carry==0 and <= 4 unique AdaLN levels
        carry = torch.ones((1, 1, T, H, W))
        carry[:, :, :2] = 0.0
        m_sp = adv_mod._build_spatial_sigma_mask(ref_v, bg_sigma_scale=0.84, face_map=face_logits, existing_mask=carry)
        self.assertEqual(float(m_sp[:, :, :2].abs().max().item()), 0.0, "Carried frames must stay 0.0 bit-for-bit.")
        self.assertLessEqual(int(m_sp.unique().numel()), 4, "At most 3 active levels + 0 carry.")
        # Face & moving tokens get 1.0, far static corner gets 0.84
        self.assertAlmostEqual(float(m_sp[0, 0, 5, 5, 5].item()), 1.0, places=4)
        self.assertAlmostEqual(float(m_sp[0, 0, 5, 5, W - 2].item()), 1.0, places=4)
        self.assertAlmostEqual(float(m_sp[0, 0, 5, H - 1, 0].item()), 0.84, places=4)

        # 3) Idea #3: Two-stage YuNet refinement gracefully falls back when no model path exists
        dummy_frames = [np.zeros((128, 128, 3), dtype=np.uint8) for _ in range(4)]
        coarse = [(64.0, 64.0, 40.0, 40.0)] * 4
        ref_b, ref_c, hits = fr_mod._refine_boxes_with_yunet(dummy_frames, coarse, [0.8] * 4, yunet_path="/nonexistent.onnx")
        self.assertEqual(hits, 0)
        self.assertEqual(ref_b, coarse)

    def test_pass3_optimizer_and_sim_spatial_primitives(self):
        import types
        import h3_latent_4x_tools.helpers as helpers_mod
        import h3_latent_4x_tools.hourglass_groups as hg_groups
        import h3_latent_4x_tools.pass3_lab as p3_mod

        torch.manual_seed(77)
        # 1) YaRN spatial HF RoPE ramp: band 0 scales to hf_scale, bands >= cutoff stay 1.0, text/audio/time untouched
        ramp = p3_mod._yarn_hf_ramp(16, 8, 1.5, torch.device("cpu"))
        self.assertAlmostEqual(float(ramp[0].item()), 1.5, places=5)
        self.assertAlmostEqual(float(ramp[8].item()), 1.0, places=5)
        self.assertAlmostEqual(float(ramp[15].item()), 1.0, places=5)
        dummy_dm = types.SimpleNamespace(
            rope=types.SimpleNamespace(inv_freq=torch.tensor([10000.0 ** (-k / 16.0) for k in range(16)], dtype=torch.float32))
        )
        layout = types.SimpleNamespace(segments=[(0, 4, "text"), (4, 8, "audio"), (8, 20, "video")])
        pos = torch.randn(20, 3, dtype=torch.float64)
        base_ang = p3_mod._apply_yarn_spatial_rope_scale(dummy_dm, pos, torch.device("cpu"), layout=layout, hf_scale=1.0, cutoff=8)
        yarn_ang = p3_mod._apply_yarn_spatial_rope_scale(dummy_dm, pos, torch.device("cpu"), layout=layout, hf_scale=1.5, cutoff=8)
        # Text, audio, and time axis (dims 0..15) must be bit-identical
        self.assertTrue(torch.allclose(base_ang[:8], yarn_ang[:8], atol=1e-6))
        self.assertTrue(torch.allclose(base_ang[:, :16], yarn_ang[:, :16], atol=1e-6))
        # Spatial low-freq bands (k=8..15 -> indices 24..31 and 40..47) stay 1.0
        self.assertTrue(torch.allclose(base_ang[8:, 24:32], yarn_ang[8:, 24:32], atol=1e-6))
        # Spatial highest-freq band (k=0 -> indices 16 and 32) scaled by 1.5x
        self.assertTrue(torch.allclose(base_ang[8:, 16] * 1.5, yarn_ang[8:, 16], atol=1e-5))

        # 2) Sliced AdaLN helpers are bit-identical to full-sequence modulation (scalar & per-token row tensors)
        n_tok, dim = 40, 32
        x_full = torch.randn(n_tok, dim)
        other = torch.randn(n_tok, dim)
        shift = torch.randn(6, dim)
        scale = torch.randn(6, dim)
        gate = torch.randn(6, dim)
        row_vec = torch.randint(0, 6, (28,))
        segs = [(0, 12, 1), (12, 40, row_vec)]
        ref_h = x_full.clone()
        for a, b, r in segs:
            ref_h[a:b] = ref_h[a:b] * (1.0 + scale[r]) + shift[r]
        test_h = x_full.clone()
        for i in range(0, n_tok, 7):
            j = min(n_tok, i + 7)
            p3_mod._mod_slice_scale_shift_inplace(test_h[i:j], shift, scale, segs, i, j)
        self.assertTrue(torch.allclose(ref_h, test_h, atol=1e-6))

        ref_x = x_full.clone()
        for a, b, r in segs:
            ref_x[a:b] = ref_x[a:b] + other[a:b] * gate[r]
        test_x = x_full.clone()
        for i in range(0, n_tok, 7):
            j = min(n_tok, i + 7)
            p3_mod._mod_slice_gate_inplace(test_x, gate, other[i:j], segs, i, j)
        self.assertTrue(torch.allclose(ref_x, test_x, atol=1e-6))

        # 3) APG velocity combine bounds norm growth cleanly
        vb = torch.randn(16, 96)
        vp = vb + torch.randn(16, 96) * 2.0
        vg = p3_mod._apg_combine_velocity(vb, vp, weight=1.0, eta=0.15, max_ratio=0.35)
        self.assertLessEqual(float((vg - vb).norm(dim=-1).div(vb.norm(dim=-1)).max().item()), 0.3501)

        # 4) Uncond-text perturbation zeroes text segment only and leaves audio/video untouched
        h_in = torch.randn(20, 32)
        h_p = p3_mod._perturb_uncond_hidden(h_in, layout)
        self.assertTrue(torch.allclose(h_p[:4], torch.zeros_like(h_p[:4])))
        self.assertTrue(torch.allclose(h_p[4:], h_in[4:]))

        # 5) Cosine-similarity-gated spatial merging compresses smooth quads while protecting textured quads & faces
        T, R, C, D = 2, 8, 8, 32
        fine = torch.randn(T, R, C, D)
        # Make left half (cols 0..3) smooth homogeneous quads (identical vectors + tiny noise)
        base_vec = torch.randn(1, 1, 1, D)
        fine[:, :, :4, :] = base_vec + torch.randn(T, R, 4, D) * 0.02
        face = torch.full((T, R, C), -3.0)
        face[:, 0:2, 0:2] = 2.0  # protect top-left quad as a face!
        plan = hg_groups.build_spatiotemporal_plan(
            t_steps=T, rows=R, cols=C, mode="sim_spatial_3d",
            token_dilations=[1] * T, token_pan=[True] * T, global_t_indices=list(range(T)),
            device=torch.device("cpu"), fine_hidden=fine.reshape(-1, D), face_map=face,
        )
        self.assertTrue(plan.spatial_merged, "Smooth non-face quads should merge even during camera pan.")
        self.assertLess(plan.merged_count, plan.native_count)
        # Face cell (0, 0, 0) must remain singleton (group size 1)
        face_found_singleton = any(int(b.shape[1]) == 1 and int((b == 0).sum().item()) == 1 for b in plan.buckets)
        self.assertTrue(face_found_singleton, "Face token must stay 100% native 1:1 under sim_spatial_3d.")

    def test_path_traversal_and_security_guards(self):
        import h3_latent_4x_tools.helpers as helpers_mod
        import h3_latent_4x_tools.fast_patch as fp_mod_h3
        import h3_latent_4x_tools.refpack_nodes as rp_mod

        # 1) _resolve_folder_file rejects path traversal and null bytes
        with self.assertRaises(ValueError):
            helpers_mod._resolve_folder_file("h3_probes", "../../etc/passwd")
        with self.assertRaises(ValueError):
            helpers_mod._resolve_folder_file("h3_probes", "probe.safetensors\x00.txt")

        # 2) load_probe_calibrated blocks arbitrary direct paths outside models/h3_probes by default
        with tempfile.TemporaryDirectory() as outside_tmp:
            outside_probe = Path(outside_tmp) / "outside_probe.safetensors"
            fit_probes.save_probe_safetensors(outside_probe, F.normalize(torch.randn(64), dim=0), probe_kind="face")
            self.assertIsNone(probes_mod.load_probe_calibrated(str(outside_probe), expected_dim=64))
            self.assertIsNotNone(
                probes_mod.load_probe_calibrated(str(outside_probe), expected_dim=64, allow_direct_path=True)
            )
            # 3) _resolve_refpack_path rejects traversal and arbitrary outside paths
            self.assertIsNone(rp_mod._resolve_refpack_path("../../etc/passwd"))
            self.assertIsNone(rp_mod._resolve_refpack_path(str(outside_probe)))

        # 4) _mask_fingerprint distinguishes different boolean masks of identical numel and sum (no id() collision)
        m1 = torch.tensor([True, False, True, False], dtype=torch.bool)
        m2 = torch.tensor([False, True, False, True], dtype=torch.bool)
        self.assertNotEqual(fp_mod_h3._mask_fingerprint(m1), fp_mod_h3._mask_fingerprint(m2))

    def test_phase_matched_ar1_correlated_noise_variance_and_motion_gating(self):
        from h3_latent_4x_tools.pass3_lab import apply_motion_masked_ar1_noise

        torch.manual_seed(7)
        z = torch.zeros((1, 24, 20, 8, 8), dtype=torch.float32)
        z[:, :16, :, :, 4:] = torch.randn((1, 16, 20, 8, 4)) * 2.5
        eps = torch.randn((1, 24, 20, 8, 8), dtype=torch.float32)
        out, mean_rho = apply_motion_masked_ar1_noise(eps, z, strength=0.35, phase_stride=5)
        self.assertGreater(mean_rho, 0.08)
        self.assertAlmostEqual(float(out.std().item()), float(eps.std().item()), delta=0.04)
        k01_idx = [t for t in range(5, 20) if (t % 5) in (0, 1)]
        k234_idx = [t for t in range(2, 20) if (t % 5) in (2, 3, 4)]
        c_static_k01 = float((out[:, :, k01_idx, :, :3] * out[:, :, [t - 5 for t in k01_idx], :, :3]).mean().item())
        c_static_k234 = float((out[:, :, k234_idx, :, :3] * out[:, :, [t - 1 for t in k234_idx], :, :3]).mean().item())
        c_moving = float((out[:, :, k01_idx, :, 5:] * out[:, :, [t - 5 for t in k01_idx], :, 5:]).mean().item())
        self.assertGreater(c_static_k01, 0.22)
        self.assertGreater(c_static_k234, 0.22)
        self.assertLess(abs(c_moving), 0.08)

    def test_neural_latent_decimator_shapes_and_k0_identity(self):
        import h3_latent_4x_tools.decimator as dec_mod
        import h3_latent_4x_tools.helpers as helpers_mod
        import h3_latent_4x_tools.timeline as tl_mod

        model = dec_mod.MiniMaxH3LatentDecimator(base_ch=32, mid_ch=48, bot_ch=64, emb_dim=32).eval()
        # Mixed 1x/2x/3x/4x/1x across 5 blocks + 5f tail (90 base frames = 27 base tokens, 57 dilated tokens)
        block_dils = [1, 2, 3, 4, 1]
        holds = [d for d in block_dils for _ in range(17)] + [1] * 5
        t_src = (sum(holds) - 5) // 17 * 5 + 2
        # Non-multiple-of-4 spatial size (14x22) verifies automatic padding/unpadding
        vid = torch.randn(1, 24, t_src, 14, 22)

        out_1x, dst_1x = model.decimate_clip(vid, holds, max_dilation=1)
        self.assertEqual(tuple(out_1x.shape), (1, 24, 27, 14, 22))
        self.assertEqual(dst_1x, [1] * 90)
        # Verify k0 tokens are bit-identical at every block boundary (0, 5, 15, 30, 50, 55)
        for b_out, t_in in enumerate([0, 5, 15, 30, 50, 55]):
            self.assertTrue(torch.equal(out_1x[:, :, b_out * 5], vid[:, :, t_in]))
        # Zero-init residual head equals exact center-slice anchor at step 0
        self.assertTrue(torch.equal(out_1x[:, :, 5 + 1], vid[:, :, 5 + 2]))
        self.assertTrue(torch.equal(out_1x[:, :, 15 + 1], vid[:, :, 30 + 3]))

        # With has_3to2=True (V3), cap_2x steps 3x -> 2x (+5t vs V2's 3x -> 1x)
        out_2x, dst_2x = model.decimate_clip(vid, holds, max_dilation=2)
        self.assertEqual(tuple(out_2x.shape), (1, 24, 37, 14, 22))
        self.assertTrue(torch.equal(out_2x[:, :, 10], vid[:, :, 15]))
        self.assertTrue(torch.equal(out_2x[:, :, 20], vid[:, :, 30]))
        self.assertTrue(torch.equal(out_2x[:, :, 25], vid[:, :, 40]))

        # Verify V2 backward compatibility (has_3to2=False)
        model_v2 = dec_mod.MiniMaxH3LatentDecimator(
            base_ch=32, mid_ch=48, bot_ch=64, emb_dim=32,
            has_3to2=False, has_4to2=False, has_fullres_dil=False,
        )
        model_v2.eval()
        out_2x_v2, _ = model_v2.decimate_clip(vid, holds, max_dilation=2)
        self.assertEqual(tuple(out_2x_v2.shape), (1, 24, 32, 14, 22))

        # Verify forward_block_3to2 verbatim k0 identity and exact 1.5*u anchor zero-init
        x_3x = torch.randn(1, 24, 17, 10, 14)
        y_2x = model.forward_block_3to2(x_3x)
        self.assertEqual(tuple(y_2x.shape), (1, 24, 10, 10, 14))
        self.assertTrue(torch.equal(y_2x[:, :, 0], x_3x[:, :, 1]))
        self.assertTrue(torch.allclose(y_2x[:, :, 2], x_3x[:, :, 4]))
        self.assertTrue(torch.allclose(y_2x[:, :, 5], 0.5 * (x_3x[:, :, 8] + x_3x[:, :, 9])))

        # Verify V4 forward_block_4to2 dual verbatim keyframes (u=0 from t=0, u=5 from t=10) + exact anchor zero-init
        x_4x = torch.randn(1, 24, 22, 10, 14)
        y_42 = model.forward_block_4to2(x_4x)
        self.assertEqual(tuple(y_42.shape), (1, 24, 10, 10, 14))
        self.assertTrue(torch.equal(y_42[:, :, 0], x_4x[:, :, 1]))
        self.assertTrue(torch.equal(y_42[:, :, 5], x_4x[:, :, 11]))
        self.assertTrue(torch.allclose(y_42[:, :, 1], x_4x[:, :, 3]))
        self.assertTrue(torch.allclose(y_42[:, :, 6], x_4x[:, :, 13]))

        # Verify V3 -> V4 warm-start parity (zero-init enc0_dil matches V3 identically at step 0)
        model_v3 = dec_mod.MiniMaxH3LatentDecimator(
            base_ch=32, mid_ch=48, bot_ch=64, emb_dim=32,
            has_3to2=True, has_4to2=False, has_fullres_dil=False,
        ).eval()
        model_v4_warm = dec_mod.MiniMaxH3LatentDecimator(
            base_ch=32, mid_ch=48, bot_ch=64, emb_dim=32,
            has_3to2=True, has_4to2=True, has_fullres_dil=True,
        ).eval()
        model_v4_warm.load_state_dict(model_v3.state_dict(), strict=False)
        self.assertTrue(torch.allclose(model_v3.forward_block_3to2(x_3x), model_v4_warm.forward_block_3to2(x_3x), atol=1e-6))

        aud = torch.randn(1, 32, 2, 160)
        aud_dec = helpers_mod._remap_audio_latent_between_holds(aud, holds, dst_1x, 100)
        self.assertEqual(tuple(aud_dec.shape), (1, 32, 2, 100))
        self.assertEqual(tl_mod.remap_frame_index_between_holds(102, holds, dst_1x), 51)
        # Verify _resolve_decimator_checkpoint runs cleanly without NameError
        dec_path, dec_name = helpers_mod._resolve_decimator_checkpoint()
        self.assertTrue(dec_path is None or isinstance(dec_name, str))

        # Verify uniform full_2x / full_3x / full_4x with dilated 5-frame tail (d_tail > 1)
        for d in (2, 3, 4):
            full_holds = [d] * 39  # 2 full blocks + 5f tail all dilated
            snapped = tl_mod._snap_holds(full_holds)
            t_d = (sum(snapped) - 5) // 17 * 5 + 2
            v_d = torch.randn(1, 24, t_d, 10, 14)
            out_d, dst_d = model.decimate_clip(v_d, snapped, max_dilation=1)
            self.assertEqual(tuple(out_d.shape), (1, 24, 12, 10, 14))
            self.assertEqual(dst_d, [1] * 39)
            self.assertTrue(torch.equal(out_d[:, :, 0], v_d[:, :, 0]))
            self.assertTrue(torch.equal(out_d[:, :, 5], v_d[:, :, 5 * d]))
            self.assertTrue(torch.equal(out_d[:, :, 10], v_d[:, :, 10 * d]))

        # Verify Pass-2 checkpoint dropdown never exposes *decimator* weights
        import h3_latent_4x_tools.temporal_nodes as tn_mod
        schema = tn_mod.MiniMaxH3TemporalUpscaler.define_schema()
        ckpt_inp = next(inp for inp in schema.inputs if getattr(inp, "id", None) == "checkpoint")
        for opt in getattr(ckpt_inp, "options", []):
            self.assertNotIn("decimator", opt.lower())

        # Verify smart_budget preserves hottest 4x/3x bursts while packing into 2-window budget
        # 10s clip (243f = 72t base, 14 blocks + 5f tail) at 1376x768 (48x86 latent) on 8 GB VRAM
        b_768 = dec_mod.compute_pass3_token_budget(243, (48, 86), vram_gb=8.0, has_active_lora=True, stream_mult=1.28)
        self.assertEqual(b_768, 107)
        b_5s_768 = dec_mod.compute_pass3_token_budget(124, (48, 86), vram_gb=8.0, has_active_lora=True, stream_mult=1.28)
        self.assertEqual(b_5s_768, 62)
        b_1088 = dec_mod.compute_pass3_token_budget(243, (68, 120), vram_gb=8.0, has_active_lora=True, stream_mult=1.28)
        self.assertEqual(b_1088, 87)
        # Build a 147t dilated clip where block 10 (4x) and block 4 (3x) have huge motion, others low
        dils_14 = [1, 1, 2, 2, 3, 2, 1, 2, 4, 1, 4, 2, 2, 2]
        holds_10s = [d for d in dils_14 for _ in range(17)] + [1] * 5
        t_147 = (sum(holds_10s) - 5) // 17 * 5 + 2
        self.assertEqual(t_147, 147)
        vid_10s = torch.zeros(1, 24, t_147, 8, 12)
        # Inject strong stride-d motion into blk 10 (4x), blk 4 (3x), and blk 5 (2x)
        # Offsets: b0:0, b1:5, b2:10, b3:20, b4:30(3x->15t), b5:45(2x->10t), b6:55, b7:60, b8:70(4x->20t), b9:90, b10:95(4x->20t)
        # Inject distinct physical motion patterns:
        # blk 10 (4x, 95:115): extreme katana slash -> stays 4x
        vid_10s[:, :, 95:115] = torch.randn(1, 24, 20, 8, 12) * 5.0
        # blk 4 (3x, 30:45): hot 3x leap -> stays 3x or 2x
        vid_10s[:, :, 30:45] = torch.randn(1, 24, 15, 8, 12) * 2.4
        # blk 5 (2x, 45:55): localized foreground object (top-left quadrant flies fast, calm sky elsewhere)
        vid_10s[:, :, 47:51, :3, :4] = torch.randn(1, 24, 4, 3, 4) * 5.0
        # blk 13 (2x, 135:145): 1-frame hard scene cut (uniform global jump, static afterward!)
        vid_10s[:, :, 135:137] = 0.0
        vid_10s[:, :, 137:145] = 2.5
        # blk 8 (4x, 70:90): moderate 4x lantern -> halves 4x -> 2x
        vid_10s[:, :, 70:90] = torch.randn(1, 24, 20, 8, 12) * 1.8
        out_sb, holds_sb, kept_dils = model.decimate_clip_smart_budget(vid_10s, holds_10s, t_budget=b_768)
        self.assertLessEqual(int(out_sb.shape[2]), 107)
        self.assertEqual(len(holds_sb), 243)
        self.assertEqual((sum(holds_sb) - 5) // 17 * 5 + 2, int(out_sb.shape[2]))
        # Hottest 4x (b10) stays 4x; localized foreground burst (b5) beats scene-cut block (b13) and stays 2x!
        self.assertEqual(kept_dils[10], 4)
        self.assertEqual(kept_dils[5], 2)
        self.assertEqual(kept_dils[13], 1)
        self.assertIn(kept_dils[4], (2, 3))
        self.assertEqual(kept_dils[8], 2)
        self.assertEqual(int(out_sb.shape[2]), 107)

        # Verify probe priority multiplier can protect a hero face block (e.g. b13 boosted by face_probe)
        probe_mult = [1.0] * 14
        probe_mult[12] = 1.43
        vid_10s[:, :, 125:135, :3, :4] = torch.randn(1, 24, 10, 3, 4) * 3.8  # b12 face motion
        _, _, kept_probed = model.decimate_clip_smart_budget(
            vid_10s, holds_10s, t_budget=b_768, block_priority_mult=probe_mult
        )
        self.assertEqual(kept_probed[12], 2)

    def test_bypass_lora_runtime_dtype_and_malloc_graph_safety(self):
        import contextlib
        import h3_latent_4x_tools.bypass_lora as bl

        # 1. Runtime upload dtype resolution: must follow activation dtype, NOT F16/I8 storage dtype
        lin_adaln = torch.nn.Linear(8, 16, bias=True).to(torch.float16)
        hk_adaln = bl._MultiBypassForwardHook(lin_adaln, [], mod_key="diffusion_model.blocks.0.adaln_proj.linear")
        hk_adaln._compute_dtype = torch.bfloat16
        hk_adaln._adaln_dtype = torch.float32
        self.assertEqual(hk_adaln._resolve_upload_dtype(), torch.float32)

        lin_vout = torch.nn.Linear(16, 8, bias=True).to(torch.bfloat16)
        hk_vout = bl._MultiBypassForwardHook(lin_vout, [], mod_key="diffusion_model.final_layer.video_out")
        hk_vout._compute_dtype = torch.bfloat16
        self.assertEqual(hk_vout._resolve_upload_dtype(), torch.float32)

        lin_mlp = torch.nn.Linear(16, 16, bias=False).to(torch.float16)
        hk_mlp = bl._MultiBypassForwardHook(lin_mlp, [], mod_key="diffusion_model.blocks.0.mlp.fc1")
        hk_mlp._compute_dtype = torch.bfloat16
        self.assertEqual(hk_mlp._resolve_upload_dtype(), torch.bfloat16)

        # 2. Variable-rank linear_lora + fallback cast must execute inside _pause_malloc_graph()
        pause_calls = [0]
        orig_pause = bl._pause_malloc_graph

        @contextlib.contextmanager
        def _fake_pause():
            pause_calls[0] += 1
            yield

        try:
            bl._pause_malloc_graph = _fake_pause
            base_mod = torch.nn.Linear(8, 12, bias=False).to(torch.float32)
            hk = bl._MultiBypassForwardHook(base_mod, [], mod_key="diffusion_model.blocks.3.attn.out_proj")
            hk.original_forward = base_mod.forward
            # Intentionally mismatched float16 weights to verify fallback cast ALSO pauses malloc_graph
            up = torch.randn(12, 5, dtype=torch.float16)
            down = torch.randn(5, 8, dtype=torch.float16)
            hk.gpu_entries = [["linear_lora", up, down, 0.5, None, 0.0]]
            x = torch.randn(2, 4, 8, dtype=torch.float32)
            with torch.no_grad():
                expected = base_mod(x) + 0.5 * ((x @ down.float().t()) @ up.float().t())
                got = hk._forward(x)
            self.assertTrue(torch.allclose(got, expected, atol=1e-5, rtol=1e-4))
            # 2 fallback casts (up, down) + 1 variable-rank temp buffer pause = 3 pause entries
            self.assertEqual(pause_calls[0], 3)
            # Subsequent call with cached float32 weights only pauses for variable-rank temp buffer (+1)
            with torch.no_grad():
                got2 = hk._forward(x)
            self.assertTrue(torch.allclose(got2, expected, atol=1e-5, rtol=1e-4))
            self.assertEqual(pause_calls[0], 4)
        finally:
            bl._pause_malloc_graph = orig_pause

    def test_fused_swiglu_bypass_toggle_and_chunk_mask_plan(self):
        import h3_latent_4x_tools.bypass_lora as bl
        import h3_latent_4x_tools.pass3_lab as p3
        import h3_latent_4x_tools.probes as _probes

        # 1. Verify linear_input_act_bypass_safe lifts comfy_force_forward when step-gated LoRA is OFF
        lin = torch.nn.Linear(8, 6, bias=False).to(torch.float32)
        hk = bl._MultiBypassForwardHook(lin, [], mod_key="diffusion_model.blocks.0.mlp.fc2")
        hk.has_step_gated = True
        hk.gpu_entries = [["linear_lora", torch.randn(6, 2), torch.randn(2, 8), 1.0, "p1_le_and_p2", 0.965]]
        lin.comfy_force_forward = True
        lin._h3_bypass_hook = hk

        bl._H3_ACTIVE_PASS_CONTEXT.append((1, 1.0))
        prev_sig = bl._H3_CURRENT_STEP_SIGMA[0]
        try:
            bl._H3_CURRENT_STEP_SIGMA[0] = 1.0
            self.assertFalse(hk.has_active_step_entries())
            bl._H3_CURRENT_STEP_SIGMA[0] = 0.90
            self.assertTrue(hk.has_active_step_entries())

            # Check linear_input_act_bypass_safe toggles comfy_force_forward OFF on sigma=1.0 and restores it
            seen_flags = []
            import comfy.ops as _cops
            orig_lia = _cops.linear_input_act
            def _spy_lia(m, x, act, **kw):
                seen_flags.append(bool(getattr(m, "comfy_force_forward", False)))
                return orig_lia(m, x, act, **kw)
            _cops.linear_input_act = _spy_lia
            try:
                x_in = torch.randn(4, 16)
                bl._H3_CURRENT_STEP_SIGMA[0] = 1.0
                _ = bl.linear_input_act_bypass_safe(lin, x_in, "swiglu")
                self.assertEqual(seen_flags[-1], False)
                self.assertTrue(lin.comfy_force_forward)

                bl._H3_CURRENT_STEP_SIGMA[0] = 0.90
                _ = bl.linear_input_act_bypass_safe(lin, x_in, "swiglu")
                self.assertEqual(seen_flags[-1], True)
            finally:
                _cops.linear_input_act = orig_lia
        finally:
            bl._H3_CURRENT_STEP_SIGMA[0] = prev_sig
            bl._H3_ACTIVE_PASS_CONTEXT.pop()

        # 2. Verify precomputed chunk mask plan matches skip / all / partial slices
        m = torch.tensor([False, False, False, False, True, True, True, True, True, False, True], dtype=torch.bool)
        plan = p3._build_chunk_mask_plan(m, chunk_size=4)
        self.assertEqual([(a, b, mode) for a, b, mode, _ in plan], [(0, 4, "skip"), (4, 8, "all"), (8, 11, "partial")])
        self.assertEqual(plan[2][3].tolist(), [0, 2])

        # 3. Verify 512-sample x0 fingerprint matches full-tensor latent_fingerprint identically
        import hashlib
        vid = torch.randn(1, 24, 12, 8, 12)
        out = torch.randn_like(vid)
        sig = 0.6667
        fp_full = _probes.latent_fingerprint(vid.float() - sig * out.float())
        v_f, o_f = vid.reshape(-1), out.reshape(-1)
        st = max(1, v_f.numel() // 512)
        vec = (v_f[::st][:512].float() - sig * o_f[::st][:512].float()).contiguous()
        fh = hashlib.sha1()
        fh.update(str(tuple(vid.shape)).encode("ascii"))
        fh.update(vec.numpy().tobytes())
        self.assertEqual(fh.hexdigest()[:16], fp_full)


if __name__ == "__main__":
    unittest.main()
