"""Train `MiniMaxH3LatentDecimator` V3 (`2x/3x/4x -> 1x` + `3x -> 2x`) on clean k0==0 H3 pairs
with Stage 1 latent + HF-match training and Stage 2 frozen CrispVAE RGB/edge/SSIM fine-tuning.

Usage (from ComfyUI portable root):
  python_embeded/python.exe -u ComfyUI/custom_nodes/h3_latent_4x_tools/tools/train_latent_decimator.py
"""
from __future__ import annotations

import argparse
import copy
import glob
import os
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from safetensors.torch import load_file, save_file

_THIS = Path(__file__).resolve()
_PKG_PARENT = _THIS.parents[2]  # ComfyUI/custom_nodes
_COMFY_ROOT = _THIS.parents[3]  # ComfyUI
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))
_CRISPVAE_DIR = _PKG_PARENT / "ComfyUI-H3-CrispVAE"
if str(_CRISPVAE_DIR) not in sys.path:
    sys.path.insert(0, str(_CRISPVAE_DIR))

from h3_latent_4x_tools.decimator import MiniMaxH3LatentDecimator  # noqa: E402

TASKS = ("2", "3", "4", "3to2", "4to2")


def _extract_block_window(z_dil: torch.Tensor, t0: int, span: int) -> torch.Tensor:
    """Return `[24, span + 2, H, W]` window `[t0-1 .. t0+span]` clamped at clip boundaries."""
    t_len = int(z_dil.shape[1])
    idxs = [max(0, min(t_len - 1, t)) for t in range(t0 - 1, t0 + span + 1)]
    return z_dil[:, idxs].contiguous()


def load_clean_corpora(corpus_root: Path) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """Load all clean (k0_err < 0.05) 2x/3x/4x->1x and 3x->2x block pairs into CPU RAM in bf16."""
    train_by_task: dict[str, list[dict]] = {t: [] for t in TASKS}
    val_by_task: dict[str, list[dict]] = {t: [] for t in TASKS}

    def _add_sample(task: str, win: torch.Tensor, tgt: torch.Tensor, next_k0: torch.Tensor,
                    weight: float, is_fullframe: bool, is_val: bool):
        item = {
            "win": win.to(torch.bfloat16).contiguous(),         # [24, span+2, H, W]
            "tgt": tgt.to(torch.bfloat16).contiguous(),         # [24, 5 or 10, H, W]
            "next_k0": next_k0.to(torch.bfloat16).contiguous(),  # [24, 1, H, W]
            "weight": float(weight),
            "ff": bool(is_fullframe),
        }
        (val_by_task if is_val else train_by_task)[task].append(item)

    def _try_add_3to2(z3: torch.Tensor, z2: torch.Tensor, weight: float, is_ff: bool, is_val: bool) -> int:
        n_added = 0
        n_blks = min((int(z3.shape[1]) - 1) // 15, (int(z2.shape[1]) - 1) // 10)
        for b in range(n_blks):
            t3 = b * 15
            t2 = b * 10
            if t3 + 15 >= int(z3.shape[1]) or t2 + 10 >= int(z2.shape[1]):
                continue
            if (z3[:, t3].float() - z2[:, t2].float()).abs().max().item() >= 0.05:
                continue
            if (z3[:, t3 + 15].float() - z2[:, t2 + 10].float()).abs().max().item() >= 0.05:
                continue
            win = _extract_block_window(z3, t3, 15)
            tgt = z2[:, t2 : t2 + 10].contiguous()
            nk0 = z2[:, t2 + 10 : t2 + 11].contiguous()
            _add_sample("3to2", win, tgt, nk0, weight, is_ff, is_val)
            n_added += 1
        return n_added

    def _try_add_4to2_as_2x(z4: torch.Tensor, z2: torch.Tensor, weight: float, is_ff: bool, is_val: bool) -> int:
        n_added = 0
        n_blks = min((int(z4.shape[1]) - 1) // 10, (int(z2.shape[1]) - 1) // 5)
        for b in range(n_blks):
            t4 = b * 10
            t2 = b * 5
            if t4 + 10 >= int(z4.shape[1]) or t2 + 5 >= int(z2.shape[1]):
                continue
            if (z4[:, t4].float() - z2[:, t2].float()).abs().max().item() >= 0.05:
                continue
            if (z4[:, t4 + 10].float() - z2[:, t2 + 5].float()).abs().max().item() >= 0.05:
                continue
            win = _extract_block_window(z4, t4, 10)
            tgt = z2[:, t2 : t2 + 5].contiguous()
            nk0 = z2[:, t2 + 5 : t2 + 6].contiguous()
            _add_sample("2", win, tgt, nk0, weight, is_ff, is_val)
            n_added += 1
        return n_added

    def _try_add_4to2_native(z4: torch.Tensor, z2: torch.Tensor, weight: float, is_ff: bool, is_val: bool) -> int:
        n_added = 0
        n_blks = min((int(z4.shape[1]) - 1) // 20, (int(z2.shape[1]) - 1) // 10)
        for b in range(n_blks):
            t4 = b * 20
            t2 = b * 10
            if t4 + 20 >= int(z4.shape[1]) or t2 + 10 >= int(z2.shape[1]):
                continue
            if (z4[:, t4].float() - z2[:, t2].float()).abs().max().item() >= 0.05:
                continue
            if (z4[:, t4 + 10].float() - z2[:, t2 + 5].float()).abs().max().item() >= 0.05:
                continue
            if (z4[:, t4 + 20].float() - z2[:, t2 + 10].float()).abs().max().item() >= 0.05:
                continue
            win = _extract_block_window(z4, t4, 20)
            tgt = z2[:, t2 : t2 + 10].contiguous()
            nk0 = z2[:, t2 + 10 : t2 + 11].contiguous()
            _add_sample("4to2", win, tgt, nk0, weight, is_ff, is_val)
            n_added += 1
        return n_added

    # 1. Full-frame multi-rate corpora (high_2x/3x/4x + low)
    ff_dirs = [
        ("corpus_v2_highfps_24x42", 1.5),
        ("corpus_v3_multi_highfps_22f", 1.5),
        ("corpus_stage12_fullframe_24x40", 1.3),
    ]
    for dname, wt in ff_dirs:
        files = sorted(glob.glob(str(corpus_root / dname / "*.safetensors")))
        kept, added_3to2 = 0, 0
        for i, fp in enumerate(files):
            sd = load_file(fp, device="cpu")
            if "low" not in sd or "high_2x" not in sd:
                continue
            low = sd["low"][0]  # [24, T_low, H, W]
            hi2 = sd["high_2x"][0]
            is_val = (i % 19 == 0)
            if (hi2[:, 0].float() - low[:, 0].float()).abs().max().item() < 0.05:
                n_blks = (int(low.shape[1]) - 2) // 5
                for d in (2, 3, 4):
                    hk = f"high_{d}x"
                    if hk not in sd:
                        continue
                    hi = sd[hk][0]
                    for b in range(n_blks):
                        t0 = b * 5 * d
                        if t0 + 5 * d >= int(hi.shape[1]):
                            continue
                        if (hi[:, t0].float() - low[:, b * 5].float()).abs().max().item() >= 0.05:
                            continue
                        win = _extract_block_window(hi, t0, 5 * d)
                        tgt = low[:, b * 5 : (b + 1) * 5].contiguous()
                        next_k0 = low[:, (b + 1) * 5 : (b + 1) * 5 + 1].contiguous()
                        _add_sample(str(d), win, tgt, next_k0, wt, True, is_val)
                kept += 1
            if "high_3x" in sd:
                added_3to2 += _try_add_3to2(sd["high_3x"][0], hi2, wt * 1.1, True, is_val)
            if "high_4x" in sd:
                _try_add_4to2_as_2x(sd["high_4x"][0], hi2, wt * 0.8, True, is_val)
        print(f"Loaded {dname}: {kept}/{len(files)} clean 1x files | +{added_3to2} 3x->2x blocks", flush=True)

    # 1b. Full-frame genuine H3 multi-rate corpora (exact 3x->2x and 4x->2x!)
    ff_h3_dirs = [
        ("corpus_stage13_fullframe_39f", 1.8),
        ("corpus_v2_h3_24x42", 1.8),
        ("corpus_v2_h3_39f_24x42", 1.8),
        ("corpus_v3_multi_h3_22f", 1.8),
        ("corpus_v3_multi_h3_39f", 1.8),
    ]
    for dname, wt in ff_h3_dirs:
        files = sorted(glob.glob(str(corpus_root / dname / "*.safetensors")))
        n32, n42 = 0, 0
        for i, fp in enumerate(files):
            sd = load_file(fp, device="cpu")
            if "high_2x" not in sd:
                continue
            is_val = (i % 19 == 0)
            hi2 = sd["high_2x"][0]
            if "high_3x" in sd:
                n32 += _try_add_3to2(sd["high_3x"][0], hi2, wt, True, is_val)
            if "high_4x" in sd:
                n42 += _try_add_4to2_as_2x(sd["high_4x"][0], hi2, wt * 0.75, True, is_val)
                n42 += _try_add_4to2_native(sd["high_4x"][0], hi2, wt * 1.1, True, is_val)
        print(f"Loaded {dname}: +{n32} 3x->2x | +{n42} 4x->2x blocks", flush=True)

    # 2. Crop high-FPS corpora (stage8_adobe_ext, stage8_bbb_ext)
    for dname, wt in [("corpus_stage8_adobe_ext", 1.0), ("corpus_stage8_bbb_ext", 1.0)]:
        files = sorted(glob.glob(str(corpus_root / dname / "*.safetensors")))
        kept = 0
        for i, fp in enumerate(files):
            bn = os.path.basename(fp)
            d = 2 if "_2x." in bn else (3 if "_3x." in bn else (4 if "_4x." in bn else 0))
            if d == 0:
                continue
            sd = load_file(fp, device="cpu")
            if "low" not in sd or "high" not in sd:
                continue
            low = sd["low"][0]
            hi = sd["high"][0]
            if (hi[:, 0].float() - low[:, 0].float()).abs().max().item() >= 0.05:
                continue
            if 5 * d >= int(hi.shape[1]) or int(low.shape[1]) < 6:
                continue
            is_val = (i % 23 == 0)
            win = _extract_block_window(hi, 0, 5 * d)
            tgt = low[:, 0:5].contiguous()
            next_k0 = low[:, 5:6].contiguous()
            _add_sample(str(d), win, tgt, next_k0, wt, False, is_val)
            kept += 1
        print(f"Loaded {dname}: {kept}/{len(files)} clean files", flush=True)

    # 2b. Paired _3x/_2x (and _4x/_2x) crop corpora (anime weapons, anime VFX, H3 fresh, Adobe, BBB)
    crop_pair_dirs = [
        ("corpus_stage12_anime_weapons", 2.4),
        ("corpus_stage9_anime_vfx", 2.4),
        ("corpus_stage8_h3_fresh", 1.8),
        ("corpus_stage8_adobe_ext", 1.0),
        ("corpus_stage8_bbb_ext", 1.0),
    ]
    for dname, wt in crop_pair_dirs:
        f2s = sorted(glob.glob(str(corpus_root / dname / "*_2x.safetensors")))
        n32, n42 = 0, 0
        for i, fp2 in enumerate(f2s):
            stem = fp2[:-len("_2x.safetensors")]
            fp3 = stem + "_3x.safetensors"
            fp4 = stem + "_4x.safetensors"
            is_val = (i % 23 == 0)
            z2 = load_file(fp2, device="cpu")["high"][0]
            if os.path.isfile(fp3):
                z3 = load_file(fp3, device="cpu")["high"][0]
                n32 += _try_add_3to2(z3, z2, wt, False, is_val)
            if os.path.isfile(fp4):
                z4 = load_file(fp4, device="cpu")["high"][0]
                n42 += _try_add_4to2_as_2x(z4, z2, wt * 0.7, False, is_val)
                n42 += _try_add_4to2_native(z4, z2, wt * 1.1, False, is_val)
        print(f"Loaded {dname} pairs: +{n32} 3x->2x | +{n42} 4x->2x", flush=True)

    # 3. Clean 2D cel anime & photoreal full-frame multi-block corpora (strictly excluding eval_10s!)
    for dname, wt, n_val_tail in [
        ("corpus_decimator_anime_24x42", 3.5, 1),
        ("corpus_decimator_photoreal_24x42", 3.5, 2),
        ("corpus_decimator_v4_anime_30x54", 4.5, 2),
    ]:
        files = sorted(glob.glob(str(corpus_root / dname / "*.safetensors")))
        if not files:
            continue
        n_blks_1x, n_blks_32, n_blks_42 = 0, 0, 0
        for i, fp in enumerate(files):
            sd = load_file(fp, device="cpu")
            z_full = sd["z_full"][0]  # [24, T_full, H, W]
            is_val = (i >= max(1, len(files) - n_val_tail))
            for d in (2, 3, 4):
                rk = f"z_rt_{d}x"
                if rk not in sd:
                    continue
                z_rt = sd[rk][0]
                n_blks = (int(z_rt.shape[1]) - 2) // 5
                for b in range(n_blks):
                    t0 = b * 5 * d
                    if t0 + 5 * d >= int(z_full.shape[1]):
                        continue
                    if (z_full[:, t0].float() - z_rt[:, b * 5].float()).abs().max().item() >= 0.05:
                        continue
                    win = _extract_block_window(z_full, t0, 5 * d)
                    tgt = z_rt[:, b * 5 : (b + 1) * 5].contiguous()
                    next_k0 = z_rt[:, (b + 1) * 5 : (b + 1) * 5 + 1].contiguous()
                    _add_sample(str(d), win, tgt, next_k0, wt, True, is_val)
                    n_blks_1x += 1
            if "z_rt_1p5x" in sd:
                n_blks_32 += _try_add_3to2(z_full, sd["z_rt_1p5x"][0], wt * 1.2, True, is_val)
            if "z_rt_2x" in sd and "z_rt_3x" in sd:
                n_blks_32 += _try_add_3to2(sd["z_rt_2x"][0], sd["z_rt_3x"][0], wt, True, is_val)
            if "z_rt_2x" in sd:
                n_blks_42 += _try_add_4to2_native(z_full, sd["z_rt_2x"][0], wt * 1.1, True, is_val)
        print(f"Loaded {dname}: {len(files)} clips -> {n_blks_1x} 1x | +{n_blks_32} 3x->2x | +{n_blks_42} 4x->2x blocks", flush=True)

    # 4. Genuine slow-motion anime weapons + anime VFX + fresh H3 pairs (clean rgb targets encoded via CrispVAE!)
    clean_rgb_dir = corpus_root / "corpus_decimator_clean_rgb_targets"
    if clean_rgb_dir.is_dir():
        rgb_files = sorted(glob.glob(str(clean_rgb_dir / "*.safetensors")))
        added_rgb = 0
        for i, fp in enumerate(rgb_files):
            bn = os.path.basename(fp)
            if "__" not in bn:
                continue
            src_dir, stem = bn.replace(".safetensors", "").split("__", 1)
            z_low = load_file(fp, device="cpu")["z_clean_low"][0]  # [24, 7, 14, 24]
            is_val = (i % 25 == 0)
            wt = 2.4 if "anime" in src_dir else 1.5
            for d in (2, 3, 4):
                hi_path = corpus_root / src_dir / f"{stem}_{d}x.safetensors"
                if not hi_path.is_file():
                    continue
                hi = load_file(str(hi_path), device="cpu")["high"][0]
                if 5 * d >= int(hi.shape[1]) or int(z_low.shape[1]) < 6:
                    continue
                if (hi[:, 0].float() - z_low[:, 0].float()).abs().mean().item() >= 0.05:
                    continue
                win = _extract_block_window(hi, 0, 5 * d)
                tgt = z_low[:, 0:5].contiguous()
                next_k0 = z_low[:, 5:6].contiguous()
                _add_sample(str(d), win, tgt, next_k0, wt, False, is_val)
                added_rgb += 1
        print(f"Loaded corpus_decimator_clean_rgb_targets: {len(rgb_files)} scenes -> {added_rgb} genuine slow-mo anime/H3 pairs", flush=True)

    for t in TASKS:
        ff_c = sum(1 for x in train_by_task[t] if x["ff"])
        print(f"  Task {t:>4s}: train={len(train_by_task[t])} (fullframe={ff_c}) | val={len(val_by_task[t])}", flush=True)
    return train_by_task, val_by_task


def forward_task(model: MiniMaxH3LatentDecimator, win: torch.Tensor, task: str) -> torch.Tensor:
    if task == "3to2":
        return model.forward_block_3to2(win)
    if task == "4to2":
        return model.forward_block_4to2(win)
    return model.forward_block(win, d=int(task))


def sample_batch(pool: list[dict], batch_size: int, crop_hw: tuple[int, int] | None, device: torch.device):
    weights = [x["weight"] for x in pool]
    chosen = random.choices(pool, weights=weights, k=batch_size)
    wins, tgts, nk0s = [], [], []
    if crop_hw is None:
        # Full-frame mode: match min H, W across chosen full-frame samples
        min_h = min(int(c["win"].shape[2]) for c in chosen)
        min_w = min(int(c["win"].shape[3]) for c in chosen)
        ch, cw = min_h, min_w
    else:
        ch, cw = crop_hw
    for c in chosen:
        w_t, t_t, n_t = c["win"], c["tgt"], c["next_k0"]
        h, w = int(w_t.shape[2]), int(w_t.shape[3])
        y0 = random.randint(0, max(0, h - ch))
        x0 = random.randint(0, max(0, w - cw))
        wins.append(w_t[:, :, y0 : y0 + ch, x0 : x0 + cw])
        tgts.append(t_t[:, :, y0 : y0 + ch, x0 : x0 + cw])
        nk0s.append(n_t[:, :, y0 : y0 + ch, x0 : x0 + cw])
    return (
        torch.stack(wins, dim=0).to(device=device, non_blocking=True),
        torch.stack(tgts, dim=0).to(device=device, non_blocking=True),
        torch.stack(nk0s, dim=0).to(device=device, non_blocking=True),
    )


def compute_loss(pred: torch.Tensor, tgt: torch.Tensor, x_win: torch.Tensor, next_k0: torch.Tensor,
                 ch_weight: torch.Tensor, task: str = "") -> tuple[torch.Tensor, float]:
    pred_f = pred.float()
    tgt_f = tgt.float()
    if task == "4to2":
        # u=0 and u=5 are verbatim identity; supervise the 8 predicted non-keyframe slots
        slot_idx = [1, 2, 3, 4, 6, 7, 8, 9]
        pk = pred_f[:, :, slot_idx]
        tk = tgt_f[:, :, slot_idx]
        t_weight = None
    else:
        pk = pred_f[:, :, 1:]
        tk = tgt_f[:, :, 1:]
        # Upweight u=5 (chunk-1 keyframe k0 inside 3x->2x!) by 2.5x so chunk 1 stays razor-sharp
        if task == "3to2" and int(pk.shape[2]) == 9:
            tw = [1.0, 1.0, 1.0, 1.0, 2.5, 1.0, 1.0, 1.0, 1.0]
            t_weight = torch.tensor(tw, device=pred.device, dtype=torch.float32).view(1, 1, 9, 1, 1)
        else:
            t_weight = None

    # Motion weight: upweight fast-moving pixels up to 4x so blades/limbs/lanterns dominate gradients
    with torch.no_grad():
        mot_std = x_win[:, :, 1:-1].float().std(dim=2).mean(dim=1, keepdim=True)  # [B, 1, H, W]
        w_mot = (1.0 + 3.0 * mot_std.clamp(0.0, 2.0)).unsqueeze(2)  # [B, 1, 1, H, W]
        w_mot = w_mot / w_mot.mean().clamp_min(1e-6)

    err = F.smooth_l1_loss(pk, tk, beta=0.10, reduction="none")
    w_tot = w_mot * ch_weight if t_weight is None else (w_mot * ch_weight * t_weight)
    loss_main = (err * w_tot).mean()

    # Spatial gradient loss: preserves 1-cell cel ink outlines & crisp edges
    dx_p, dx_t = pk[:, :, :, :, 1:] - pk[:, :, :, :, :-1], tk[:, :, :, :, 1:] - tk[:, :, :, :, :-1]
    dy_p, dy_t = pk[:, :, :, 1:, :] - pk[:, :, :, :-1, :], tk[:, :, :, 1:, :] - tk[:, :, :, :-1, :]
    loss_grad = 0.5 * (F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t))

    # 2nd-order spatial Laplacian + HF energy matching (prevents L1 regression-to-mean edge softening!)
    lap_p = (
        pk[:, :, :, 1:-1, 2:] + pk[:, :, :, 1:-1, :-2]
        + pk[:, :, :, 2:, 1:-1] + pk[:, :, :, :-2, 1:-1]
        - 4.0 * pk[:, :, :, 1:-1, 1:-1]
    )
    lap_t = (
        tk[:, :, :, 1:-1, 2:] + tk[:, :, :, 1:-1, :-2]
        + tk[:, :, :, 2:, 1:-1] + tk[:, :, :, :-2, 1:-1]
        - 4.0 * tk[:, :, :, 1:-1, 1:-1]
    )
    loss_lap = F.l1_loss(lap_p, lap_t)
    loss_hf_std = (
        (dx_p.std(dim=(0, 2, 3, 4)) - dx_t.std(dim=(0, 2, 3, 4))).abs().mean()
        + (dy_p.std(dim=(0, 2, 3, 4)) - dy_t.std(dim=(0, 2, 3, 4))).abs().mean()
        + (lap_p.std(dim=(0, 2, 3, 4)) - lap_t.std(dim=(0, 2, 3, 4))).abs().mean()
    ) / 3.0

    # Temporal continuity loss across [k0, ..., next_k0]
    seq_p = torch.cat((pred_f, next_k0.float()), dim=2)
    seq_t = torch.cat((tgt_f, next_k0.float()), dim=2)
    loss_temp = F.l1_loss(seq_p[:, :, 1:] - seq_p[:, :, :-1], seq_t[:, :, 1:] - seq_t[:, :, :-1])

    total = loss_main + 0.35 * loss_grad + 0.15 * loss_lap + 0.35 * loss_hf_std + 0.30 * loss_temp
    mse_val = F.mse_loss(pk, tk).item()
    return total, mse_val


def crispvae_decode_block_diff(crisp_model, z_5t: torch.Tensor) -> torch.Tensor:
    """Differentiable single-block CrispVAE decode `[1, 24, 5, H, W]` -> `[17, 3, 16H, 16W]` in [0, 1].

    Uses exact CrispVAE ViT3D + ContentAnchor2D + DetailHead math with per-block gradient
    checkpointing so RTX 4060 8 GB can backpropagate cleanly into the decimator.
    """
    from crispvae import sdpa_windows

    dt = crisp_model.proj_out.weight.dtype
    z = z_5t.to(dtype=dt)
    _, _, t_len, h, w = z.shape
    if t_len != 5:
        raise ValueError(f"Expected single 5-token block, got T={t_len}")
    geo = crisp_model.geometry(t_len, h, w, z.device, ring=None)
    x = crisp_model._init_x(z, geo)
    anchor_hw = None
    if crisp_model.use_anchor:
        anchor_hw = crisp_model.anchor(z, crisp_model.embed, use_ckpt=torch.is_grad_enabled())[0]
        anchor_hw = anchor_hw.permute(1, 2, 0).reshape(h * w, -1)

    def _run_layer(li: int, x_in: torch.Tensor) -> torch.Tensor:
        blk = crisp_model.blocks[li]
        sh = geo.shifts[li % 2]
        q, k, v = crisp_model._qkv(blk, x_in, sh["cos"], sh["sin"])
        attn_out = x_in.new_zeros(geo.N, crisp_model.dim)
        for qi, ki in sh["windows_at"][0]:
            w_out = sdpa_windows(q[qi], k[ki], v[ki])
            attn_out = attn_out.index_copy(0, qi.reshape(-1), w_out.reshape(-1, crisp_model.dim))
        gs = geo.gslot[0]
        o = F.scaled_dot_product_attention(
            q[gs].transpose(0, 1)[None],
            k.transpose(0, 1)[None],
            v.transpose(0, 1)[None],
        )[0].transpose(0, 1).reshape(-1, crisp_model.dim)
        attn_out = attn_out.index_copy(0, gs, o)
        return crisp_model._post(blk, attn_out, x_in)

    for li in range(crisp_model.L):
        if li == crisp_model.tap_layers[0]:
            x = crisp_model._tap(x, geo, anchor_hw, 0)
        if torch.is_grad_enabled() and x.requires_grad:
            x = grad_checkpoint(_run_layer, li, x, use_reentrant=False)
        else:
            x = _run_layer(li, x)

    x = crisp_model._tap(x, geo, anchor_hw, 1)
    r0, r1 = geo.rows[0]
    bases, qs = crisp_model._heads_from_tokens_block(x, geo, r0, r1)
    out = bases
    if crisp_model.use_detail:
        if torch.is_grad_enabled() and bases.requires_grad:
            delta, _ = grad_checkpoint(crisp_model.detail, qs, bases, None, 0, use_reentrant=False)
        else:
            delta, _ = crisp_model.detail(qs, bases, None, max_frames=0)
        out = bases + delta
    rgb = (out * crisp_model.pix_std.to(out.dtype) + crisp_model.pix_mean.to(out.dtype)).float().clamp(0.0, 1.0)
    return rgb  # [17, 3, 16H, 16W]


def compute_crisp_rgb_loss(rgb_p: torch.Tensor, rgb_t: torch.Tensor, blur_asym: float = 2.2) -> tuple[torch.Tensor, float]:
    """Motion-weighted RGB Charbonnier + asymmetric Sobel/Laplacian + RGB HF-std match + SSIM + temporal."""
    with torch.no_grad():
        dt_r = (rgb_t[1:] - rgb_t[:-1]).abs().amax(dim=1, keepdim=True)
        peak = torch.maximum(
            torch.cat((dt_r[:1], dt_r), dim=0),
            torch.cat((dt_r, dt_r[-1:]), dim=0),
        )
        mov = F.max_pool2d(peak, 7, stride=1, padding=3)
        pix_w = 0.35 + 4.5 * mov.clamp(0.0, 1.0)

    p = rgb_p
    r = rgb_t
    pw = pix_w
    ws = pw.sum().clamp_min(1e-6)

    l_pix = (torch.sqrt((p - r).square() + 1e-6) * pw).sum() / ws

    dx_p, dx_r = p[:, :, :, 1:] - p[:, :, :, :-1], r[:, :, :, 1:] - r[:, :, :, :-1]
    dy_p, dy_r = p[:, :, 1:, :] - p[:, :, :-1, :], r[:, :, 1:, :] - r[:, :, :-1, :]
    wx, wy = pw[:, :, :, 1:], pw[:, :, 1:, :]
    l_edge = (
        ((dx_p - dx_r).abs() * wx).sum() / wx.sum().clamp_min(1e-6)
        + ((dy_p - dy_r).abs() * wy).sum() / wy.sum().clamp_min(1e-6)
    )

    mag_p = (dx_p[:, :, :-1, :].square() + dy_p[:, :, :, :-1].square() + 1e-6).sqrt()
    mag_r = (dx_r[:, :, :-1, :].square() + dy_r[:, :, :, :-1].square() + 1e-6).sqrt()
    gdiff = mag_p - mag_r
    g_asym = torch.where(gdiff < 0.0, -blur_asym * gdiff, gdiff)
    w_gm = pw[:, :, :-1, :-1]
    l_gmag = (g_asym * w_gm).sum() / w_gm.sum().clamp_min(1e-6)

    l_lap = p.new_zeros(())
    for scale in (1, 2):
        ps = F.avg_pool2d(p, scale, stride=scale) if scale > 1 else p
        rs = F.avg_pool2d(r, scale, stride=scale) if scale > 1 else r
        lp = ps - F.avg_pool2d(F.pad(ps, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        lr = rs - F.avg_pool2d(F.pad(rs, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        ed = lp.abs() - lr.abs()
        ea = torch.where(ed < 0.0, -blur_asym * ed, ed)
        l_lap = l_lap + 0.5 * (ea.mean() + (lp - lr).abs().mean())
    l_lap = 0.5 * l_lap

    mu_p = F.avg_pool2d(p, 7, stride=1, padding=3)
    mu_r = F.avg_pool2d(r, 7, stride=1, padding=3)
    sig_p = (F.avg_pool2d(p * p, 7, stride=1, padding=3) - mu_p * mu_p).clamp_min(0.0)
    sig_r = (F.avg_pool2d(r * r, 7, stride=1, padding=3) - mu_r * mu_r).clamp_min(0.0)
    sig_pr = F.avg_pool2d(p * r, 7, stride=1, padding=3) - mu_p * mu_r
    ssim_map = ((2.0 * mu_p * mu_r + 0.0001) * (2.0 * sig_pr + 0.0009)) / (
        (mu_p * mu_p + mu_r * mu_r + 0.0001) * (sig_p + sig_r + 0.0009)
    )
    l_ssim = ((1.0 - ssim_map).clamp(0.0, 2.0) * pw).sum() / ws

    dt_p = rgb_p[1:] - rgb_p[:-1]
    dt_t = rgb_t[1:] - rgb_t[:-1]
    wt = 0.5 * (pix_w[1:] + pix_w[:-1])
    l_temp = ((dt_p - dt_t).abs() * wt).sum() / wt.sum().clamp_min(1e-6)

    lp1 = p - F.avg_pool2d(F.pad(p, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    lr1 = r - F.avg_pool2d(F.pad(r, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    l_hf_std = (
        (dx_p.std(dim=(0, 2, 3)) - dx_r.std(dim=(0, 2, 3))).abs().mean()
        + (dy_p.std(dim=(0, 2, 3)) - dy_r.std(dim=(0, 2, 3))).abs().mean()
        + (lp1.std(dim=(0, 2, 3)) - lr1.std(dim=(0, 2, 3))).abs().mean()
    ) / 3.0
    with torch.no_grad():
        lap_ratio = lp1.std().item() / max(1e-6, lr1.std().item())

    total = (
        0.20 * l_pix
        + 0.25 * l_edge
        + 1.45 * l_gmag
        + 1.35 * l_lap
        + 3.80 * l_hf_std
        + 0.25 * l_ssim
        + 0.35 * l_temp
    )
    return total, lap_ratio


@torch.no_grad()
def evaluate(
    model: MiniMaxH3LatentDecimator,
    val_by_task: dict[str, list[dict]],
    device: torch.device,
) -> dict[str, tuple[float, float, float, float]]:
    model.eval()
    out = {}
    for task in TASKS:
        mses, c16_mses, coss, hfs = [], [], [], []
        for item in val_by_task[task]:
            win = item["win"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            tgt = item["tgt"].unsqueeze(0).to(device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = forward_task(model, win, task).float()
            if task == "4to2":
                pk, tk = pred[:, :, [1, 2, 3, 4, 6, 7, 8, 9]], tgt[:, :, [1, 2, 3, 4, 6, 7, 8, 9]]
            else:
                pk, tk = pred[:, :, 1:], tgt[:, :, 1:]
            mses.append(F.mse_loss(pk, tk).item())
            c16_mses.append(F.mse_loss(pk[:, 16:], tk[:, 16:]).item())
            coss.append(F.cosine_similarity(pk.flatten(1), tk.flatten(1)).mean().item())
            hf_p = (pk[:, :, :, :, 1:] - pk[:, :, :, :, :-1]).std().item()
            hf_t = (tk[:, :, :, :, 1:] - tk[:, :, :, :, :-1]).std().item()
            hfs.append(hf_p / max(1e-6, hf_t))
        out[task] = (
            sum(mses) / max(1, len(mses)),
            sum(c16_mses) / max(1, len(c16_mses)),
            sum(coss) / max(1, len(coss)),
            sum(hfs) / max(1, len(hfs)),
        )
    model.train()
    return out


@torch.no_grad()
def evaluate_crisp_rgb(
    model: MiniMaxH3LatentDecimator,
    crisp_model,
    val_by_task: dict[str, list[dict]],
    device: torch.device,
    max_per_task: int = 8,
) -> tuple[float, float]:
    """Evaluate decoded CrispVAE RGB L1 + Laplacian ratio on fixed val patches across all 4 tasks."""
    model.eval()
    l1s, laps = [], []
    for task in TASKS:
        items = val_by_task[task]
        if not items:
            continue
        stride = max(1, len(items) // max_per_task)
        for item in items[::stride][:max_per_task]:
            w_t, t_t = item["win"], item["tgt"]
            h, w = int(w_t.shape[2]), int(w_t.shape[3])
            ch, cw = min(10, h), min(16, w)
            y0, x0 = (h - ch) // 2, (w - cw) // 2
            win = w_t[:, :, y0 : y0 + ch, x0 : x0 + cw].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            tgt = t_t[:, :, y0 : y0 + ch, x0 : x0 + cw].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = forward_task(model, win, task)
            slices = (slice(0, 5), slice(5, 10)) if task in ("3to2", "4to2") else (slice(0, 5),)
            for sl in slices:
                rgb_p = crispvae_decode_block_diff(crisp_model, pred[:, :, sl])
                rgb_t = crispvae_decode_block_diff(crisp_model, tgt[:, :, sl])
                l1s.append((rgb_p - rgb_t).abs().mean().item())
                lp = rgb_p - F.avg_pool2d(F.pad(rgb_p, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
                lt = rgb_t - F.avg_pool2d(F.pad(rgb_t, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
                laps.append(lp.std().item() / max(1e-6, lt.std().item()))
    model.train()
    return sum(l1s) / max(1, len(l1s)), sum(laps) / max(1, len(laps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--init-ckpt",
        type=Path,
        default=_COMFY_ROOT / "models" / "h3_temporal_models" / "minimax_h3_latent_decimator_v3_bf16.safetensors",
    )
    ap.add_argument(
        "--out-ckpt",
        type=Path,
        default=_COMFY_ROOT / "models" / "h3_temporal_models" / "minimax_h3_latent_decimator_v4_bf16.safetensors",
    )
    ap.add_argument("--stage1-steps", type=int, default=10000)
    ap.add_argument("--stage2-steps", type=int, default=800)
    ap.add_argument("--skip-stage1", action="store_true")
    ap.add_argument("--smoke-crispvae", action="store_true")
    args = ap.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    crisp_path = _COMFY_ROOT / "models" / "vae" / "minimax_h3_crispvae_enc_int8_convrot.safetensors"

    if args.smoke_crispvae:
        from crispvae import load_crispvae

        print(f"Running CrispVAE differentiable parity + backward smoke test ({crisp_path.name})...", flush=True)
        crisp = load_crispvae(str(crisp_path), device=device, dtype=torch.bfloat16)
        z = torch.randn(1, 24, 5, 10, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
        t0 = time.time()
        with torch.no_grad():
            ref = next(crisp.iter_decode(z.detach()))[1].float()
        diff_rgb = crispvae_decode_block_diff(crisp, z)
        max_err = (diff_rgb.detach() - ref).abs().max().item()
        loss, lap_r = compute_crisp_rgb_loss(diff_rgb, ref)
        loss.backward()
        dt_ms = (time.time() - t0) * 1000.0
        vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        grad_ok = z.grad is not None and torch.isfinite(z.grad).all().item() and z.grad.abs().sum().item() > 0
        print(
            f"SMOKE OK: shape={tuple(diff_rgb.shape)} parity_max_err={max_err:.5f} "
            f"grad_ok={grad_ok} lap_r={lap_r:.4f} time={dt_ms:.0f}ms peak_vram={vram_mb:.0f}MB",
            flush=True,
        )
        return

    corpus_root = _COMFY_ROOT / "output" / "research" / "h3_temporal_finetune"
    out_ckpt = args.out_ckpt
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    train_by_task, val_by_task = load_clean_corpora(corpus_root)
    ff_by_task = {t: [x for x in train_by_task[t] if x["ff"]] for t in TASKS}

    model = MiniMaxH3LatentDecimator(
        base_ch=192, mid_ch=256, bot_ch=320, emb_dim=128,
        has_3to2=True, has_4to2=True, has_fullres_dil=True,
    ).to(device)
    warm_started = False
    if args.init_ckpt.is_file():
        init_sd = load_file(str(args.init_ckpt), device="cpu")
        missing, unexpected = model.load_state_dict(init_sd, strict=False)
        warm_started = True
        if "in_proj_3to2.weight" in missing:
            with torch.no_grad():
                model.in_proj_3to2.weight.copy_(model.in_projs["3"].weight)
                model.in_proj_3to2.bias.copy_(model.in_projs["3"].bias)
                model.rate_emb_3to2.copy_(model.rate_emb.weight[1:2])
                model.out_proj_3to2.weight.zero_()
                model.out_proj_3to2.bias.zero_()
        if "in_proj_4to2.weight" in missing:
            with torch.no_grad():
                model.in_proj_4to2.weight.copy_(model.in_projs["4"].weight)
                model.in_proj_4to2.bias.copy_(model.in_projs["4"].bias)
                model.rate_emb_4to2.copy_(model.rate_emb.weight[2:3])
                model.out_proj_4to2.weight.zero_()
                model.out_proj_4to2.bias.zero_()
        print(f"Warm-started from {args.init_ckpt.name} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    ema = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"MiniMaxH3LatentDecimator V4 params={n_params/1e6:.2f}M ({n_params*2/1e6:.1f} MB bf16)", flush=True)

    init_val = evaluate(ema, val_by_task, device)
    print(
        "Step 0 baseline:",
        {t: f"mse={v[0]:.4f} c16={v[1]:.4f} cos={v[2]:.4f} hf={v[3]:.3f}" for t, v in init_val.items()},
        flush=True,
    )

    ch_weight = torch.tensor([1.0] * 16 + [1.8] * 8, device=device, dtype=torch.float32).view(1, 24, 1, 1, 1)
    t_start = time.time()
    best_val_mse = sum(v[0] for v in init_val.values()) / len(TASKS)

    # =========================================================================
    # STAGE 1: Latent + HF-match training across all 4 tasks (2x, 3x, 4x, 3to2)
    # =========================================================================
    if not args.skip_stage1 and args.stage1_steps > 0:
        s1_steps = int(args.stage1_steps)
        phase1_steps = int(s1_steps * 0.67)
        init_lr = 1.5e-4 if warm_started else 3e-4
        opt = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=1e-4, betas=(0.9, 0.98))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s1_steps, eta_min=1e-5)

        running_loss = 0.0
        running_mse = 0.0
        model.train()
        print(f"\n=== STAGE 1: Latent + HF training ({s1_steps} steps) ===", flush=True)
        for step in range(1, s1_steps + 1):
            task = TASKS[step % len(TASKS)]
            if step <= phase1_steps:
                win, tgt, nk0 = sample_batch(train_by_task[task], batch_size=10, crop_hw=(14, 24), device=device)
            else:
                win, tgt, nk0 = sample_batch(ff_by_task[task], batch_size=4, crop_hw=None, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = forward_task(model, win, task)
            loss, mse_v = compute_loss(pred, tgt, win, nk0, ch_weight, task=task)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            decay = 0.992 if step < 1000 else 0.996
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(decay).add_(pm, alpha=1.0 - decay)

            running_loss += loss.item()
            running_mse += mse_v

            if step % 500 == 0:
                elapsed = time.time() - t_start
                sps = step / max(1e-3, elapsed)
                print(
                    f"S1 step {step:5d}/{s1_steps} | lr={sched.get_last_lr()[0]:.2e} | "
                    f"loss={running_loss/500:.4f} mse={running_mse/500:.4f} | {sps:.1f} it/s ({elapsed:.0f}s)",
                    flush=True,
                )
                running_loss = 0.0
                running_mse = 0.0

            if step % 2500 == 0 or step == s1_steps:
                val_res = evaluate(ema, val_by_task, device)
                avg_mse = sum(v[0] for v in val_res.values()) / len(TASKS)
                print(
                    f"  [S1 VAL step {step}] avg_mse={avg_mse:.4f} | "
                    + " | ".join(f"{t}: mse={v[0]:.4f} c16={v[1]:.4f} cos={v[2]:.4f} hf={v[3]:.3f}" for t, v in val_res.items()),
                    flush=True,
                )
                if avg_mse < best_val_mse:
                    best_val_mse = avg_mse
                    sd_bf16 = {k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in ema.state_dict().items()}
                    save_file(sd_bf16, str(out_ckpt))
                    print(f"  >> Saved S1 best EMA checkpoint -> {out_ckpt.name} (avg_mse={best_val_mse:.4f})", flush=True)

        if out_ckpt.is_file():
            best_sd = load_file(str(out_ckpt), device="cpu")
            model.load_state_dict(best_sd, strict=True)
            ema = copy.deepcopy(model).eval()
        del opt, sched
        torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 2: Frozen CrispVAE RGB + Sobel Edge + Laplacian + SSIM Fine-Tune
    # =========================================================================
    if args.stage2_steps > 0:
        from crispvae import load_crispvae

        print(f"\n=== STAGE 2: Frozen CrispVAE RGB/Edge Fine-Tune ({args.stage2_steps} steps) ===", flush=True)
        crisp = load_crispvae(str(crisp_path), device=device, dtype=torch.bfloat16)
        s2_rgb_l1_0, s2_lap_0 = evaluate_crisp_rgb(ema, crisp, val_by_task, device)
        print(f"  [S2 step 0] val CrispVAE RGB L1={s2_rgb_l1_0:.5f} | Lap_ratio={s2_lap_0:.4f}", flush=True)

        s2_steps = int(args.stage2_steps)
        opt2 = torch.optim.AdamW(model.parameters(), lr=1.5e-5, weight_decay=1e-4, betas=(0.9, 0.98))
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=s2_steps, eta_min=3e-6)

        best_s2_score = s2_rgb_l1_0 + 0.12 * abs(1.0 - s2_lap_0)
        run_lat, run_rgb, run_lap = 0.0, 0.0, 0.0
        t_s2 = time.time()
        model.train()
        for step in range(1, s2_steps + 1):
            task = TASKS[step % len(TASKS)]
            # Mix 50% full-frame + 50% crop batches to keep latent MSE anchored across all domains
            if step % 2 == 0:
                win, tgt, nk0 = sample_batch(ff_by_task[task], batch_size=3, crop_hw=None, device=device)
            else:
                win, tgt, nk0 = sample_batch(train_by_task[task], batch_size=6, crop_hw=(14, 24), device=device)

            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = forward_task(model, win, task)
            loss_lat, _ = compute_loss(pred, tgt, win, nk0, ch_weight, task=task)

            with torch.no_grad():
                mot0 = win[0, :, 1:-1].float().std(dim=1).mean(dim=0)  # [H, W]
                patch_scores = F.avg_pool2d(mot0[None, None], (8, 14), stride=1)[0, 0]
                flat_idx = int(patch_scores.argmax().item()) if random.random() < 0.8 else random.randrange(patch_scores.numel())
                py = flat_idx // int(patch_scores.shape[1])
                px = flat_idx % int(patch_scores.shape[1])

            t_sl = slice(5, 10) if (task in ("3to2", "4to2") and random.random() < 0.5) else slice(0, 5)
            p_patch = pred[0:1, :, t_sl, py : py + 8, px : px + 14]
            t_patch = tgt[0:1, :, t_sl, py : py + 8, px : px + 14]
            with torch.no_grad():
                rgb_t = crispvae_decode_block_diff(crisp, t_patch)
            rgb_p = crispvae_decode_block_diff(crisp, p_patch)
            loss_rgb, lap_r = compute_crisp_rgb_loss(rgb_p, rgb_t, blur_asym=2.2)

            total_loss = loss_lat + 1.8 * loss_rgb
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
            sched2.step()

            decay = 0.994
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(decay).add_(pm, alpha=1.0 - decay)

            run_lat += loss_lat.item()
            run_rgb += loss_rgb.item()
            run_lap += lap_r

            if step % 100 == 0:
                dt = time.time() - t_s2
                print(
                    f"S2 step {step:4d}/{s2_steps} | lr={sched2.get_last_lr()[0]:.2e} | "
                    f"lat={run_lat/100:.4f} rgb={run_rgb/100:.4f} lap_r={run_lap/100:.3f} | "
                    f"{step/max(1e-3, dt):.2f} it/s ({dt:.0f}s)",
                    flush=True,
                )
                run_lat, run_rgb, run_lap = 0.0, 0.0, 0.0

            if step % 200 == 0 or step == s2_steps:
                val_res = evaluate(ema, val_by_task, device)
                avg_mse = sum(v[0] for v in val_res.values()) / len(TASKS)
                v_l1, v_lap = evaluate_crisp_rgb(ema, crisp, val_by_task, device)
                score = v_l1 + 0.12 * abs(1.0 - v_lap)
                print(
                    f"  [S2 VAL step {step}] avg_mse={avg_mse:.4f} | rgb_L1={v_l1:.5f} lap_r={v_lap:.4f} | "
                    + " | ".join(f"{t}: mse={v[0]:.4f} c16={v[1]:.4f} hf={v[3]:.3f}" for t, v in val_res.items()),
                    flush=True,
                )
                if score < best_s2_score and 0.93 <= v_lap <= 1.03 and avg_mse <= best_val_mse * 1.08:
                    best_s2_score = score
                    sd_bf16 = {k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in ema.state_dict().items()}
                    save_file(sd_bf16, str(out_ckpt))
                    print(f"  >> Saved S2 best EMA checkpoint -> {out_ckpt.name} (rgb_L1={v_l1:.5f}, lap_r={v_lap:.4f})", flush=True)

    print(f"Training complete in {time.time()-t_start:.1f}s! Output -> {out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
