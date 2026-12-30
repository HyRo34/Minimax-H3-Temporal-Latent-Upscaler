"""Train `MiniMaxH3LatentDecimator` (`d× -> 1×`, d in {2, 3, 4}) on clean k0==0 H3 latent pairs.

Usage (from ComfyUI portable root):
  python_embeded/python.exe -u ComfyUI/custom_nodes/h3_latent_4x_tools/tools/train_latent_decimator.py
"""
from __future__ import annotations

import copy
import glob
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

_THIS = Path(__file__).resolve()
_PKG_PARENT = _THIS.parents[2]  # ComfyUI/custom_nodes
_COMFY_ROOT = _THIS.parents[3]  # ComfyUI
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))
if str(_COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMFY_ROOT))

from h3_latent_4x_tools.decimator import CENTER_PICKS, LATENT_CH, MiniMaxH3LatentDecimator  # noqa: E402


def _extract_block_window(z_dil: torch.Tensor, t0: int, d: int) -> torch.Tensor:
    """Return `[24, 5*d + 2, H, W]` window `[t0-1 .. t0+5*d]` clamped at clip boundaries."""
    t_len = int(z_dil.shape[1])
    idxs = [max(0, min(t_len - 1, t)) for t in range(t0 - 1, t0 + 5 * d + 1)]
    return z_dil[:, idxs].contiguous()


def load_clean_corpora(corpus_root: Path) -> tuple[dict[int, list[dict]], dict[int, list[dict]]]:
    """Load all clean (k0_err < 0.05) 2x/3x/4x block pairs into CPU RAM in bf16."""
    train_by_d: dict[int, list[dict]] = {2: [], 3: [], 4: []}
    val_by_d: dict[int, list[dict]] = {2: [], 3: [], 4: []}

    def _add_sample(d: int, win: torch.Tensor, tgt: torch.Tensor, next_k0: torch.Tensor,
                    weight: float, is_fullframe: bool, is_val: bool):
        item = {
            "win": win.to(torch.bfloat16).contiguous(),       # [24, 5d+2, H, W]
            "tgt": tgt.to(torch.bfloat16).contiguous(),       # [24, 5, H, W]
            "next_k0": next_k0.to(torch.bfloat16).contiguous(),  # [24, 1, H, W]
            "weight": float(weight),
            "ff": bool(is_fullframe),
        }
        (val_by_d if is_val else train_by_d)[d].append(item)

    # 1. Full-frame multi-rate corpora (high_2x/3x/4x + low)
    ff_dirs = [
        ("corpus_v2_highfps_24x42", 1.5),
        ("corpus_v3_multi_highfps_22f", 1.5),
        ("corpus_stage12_fullframe_24x40", 1.3),
    ]
    for dname, wt in ff_dirs:
        files = sorted(glob.glob(str(corpus_root / dname / "*.safetensors")))
        kept = 0
        for i, fp in enumerate(files):
            sd = load_file(fp, device="cpu")
            if "low" not in sd or "high_2x" not in sd:
                continue
            low = sd["low"][0]  # [24, T_low, H, W]
            hi2 = sd["high_2x"][0]
            if (hi2[:, 0].float() - low[:, 0].float()).abs().max().item() >= 0.05:
                continue
            is_val = (i % 19 == 0)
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
                    win = _extract_block_window(hi, t0, d)
                    tgt = low[:, b * 5 : (b + 1) * 5].contiguous()
                    next_k0 = low[:, (b + 1) * 5 : (b + 1) * 5 + 1].contiguous()
                    _add_sample(d, win, tgt, next_k0, wt, True, is_val)
            kept += 1
        print(f"Loaded {dname}: {kept}/{len(files)} clean files", flush=True)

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
            win = _extract_block_window(hi, 0, d)
            tgt = low[:, 0:5].contiguous()
            next_k0 = low[:, 5:6].contiguous()
            _add_sample(d, win, tgt, next_k0, wt, False, is_val)
            kept += 1
        print(f"Loaded {dname}: {kept}/{len(files)} clean files", flush=True)

    # 3. Clean 2D cel anime & H3 action multi-block corpus (strictly excluding eval_10s!)
    anime_files = sorted(glob.glob(str(corpus_root / "corpus_decimator_anime_24x42" / "*.safetensors")))
    anime_blks = 0
    for i, fp in enumerate(anime_files):
        sd = load_file(fp, device="cpu")
        z_full = sd["z_full"][0]  # [24, T_full, H, W]
        is_val = (i == len(anime_files) - 1)  # hold out 1 anime clip for val (plus eval_10s is 100% unseen!)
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
                win = _extract_block_window(z_full, t0, d)
                tgt = z_rt[:, b * 5 : (b + 1) * 5].contiguous()
                next_k0 = z_rt[:, (b + 1) * 5 : (b + 1) * 5 + 1].contiguous()
                _add_sample(d, win, tgt, next_k0, 3.5, True, is_val)
                anime_blks += 1
    print(f"Loaded corpus_decimator_anime_24x42: {len(anime_files)} clips -> {anime_blks} anime blocks", flush=True)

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
                win = _extract_block_window(hi, 0, d)
                tgt = z_low[:, 0:5].contiguous()
                next_k0 = z_low[:, 5:6].contiguous()
                _add_sample(d, win, tgt, next_k0, wt, False, is_val)
                added_rgb += 1
        print(f"Loaded corpus_decimator_clean_rgb_targets: {len(rgb_files)} scenes -> {added_rgb} genuine slow-mo anime/H3 pairs", flush=True)

    for d in (2, 3, 4):
        ff_c = sum(1 for x in train_by_d[d] if x["ff"])
        print(f"  Rate {d}x: train={len(train_by_d[d])} (fullframe={ff_c}) | val={len(val_by_d[d])}", flush=True)
    return train_by_d, val_by_d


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
                 ch_weight: torch.Tensor) -> tuple[torch.Tensor, float]:
    pred_f = pred.float()
    tgt_f = tgt.float()
    pk14 = pred_f[:, :, 1:5]
    tk14 = tgt_f[:, :, 1:5]

    # Motion weight: upweight fast-moving pixels up to 4x so blades/limbs/lanterns dominate gradients
    with torch.no_grad():
        mot_std = x_win[:, :, 1:-1].float().std(dim=2).mean(dim=1, keepdim=True)  # [B, 1, H, W]
        w_mot = (1.0 + 3.0 * mot_std.clamp(0.0, 2.0)).unsqueeze(2)  # [B, 1, 1, H, W]
        w_mot = w_mot / w_mot.mean().clamp_min(1e-6)

    err = F.smooth_l1_loss(pk14, tk14, beta=0.10, reduction="none")
    loss_main = (err * w_mot * ch_weight).mean()

    # Spatial gradient loss: preserves 1-cell cel ink outlines & crisp edges
    dx_p, dx_t = pk14[:, :, :, :, 1:] - pk14[:, :, :, :, :-1], tk14[:, :, :, :, 1:] - tk14[:, :, :, :, :-1]
    dy_p, dy_t = pk14[:, :, :, 1:, :] - pk14[:, :, :, :-1, :], tk14[:, :, :, 1:, :] - tk14[:, :, :, :-1, :]
    loss_grad = 0.5 * (F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t))

    # 2nd-order spatial Laplacian + HF energy matching (prevents L1 regression-to-mean edge softening!)
    lap_p = (
        pk14[:, :, :, 1:-1, 2:] + pk14[:, :, :, 1:-1, :-2]
        + pk14[:, :, :, 2:, 1:-1] + pk14[:, :, :, :-2, 1:-1]
        - 4.0 * pk14[:, :, :, 1:-1, 1:-1]
    )
    lap_t = (
        tk14[:, :, :, 1:-1, 2:] + tk14[:, :, :, 1:-1, :-2]
        + tk14[:, :, :, 2:, 1:-1] + tk14[:, :, :, :-2, 1:-1]
        - 4.0 * tk14[:, :, :, 1:-1, 1:-1]
    )
    loss_lap = F.l1_loss(lap_p, lap_t)
    loss_hf_std = (
        (dx_p.std(dim=(0, 2, 3, 4)) - dx_t.std(dim=(0, 2, 3, 4))).abs().mean()
        + (dy_p.std(dim=(0, 2, 3, 4)) - dy_t.std(dim=(0, 2, 3, 4))).abs().mean()
        + (lap_p.std(dim=(0, 2, 3, 4)) - lap_t.std(dim=(0, 2, 3, 4))).abs().mean()
    ) / 3.0

    # Temporal continuity loss across [k0, k1, k2, k3, k4, next_k0]
    seq_p = torch.cat((pred_f, next_k0.float()), dim=2)
    seq_t = torch.cat((tgt_f, next_k0.float()), dim=2)
    loss_temp = F.l1_loss(seq_p[:, :, 1:] - seq_p[:, :, :-1], seq_t[:, :, 1:] - seq_t[:, :, :-1])

    total = loss_main + 0.35 * loss_grad + 0.15 * loss_lap + 0.35 * loss_hf_std + 0.30 * loss_temp
    mse_val = F.mse_loss(pk14, tk14).item()
    return total, mse_val


@torch.no_grad()
def evaluate(model: MiniMaxH3LatentDecimator, val_by_d: dict[int, list[dict]], device: torch.device) -> dict[int, tuple[float, float, float, float]]:
    model.eval()
    out = {}
    for d in (2, 3, 4):
        mses, c16_mses, coss, hfs = [], [], [], []
        for item in val_by_d[d]:
            win = item["win"].unsqueeze(0).to(device=device, dtype=torch.bfloat16)
            tgt = item["tgt"].unsqueeze(0).to(device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model.forward_block(win, d=d).float()
            pk, tk = pred[:, :, 1:5], tgt[:, :, 1:5]
            mses.append(F.mse_loss(pk, tk).item())
            c16_mses.append(F.mse_loss(pk[:, 16:], tk[:, 16:]).item())
            coss.append(F.cosine_similarity(pk.flatten(1), tk.flatten(1)).mean().item())
            hf_p = (pk[:, :, :, :, 1:] - pk[:, :, :, :, :-1]).std().item()
            hf_t = (tk[:, :, :, :, 1:] - tk[:, :, :, :, :-1]).std().item()
            hfs.append(hf_p / max(1e-6, hf_t))
        out[d] = (
            sum(mses) / max(1, len(mses)),
            sum(c16_mses) / max(1, len(c16_mses)),
            sum(coss) / max(1, len(coss)),
            sum(hfs) / max(1, len(hfs)),
        )
    model.train()
    return out


def main():
    random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    corpus_root = _COMFY_ROOT / "output" / "research" / "h3_temporal_finetune"
    v1_ckpt = _COMFY_ROOT / "models" / "h3_temporal_models" / "minimax_h3_latent_decimator_v1_bf16.safetensors"
    out_ckpt = _COMFY_ROOT / "models" / "h3_temporal_models" / "minimax_h3_latent_decimator_v2_bf16.safetensors"
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    train_by_d, val_by_d = load_clean_corpora(corpus_root)
    ff_by_d = {d: [x for x in train_by_d[d] if x["ff"]] for d in (2, 3, 4)}

    model = MiniMaxH3LatentDecimator(base_ch=192, mid_ch=256, bot_ch=320, emb_dim=128).to(device)
    warm_started = False
    if v1_ckpt.is_file():
        model.load_state_dict(load_file(str(v1_ckpt), device="cpu"), strict=True)
        warm_started = True
        print(f"Warm-started from {v1_ckpt.name}", flush=True)
    ema = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"MiniMaxH3LatentDecimator params={n_params/1e6:.2f}M ({n_params*2/1e6:.1f} MB bf16)", flush=True)

    # Baseline eval at step 0 (exact zero-init center-slice!)
    init_val = evaluate(ema, val_by_d, device)
    print("Step 0 baseline:", {d: f"mse={v[0]:.4f} c16={v[1]:.4f} cos={v[2]:.4f} hf={v[3]:.3f}" for d, v in init_val.items()}, flush=True)

    total_steps = 10000 if warm_started else 12000
    phase1_steps = 7000 if warm_started else 8000
    init_lr = 1.5e-4 if warm_started else 3e-4
    opt = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=1e-4, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
    ch_weight = torch.tensor([1.0] * 16 + [1.8] * 8, device=device, dtype=torch.float32).view(1, 24, 1, 1, 1)

    t_start = time.time()
    best_val_mse = 1e9
    running_loss = 0.0
    running_mse = 0.0

    model.train()
    for step in range(1, total_steps + 1):
        d = (2, 3, 4)[step % 3]
        if step <= phase1_steps:
            win, tgt, nk0 = sample_batch(train_by_d[d], batch_size=12, crop_hw=(14, 24), device=device)
        else:
            # Phase 2: full-frame 24x40/24x42 training for wide-field motion tracking!
            win, tgt, nk0 = sample_batch(ff_by_d[d], batch_size=4, crop_hw=None, device=device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model.forward_block(win, d=d)
        loss, mse_v = compute_loss(pred, tgt, win, nk0, ch_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        # EMA update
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
                f"step {step:5d}/{total_steps} | lr={sched.get_last_lr()[0]:.2e} | "
                f"loss={running_loss/500:.4f} mse={running_mse/500:.4f} | {sps:.1f} it/s ({elapsed:.0f}s)",
                flush=True,
            )
            running_loss = 0.0
            running_mse = 0.0

        if step % 2000 == 0 or step == total_steps:
            val_res = evaluate(ema, val_by_d, device)
            avg_mse = sum(v[0] for v in val_res.values()) / 3.0
            print(
                f"  [VAL step {step}] avg_mse={avg_mse:.4f} | "
                + " | ".join(f"{d}x: mse={v[0]:.4f} c16={v[1]:.4f} cos={v[2]:.4f} hf={v[3]:.3f}" for d, v in val_res.items()),
                flush=True,
            )
            if avg_mse < best_val_mse:
                best_val_mse = avg_mse
                sd_bf16 = {k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in ema.state_dict().items()}
                save_file(sd_bf16, str(out_ckpt))
                print(f"  >> Saved new best EMA checkpoint -> {out_ckpt.name} (avg_mse={best_val_mse:.4f})", flush=True)

    print(f"Training complete in {time.time()-t_start:.1f}s! Best val avg_mse={best_val_mse:.4f} -> {out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
