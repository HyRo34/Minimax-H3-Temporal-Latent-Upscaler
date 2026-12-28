"""Clean-room offline trainer for MiniMax H3 Block-28 linear semantic probes (Face & Smear).

Uses only PyTorch and safetensors (zero extra runtime dependencies). Outputs MIT-owned 5,376-D
direction vectors compatible with `MiniMaxH3TemporalHourglass` (`ComfyUI/models/h3_probes/`).

Two training modes:
  1. Self-supervised Smear Probe (`--kind smear`):
     Provide pairs of `(hidden_28, pass1_frames, v3_repaired_frames)` or `(hidden_28, labels)` `.pt`/`.safetensors`
     samples. When pixel/latent pairs are supplied, `|v3_repaired - pass1|` pooled onto H3's `[T, rows, cols]`
     patch grid automatically generates ground-truth smear labels with zero manual annotation.
  2. Face Probe (`--kind face`):
     Provide pairs of `(hidden_28, face_mask)` samples where `face_mask` is a binary `[T, rows, cols]`
     (or `[T, H, W]` automatically pooled) mask covering small/medium faces (anime or photoreal).

Example usage:
    python tools/fit_h3_block28_probes.py --kind smear --dataset_dir /path/to/samples --output ComfyUI/models/h3_probes/h3_smear_probe_v1.safetensors
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

DEFAULT_BLOCK_INDEX = 28


def compute_self_supervised_smear_scores(
    pass1_tensor: torch.Tensor,
    v3_repaired_tensor: torch.Tensor,
    rows: int,
    cols: int,
    t_steps: int | None = None,
) -> torch.Tensor:
    """Compute continuous `[T, rows, cols]` smear repair magnitude `|V3_repaired - Pass1|` on H3's token grid."""
    p1 = pass1_tensor.detach().float()
    p2 = v3_repaired_tensor.detach().float()
    if p1.ndim == 5:
        delta = (p2[0] - p1[0]).abs().mean(dim=0)  # [T, H, W]
    elif p1.ndim == 4:
        if p1.shape[-1] in (1, 3, 4):
            delta = (p2 - p1).abs().mean(dim=-1)
        else:
            delta = (p2 - p1).abs().mean(dim=1)
    else:
        raise ValueError(f"Expected 4D or 5D tensor for smear labeling, got shape {tuple(p1.shape)}.")
    pooled = F.adaptive_avg_pool2d(delta.unsqueeze(1), (int(rows), int(cols)))[:, 0]
    if t_steps is not None and int(pooled.shape[0]) != int(t_steps):
        n_f = int(pooled.shape[0])
        t_out = int(t_steps)
        out = pooled.new_zeros((t_out, int(rows), int(cols)))
        for tok in range(t_out):
            blk, phase = divmod(tok, 5)
            if phase == 0:
                f0 = blk * 17
                f1 = f0 + 1
            else:
                f0 = blk * 17 + 1 + (phase - 1) * 4
                f1 = f0 + 4
            f0 = min(max(0, f0), max(0, n_f - 1))
            f1 = min(max(f0 + 1, f1), n_f)
            out[tok] = pooled[f0:f1].mean(dim=0)
        pooled = out
    return pooled


def build_self_supervised_smear_labels(
    pass1_tensor: torch.Tensor,
    v3_repaired_tensor: torch.Tensor,
    rows: int,
    cols: int,
    top_quantile: float = 0.85,
    t_steps: int | None = None,
) -> torch.Tensor:
    """Compute binary `[T, rows, cols]` smear labels from `|V3_repaired - Pass1|` patch deltas."""
    pooled = compute_self_supervised_smear_scores(pass1_tensor, v3_repaired_tensor, rows, cols, t_steps=t_steps)
    thresh = float(torch.quantile(pooled.flatten(), float(top_quantile)))
    return (pooled >= max(thresh, 1e-6)).float()


def pool_mask_to_grid(mask: torch.Tensor, t_steps: int, rows: int, cols: int) -> torch.Tensor:
    """Pool any `[T, H, W]` (or `[T, rows, cols]`) binary mask onto `[t_steps, rows, cols]`."""
    m = mask.detach().float()
    if m.ndim == 4:
        m = m.squeeze(1) if m.shape[1] == 1 else m.mean(dim=-1)
    if int(m.shape[0]) != int(t_steps):
        m = F.interpolate(
            m.unsqueeze(0).unsqueeze(0),
            size=(int(t_steps), int(rows), int(cols)),
            mode="trilinear",
            align_corners=False,
        )[0, 0]
    elif int(m.shape[1]) != int(rows) or int(m.shape[2]) != int(cols):
        m = F.adaptive_max_pool2d(m.unsqueeze(1), (int(rows), int(cols)))[:, 0]
    return (m > 0.5).float()


def fit_linear_probe(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    l2_reg: float = 1.0,
    steps: int = 40,
    lr: float = 1.0,
    top_k_dims: int = 0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Fit a rotation-invariant L2-regularized cosine-space logistic linear probe `[D]` via L-BFGS."""
    x = torch.nan_to_num(features.detach().float(), nan=0.0, posinf=65504.0, neginf=-65504.0)
    y = labels.detach().float().reshape(-1)
    if x.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"Feature/label shape mismatch: {tuple(x.shape)} vs {tuple(y.shape)}.")
    # Match inference-time RMS normalization in `probes.score_hidden_tokens`.
    x_norm = x / x.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)

    pos = float((y > 0.5).sum().item())
    neg = float((y <= 0.5).sum().item())
    if pos < 1.0 or neg < 1.0:
        raise ValueError(f"Probe fitting requires both positive ({pos}) and negative ({neg}) tokens.")
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=x_norm.device)

    dim = int(x_norm.shape[1])
    w = torch.zeros(dim, dtype=torch.float32, device=x_norm.device, requires_grad=True)
    bias = torch.zeros((), dtype=torch.float32, device=x_norm.device, requires_grad=True)

    opt = torch.optim.LBFGS([w, bias], lr=float(lr), max_iter=int(max(5, steps)), line_search_fn="strong_wolfe")

    def _closure():
        opt.zero_grad(set_to_none=True)
        logits = x_norm @ w + bias
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight) + 0.5 * float(l2_reg) * w.square().sum()
        loss.backward()
        return loss

    opt.step(_closure)

    direction = w.detach().clone()
    if int(top_k_dims) > 0 and int(top_k_dims) < dim:
        keep = torch.topk(direction.abs(), k=int(top_k_dims)).indices
        sparse = torch.zeros_like(direction)
        sparse[keep] = direction[keep]
        direction = sparse
    w_norm = float(direction.norm().clamp_min(1e-6).item())
    direction = direction / w_norm
    with torch.no_grad():
        raw_scores = x_norm @ direction

    # Fit 1D unregularized Platt calibration `(scale, bias)` on the fixed unit direction under the
    # natural class prior so L2 shrinkage of `||w||` never compresses posterior probabilities.
    cal_scale = torch.tensor(max(w_norm, 0.25), dtype=torch.float32, device=x_norm.device, requires_grad=True)
    cal_bias = torch.tensor(-math.log(max(neg / pos, 1e-6)), dtype=torch.float32, device=x_norm.device, requires_grad=True)
    cal_opt = torch.optim.LBFGS([cal_scale, cal_bias], lr=1.0, max_iter=40, line_search_fn="strong_wolfe")

    def _cal_closure():
        cal_opt.zero_grad(set_to_none=True)
        cal_logits = raw_scores * cal_scale + cal_bias
        cal_loss = F.binary_cross_entropy_with_logits(cal_logits, y)
        cal_loss.backward()
        return cal_loss

    cal_opt.step(_cal_closure)
    scale_val = float(cal_scale.detach().item())
    bias_val = float(cal_bias.detach().item())
    if not math.isfinite(scale_val) or scale_val <= 1e-4 or not math.isfinite(bias_val):
        scale_val = w_norm
        bias_val = float(bias.detach().item()) - math.log(max(neg / pos, 1e-6))

    with torch.no_grad():
        logits = raw_scores * scale_val + bias_val
        preds = logits > 0.0
        tp = float(((preds) & (y > 0.5)).sum().item())
        tn = float(((~preds) & (y <= 0.5)).sum().item())
        acc = (tp + tn) / float(y.numel())
        train_auc = compute_roc_auc(logits, y)
        pos_mean = float(raw_scores[y > 0.5].mean().item())
        neg_mean = float(raw_scores[y <= 0.5].mean().item())
    metrics = {
        "tokens": float(y.numel()),
        "positives": pos,
        "accuracy": round(acc, 4),
        "train_roc_auc": round(train_auc, 4),
        "pos_score_mean": round(pos_mean, 4),
        "neg_score_mean": round(neg_mean, 4),
        "separation": round(pos_mean - neg_mean, 4),
        "scale": round(scale_val, 6),
        "bias": round(bias_val, 6),
    }
    return direction.cpu().contiguous(), metrics


@torch.no_grad()
def compute_roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Exact rank-based ROC-AUC without sklearn dependency."""
    s = scores.detach().float().reshape(-1)
    y = (labels.detach().float().reshape(-1) > 0.5)
    n_pos = int(y.sum().item())
    n_neg = int((~y).sum().item())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = torch.argsort(s)
    ranks = torch.empty_like(order, dtype=torch.float64)
    ranks[order] = torch.arange(1, s.numel() + 1, dtype=torch.float64, device=s.device)
    pos_rank_sum = float(ranks[y].sum().item())
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def save_probe_safetensors(
    output_path: str | Path,
    direction: torch.Tensor,
    *,
    probe_kind: str,
    block_index: int = DEFAULT_BLOCK_INDEX,
    metrics: dict[str, float] | None = None,
) -> Path:
    """Write a clean-room probe `.safetensors` file readable by `probes.load_probe_direction`."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "format": "h3_block_probe_v1",
        "license": "MIT",
        "probe_kind": str(probe_kind),
        "block_index": str(int(block_index)),
    }
    if metrics:
        if "scale" in metrics:
            meta["scale"] = str(float(metrics["scale"]))
        if "bias" in metrics:
            meta["bias"] = str(float(metrics["bias"]))
        meta["metrics"] = json.dumps(metrics)
    save_file({"direction": direction.detach().to(device="cpu", dtype=torch.float32).contiguous()}, str(out), metadata=meta)
    return out


def _load_sample_files(
    sample_paths: Iterable[Path],
    kind: str,
    smear_quantile: float,
    smear_thresh: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float | None]:
    feat_list, lbl_list, continuous_smear = [], [], []
    has_continuous = False
    for path in sample_paths:
        data = load_file(str(path), device="cpu") if path.suffix == ".safetensors" else torch.load(str(path), map_location="cpu", weights_only=True)
        hidden = data["hidden"]
        if hidden.ndim == 4:
            t_s, rows, cols, dim = hidden.shape
            feat_flat = hidden.reshape(-1, dim)
        elif hidden.ndim == 2:
            feat_flat = hidden
            t_s, rows, cols = int(data.get("t_steps", 1)), int(data.get("rows", 1)), int(data.get("cols", hidden.shape[0]))
        else:
            raise ValueError(f"{path.name}: `hidden` must be [N, D] or [T, rows, cols, D], got {tuple(hidden.shape)}.")
        if "labels" in data:
            lbl = data["labels"].float().reshape(-1)
            lbl_list.append(lbl)
        elif kind == "smear" and "smear_delta" in data:
            continuous_smear.append(data["smear_delta"].float().reshape(-1))
            has_continuous = True
        elif kind == "smear" and "pass1" in data and "v3_repaired" in data:
            scores = compute_self_supervised_smear_scores(data["pass1"], data["v3_repaired"], rows, cols, t_steps=t_s)
            continuous_smear.append(scores.reshape(-1))
            has_continuous = True
        elif kind == "face" and "face_mask" in data:
            lbl = pool_mask_to_grid(data["face_mask"], t_s, rows, cols).reshape(-1)
            lbl_list.append(lbl)
        else:
            raise ValueError(f"{path.name}: missing labels (or pass1+v3_repaired for smear / face_mask for face).")
        feat_list.append(feat_flat)
    feats = torch.cat(feat_list, dim=0)
    used_thresh = smear_thresh
    if has_continuous:
        all_delta = torch.cat(continuous_smear, dim=0)
        if used_thresh is None:
            used_thresh = max(float(torch.quantile(all_delta, float(smear_quantile)).item()), 1e-6)
        lbls = (all_delta >= float(used_thresh)).float()
    else:
        lbls = torch.cat(lbl_list, dim=0)
    return feats, lbls, used_thresh


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit a clean-room MiniMax H3 Block-28 linear probe.")
    parser.add_argument("--kind", choices=["face", "smear"], required=True)
    parser.add_argument("--dataset_dir", type=Path, required=True, help="Directory of .safetensors/.pt sample dumps.")
    parser.add_argument("--val_dir", type=Path, default=None, help="Optional held-out validation sample directory.")
    parser.add_argument("--output", type=Path, required=True, help="Destination .safetensors path.")
    parser.add_argument("--block_index", type=int, default=DEFAULT_BLOCK_INDEX)
    parser.add_argument("--smear_quantile", type=float, default=0.85)
    parser.add_argument("--l2_reg", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--top_k_dims", type=int, default=0, help="Optional sparse top-k dimension pruning (0 = dense).")
    args = parser.parse_args(argv)

    samples = sorted(
        p for p in args.dataset_dir.iterdir()
        if p.is_file() and p.suffix in (".safetensors", ".pt")
    )
    if not samples:
        raise FileNotFoundError(f"No .safetensors or .pt samples found in {args.dataset_dir}")

    features, labels, used_thresh = _load_sample_files(samples, args.kind, args.smear_quantile)
    direction, metrics = fit_linear_probe(
        features,
        labels,
        l2_reg=args.l2_reg,
        steps=args.steps,
        lr=args.lr,
        top_k_dims=args.top_k_dims,
    )
    if used_thresh is not None:
        metrics["smear_thresh"] = round(float(used_thresh), 6)
    if args.val_dir is not None and args.val_dir.is_dir():
        val_samples = sorted(
            p for p in args.val_dir.iterdir()
            if p.is_file() and p.suffix in (".safetensors", ".pt")
        )
        if val_samples:
            v_feats, v_lbls, _ = _load_sample_files(val_samples, args.kind, args.smear_quantile, smear_thresh=used_thresh)
            vx = torch.nan_to_num(v_feats.float(), nan=0.0, posinf=65504.0, neginf=-65504.0)
            vx = vx / vx.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            v_logits = (vx @ direction) * float(metrics["scale"]) + float(metrics["bias"])
            v_preds = v_logits > 0.0
            v_acc = float(((v_preds == (v_lbls > 0.5)).float().mean()).item())
            v_auc = compute_roc_auc(v_logits, v_lbls)
            metrics["val_tokens"] = float(v_lbls.numel())
            metrics["val_positives"] = float((v_lbls > 0.5).sum().item())
            metrics["val_accuracy"] = round(v_acc, 4)
            metrics["val_roc_auc"] = round(v_auc, 4)
    saved = save_probe_safetensors(
        args.output,
        direction,
        probe_kind=args.kind,
        block_index=args.block_index,
        metrics=metrics,
    )
    print(f"Saved {args.kind} probe ({direction.numel()}-D, block {args.block_index}) -> {saved} | {metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
