"""Native MiniMax H3 Anime Cadence node (authentic 90s animation on twos / adaptive 12-24fps)."""
import logging
import time

import torch
import torch.nn.functional as F

from comfy_api.latest import io

from .helpers import CATEGORY


_CADENCE_MODES = [
    "off",
    "on_twos (12fps classic)",
    "adaptive_twos (12/24fps smart)",
    "on_threes (8fps limited)",
]


def _parse_cadence_mode(mode):
    s = str(mode or "off").strip().lower()
    if s.startswith("on_twos"):
        return "on_twos"
    if s.startswith("adaptive"):
        return "adaptive_twos"
    if s.startswith("on_threes"):
        return "on_threes"
    return "off"


def compute_anime_cadence_indices(
    images,
    cadence_mode="on_twos (12fps classic)",
    cut_threshold=0.18,
    pan_sensitivity=0.55,
):
    """Compute per-frame source indices implementing cut-aware anime cadence inside a 24fps stream."""
    n = int(images.shape[0])
    key = _parse_cadence_mode(cadence_mode)
    if key == "off" or n <= 2:
        return list(range(n)), {"mode": key, "cuts": 0, "ones": 0, "unique": n}

    base_hold = 3 if key == "on_threes" else 2
    cut_th = float(max(0.03, min(0.80, cut_threshold)))
    pan_sens = float(max(0.0, min(1.0, pan_sensitivity)))
    # Fraction of downsampled frame pixels moving (>0.032 luma delta) to classify as a full-frame camera pan.
    pan_frac_th = 0.78 - 0.42 * pan_sens
    impact_mad_th = max(0.06, cut_th * 0.55)

    # Downsample to ~160px wide luma for fast vectorized cut & pan analysis (~5ms for 243f 768p)
    with torch.no_grad():
        h, w = int(images.shape[1]), int(images.shape[2])
        scale = min(1.0, 160.0 / float(max(1, w)))
        sh = max(16, int(round(h * scale)))
        sw = max(16, int(round(w * scale)))
        # Process in chunks to keep peak memory tiny on 10s+ 768p clips
        lumas = []
        chunk = 48
        for start in range(0, n, chunk):
            sub = images[start : start + chunk].float()
            y = 0.299 * sub[..., 0] + 0.587 * sub[..., 1] + 0.114 * sub[..., 2]
            y = y.unsqueeze(1)
            if sh != h or sw != w:
                y = F.interpolate(y, size=(sh, sw), mode="area")
            lumas.append(y.squeeze(1).cpu())
        luma = torch.cat(lumas, dim=0)  # [N, sh, sw]
        diffs = (luma[1:] - luma[:-1]).abs()
        mads = diffs.mean(dim=(1, 2)).tolist()
        active_fracs = (diffs > 0.032).float().mean(dim=(1, 2)).tolist()

    keep_idx = [0]
    held = 1
    cuts = 0
    ones = 0

    for i in range(1, n):
        mad = mads[i - 1]
        afrac = active_fracs[i - 1]
        if mad >= cut_th:
            # Hard scene cut: reset phase immediately so cuts never lag by 1-2 frames
            keep_idx.append(i)
            held = 1
            cuts += 1
            continue

        if key == "adaptive_twos":
            is_pan = (afrac >= pan_frac_th) and (mad >= 0.016)
            is_impact = mad >= impact_mad_th
            if is_pan or is_impact:
                keep_idx.append(i)
                held = 1
                ones += 1
                continue

        if held >= base_hold:
            keep_idx.append(i)
            held = 1
        else:
            keep_idx.append(keep_idx[-1])
            held += 1

    unique = len(set(keep_idx))
    return keep_idx, {"mode": key, "cuts": cuts, "ones": ones, "unique": unique}


class MiniMaxH3AnimeCadence(io.ComfyNode):
    """Apply authentic 90s anime cel cadence (on twos / adaptive 12-24fps / on threes) while preserving exact 24fps audio sync."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AnimeCadence",
            display_name="MiniMax H3 Anime Cadence (On Twos)",
            category=CATEGORY,
            description=(
                "Converts smooth 24fps video into crisp 1990s anime cel cadence (on twos = 12fps classic, "
                "adaptive twos = 12fps character cels + 24fps camera pans/impact flashes, or on threes = 8fps) "
                "while preserving exact 24fps frame count, audio sync, and hard cut timing."
            ),
            inputs=[
                io.Image.Input("images"),
                io.Combo.Input("cadence_mode", options=_CADENCE_MODES, default="off"),
                io.Float.Input(
                    "cut_threshold",
                    default=0.18,
                    min=0.05,
                    max=0.50,
                    step=0.01,
                    tooltip="Mean frame diff triggering a hard scene-cut phase reset so cuts never lag.",
                ),
                io.Float.Input(
                    "pan_sensitivity",
                    default=0.55,
                    min=0.10,
                    max=1.00,
                    step=0.05,
                    tooltip="Adaptive Twos only: higher values switch camera pans to smooth 24fps (ones) more readily.",
                ),
                io.Float.Input(
                    "film_grain_24fps",
                    default=0.0,
                    min=0.0,
                    max=0.03,
                    step=0.002,
                    tooltip="Optional subtle 24fps 35mm projector grain refreshed every frame over held cels (0.0 = clean hold, 0.006 = subtle film life).",
                ),
                io.Int.Input("seed", default=0, min=0, max=2147483647, step=1),
            ],
            outputs=[
                io.Image.Output(display_name="images"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images,
        cadence_mode="off",
        cut_threshold=0.18,
        pan_sensitivity=0.55,
        film_grain_24fps=0.0,
        seed=0,
    ) -> io.NodeOutput:
        key = _parse_cadence_mode(cadence_mode)
        if key == "off" or images is None or not torch.is_tensor(images) or int(images.shape[0]) <= 2:
            return io.NodeOutput(images, "AnimeCadence: off (native 24fps passthrough).")

        t0 = time.perf_counter()
        n = int(images.shape[0])
        keep_idx, stats = compute_anime_cadence_indices(
            images,
            cadence_mode=cadence_mode,
            cut_threshold=cut_threshold,
            pan_sensitivity=pan_sensitivity,
        )
        idx_t = torch.tensor(keep_idx, dtype=torch.long, device=images.device)
        out = images.index_select(0, idx_t)

        grain_amt = float(film_grain_24fps or 0.0)
        if grain_amt > 1e-5:
            gen = torch.Generator(device="cpu").manual_seed(int(seed or 0) + 1994)
            # Apply subtle monochrome 35mm grain per frame in small chunks to avoid large peak allocations
            out = out.clone()
            h, w = int(out.shape[1]), int(out.shape[2])
            chunk = 24
            for start in range(0, n, chunk):
                end = min(n, start + chunk)
                noise = torch.randn((end - start, h, w, 1), generator=gen, dtype=torch.float32) * grain_amt
                out[start:end] = (out[start:end].float() + noise.to(out.device)).clamp(0.0, 1.0).to(out.dtype)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        eff_fps = 24.0 * float(stats["unique"]) / float(max(1, n))
        report = (
            f"AnimeCadence ({stats['mode']}): {n}f -> {stats['unique']} unique cels "
            f"(eff {eff_fps:.1f} fps, {stats['cuts']} cut reset(s), {stats['ones']} 1s pan/flash frame(s)"
            f"{f', grain={grain_amt:.3f}' if grain_amt > 1e-5 else ''}) in {dt_ms:.1f}ms."
        )
        logging.info("[MiniMaxH3AnimeCadence] %s", report)
        return io.NodeOutput(out, report)
