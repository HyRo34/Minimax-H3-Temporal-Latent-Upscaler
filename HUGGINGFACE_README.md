---
license: cc-by-nc-4.0
base_model:
  - George0667/MiniMax_Temporal_Upscaler
base_model_relation: finetune
pipeline_tag: image-to-video
library_name: comfyui
tags:
  - minimax-h3
  - minimax
  - video-generation
  - temporal-upscaler
  - latent-upscaler
  - comfyui
  - de-smear
  - de-rope
  - bf16
---

# MiniMax H3 Temporal Upscaler 4x (De-Smear / De-Rope) — V3

Fine-tuned **native single-pass `4x` temporal latent upscaler (`V3`)** for **MiniMax H3**, built for the [Minimax-H3-Temporal-Latent-Upscaler](https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler) ComfyUI node pack (`v3.0.0`).

MiniMax H3 compresses video `4x` in time inside its 3D VAE, causing fast limbs, spinning weapons, skateboards, flips, and rapid pans to smear or rope into ghost trails. V3 repairs fast-motion bursts **directly in latent space** while preserving static backgrounds, supporting arbitrary aspect ratios (`16:9`, `9:16`, `1:1`, and odd latent grids), and keeping Pass-1 stereo audio lip-sync locked.

---

## Visual Examples (Before vs After)

Full looping WebP previews, 1:1 zoomed crops, and MP4s with stereo audio are hosted in the companion GitHub repository.

- **Live-Action Skateboard Kickflip (`16:9` `4x` De-Smear + `1344x768` HD)** [Still with 1:1 Zoom](https://raw.githubusercontent.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler/main/assets/v3_demo_kickflip_still.jpg) · [MP4 with Audio](https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler/raw/main/demos/v3_demo_kickflip.mp4)
- **Live-Action Spinning Bo-Staff (`16:9` Extreme Motion)** [Frames 87 & 95 Still](https://raw.githubusercontent.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler/main/assets/v3_demo_bostaff_still.jpg) · [MP4 with Audio](https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler/raw/main/demos/v3_demo_bostaff.mp4)
- **2D Anime Aerial Blade Slash (`9:16` Portrait)** [Frame 36 Still](https://raw.githubusercontent.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler/main/assets/v3_demo_anime_portrait_still.jpg) · [MP4 with Audio](https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler/raw/main/demos/v3_demo_anime_portrait.mp4)

---

## What Changed in V3

**`minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors`** (V3-A) is a direct drop-in upgrade over V2, V1, and the upstream George0667 `v2` checkpoint.

### Architecture Upgrades (100% Pure PyTorch, Zero Compiled Extensions)
- **`MotionWarpTemporalResampler`** Predicts per-pixel 2D optical offsets (`±128` video px reach) and an occlusion blend gate via `F.grid_sample` before fusion to align large inter-frame jumps.
- **Upgraded `DeGhostTemporalBridge`** Uses `fp32` `GroupNorm` matching `ResBlockEmb3D` plus arbitrary-shape windowed 3D self-attention (`F.scaled_dot_product_attention` with automatic padding and unpadding) for `~±64 px` spatial de-ghosting.
- **`C16MotionRefiner` (`512 -> 128 -> 8`)** Dedicated slab-exact side-head for Pass-2 auxiliary channels `ch16..23`, trained with fixed-floor motion-gated orthogonal refitting to keep static backgrounds tight (`f4_bg = 0.1517`) while releasing fast-moving foregrounds to exact ground truth.

### Measured Improvements Over V2
- **Stronger across both Hybrid-DMAD and Base MiniMax H3** Lowers 3-probe mean `all24` DiT velocity error on both Hybrid-DMAD (`0.1706 -> 0.1631`, `-12.9%` on `9:16` portrait) and standard Base MiniMax H3 (`0.1771 -> 0.1689`, `-15.4%` on `9:16` portrait), removing left-edge weapon splintering seen under Base H3 with V2.
- **Closes the 1-step vs 2-step Pass-2 gap** Enables `distilled_1step_desmear` on fast spinning props and stunts while staying sharp, cutting Pass-2 sampling time nearly in half.
- **Multi-aspect & OOD generalization** Trained across `16:9` landscape, `9:16` portrait, and `1:1` square live-action, 2D anime, and 3D CGI clips with `Sol-H3-VAE`, ConvNeXt perceptual loss, and a 3D spatiotemporal PatchGAN, beating V2 on `5/5` legacy probes and `12/16` out-of-distribution probes.
- **Fast and low-VRAM** Runs a `24x42` `4x` clip in `0.81s` (`0.99 GB` VRAM) and a full 10-second `4x` clip (`287` tokens) in `~12s` under `1.12 GB` VRAM on an 8 GB RTX 4060 Laptop GPU.

### Experimental V3-B Checkpoint (Optional)
- **`minimax_h3_temporal_upscaler_4x_desmear_v3b_rf_exp_bf16.safetensors`** freezes all V3 weights as Pass 0 and adds a zero-initialized 48-channel residual rectified-flow head (`23.02M` extra params) supporting 1-step (`1.78s`) or 2-step (`2.61s`) refinement via the node `rf_steps` selector (`auto`, `0 (deterministic)`, `1`, `2`).
- In side-by-side 1:1 visual comparisons across 4 scenes and `05_MiniMax_H3_Ultra_V2.json`, deterministic **V3 (`v3_bf16`)** remains the recommended primary release because it runs `~3x` faster in the upscaler and avoids minor RF noise streaks while matching V3-B in 3-pass HD quality.

---

## Model Files & Safetensors Metadata

| File | Role | Size | Tensors | SHA-256 | Safetensors `__metadata__` |
| --- | --- | --- | --- | --- | --- |
| **`minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors`** | **Primary V3 (Recommended)** | `661 MB` | `385` | `41f0c93a703916814fa243fb0d57b00d582f1f710ee0e7d8000a6b1ae0d8be0b` | `model_version=v3a`, `native_4x=1`, `max_t_embed=3.0`, `has_motion_warp=1`, `has_deghost=1`, `deghost_fp32_norm=1`, `deghost_wide_mode=win_attn`, `has_c16_head=1` |
| `minimax_h3_temporal_upscaler_4x_desmear_v3b_rf_exp_bf16.safetensors` | Experimental V3-B RF | `705 MB` | `491` | `25dda6d9185bae5cce72cd6f0173b5d43fc974b3978a84b15f1a9ec7ca1cfcd9` | All V3 flags + `model_version=v3b_rf`, `has_rf_head=1`, `rf_steps=2`, `rf_sigma_init=0.200`, `rf_lora_rank=32` |
| `minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors` | Legacy V2 | `660 MB` | `348` | — | `model_version=v2`, `native_4x=1`, `max_t_embed=3.0`, `has_deghost=1` |
| `minimax_h3_temporal_upscaler_4x_desmear_v1_bf16.safetensors` | Legacy V1 | `659 MB` | `334` | — | `native_4x=1`, `max_t_embed=3.0` |
| `h3_temporal_v2_bf16.safetensors` | Upstream Base (George0667) | `659 MB` | `326` | — | `temporal=true`, `precision=bf16`, `arch=h3` |

---

## Installation & Usage (ComfyUI)

1. **Install or update the companion node pack (`v3.0.0+`):**
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler.git
   ```
2. **Place the V3 checkpoint** in:
   ```text
   ComfyUI/models/h3_temporal_models/minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors
   ```
3. *(Recommended for 3-Pass `768p` / `1088p` / `4x`)* Place `TaoMate-RefVSR-upsampler.safetensors` and/or `minimax_h3_latent_upscaler_3d_fp16.safetensors` ([LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)) in:
   ```text
   ComfyUI/models/latent_upscale_models/
   ```
4. Restart ComfyUI and load one of the 5 included workflows from `workflows/`. `temporal_checkpoint.py` auto-detects V3, V3-B, V2, V1, and stock checkpoints automatically from safetensors metadata.

---

## Model Credits & Licensing

These checkpoints are fine-tunes derived from **George0667** ([MiniMax_Temporal_Upscaler](https://huggingface.co/George0667/MiniMax_Temporal_Upscaler)) and inherit its **`CC BY-NC 4.0`** non-commercial license.

Model and architecture credits:
- **MiniMax** — [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) 3D video VAE, latent representation, and audio-video DiT.
- **George0667** — [MiniMax_Temporal_Upscaler](https://huggingface.co/George0667/MiniMax_Temporal_Upscaler) base temporal upscaler v2 weights (`CC BY-NC 4.0`).
- **LBH-123-AI** — [Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) and [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) 3D latent upscaler backbone (`MIT`).
- **Comfy-Org** — `Sol-H3-VAE` packaging and native MiniMax H3 loader support used during V3 perceptual training and verification.
- **OliviaRossi** — [Minimax-H3-Hybrid-DMAD-PDMD](https://huggingface.co/OliviaRossi/Minimax-H3-Hybrid-DMAD-PDMD) distilled checkpoint used for dual-DiT trajectory consistency supervision.
- **MATLOWAI** — [ComfyUI-MAINodes](https://github.com/matlowai/ComfyUI-MAINodes) De-RoPE temporal dilation concept and timeline hold-map logic.
- **Banodoco** Discord community for testing, prompts, and visual feedback.
