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

# MiniMax H3 Temporal Upscaler 4x (De-Smear / De-Rope) — V2

Fine-tuned **native single-pass `4x` temporal latent upscaler (`V2`)** for **MiniMax H3**, built for the [Minimax-H3-Temporal-Latent-Upscaler](https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler) ComfyUI node pack (`v2.1.0`).

MiniMax H3's 3D video VAE compresses video `4x` in time, which causes fast limbs, weapons, flips, and rapid camera moves to smear or rope into ghost trails. This model repairs those bursts **directly in latent space** (zero Pass-1 VAE decode, zero slow pixel-space roundtrip) while preserving static regions and keeping Pass-1 stereo audio lip-sync locked.

---

## What's New in V2 (Changes & Advantages Over V1)

**V2 (`minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors`)** is a direct drop-in upgrade over **V1** and the base **George0667 `v2`** checkpoint.

### Architectural Upgrade: `DeGhostTemporalBridge`
- Inserts a zero-initialized, multi-dilation residual temporal de-ghosting module (**`DeGhostTemporalBridge`**, 14 tensors) immediately after temporal feature resampling (`_resample_temporal`):
  - `GroupNorm -> Conv3d (1×1) -> parallel depthwise Conv3d (5×3×3, dilation=1 & dilation=2) -> Conv3d (1×1) fuse -> AdaGN modulation via out_emb -> residual Conv3d (1×1)`.
- Keeps V1's cadence-aware 17-frame H3 VAE phase embeddings (`in_phase_mlp` + `out_phase_mlp`) and single-pass `native_4x` scaling (`max_t_embed = 3.0`).

### Practical Advantages of V2 Over V1
- **Eliminates double-edge ghosting & trails on extreme motion:** Multi-dilation `(5×3×3)` receptive fields span adjacent and wider temporal neighbors right after resampling, clearing residual weapon/limb ghosting that V1 occasionally left behind on ultra-fast sword arcs, flips, and kicks.
- **Tighter `1x` static preservation & cleaner faces:** Better separation between moving foregrounds and static backgrounds with less torso/face softening than V1 or `2x -> 2x` cascading.
- **Sharper motion geometry (`ch16..23`) & lower DiT velocity divergence:** Expanded latents land closer to the H3 DiT manifold, allowing Pass 2 to converge cleanly in just **2 steps** (`distilled_2step` + `DMAD Re-Noise`) instead of 4–5 steps.
- **Cleaner 3-Pass HD (`768p` / `1088p` / up to `4x`) handoff:** Produces cleaner `384p`/`480p` de-smeared latents before decoupled **TaoMate-RefVSR** (`TaoMate-RefVSR-upsampler.safetensors`, up to `4.0x`) or **LBH 3D** spatial upscaling, preventing ghost trails from being amplified at `1376×768` or `1920×1088`.
- **100% backward-compatible drop-in:** Uses the same `ComfyUI/models/h3_temporal_models/` folder (`+0.4 MB` over V1). The `v2.1.0` node pack auto-detects `has_deghost` and selects V2 by default while remaining fully compatible with V1 and stock `h3_temporal_v2_bf16.safetensors`.

---

## Model Files & Safetensors Metadata

| File | Size | Tensors | Architecture Highlights | Safetensors `__metadata__` |
| --- | --- | --- | --- | --- |
| **`minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors`** *(Recommended)* | `659.0 MB` | `348` | Base + `t_embed` (`3.0`) + `in/out_phase_mlp` (8) + **`DeGhostTemporalBridge` (14)** | `{"native_4x": "1", "max_t_embed": "3.0", "model_version": "v2", "has_deghost": "1"}` |
| `minimax_h3_temporal_upscaler_4x_desmear_v1_bf16.safetensors` *(Legacy V1)* | `658.6 MB` | `334` | Base + `t_embed` (`3.0`) + `in/out_phase_mlp` (8) | `{"native_4x": "1", "max_t_embed": "3.0"}` |
| `h3_temporal_v2_bf16.safetensors` *(Upstream Base by George0667)* | `658.6 MB` | `326` | Base + `t_embed` (`2.0`) | `{"temporal": "true", "precision": "bf16", "arch": "h3"}` |

---

## How Temporal Upscaling Works

1. **Latent-space motion scoring:** Every 17-frame block is scored directly from the Pass-1 latent (no Pass-1 VAE decode). Calm blocks stay `1x`, moderate action expands `2x`, fast motion `3x`, and extreme bursts expand in a single native `4x` pass.
2. **Selective motion-window crop & 2-step repair:** `MiniMax H3 Crop Motion Window` slices out only the active motion burst (+1 untouched 17-frame anchor block on each side). Pass 2 runs just **2 steps** (`distilled_2step` + `DMAD Re-Noise`) and merges the repaired burst back into the full clip. Calm clips auto-skip Pass 2 in `0` steps.
3. **Optional Pass-3 Spatial Polish (`768p` / `1088p` / up to `4x`):** Decoupled **TaoMate-RefVSR** or **LBH 3D** spatial upscaling upgrades `672×384` / `832×480` to `1376×768` or `1920×1088` with automatic true HD I2V/FL2V keyframe & Multi-Ref re-encoding and calibrated 8 GB VRAM OOM protection (`auto_oom_guard`).
4. **Synchronized guide-latent dilation:** Optional `guide_latent` and `hold_map_override` inputs dilate any guide latent—plus multi-frame `MiniMaxH3AddGuide` and full-length `Ref2V` video guides—onto the exact same `hold_map` and `spatial_scale` as the generation.
5. **Exact real-time decode & audio lock:** `MiniMax H3 Temporal VAE Decode` unloads finished DiT weights first, decodes `Sol-H3-VAE` cleanly on 8 GB+ GPUs, recovers exact original 24 fps frames via `hold_map`, and muxes untouched Pass-1 stereo audio.

---

## Installation & Usage (ComfyUI)

1. **Install the companion node pack (`v2.1.0+`):**
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler.git
   ```
2. **Place the V2 checkpoint** in:
   ```text
   ComfyUI/models/h3_temporal_models/minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors
   ```
3. *(Recommended for 3-Pass `768p` / `1088p` / `4x`)* Place **`TaoMate-RefVSR-upsampler.safetensors`** and/or **`minimax_h3_latent_upscaler_3d_fp16.safetensors`** ([LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)) in:
   ```text
   ComfyUI/models/latent_upscale_models/
   ```
4. Restart ComfyUI and load one of the **5 included workflows** from the node pack's `workflows/` folder:
   - **`01_Temporal_Upscaler_Example.json`** — Minimal 2-pass educational showcase (ComfyUI Core v0.48+ only, inline notes).
   - **`02_MiniMax_H3_Unified_Production.json`** — Fast daily-driver 3-pass `768p` HD workflow (T2V / I2V / FL2V / Ref2V, `1-step` Pass 3, 8 GB OOM protection).
   - **`03_MiniMax_H3_Ultra_Quality.json`** — Maximum fidelity 3-pass hybrid workflow (`TaoMate-RefVSR-upsampler` + `taomate_2step`, true HD I2V/FL2V & Multi-Ref re-encoding, `1088p`/up to `4x` ready).
   - **`04_MiniMax_H3_Temporal_OpenRegenerate_IC.json`** — Native Pass-3 **Open-H3-Regenerate-2K-IC** + V2 temporal de-smear for maximum face, eye, and text fidelity (`10s+` & `1088p` safe).
   - **`05_MiniMax_H3_Experimental.json`** — Streamlined 52-node V2 workflow: single-stage 5-step `FlashGen` Pass 1 (`~1.8×` faster), `auto_adaptive_4x` 2-step de-smear, `TaoMate 1.6×`/`2.24×` (`768p`/`1088p`) `taomate_1step` Pass 3, lazy Pass-2/3 toggles, and one `★ YOUR LoRAs` box.

---

## Visual Comparisons

Full looping WebP/MP4 demos (with stereo audio) and high-resolution frame comparisons are available in the companion repository:
- [Minimax-H3-Temporal-Latent-Upscaler README & Demos](https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler)
- [Side-by-side MP4 comparison gallery (`demos/`)](https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler/tree/main/demos)

---

## Credits & Licensing

This checkpoint is a fine-tune derived from **George0667's** [MiniMax_Temporal_Upscaler](https://huggingface.co/George0667/MiniMax_Temporal_Upscaler) and inherits its **`CC BY-NC 4.0`** license (non-commercial use).

Full community acknowledgements:
- **MiniMax** — [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) audio-video DiT architecture and 3D VAE.
- **George0667** — [MiniMax_Temporal_Upscaler](https://huggingface.co/George0667/MiniMax_Temporal_Upscaler) base temporal v2 checkpoint (`CC BY-NC 4.0`).
- **LBH-123-AI** — [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) & [Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) 3D spatial latent upscaler backbone & weights (`MIT`).
- **TaoMate** — `TaoMate-RefVSR-upsampler` 512-ch spatial residual latent upscaler supporting up to `4x` spatial upscaling.
- **MATLOWAI** — [ComfyUI-MAINodes](https://github.com/matlowai/ComfyUI-MAINodes) (Motion Lab, De-RoPE concept, timeline & frame-hold recovery).
- **silveroxides (S1LV3RC01N)** — [ComfyUI-UtilsCollection](https://github.com/silveroxides/ComfyUI-UtilsCollection), `convert_to_quant` (`int8_convrot`), DMAD Re-Noise & Sigma-Phase Diffusion Cache concepts.
- **OliviaRossi** — [Minimax-H3-Hybrid-DMAD-PDMD](https://huggingface.co/OliviaRossi/Minimax-H3-Hybrid-DMAD-PDMD) hybrid distilled checkpoint.
- **CCP6** — [DopeRef](https://huggingface.co/CCP6/DopeRef) (`minimax_h3_hybrid_fl2va_ref2va_DopeRef_pruned_int8_convrot.safetensors`) hybrid FL2VA/Ref2VA checkpoint.
- **Comfy-Org** — Native MiniMax H3 core integration, `comfy_aimdo` Dynamic VRAM, `comfy-kitchen`, `BlockSparseAttention` (`Spark-Attn` / `Sol-Attn`), `MiniMaxH3ContextWindows`, and `Sol-H3-VAE`.
- **Kijai**, **DeepBeepMeep**, **city96** (`ComfyUI-GGUF`), **rgthree** (`rgthree-comfy`), **Mamad8**, **ncrzy**, **Saganaki22**, **duckyshell**, **Alex240z**, and **NVIDIA** (`RTX Video Super Resolution`).
- **NVIDIA / NVlabs (`Efficient-Large-Model`)** & **slmonker** — [Open-H3-Regenerate-2K-IC](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC) In-Context LoRA and ComfyUI conversion weights.
- **TK_999** and the **Banodoco** Discord community for testing, ideas, and feedback.
