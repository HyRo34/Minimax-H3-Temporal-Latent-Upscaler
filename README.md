# MiniMax H3 Temporal Upscaler (De-Smear / De-Rope) · v2.0

A standalone ComfyUI node pack and fine-tuned native **`4x` temporal latent upscaler (V2)** for **MiniMax H3**.

MiniMax H3's 3D video VAE compresses video `4x` in time, which causes fast limbs, weapons, flips, and camera whip-pans to smear or rope into ghost trails. This pack fixes that **directly in latent space**—no slow pixel-space roundtrip—while keeping static regions sharp and Pass-1 stereo audio lip-sync locked.

---

## Video & Visual Demos

Click any looping preview to inspect the full-resolution still, or download the MP4 with audio.

### 1. Fast 2D Anime Sword Slash & Somersault *(Adaptive `1x / 2x / 3x` + Spatial)*

[![Looping 2D anime katana slash comparison](demos/anime-courtyard-v21-preview.webp)](demos/anime-courtyard-v21.jpg)

[Watch / Download MP4 with audio](demos/anime-courtyard-v21.mp4?raw=1) · [Full-res still](demos/anime-courtyard-v21.jpg)

### 2. Live-Action Parkour Vault & Flip *(Source vs `1.0x` De-Smear vs `1.5x` Spatial)*

[![Looping live-action parkour comparison](demos/parkour-live-v21-preview.webp)](demos/parkour-live-v21.jpg)

[Watch / Download MP4 with audio](demos/parkour-live-v21.mp4?raw=1) · [Full-res still](demos/parkour-live-v21.jpg)

### 3. Native Single-Pass `4x` Anime Slash & Close-Up Weapon Draw

![Anime slash comparison](assets/example_anime_slash.jpg)

![Close-up sword draw comparison](assets/example_closeup_draw.jpg)

![Live-action spinning kick comparison](assets/example_live_action.jpg)

*(More side-by-side MP4 comparisons are available in [`demos/`](demos/README.md).)*

---

## How Temporal Upscaling Works (In Plain English)

1. **Detect fast motion in latent space:** Every 17-frame block is scored directly from the Pass-1 latent (zero VAE decode). Calm blocks stay `1x`, moderate motion gets `2x`, fast action gets `3x`, and extreme bursts (swords, flips, kicks) get native single-pass `4x`.
2. **Slow down only the fast bursts:** The fine-tuned **V2 Temporal Upscaler (`DeGhostTemporalBridge`)** expands just the high-motion blocks in ~3–5 seconds and stretches Pass-1 audio onto the same timeline so lip-sync stays locked.
3. **Crop & repair in 2 steps:** `MiniMax H3 Crop Motion Window` slices out only the active motion burst (+1 untouched 17-frame anchor block on each side). Pass 2 runs just **2 steps** on that burst and merges it cleanly back into the full clip. Calm clips skip Pass 2 automatically in `0` steps.
4. **Optional Pass-3 HD Spatial Polish (`768p` / `1080p`):** Decoupled `LBH 3D` `2x` spatial upscaling upgrades `672×384` to crisp `1344×768` (or `1920×1088` at `2.85x`) and automatically re-encodes I2V/FL2V `first_frame` / `last_frame` images at true target resolution (`+4 dB` facial & text fidelity).
5. **Exact real-time decode:** `MiniMax H3 Temporal VAE Decode` unloads the DiT first for fast VRAM-resident `Sol-H3-VAE` decoding, uses `hold_map` to recover your exact original 24 fps frames, and muxes the untouched Pass-1 stereo audio.

---

## Included Workflows (Pick One)

All three workflows live in [`workflows/`](workflows/):

| Workflow | Best For | Dependencies | Speed (3s `768p`, RTX 4060 8 GB) |
| --- | --- | --- | --- |
| **`01_Temporal_Upscaler_Example.json`** | Learning how every temporal node works (2-pass `384p` de-smear with inline notes) | **ComfyUI Core v0.48+ only** | `~90–105s` |
| **`02_MiniMax_H3_Unified_Production.json`** | Daily-driver **T2V / I2V / FL2V / Ref2V** 3-pass `768p` HD with full 8 GB OOM protection (`1-step` Pass 3) | Core + `ComfyUI-GGUF` + `rgthree` *(optional RTX VSR)* | `~145–170s` |
| **`03_MiniMax_H3_Ultra_Quality.json`** | Maximum photoreal & anime fidelity (`2-step` Pass 3 `[0.65, 0.32, 0.0]`, true full-res I2V/FL2V anchors, `720p` Multi-Ref, `1080p` ready) | Core + `ComfyUI-GGUF` + `rgthree` *(optional RTX VSR)* | `~185–240s` |
| **`04_MiniMax_H3_Temporal_OpenRegenerate_IC.json`** | **OpenRegenerate-IC + Temporal De-Smear** — locks faces, eyes, lip-sync & fine text (`+0.8 to +1.5 dB` over Pass-3 Ultra) using **native ComfyUI Pass-3 nodes** (`10s+` & `1080p` safe) | Core + `ComfyUI-GGUF` + `rgthree` + Open-H3-Regenerate-2K-IC LoRA | `~195–235s` (`~62s` Pass 3 IC) |

### Key Pipeline Features (v2.0)

- **V2 Native `4x` Checkpoint (`DeGhostTemporalBridge`)**: Single-pass `4x` temporal expansion with multi-dilation de-ghosting, cleaner `1x` static preservation, and less face/torso melting than V1 or `2x2` cascading.
- **Optimized Native-First OpenRegenerate-IC Upscaling**: Combines native `LatentUpscaleModelLoader`, `MiniMaxH3LatentUpscaleWithModel`, `LoraLoaderBypassModelOnly` (`0.70` natural film strength, `0s` UNET reload + bit-identical in-place `addmm_` bypass patch cutting `3+ GB` VRAM churn and `-10%` step time), `ManualSigmas` (`0.72, 0.36, 0.0` natural tone, zero over-baking/halos, `+1.4–1.5 dB` fidelity), `KSamplerSelect (euler)`, and `SamplerCustomAdvanced` with `MiniMax H3 OpenRegenerate-IC Prep` (preserves 100% of Pass-2 temporal de-smearing, continuous-ODE `fast_final_step` IC-ref drop cutting final step by `-39%`, auto `text_and_audio` Spark-Attn `8%`, and `ov_t = 2` time-synced `MiniMaxH3ContextWindows` — verified on `10s` `768p` and `5s` `1080p` on 8 GB VRAM).
- **Camera-Shake-Aware Adaptive Motion Detector**: Subtracts only the static H3 VAE noise floor (`min(q50, 0.38)`), proportionally attributes cross-seam spikes, and blends localized `q995` bursts so fast slashes/impacts during camera shake reliably hit `4x` while calm trailing blocks stay `1x`.
- **1st-Order Forecasting Diffusion Cache (`balanced`)**: Skips all 50 DiT blocks in CPU RAM (`0 GB` VRAM, `0` graph breaks) on safe middle steps (`9/12` NFEs on `beta 12`, `-24%` Pass-1 time) using damped 1st-order flow-time residual extrapolation and a `3×3` spatial-patch max-L1 guard so fast limbs and weapons stay crisp.
- **True Full-Res I2V / FL2V Keyframe Anchoring**: Wire your full-res `first_frame` / `last_frame` + `vae` into Pass 3's `MiniMax H3 Temporal Upscaler` (or `MiniMax H3 OpenRegenerate-IC Prep`) to anchor `768p`/`1080p` directly to your crisp source photo (`+3.9 to +4.5 dB` PSNR across the entire clip).
- **Synchronized Latent Guide Dilation**: Pass any guide video/AV latent into `guide_latent` (or share a `hold_map_override` across branches) to dilate it on the **exact same `hold_map` and `spatial_scale`** as your generation. Multi-frame `MiniMaxH3AddGuide` clips and full-length `Ref2V` video guides are also dilated automatically, and `MiniMaxH3CropMotionWindow` crops `guide_latent` onto the exact same motion window.
- **Automatic 8 GB VRAM OOM Guard (`5s–10s` & `1080p` safe)**: Leverages ComfyUI v0.48's chunked `h3_sparse_attention` + chunked SwiGLU MLP to run up to **`78K` tokens** (`74K` with Bypass LoRA; verified across T2V, FL2V 2× `768p` keyframes, 3× `720p` Ref2V, and OpenRegen-IC) single-pass with zero WDDM thrashing, engaging minimal-overlap **`68K–72K` `MiniMaxH3ContextWindows`** (auto-scaling down for heavy `r64` LoRAs) and area-scaled chunked `Sol-H3-VAE` decoding (`768p`/`1080p`/`2K`) when clips exceed GPU budget.

---

## Installation

1. **Install the node pack** into `ComfyUI/custom_nodes/`:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler.git
   ```
2. **Download the V2 temporal upscaler** from [BobMcoy/MinimaxH3_Temporal_Upscaler4x](https://huggingface.co/BobMcoy/MinimaxH3_Temporal_Upscaler4x) and save it to:
   ```text
   ComfyUI/models/h3_temporal_models/minimax_h3_temporal_upscaler_4x_desmear_v2_bf16.safetensors
   ```
3. *(Recommended for `768p`/`1080p` spatial upscaling)* Place the **LBH 3D Spatial Upscaler** (`minimax_h3_latent_upscaler_3d_fp16.safetensors`) from [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) in:
   ```text
   ComfyUI/models/latent_upscale_models/
   ```
4. *(Recommended fast VAE)* Place `minimax_h3_sol_vae_int8_convrot.safetensors` (`Sol-H3-VAE`, native in ComfyUI v0.48+) in `ComfyUI/models/vae/` — or switch `VAELoader` to `minimax_h3_video_vae_fp8mix.safetensors`.
5. *(For workflow `04` OpenRegenerate-IC)* Place `minimax_h3_open_regenerate_2k_ic_lora_avg_rank_21_bf16.safetensors` (converted from [Efficient-Large-Model/Open-H3-Regenerate-2K-IC](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC)) in `ComfyUI/models/loras/minimax_h3/`.
6. Restart ComfyUI and load one of the four workflows from `workflows/`.

---

## Quick Tuning Guide

- **Fast Draft Mode:** Set Pass-3 `spatial_scale = 1.0` (skips Pass 3 in `0` steps), or switch Pass 1 to `dmad_6step` + `MiniMax H3 DMAD Re-Noise Sampler` (`~47s` Pass 1).
- **Max-Quality `0.4 MP` Pass 1 (`832×480`):** Raise Pass-1 `megapixels` to `0.40` (`832×480`) and set Pass-3 `spatial_scale = 1.60` (`1344×768`) for cleaner faces, hands, and backgrounds at `+~35s` Pass-1 cost.
- **1080p (`1920×1088`):** Set Pass-3 `spatial_scale = 2.85` in `03_MiniMax_H3_Ultra_Quality.json` (`auto_oom_guard` handles 8 GB VRAM automatically).
- **Fast Camera Pans:** Switch Pass-2 `motion_mode` from `auto_adaptive_4x` to `full_4x` or `auto_4x`.
- **Latent Guides / Control / Character Swap:** Connect your guide latent to `MiniMax H3 Temporal Upscaler` → `guide_latent` (and wire `dilated_guide` into `MiniMax H3 Crop Motion Window` → `guide_latent` if cropping Pass 2). Multi-frame `MiniMaxH3AddGuide` clips inside `conditioning` are automatically dilated and cropped to match.
- **LoRAs on INT8 / ConvRot models:** Load LoRAs through `MiniMax H3 Multi-Bypass LoRA Stack` (`F32→BF16` auto-cast + true per-pass VRAM load/evict) instead of standard `LoraLoaderModelOnly` to avoid INT8 dequantization overhead. Setting style LoRAs to `pass1_and_pass2` keeps Pass 3 fastest (especially with OpenRegen-IC).
- **Optional WAS-NS `LiteCa` (`20–50`-step Pass 1):** If you install `was-node-suite-comfyui` (`3.19.0+`) for high-step non-distilled Pass 1, wire `LiteCa Feature Cache` (`cache_device = system memory` on 8 GB VRAM) **only into the Pass-1 branch** and set `block_cache = off` on `MiniMax H3 Fast Patch`.

---

## Node Reference (`MiniMax H3/Temporal Upscaler`)

| Node | What It Does |
| --- | --- |
| **`MiniMax H3 Fast Patch (Shared Pass 1 & 2)`** | Single shared `MODEL` wire for Pass 1, 2, and 3 (0s reload), Chunked SwiGLU MLP, Comfy Kitchen + Spark/Sol/SLA attention, Bypass LoRA + Pass-2 gating, `3×3` spatial-patch Diffusion Cache, and 8 GB Auto-OOM Guard. |
| **`MiniMax H3 Multi-Bypass LoRA Stack`** | Stacks up to 4 Bypass LoRAs in one node with **independent per-LoRA pass dropdowns** (`all_passes`, `pass1_only`, `pass1_and_pass2`, `pass2_only`, `pass3_only`, `pass2_and_pass3`), chainable with native `LoraLoaderBypassModelOnly` without overwriting, using chunked in-place `addmm_` (`0s` reload on INT8 ConvRot, clean VRAM eject). |
| **`MiniMax H3 Temporal Upscaler (De-Smear)`** | Latent motion detector (`1x/2x/3x/4x`), native V2 temporal + optional `1.25x–3.0x` spatial upscaler, full-res I2V/FL2V keyframe re-anchoring, norm-preserving `latent_sharpen`, and synced `guide_latent` / `hold_map_override` dilation. |
| **`MiniMax H3 OpenRegenerate-IC Prep`** | Minimal native-workflow bridge: injects the clean Pass-2 de-smeared latent into `minimax_refs` for OpenRegenerate-IC (zero VAE/Qwen roundtrip), locks Pass-1 stereo audio (`noise_mask=0`), and optionally re-anchors full-res I2V/FL2V keyframes at target resolution. |
| **`MiniMax H3 Crop Motion Window`** | Crops localized `1.0x` motion bursts (+17f anchor handles) and slices conditioning + optional `guide_latent` onto the exact same window. |
| **`MiniMax H3 Pass-2 Schedule (Auto-Skip)`** | Schedules for Pass 1 (`beta`, `dmad_6step/5step/4step`), Pass 2 (`distilled_2step`, `distilled_1step_desmear`), and Pass 3 (`distilled_2step_polish`, `distilled_1step_polish`), auto-skipping calm/unmasked clips in `0` steps. |
| **`MiniMax H3 DMAD Re-Noise Sampler`** | Stochastic `x0` re-noise sampler matching DMAD/DMD2 training (used in Pass 2 de-smear and fast draft Pass 1). |
| **`MiniMax H3 Merge Motion Window`** | Stitches repaired Pass-2 burst tokens back into the full latent while preserving untouched frames and Pass-1 audio verbatim. |
| **`MiniMax H3 Temporal VAE Decode`** | Unloads DiT models first, decodes `Sol-H3-VAE` single-pass up to `65t` (auto-chunked on `10s+`), applies optional gentle `post_sharpen`, and recovers exact 24 fps frames on `hold_map`. |

---

## Credits & Licensing

This project builds on work from the MiniMax H3 and Banodoco open-source community:

- **MiniMax** — [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) audio-video DiT architecture and 3D VAE.
- **George0667** — [MiniMax_Temporal_Upscaler](https://huggingface.co/George0667/MiniMax_Temporal_Upscaler) base temporal v2 checkpoint (`CC BY-NC 4.0`) that V1 and V2 fine-tunes build upon.
- **LBH-123-AI** — [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) & [Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) 3D spatial latent upscaler architecture & weights ([MIT license](LICENSES/LBH-MIT.txt)).
- **MATLOWAI** — [ComfyUI-MAINodes](https://github.com/matlowai/ComfyUI-MAINodes) (Motion Lab, De-RoPE concept, timeline & frame-hold recovery).
- **silveroxides (S1LV3RC01N)** — [ComfyUI-UtilsCollection](https://github.com/silveroxides/ComfyUI-UtilsCollection), `convert_to_quant` (`int8_convrot`), DMAD Re-Noise & Sigma-Phase Diffusion Cache concepts.
- **OliviaRossi** — [Minimax-H3-Hybrid-DMAD-PDMD](https://huggingface.co/OliviaRossi/Minimax-H3-Hybrid-DMAD-PDMD) hybrid distilled checkpoint used in the default workflows.
- **Comfy-Org** — Native MiniMax H3 core integration, `comfy_aimdo` Dynamic VRAM, `comfy-kitchen`, `BlockSparseAttention` (`Spark-Attn` / `Sol-Attn`), `MiniMaxH3ContextWindows`, and `Sol-H3-VAE` packaging.
- **Kijai**, **DeepBeepMeep**, **city96** (`ComfyUI-GGUF`), **rgthree** (`rgthree-comfy`), **Mamad8**, **ncrzy**, **Saganaki22**, **duckyshell**, **Alex240z**, and **NVIDIA** (`RTX Video Super Resolution`) for ecosystem nodes, VAEs, quantizations, and benchmarks.
- **NVIDIA / NVlabs (`Efficient-Large-Model`)** & **slmonker** — [Open-H3-Regenerate-2K-IC](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC) In-Context LoRA and ComfyUI conversion weights.
- **TK_999** and the **Banodoco** Discord community for testing, ideas, and feedback.

The adapted LBH backbone code is covered by the [LBH MIT License](LICENSES/LBH-MIT.txt). Third-party model weights are distributed by their respective authors under their own licenses.
