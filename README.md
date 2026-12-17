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

1. **Detect fast motion in latent space:** Every 17-frame block is scored directly from the Pass-1 latent (zero VAE decode). Hard scene cuts are filtered out automatically; calm blocks stay `1x`, moderate motion gets `2x`, fast action gets `3x`, and extreme bursts (swords, flips, kicks) get native single-pass `4x`.
2. **Slow down only the fast bursts:** The fine-tuned **V2 Temporal Upscaler (`DeGhostTemporalBridge`)** expands just the high-motion blocks in ~3–5 seconds and stretches Pass-1 audio onto the same timeline so lip-sync stays locked.
3. **Crop & repair in 2 steps:** `MiniMax H3 Crop Motion Window` slices out only the active motion burst (+1 untouched 17-frame anchor block on each side). Pass 2 runs just **2 steps** on that burst and merges it cleanly back into the full clip. Calm clips skip Pass 2 automatically in `0` steps.
4. **Optional Pass-3 HD Spatial Polish (`768p` / `1080p` / up to `4x`):** Decoupled **TaoMate-RefVSR** or **LBH 3D** spatial upscaling upgrades `672×384` to crisp `1344×768` (`2.0x`), `1920×1088` (`2.85x`), or up to **`4.0x`**, while automatically re-encoding I2V/FL2V keyframes **and** Ref2V character references at true HD resolution (`+4 dB` facial, armor & text fidelity).
5. **Exact real-time decode:** `MiniMax H3 Temporal VAE Decode` unloads the DiT first for fast VRAM-resident `Sol-H3-VAE` decoding, uses `hold_map` to recover your exact original 24 fps frames, and muxes the untouched Pass-1 stereo audio.

---

## Included Workflows (Pick One)

All five workflows live in [`workflows/`](workflows/) with spacious, color-coded layouts and shared Pass 1/2/3 Bypass LoRA stacks:

| Workflow | Best For | Dependencies | Speed (3s `768p`, RTX 4060 8 GB) |
| --- | --- | --- | --- |
| **`01_Temporal_Upscaler_Example.json`** | Learning how every temporal node works (2-pass `384p` de-smear with inline notes) | **ComfyUI Core v0.48+ only** | `~90–105s` |
| **`02_MiniMax_H3_Unified_Production.json`** | Daily-driver **T2V / I2V / FL2V / Ref2V** 3-pass `768p` HD with full 8 GB OOM protection (`1-step` Pass 3) | Core + `ComfyUI-GGUF` + `rgthree` *(optional RTX VSR)* | `~145–170s` |
| **`03_MiniMax_H3_Ultra_Quality.json`** | **Recommended max-quality workflow** — `TaoMate-RefVSR-upsampler` + `taomate_2step` (`[0.50, 0.3243, 0.0]`), Pass-1 dense quality guard, true HD I2V/FL2V & Multi-Ref re-encoding, `0` sharpening halos, `1080p`/up to `4x` ready | Core + `ComfyUI-GGUF` + `rgthree` + TaoMate or LBH upsampler | `~145–210s` |
| **`04_MiniMax_H3_Temporal_OpenRegenerate_IC.json`** | **OpenRegenerate-IC + Temporal De-Smear** — locks faces, eyes, lip-sync & fine text (`+0.8 to +1.5 dB` over Pass-3 Ultra) using **native ComfyUI Pass-3 nodes** (`10s+` & `1080p` safe) | Core + `ComfyUI-GGUF` + `rgthree` + Open-H3-Regenerate-2K-IC LoRA | `~195–235s` (`~62s` Pass 3 IC) |
| **`05_MiniMax_H3_Kling45_Dynamics.json`** | **Cinematic Dynamics & Composition Hero (`480p` + 1-Click HD)** — `Qwen3-VL-32B Q4_K_M` + **Two-Phase Pass 1** (undistilled `DopeRef` layout `sigma > 0.85` → `DMAD+PDMD` finish `<= 0.85`, `0s` reload) + optional Early SLG/APG + Pass-2 De-Smear + lazy-skipped `1.60x` `768p` HD toggle | Core + `ComfyUI-GGUF` (`Q4_K_M`) + `rgthree` + `DopeRef` + DMAD/PDMD LoRAs | **`~140–157s` (`480p` Hero)** / `~310–333s` (`768p` HD) |

### Key Pipeline Features

- **V2 Native `4x` Checkpoint (`DeGhostTemporalBridge`)**: Single-pass `4x` temporal expansion with multi-dilation de-ghosting, cleaner `1x` static preservation, and less face/torso melting than V1 or `2x2` cascading.
- **Two-Phase Pass-1 Dynamics (`sigma > 0.85` Undistilled Layout → `sigma <= 0.85` Distilled Finish, `0s` Reload)**: `MiniMax H3 Multi-Bypass LoRA Stack` supports per-step sigma-band scopes (`pass1_layout_only`, `pass1_finish_only`, `after_pass1_layout`) so undistilled `DopeRef` forms bold, non-mode-collapsed camera movement, lighting contrast, and blocking during the first 3 high-sigma steps, then automatically engages `DMAD + PDMD` Bypass LoRAs below `split_sigma = 0.85` to finish in just **8–10 steps** (faster and dramatically more cinematic than 12-step fully-distilled runs).
- **Lightweight Early-Step Layout Guidance (`MiniMax H3 Layout Guidance`)**: Optional video-only `slg_h3` (MiniMax H3 Skip-Layer Guidance on middle DiT blocks `16-20`, zero negative prompt) or `early_apg_cfg` (APG-projected video-only CFG) restricted strictly to Pass-1 high-sigma layout steps (`+2 NFEs` total; audio, late Pass 1, Pass 2, and Pass 3 stay untouched at `1 NFE/step`).
- **Native TaoMate-RefVSR Spatial Upsampler + `taomate_2step` (Up to `4.0x` Spatial)**: Auto-detects `TaoMate-RefVSR-upsampler.safetensors` (with its 512-ch depthwise spatial residual block and area-aware halo tiling for 8 GB VRAM) inside both `MiniMax H3 Temporal Upscaler` (up to **`4.0x`**) and `MiniMax H3 Spatial Upsampler Loader (TaoMate / LBH)` (for native `MiniMaxH3LatentUpscaleWithModel`). Pairing `TaoMate-RefVSR-upsampler` + `taomate_2step` (`[0.50, 0.3243, 0.0]`) beats LBH 3D on both sharpness and Pass-2 adherence with zero extra LoRA overhead—and adding `open_regenerate_2k_refiner_rank_16_bf16` (`0.65–0.70`, `pass3_only`) adds crisp micro-detail with zero over-baking.
- **Pass-1 Dense Quality Guard (`MiniMax H3 Fast Patch`)**: Automatically keeps Pass 1 **100% dense up to `24K` tokens** (covering `5s–10s` clips at `672×384`) so long clips never suffer aggressive sparse-attention softening during base structure and lighting formation. Above `24K` tokens, the first 25% of Pass-1 steps stay dense and Spark-Attn runs at `>=20%`.
- **True HD I2V / FL2V Keyframes & Multi-Ref Re-Encoding**: Wire your full-res `first_frame` / `last_frame` / `ref_image_3` + `vae` into Pass 3 (`MiniMax H3 Temporal Upscaler` or `MiniMax H3 OpenRegenerate-IC Prep`) to automatically re-encode I2V/FL2V keyframes at target resolution (`+4 dB`) and upgrade `384p` Ref2V character references to `~1.05 MP` HD (`1344×768` equivalent) before Pass 3 sampling.
- **Per-Pass Multi-Bypass LoRA Stack + Audio Protection**: Stack up to 4 Bypass LoRAs with independent per-slot pass scopes (`all_passes`, `pass1_only`, `pass1_and_pass2`, `pass2_only`, `pass3_only`, `pass2_and_pass3`), automatic `F32→BF16` casting, per-pass VRAM load/evict, in-place `addmm_` (saving `3+ GB` VRAM churn), and `exclude_audio = True` by default so visual/style LoRAs never corrupt Pass-1 stereo audio.
- **Native-First OpenRegenerate-IC Upscaling (`04`)**: Combines native `MiniMaxH3LatentUpscaleWithModel`, `LoraLoaderBypassModelOnly` (`0.70`), `ManualSigmas` (`0.72, 0.36, 0.0`), and `MiniMax H3 OpenRegenerate-IC Prep` with continuous-ODE `fast_final_step` IC-ref drop (`-39%` final step), auto `text_and_audio` Spark-Attn, and `ov_t = 2` time-synced `MiniMaxH3ContextWindows`.
- **Camera-Shake & Hard-Cut Aware Adaptive Motion Detector**: Filters out hard scene cuts (`q25/q50` global jump check), subtracts only the static H3 VAE noise floor (`min(q50, 0.38)`), proportionally attributes cross-seam spikes, and caps total expansion cleanly on `auto_adaptive_4x_bursts` for fast `10s` clips.
- **1st-Order Forecasting Diffusion Cache (`balanced`)**: Optional Pass-1 cache that skips safe middle steps (`9/12` NFEs on `beta 12`, `-24%` Pass-1 time) in CPU RAM (`0 GB` VRAM, `0` graph breaks) with damped residual extrapolation and a `3×3` spatial-patch max-L1 guard.
- **Synchronized Latent Guide Dilation**: Pass any guide video/AV latent into `guide_latent` (or share a `hold_map_override` across branches) to dilate it on the **exact same `hold_map` and `spatial_scale`** as your generation. Multi-frame `MiniMaxH3AddGuide` clips and full-length `Ref2V` video guides are also dilated automatically, and `MiniMaxH3CropMotionWindow` crops `guide_latent` onto the exact same motion window.
- **Automatic 8 GB VRAM OOM Guard (`5s–10s` & `1080p` safe)**: Leverages ComfyUI v0.48's chunked `h3_sparse_attention` + chunked SwiGLU MLP to run up to **`78K` tokens** (`74K` with Bypass LoRA) single-pass, unloads finished auxiliary models (`MiniMaxH3LatentUpscaler`, `MiniMaxH3AudioVAE`) before Pass-3 windows, scales window budgets for active LoRAs and `20%` Spark-Attn, and runs area-scaled chunked `Sol-H3-VAE` decoding (`768p`/`1080p`/`2K`) without WDDM thrashing.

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
3. *(Recommended for `768p`–`4x` spatial upscaling)* Place **TaoMate-RefVSR-upsampler** (`TaoMate-RefVSR-upsampler.safetensors`, default in workflow `03`, supports up to `4.0x`) and/or the **LBH 3D Spatial Upscaler** (`minimax_h3_latent_upscaler_3d_fp16.safetensors`, from [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)) in:
   ```text
   ComfyUI/models/latent_upscale_models/
   ```
4. *(Recommended fast VAE)* Place `minimax_h3_sol_vae_int8_convrot.safetensors` (`Sol-H3-VAE`, native in ComfyUI v0.48+) in `ComfyUI/models/vae/` — or switch `VAELoader` to `minimax_h3_video_vae_fp8mix.safetensors`.
5. *(Optional Pass-3 Refiner LoRAs)* Place in `ComfyUI/models/loras/minimax_h3/`:
   - `minimax_h3_open_regenerate_2k_refiner_rank_16_bf16.safetensors` — optional crisp micro-detail boost for workflow `03` (`0.65–0.70`, `pass3_only` + `taomate_2step`).
   - `minimax_h3_open_regenerate_2k_ic_lora_avg_rank_21_bf16.safetensors` (converted from [Efficient-Large-Model/Open-H3-Regenerate-2K-IC](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC)) — for workflow `04`.
6. Restart ComfyUI and load one of the four workflows from `workflows/`.

---

## Quick Tuning Guide

- **Best Daily Quality (`03_MiniMax_H3_Ultra_Quality.json`):** Use `TaoMate-RefVSR-upsampler.safetensors` at **`2.0x`** (`1344×768`) + `taomate_2step` (`[0.50, 0.3243, 0.0]`) + `latent_sharpen = 0.0`, optionally adding `open_regenerate_2k_refiner_rank_16_bf16` (`0.65`, `pass3_only`). Avoid running `TaoMate-RefVSR-1550-raw-PCA-r16` without `<Video 1>` Ref2VA—it darkens and flattens non-Ref2VA passes.
- **Ref2V Tip:** Always **bypass unused `LoadImage` slots** (e.g. `Image 3` if you only have 2 reference images)—an active placeholder image still gets encoded into Qwen3-VL and `minimax_refs`. Active refs wired to Pass 3 (`first_frame` / `last_frame` / `ref_image_3`) are automatically re-encoded at HD.
- **Style / Anime LoRAs:** Keep anime or aesthetic LoRAs on **`all_passes (Pass 1 + 2 + 3)`** so Pass 3 preserves linework and shading, and leave `exclude_audio = True` on `MiniMax H3 Multi-Bypass LoRA Stack` so audio stays clean.
- **Fast Draft Mode:** Set Pass-3 `spatial_scale = 1.0` (skips Pass 3 in `0` steps), or switch Pass 1 to `dmad_6step` + `MiniMax H3 DMAD Re-Noise Sampler` (`~47s` Pass 1).
- **`1080p` & Up to `4x` Spatial:** Set Pass-3 `spatial_scale = 2.85` (`1920×1088` from `384p`) or up to **`4.0`** with `TaoMate-RefVSR-upsampler.safetensors`. For best `1080p` sharpness, keep `taomate_2step` (2 steps) rather than `distilled_1step_polish` (`auto_oom_guard` manages 8 GB VRAM windows automatically).
- **Fast Camera Pans:** Switch Pass-2 `motion_mode` from `auto_adaptive_4x` to `full_4x` or `auto_4x`.
- **Latent Guides / Control / Character Swap:** Connect your guide latent to `MiniMax H3 Temporal Upscaler` → `guide_latent` (and wire `dilated_guide` into `MiniMax H3 Crop Motion Window` → `guide_latent` if cropping Pass 2). Multi-frame `MiniMaxH3AddGuide` clips inside `conditioning` are automatically dilated and cropped to match.
- **Optional WAS-NS `LiteCa` (`20–50`-step Pass 1):** If you install `was-node-suite-comfyui` (`3.19.0+`) for high-step non-distilled Pass 1, wire `LiteCa Feature Cache` (`cache_device = system memory` on 8 GB VRAM) **only into the Pass-1 branch** and set `block_cache = off` on `MiniMax H3 Fast Patch`.

---

## Node Reference (`MiniMax H3/Temporal Upscaler`)

| Node | What It Does |
| --- | --- |
| **`MiniMax H3 Fast Patch (Shared Pass 1 & 2)`** | Single shared `MODEL` wire for Pass 1, 2, and 3 (0s reload), Pass-1 dense quality guard (`<=24K` tokens dense, `20%` Spark default), Chunked SwiGLU MLP, Comfy Kitchen + Spark/Sol/SLA attention, `3×3` spatial-patch Diffusion Cache, and 8 GB Auto-OOM Guard. |
| **`MiniMax H3 Multi-Bypass LoRA Stack`** | Stacks up to 4 Bypass LoRAs in one node with **independent per-LoRA pass & sigma-band scopes** (`all_passes`, `pass1_only`, `pass1_and_pass2`, `pass2_only`, `pass3_only`, `pass2_and_pass3`, `pass1_layout_only`, `pass1_finish_only`, `after_pass1_layout` + `split_sigma`), `exclude_audio` toggle (default `True`), `F32→BF16` per-pass VRAM load/evict, and chunked in-place `addmm_` (`0s` reload on INT8 ConvRot). |
| **`MiniMax H3 Layout Guidance (Early SLG / APG-CFG)`** | Pass-1-only high-sigma composition & dynamics guidance (`slg_h3` middle-block skip or `early_apg_cfg` video-only APG projection with variance rescaling). Costs only `+2` NFEs during Pass-1 layout while keeping audio, Pass 2, and Pass 3 untouched. |
| **`MiniMax H3 Temporal Upscaler (De-Smear)`** | Latent motion detector (`1x/2x/3x/4x` + hard-cut filter), native V2 temporal + optional **`1.05x–4.0x`** spatial upscaler (TaoMate-RefVSR or LBH 3D), full-res I2V/FL2V keyframe & HD Ref2V re-encoding (`first_frame` / `last_frame` / `ref_image_3`), norm-preserving `latent_sharpen`, and synced `guide_latent` / `hold_map_override` dilation. |
| **`MiniMax H3 Spatial Upsampler Loader (TaoMate / LBH)`** | Loads `TaoMate-RefVSR-upsampler.safetensors` (with its 512-ch spatial residual block) or standard LBH 3D checkpoints as a native `LATENT_UPSCALE_MODEL` compatible with `MiniMaxH3LatentUpscaleWithModel`. |
| **`MiniMax H3 OpenRegenerate-IC Prep`** | Minimal native-workflow bridge: injects the clean Pass-2 de-smeared latent into `minimax_refs` for OpenRegenerate-IC (zero VAE/Qwen roundtrip), locks Pass-1 stereo audio (`noise_mask=0`), and re-anchors full-res I2V/FL2V keyframes or HD Ref2V refs at target resolution. |
| **`MiniMax H3 Crop Motion Window`** | Crops localized `1.0x` motion bursts (+17f anchor handles) and slices conditioning + optional `guide_latent` onto the exact same window. |
| **`MiniMax H3 Pass-2 Schedule (Auto-Skip)`** | Schedules for Pass 1 (`two_phase_10step`, `two_phase_8step`, `pika_flex_6step`, `beta`, `dmad_6step/5step/4step`), Pass 2 (`distilled_2step`, `distilled_1step_desmear`), and Pass 3 (`taomate_2step`, `distilled_2step_polish`, `distilled_1step_polish`, `openregen_ic_2step`, `openregen_ic_up3`), auto-skipping calm/unmasked clips in `0` steps. |
| **`MiniMax H3 DMAD Re-Noise Sampler`** | Stochastic `x0` re-noise sampler matching DMAD/DMD2 training (plus optional `renoise_min_sigma` for hybrid stochastic-layout → deterministic-Euler sampling). |
| **`MiniMax H3 Merge Motion Window`** | Stitches repaired Pass-2 burst tokens back into the full latent while preserving untouched frames and Pass-1 audio verbatim. |
| **`MiniMax H3 Temporal VAE Decode`** | Unloads DiT models first, decodes `Sol-H3-VAE` single-pass up to `65t` (auto-chunked on `10s+`), applies optional gentle `post_sharpen`, and recovers exact 24 fps frames on `hold_map`. |

---

## Credits & Licensing

This project builds on work from the MiniMax H3 and Banodoco open-source community:

- **MiniMax** — [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) audio-video DiT architecture and 3D VAE.
- **George0667** — [MiniMax_Temporal_Upscaler](https://huggingface.co/George0667/MiniMax_Temporal_Upscaler) base temporal v2 checkpoint (`CC BY-NC 4.0`) that V1 and V2 fine-tunes build upon.
- **LBH-123-AI** — [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) & [Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) 3D spatial latent upscaler architecture & weights ([MIT license](LICENSES/LBH-MIT.txt)).
- **TaoMate** — `TaoMate-RefVSR-upsampler` 512-ch spatial residual latent upscaler supporting up to `4x` spatial upscaling.
- **MATLOWAI** — [ComfyUI-MAINodes](https://github.com/matlowai/ComfyUI-MAINodes) (Motion Lab, De-RoPE concept, timeline & frame-hold recovery).
- **silveroxides (S1LV3RC01N)** — [ComfyUI-UtilsCollection](https://github.com/silveroxides/ComfyUI-UtilsCollection), `convert_to_quant` (`int8_convrot`), DMAD Re-Noise & Sigma-Phase Diffusion Cache concepts.
- **OliviaRossi** — [Minimax-H3-Hybrid-DMAD-PDMD](https://huggingface.co/OliviaRossi/Minimax-H3-Hybrid-DMAD-PDMD) hybrid distilled checkpoint used in the default workflows.
- **Comfy-Org** — Native MiniMax H3 core integration, `comfy_aimdo` Dynamic VRAM, `comfy-kitchen`, `BlockSparseAttention` (`Spark-Attn` / `Sol-Attn`), `MiniMaxH3ContextWindows`, and `Sol-H3-VAE` packaging.
- **Kijai**, **DeepBeepMeep**, **city96** (`ComfyUI-GGUF`), **rgthree** (`rgthree-comfy`), **Mamad8**, **ncrzy**, **Saganaki22**, **duckyshell**, **Alex240z**, and **NVIDIA** (`RTX Video Super Resolution`) for ecosystem nodes, VAEs, quantizations, and benchmarks.
- **NVIDIA / NVlabs (`Efficient-Large-Model`)** & **slmonker** — [Open-H3-Regenerate-2K-IC](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC) In-Context LoRA and ComfyUI conversion weights.
- **TK_999** and the **Banodoco** Discord community for testing, ideas, and feedback.

The adapted LBH backbone code is covered by the [LBH MIT License](LICENSES/LBH-MIT.txt). Third-party model weights are distributed by their respective authors under their own licenses.
