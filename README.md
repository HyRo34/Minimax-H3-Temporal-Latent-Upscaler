# MiniMax H3 Temporal Upscaler (De-Smear / De-Rope) · v3.0

A standalone ComfyUI node pack and fine-tuned native **`4x` temporal latent upscaler (V3)** for **MiniMax H3**.

MiniMax H3 compresses video `4x` in time inside its 3D VAE, causing fast limbs, spinning weapons, skateboards, flips, and camera pans to smear or rope into ghost trails. This node pack repairs fast motion **directly in latent space** while keeping static backgrounds sharp, preserving arbitrary aspect ratios (`16:9`, `9:16`, `1:1`), and keeping Pass-1 stereo audio lip-sync locked.

---

## V3 Showcase (Before vs After)

Click any looping preview to inspect the full-resolution comparison still, or download the side-by-side MP4 with stereo audio.

### 1. Live-Action Skateboard Kickflip (`16:9` · `4x` De-Smear + `1344x768` HD)

[![Looping skateboard kickflip comparison showing Pass 1 smear vs V3 4x De-Smear](demos/v3_demo_kickflip_preview.webp)](assets/v3_demo_kickflip_still.jpg)

![Skateboard kickflip before and after with 1:1 zoom on frame 61](assets/v3_demo_kickflip_still.jpg)

[Watch / Download MP4 with audio](demos/v3_demo_kickflip.mp4?raw=1) · [Full-res still](assets/v3_demo_kickflip_still.jpg)

Generated with `05_MiniMax_H3_Ultra_V2.json` (`832x480 -> 1344x768`, `124` frames). On frame 61, raw Pass 1 collapses the rotating skateboard into a smeared blur beneath the sneakers, while V3 `4x` De-Smear restores a solid grip-tape deck, crisp maple edges, wheels, and canvas sneaker laces.

### 2. Live-Action Spinning Bo-Staff (`16:9` · Extreme Weapon Motion)

[![Looping spinning bo-staff comparison showing Pass 1 smear vs V3 4x De-Smear](demos/v3_demo_bostaff_preview.webp)](assets/v3_demo_bostaff_still.jpg)

![Spinning bo-staff before and after on frames 87 and 95](assets/v3_demo_bostaff_still.jpg)

[Watch / Download MP4 with audio](demos/v3_demo_bostaff.mp4?raw=1) · [Full-res still](assets/v3_demo_bostaff_still.jpg)

Pass 1 warps the spinning wooden staff into a bent noodle on frame 87 and smears the fighter face and staff on frame 95. V3 recovers a straight, unbroken staff and sharp facial detail (and holds up cleanly even with a 1-step `distilled_1step_desmear` Pass 2).

### 3. 2D Anime Aerial Slash (`9:16` Portrait · Native Multi-Aspect V3)

[![Looping 9:16 anime blade slash comparison showing Pass 1 smear vs V3 4x De-Smear](demos/v3_demo_anime_portrait_preview.webp)](assets/v3_demo_anime_portrait_still.jpg)

![9:16 portrait anime slash before and after on frame 36](assets/v3_demo_anime_portrait_still.jpg)

[Watch / Download MP4 with audio](demos/v3_demo_anime_portrait.mp4?raw=1) · [Full-res still](assets/v3_demo_anime_portrait_still.jpg)

V3 is trained across landscape, `9:16` portrait, and `1:1` square clips. On frame 36 inside the `4x` burst, Pass 1 smears the sword arm, hilt, and glowing arc, while V3 restores crisp anime linework, hair strands, blade highlights, and sparks.

*(Additional archive comparisons live in [`demos/`](demos/README.md).)*

---

## What Changed in V3

- **Motion-warped alignment (`MotionWarpTemporalResampler`)** Predicts per-pixel 2D optical offsets and an occlusion blend gate via `F.grid_sample` before temporal fusion so large `40–120 px` inter-frame jumps align cleanly.
- **Wide-field `fp32` `DeGhostTemporalBridge`** Switches internal normalization to `fp32` `GroupNorm` and adds arbitrary-shape windowed 3D attention (`F.scaled_dot_product_attention` with automatic pad and unpad) for `~±64 px` de-ghosting across any resolution.
- **Dedicated `ch16..23` side-head (`C16MotionRefiner`)** Decouples Pass-2 auxiliary channel synthesis from `ch0..15` using fixed-floor motion-gated anchoring, keeping static backgrounds locked (`f4_bg = 0.1517`) while improving both **Hybrid-DMAD** (`-12.9%` portrait velocity error) and **standard Base MiniMax H3** (`-15.4%` portrait velocity error).
- **1-step Pass-2 ready** V3 closes the gap between `distilled_1step_desmear` and `distilled_2step` on fast spinning weapons and stunts, cutting Pass-2 runtime nearly in half when you want faster renders.
- **Pure PyTorch portability** Uses native PyTorch and ComfyUI ops with zero compiled extensions, supporting Windows and Linux on 8 GB to 48 GB GPUs, odd latent dimensions, and 10-second `4x` clips under `1.2 GB` VRAM.
- **Optional experimental V3-B RF checkpoint** `temporal_checkpoint.py` auto-detects stock, V1, V2, V3, and the experimental V3-B residual rectified-flow checkpoint (`minimax_h3_temporal_upscaler_4x_desmear_v3b_rf_exp_bf16.safetensors`, selectable via the optional `rf_steps` widget).

---

## How It Works

1. **Score motion in latent space** Every 17-frame block is scored directly from the Pass-1 latent with automatic hard-cut filtering. Calm blocks stay `1x`, moderate motion gets `2x`, fast action gets `3x`, and extreme bursts get single-pass `4x`.
2. **Expand only fast bursts** V3 expands the fast blocks in `~1–10s` and maps Pass-1 audio and keyframes onto the dilated timeline.
3. **Crop and de-smear Pass 2** `MiniMax H3 Crop Motion Window` slices out only the active burst (+1 untouched 17-frame anchor block on each side). Pass 2 repairs just that window in 1–2 steps (`distilled_1step_desmear` or `distilled_2step`) and merges it back. Calm clips skip Pass 2 in `0` steps.
4. **Optional Pass-3 HD Spatial Polish** Decoupled **H3-Causal-Upsampler**, **TaoMate-RefVSR**, or **LBH 3D** spatial upscaling upgrades `384p`/`480p` to `768p`, `1088p`, or up to `4.0x`, re-encoding I2V/FL2V keyframes and Ref2V images at true target resolution.
5. **Exact 24 fps decode** `MiniMax H3 Temporal VAE Decode` unloads the DiT first for smooth `Sol-H3-VAE` or stock causal VAE decoding, recovers the exact original frame count via `hold_map`, and muxes untouched Pass-1 stereo audio.

---

## Included Workflows

All seven workflows live in [`workflows/`](workflows/) and default to `minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors`.

| Workflow | Best For | Dependencies | Typical Speed (RTX 4060 8 GB) |
| --- | --- | --- | --- |
| **`01_Temporal_Upscaler_Example.json`** | Learning the temporal nodes (minimal 2-pass `384p` de-smear with inline notes) | ComfyUI Core v0.48+ only | `~90–105s` (`3s 384p`) |
| **`02_MiniMax_H3_Unified_Production.json`** | Daily-driver **T2V / I2V / FL2V / Ref2V** 3-pass `768p` HD with 8 GB OOM protection | Core + `ComfyUI-GGUF` + `rgthree` | `~145–170s` (`3s 768p`) |
| **`03_MiniMax_H3_Ultra_Quality.json`** | Max-fidelity Hybrid-DMAD 3-pass HD (`TaoMate-RefVSR` + `taomate_2step`, `1088p`/up to `4x` ready) | Core + `ComfyUI-GGUF` + `rgthree` + TaoMate or LBH upsampler | `~145–210s` (`3s 768p`) |
| **`04_MiniMax_H3_Temporal_OpenRegenerate_IC.json`** | **OpenRegenerate-IC + V3 De-Smear** for maximum face, eye, and text fidelity (`10s+` & `1088p` safe) | Core + `ComfyUI-GGUF` + `rgthree` + Open-H3-Regenerate-2K-IC LoRA | `~195–235s` (`3s 768p`) |
| **`05_MiniMax_H3_Ultra_V2.json`** | **Ultra V2 (FlashGen)** — 5-step `FlashGen @ 0.95` (`euler`, `480p`) + V3 `auto_adaptive_4x` Pass 2 + `TaoMate 1.6x` (`1376x768`) `taomate_1step` Pass 3 with lazy Pass-2/3 toggles and one `★ YOUR LoRAs` box | Core + `ComfyUI-GGUF` (`Q4_K_M`) + `rgthree` + `VHS` + `DopeRef` + `FlashGen` + `TaoMate-RefVSR` | `~1.6m` (`5s 480p`) / `~4.0m` (`5s 768p`) |
| **`06_MiniMax_H3_Ultra_V2.1.json`** | **Ultra V2.1 (Recommended · TEL + Natural Film Pi-H3 1.5)** — Training-free **Text Encoder Looping (`TEL` `27..30 3x`, `preserve_rms=True`) + persistent Vision Cache** ON by default, optional **RAMP Ref Attention** (wired OFF for `0ms` overhead), exact 4-step `Pi-H3 1.5 @ 1.0` (`euler`, `piflow_4step`, `shift 12/3`, `exclude_audio=False`), V3 `auto_adaptive_4x` (`distilled_1step_desmear`), and `auto` `1.6x` (`H3-Causal` > `TaoMate` > `LBH 3D`, `1344x768`) `turbo_1step_hd` (supports optional `Silver DARE-TIES v3.1 @ 0.85` or `LightX2V-8s @ 0.75` Pass-3 anti-overbake split) | Core + `ComfyUI-GGUF` (`Q4_K_M`) + `rgthree` + `VHS` + `DopeRef` + `Pi-H3 1.5` + `H3-Causal` or `TaoMate-RefVSR` | `~1.5m` (`5s 480p`) / `~2.6m` (`3s–5s 768p`) |
| **`07_MiniMax_H3_RefPack_RAMP_Studio.json`** | **RefPack + RAMP Studio (Multi-Ref & 360° Panoramas)** — Portable **Dual-Res `.safetensors` RefPacks** (pre-encoded draft + `1.03 MP` HD latents -> **`0.00s` VAE** in Pass 1 & Pass 3, BExplains v1 compatible), **`comfy-kitchen` RAMP (`dense_ck_key_bias`)** per-ref attention & backdrop suppression (un-warps 360° equirectangular rooms while locking `<Picture 1>` identity), `TEL` + persistent Vision Cache, and 3-pass V3 De-Smear + `H3-Causal 1.6x` HD | Core + `ComfyUI-GGUF` (`Q4_K_M`) + `DopeRef` + `Pi-H3 1.5` + `H3-Causal` or `TaoMate-RefVSR` | `~3.4m` (`3s 768p` multi-ref, `0` Pass-1/3 VAE calls) |

---

## Installation

1. **Clone the node pack** into `ComfyUI/custom_nodes/`:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler.git
   ```
2. **Download the V3 temporal upscaler** from [BobMcoy/MinimaxH3_Temporal_Upscaler4x](https://huggingface.co/BobMcoy/MinimaxH3_Temporal_Upscaler4x) and place it in:
   ```text
   ComfyUI/models/h3_temporal_models/minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors
   ```
   *(Optional experimental RF checkpoint `minimax_h3_temporal_upscaler_4x_desmear_v3b_rf_exp_bf16.safetensors` goes in the same folder.)*
3. **Spatial upscaler (recommended for `768p`–`4x` Pass 3)** Place [`yunfengWu/H3_Causal_Upsampler`](https://huggingface.co/yunfengWu/H3_Causal_Upsampler) (`H3-Causal-Upsampler/model.safetensors` or renamed `h3_causal_upsampler.safetensors` — preferred by `spatial_checkpoint = auto`), `TaoMate-RefVSR-upsampler.safetensors`, and/or `minimax_h3_latent_upscaler_3d_fp16.safetensors` ([LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)) in:
   ```text
   ComfyUI/models/latent_upscale_models/
   ```
4. **Video VAE** Place `minimax_h3_sol_vae_int8_convrot.safetensors` (`Sol-H3-VAE`, native in ComfyUI v0.48+) or `minimax_h3_video_vae_fp8mix.safetensors` in `ComfyUI/models/vae/`.
5. **Diffusion models** Place in `ComfyUI/models/diffusion_models/`:
   - `Minimax-H3-Hybrid-DMAD-PDMD_int8.safetensors` ([OliviaRossi/Minimax-H3-Hybrid-DMAD-PDMD](https://huggingface.co/OliviaRossi/Minimax-H3-Hybrid-DMAD-PDMD)) for workflows `01`–`04`.
   - `minimax_h3_hybrid_fl2va_ref2va_DopeRef_pruned_int8_convrot.safetensors` ([CCP6/DopeRef](https://huggingface.co/CCP6/DopeRef)) for workflows `05` & `06`.
6. **Workflow LoRAs** Place in `ComfyUI/models/loras/minimax_h3/`:
   - `minimax_pi_h3_1_5_4step_fl2va_pruned_rank_64_fp16.safetensors` ([Lakonik/pi-H3](https://huggingface.co/Lakonik/pi-H3), workflow `06` Ultra V2.1 default, all passes @ `1.0` with `exclude_audio = False`). Optional drop-in alternatives documented in the workflow Quick Guide: `Silver DARE-TIES v3.1 Frobenius` (`@ 0.85`, `ER_SDE ODE`, `shift 6/3`) or `LightX2V 8-Step Turbo` (`@ 0.75`, `ER_SDE ODE`, `shift 6/3`).
   - `minimax_h3_4step_lora_flashgen_v1.0_768p_fl2va_pruned_avg_rank_13_bf16.safetensors` & `TaoMate-RefVSR-1550-raw-PCA-r16.safetensors` (workflow `05` Ultra V2 FlashGen).
   - `minimax_h3_open_regenerate_2k_ic_lora_avg_rank_21_bf16.safetensors` (workflow `04`, converted from [Efficient-Large-Model/Open-H3-Regenerate-2K-IC](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC)).
7. Restart ComfyUI and load any workflow from `workflows/`.

---

## Quick Tips

- **Faster Pass 2 with V3** In `02`, `03`, or `05`, switch Pass 2 `MiniMax H3 Pass-2 Schedule` from `distilled_2step` to `distilled_1step_desmear` to cut Pass-2 time roughly in half (`~34–40s` on a 5s `480p` clip) while keeping clean `4x` de-smearing.
- **Portrait & square videos** V3 handles `9:16`, `1:1`, `16:9`, and non-multiple-of-8 latent grids automatically.
- **Fast global camera pans** Switch Pass-2 `motion_mode` from `auto_adaptive_4x` to `full_4x` or `auto_4x`.
- **Ref2V hygiene** Bypass unused `LoadImage` slots so placeholder images are omitted from Qwen3-VL and `minimax_refs`. Active refs wired into Pass 3 (`first_frame` / `last_frame` / `ref_image_3`) re-encode automatically at HD.
- **Style & anime LoRAs** Keep style LoRAs on `all_passes (Pass 1 + 2 + 3)` and leave `exclude_audio = True` on `MiniMax H3 Multi-Bypass LoRA Stack` so audio stays clean.
- **`1088p` and 10-second clips on 8 GB GPUs** Leave `auto_oom_guard = True` on `MiniMax H3 Fast Patch`. Set Pass-3 `spatial_scale = 2.24` in workflow `05` (or `2.85` in `02`/`03`) for `1920x1088`.

---

## Node Reference (`MiniMax H3/Temporal Upscaler`)

| Node | Role |
| --- | --- |
| **`MiniMax H3 Temporal Upscaler (De-Smear)`** | Latent motion detector (`1x/2x/3x/4x` + hard-cut filter), V3/V2/V1/stock temporal upscaling, optional `1.05x–4.0x` spatial upscaling (`H3-Causal`, `TaoMate`, or `LBH`), HD I2V/FL2V & Ref2V keyframe re-encoding, optional `rf_steps` for V3-B, and synced `guide_latent` dilation. |
| **`MiniMax H3 Fast Patch (Shared Pass 1 & 2)`** | Shared `MODEL` wire across Pass 1, 2, and 3, Pass-1 dense quality guard (`<=24K` tokens dense), Chunked SwiGLU MLP, Spark/Sol/SLA attention, 0-VRAM Diffusion Cache, and 8 GB Auto-OOM Guard. |
| **`MiniMax H3 Multi-Bypass LoRA Stack`** | Stacks up to 4 Bypass LoRAs with per-slot pass and sigma-band scopes, `exclude_audio = True` by default, per-pass VRAM load/evict, and fast in-place `addmm_`. |
| **`MiniMax H3 Crop Motion Window` & `Merge Motion Window`** | Slices localized motion bursts (+17f anchor handles) with matching conditioning and guide latents, then stitches Pass-2 repairs seamlessly back into the full clip. |
| **`MiniMax H3 Pass-2 Schedule (Auto-Skip)`** | Presets for Pass 1 (`piflow_4step`, `piflow_5step`, `turbo_5step`, `turbo_6step`, `turbo_8step`, `flashgen_5step`, `beta`, `dmad_6step`), Pass 2 (`distilled_1step_desmear`, `distilled_2step`), and Pass 3 (`turbo_1step_hd`, `turbo_2step_hd`, `taomate_1step`, `taomate_2step`, `distilled_1step_polish`, `openregen_ic_2step`) with automatic 0-step skip on calm clips. |
| **`MiniMax H3 Temporal VAE Decode`** | Unloads DiT weights first, decodes `Sol-H3-VAE` or stock causal VAE with auto-chunking on long/HD clips, and recovers exact 24 fps frames via `hold_map`. |
| **`MiniMax H3 Spatial Upsampler Loader (H3-Causal / TaoMate / LBH)`** | Loads `H3-Causal-Upsampler` (single-normalized streaming causal upsampler), `TaoMate-RefVSR-upsampler.safetensors`, or LBH 3D spatial checkpoints as a native `LATENT_UPSCALE_MODEL`. |
| **`MiniMax H3 Text Encoder Loop (TEL)`** | Training-free Qwen3-VL-32B middle-layer looping (`27..30 3x`, `preserve_rms=True`, `text_only`, `0` extra VRAM via `comfy.model_prefetch`) for stronger causal motion & audio clarity, plus a persistent **Vision Cache** surviving 8 GB TE reloads. |
| **`MiniMax H3 Ref Attention (RAMP)`** | Pass-scoped per-reference (`<Picture 1–3>`, `<Video 1>`, `<Audio 1>`) attention modulation and optional `<Picture>` border-backdrop suppression accelerated with fused **`comfy-kitchen` (`dense_ck_key_bias` / `spark_key_bias`)** (`8.14x` faster than widened SDPA). |
| **`MiniMax H3 RefPack Encode / Load / Condition`** | Pre-encodes and saves portable Dual-Res `.safetensors` RefPacks (`draft` + `1.03 MP` HD latents, BExplains v1 compatible) to `models/h3_refpacks/` for `0.00s` Pass-1/Pass-3 VAE overhead, with `<Character>`/`<Location>` role aliases and 360° equirectangular panorama mode. |
| **`MiniMax H3 OpenRegenerate-IC Prep`** | Native workflow bridge wiring the de-smeared Pass-2 latent into `minimax_refs` for OpenRegenerate-IC Pass 3 while locking Pass-1 stereo audio. |
| **`MiniMax H3 Ref Token Prune (3D-RoPE Safe)`** | Training-free reference token pruner preserving exact 3D RoPE `position_ids` on video refs and 4+ image-ref stacks. |
| **`MiniMax H3 DMAD Re-Noise Sampler`** | Stochastic `x0` re-noise sampler matching DMAD/DMD2 training. |
| **`MiniMax H3 Layout Guidance` & `Self-Lift`** *(Optional)* | Optional Pass-1 high-sigma guidance (`slg_h3` / `early_apg_cfg`) and progressive resolution lift nodes for custom workflows. |

---

## Credits & Licensing

This project builds on work from the MiniMax H3 and Banodoco open-source community.

- **MiniMax** — [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) audio-video DiT architecture and 3D VAE.
- **George0667** — [MiniMax_Temporal_Upscaler](https://huggingface.co/George0667/MiniMax_Temporal_Upscaler) base temporal v2 checkpoint (`CC BY-NC 4.0`) that V1, V2, and V3 fine-tunes build upon.
- **LBH-123-AI** — [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) and [Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) 3D spatial latent upscaler architecture and weights ([MIT license](LICENSES/LBH-MIT.txt)).
- **yunfengWu / WillWu111** — [H3_Causal_Upsampler](https://huggingface.co/yunfengWu/H3_Causal_Upsampler) ([GitHub](https://github.com/WillWu111/H3-Causal-Upsampler)) streaming causal H3 spatial latent upscaler architecture and weights.
- **TaoMate** — `TaoMate-RefVSR-upsampler` 512-ch spatial residual latent upscaler and LoRA.
- **MATLOWAI** — [ComfyUI-MAINodes](https://github.com/matlowai/ComfyUI-MAINodes) (Motion Lab, De-RoPE concept, timeline and frame-hold recovery).
- **silveroxides (S1LV3RC01N)** — [ComfyUI-UtilsCollection](https://github.com/silveroxides/ComfyUI-UtilsCollection), `convert_to_quant` (`int8_convrot`), DMAD Re-Noise, and Sigma-Phase Diffusion Cache concepts.
- **OliviaRossi** — [Minimax-H3-Hybrid-DMAD-PDMD](https://huggingface.co/OliviaRossi/Minimax-H3-Hybrid-DMAD-PDMD) hybrid distilled checkpoint.
- **CCP6** — [DopeRef](https://huggingface.co/CCP6/DopeRef) hybrid FL2VA/Ref2VA checkpoint used in workflow `05`.
- **Comfy-Org** — Native MiniMax H3 core integration, `comfy_aimdo` Dynamic VRAM, `comfy-kitchen`, `BlockSparseAttention` (`Spark-Attn` / `Sol-Attn`), `MiniMaxH3ContextWindows`, and `Sol-H3-VAE` packaging.
- **NVIDIA / NVlabs (`Efficient-Large-Model`)** and **slmonker** — [Open-H3-Regenerate-2K-IC](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC) In-Context LoRA and ComfyUI conversion weights.
- **WASasquatch** — [ramp-comfyui](https://github.com/WASasquatch/ramp-comfyui) (RAMP reference attention mass partitioning concept and MIT-licensed foundation; see [RAMP MIT License](LICENSES/RAMP-MIT.txt)).
- **BExplains** — [ComfyUI-MiniMax-H3-RefPacks](https://github.com/BExplains/ComfyUI-MiniMax-H3-RefPacks) (`.safetensors` RefPack v1 interchange format and MIT-licensed concept; see [RefPacks MIT License](LICENSES/REFPACKS-MIT.txt)).
- **Kijai**, **DeepBeepMeep**, **city96** (`ComfyUI-GGUF`), **rgthree** (`rgthree-comfy`), **Mamad8**, **ncrzy**, **Saganaki22**, **duckyshell**, **Alex240z**, **TK_999**, and the **Banodoco** Discord community for ecosystem nodes, testing, and feedback.

Adapted third-party code is covered by its respective MIT licenses in [`LICENSES/`](LICENSES/) ([LBH](LICENSES/LBH-MIT.txt), [RAMP](LICENSES/RAMP-MIT.txt), [RefPacks](LICENSES/REFPACKS-MIT.txt)). Third-party model weights are distributed by their respective authors under their own licenses.
