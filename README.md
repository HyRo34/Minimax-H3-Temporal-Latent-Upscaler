# MiniMax H3 Temporal Upscaler (De-Smear / De-Rope)

A standalone ComfyUI node pack and fine-tuned native `4x` temporal latent upscaler for **MiniMax H3**.

MiniMax H3 compresses video `4x` temporally inside its 3D VAE, which often causes fast-moving weapons, limbs, and rapid action to smear or rope into multiple ghost trails. This pack fixes that directly in latent space without a slow pixel-space roundtrip. It automatically detects fast-motion 17-frame blocks, expands only those blocks at `2x`, `3x`, or single-pass native `4x`, runs a short 4–5 step Pass-2 refinement, and recovers crisp real-time frames with lip-sync-locked Pass-1 audio.

## Examples

### Fast 2D Anime Sword Slash (Adaptive Native `4x`)

![Anime slash comparison](assets/example_anime_slash.jpg)

Base MiniMax H3 smears the fast slash and face across `f45–f49`, and the stock `v2` temporal upscaler melts the torso and face under `2x2` cascading. Our fine-tuned V1 temporal upscaler runs native single-pass `4x` and restores sharp katana arcs, facial detail, and clothing folds.

### Close-Up High-Speed Weapon Draw

![Close-up sword draw comparison](assets/example_closeup_draw.jpg)

Base MiniMax H3 loses facial detail and blurs the blade on `f111–f112`, and stock `v2` leaves a white smear patch across the sword. Our V1 temporal upscaler recovers clean facial features and crisp metallic reflections.

### Live-Action Spinning Kick

![Live-action spinning kick comparison](assets/example_live_action.jpg)

Our V1 temporal upscaler removes kicking-leg and torso blur across live-action motion (`f22`, `f28`, `f36`) while preserving static dojo backgrounds cleanly.

## What It Does

- **Fixes smearing and roping in latent space** Replaces pixel-space frame-hold deroping while keeping untouched static regions sharp and unchanged.
- **Adaptive `1x / 2x / 3x / 4x` motion detection** Scores every 17-frame H3 block directly in latent space without a Pass-1 VAE decode. Calm clips stay `1x` and skip Pass 2 automatically in `0` steps.
- **Native single-pass `4x`** Uses the fine-tuned V1 checkpoint (`native_4x="1"`) to expand extreme bursts in one clean pass instead of blurry `2x -> 2x` cascading.
- **Fast burst cropping** Automatically crops localized motion bursts (plus 17-frame anchor handles) so Pass 2 runs `2x–4x` faster and stays dense on 8 GB GPUs.
- **Optional `1.25x–2.0x` spatial upscaling** Supports decoupled spatial upscaling using the official MiniMax H3 3D spatial upscaler (or joint spatial+temporal upscaling with the temporal checkpoint).
- **Zero third-party node dependencies** Works directly on ComfyUI core (`comfy_api.latest`).

## Installation

1. Clone this repository into `ComfyUI/custom_nodes/`:

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/HyRo34/Minimax-H3-Temporal-Latent-Upscaler.git
   ```

2. Download **`minimax_h3_temporal_upscaler_4x_desmear_v1_bf16.safetensors`** from [BobMcoy/MinimaxH3_Temporal_Upscaler4x](https://huggingface.co/BobMcoy/MinimaxH3_Temporal_Upscaler4x) and place it in:

   ```text
   ComfyUI/models/h3_temporal_models/minimax_h3_temporal_upscaler_4x_desmear_v1_bf16.safetensors
   ```

3. *(Optional, for `1.25x–2.0x` spatial upscaling)* Place `minimax_h3_latent_upscaler_3d_fp16.safetensors` in:

   ```text
   ComfyUI/models/latent_upscale_models/
   ```

4. Restart ComfyUI and load one of the included workflows from `workflows/`.

## Included Workflows

- **`workflows/MiniMax_H3_Temporal_Upscaler_Native.json`** Clean, minimal workflow built with **100% ComfyUI core nodes + this pack** (zero third-party node packs required). Best starting point.
- **`workflows/MiniMax_H3_Unified_Production.json`** All-in-one **T2V / I2V / FL2V / Ref2V** production workflow with a left-side toggle control panel, optional multi-LoRA stacks, optional low-VRAM chunking, and optional RTX VSR `2x` finish (uses optional nodes from `ComfyUI-GGUF`, `ComfyUI-KJNodes`, and `rgthree-comfy`).

## How to Use It

1. Connect your Pass-1 MiniMax H3 latent and conditioning into **`MiniMax H3 Temporal Upscaler (De-Smear)`**.
2. Leave the defaults as-is for most clips:
   - `checkpoint` = `minimax_h3_temporal_upscaler_4x_desmear_v1_bf16.safetensors`
   - `motion_mode` = `auto_adaptive_4x (1x/2x/3x/4x)`
   - `spatial_scale` = `1.0` (or `1.5` / `2.0` to also upscale resolution)
   - `spatial_checkpoint` = `auto`
   - `four_x_method` = `auto`
3. Run Pass 2 through **`MiniMax H3 Crop Motion Window`** -> **`MiniMax H3 Pass-2 Schedule (Auto-Skip)`** -> `SamplerCustomAdvanced` -> **`MiniMax H3 Merge Motion Window`** -> **`MiniMax H3 Temporal VAE Decode`**.
4. Recommended Pass-2 sampler settings:
   - **Sampler:** `res_multistep`
   - **Scheduler:** `beta`, `total_steps = 12`, **`inject = 0.30–0.42`** (default `0.42` runs 5 steps from `sigma = 0.883`)
   - **Pass-2 `BlockSparseAttention`:** `min_tokens = 32768`, `tau = 1.0`, `start_percent = 0.68`, `end_percent = 0.90`, `dense_blocks = "0-2,47-49"`, `extra_tokens = 256`, `sink_conditioning = "exact_kv_and_rows"`

### Quick Tips

- **Fast full-frame camera pans** Because the adaptive detector measures foreground motion relative to the frame median, fast camera pans can stay at `2x`. Switch `motion_mode` to `full_4x` or `auto_4x` if a fast pan still smears.
- **Tuning Pass-2 strength (`inject`)** Stay in `0.30–0.42`. Going at or below `0.17` can leave faint color ghosting on fast metallic 3D scenes, while going above `0.55` allows more drift from your Pass-1 motion.
- **Manual frame ranges or threshold overrides** Set `motion_mode = manual` and enter ranges such as `4x:17-51` in `manual_ranges`, or pass custom adaptive thresholds such as `0.45,0.65,0.82`.

## Nodes (`MiniMax H3/Temporal Upscaler`)

| Node | Purpose |
| --- | --- |
| **`MiniMax H3 Temporal Upscaler (De-Smear)`** | Detects hot 17-frame blocks, applies adaptive `1x/2x/3x/4x` temporal upscaling + optional spatial upscaling, and stretches Pass-1 audio. |
| **`MiniMax H3 Crop Motion Window`** | Crops localized `1.0x` motion bursts plus anchor handles for `2x–4x` faster dense Pass 2. |
| **`MiniMax H3 Pass-2 Schedule (Auto-Skip)`** | Slices the Pass-2 sigma tail and returns `0` steps when a clip is calm (`1x`). |
| **`MiniMax H3 Merge Motion Window`** | Merges repaired burst tokens back into the full latent while keeping untouched handles and Pass-1 audio intact. |
| **`MiniMax H3 Temporal VAE Decode`** | Decodes video latents on the exact hold-map frame clock and skips trailing pad chunks. |

## Credits

The fine-tuned temporal upscaler model builds on:
- MiniMax (MiniMax H3 architecture and 3D VAE)
- [George0667/MiniMax_Temporal_Upscaler](https://huggingface.co/George0667/MiniMax_Temporal_Upscaler)
- [LBH-123-AI/Minimax_h3_latent_Upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)
