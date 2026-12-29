# MiniMax H3 Workflow Change Ledger

A single source of truth tracking every change made to workflows `01` through `06`, why each change was made, what passed or failed in benchmarks, and which bugs were caught and fixed.

---

## `01_Temporal_Upscaler_Example.json`

| Date | Change | Why | Status |
| --- | --- | --- | --- |
| 2026-12-14 | Upgraded to V2 `DeGhostTemporalBridge` (`4x_desmear_v2`), synced guide dilation | Cleaner single-pass 4x temporal expansion and `1x` static preservation vs V1 | Verified |
| 2026-12-14 | Set `post_sharpen = 0.0` | Eliminates over-baked sharpening halos on decoded video | Verified |
| 2026-12-14 | Spacious breathable layout | Easier to read and learn how temporal nodes wire together | Verified |

---

## `02_MiniMax_H3_Unified_Production.json`

| Date | Change | Why | Status |
| --- | --- | --- | --- |
| 2026-12-14 | Upgraded to V2 temporal upscaler + Multi-Bypass LoRA Stack + fixed `rgthree` Fast Groups Bypassers | Unified T2V/I2V/FL2V/Ref2V with 0s reload LoRA stacking and working 1-click toggles | Verified |
| 2026-12-14 | Set `post_sharpen = 0.0`, `latent_sharpen = 0.12` | Removes sharpening halos while keeping 1-step Pass 3 crisp | Verified |
| 2026-12-14 | Updated `MiniMaxH3ReferenceToVideo` `ref_image_size` to `"match"` | Matches ComfyUI v0.48 schema | Verified |
| 2026-12-17 | Added Pass-1 Dense Quality Guard (`<=24K` tokens dense) & Pass-3 HD Ref2V re-encoding | Protects 5s–10s base structure/lighting from aggressive sparse attention and sharpens Pass 3 character refs | Verified |

---

## `03_MiniMax_H3_Ultra_Quality.json`

| Date | Change | Why | Status |
| --- | --- | --- | --- |
| 2026-12-14 | Introduced 3-pass Ultra pipeline (`TaoMate-RefVSR-upsampler`, `taomate_2step`, `0` halos, Multi-Bypass LoRA Stack) | Highest quality `768p`/`1080p` pipeline for 8 GB VRAM | Verified |
| 2026-12-14 | Set `post_sharpen = 0.0`, `latent_sharpen = 0.08`, `ref_image_size = "match"` | Eliminates over-baking and aligns with ComfyUI v0.48 | Verified |
| 2026-12-17 | Switched Pass 1 to `two_phase_10step` (`res_multistep` + `DMAD_8step @ 0.85` + `PDMD_4step @ 0.333`, `after_pass1_layout`, `block_cache = "off"`), Pass-1 dense guard (`<=24K`), Pass-3 HD Ref2V re-encoding, `open_regenerate_2k_refiner @ 0.65 (pass3_only)` | Fast 10-step Pass 1 with high motion dynamics (`diff=19.3`, `0.8%` frozen on 10s `672×384`) and crisp `768p` Pass 3 | Verified |

---

## `04_MiniMax_H3_Temporal_OpenRegenerate_IC.json`

| Date | Change | Why | Status |
| --- | --- | --- | --- |
| 2026-12-14 | Created native Pass-3 OpenRegenerate-IC + temporal upscale workflow | Locks faces, eyes, lip-sync & fine text (`+0.8 to +1.5 dB`) using native ComfyUI Pass-3 nodes | Verified |
| 2026-12-14 | Added in-place `addmm_` bypass LoRA, Step-2 IC-ref drop (`-39%` final step), `ov_t = 2` context windows | Cuts 10s Pass-3 IC time `-29%` on 8 GB VRAM | Verified |
| 2026-12-14 | Lowered IC LoRA to `0.70`, schedule `[0.72, 0.36, 0.0]`, `post_sharpen = 0.0`, `unload_models_first = True` | Eliminated over-baked Pass-3 IC look and tightened 8 GB WDDM headroom | Verified |
| 2026-12-14 | Fixed duplicate link 82 & `ref_image_size = "match"` | Clean ComfyUI v0.48 loading | Verified |
| 2026-12-17 | Added Pass-1 Dense Quality Guard & Pass-3 HD Ref2V re-encoding | Consistent Pass-1 quality on 5s–10s clips | Verified |

---

## `05_MiniMax_H3_Ultra_V2.json` *(formerly `05_MiniMax_H3_Experimental.json` / `05_MiniMax_H3_Kling45_Dynamics.json`)*

| Date | Change | Why | Result / Lessons Learned |
| --- | --- | --- | --- |
| 2026-12-17 | Initial `05_MiniMax_H3_Kling45_Dynamics.json`: `DopeRef` + `Q4_K_M` + `Two-Phase` + `MiniMaxH3LayoutGuidance` | Explored higher-dynamic 480p Pass 1 on 8 GB VRAM | Baseline |
| 2026-12-18 | Switched to `Baked SingV2` + Early APG-CFG + `balanced` cache | Fixed block artifacts & over-baking from early SLG tests | Later superseded by undistilled `DopeRef` |
| 2026-12-19 | Switched to Undistilled `DopeRef` + `15 euler` + `3 lcm Pika-Flex` (`W4`) + `Sol-Attn (text_and_audio)` + `320p Self-Lift` + `MiniMaxH3RefPrune` + `Dial Rack` + `W1` toggle; renamed to `05_MiniMax_H3_Experimental.json` | Tried to speed up heavy multi-ref Ref2V and remove Ref2V 4-frame stutter (`mod4 3.3x -> 1.04x` on 5s video-ref) | **REGRESSED on real user 10s anime test (`05_experimental_00001_.mp4`)**: (1) 70 nodes / 20 groups / 4 LoRA boxes caused `GOLDENBOY` to land in Stage 1B only; (2) `320p Self-Lift` + `balanced` cache (`6/10` steps at `576×320`) froze unguided 10s action into sliding cutouts; (3) `Sol-Attn` was slower/softer than `Spark-Attn` (`97` graph breaks, `3m 40s` Pass 2); (4) `Dial Rack` had negligible visual impact. |
| 2026-12-19 | Consolidated layout: 70 → 57 nodes, 20 → 11 groups; removed `Self-Lift`, `W1`, `Dial Rack`, `RTX VSR`; single green `★ YOUR LoRAs` box in Column 1 (collapsed all internal auto-LoRAs); switched back to `auto_spark` (`20%`, `text_and_audio`) | Directly addressed user feedback: eliminate clutter, eliminate LoRA confusion, restore faster/sharper `Spark-Attn`, restore full-res Pass 1 | **CAUGHT 3 REMAINING BUGS in `05_experimental_00003_.mp4`**: (1) `Node 19` (`MiniMaxH3ReferenceToVideo`) lacked ComfyUI v0.48 `COMFY_AUTOGROW_V3` header slots, so ComfyUI shifted links on load and **silently dropped `<Picture 2>`**; (2) `block_cache = "balanced"` skipped `6/15` Pass-1 steps (`16.1%` frozen frames vs `0.4–1.3%` on user's earlier `cache = off` runs); (3) Pass 2 `auto_adaptive_4x` expanded 10s `243f → 583f`, causing Pass 3 (`1344×768`) + VAE decode to take `14m` (`23m 58s` total). |
| 2026-12-19 | Hotfixed `Node 19` to exact v0.48 `COMFY_AUTOGROW_V3` slot schema; turned `block_cache = "off"`; switched Pass 2 default to `auto_adaptive_4x_bursts (1x/2x/3x/4x, fast 10s)` | Stops ComfyUI from dropping `<Picture 2>` / shifting `Ref Video`/`Ref Audio` and caps 10s Pass-2 expansion before Pass 3 (`14m` saved on 10s Pass 3) | Verified slot mapping against live `/object_info` |
| 2026-12-19 | Replaced `15 euler + 3 Pika-Flex` with **9-Step Hybrid (`A6_tp6_pika3`, `res_multistep`)** | Controlled `A1–A6` benchmark fixed `15+3` stiffness (`14.5% → 0.4%` frozen) and cut 10s Pass 1 to `244.6s` | Caught `res_multistep` audio issue: spectral diagnostics showed `66.5–92.8%` sub-300Hz muffled audio rumble under `res_multistep` |
| 2026-12-19 | Switched Stage 1A sampler (`Node 30`) from `res_multistep` → **`euler`** (`A7_tp6_euler_pika3`) | Eliminates `res_multistep` audio mud (`low 66.5% → 38.5%`, `mid 31% → 56%`, `hi 2.5% → 5.4%`) while improving video motion even further (`0.0%` frozen, `1.05×` cadence, `diff 21.10`) at the exact same speed (`244.5s`); verified zero over-baking on photoreal too (`P7`, `1.03×` cadence, `0.0%` frozen) | **Verified Final Winner** (`A7` anime + `P7` photoreal visually & spectrally verified) |

| 2026-12-20 | **Experimental V2 Overhaul (52 nodes / 93 links / 11 groups / 0 overlaps)**: Single-stage **5-step `FlashGen` (`euler`, `0.95`, `flashgen_5step`)** Pass 1; **Pass 2 `auto_adaptive_4x` + `distilled_2step`** (`[0.80, 0.42, 0.0]`); **Pass 3 `TaoMate-RefVSR-upsampler 1.6×` (`1376×768`) + HD Ref2V re-encoding + `TaoMate-RefVSR-1550-raw-PCA-r16 @ 1.0` (`taomate_1step`)**; lazy `ComfySwitchNode` Pass-2/Pass-3 toggles; lowered 8 GB Auto-OOM Guard (`56K/60K` full-ctx, `52K/56K` window, proactive `MiniMaxH3LatentUpscaler`/`MiniMaxH3AudioVAE`/`MiniMaxH3VideoVAE` eviction) | Streamline workflow for ~2× speed & production-ready 768p visual quality, eliminate Pass-3 8 GB OOM/stalls on Video-Ref & 10s clips, and fix fast-motion Pass-1 ghosting exposed by 1:1 visual audit | **VERIFIED E2E (`E2E_V3`)**: Lazy 480p draft (`97s` P1, `0` P2/P3 nodes run); 5s Video-Ref 768p (`524.7s` cold / `~430s` warm, `0.0%` frozen, `mod4=0.95×`, zero OOM across `2×32t` windows, razor-sharp 1:1 armor/face); 10s Anime 2-Ref + `GOLDENBOY_H3_V3 @ 0.85` 768p (`712.5s` cold / `~646s` warm, zero OOM across `4×42t` windows, crisp 90s OVA 1:1 action, clean `mid 56.1% / hi 4.8%` audio). See Stage 1B–3 & Ghosting Audit below. |
| 2026-12-23 | **Natural-Film Overbake Fix (`Issue #1`)**: Replaced `FlashGen @ 0.95` + `TaoMate-PCA-r16 @ 1.0` + `euler` + `shift 12` with single **`lightx2v_turbo_8step @ 0.75` (`all_passes`)** + **`SamplerER_SDE (ODE, max_stage=3)`** + **`shift_video = 6.0 / shift_audio = 3.0`** + **`turbo_6step`** (`turbo_5step` optional) P1 + **`distilled_1step_desmear`** V3 P2 + **`TaoMate-RefVSR-upsampler 1.6×`** + **`turbo_1step_hd` (`[0.72, 0.0]`)** P3. Fixed 3 `__init__.py` bugs: (1) pass-gated `diff_b` bias diffs in `_MultiBypassForwardHook` (stops `FlashGen`/`pi-H3` bias leaks into Pass 3 & removes 51-patch compiler rogues); (2) aligned `flashgen_4/5/6step` sigmas to `shift=12`; (3) preserved `dense_blocks` on high-VRAM (`>10.5 GB`) GPUs when `total_tok <= dense_budget`. | Previous sharpness-driven tuning chose 4-step `FlashGen` + `TaoMate-PCA-r16`, which produced waxy/airbrushed human skin, clipped highlights (`5.7%` vs `0.6%`), fused fingers, and crunchy bokeh on sunlit live-action portraits. Lowering `shift_video` from `12 -> 6` gives Pass 1 a dedicated `0.545 -> 0.0` micro-detail step and places Pass 3 `[0.72 -> 0.0]` at `u = 0.30`. | **VERIFIED AT 1:1 (`Issue #1` 9:16 portrait + 16:9 kickflip + 2-Ref Photoreal Ref2V `DR_5`)**: Matches/beats single-pass `768p` 8-step turbo (`465s`) on natural skin pores, freckles, eyelashes, fingers, matte headphones, and bokeh in **`197s` (`3.28m` warm `6+1+1`, `2.36×` faster than single-pass `768p`)** or **`176s` (`2.93m` warm `5+1+1`)**, with `0` compiler rogues, `0.0%` frozen, `0.98–1.05×` cadence, cleaner audio (`48.3% L / 51.7% M`), and clean V3 `4×` kickflip de-smearing. |
| 2026-12-23 | **Added `06_MiniMax_H3_Ultra_V2.1.json` (Exact `Pi-H3 1.5` DX) while keeping `05_MiniMax_H3_Ultra_V2.json` (FlashGen) separate**: Created dedicated Ultra V2.1 workflow using **`minimax_pi_h3_1_5_4step_fl2va_pruned_rank_64_fp16 @ 1.0`** (`all_passes`, **`exclude_audio = False`** so all `207/207` weights incl. `final_layer.audio_out.diff/diff_b` stay active) + **`euler`** + exact DX-grid **`piflow_4step`** (`t = 0.96 -> 0.16` → `[0.99654, 0.96445, 0.89930, 0.69565, 0.0]` at `shift 12/3`) + V3 `distilled_1step_desmear` + `TaoMate 1.6×` `turbo_1step_hd`. Added `piflow_4step`/`piflow_5step` presets, fixed full-AdaLN (`2688-dim`) shape-mismatch crash on pruned H3 models in `_append_bypass_lora_stack` (unlocking `Silver DARE-TIES v3.1 Frobenius`), and added Pass-1 `MiniMaxH3TEModel_` eviction on `<=16 GB` GPUs in `MiniMaxH3FastPatch`. | Deep Banodoco Hivemind search + 1:1 shootout across `Pi-H3 1.5`, `Silver DARE-TIES v3.1`, `PDMD 4-step`, `DMAD 4-step` (`beta`/`lcm`), `Pika Flex + LCM`, `LightX2V 8-step`, and 10–15 step pure base (`block_cache` / `LiteCa`) showed exact-spec `Pi-H3 1.5` delivers the fastest 4-step Pass 1 (`93s`, `23.5s/step`), finest micro-detail (pores/freckles/raindrops/2D anime ink lines), verified `<Picture>` Ref2V identity on `DopeRef`, and cleaner/richer audio (`<300Hz` mud `57.1% -> 48.2%`, `300–4kHz` clarity `42.9% -> 51.7%`). Keeping `05_MiniMax_H3_Ultra_V2.json` intact preserves FlashGen compatibility separately. | **VERIFIED AT 1:1 across 5 scenes** (`Issue #1` 9:16 portrait, 2-Ref Photoreal Studio Ref2V, 2D Anime Sakuga rooftop slash, 16:9 Skateboard Kickflip V3 `3×/4×` de-smear, and Rainy-Night Tokyo Noir): Zero over-baking, clean V3 de-smear, clean `1376×768` TaoMate HD upscale (`~2.6m` warm calm / `~4.5–5.5m` full 3-pass action on 8 GB, `0` node overlaps). |
| 2026-12-24 | **Native `H3-Causal-Upsampler` Support + Pass-3 Turbo LoRA Anti-Overbake Audit (`temporal_checkpoint.py`, `__init__.py`, `06_MiniMax_H3_Ultra_V2.1.json`, `README.md`)**: Implemented `H3CausalSpatialLatentUpscaler` for `yunfengWu/H3_Causal_Upsampler` (`chunk_size=5` causal streaming, single-normalized H3 latents without double-norm, flexible `2.0×`/`1.6×` scaling via `FourierScaleEmbedding2D`, exact `is_causal_streaming` bypass of outer 30-frame halo chunking, Auto-OOM Guard eviction, and `spatial_checkpoint = "auto"` preference `H3-Causal > TaoMate > LBH 3D`). Switched Node `48` in `06_MiniMax_H3_Ultra_V2.1.json` to `spatial_checkpoint = "auto"`. | Evaluate `H3_Causal_Upsampler` vs `TaoMate-RefVSR` & `LBH 3D`, and test whether swapping Pass 3 away from `Pi-H3 1.5` (`DMAD`, `LightX2V-8s`, `DARE-TIES v3.1`, `PDMD-4s`, `Open-Regen 2K`, `Singularity-v3`) reduces subtle over-baking at true unresized 1:1 + 200% pixel zoom. | **VERIFIED BIT-EXACT (`max_abs_diff = 0.000000`) & E2E**: `H3-Causal` is `~1.4–1.5×` faster and uses `2.4×` less VRAM (`2.15 GB` vs `5.13 GB` on `87t`) with better highlight rolloff & lower flicker than `TaoMate` and `LBH 3D`. Pass-3 audit showed **`Silver DARE-TIES v3.1 @ 0.85`** (best all-rounder) and **`LightX2V-8s @ 0.75`** (best 35mm film/bokeh) remove `Pi-H3`'s mild `480p 1.6×` bokeh crunch & metallic speckling, while **`Pi-H3 + Open-Regen 2K @ 0.6` is clearly overbaked** and should not be used. See full tables below. |
---

## Controlled Pass-1 Benchmark (`A1–A6`) — Exact Same 10s Anime Fight Scene

*Fixed variables across all 6 runs*: `672×384` (`0.25 MP`), `243f` (`10s`), `minimax_h3_DopeRef_pruned_wxa8_gptq_opt.safetensors`, `shift_video = 12.0`, `shift_audio = 3.0`, **both** `<Picture 1>` (`Gemini_Generated_Image.jpeg`) and `<Picture 2>` (`Gemini_Generated_Image_e319435c8e0cbaf6.jpeg`), `GOLDENBOY_H3_V3 @ 0.8 [all_passes]`, `auto_spark (20%, text_and_audio)`, seed `2026121801`. Outputs saved under `ComfyUI/output/minimax_h3/ab_anime/`.

| Run | Pass-1 Engine | Cache | Total NFEs | Wall Time (Warm) | Motion (`mean_diff` / `frozen<1.5` / `flow4f`) | Cadence (`mod4`) | Sharpness | Audio | Visual Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `A1_pika15_bal` | `15 euler` (`1.0→0.80`) + `3 lcm Pika-Flex` | `balanced` | 12 | `~342s` (`406.7s` cold) | `11.74` / `14.9%` / `4.68` | `1.74×` | `472.8` | `-23.0 dB` | Stiff cutout pose `f010–f065` (same as `A2`; cache wasn't the cause) |
| `A2_pika15_off` | `15 euler` (`1.0→0.80`) + `3 lcm Pika-Flex` | `off` | 18 | `428.9s` | `11.75` / `14.5%` / `4.33` | `1.73×` | `476.9` | `-22.8 dB` | Stiff cutout pose `f010–f065`; slowest run |
| `A3_pika10_res` | `10 res_multistep` (`1.0→0.80`) + `3 lcm Pika-Flex` | `off` | 13 | `320.9s` | `10.99` / `14.9%` / `4.41` | `1.76×` | `412.5` | `-22.0 dB` | Still stiff `f010–f065` (undistilled `CFG=1.0` `1.0→0.80` starves motion) |
| `A4_twophase10` | `two_phase_10step` (`res_multistep`, `DMAD_8step + PDMD_4step`) | `off` | 10 | `255.7s` | `20.40` / `0.8%` / `5.40` | `1.48×` | `836.4` | `-16.2 dB` | Fluid dynamic animation, **but** `PDMD_4step` adds grainy black speckles |
| `A5_pika_full8` | `8 lcm Pika-Flex` (`1.0→0.0` from step 1) | `off` | 8 | `230.2s` | `7.34` / `15.3%` / `3.93` | `3.20×` | `187.6` | `-23.8 dB` | Rejected: weak motion, severe `3.20×` 4-frame stutter, soft/blurry |
| `A6_tp6_pika3` | `6 res_multistep` (`1.0→0.48`, 3 layout + 3 `DMAD_8step`) + `3 lcm Pika-Flex` (`0.48→0.0`) | `off` | 9 | `244.6s` | `18.37` / `0.4%` / `5.07` | `1.33×` | `624.6` | `-23.9 dB` *(low 66.5% mud)* | Great video, but `res_multistep` muddies audio (`low 66.5%`, `hi 2.5%`) |
| **`A7_tp6_euler_pika3`** | **`6 euler` (`1.0→0.48`, 3 layout + 3 `DMAD_8step`) + `3 lcm Pika-Flex` (`0.48→0.0`)** | **`off`** | **9** | **`244.5s`** | **`21.10` / `0.0%`** | **`1.05×` (Best)** | **`737.2` (Clean)** | **`-27.2 dB` (low 38.5%, mid 56.1%, hi 5.4%)** | **FINAL WINNER**: Fluid sakuga motion (`0.0%` frozen, exact wink/chin-tap prompt adherence), zero speckles, cleanest audio, `1.75×` faster than `A2` |
| **`P7_photo_euler_pika3`** | Same `A7` 9-step `euler` + `Pika-Flex` on **5s `864×480` photoreal 2-ref** | `off` | 9 | `~199s` (`269.2s` cold) | `5.30` / `0.0%` | `1.03×` | `328.6` (Natural) | `-15.7 dB` | Natural 35mm cinema lighting, silky hair/armor, zero over-baking |

---

## Root-Cause Motion Audit (`T1–T3`, 3-Frame-Step Visual Verification)

Watching every 3rd frame (`f000–f069`) revealed that **every** engine (`A1–A7`, including `03_ultra`'s `two_phase_10step` AND `animeultratest`'s `SingV2`) froze both characters into sliding cutouts from `f012–f069` on the original Shot 1 because Shot 1 stretched a single side-scrolling beat (*charge + 1 horizontal swing + lean back + pan right*) across `3.5s` (`84f`).

| Run | Engine | Prompt Pacing (Same 2 Char Sheets + `GOLDENBOY @ 0.8`) | Time | Motion (`diff` / `frozen<1.5`) | `mod4` Cadence | Audio (`low / mid / hi`) | Visual Motion Verdict (3-Frame Watch) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `T1_singv2_orig` | `SingV2` (`beta 12`, `euler`) | Original Shot 1 (`3.5s` single side-view swing + pan) | `269.7s` (cold) | — | — | — | **Still froze `f012–f069`** into rigid sliding cutouts (proves model wasn't the cause) |
| **`T2_A7_fastbeats`** | **`05` 9-Step Hybrid (`6 euler DMAD8 + 3 lcm Pika`)** | Kinetic beats every `1.4–1.8s` + depth staging (`5s`) | `~135s` warm (`245.3s` cold) | **`25.52` / `0.0%`** | **`1.61×`** | **`48.8% / 44.0% / 7.2%`** | **Real 90s sakuga**: sprinting toward lens → overhead smash → full midair backflip → sparking low slash → foreground wink/chin-tap; zero cutouts |
| `T3_singv2_fastbeats` | `SingV2` (`beta 12`, `euler`) | Same kinetic beats (`5s`) | `167.3s` | `19.52` / `5.7%` | `3.92×` (stutter) | `79.9% / 18.5% / 1.6%` | Also animated cleanly (proving pacing was the key), but heavier `3.92×` stutter and muffled audio vs `T2` |
---

## Experimental V2 Ablations (2026-12-20 · RTX 4060 8 GB, ComfyUI v0.48.0)

### Stage 1B — Pass-1 Distilled Engine Shootout (`5s / 124f`, `832×480`)

| Arm | Engine / Schedule | Scene | Wall Time | `mod4` Cadence | Visual & Audio Verdict (1:1 Frame Inspection) |
| --- | --- | --- | --- | --- | --- |
| `P1_photo_baseline_A7_9step` | Old 9-step Hybrid (`6 euler DMAD8 + 3 lcm Pika`) | Photoreal | `271.1s` | `1.05×` | Baseline reference (slowest) |
| **`P2_photo_flashgen_5step`** | **`FlashGen @ 0.95` (`flashgen_5step`, `euler`, `178 MB`)** | **Photoreal** | **`103.9s`** | **`1.11×`** | **WINNER (`2.6×` faster vs cold A7, `~1.8×` warm)**: Natural lighting, zero dark crush, crisp refs & clean audio |
| `P3_photo_flashgen_6step` | `FlashGen @ 0.95` (`flashgen_6step`, `euler`) | Photoreal | `118.6s` | `1.13×` | Virtually identical to 5-step at 1:1 (`p1_fg5_vs_fg6.jpg`); extra step does not fix 4× VAE smear |
| `P4/P5_photo_pih3_15` | `pi-H3 1.5` (`4–5 steps`) | Photoreal | `84.0–100.1s` | `1.09–1.10×` | Fast on photo, **rejected on anime** (`2.04–2.09×` stutter, muffled audio highs) |
| `P6_photo_lightx2v_ref_5step` | `LightX2V Ref` (`5 steps`) | Photoreal | `102.0s` | `1.27×` | Softer detail & higher cadence stutter than `FlashGen` |
| `P7/P8/F7_anyflow2` | `AnyFlow 2.0` (`4–5 steps`, `3.7 GB`) | Photo / Anime | `106.4–233.2s` | `1.09–1.53×` | Rejected: `3.7 GB` LoRA causes heavy 8 GB PCIe offload slowdown (`233.2s` anime) and softer linework |
| **`F1_flashgen_5step`** | **`FlashGen @ 0.95` (`flashgen_5step`, `euler`)** | **Anime 2-Ref** | **`120.2s`** | **`1.33×`** | **WINNER**: Cleanest cel shading, best ref adherence, `~1.8×` faster than 9-step hybrid |
| `F2_flashgen_4step` | `FlashGen @ 0.95` (`4 steps`) | Anime 2-Ref | `96.1s` | `1.44×` | Slightly softer/noisier limbs than 5-step |
| `F4/F5_pih3_15` | `pi-H3 1.5` (`4–6 steps`) | Anime 2-Ref | `91.9–128.5s` | `2.04–2.09×` | Rejected: severe 4-frame stutter and killed audio highs |
| `F6_flashgen_pdmd_5step` | `FlashGen + PDMD` (`5 steps`) | Anime 2-Ref | `122.5s` | `2.02×` | Rejected: worse stutter (`2.02×`) with no visual win |

### Stage 2 & Stage 2B — Pass-3 HD Upscaler Shootout (`1344×768` Generative vs `RTX VSR 2×`)

| Arm | Pass-3 Method | Scene | Stage Time | Native Sharpness | Visual Verdict (1:1 Crop Audit) |
| --- | --- | --- | --- | --- | --- |
| `HD_A1..A4 / HD_P1..P4` | `RTX VSR 2×` (`1664×960`) | Anime / Photo | `47.5–186.4s` | — | **DROPPED**: Pixel-space scaler cannot reconstruct fine armor/hair/ink texture; magnifies 480p softness & compression |
| `G_A1/G_A2` | `TaoMate 1.6×` + `FlashGen` (`1–2 steps`) | Anime | `206.5–372.6s` | `168.6–178.9` | Slower than `TaoMate-PCA-r16` with no detail win |
| **`G_A3 / G_P3 (taomate_1step)`** | **`TaoMate-RefVSR-upsampler 1.6×` + HD Ref2V re-encode + `TaoMate-RefVSR-1550-raw-PCA-r16 @ 1.0` (`[0.45, 0.0]`)** | **Anime / Photo** | **`113.3s` / `104.3s`** | **`176.8` / `119.8`** | **WINNER (Default)**: True generative 768p hair/armor/cel-line reconstruction in 1 step (`~2×` faster than 2-step), zero over-baking |
| `G_A5 / G_P4` | `OpenRegenerate` refiner (`1–2 steps`) | Anime / Photo | `202.8–337.9s` | `161.0` / `109.2` | Slower and softer than `taomate_1step` under `FlashGen` Pass 1 |

### Ghosting & Smudginess Root-Cause Audit (`DG0–DG5`, `FIX_A/B`, `P1_FG6` · Tokyo Parkour `seed=2026121801`)

1:1 crop inspection of the worst fast-motion frames (`f036, f054, f060, f078, f081, f082, f088, f092, f098, f108, f115`) exposed two root causes of residual ghosting:
1. **Raw Pass-1 4× VAE smear is intrinsic to Pass 1**: `DG0` (`flashgen_5step`, `91s`) and `P1_FG6` (`flashgen_6step`, `110.1s`) showed identical raw fast-motion smear — adding Pass-1 steps does not fix it.
2. **`auto_adaptive_4x_bursts` (`max_avg_dilation=1.85`) + 1-step Pass 2 left fast blocks un-repaired**: Capping dilation forced fast blocks (`scores 0.817, 0.859`) back to `1×`, leaving `f054`/`f060`/`f078`/`f082` ghosted; and on dilated blocks (`f088–f108`), `distilled_2step` (`[0.80, 0.42, 0.0]`) cleared Pass-1 smear noticeably cleaner than `distilled_1step_desmear` (`[0.75, 0.0]`).
3. **Fix verified at 1:1 (`FIX_A` vs `FIX_B`)**: Switching Pass 2 to **`auto_adaptive_4x (1x/2x/3x/4x)` + `distilled_2step`** (`FIX_A`, `239.0s` P2+P3 on `taomate_1step`) eliminated the `f054`, `f060`, `f092`, and `f098` ghosting/shutter bleed-through; `FIX_B` (`taomate_2step`, `249.7s` delta) was nearly indistinguishable at 1:1. **Honest caveat**: blocks kept at `1×` (e.g., Block 4 `score=0.655` at `f081`) remain slightly softer than dilated blocks, though without severe multi-exposure ghosting.

### Pass-3 8 GB Auto-OOM Guard Fix (`__init__.py`)

- **Root Cause**: `E2E_2_vidref_5s_768p` previously stalled/crashed in Pass 3 when `59,404` tokens slipped below the old `74,000` un-windowed 8 GB cap while `MiniMaxH3VideoVAE` (`1.9 GB`), `MiniMaxH3AudioVAE` (`576 MB`), and `MiniMaxH3LatentUpscaler` remained loaded.
- **Fix**: Lowered 8 GB `full_ctx_budget` from `74K/78K` → **`56K/60K`** and `win_budget` from `68K/72K` → **`52K/56K`**, and added proactive unloading of `MiniMaxH3LatentUpscaler`, `MiniMaxH3AudioVAE`, `MiniMaxH3VideoVAE`, and `AutoencoderKL` + `soft_empty_cache()` whenever `is_refine and total_tok > dense_budget`.

### Final End-to-End Verification Directly From `05_MiniMax_H3_Ultra_V2.json` (`E2E_V3`)

| Run | Mode / Settings | Wall Time (Breakdown) | Resolution / Frames | Motion (`diff` / `frozen` / `mod4`) | Audio (`RMS` / `low/mid/hi`) | Honest 1:1 Visual Audit (Peak-Motion Crops + 30-Frame Grid) |
| --- | --- | --- | --- | --- | --- | --- |
| `E2E_V3_lazy_480p_draft` | T2V `5s`, `Pass 2 = OFF`, `Pass 3 = OFF` | `174.7s` cold (`63s` cold TE, **`97.1s` P1**, `0s` P2/P3, `12s` VAE) | `864×480` / `124f` | `22.26` / `0.0%` / `1.07×` | `-18.3 dB` (`57.3 / 40.6 / 2.1%`) | Lazy `ComfySwitchNode` cleanly skipped Pass 2 & Pass 3 (`1` TE load, `0` P2/P3/TaoMate nodes run). Raw Pass 1 shows expected 4× VAE smear on peak fast turns (`f053, f091`) — confirms why Pass 2 stays ON by default. |
| `E2E_V3_vidref_5s_768p` | Ref2V `5s`: `<Picture 1>` + `480p` `<Video 1>` (`RefPrune -49.9%`), `Pass 2 + Pass 3 ON` | **`525.0s`** cold (`95s` Ref+TE, `156.6s` P1, `77.4s` P2 `[4,2,1,1,1,1,1,1]`, `141.0s` P3 `2×32t` win, `20.3s` VAE) | `1376×768` / `124f` | `14.38` / `0.0%` / `0.95×` | `-34.7 dB` (`11.5 / 87.6 / 0.9%`) | **Zero OOM** (`64.6K > 51.8K` budget triggered clean `2×32t` windowing + `AudioVAE` unload). Razor-sharp 1:1 lion pauldron engraving, face, eyes, braids (`f020, f032, f046`), zero ghosting. Minor caveat: faint vertical tile edge visible only inside blown-out red sword motion blur on `f007`. |
| `E2E_V3_anime_10s_768p` | Ref2V `10s`: 2 char sheets + `GOLDENBOY_H3_V3 @ 0.85 [all_passes]`, `Pass 2 + Pass 3 ON` | **`712.5s`** (`11m 52s` cold / `~10.8m` warm: `66s` TE, `192.1s` P1, `147s` P2 `2×72t` win `[1,2,1,4,3,1,1,4,2,4,2,1,1,1,1]`, `198s` P3 `4×42t` win `148.6K` tok, `51s` VAE) | `1376×768` / `243f` | `16.59` / `9.5%*` / `1.59×*` *(cel holds)* | `-20.6 dB` (`39.1 / 56.1 / 4.8%`) | **Zero OOM** on full 10s 768p + user LoRA + 2 HD Ref2V re-encodes. Crisp broadcast-grade 90s OVA ink lines, expressions, backflip (`f078, f083`), and sword clash (`f057, f097, f135, f145, f155`) at 1:1 with clean audio. Honest caveat: 2-frame (`~83ms`) Pass-1 smear immediately after the `f203→f204` hard cut (`f205–f206`, inside a `1×` block), snapping sharp on `f207`. |
| `E2E_V3_t2v_5s_768p` | T2V `5s` Tokyo parkour, `Pass 2 + Pass 3 ON` | **`403.9s`** cold (`~340s` / `5.6m` warm: `65s` TE, `98.7s` P1, `70.3s` P2 `[1,1,4,2,2,4,3,1]`, `102.5s` P3 `3×37t` win, `30s` VAE) | `1376×768` / `124f` | `30.87` / `0.0%` / `1.03×` | `-20.4 dB` (`85.9 / 12.1 / 2.0%`) | **Zero OOM** & `+24%` native sharpness over old V2 `bursts` (`159.6` vs `129.2`). 1:1 peak-motion crops (`f040, f068, f089`, `diff=46–50`) show crisp barrier leap, wall-kick, and mid-air forward tuck with zero double-limb ghosting. |
| `E2E_V3_i2v_5s_768p` | I2V `5s` (`Input A` first frame `HZP1b9TacAAaIha.jpg`), `Pass 2 + Pass 3 ON` | **`324.7s`** cold (`~258s` / `4.3m` warm: `64s` TE, `104.2s` P1, `40.2s` P2 `[1,1,4,2,1,1,1,1]`, `66.6s` P3 `2×32t` win, `21s` VAE) | `1376×768` / `124f` | `23.87` / `0.0%` / `1.03×` | `-15.6 dB` (`64.5 / 32.7 / 2.8%`) | **Zero OOM** & verified Pass-3 true `1376×768` keyframe re-encoding (`Re-encoded true 1376x768 keyframe(s): first`). 1:1 crops (`f017, f064, f086`) show sharp irises, eyelashes, crown, engraved dark armor, and clean cinema blade streak with zero ghosting. |
---

## External Discord Community Benchmarks & `1088p` Auto-OOM Guard Optimization (2026-12-20)

| Benchmark | Source / Resolution / Length | Workflow | Wall Time (Warm Est.) | Motion (`frozen` / `mod4`) | Audio (`low/mid/hi`) | 1:1 / 200% Zoom Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Photoreal 2-Ref Studio Dialogue (`LukeG89`) | Discord `768×1024`, `8s` | Community Baseline | — | `0.0%` / `1.34×` | `35.5 / 62.0 / 2.5%` | Good portrait face & slightly darker nose freckles, softer eyes/hair |
| Photoreal 2-Ref Studio Dialogue (`LukeG89`) | `1344×768`, `5s` | Original `03_Ultra` | `309.0s` cold | `0.0%` / `1.04×` | `47.7 / 51.7 / 0.6%` | Worst of 4: muddier face shadows, muffled speech, missed figure-study easel |
| Photoreal 2-Ref Studio Dialogue (`LukeG89`) | `1376×768`, `5s` | **Experimental V2 (`05`)** | **`297.7s` cold (`~3.8m` warm)** | **`0.0%` / `1.03×`** | **`30.6 / 68.2 / 1.2%`** | Cleanly beats `03_Ultra`; reached exact easel painting, crisp eyes/hair |
| Photoreal 2-Ref Studio Dialogue (`LukeG89`) | **`1920×1088` (`2.24×`)**, `5s` | **Experimental V2 (`05`)** | **Pass 3 `142.6s` (`~5.4m` warm)** | **`0.0%` / `1.03×`** | **`30.6 / 68.2 / 1.2%`** | **#1 sharpest (`372×372px` face)**: crisp lashes, iris highlights, silver earring, brushwork, zero OOM |
| Anime 5-Shot Japanese Dialogue (`crinklypaper` Beatrice) | Discord `1376×768`, `9.4s` | Community Baseline | — | `24.0%` / `1.08×` | `0.7 / 88.6 / 10.7%` | Softest/blurriest at 1:1; kept tiny crown consistently |
| Anime 5-Shot Japanese Dialogue (`crinklypaper` Beatrice) | `1344×768`, `9s` | Original `03_Ultra` | `972.0s` (`16m 12s`) | `9.8%` / `1.35×` | `49.7 / 49.1 / 1.2%` | Crisp ink lines but `4.7m` slower, heavily muffled audio, wrong daytime lighting |
| Anime 5-Shot Japanese Dialogue (`crinklypaper` Beatrice) | `1376×768`, `9s` | **Experimental V2 (`05`)** | **`688s` (`11m 28s` / `~10.1m` warm)** | **`8.4%` / `0.97×`** | **`1.1 / 88.8 / 10.2%`** | Blu-ray 1:1 ink lines, zero ghosting at `diff=51.6`, clean audio, accurate night lighting |
| Anime 5-Shot `1088p` Before OOM Patch | `1920×1088`, `9s` (`290.7K` tok) | Experimental V2 (`14×17t`, `ov=7`) | `1134.5s` (`18m 52s`; P3 **`523s`**) | `8.4%` / `0.96×` | `1.1 / 88.8 / 10.2%` | Noticeable wide-shot Blu-ray jump (`f033`), zero OOM |
| **Anime 5-Shot `1088p` After OOM Patch** | **`1920×1088`, `9s` (`290.7K` tok)** | **Experimental V2 (`7×22t`, `ov=2`)** | **P3 `367.7s` cold / `~332s` warm (`~14.3m` warm E2E)** | **`8.0%` / `0.96×`** | **`1.1 / 88.8 / 10.2%`** | **`14 → 7` windows (`-36.5%` warm Pass-3 time), `mean_PSNR=31.72 dB`, zero seams at 1:1, zero OOM** |

### Auto-OOM Guard `1088p` Windowing Fix (`__init__.py`)
- Added `"TaoMateSpatialLatentUpscaler"` to proactive auxiliary-model eviction before Pass 3 (`+1.3 GB` VRAM headroom).
- Capped `accum_gb` to physically match context-window latent buffer size (`min(0.35, max(0.0, (vid_tok - 120_000) / 600_000.0))`) and computed `spark_extra_gb` using effective 1-step `topk_ratio` (`<= 0.16`), restoring `eff_vram` from `6.5 GB` → `7.4 GB` (`win_t = 22t` instead of `17t`).
- Enabled `ov_t = 2` (`5f` pyramid overlap) for short `<= 22t` Pass-3 refine windows (`1088p+`), cutting `9s` `1920×1088` Pass 3 from `14` → `7` windows (`523s → ~332s` warm) with `31.72 dB` parity and zero visible seams.

---

## `H3-Causal-Upsampler` Native Integration & Pass-3 Turbo LoRA Anti-Overbake Audit (2026-12-24)

### 1. Spatial Upscaler Benchmark — `H3-Causal-Upsampler` vs `TaoMate-RefVSR` vs `LBH 3D` (RTX 4060 Laptop 8 GB)

All arms ran on identical saved Pass-1/Pass-2 base latents from `06_MiniMax_H3_Ultra_V2.1.json`. Native `H3CausalSpatialLatentUpscaler` verified bit-exact (`max_abs_diff = 0.000000`) against upstream `CausalVideoLatentResizer`, with seamless `chunk_size=5` streaming (`c=1` vs `c=5` `mean_abs_diff = 0.00187`, zero 17-frame boundary seams `m17 = 0.99–1.06×`).

| Base Latent (Tokens / Scale) | `H3-Causal 2×` | `TaoMate 2×` | `LBH 3D 2×` | `H3-Causal 1.6×` | `TaoMate 1.6×` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `portrait_384` (`37t`, `384→768p`) | **`2.67s` / `1.59 GB`** | `3.42s` / `2.52 GB` | `3.09s` / `1.24 GB` | — | — |
| `portrait_480` (`37t`, `480→960p / 768p`) | **`3.41s` / `2.12 GB`** | `5.13s` / `3.15 GB` | — | **`2.38s` / `1.67 GB`** | `3.54s` / `2.53 GB` |
| `anime_384` (`67t` V3, `384→768p`) | **`3.80s` / `1.59 GB`** | `5.65s` / `3.27 GB` | `4.90s` / `1.49 GB` | — | — |
| `kickflip_480` (`87t` V3, `480→960p`) | **`8.10s` / `2.15 GB`** | `12.16s` / `5.13 GB` | — | — | `8.41s` / `3.77 GB` |

**Upscaler 1:1 Quality Findings**:
- **With Pass-3 1-step Refiner (`[0.72, 0.0]`)**: `H3-Causal` beat `TaoMate` and `LBH 3D` across all 4 scenes with dramatically lower highlight clipping (`portrait 384p`: `0.11%` vs `1.28%`; `portrait 480p 1.6×`: `0.26%` vs `0.95%`; `anime`: `0.20%` vs `1.29%`; `kickflip 960p`: `1.07%` vs `7.59%`), lower temporal acceleration/flicker (`kickflip`: `1.40` vs `1.76`; `anime`: `6.97` vs `7.84`; `portrait`: `0.70` vs `0.76`), and visibly crisper hair, fabric weave, ink lines, and denim/concrete texture.
- **Raw 0-step Standalone Caveats**: Raw `H3-Causal 2×` is much sharper than raw `TaoMate`/`LBH 3D` (especially on photoreal action like `kickflip_480`), **but** standalone 0-step use has two real artifacts caused by causal zero-padding at `t=0` (`t0_std ≈ 0.92` vs `rest_std ≈ 1.25`) and perceptual detail synthesis: (1) mild `f0–f8` eye-area pinching on small `384p` faces, and (2) faint painterly cloth-wrinkle micro-texture on flat cel-shaded anime surfaces. Both are **100% eliminated** by a single Pass-3 refine step.

### 2. Pass-3 Turbo LoRA Anti-Overbake Audit (On Native `H3-Causal`, True Unresized 1:1 + 200% Pixel Zoom)

Initial downscaled-grid + Laplacian scoring falsely favored `Pi-H3 1.5 + Open-Regen 2K @ 0.6` (`+17–45%` Laplacian); **re-auditing at true unresized 1:1 and 200% nearest-neighbor zoom** on `portrait_480` (`1.6×` `768×1376`), `anime_384` (`2×` `1344×768`, exact `124f`), and `kickflip_480` (`1.6×` `1376×768`, exact `124f`) caught the over-baking and established the real anti-overbake hierarchy:

| Pass-3 LoRA (`euler`, `cfg=1.0`, `[0.72, 0.0]`) | `portrait_480` `1.6×` (`bokeh_lap` / `clipH` / `accel`) | `anime_384` `2×` (`clipH` / `accel`) | `kickflip_480` `1.6×` (`clipH` / `accel`) | True 1:1 + 200% Zoom Verdict |
| --- | --- | --- | --- | --- |
| **`Silver DARE-TIES v3.1 @ 0.85`** | `74.4` / `0.24%` / `0.61` | `0.20%` / **`6.77`** | `0.38%` / **`1.20`** | **WINNER (Best All-Rounder, Zero Overbake)**: Zero metallic earcup speckles, clean bokeh, crisp natural hair/eyelashes, cleanest cel-shaded anime (zero jacket glitch), and most solid mid-air kickflip trucks/deck with lowest flicker. |
| **`LightX2V-8s @ 0.75`** (`348 MB`) | **`56.0`** / `0.18%` / `0.66` | `0.14%` / `7.00` | **`0.33%`** / `1.33` | **WINNER (Best 35mm Film & Optical Bokeh, Zero Overbake)**: Half the background bokeh crunch of `Pi-H3`, smoothest brushed anodized aluminum, natural skin pores, zero anime glitches; slightly softer rear truck on peak spin `f62`. |
| **`DMAD-8s @ 1.0`** | `56.7` / `0.14%` / **`0.57`** | `0.08%` / `6.81` | — | **Zero Overbake (Softer/Smoothest)**: Creamy bokeh, zero speckles, lowest portrait flicker; slightly softer hair strands and anime ink than `LightX2V-8s`/`DARE-TIES`. |
| **`DMAD-4s @ 1.0`** (`0.72` / `0.55`) | Tested on `384p`: `clipH 0.03%`, `lap60 118/113` | `clipH 0.09%`, `lap96 229` | `clipH 0.13%`, `lap62 200` | Zero overbake, noticeably softer/flatter beauty-filter look across all 3 domains vs `DMAD-8s` / `LightX2V-8s` / `DARE-TIES`. |
| **`Pi-H3 1.5 @ 1.0`** (`s=0.72` / `s=0.55`) | `117.4` (`108.7`) / `0.25%` / `0.72` (`0.90`) | `0.20%` / `6.97` | `0.89%` / `1.55` | **Mildly Over-Cooked on `H3-Causal`** (even at `s=0.55`, which kept bokeh crunch & raised flicker to `0.90`): crunchier tree bokeh, slightly oily cheek sheen, aluminum earcup speckles, small rainbow glitch patch on anime `f96` jacket, higher kickflip clip. Acceptable zero-extra-LoRA default, but visibly improved by swapping Pass 3. |
| **`PDMD-4s @ 1.0`** | `92.6` / `0.15%` / `0.64` | `clipH 0.08%`, `lap96 286` | — | Mildly speckled on `480p` earcup & `f100` headband stem; behind `LightX2V-8s` / `DARE-TIES` / `DMAD-8s`. |
| **`Pi-H3 1.5 + Open-Regen 2K @ 0.6`** | Clearly overbaked (`384p` `lap60=183`) | Heavy ringing halos (`lap96=424`) | `1.02%` clip | **REJECTED (Overbaked)**: Crunchy haloed bokeh, white specular dots on skin, jagged unsharp-mask speckles on aluminum earcup, and ringing halos on anime roof tiles. |
| **`Open-Regen 2K @ 1.0` / `Singularity-v3 @ 1.0`** *(alone)* | Under-converged (`384p` `lap60 = 113 / 90`) | — | — | **REJECTED (Standalone Pass 3)**: Not 1-step CFG=1 distilled turbo LoRAs; soft/blurry alone at 1 step. |

**Practical Setup Guidance (Node `81` `MiniMaxH3MultiBypassLoRA`)**:
- **Single-LoRA default** (`06_MiniMax_H3_Ultra_V2.1.json`): `Pi-H3 1.5 @ 1.0` (`all_passes`, `exclude_audio = False`) + `spatial_checkpoint = "auto"` (`H3-Causal` > `TaoMate` > `LBH 3D`).
- **Anti-overbake Pass-3 upgrade**: Set `lora_1 = Pi-H3 1.5 @ 1.0` to `pass1_and_pass2`, and set `lora_2` (`pass3_only`) to **`Silver DARE-TIES v3.1 @ 0.85`** (best all-rounder across photoreal/anime/action) or **`LightX2V-8s @ 0.75`** (creamiest 35mm film bokeh & lightest `348 MB` file).

---

## Experimental Level-Up: `TEL`, `RAMP (comfy-kitchen)`, Dual-Res `RefPacks` & Pass-2/3 `H3-Tiny` Audit (2026-12-25)

All experiments ran live on the RTX 4060 Laptop 8 GB server (`ComfyUI 0.48.0`, `PyTorch 2.13.0+cu130`, `comfy-kitchen 0.2.43`, `DopeRef`, `Qwen3-VL-32B Q4_K_M`, `Sol-H3-VAE INT8`, `Pi-H3 1.5` 4-step `euler`) and were audited at **true unresized 1:1 and 200% nearest-neighbor pixel zoom**.

### 1. Campaign 1 — Training-Free Text Encoder Looping (`TEL`, `MiniMaxH3TextEncoderLoop`)

Prompt: 73f `832×480` T2V dusk rain-slicked Tokyo convertible (multi-beat causal sequence: laugh & speak → shift wooden gear lever → V8 rumbles & car drives away), seed `424242`. Implemented via thread-local hook on `Llama2_.forward` with `comfy.model_prefetch` (`0` extra VRAM on 8 GB GPUs) + DeepStack injected only on `loop_idx == 0`.

| Config (`MiniMaxH3TextEncoderLoop`) | Wall Time | TE Time | `diff_mean` | `frozen_pct` | `aud_M` (300–4kHz) | True 1:1 Visual Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `T0_base` (TEL OFF) | `108.5s` | — | `3.73` | `8.3%` | `31.0%` | Car stays parked/frozen the entire clip; shifting hand smears on `f62`. |
| **`T1_27_30_3x_rms`** (`27..30`, `extra_loops=2`, `alpha=1.0`, **`preserve_rms=True`**) | **`113.3s` (`+4.8s`)** | `16.18s` | **`9.22`** | **`0.0%`** | **`38.3%`** | **CLEAR WINNER**: Only config that nailed the full causal arc (parked `f10` → shifts gear with clean fingers `f36` → drives down wet street `f62`). Natural skin/freckles/raindrops, zero over-baking. |
| `T2_27_30_3x_raw` (`preserve_rms=False`) | `139.0s` | — | `8.11` | `0.0%` | `34.1%` | **REJECTED**: `1.64×` RMS norm inflation softens textures (`lap=391`), skips parked beat, smears hand on `f62`. |
| `T3_24_31_2x_rms` / `T4_27_30_3x_a05` / `T5_32_39_2x_rms` | `100–143s` | — | `3.45–4.29` | `1–6%` | `31–33%` | Too weak — car stayed parked like `T0`. |

**Locked TEL Default**: `start_layer=27, end_layer=30, extra_loops=2 (3×), blend_alpha=1.0, preserve_rms=True, token_scope="text_only", vision_cache=True`.
- **Persistent Vision Cache**: Keyed by encoder class + `model_type` (survives 8 GB VRAM `MiniMaxH3TEModel_` unload/reload!) with fp16-roundtripped RefPack vision tensors so RAM-cached and disk-loaded RefPacks share identical SHA1 cache keys (`2 hit(s), 0 miss(es)` verified across 8 GB reloads).

### 2. RAMP Kernel Micro-Benchmark (`B=1, H=24, S=11520, D=128`, `bf16`, RTX 4060 8 GB)

Upstream RAMP's `dense_widened` (`D=128 → 136` padded SDPA) costs `~183 ms/call` (`~194s` Pass 1 vs `78s` native `comfy-kitchen`). Switching dense per-key bias to fused **`comfy_kitchen.sol_attn(..., sink_blocks=[0, N], sink_q=[0, N], key_bias=kb, topk_ratio=0.0)`** (`dense_ck_key_bias`) delivers an **8.14× kernel speedup** with exact BF16 numerical parity (`mean_abs=0.00018, max_abs=0.00391`):

| Attention Path | `ms / call` | `50-block step` | Speedup vs Widened |
| --- | ---: | ---: | ---: |
| `SDPA widened (D=136)` *(upstream dense RAMP)* | `182.79 ms` | `9.14s` | `1.00×` |
| `SDPA unbiased (D=128)` | `94.46 ms` | `4.72s` | `1.94×` |
| `SDPA attn_mask [1,1,1,S]` (`dense_sdpa_key_bias`) | `100.98 ms` | `5.05s` | `1.81×` |
| **`comfy_kitchen.sol_attn` DENSE `key_bias`** (`dense_ck_key_bias`) | **`22.46 ms`** | **`1.12s`** | **`8.14×`** |
| **`comfy_kitchen.sol_attn` SPARSE `topk=0.20` `key_bias`** (`spark_key_bias`) | **`11.11 ms`** | **`0.56s`** | **`16.45×`** |

### 3. Campaigns 2 & 3 — Dual-Res `RefPacks` + `RAMP` + 360° Panorama + Pass-3 `H3-Tiny` Skip Audit (`1344×768` 3-Pass E2E)

Scene: `<Picture 1>` `bea_ref__Beatrice.png` + `<Picture 2>` `luke_refs__artist_workshop_4k.png` (4K equirectangular 360° room), 73f `832×480 → V3 De-Smear → H3-Causal 1.6× 1344×768`, seed `777777`.

- **Dual-Res RefPack Parity (`R0_true_native` `149.1s` vs `R1_refpack_fast` `149.5s`)**: Visually **1:1 pixel-identical** when `vision` is stored at `draft_megapixels` (matching native `ref_image_size="match"` TE token count) and `hd_latent` is cached at `1.03 MP` (`1344×768` / `1440×704`) for **0.00s Pass-3 VAE**.
- **RAMP Sweet Spot for Character + 360° Room**: Scoped `full_at` strictly to `scale_mode="share"` (leaving `multiplier` direct). Keeping `<Picture 1>` character at **`1.0 → 1.0`** preserves 100% costume fidelity (crown, pink bows, striped stockings), while dialing `<Picture 2>` 360° room to **`0.25 → 0.15`** + `ref_bg_suppress=0.50` (`pass_scope="pass1_only"`) un-warps the room cleanly with warm lighting and dynamic motion.

| E2E Arm (`1344×768`, 3-Pass) | Total Time | Pass 1 (`4s`) | Pass 3 (`1s`) | Pass-3 VAE | `diff_mean` | `lap_var` | True 1:1 + 200% Nearest-Neighbor Zoom Verdict |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `E3A_native_baseline` (Stock TE, No RAMP, Native Ref2V, `Pi-H3` P3) | `194.8s` | `78s` | `33.0s` | `4.8s` (2 HD re-encodes) | `15.75` | `292.9` | Stiff rooted pose, muted shadows, softer curtain & wall paintings. |
| `E3B_full_levelup` *(pre-fix `dense_widened` bug)* | `302.6s` | `194s` | `31.2s` | Skipped (fixed) | `17.94` | `505.6` | Exposed `_widened_attention` `seq_q != seq_k` bug in `_leading(stop)` and `vae is not None` gate in `temporal_nodes.py`. |
| **`E3B_fast_levelup`** (`TEL 27..30 3× rms` + `RAMP dense_ck_key_bias` + Dual-Res RefPack + `Silver DARE-TIES v3.1 @ 0.85` P3) | **`208.2s`** *(cold)* | **`75s`** (`18.8s/it`) | `31.2s` (`0` rogues) | **`0.00s`** (HD cache hit!) | **`17.68`** | `495.4` | **CLEAR WINNER**: Full 360° dance across sunlit floor, 100% identity lock (crown, ribbons, striped stockings), **faster Pass 1 than stock `E3A`**, crisp clean anime ink & smooth oil paintings at 200% zoom with **zero over-baking**. |
| `E3C_levelup_skip8` (`E3B_fast` + `refine_skip_blocks="6-11, 13, 15"` + Vision Cache hit `2/2`) | `206.9s` | `81s` | `27.8s` (`-3.3s`) | **`0.00s`** | `17.76` | `542.7` | **BLOCK SKIP NOT FREE (OPT-IN ONLY)**: Confirmed persistent `Vision cache: 2 hit(s), 0 miss(es)`, but skipping 8/50 Pass-3 blocks saved only `3.3s` (`1.6%`) while introducing subtle shadow-crunch grain on dark painting frames and mild hairline contrast harshness at 200% zoom. Kept `refine_skip_blocks=""` (OFF by default). |

### 4. Campaign 4 — Photoreal Live-Action 3-Pass E2E Verification (`1344×768`)

Scene: Rain-slicked dusk Tokyo convertible (73f `832×480 → V3 → H3-Causal 1.6× 1344×768`, seed `424242`).

| Arm (`1344×768`, 3-Pass) | Total Time | `diff_mean` | `clip_pct` | `aud_M` (300–4kHz) | True 1:1 + 200% Nearest-Neighbor Zoom Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| `P4A_stock_pih3` (TEL OFF + `Pi-H3` P3) | `158.2s` | `4.88` | `0.03%` | `31.0%` | Car stays dead-parked `f10→f62`, hand blurs on `f62`, slightly stippled raindrops/metal A-pillar at 200% zoom. |
| **`P4B_tel_silver`** (`TEL 27..30 3× rms` + `Silver DARE-TIES v3.1 @ 0.85` P3) | **`161.0s` (`+2.8s`)** | **`12.48`** | **`0.02%`** | **`38.3%`** | **CLEAR WINNER**: Full causal driving sequence across wet Tokyo crosswalk (eyes reflected in rearview mirror), buttery-smooth brushed chrome spokes, natural raindrops, clean dark door panels, zero waxy skin or specular speckles at 200% zoom. |

### 5. Shipped Workflows & Nodes (`experimental`)
- **5 New Nodes**: `MiniMaxH3TextEncoderLoop` (`tel_nodes.py`), `MiniMaxH3RefAttention` (`ramp_nodes.py`), `MiniMaxH3RefPackEncode` / `MiniMaxH3RefPackLoad` / `MiniMaxH3RefPackCondition` (`refpack_nodes.py`).
- **`06_MiniMax_H3_Ultra_V2.1.json`** (54 nodes, 95 links, 0 overlaps): Upgraded with `TEL` ON by default (`27..30, 3×, preserve_rms=True, text_only, vision_cache=True`), optional `RAMP` node wired OFF (`0ms` overhead, toggle ON for 360°/multi-ref), synced `FastPatch` schema (`refine_skip_blocks=""`), and updated Pass-3 `H3-Causal` + optional `Silver DARE-TIES v3.1` guide.
- **`07_MiniMax_H3_RefPack_RAMP_Studio.json`** (51 nodes, 78 links, 0 overlaps): Dedicated Dual-Res RefPack (`.safetensors` draft+HD cache, 0-VAE Pass 1 & Pass 3) + expanded `RAMP` (`dense_ck_key_bias` via `comfy-kitchen`) + 360° Panorama + `TEL` + 3-Pass V3 De-Smear + `H3-Causal 1.6×` studio workflow.

### 6. Critical Bug Fixes Discovered via Close-Up Photoreal Audit (`selfie_5s_768p`, 2026-12-25)

A real-world 5s (`124f`) bright indoor close-up smartphone selfie (`<Picture 1>` `luma=128.0, std=58.7, clip=0.08%`) exposed **three** subtle issues that earlier darker/faster benchmarks missed:

1. **CRITICAL BUG in `bypass_lora.py` on packed sub-8-bit `WxA8` checkpoints (`DopeRef_pruned_wxa8_gptq_opt.safetensors`):**
   - `_append_bypass_lora_stack` checked LoRA shapes against packed `base_w.shape` (e.g., `[28672, 4032]` packed `w6a8` bytes) instead of logical `(mod.out_features, mod.in_features)` (`[28672, 5376]`), silently skipping **50/207** weights of `Pi-H3 1.5`, **100/208** of `LightX2V-8s`, and **151** of `Silver DARE-TIES v3.1`!
   - Additionally, `Pi-H3 1.5`'s `53` `.diff` weight tensors (`adaln_proj.linear.diff`, `final_layer.*.diff`) fell through to `m.add_patches()` (ungated), leaking into Pass 3 at `1.0` on top of `Silver DARE-TIES` / `LightX2V`.
   - **Fix (`bypass_lora.py`)**: Check logical `(mod.out_features, mod.in_features)` and route 2D `.diff` weights through pass-gated `("weight_diff", diff_w)` inside `_MultiBypassForwardHook`. Restored `265/265` matched weights (`0` leaked patches) for `Pi-H3 + Silver` and `208/208` for `LightX2V-8s`, cutting `Pi-H3` selfie overbake from **`luma=138.3 / std=71.0 / clip=3.89%`** → **`luma=128.1 / std=61.0 / clip=0.18%`** (matching `<Picture 1>`'s `128.0 / 58.7 / 0.08%`!).
2. **17-Frame (`t % 5 == 0`) Brightness Sawtooth in `H3-Causal-Upsampler` (`temporal_checkpoint.py`):**
   - `H3-Causal-Upsampler` weights amplify `Sol-H3-VAE`'s 5-token block variance ramp (`std_ratio = 1.10 → 1.20 → 1.23 → 1.28 → 1.30`, then snapping back `-18%` at `t=5, 10, 15, ...`), causing a `-3.3` to `-4.25` raw brightness dip at every 17th frame (`f17, f34, f51, f68, f85, f102, f119`) on bright indoor clips.
   - **Fix (`temporal_checkpoint.py`)**: Per-token, per-channel `(mean, std)` alignment inside `H3CausalSpatialLatentUpscaler.forward` when `out_t == in_t`. Cut raw `dl@17k` in half, dropped Pass-3 `dl@17k` from `-3.5..-5.1` → **`-0.22..-1.30`** (matching `TaoMate`), while preserving `H3-Causal`'s softer highlight rolloff (`clip 0.11–0.18%` vs `TaoMate 0.37%`).
3. **Quiet Room-Tone Audio on 4-Step `Pi-H3 1.5` (`piflow_4step`, `euler`):**
   - Even with all `207/207` weights active (and with both `exclude_audio=False` and `True`), 4-step `piflow_4step` Euler leaves quiet ambient/muffled-music audio under-converged (`-24.5 dB`, `<300 Hz = 55%`, `>2 kHz = 0.1%`, audible low drone).
   - **`LightX2V-8s @ 0.75` (`208/208` fixed) + `TEL` + `shift 6/3` + `turbo_6step` + `ER-SDE` + `exclude_audio=True` + Fixed `H3-Causal`** (`F3B_lx2v_causal_fixed`, `178.2s` warm 5s `1344×768`) fixed all three simultaneously: `luma=128.6`, `std=61.0`, **`clip=0.11%`**, `dl@17k = -0.22..-1.34`, and genuinely quiet natural room tone (`-46.0 dB`, `<120 Hz = 9.2%`, `300–2 kHz = 65.2%`).
4. **Official `pi-H3 1.5` Sigma Schedule (`temporal_nodes.py`) & `INT8` vs `WxA8` Quantization A/B:**
   - Updated `piflow_4step` / `piflow_5step` in `MiniMaxH3UpscaleSchedule` to Lakonik's exact `ComfyUI-piFlow` formula (`max_raw_t=1.0`, `min_raw_t=0.0`, `final_step_size_scale=0.5`, yielding `[1.0, 0.96774, 0.9, 0.66667, 0.0]` at `shift=12.0`).
   - Head-to-head 5s `1344×768` Ref2V (`Pi-H3 1.5` + `Silver DARE-TIES v3.1 @ 0.85` Pass 3 + Fixed `H3-Causal 1.6×`, seed `20261225`) after the `bypass_lora.py` WxA8 fix showed `DopeRef_pruned_int8_convrot` (`19995 MB` staged, `76s` Pass 1 / `38.0s` Pass 3, `145.1s` warm total) and `DopeRef_pruned_wxa8_gptq_opt` (`16888 MB` staged, `75s` Pass 1 / `40.0s` Pass 3) are virtually identical in speed and fidelity (`luma=128.3`, `std=60.9` vs `61.1`, `clip=0.18%` both, `diff=5.44` vs `5.41`).

### 7. Pure Base `DopeRef` INT8 + I2V + `TEL` (`CFG = 1.0`, Zero Turbo LoRAs) vs Muse 2 Target (2026-12-25)

Compared undistilled `DopeRef_pruned_int8_convrot` (`BasicGuider` `CFG = 1.0`, zero turbo LoRAs, `MiniMaxH3ImageToVideo` with `first_frame = user_selfie_ref1.jpg`, `TEL 27..30 3× preserve_rms=True text_only`, `shift 6/3`, `euler`, `block_cache=off`) against the target Muse 2 smartphone selfie (`SfbZd3fSoROlWqq-.mp4`, `1280×720, 120f`):

| Run (`5s` Close-Up Smartphone Selfie) | Warm Time | `luma` / `std` | `clip` | `diff` | `dl@17k` (main) | Audio RMS / Mid (300–2kHz) | True 1:1 Visual Verdict |
| --- | ---: | --- | ---: | ---: | --- | --- | --- |
| **Muse 2 Target** (`1280×720`) | — | `129.4 / 58.7` | `0.00%` | `2.67` | smooth | `-43.6 dB` | Calm micro-expression benchmark, matte natural highlights. |
| `B1_i2v_base_tel_P1` (`832×480`, 12-step `beta`, `CFG=1.0`) | `195s` | `127.2 / 57.9` | `0.03%` | `3.52` | `-0.66..-1.11` | `-50.7 dB` / `66.0%` | Matte natural tone & calm room-tone audio; clean hands/nails. |
| **`B1_i2v_base_tel_P3`** (`1344×768`, Fixed `H3-Causal 1.6×` + HD `first_frame` re-anchor + 3-step base polish `inject=0.25`, `CFG=1.0`) | **`332.8s`** (`5m 33s`) | **`128.6 / 59.0`** | **`0.03%`** | **`4.21`** | **`-0.55..-0.92`** | **`-50.7 dB` / `66.0%`** | **Closest to Muse 2 exposure/skin parity**: Zero overbaking, zero strobe flash, natural fine skin pores on `f096–f120`, clean midnight-blue almond nails & room tone (`f048` cheek slightly softer and head straightens more actively than Muse 2). |

### 8. Pure-Base `AudioRefine` & Seamless Multi-Frame Extension (2026-12-25)

Added two native ComfyUI node suites and wired them into `06_MiniMax_H3_Ultra_V2.1.json`, `07_MiniMax_H3_RefPack_RAMP_Studio.json`, and all 4 video recipes in H3 Studio (`/mnt/d/ai/h3-studio`):

1. **Pure-Base `AudioRefine` (`audio_refine_nodes.py`: `MiniMaxH3AudioRefine`, `MiniMaxH3AudioRefineMask`; `bypass_lora.py`):**
   - Solves 4-step turbo (`Pi-H3 1.5`) low-end audio drone while keeping Pass-1 video **100% bit-identical** (`video_mask = 0`, repacking exact original video latent + refined audio latent).
   - **Critical pitfall fixed**: Stripping `"h3_multi_bypass_lora"` from `m.injections` prevented ComfyUI from calling `eject()` on already-attached LoRA hooks, leaving `56` rogue `Pi-H3` hooks active (`-17.4 dB` distortion). Keeping `m.injections` intact with `_h3_audio_refine_bypass_loras = True` (and wiring `MiniMaxH3AudioRefine` directly to pure-base `MiniMaxH3SigmaShift` node `55` / `6b`) executes with **`rogues: 0`**.
   - **Live A/B Verification (`832×480`, 4-step `Pi-H3 1.5`, RTX 4060 8 GB)**:
     - Raw 4-step `Pi-H3` (`A3_pi15_raw_00001_.mp4`): `-25.4 dB` (`<120 Hz = 45.2%`, `>2 kHz = 0.2%`, audible low-end drone).
     - **`+ Pure-Base AudioRefine` (`12` steps `euler/beta`, `denoise=1.0`, `shift_v=6.0 / shift_a=3.0`, `CFG=1.0` `Guider_Basic`)**: **`max_pixel_diff = 0.0000`**, `rogues: 0`, audio dropped **~30 dB** to **`-55.0 dB`** (`<120 Hz = 45.9%`, `120–300 Hz = 22.8%`, `300–2 kHz = 29.1%`, `>2 kHz = 2.3%` — `11.5×` cleaner high-frequency air matching Muse 2 / pure-base room tone).
   - Supports optional `preserve_head_frames` (locks overlap head audio with a smooth 4-token ramp) for seamless extensions.

2. **Seamless Multi-Frame + Tail-Audio Extension (`extension_nodes.py`: `MiniMaxH3SeamlessExtendPrepare`, `MiniMaxH3SeamlessExtendStitch`; `temporal_nodes.py`):**
   - `MiniMaxH3SeamlessExtendPrepare` slices the last **`22` frames (`0.92s`)** or **`5` frames (`0.21s`)** + matching tail audio and anchors them at `frame_idx = 0` via native `MiniMaxH3AddGuide` (`strength = 1.0`), preserving velocity/momentum and room acoustics across shot boundaries.
   - Guarded `temporal_nodes.py`'s `first == 0` HD keyframe override (`kf_latent is None or kf_latent.shape[2] == 1`) so Pass-3 HD polish preserves multi-frame `22f` overlap guides.
   - `MiniMaxH3SeamlessExtendStitch` applies exponentially decaying per-channel seam color/exposure matching (`gain ∈ [0.88, 1.12]`, `shift ∈ [-0.08, 0.08]`, `decay_len = 18`) and outputs either `full_stitched_clip` (raised-cosine video + equal-power audio crossfade) or `extension_only (trimmed)` (for direct NLE/timeline appending).
   - **Live 768p E2E Verification (`B_seamless_extend_768p_00001_.mp4`)**: Extended 5s `1344×768` clip (`B1_i2v_base_tel_P3_00001_.mp4`) with `22f + tail audio` → `Pi-H3` Pass 1 → `H3-Causal 1.6×` Pass 3 (`1344×768`, `rogues: 0`) → `175f` (`7.29s`). Seam frame luma `[120..127] = [126.40, 126.93, 127.70, 127.63, 126.54, 126.55, 126.65, 126.43]` (`<1.1` luma delta, visually invisible join).
   - **Combined H3 Studio E2E (`h3_studio/pi15_023010_00001_.mp4`)**: `POST /api/shots/seamless-extend` (`22f` + `48 kHz` audio) → `POST /api/generate` (`audio_refine=True` + `extend_video`) completed cleanly with `rogues: 0`, `head_lock=22f`, `<120 Hz = 3.4%`, and exact `51f` (`2.125s`) trimmed synced continuation.

### 9. Disk-Bounded Pass-1 AV Latent Cache for Instant HD / AudioRefine Promote (2026-12-25)

- Added `latent_cache_nodes.py` (`MiniMaxH3LatentCacheSave` + `MiniMaxH3LatentCacheLoad`): stores Pass-1 `NestedTensor` AV latents in `fp16` inside `ComfyUI/temp/h3_latent_cache/` with automatic LRU pruning (`max_files = 20`, `max_mb = 150`) so disk never fills up.
- **Live E2E Verification via H3 Studio (`3s` 2-Beat Auto-Chain + Instant Promote)**:
  - Pass-1 save overhead: **`28 ms`** (`1.59–1.66 MB` per 3s shot; ~`3.3 MB` per 5s shot).
  - Instant Promote (`POST /api/generations/{id}/promote` → `MiniMaxH3LatentCacheLoad` replacing Pass-1 `SamplerCustomAdvanced 13` while retaining shared `RandomNoise 12`) **skipped Pass 1 completely (`0` Pass-1 steps)** and jumped directly into `H3-Causal 1.6×` (`1344×768`, `39s` DiT polish, `rogues: 0`, exact 73f + audio).

### 10. Seamless Extension HD Fidelity & Pass-2 V3 De-Smear Seam Fixes (2026-12-26)

Diagnosed and fixed 3 compounding causes of start-of-extension softness, contrast washout, and edge-jump drift when combining `Seamless Extend` + `Pass-2 V3 Motion De-Smear` + `Pass-3 768p HD` (`1344×768`):

1. **Pass-2/Pass-3 Dilated Conditioning Routing (`/mnt/d/ai/h3-studio/src/recipes.rs`, `recipes/*/recipe.json`):**
   - Fixed `seamless_extend_video` and all 4 video recipe rules so Pass-3 `MiniMaxH3TemporalUpscaler` (node `40`) keeps Pass-2's dilated conditioning (`["30", 1]`) whenever `pass2_desmear=true`, instead of overwriting it back to un-dilated `["ext_prep", 0]`. Added Rust regression test #10 (`cargo test`: `6 passed, 0 failed`).
2. **Native Pass-3 HD Extension Guide Re-Encoding (`extension_nodes.py`, `temporal_nodes.py`):**
   - `MiniMaxH3SeamlessExtendPrepare` now forwards full-resolution `hd_source_frames` on the anchored keyframe dict, and `MiniMaxH3TemporalUpscaler` re-encodes crisp `1344×768` 22-frame tails directly through the Video VAE on Pass 3 (`0` 480p upscale blur) when the overlap window stays `1×` on Pass 2, then strips the CPU tensor before DiT execution.
3. **Zero Aspect Center-Crop Shift + Safe Seam Color Match (`extension_nodes.py`):**
   - Pre-resized `tail_imgs` to exact Pass-1 dimensions (`832×480` via `area` resize) before `MiniMaxH3AddGuide` so `1344×768` (`1.75`) → `832×480` (`1.733`) → `1344×768` no longer triggers `_resize(..., "center")` (~7px left/right edge zoom jump).
   - Guarded `_match_seam_color` to skip contrast (`std`) scaling when `prev_images` is lower resolution than the target (`prev_h < 0.85 * h`) and tightened HD clamps (`gain ∈ [0.94, 1.06]`, `shift ∈ [-0.04, 0.04]`).
4. **Live 768p E2E Verification (`Santa_vs_Krampus_V2_DirectorsCut_768p.mp4`, 3 HD-chained seamless joins):**
   - **`S01→S02`:** `L1` dropped `16.05 → 9.54` (`-40%`), `std` locked `57.8 → 57.7` (was crushed to `55.1`), zero left/right edge shift on 3× diff heatmap.
   - **`S02→S03` & `S05→S06`:** Eliminated 18-frame contrast washout and start-of-extension softness at 1:1 `1344×768` inspection (`S05→S06` `std` `66.3 → 65.7`).

### 11. Optional Anime Cadence Node (`MiniMaxH3AnimeCadence` — Animation on Twos) (2026-12-26)

- Added `cadence_nodes.py` (`MiniMaxH3AnimeCadence`) registered in `__init__.py` and wired right before `CreateVideo` (after `MiniMaxH3SeamlessExtendStitch` so seamless extensions never feed stepped overlap frames) across `06_MiniMax_H3_Ultra_V2.1.json` (node `98`), `07_MiniMax_H3_RefPack_RAMP_Studio.json` (node `111`), and all 4 H3 Studio video recipes (`/mnt/d/ai/h3-studio/recipes/*/recipe.json` + `graph.json` node `50c`, zero-cost pruned when `off`).
- **Modes (`default = off`):** `on_twos (12fps classic)`, `adaptive_twos (12/24fps smart)` (holds 12fps character cels while switching full-frame camera pans and high-energy impact flashes to 24fps ones), and `on_threes (8fps limited)`, with automatic hard-cut phase reset (`cut_threshold`) and optional 24fps 35mm projector grain (`film_grain_24fps`).
- **Live E2E Verification (`ComfyUI` + `H3 Studio`):**
  - `768p` `153f` action clip (`on_twos` / `adaptive_twos`): `153f → 77` unique cels (`12.1 fps`, `1` cut reset, `4` 1s flash/pan frames in `adaptive_twos`, `1.2–1.4s` total), exact `1344×768 @ 24fps`, `6.375s` A/V sync.
  - Full H3 Studio `h3_ultra_pi15` `3s` `on_twos` generation: `73f → 37` unique cels (`220 ms` node overhead), exact `3.042s` A/V sync, alternating `dPrev = [0.03, 10.53, 0.04, 10.61, ...]`; Rust `cargo test`: `6 passed, 0 failed`.

### 12. Native Geiru-Style AV Latent Context Extension (`MiniMaxH3LatentContextExtend`) (2026-12-26)

Implemented Option 1 from `roycho87/geiru_context_suite` research directly inside `h3_latent_4x_tools` and **H3 Studio**, eliminating pixel-round-trip VAE decode/re-encode on chained clips while keeping full compatibility with `V3 Motion De-Smear`, `H3-Causal-Upsampler 1.6×`, `RefPacks`, `TEL`, `AudioRefine`, and `Anime Cadence`:

- **ComfyUI node (`extension_nodes.py`, `__init__.py`):** Added `MiniMaxH3LatentContextExtend`:
  - Loads the previous clip's cached Pass-1 AV `NestedTensor` directly from `ComfyUI/temp/h3_latent_cache/` (`0` VAE calls) and copies its tail onto MiniMax H3's exact `17`-frame `(1, 4, 4, 4, 4)` block grid (`22f`, `39f`, or `5f` overlap, optional `drop_last_frames` in multiples of `17`) with `noise_mask = 0`.
  - Slices matching `40 Hz` audio latents directly with configurable half-cosine feathering (`audio_feather_ticks = 6` = `0.15s`) at the free edge so music/ambience continues seamlessly without clicks or drone.
  - Adds decaying `Context Noise` ramp (`context_noise = 0.35`, fading to `0.0` at the join) and optional **Clip-1 Keystone** slot-0 anti-drift anchor, with an `OUTER_SAMPLE` wrapper restoring the exact held video latents post-sampling.
- **H3 Studio integration (`/mnt/d/ai/h3-studio` `src/recipes.rs`, `src/routes.rs`, `recipes/*/recipe.json`, `frontend/src/App.svelte`, `frontend/src/lib/api.ts`):**
  - `POST /api/shots/seamless-extend` and Multi-Beat Auto-Chain now automatically detect cached Pass-1 latents and propagate both `extend_latent_key` and Clip-1 `extend_keystone_key` down the entire chain (falling back transparently to `MiniMaxH3SeamlessExtendPrepare` pixel guides when extending external MP4s).
  - Added exact `40 Hz` audio-grid duration presets (`5.9s / 141f`, `8.0s / 192f`, `10s / 243f`), `39f` overlap option, and `Seamless Extend` Tune controls (`Geiru Latent Carry`, `Context Noise Ramp`, `Audio Feather`, `Clip-1 Keystone Lock`).
- **Live `768p` E2E Verification (`h3_ultra_pi15`, `GOLDENBOY_H3_V3 @ 0.85`, `H3-Causal 1.6×`):**
  - `C1 f72 END → C2 f00 SEAM`: `mean 81.0 → 80.5`, **`std 55.0 → 55.0`** (zero contrast loss, zero edge zoom shift, razor-sharp 1:1 cel linework), `0` VAE calls to encode the `22f` overlap (`held 22f (7v latents, src [51:73]) + 37 audio steps (0.93s, feather=6) | context_noise=0.35 (6 slots)`), and `OUTER_SAMPLE` restored all `6` held slots cleanly.
  - Rust unit tests (`cargo test`): `6 passed, 0 failed` (including new tests #13 & #14 for Geiru Latent Context vs pixel-guide fallback); Svelte frontend rebuilt cleanly.

### 13. Clean-Room Temporal & Spatiotemporal Hourglass + Block-28 Probes (`MiniMaxH3TemporalHourglass`) (2026-12-27)

Implemented a 100% clean-room MIT-compatible **Temporal & 3D Spatiotemporal Hourglass** + **Block-28 Probe** suite on branch `feat/temporal-hourglass` (zero GPL-3.0 code or weights):

- **Core modules (`probes.py`, `hourglass_groups.py`, `hourglass_nodes.py`, `tools/fit_h3_block28_probes.py`):**
  - `MiniMaxH3TemporalHourglass` wired directly after `MiniMaxH3FastPatch` / `MiniMaxH3RefAttention` (zero-overhead passthrough when `mode="off"` and no probes are selected; chains Spark-Attn / Sol-Attn / RAMP on the shrunk sequence via `merged_layout` and clears `malloc_graph` before `_run_blocks` so multi-window `ContextWindows` runs with `0` graph breaks).
  - Supports `temporal_phase_pure` (Mode A, keeps `k0` `t%5==0` 1-frame anchors pure and merges `k1..k4` on static dilated cells at 100% native spatial resolution on any res), `temporal_cross_block` (Mode B), `anisotropic_3d` (4-regime space+time merge with automatic non-mod-64 fallback), `temporal_light_kv` (100% native Q/MLP + rotating 1-of-d time-slice K/V via 8-dim padded SDPA), and Frozen-Context compression (`mask==0` with 2-frame seam protection).
  - Optional 5,376-D Block-28 Face/Smear probe capture on Pass 1 (`ComfyUI/models/h3_probes/*.safetensors`, LRU-cached + optional `MiniMaxH3LatentCacheSave` sidecar + offline L-BFGS clean-room trainer `tools/fit_h3_block28_probes.py`), with automatic fallback to `motion.py` `diff_4f` + Block-3 latent detail when no probe is loaded.
  - Added opt-in 3D per-cell `spatial_motion_mask` (`off`/`soft_lock`/`hard_lock`, default `off`, `pan_guard_threshold=0.90`) on `MiniMaxH3TemporalUpscaler`, plus new 2-step Joint HD workflow `08_MiniMax_H3_Joint_HD_TemporalHourglass.json`.
- **Isolated Live RTX 4060 8 GB Ablations & 200%-Zoom Visual Verification (`124f` `832×480 → 1344×768` skateboard kickflip, `auto_adaptive_4x` `[1,1,1,4,1,1,1,1]`, `Pi-H3 1.5`, `H3-Causal 1.6×`, same cached Pass-1 latent):**
  - **`A_cached_baseline` (`mode="off"`, default):** Pass 2 `41.0s` (`49` graph breaks), Pass 3 (`2×32t` Spark-Attn) `97.1s` (`49.3s + 47.9s`, `53` graph breaks). Reference visual quality.
  - **`B_p2_t_hourglass` (isolated Pass-2 `temporal_phase_pure`):** Visually indistinguishable at 200% zoom, but 480p Pass 2 (`12.5K` tokens) is PCIe-streaming bound (`~34s` vs `~22–41s`), so `06`/`07` default `pass_scope="pass3_only"`.
  - **`D2` vs `D3_p3_t_hg_tuned` (isolated Pass-3 Spark-chained `temporal_phase_pure`):**
    - Initial aggressive `D2` (`motion_keep_percent=20%`, `disocclusion_pad=1`, `last_blocks=16`): Pass 3 `73.9s` (`0` graph breaks), crisp at `f0067`, but 200% zoom on worst frame `f0075` (180° flip) caught faint colorful bottom-deck bleed onto the dark matte-black grip tape because low-contrast black grip tape fell below the 20% top-k motion cutoff.
    - **Tuned `D3` (`motion_keep_percent=35%`, `disocclusion_pad=2`, `last_blocks=20`, blocks `4..29`):** Pass 3 dropped to **`67.8s`** (`33.1s + 34.7s`, **`30%` faster** than `A_cached_baseline`'s `97.1s`, `0` graph breaks) AND 200% zoom on `f0075` + `f0067` confirmed **zero grip-tape bleed, identical sneaker/wheel/brick detail, zero quality compromise**. Promoted as default tuning across `hourglass_nodes.py` and workflows `06`/`07`/`08`.
  - **`E_p3_light_kv` (isolated Pass-3 `temporal_light_kv`):** Zero quality compromise at 200% zoom (`f0075` grip tape 100% clean), but because padded `head_dim=136` `EFFICIENT_ATTENTION` runs dense (bypassing 16% Spark-Attn), Pass 3 took `251.8s` (`3.7×` slower than `D3`). Recommended strictly for dense-attention (non-Spark) runs.
  - **`C_p2_spatial_lock` (isolated Pass-2 `spatial_motion_mask="hard_lock"`):** 200% zoom on `f0066` caught a faint disocclusion ghost halo along the upper-left spinning board edge while improving static-BG stability by only `0.07%` (`28.803` vs `28.824`). Widened `_apply_block_mask` with a 3-token temporal max union + 2-ring stepped feather (`1.0 / 0.70 / 0.35 / floor`, nearest-grid to preserve ≤4 AdaLN levels) and kept `spatial_motion_mask="off"` as default (opt-in for locked tripod shots).
  - **`F_joint_hd` (Workflow `08`: 2-step Joint HD `distilled_2step` `[0.80, 0.42]`, Step 1 `anisotropic_3d` + native Step 2 via `end_sigma=0.50`):** Step 1 `72.2s` (`32256 → 25917/26607`), Step 2 native `73.4s` (`182.2s` total incl. VAE). 200% zoom on `f0067` & `f0075` confirmed crisp brick/truck/lace detail and zero `2×2` grid artifacts (with expected slightly higher creative redraw vs 3-pass due to unmasked `sigma=0.80`).
  - **Live-Action 2-Burst (`4x:51-85`, `67t` Pass 3) & 90s Cel Anime (`GOLDENBOY_H3_V3 @ 0.85`, `[1,2,3,3,1,1,1,1]`):**
    - Live-action `1344×768` (`2×37t`): `87.6s → 76.0s` (`-13.2%`, `0` graph breaks), visually indistinguishable at 200% zoom on both desmeared `f0066` & `f0075` (`MAE 5.91–6.96/255`).
    - 90s Cel Anime `1344×768` (`2×37t`, 2 stacked LoRAs = `257` weights): `84.8s → 84.6s` (`0` graph breaks, PCIe-bound floor on 8 GB with dual LoRAs), 200%-zoom parity on worst dilated frame `f0050` (zero ink-line softening or cel ringing).
  - **True `1920×1088` (1080p) Live 3-Way A/B/C (`TaoMate-RefVSR` `2.3×`, `136,680` tokens across `4×22t` windows):**
    - `1080p_baseline` (`mode="off"`): `196.3s` (`51.4s + 48.9s + 48.6s + 47.4s`, `53` graph breaks).
    - `1080p_t_hourglass` (`temporal_phase_pure`, tuned defaults): **`181.0s`** (`-15.3s`, `0` graph breaks; dilated Window 2/4 `44,880 → 36,543`, `48.9s → 42.3s` `-13.4%`), `MAE 3.99–5.00/255`, 1:1 1080p visual parity.
    - `1080p_aniso_3d` (`anisotropic_3d`, native `% 64 == 0`): `192.4s` (`44,880 → 35,274` on Window 2/4, `0` graph breaks), `MAE 4.26–5.13/255`, 1:1 1080p visual parity.
- **Trained Clean-Room Block-28 Smear Probe (`ComfyUI/models/h3_probes/h3_smear_block28_v1.safetensors`, 21 KB, MIT-owned):**
  - Collected `57,720` real Block-28 tokens (`4` diverse clips: anime samurai, tennis serve, calm portrait, hard-cut parkour) + `28,860` strict held-out validation tokens (`val_01_kickflip`, `val_02_calm_anime`) using `|V3_full_2x - Pass1|` RGB repair targets pooled onto H3's `(1, 4, 4, 4, 4)` grid.
  - Fitted via L-BFGS (`l2_reg=0.5`) with Bayesian prior-corrected `(scale, bias)` logit calibration (`probes.load_probe_calibrated`, native `bfloat16` dump + `nan_to_num` outlier guard, and Step-4 `malloc_graph_end()`): achieved **`val_ROC_AUC = 0.9379`**, **`val_accuracy = 88.95%`**, and **`0/8` false positives** on unseen `val_02_calm_anime` (`P(smear) = 0.15–0.29`).
  - **Live ComfyUI E2E Proof (`auto_adaptive_4x` on held-out kickflip, zero manual ranges):** Baseline (no probe) picked `[1, 1, 1, 4, 1, 1, 1, 1]` (missing smeared Block 4 `f0075` at `0.703`, Pass 3 `90.3s`). Enabling `smear_probe="h3_smear_block28_v1.safetensors"` + `temporal_phase_pure` automatically promoted Block 4 (`0.703 → 0.794`) to **`[1, 1, 1, 4, 4, 1, 1, 1]`** (zero false positives on all 6 calm blocks), turning `f0075` from smeared mush into razor-sharp wheels/trucks/eyelets while cutting Pass 3 to **`74.6s`** (`0` graph breaks).
- **Trained Clean-Room Block-28 Face Probe (`ComfyUI/models/h3_probes/h3_face_block28_v1.safetensors`, 22 KB, MIT-owned):**
  - Collected `72,150` real Block-28 training tokens (`5` diverse clips: close-up faces, `9×11 px` distant plaza faces, boxing head motion, wide anime courier, and an explicit zero-face autumn street negative anchor) + `28,860` strict held-out validation tokens (`val_01_small_face_park`, `val_02_anime_face_slash`) labeled via MIT/BSD OpenCV YuNet + `lbpcascade_animeface`.
  - Upgraded `tools/fit_h3_block28_probes.py` with unregularized 1D Platt calibration `(scale, bias)` on the L2-regularized unit direction (`l2_reg=1.0`), decoupled from L2 norm shrinkage: achieved **`val_ROC_AUC = 0.9500`** (**`0.9875`** on tiny distant photoreal runner, **`0.9250`** on occluded anime samurai), **`val_accuracy = 96.32%`**, **`31/33`** frame hits on `val_01_small_face_park`, **`26/26`** on `val_02_anime_face_slash`, **`0 / 14,430` false positives** (`maxP = 0.095`, `meanP = 0.0008`) on the empty street, plus clean zero-shot localization (`maxP = 0.871`) on 90° anime side profiles that `animeface.xml` missed.
  - Updated `motion.py` (`_auto_block_metrics`) to score positive face cells (`f_slice > 0.0`, capped at 15%, `quantile(0.90)`) so sub-q98 tiny moving faces promote cleanly without dilution, and updated `hourglass_groups.py` (`_topk_mask_per_frame(..., min_score=0.0)`) so zero-face landscapes and calm frames lock `0%` background tokens instead of unconditionally protecting `15%`.
  - **Live ComfyUI 3-Pass E2E Proof (`124f` `832×480 → 1344×768` held-out `val_01_small_face_park`, `auto_adaptive_4x` `[1,1,1,1,1,1,2,1]`):** Running `face_probe="h3_face_block28_v1.safetensors"` + `smear_probe="h3_smear_block28_v1.safetensors"` + `temporal_phase_pure` captured both probes live on Pass 1 (`37t × 15×26, sigma=0.667`), avoided false promotions on calm blocks, cut Pass 3 `52.4s → 45.8s` (`-12.6%`, `0` graph breaks vs `49`), and 200%-zoom `|diff| × 8` inspection on compressed Block 6 (`f105`, `f114`) confirmed near-zero pixel delta across the runner's eyes, nose, and beard while compressing background foliage.
- **10s (`243f`) True 1080p (`1920×1088`) Stress Test (`Darth Vader vs Batman`, 90s cel anime `GOLDENBOY_H3_V3 @ 0.85`, dialogue audio, `auto_pass2_and_3` + Face/Smear probes):**
  - Initial run (`16m 08s`, `0` OOMs, `0` graph breaks on P2/P3) exposed 3 real production bugs on live video playback: (1) `fast_patch.py` forced `ov_t = 2` (`5f`) on `1080p` ContextWindows (`max_win_t <= 22`), creating `21–28×` skyline/ground/belt pops at every 15-token seam (`f067→68`, `f118→119`, `f169→170`); (2) stacking `Pi-H3 1.5 @ 1.0` + `GOLDENBOY @ 0.85` in Pass 3 on `H3-Causal 2.3×` (`sigma=0.72`) caused red dot-grid artifacts in the lightsaber glow, blotchy speckles on Batman's chest/cheek/belt, and `+58%` temporal boil; (3) `motion.py` 5-token `smear_hw` flattening missed late-block `f184`.
  - **Production Fixes Applied & Verified Live (`vader_vs_batman_10s_1080p_FIXED_00001_.mp4`):**
    - `fast_patch.py`: Kept full `ov_t = 7` (`22f` smooth pyramid crossfade) on Pass-3 HD windows `>=17t`; dropped ground seam pops by **`61–71%`** (`5.97 → 1.75`, `5.36 → 1.86`, `5.10 → 2.00`), skyline seam pops by **`50–55%`**, and overall ground boil by **`44%`** (`1.23 → 0.69`), at identical Pass-3 window count (`10×22t`, `401s`, `0` graph breaks).
    - `fast_patch.py` (`_H3SequentialContextHandler` + `SAMPLER_SAMPLE` carry wrapper) & `hourglass_nodes.py`: Enabled native H3 head-held sequential carry (`sequential_steps=1, sequential_carry=7` = `22f` `mask=0` continuation) across multi-window Pass-3 HD runs while keeping carried `mask=0` anchor frames 100% uncompressed native 1080p pixels (`compress_frozen_context` Pass-2 only). Verified live on `vader_vs_batman_10s_1080p_CARRY_00001_.mp4` (`10×22t`, `0` graph breaks, `0` OOMs): completely eliminated cross-window detail morphing — neon signs (`NS | DC`, `S3W`, `NSL`), Darth Vader's 4 chest buttons + 3 top bars, and Batman's utility belt stayed locked across all 10 ContextWindows (`f010 → f232`) with zero contrast drift or quality loss.
    - `workflows/06` & `07`: Switched Node `81` to `Pi-H3 1.5 @ 1.0 [pass1_and_pass2]` + `Silver DARE-TIES v3.1 @ 0.85 [pass3_only]` and Node `54` (`★ YOUR LoRAs`) slot 1 to `pass1_and_pass2`, completely eliminating red lightsaber dots, cheek/chest/belt speckles, and overbake.
    - `helpers.py` / `temporal_nodes.py`: Auto-prefer `TaoMate-RefVSR` for `spatial_scale > 2.05` (`1080p`, matching raw Pass-1 temporal stability `accel 1.99` vs `1.95`) while keeping `H3-Causal` #1 for `<= 2.05` (`768p`).
    - `hourglass_nodes.py` / `motion.py`: Auto-gated `auto_pass2_and_3` Pass 2 (`>=24K` tokens or `ContextWindows`), plus calm-safe per-token `q975` smear peak & `4×`-adjacent ramp-up guard.
- **7.3s (`175f`) True 1080p (`1920×1088`) Photoreal + 90s Anime Background-Instability Audit & Pass-3 Sigma Fix (`turbo_1step_hd: [0.72, 0.0] → [0.58, 0.0]`):**
  - **Root-Cause Isolation (`P1` vs `P2` vs `TaoMateRaw` vs `P3` on identical seeds `77101` photoreal & `77202` anime):** Pass 1 (`832×480`), Pass 2 (`auto_adaptive_4x`), and raw `TaoMate-RefVSR 2.3×` were **100% rock-solid** on both clips (zero background crawling, zero anime sign enlargement). The instability came exclusively from Pass 3's leftover `shift=6` `sigma = 0.72` (`72%` random noise, only `28%` signal kept), which caused Pass 3 to hallucinate shimmering branches over distant photoreal windows, flip left-wall plaster/brick texture across ContextWindows (`f114 → f120 → f156`), and enlarge/rewrite the anime doorway sign inside `4×`-dilated Window 5 (`f114`).
  - **Controlled Pass-3 Sweep at True 1:1 1080p:**
    - `TaoMate 2.3× + Silver DARE-TIES @ 0.85, s=0.45`: `100%` locked stability (`P2_MAE 9.60`), but too soft (`u = 0.064` at `shift=12` under-denoises `TaoMateRaw`).
    - `TaoMate 2.3× + TaoMate-RefVSR-1550-raw-PCA-r16 @ 1.0, s=0.45`: `100%` locked stability (`P2_MAE 15.61`), but visibly softer/airbrushed on 1:1 skin & distant buildings.
    - `H3-Causal 2.3× + Silver DARE-TIES @ 0.85, s=0.55`: Out-of-distribution at `2.3×` — crunchy/mottled skin and `2×` higher left-wall flicker (`LW_acc 2.40` vs `1.21–1.43`), confirming `TaoMate-RefVSR` is the right `>2.05×` upscaler.
    - `TaoMate 2.3× + Silver DARE-TIES @ 0.85, s=0.58`: Fixed the high-sigma spiderwebs/flips and anime sign enlargement, **but** consecutive-frame (`f148–f155`) isolation (`P1` vs `P2 HG OFF/ON` vs `TaoMateRaw` vs `P3 HG OFF`) exposed that `TaoMate-RefVSR-upsampler` itself produces out-of-distribution `2.3×` checkerboard wall ripples, barcode window ringing, and snake-wiggling vertical lines (`TaoMateRaw 1080p LW_boil = 5.58, p90 = 11.75`) before Pass-3 sampling even runs (Temporal Hourglass was completely innocent: `P3 HG_ON 3.56` vs `HG_OFF 3.60`).
    - **Native MIT `LBH 2D` (`minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors`, `LBH2DSpatialLatentUpscaler`) + `Silver DARE-TIES @ 0.85, s=0.58` (FINAL WINNER):** Added bit-exact (`max_abs_diff = 0.00000000`) `LBH2DSpatialLatentUpscaler` in `temporal_checkpoint.py` (`LATENTS_MEAN/STD` norm, bidirectional `k=5` `Conv1d`, exact `±24`-frame halo chunking) + `helpers.py` `auto` preference (`LBH 2D` `#1` for `>2.05×` 1080p+, `H3-Causal` `#1` for `<=2.05×` 768p). Completely eliminated `TaoMate`'s checkerboard wall ripple, oily cheek clipping, and `f148–f155` snake-wiggling cable (`LW_boil 3.40 → 3.03`, `DW_boil 11.00 → 9.76`, `P1_MAE 20.28 → 18.57`) and on 90s anime removed cel ringing halos while cutting `late_plaque_boil 7.77 → 6.86` with crisp kanji & zero enlargement.
  - Updated `temporal_nodes.py` (`turbo_1step_hd = [0.58, 0.0]`, preserved `turbo_1step_hd_strong = [0.72, 0.0]`, added `turbo_2step_hd_stable = [0.58, 0.30, 0.0]`).
- **Fidelity V2 Upgrade Suite (`feat/fidelity-v2`, Live RTX 4060 8 GB A/B Benchmarks + 2× Nearest-Neighbor Visual Audits across Photoreal 768p, 90s Cel Anime 768p, and True 1080p):**
  - **1. CrispVAE All-in-One INT8 (`ComfyUI-H3-CrispVAE` + `minimax_h3_crispvae_enc_int8_convrot.safetensors`, PROMOTED TO DEFAULT in `06` & `07`):**
    - Integrated native `CrispVAEWrapper` unwrapping into `MiniMaxH3TemporalVAEDecode` (`temporal_nodes.py`), computing clip-wide `ContentAnchor2D` once across chunked 8 GB decodes (via `anchor.forward` reuse) and evicting `MiniMaxH3CrispVideoVAE` in `fast_patch.py`.
    - **Live 8 GB Results (bit-identical Pass-3 latents):** Uses **less** staged VRAM than Sol-H3 (`1593 MB` vs `1895 MB`, `-16%`), zero color drift (`dRGB=[0.07, -0.10, 0.28]`), reduces highlight clipping (`1.24% → 0.75%`), and boosts fine detail at 2× zoom across every test: Photoreal `768p` (`Lap 273.4 → 313.0` `+14.5%`, decode `+2.9s`), Anime `87t 768p` (`Lap 152.5 → 161.6`, chunked decode `+8.0s`), and true `1080p` `87t` (`177,480` tokens, `Lap 58.0 → 61.5`, `0` OOMs, `0` chunk seams on `f80..f87`).
  - **2. Guidance-Free `FreSca` (`MiniMaxH3Pass3FreqAnchor`, PROMOTED TO DEFAULT ON PASS 3 in `06` & `07`):**
    - 2D radial Butterworth FFT split of Pass-3 `x0_hat - x_in` (`low_scale=0.50`, `high_scale=1.15`, `cutoff=0.25`, `preserve_norm=True`, `mask==0` carry-safe, ContextWindow-safe, `<1s` overhead across 6 `1080p` windows, `0` extra NFEs, `0` graph breaks).
    - **Live 8 GB Results:** Photoreal `768p` `s=0.58` (`Lap 273.4 → 282.1`; combined with CrispVAE `324.0`, `hi_clip=0.73%`), Anime `768p` (`161.6 → 166.1`), and true `1080p` (`61.5 → 64.9`, `+1s` DiT across 6 carried windows, sharpest kanji brush strokes & eyes with zero boil). **Rejected `s=0.72`:** 2× zoom proved `FreSca` alone cannot suppress `s=0.72` object re-hallucination (street sign & doorway artifacts), keeping Pass 3 at `s=0.58` and setting default `high_scale=1.15` (safer on 768p anime chins than `1.20`).
  - **3. Pass-3 Low-Sigma Detail Band (`2-Step Native / OpenRegenerate-2K Graft`, OPT-IN HERO TOGGLE):**
    - Added `pass3_high_sigma` / `pass3_low_sigma` scopes + `pass3_split_sigma=0.42` in `bypass_lora.py`, `turbo_2step_hd_graft` (`[0.66, 0.30, 0.0]`) & `turbo_2step_hd_stable` (`[0.58, 0.30, 0.0]`) in `temporal_nodes.py`, and 2-step sequential carry in `fast_patch.py`.
    - **Live 8 GB Results (`+~65s` at 768p):** Softened Turbo skin plasticity and reduced background boil (`LeftWall 11.53 → 11.19/11.31`, `DistAlley 9.50 → 8.85/8.84`, `RightSign 4.88 → 4.59/4.73`, `hi_clip 0.67%` with CrispVAE + FreSca + `open_regenerate_2k_refiner @ 0.65`). Kept opt-in (use `turbo_2step_hd_stable` for strict glyph/kanji fidelity).
  - **4. Native Block-28 Face Probe + DIS Optical-Flow Face ROI (`MiniMaxH3FaceROICrop` + `MiniMaxH3FaceROIStitch`, OPT-IN HERO TOOL):**
    - Zero mandatory pip installs (`cv2` DIS flow + pure-NumPy Savitzky-Golay), shot-cut segmentation (`_detect_shot_segments`), per-frame close-up size fade (`frame_weights` -> `0.0` for `>= min_face_px`), Pass-1 audio latent passthrough for lip-sync, and forced Pass-3 routing (`_h3_force_pass_id=3`) so `512×512` face crops polish with `Silver DARE-TIES` instead of `Pi-H3 1.5`.
    - **Live 8 GB Results (`fid_A_4c_faceroi_fixed_768p`, `~45s`):** `f010/f030/f050` close-ups stayed `100%` bit-exact untouched (`max_L1 = 0.0`), while wide-shot small faces (`f082`, `f118`) showed visibly cleaner eyes/brows with zero stitch seams or OOMs.
- **Fidelity V2.1 Zero-NFE Spatial/Temporal Pass-3 & Tight YuNet Face ROI A/B Audit (`feat/fidelity-v2`, Photoreal + 90s Cel Anime at 2× Zoom):**
  - **Idea #1 — Motion-Gated Correlated Pass-3 Noise (`rho=0.30`, REJECTED & REMOVED):** Maintained exact `std=1.0000–1.0003` and `0` graph breaks, but delivered zero pixel boil reduction on Photoreal (`LeftWall 11.86→11.87`, `DistAlley 9.98→10.07`, `RightSign 5.10→5.15`) and negligible change on Anime (`Scroll 0.57→0.56`, Lap `161.3→160.3`) because H3's 5-token non-causal ViT VAE already integrates 17 frames per block. Removed from codebase to keep zero placebo knobs.
  - **Idea #2 — 3D Motion-Gated Bilateral Temporal FreSca (`temporal_stab=0.25`, PROMOTED TO DEFAULT in `06` & `07`):** Stabilizes calm static Pass-3 residual `delta` across same-VAE-phase (`t±5`) + static (`t±1`) neighbors with Block-28 face & motion bypass (`0` extra NFEs, `0` graph breaks). Cut locked-camera Anime scroll boil **`-14.0%` (`0.57/1.38 → 0.49/1.18`)** isolated and **`-12.3%` (`0.57 → 0.50`)** combined, with zero softness at 2× zoom and full safety on handheld Photoreal pans (`87.8s`).
  - **Idea #3 — Two-Stage `Block-28 -> OpenCV YuNet` Tight Face ROI (`face_roi_nodes.py` + `models/h3_probes/face_detection_yunet_2023mar.onnx` 228 KB MIT, KEPT OPT-IN):** Constrains OpenCV 5.0 `FaceDetectorYN` inside Stage-1 Block-28 coarse ROIs (eliminating full-frame background FPs while tightening tracked median wide-shot anime face from **`218 px → 73 px`**, `3×` tighter zoom into `512×512`). Visually inspected at 2× zoom (`v2b_A_3_yunet_faceroi_768p`): `f075`, `f082`, and `f118` became razor-sharp cel portraits strictly better than both baseline and coarse Block-28, with zero seams and untouched close-ups (`~45s` opt-in).
  - **Idea #4 — True Per-Token Spatial Sigma Pass 3 (`bg_sigma_scale=0.84` + `turbo_1step_hd_hero [0.64, 0.0]`, PROMOTED TO DEFAULT in `06` & `07`):** Implemented via `WrappersMP.APPLY_MODEL` using MiniMax-H3's native 3-level `rows_t` AdaLN (bypassing `KSamplerX0Inpaint`'s post-step raw-upscaler alpha-blend so backgrounds get zero raw blur, `0` graph breaks, `0` extra NFEs). Runs faces & active foreground at `s=0.64` and calm backgrounds/signs/scrolls at `s=0.538`: sharper Photoreal forehead/eyes (`f010 49.2→50.6`, `f030 35.2→35.7`) + sharper fast vault + lower `hi_clip` (`0.71%→0.67%`) with locked street sign; on Anime (`v2b_A_final_combined_768p`), cleared the `f118` chin smudge completely while making vertical scroll calligraphy cleaner and sharper than uniform `s=0.58`.
- **Two-Phase Pass-1 Anti-Overbake Shootout + Workflow `08` & `h3-studio` Sync (`feat/fidelity-v2`, Anime + Photoreal at 2× Zoom):**
  - Added `pass1_finish_and_pass2 (P1 sigma <= split + P2)` (`p1_le_and_p2`) scope in `bypass_lora.py` plus fast shift-12 presets `two_phase_piflow_5step` (`[1.0, 0.985, 0.960, 0.8993, 0.6667, 0.0]`, `split_sigma=0.965`) and `two_phase_clean_6step` (`[1.0, 0.985, 0.955, 0.890, 0.760, 0.520, 0.0]`, `split_sigma=0.960`) in `temporal_nodes.py`.
  - **Anime (`Frieren Ref2VA`, `73f`, `1344×768`, seed `42422` vs RTX 5090 20-step BF16 ref):** `A2_TP_Base+Pi5` (`two_phase_piflow_5step`, **`140.15s`** warm, `+14s` vs 4-step) cut highlight clipping **`-42%`** (`hi_clip 0.24% → 0.14%`, `lo_clip 0.09%`), restored Himmel's exact beauty mark + double-gold collar clasp + silver brooch missed by `piflow_4step`, and matched the softer BF16 palette at `2×` resolution with zero overbaking. `A3_TP_Base+LX6` (`two_phase_clean_6step`, `141.40s`) matched RTX 5090 audio highs (`3.0%` vs `0.5%`) with slightly thicker dark ink (`lo_clip 0.15%`).
  - **Photoreal (`Parkour Alley`, `124f`, `1344×768`, Workflow `06` V2.1 Pass 3):** `P2_TP_Base+Pi5` (`two_phase_piflow_5step`, **`228.71s`** warm — **`29s` faster** than `piflow_5step` `257.66s` due to cleaner Pass-1 motion needing fewer dilated Pass-2 blocks) cut highlight clipping **`-62%`** (`0.71% → 0.27%`, `frz=0.0%`, `mod4=1.01×`) and delivered pure Base `DopeRef` cinema staging (barricade placed across the alley, zero blown-out white sky, photographic skin pores/ear rim-light, creamy zero-crunch bokeh) with zero overbaking. `P3_TP_Base+LX6` (`hi_clip 0.03%`, `aud hi 1.5%`) stays available as an opt-in ultra-clean film/audio preset.
  - **Synced Workflows & Recipes:** Promoted `two_phase_piflow_5step` (`split_sigma=0.965`, `pass1_finish_and_pass2`) across Workflows `06`, `07`, `08` and upgraded Workflow `08` + all 5 `/mnt/d/ai/h3-studio/recipes/` (`h3_encode_refpack`, `h3_ultra_pi15`, `h3_refpack_ramp`, `h3_lightx2v_clean`, `h3_pure_base`) to `CrispVAE` (`MiniMaxH3CrispVAELoader`) + `spatial_checkpoint="auto"` + Pass-3 `FreSca/Spatial Sigma` (preserving `h3_lightx2v_clean`'s proven `shift_video=6.0 + er_sde` Pass-1 calibration intact).
- **Fidelity V2.3 — 12-Run Single-Variable 2.0× A/B Quality Audit (`feat/fidelity-v2`, `124f`, `1728×960` `2.0×`, seed `2026121802`, medieval unhelmeted knight + armor + castle courtyard, 2× nearest-neighbor zoom):**
  - Re-audited every single V2–V2.2 toggle in strict 1-variable isolation from a bit-identical cached Pass-1 latent + Block-28 probes (`ab_p1_tp5_probes.safetensors`) to investigate slight facial/armor softness reported at `2.0×` (`1728×960` / `1984×832`).
  - **Confirmed Unconditional Wins (Kept ON by Default):**
    - `CrispVAE` (`02b Sol-H3` → `04 CrispVAE`): `Lap 358.9 → 459.7`, `Face110 476.6 → 530.2`, `Armor075 615.5 → 759.3`, `Wall040 509.9 → 661.9`, `hi=0.01%`, less staged VRAM (`1593 MB` vs `1895 MB`).
    - `Two-Phase 5-Step Pass 1` (`01 piflow_4step` → `02b two_phase_piflow_5step`): cleaner staging/geometry, richer atmosphere, eliminated shadow crush (`lo_clip 3.80% → 2.12%`).
    - `Temporal Hourglass (temporal_phase_pure + Face/Smear Block-28 probes)` (`11 HG OFF` → `12 HG ON`): zero visual loss at 2× zoom (`Lap 475.5 → 475.4`, `Face110 578.2 → 623.3`, `Armor075 777.9 → 787.4`, `Wall040 748.0 → 746.5`), eliminates all `57 → 0` Pass-3 graph breaks, speeds up Pass 3 (`1.07×–1.15×` fewer tokens). Promoted to default ON in `06` & `07`.
    - `H3-Causal` at `<=2.0×` vs `LBH 2D` (`12 H3-Causal` vs `13 LBH 2D` at `2.0×`): `LBH 2D` was dramatically softer at `2.0×` (`Lap 475.4 → 170.4`, `Face110 623.3 → 370.6`, `Wall040 746.5 → 198.3`, `lo 3.53%`), confirming `auto`'s `<=2.05×` `H3-Causal` / `>2.05×` `LBH 2D` threshold is exact.
  - **Caught & Fixed Regressions at `2.0×` (Turned OFF by Default):**
    - **`FreSca (low_scale=0.50, high_scale=1.15, cutoff=0.25)` (`04` → `05` and `11/12` → `08/09`):** At `2.0×` and on medium/close-up subjects, `cutoff=0.25` in latent FFT space cuts directly through facial structure, skin shading, chainmail, and armor; `low_scale=0.50` halved Pass-3 structural refinement, visibly softening/blotching skin & armor (`Face110 530.2 → 415.7` at `0.58`; **`623.3 → 433.9`** at `0.64`; `Armor075 787.4 → 616.9`).
    - **`Spatial Sigma Drop (bg_sigma_scale=0.84` → `hero=0.64 / bg=0.538`):** Even with `face_probe` active, only `1.8%` of tokens received `0.64`, dropping `98.2%` of the frame (armor, hands, weapons, bodies, stone walls) to `0.538` (`delta_rms 0.350 → 0.310`, `Armor075 616.9 → 571.9`, `Wall040 673.8 → 610.8`). Consecutive-frame inspection (`f015 → f035 → f055`) confirmed **uniform `0.64` (`12_Clean064_NoFre_HG`)** had zero extra background morphing or wobble while restoring full razor-sharp 35mm photographic fidelity (`Face110=623.3`, `Armor075=787.4`, `Wall040=746.5`, `hi=0.01%`).
    - **`t_stab=0.25` without `FreSca` damping (`14`: `low=1.0, high=1.0, bg=1.0, t_stab=0.25`):** Retained sharp overall detail (`Lap 477.3`, `Face110 567.1`, `Armor075 784.7`) with slightly calmer static boil (`12.91 → 12.86`), kept available as a clean opt-in for locked-camera anime/text clips.
  - **Updated Defaults (`06`, `07`, `ComfyUI/user/default/workflows/`, and all 4 `h3-studio` video recipes):** Set `MiniMaxH3Pass3FreqAnchor` to `mode="off", low_scale=1.0, high_scale=1.0, bg_sigma_scale=1.0, temporal_stab=0.25` (uniform `turbo_1step_hd_hero [0.64]` + `CrispVAE` + `Two-Phase 5-Step Pass 1` + `Temporal Hourglass temporal_phase_pure` + both Block-28 probes).
- **Regression suite:** `22/22` unit & integration tests passing in `tests/test_temporal_hourglass.py` (`python3 -m unittest discover -s ComfyUI/custom_nodes/h3_latent_4x_tools/tests -p "test_*.py" -v`).
