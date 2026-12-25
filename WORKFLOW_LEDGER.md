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
