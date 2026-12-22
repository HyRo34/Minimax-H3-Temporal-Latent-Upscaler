# MiniMax H3 Temporal Upscaler — Video & Still Comparisons

Each side-by-side comparison aligns the exact same output frame index at 24 fps, keeping the original clip duration and untouched Pass-1 stereo audio. Click any looping preview to open the full-resolution still, or download the MP4 for full playback with audio.

---

## V3 Showcase (Current Release)

### 1. Live-Action Skateboard Kickflip (`16:9` · `4x` De-Smear + `1344x768` HD)

[![Looping skateboard kickflip comparison](v3_demo_kickflip_preview.webp)](v3_demo_kickflip_still.jpg)

[Download MP4 with audio](v3_demo_kickflip.mp4?raw=1) · [Inspect frame 61 still + 1:1 zoom](v3_demo_kickflip_still.jpg) · 124 frames (`5.17s`)

Generated with `05_MiniMax_H3_Ultra_V2.json` (`DopeRef INT8` + `FlashGen` Pass 1/2 + `TaoMate-RefVSR 1.6x` Pass 3). Adaptive detection expanded the three mid-air kickflip blocks to `4x` (`[2, 1, 4, 4, 4, 1, 1, 1]`). Watch frame 61 where raw Pass 1 blurs the rotating board into a double-exposed smear while V3 recovers a crisp black grip-tape deck, wheels, and sneaker laces.

### 2. Live-Action Spinning Bo-Staff (`16:9` · Extreme Weapon Motion)

[![Looping spinning bo-staff comparison](v3_demo_bostaff_preview.webp)](v3_demo_bostaff_still.jpg)

[Download MP4 with audio](v3_demo_bostaff.mp4?raw=1) · [Inspect frames 87 & 95 still](v3_demo_bostaff_still.jpg) · 107 frames (`4.46s`)

Watch frames 87 and 95 as the fighter kicks and spins the staff across his torso. Pass 1 bends and splinters the wooden rod and smears his face, while V3 keeps the staff straight, solid, and clean.

### 3. 2D Anime Aerial Blade Slash (`9:16` Portrait · Multi-Aspect V3)

[![Looping 9:16 portrait anime slash comparison](v3_demo_anime_portrait_preview.webp)](v3_demo_anime_portrait_still.jpg)

[Download MP4 with audio](v3_demo_anime_portrait.mp4?raw=1) · [Inspect frame 36 still](v3_demo_anime_portrait_still.jpg) · 73 frames (`3.04s`)

Demonstrates V3 native `9:16` portrait support (`per-block dilations = [1, 4, 4, 1, 1]`). On frame 36, Pass 1 blurs the sword arm, hilt, hair, and glowing slash while V3 restores clean anime linework, blade edge, and sparks.

---

## Earlier V1 / V2.1 Archive Comparisons

- **Parkour Vault & Flip (V2.1)** [MP4](parkour-live-v21.mp4?raw=1) · [Still](parkour-live-v21.jpg)
- **2D Anime Courtyard Slash (V2.1)** [MP4](anime-courtyard-v21.mp4?raw=1) · [Still](anime-courtyard-v21.jpg)
- **Backflip Spatial + Temporal (V1)** [MP4](backflip-spatial-temporal.mp4?raw=1) · [Still](backflip-spatial-temporal.jpg)
- **Basketball Pixel De-RoPE vs Latent (V1)** [MP4](basketball-pixel-vs-latent.mp4?raw=1) · [Still](basketball-pixel-vs-latent.jpg)
- **Anime Slash Auto 2x vs Adaptive (V1)** [MP4](anime-slash-adaptive.mp4?raw=1) · [Still](anime-slash-adaptive.jpg)
