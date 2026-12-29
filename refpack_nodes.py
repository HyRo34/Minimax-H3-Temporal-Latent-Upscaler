"""Dual-Res Pre-Encoded RefPacks & Smart Cache for MiniMax H3.

Compatible with BExplains/ComfyUI-MiniMax-H3-RefPacks v1 `.safetensors` format
(MIT License, see LICENSES/REFPACKS-MIT.txt), extended with optional Dual-Res
Pass-3 HD image latent caching so both Pass 1 (480p) and Pass 3 (768p/1088p)
achieve 0.00s Video/Audio VAE reference encoding with pixel-identical fidelity.
"""
from collections import OrderedDict
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import time

import folder_paths
import node_helpers
import safetensors.torch
import torch
from comfy import model_management
from comfy_api.latest import io

from .helpers import CATEGORY

REFPACK_TYPE = "H3_REFPACK"
FORMAT = "bexplains_refpack"
VERSION = 1
_MEM_CACHE_MAX = 16
_MEM_CACHE = OrderedDict()


def _refpack_dirs():
    base = Path(folder_paths.models_dir)
    dirs = [base / "h3_refpacks", base / "refpacks"]
    return dirs


def _primary_refpack_dir():
    d = Path(folder_paths.models_dir) / "h3_refpacks"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _list_refpack_files():
    found = []
    seen = set()
    for d in _refpack_dirs():
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.safetensors")):
            rel = str(p.relative_to(d)).replace("\\", "/")
            tag = f"{d.name}/{rel}"
            if tag not in seen:
                seen.add(tag)
                found.append(tag)
    return ["(none)", *found]


def _resolve_refpack_path(selection):
    if not selection or selection.startswith("("):
        return None
    raw = str(selection).strip()
    if "\x00" in raw or ".." in Path(raw.replace("\\", "/")).parts:
        logging.warning("[MiniMaxH3 RefPack] Rejected unsafe refpack path: %r", raw)
        return None
    allowed_dirs = [d.resolve() for d in _refpack_dirs()]

    def _is_safe(p):
        try:
            rp = p.resolve()
            return rp.is_file() and any(rp.is_relative_to(ad) for ad in allowed_dirs)
        except (OSError, ValueError):
            return False

    base = Path(folder_paths.models_dir)
    cand = base / raw
    if _is_safe(cand):
        return cand
    for d in _refpack_dirs():
        c2 = d / raw
        if _is_safe(c2):
            return c2
    return None


def _fast_tensor_hash(t):
    h = hashlib.sha1()
    t_cpu = t.detach().cpu().contiguous()
    h.update(str(tuple(t_cpu.shape)).encode("ascii"))
    h.update(str(t_cpu.dtype).encode("ascii"))
    n = t_cpu.numel()
    if n <= 65536:
        h.update(t_cpu.view(torch.uint8).numpy().tobytes())
    else:
        flat = t_cpu.reshape(-1)
        step = max(1, n // 4096)
        h.update(flat[::step].contiguous().view(torch.uint8).numpy().tobytes())
        h.update(flat[-1024:].contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _resize_area(frames, megapixels, short_edge=2048):
    from comfy_extras.nodes_minimax_h3 import _resize
    h, w = int(frames.shape[1]), int(frames.shape[2])
    scale = min(1.0, math.sqrt(float(megapixels) * 1_000_000.0 / max(1, w * h)))
    if short_edge is not None:
        scale = min(scale, float(short_edge) / max(1, min(w, h)))
    tw = max(32, round(w * scale / 32) * 32)
    th = max(32, round(h * scale / 32) * 32)
    return _resize(frames[..., :3], tw, th, "disabled"), tw, th


def _save_refpack_safetensors(pack, out_path):
    tensors = {}
    meta_entries = []
    for idx, e in enumerate(pack["entries"]):
        me = {k: v for k, v in e.items() if not torch.is_tensor(v)}
        if torch.is_tensor(e.get("latent")):
            k = f"entry_{idx}_latent"
            tensors[k] = e["latent"].detach().cpu().contiguous()
            me["latent_key"] = k
        if torch.is_tensor(e.get("hd_latent")):
            k = f"entry_{idx}_hd_latent"
            tensors[k] = e["hd_latent"].detach().cpu().contiguous()
            me["hd_latent_key"] = k
        if torch.is_tensor(e.get("vision")):
            k = f"entry_{idx}_vision"
            tensors[k] = e["vision"].detach().cpu().to(torch.float16).contiguous()
            me["vision_key"] = k
        if torch.is_tensor(e.get("audio_latent")):
            k = f"entry_{idx}_audio_latent"
            tensors[k] = e["audio_latent"].detach().cpu().contiguous()
            me["audio_latent_key"] = k
        meta_entries.append(me)
    header = {
        "format": FORMAT,
        "version": str(VERSION),
        "name": str(pack.get("name", "refpack")),
        "target": str(pack.get("target", "h3_video")),
        "role": str(pack.get("role", "character")),
        "entries": json.dumps(meta_entries),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file(tensors, str(out_path), metadata=header)


def _load_refpack_safetensors(path):
    with safetensors.safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        tensors = {k: f.get_tensor(k) for k in f.keys()}

    # Support both our format and BExplains v1 `.safetensors` format transparently.
    if "entries" in meta:
        meta_entries = json.loads(meta["entries"])
        entries = []
        for me in meta_entries:
            e = {k: v for k, v in me.items() if not k.endswith("_key")}
            if "latent_key" in me and me["latent_key"] in tensors:
                e["latent"] = tensors[me["latent_key"]]
            if "hd_latent_key" in me and me["hd_latent_key"] in tensors:
                e["hd_latent"] = tensors[me["hd_latent_key"]]
            if "vision_key" in me and me["vision_key"] in tensors:
                e["vision"] = tensors[me["vision_key"]].float()
            if "audio_latent_key" in me and me["audio_latent_key"] in tensors:
                e["audio_latent"] = tensors[me["audio_latent_key"]]
            entries.append(e)
        return {
            "format": meta.get("format", FORMAT),
            "version": int(meta.get("version", VERSION)),
            "name": meta.get("name", path.stem),
            "target": meta.get("target", "h3_video"),
            "role": meta.get("role", "character"),
            "entries": entries,
            "source_path": str(path),
        }

    # Fallback for BExplains v1 manifest JSON stored under "manifest" / "refpack".
    manifest_raw = meta.get("manifest") or meta.get("refpack") or meta.get("metadata")
    if manifest_raw:
        manifest = json.loads(manifest_raw)
        entries = []
        for idx, me in enumerate(manifest.get("entries", [])):
            e = dict(me)
            for field in ("latent", "vision", "audio_latent", "hd_latent"):
                for cand in (me.get(f"{field}_key"), f"entries.{idx}.{field}", f"entry_{idx}_{field}", f"{idx}.{field}"):
                    if cand and cand in tensors:
                        e[field] = tensors[cand].float() if field == "vision" else tensors[cand]
                        break
            entries.append(e)
        return {
            "format": manifest.get("format", FORMAT),
            "version": int(manifest.get("version", VERSION)),
            "name": manifest.get("name", path.stem),
            "target": manifest.get("target", "h3_video"),
            "role": manifest.get("role", "character"),
            "entries": entries,
            "source_path": str(path),
        }

    raise ValueError(f"Unrecognized RefPack safetensors metadata in {path.name}.")


def _merge_packs(pack_a, pack_b):
    if pack_a is None:
        return pack_b
    if pack_b is None:
        return pack_a
    return {
        "format": FORMAT,
        "version": VERSION,
        "name": f"{pack_a.get('name', 'a')}+{pack_b.get('name', 'b')}",
        "target": "h3_video",
        "role": "composite",
        "entries": list(pack_a.get("entries", [])) + list(pack_b.get("entries", [])),
    }


class MiniMaxH3RefPackEncode(io.ComfyNode):
    """Encode images, video, and audio into a Dual-Res (Pass 1 + Pass 3 HD) cached RefPack."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3RefPackEncode",
            display_name="MiniMax H3 RefPack Encode (Dual-Res Cache)",
            category=CATEGORY,
            description=(
                "Pre-encodes <Picture>, <Video>, and <Audio> references ONCE in a single VAE load, "
                "storing BOTH Pass-1 draft latents AND Pass-3 HD latents (~1.03 MP) plus native RGB "
                "vision frames. Cached in RAM by content hash (0.00s on repeat seeds/prompt tweaks) "
                "and optionally saved as a reusable .safetensors RefPack."
            ),
            inputs=[
                io.Vae.Input("video_vae"),
                io.String.Input("pack_name", default="my_refpack", tooltip="Name for this RefPack (and filename if save_to_disk=True)."),
                io.Combo.Input(
                    "role",
                    options=["character", "location", "outfit", "item", "motion", "audio", "mixed"],
                    default="character",
                    tooltip="Semantic role used when resolving <Character 1> / <Location 1> aliases.",
                ),
                io.Float.Input(
                    "draft_megapixels",
                    default=0.40,
                    min=0.10,
                    max=2.0,
                    step=0.05,
                    tooltip="Pass-1 reference pixel area in MP (0.40 matches 832x480 Ultra V2.1; 0.26 matches 672x384).",
                ),
                io.Float.Input(
                    "hd_megapixels",
                    default=1.03,
                    min=0.40,
                    max=2.20,
                    step=0.05,
                    tooltip="Pass-3 HD cached reference area in MP (1.03 matches 1344x768).",
                ),
                io.Boolean.Input("encode_hd_cache", default=True, tooltip="Also pre-encode HD Pass-3 ref latents in the same single VAE load so Pass 3 skips VAE reload (0.00s)."),
                io.Boolean.Input("save_to_disk", default=False, tooltip="Save pack to ComfyUI/models/h3_refpacks/<pack_name>.safetensors for reuse across sessions."),
                io.Boolean.Input("overwrite", default=False, tooltip="Overwrite an existing disk RefPack of the same name."),
                io.Vae.Input("audio_vae", optional=True, tooltip="Optional H3 Audio VAE for audio references or video soundtracks."),
                io.Image.Input("image_1", optional=True, tooltip="Reference image 1 (<Picture 1>)."),
                io.Image.Input("image_2", optional=True, tooltip="Reference image 2 (<Picture 2>)."),
                io.Image.Input("image_3", optional=True, tooltip="Reference image 3 (<Picture 3>)."),
                io.Image.Input("video_frames", optional=True, tooltip="Optional reference video frames (<Video 1>)."),
                io.Float.Input("video_fps", default=24.0, min=1.0, max=120.0, step=0.5, optional=True),
                io.Audio.Input("audio_ref", optional=True, tooltip="Optional standalone reference audio (<Audio 1>) or soundtrack for video_frames."),
                io.Custom(REFPACK_TYPE).Input("merge_pack", optional=True, tooltip="Optional upstream RefPack to chain/combine with this pack."),
            ],
            outputs=[
                io.Custom(REFPACK_TYPE).Output(display_name="refpack"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        video_vae,
        pack_name="my_refpack",
        role="character",
        draft_megapixels=0.40,
        hd_megapixels=1.03,
        encode_hd_cache=True,
        save_to_disk=False,
        overwrite=False,
        audio_vae=None,
        image_1=None,
        image_2=None,
        image_3=None,
        video_frames=None,
        video_fps=24.0,
        audio_ref=None,
        merge_pack=None,
    ) -> io.NodeOutput:
        t0 = time.perf_counter()
        images = [img for img in (image_1, image_2, image_3) if img is not None]
        if not images and video_frames is None and audio_ref is None:
            if merge_pack is not None:
                return io.NodeOutput(merge_pack, "Passed through upstream RefPack (no new media connected).")
            raise ValueError("Connect at least one image, video_frames, audio_ref, or merge_pack.")

        # Build content fingerprint for zero-cost RAM cache hits.
        fp = hashlib.sha1()
        fp.update(f"v1|{role}|{draft_megapixels:.3f}|{hd_megapixels:.3f}|{int(encode_hd_cache)}|{id(video_vae)}|{id(audio_vae)}".encode())
        for img in images:
            fp.update(_fast_tensor_hash(img[:1]).encode())
        if video_frames is not None:
            fp.update(f"vid:{video_fps:.2f}".encode())
            fp.update(_fast_tensor_hash(video_frames).encode())
        if audio_ref is not None and isinstance(audio_ref, dict) and torch.is_tensor(audio_ref.get("waveform")):
            fp.update(f"aud:{audio_ref.get('sample_rate', 0)}".encode())
            fp.update(_fast_tensor_hash(audio_ref["waveform"]).encode())
        cache_key = fp.hexdigest()

        cached = _MEM_CACHE.get(cache_key)
        cache_hit = cached is not None
        if cache_hit:
            _MEM_CACHE.move_to_end(cache_key)
            pack = cached
        else:
            entries = []
            vae_used = False
            aud_vae_used = False
            try:
                for img_idx, img in enumerate(images):
                    draft_px, dw, dh = _resize_area(img[:1], draft_megapixels, short_edge=2048)
                    z_draft = video_vae.encode(draft_px).detach().cpu().contiguous()
                    vae_used = True
                    entry = {
                        "kind": "image",
                        "role": role,
                        "name": f"{pack_name}_{img_idx + 1}",
                        "latent": z_draft,
                        "latent_h": dh // 16,
                        "latent_w": dw // 16,
                        # fp16-quantized roundtrip so RAM-cached and disk-loaded RefPacks share identical Vision Cache hashes.
                        "vision": draft_px[..., :3].detach().cpu().to(torch.float16).float().contiguous(),
                    }
                    if encode_hd_cache and float(hd_megapixels) > float(draft_megapixels) + 0.05:
                        hd_px, hw, hh = _resize_area(img[:1], hd_megapixels, short_edge=2048)
                        if (hh // 16) * (hw // 16) > (dh // 16) * (dw // 16):
                            entry["hd_latent"] = video_vae.encode(hd_px).detach().cpu().contiguous()
                            entry["hd_latent_h"] = hh // 16
                            entry["hd_latent_w"] = hw // 16
                    entries.append(entry)

                if video_frames is not None:
                    n = max(5, round(video_frames.shape[0] * 24.0 / float(video_fps)))
                    idx_map = (torch.arange(n, device=video_frames.device) * float(video_fps) / 24.0).floor().long().clamp(max=video_frames.shape[0] - 1)
                    vf = video_frames[idx_map]
                    while n % 17 != 5:
                        n -= 1
                    n = max(5, n)
                    vf = vf[:n]
                    v_px, vw, vh = _resize_area(vf, max(draft_megapixels, 0.40), short_edge=768)
                    z_vid = video_vae.encode(v_px).detach().cpu().contiguous()
                    vae_used = True
                    sample_idx = list(range(0, n, 12))
                    v_entry = {
                        "kind": "video",
                        "role": "motion" if role == "character" else role,
                        "name": f"{pack_name}_video",
                        "latent": z_vid,
                        "latent_t": int(z_vid.shape[2]),
                        "latent_h": vh // 16,
                        "latent_w": vw // 16,
                        "frame_count": n,
                        "vision": v_px[sample_idx][..., :3].detach().cpu().to(torch.float16).float().contiguous(),
                        "timestamps": [i / 24.0 for i in sample_idx],
                    }
                    if audio_ref is not None and audio_vae is not None:
                        from comfy_extras.nodes_minimax_h3 import _encode_ref_audio
                        az, alen = _encode_ref_audio(audio_vae, audio_ref)
                        aud_vae_used = True
                        v_entry["kind"] = "video_audio"
                        v_entry["audio_latent"] = az.detach().cpu().contiguous()
                        v_entry["ref_audio_t"] = int(alen)
                    entries.append(v_entry)
                elif audio_ref is not None:
                    if audio_vae is None:
                        raise ValueError("audio_vae is required to encode standalone audio_ref.")
                    from comfy_extras.nodes_minimax_h3 import _encode_ref_audio
                    az, alen = _encode_ref_audio(audio_vae, audio_ref)
                    aud_vae_used = True
                    entries.append({
                        "kind": "audio",
                        "role": "audio",
                        "name": f"{pack_name}_audio",
                        "audio_latent": az.detach().cpu().contiguous(),
                        "ref_audio_t": int(alen),
                    })
            finally:
                if vae_used and hasattr(video_vae, "patcher"):
                    model_management.unload_model_and_clones(video_vae.patcher)
                if aud_vae_used and audio_vae is not None and hasattr(audio_vae, "patcher"):
                    model_management.unload_model_and_clones(audio_vae.patcher)
                if vae_used or aud_vae_used:
                    model_management.soft_empty_cache()

            pack = {
                "format": FORMAT,
                "version": VERSION,
                "name": str(pack_name),
                "target": "h3_video",
                "role": str(role),
                "entries": entries,
            }
            _MEM_CACHE[cache_key] = pack
            _MEM_CACHE.move_to_end(cache_key)
            while len(_MEM_CACHE) > _MEM_CACHE_MAX:
                _MEM_CACHE.popitem(last=False)

        saved_msg = ""
        if save_to_disk:
            safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(pack_name).strip() or "refpack").strip("._-") or "refpack"
            if not safe_name.endswith(".safetensors"):
                safe_name += ".safetensors"
            primary_dir = _primary_refpack_dir()
            out_path = primary_dir / safe_name
            if not out_path.resolve().is_relative_to(primary_dir.resolve()):
                raise ValueError(f"Unsafe RefPack filename: {pack_name!r}")
            if out_path.exists() and not overwrite:
                saved_msg = f" | Disk exists (skipped overwrite): {out_path.name}"
            else:
                _save_refpack_safetensors(pack, out_path)
                saved_msg = f" | Saved: models/h3_refpacks/{out_path.name}"

        merged = _merge_packs(merge_pack, pack)
        dt = time.perf_counter() - t0
        hd_cnt = sum(1 for e in merged["entries"] if torch.is_tensor(e.get("hd_latent")))
        report = (
            f"RefPack '{merged['name']}': {len(merged['entries'])} entry(s) "
            f"({hd_cnt} Dual-Res HD cached) | {'RAM CACHE HIT' if cache_hit else 'ENCODED'} in {dt:.2f}s{saved_msg}"
        )
        logging.info("[MiniMaxH3 RefPack] %s", report)
        return io.NodeOutput(merged, report)


class MiniMaxH3RefPackLoad(io.ComfyNode):
    """Load a saved .safetensors RefPack (supports both Dual-Res H3 RefPacks and BExplains v1 RefPacks)."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3RefPackLoad",
            display_name="MiniMax H3 RefPack Load",
            category=CATEGORY,
            description="Loads a pre-encoded .safetensors RefPack from models/h3_refpacks or models/refpacks (0.00s VAE cost). Chain via merge_pack to combine character + location + voice packs.",
            inputs=[
                io.Combo.Input("refpack_file", options=_list_refpack_files()),
                io.Custom(REFPACK_TYPE).Input("merge_pack", optional=True, tooltip="Optional upstream RefPack to combine with this pack."),
            ],
            outputs=[
                io.Custom(REFPACK_TYPE).Output(display_name="refpack"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(cls, refpack_file, merge_pack=None) -> io.NodeOutput:
        t0 = time.perf_counter()
        path = _resolve_refpack_path(refpack_file)
        if path is None:
            if merge_pack is not None:
                return io.NodeOutput(merge_pack, "No disk file selected; passed through upstream RefPack.")
            raise FileNotFoundError(f"RefPack file not found: {refpack_file}")
        pack = _load_refpack_safetensors(path)
        merged = _merge_packs(merge_pack, pack)
        dt = time.perf_counter() - t0
        hd_cnt = sum(1 for e in merged["entries"] if torch.is_tensor(e.get("hd_latent")))
        report = f"Loaded '{path.name}': {len(merged['entries'])} entry(s) ({hd_cnt} HD cached) in {dt:.2f}s"
        logging.info("[MiniMaxH3 RefPack] %s", report)
        return io.NodeOutput(merged, report)


class MiniMaxH3RefPackCondition(io.ComfyNode):
    """Bind a pre-encoded RefPack into native MiniMax H3 conditioning with ZERO VAE execution."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3RefPackCondition",
            display_name="MiniMax H3 RefPack to Video (Zero-VAE)",
            category=CATEGORY,
            description=(
                "Drop-in partner to MiniMax H3 Reference to Video that consumes a pre-encoded RefPack "
                "(0.00s Video/Audio VAE cost on Pass 1 AND 0.00s HD ref re-encoding on Pass 3). "
                "Resolves optional <Character n> / <Location n> / <Outfit n> aliases and supports "
                "optional 360-degree equirectangular panorama location prompting."
            ),
            inputs=[
                io.Clip.Input("clip"),
                io.Custom(REFPACK_TYPE).Input("refpack"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("width", default=832, min=32, max=4096, step=32),
                io.Int.Input("height", default=480, min=32, max=4096, step=32),
                io.Int.Input("length", default=124, min=5, max=3600, step=17),
                io.Boolean.Input("resolve_role_aliases", default=True, tooltip="Automatically map <Character 1>, <Location 1>, <Outfit 1>, <Motion 1>, <Audio 1> to exact <Picture i>/<Video k>/<Audio j> tags."),
                io.Int.Input("panorama_picture_index", default=0, min=0, max=9, step=1, optional=True, tooltip="If >0 (e.g. 3 for <Picture 3>), prepends equirectangular 360-degree room reprojection guidance for that Picture slot (0 = off)."),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Latent.Output(display_name="latent"),
                io.String.Output(display_name="reference_map"),
            ],
        )

    @classmethod
    def execute(
        cls,
        clip,
        refpack,
        prompt,
        width=832,
        height=480,
        length=124,
        resolve_role_aliases=True,
        panorama_picture_index=0,
    ) -> io.NodeOutput:
        from comfy_extras.nodes_minimax_h3 import _empty_av_latent

        t0 = time.perf_counter()
        latent, frame_count = _empty_av_latent(width, height, length)
        entries = list((refpack or {}).get("entries", []))
        if not entries:
            raise ValueError("RefPack contains no reference entries.")

        # Native H3 order: images -> videos (with soundtrack) -> standalone audio.
        ordered = (
            [e for e in entries if e.get("kind") == "image"]
            + [e for e in entries if e.get("kind") in ("video", "video_audio")]
            + [e for e in entries if e.get("kind") == "audio"]
        )

        ref_items = []
        ref_blocks = []
        hd_img_refs = {}
        role_counters = {}
        alias_map = {}
        map_lines = []
        pic_idx = 0
        vid_idx = 0
        aud_idx = 0

        for e in ordered:
            kind = e["kind"]
            role = str(e.get("role", "character")).lower()
            if kind == "image":
                pic_idx += 1
                tag = f"<Picture {pic_idx}>"
                role_counters[role] = role_counters.get(role, 0) + 1
                alias_map[f"<{role.title()} {role_counters[role]}>"] = tag
                ref_items.append({"type": "image", "data": e["vision"]})
                z = e["latent"]
                ref_blocks.append({
                    "kind": "image",
                    "latent_h": int(z.shape[3]),
                    "latent_w": int(z.shape[4]),
                    "latent": z,
                })
                if torch.is_tensor(e.get("hd_latent")):
                    zhd = e["hd_latent"]
                    hd_img_refs[pic_idx - 1] = (zhd, int(zhd.shape[3]), int(zhd.shape[4]))
                map_lines.append(
                    f"{tag} ({role}, {e.get('name', '')}) draft={z.shape[4]*16}x{z.shape[3]*16}"
                    + (f" hd={zhd.shape[4]*16}x{zhd.shape[3]*16}" if (pic_idx - 1) in hd_img_refs else "")
                )
            elif kind in ("video", "video_audio"):
                z = e["latent"]
                # Native leading-window slice on 17k+5 grid if ref video is longer than target length.
                src_frames = int(e.get("frame_count", ((z.shape[2] - 2) // 5) * 17 + 5))
                vis = e["vision"]
                ts = list(e.get("timestamps", [i * 0.5 for i in range(vis.shape[0])]))
                if src_frames > frame_count:
                    kept_t = 2 + ((frame_count - 5) // 17) * 5
                    z = z[:, :, :kept_t].contiguous()
                    kept_vis = [i for i, t_val in enumerate(ts) if float(t_val) < frame_count / 24.0] or [0]
                    vis = vis[kept_vis].contiguous()
                    ts = [ts[i] for i in kept_vis]
                audio_latent = e.get("audio_latent")
                ref_audio_t = int(e.get("ref_audio_t", 0) or 0)
                if audio_latent is not None and ref_audio_t > 0:
                    aud_idx += 1
                    ref_items.append({"type": "audio"})
                vid_idx += 1
                tag = f"<Video {vid_idx}>"
                role_counters["motion"] = role_counters.get("motion", 0) + 1
                alias_map[f"<Motion {role_counters['motion']}>"] = tag
                ref_items.append({"type": "video", "data": vis, "timestamps": ts})
                ref_blocks.append({
                    "kind": "video_audio" if (audio_latent is not None and ref_audio_t > 0) else "video",
                    "latent_t": int(z.shape[2]),
                    "latent_h": int(z.shape[3]),
                    "latent_w": int(z.shape[4]),
                    "ref_audio_t": ref_audio_t,
                    "latent": z,
                    "audio_latent": audio_latent,
                })
                map_lines.append(f"{tag} ({e.get('name', '')}) {z.shape[4]*16}x{z.shape[3]*16}x{z.shape[2]}t")
            elif kind == "audio":
                aud_idx += 1
                tag = f"<Audio {aud_idx}>"
                role_counters["audio"] = role_counters.get("audio", 0) + 1
                alias_map[f"<Audio {role_counters['audio']}>"] = tag
                ref_items.append({"type": "audio"})
                ref_blocks.append({
                    "kind": "audio",
                    "ref_audio_t": int(e["ref_audio_t"]),
                    "audio_latent": e["audio_latent"],
                })
                map_lines.append(f"{tag} ({e.get('name', '')}) t={e['ref_audio_t']}")

        final_prompt = str(prompt)
        if resolve_role_aliases and alias_map:
            for alias, canonical in alias_map.items():
                final_prompt = re.sub(re.escape(alias), canonical, final_prompt, flags=re.IGNORECASE)

        if int(panorama_picture_index or 0) > 0:
            p_tag = f"<Picture {int(panorama_picture_index)}>"
            pano_prefix = (
                f"{p_tag} is a single equirectangular 360-degree photograph of the physical location enclosing the camera; "
                "its left and right edges meet continuously. Reproject each shot through a normal rectilinear camera lens "
                "with straight verticals, natural parallax, changing occlusion, and consistent furnishings and lighting.\n"
            )
            if "equirectangular 360-degree" not in final_prompt.lower():
                final_prompt = pano_prefix + final_prompt

        tokens = clip.tokenize(final_prompt, minimax_ref_items=ref_items)
        cond = clip.encode_from_tokens_scheduled(tokens)
        extra_cond = {"minimax_refs": ref_blocks}
        if hd_img_refs:
            extra_cond["minimax_hd_refs"] = hd_img_refs
        cond = node_helpers.conditioning_set_values(cond, extra_cond)
        dt = time.perf_counter() - t0
        summary = "\n".join(map_lines) + f"\nEncoded prompt + bound {len(ref_blocks)} cached ref(s) ({len(hd_img_refs)} HD) with 0 VAE calls in {dt:.2f}s."
        logging.info("[MiniMaxH3 RefPack] %s", summary.replace("\n", " | "))
        return io.NodeOutput(cond, latent, summary)
