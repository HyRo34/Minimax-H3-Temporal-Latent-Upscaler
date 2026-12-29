"""Disk-bounded Pass-1 AV latent cache nodes for instant 768p HD / AudioRefine promotion."""
import logging
import os
import re
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

import comfy.nested_tensor
import folder_paths
from comfy_api.latest import io

from .helpers import CATEGORY
from . import probes as _probes
from . import bypass_lora as _bypass_lora

CACHE_SUBDIR = "h3_latent_cache"


def _cache_dir() -> Path:
    base = Path(folder_paths.get_temp_directory()) / CACHE_SUBDIR
    base.mkdir(parents=True, exist_ok=True)
    return base


def _sanitize_key(key: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(key or "").strip())
    cleaned = cleaned.strip("._-")
    if cleaned.endswith(".safetensors"):
        cleaned = cleaned[:-12]
    return cleaned[:96]


def _prune_cache(cache_dir: Path, keep_name: str, max_files: int, max_mb: int) -> int:
    files = []
    for p in cache_dir.glob("*.safetensors"):
        try:
            st = p.stat()
            files.append((st.st_mtime, st.st_size, p))
        except OSError:
            continue
    # Newest first
    files.sort(key=lambda x: x[0], reverse=True)
    max_bytes = max(10, int(max_mb)) * 1024 * 1024
    limit_n = max(1, int(max_files))
    kept_bytes = 0
    kept_count = 0
    removed = 0
    for _, sz, p in files:
        if p.name == keep_name:
            kept_bytes += sz
            kept_count += 1
            continue
        if kept_count >= limit_n or (kept_bytes + sz) > max_bytes:
            try:
                p.unlink()
                removed += 1
            except OSError:
                pass
        else:
            kept_bytes += sz
            kept_count += 1
    return removed


class MiniMaxH3LatentCacheSave(io.ComfyNode):
    """Transparent passthrough that caches Pass-1 AV latents in fp16 with strict LRU disk limits."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3LatentCacheSave",
            display_name="MiniMax H3 Latent Cache Save (LRU)",
            category=CATEGORY,
            description=(
                "Saves Pass-1 AV NestedTensor latents in fp16 (~3 MB per 5s shot) to ComfyUI temp/h3_latent_cache "
                "with automatic LRU pruning so disk never fills up. Enables instant HD / AudioRefine promotion."
            ),
            inputs=[
                io.Latent.Input("samples"),
                io.String.Input(
                    "cache_key",
                    default="",
                    tooltip="Unique cache key (leave empty to skip caching).",
                ),
                io.Boolean.Input("enabled", default=True),
                io.Int.Input("max_files", default=20, min=1, max=200, step=1),
                io.Int.Input("max_mb", default=150, min=10, max=2000, step=10),
            ],
            outputs=[io.Latent.Output(display_name="samples")],
        )

    @classmethod
    def execute(cls, samples, cache_key="", enabled=True, max_files=20, max_mb=150) -> io.NodeOutput:
        safe = _sanitize_key(cache_key)
        if not enabled or not safe:
            return io.NodeOutput(samples)

        t0 = time.perf_counter()
        z = samples["samples"]
        tensors = {}
        meta = {"format": "h3_av_latent_v1"}
        if getattr(z, "is_nested", False):
            streams = z.unbind()
            meta["nested"] = "1"
            meta["num_streams"] = str(len(streams))
            for i, s in enumerate(streams):
                tensors[f"stream_{i}"] = s.detach().to(device="cpu", dtype=torch.float16).contiguous()
        else:
            meta["nested"] = "0"
            tensors["stream_0"] = z.detach().to(device="cpu", dtype=torch.float16).contiguous()

        vid_stream = tensors.get("stream_0")
        probe_entry = _probes.get_pass1_probes(video=vid_stream, key=safe)
        if probe_entry is not None:
            if probe_entry.get("face_map") is not None:
                tensors["probe_face"] = probe_entry["face_map"].detach().to(device="cpu", dtype=torch.float16).contiguous()
            if probe_entry.get("smear_map") is not None:
                tensors["probe_smear"] = probe_entry["smear_map"].detach().to(device="cpu", dtype=torch.float16).contiguous()
            meta["has_probes"] = "1"

        cdir = _cache_dir()
        fname = f"{safe}.safetensors"
        tmp_path = cdir / f".{fname}.tmp"
        dst_path = cdir / fname
        try:
            save_file(tensors, str(tmp_path), metadata=meta)
            os.replace(tmp_path, dst_path)
            removed = _prune_cache(cdir, fname, max_files=max_files, max_mb=max_mb)
            sz_mb = dst_path.stat().st_size / (1024 * 1024)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            logging.info(
                "[MiniMaxH3LatentCache] Saved %s (%.2f MB in %.0f ms; pruned %d old; cap=%d files / %d MB)",
                fname,
                sz_mb,
                dt_ms,
                removed,
                int(max_files),
                int(max_mb),
            )
        except Exception as e:
            logging.warning("[MiniMaxH3LatentCache] Save failed (non-fatal): %s", e)
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass

        return io.NodeOutput(samples)


class MiniMaxH3LatentCacheLoad(io.ComfyNode):
    """Load a cached Pass-1 AV NestedTensor latent from temp/h3_latent_cache to skip Pass 1."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3LatentCacheLoad",
            display_name="MiniMax H3 Latent Cache Load",
            category=CATEGORY,
            description="Loads a previously cached Pass-1 AV latent so AudioRefine / 768p HD Promote skips Pass 1 completely.",
            inputs=[
                io.String.Input("cache_key", default=""),
            ],
            outputs=[io.Latent.Output(display_name="samples")],
        )

    @classmethod
    def execute(cls, cache_key="") -> io.NodeOutput:
        safe = _sanitize_key(cache_key)
        if not safe:
            raise ValueError("MiniMaxH3LatentCacheLoad requires a non-empty cache_key.")
        path = _cache_dir() / f"{safe}.safetensors"
        if not path.exists():
            raise FileNotFoundError(f"Cached Pass-1 latent not found (may have been LRU-evicted): {path.name}")

        # Refresh mtime so actively promoted clips stay in LRU
        try:
            os.utime(path, None)
        except OSError:
            pass

        tensors = load_file(str(path), device="cpu")
        keys = sorted(
            (k for k in tensors.keys() if k.startswith("stream_")),
            key=lambda k: int(k.split("_")[-1]),
        )
        streams = [tensors[k].to(dtype=torch.float32) for k in keys]
        if len(streams) >= 2:
            out_z = comfy.nested_tensor.NestedTensor(streams)
        else:
            out_z = streams[0]

        if streams and streams[0].ndim == 5:
            area = int(streams[0].shape[3]) * int(streams[0].shape[4])
            if area > 0:
                _bypass_lora._H3_LAST_PASS1_AREA[0] = area

        probe_face = tensors.get("probe_face")
        probe_smear = tensors.get("probe_smear")
        if (probe_face is not None or probe_smear is not None) and streams:
            fp = _probes.latent_fingerprint(streams[0])
            _probes.store_pass1_probes(
                fp or safe,
                face_map=probe_face,
                smear_map=probe_smear,
            )

        logging.info("[MiniMaxH3LatentCache] Loaded %s (%d stream(s)) -> skipping Pass 1!", path.name, len(streams))
        return io.NodeOutput({"samples": out_z})
