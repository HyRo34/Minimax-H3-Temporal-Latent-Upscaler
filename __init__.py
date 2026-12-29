"""MiniMax H3 Latent Temporal Upscaler (De-Smear / De-Rope) custom nodes for ComfyUI."""
from comfy_api.latest import ComfyExtension

from . import timeline as _timeline
from .advanced_nodes import (
    MiniMaxH3ICUpscaleCondition,
    MiniMaxH3LayoutGuidance,
    MiniMaxH3Pass3FreqAnchor,
    MiniMaxH3SelfLift,
    MiniMaxH3SelfLiftPrep,
)
from .face_roi_nodes import (
    MiniMaxH3FaceROICrop,
    MiniMaxH3FaceROIStitch,
)
from .audio_refine_nodes import (
    MiniMaxH3AudioRefine,
    MiniMaxH3AudioRefineMask,
)
from .bypass_lora import (
    MiniMaxH3MultiBypassLoRA,
    _install_fast_bypass_lora_patch,
)
from .cadence_nodes import (
    MiniMaxH3AnimeCadence,
)
from .extension_nodes import (
    MiniMaxH3LatentContextExtend,
    MiniMaxH3SeamlessExtendPrepare,
    MiniMaxH3SeamlessExtendStitch,
)
from .fast_patch import (
    MiniMaxH3FastPatch,
    MiniMaxH3RefPrune,
    _H3DiffusionCache,
    _install_h3_ref_prune_patch,
)
from .latent_cache_nodes import (
    MiniMaxH3LatentCacheLoad,
    MiniMaxH3LatentCacheSave,
)
from .helpers import (
    CATEGORY,
    PROBE_MODELS,
    SPATIAL_MODELS,
    TEMPORAL_MODELS,
)
from .hourglass_nodes import MiniMaxH3TemporalHourglass
from .pass3_lab import MiniMaxH3Pass3Optimizer
from .ramp_nodes import MiniMaxH3RefAttention
from .refpack_nodes import (
    MiniMaxH3RefPackCondition,
    MiniMaxH3RefPackEncode,
    MiniMaxH3RefPackLoad,
)
from .tel_nodes import (
    MiniMaxH3TextEncoderLoop,
    _install_qwen_tel_hooks,
)
from .temporal_nodes import (
    MiniMaxH3CropMotionWindow,
    MiniMaxH3DMADReNoiseSampler,
    MiniMaxH3MergeMotionWindow,
    MiniMaxH3TaoMateUpsamplerLoader,
    MiniMaxH3TemporalUpscaler,
    MiniMaxH3TemporalVAEDecode,
    MiniMaxH3UpscaleSchedule,
)

WEB_DIRECTORY = "./web"


class MiniMaxH3TemporalUpscalerExtension(ComfyExtension):
    async def get_node_list(self):
        _install_fast_bypass_lora_patch()
        _install_h3_ref_prune_patch()
        _install_qwen_tel_hooks()
        return [
            MiniMaxH3TemporalUpscaler,
            MiniMaxH3CropMotionWindow,
            MiniMaxH3UpscaleSchedule,
            MiniMaxH3DMADReNoiseSampler,
            MiniMaxH3MergeMotionWindow,
            MiniMaxH3TemporalVAEDecode,
            MiniMaxH3FastPatch,
            MiniMaxH3TemporalHourglass,
            MiniMaxH3Pass3Optimizer,
            MiniMaxH3MultiBypassLoRA,
            MiniMaxH3ICUpscaleCondition,
            MiniMaxH3TaoMateUpsamplerLoader,
            MiniMaxH3LayoutGuidance,
            MiniMaxH3Pass3FreqAnchor,
            MiniMaxH3RefPrune,
            MiniMaxH3SelfLiftPrep,
            MiniMaxH3SelfLift,
            MiniMaxH3FaceROICrop,
            MiniMaxH3FaceROIStitch,
            MiniMaxH3TextEncoderLoop,
            MiniMaxH3RefAttention,
            MiniMaxH3RefPackEncode,
            MiniMaxH3RefPackLoad,
            MiniMaxH3RefPackCondition,
            MiniMaxH3AudioRefineMask,
            MiniMaxH3AudioRefine,
            MiniMaxH3SeamlessExtendPrepare,
            MiniMaxH3SeamlessExtendStitch,
            MiniMaxH3LatentContextExtend,
            MiniMaxH3LatentCacheSave,
            MiniMaxH3LatentCacheLoad,
            MiniMaxH3AnimeCadence,
        ]


async def comfy_entrypoint():
    return MiniMaxH3TemporalUpscalerExtension()
