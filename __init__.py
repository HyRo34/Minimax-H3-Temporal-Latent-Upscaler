"""MiniMax H3 Latent Temporal Upscaler (De-Smear / De-Rope) custom nodes for ComfyUI."""
from comfy_api.latest import ComfyExtension

from . import timeline as _timeline
from .advanced_nodes import (
    MiniMaxH3ICUpscaleCondition,
    MiniMaxH3LayoutGuidance,
    MiniMaxH3SelfLift,
    MiniMaxH3SelfLiftPrep,
)
from .bypass_lora import (
    MiniMaxH3MultiBypassLoRA,
    _install_fast_bypass_lora_patch,
)
from .fast_patch import (
    MiniMaxH3FastPatch,
    MiniMaxH3RefPrune,
    _H3DiffusionCache,
    _install_h3_ref_prune_patch,
)
from .helpers import (
    CATEGORY,
    SPATIAL_MODELS,
    TEMPORAL_MODELS,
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
        return [
            MiniMaxH3TemporalUpscaler,
            MiniMaxH3CropMotionWindow,
            MiniMaxH3UpscaleSchedule,
            MiniMaxH3DMADReNoiseSampler,
            MiniMaxH3MergeMotionWindow,
            MiniMaxH3TemporalVAEDecode,
            MiniMaxH3FastPatch,
            MiniMaxH3MultiBypassLoRA,
            MiniMaxH3ICUpscaleCondition,
            MiniMaxH3TaoMateUpsamplerLoader,
            MiniMaxH3LayoutGuidance,
            MiniMaxH3RefPrune,
            MiniMaxH3SelfLiftPrep,
            MiniMaxH3SelfLift,
        ]


async def comfy_entrypoint():
    return MiniMaxH3TemporalUpscalerExtension()
