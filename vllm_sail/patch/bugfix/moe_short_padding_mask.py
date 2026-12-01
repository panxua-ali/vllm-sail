# SPDX-License-Identifier: Apache-2.0
"""Drop the local MoE padding mask when routing sees DP-gathered rows.

Port of the upstream guard from vllm-project/vllm#66799 (merge fee968681),
which the pinned v0.34.0 release line (62d4bc3c) predates.
"""

from __future__ import annotations

import functools
import sys

from vllm_sail.patch.utils import patch

_REMOVE_WHEN = (
    "Upstream get_moe_padding_mask returns None when the local mask covers "
    "fewer rows than routing sees (vllm-project/vllm#66799, merge fee968681)."
)
_METADATA = dict(
    reason=(
        "Naive DP dispatch all-gathers hidden_states and router_logits across "
        "DP ranks before routing while ForwardContext.is_padding stays local. "
        "The unguarded slice silently keeps the short mask and trips the "
        "topk_softmax kernel's is_padding size check during profile_run, so "
        "the engine never becomes ready on legacy-quant MoE with DP > 1."
    ),
    affected_versions=">=0.34.0,<0.35.0",
    remove_when=_REMOVE_WHEN,
)

# Modules that bind the helper with `from ... import` at import time, as
# enumerated on the pinned upstream commit 62d4bc3c.
_CONSUMERS = (
    "vllm.model_executor.layers.fused_moe.router.fused_topk_router",
    "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router",
    "vllm.model_executor.layers.fused_moe.router.grouped_topk_router",
    "vllm.model_executor.models.gemma4",
    "vllm.models.muse_spark.nvidia.model",
)


def install() -> None:
    import vllm.envs as envs
    from vllm.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )
    from vllm.model_executor.layers.fused_moe.router import base_router

    mask_original = base_router.get_moe_padding_mask

    @functools.wraps(mask_original)
    def get_moe_padding_mask(num_tokens: int):
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            is_padding = get_forward_context().is_padding
            # Rows all-gathered from every DP rank before routing outnumber
            # the local mask; route them all instead of failing the kernel's
            # mask size check.
            if is_padding is not None and is_padding.shape[0] >= num_tokens:
                return is_padding[:num_tokens]
        return None

    target = "vllm.model_executor.layers.fused_moe.router.base_router"
    patch(target, "get_moe_padding_mask", **_METADATA)(get_moe_padding_mask)
    # Rebind consumers that already captured the unguarded original; modules
    # imported later pick the patched helper up from base_router directly.
    for name in _CONSUMERS:
        consumer = sys.modules.get(name)
        if (
            consumer is not None
            and getattr(consumer, "get_moe_padding_mask", None) is mask_original
        ):
            patch(name, "get_moe_padding_mask", **_METADATA)(get_moe_padding_mask)