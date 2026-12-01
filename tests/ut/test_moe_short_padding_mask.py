# SPDX-License-Identifier: Apache-2.0
"""The MoE padding mask must never describe rows gathered from other DP ranks."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from tests.support.modules import load_patch

_CONSUMERS = (
    "vllm.model_executor.layers.fused_moe.router.fused_topk_router",
    "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router",
    "vllm.model_executor.layers.fused_moe.router.grouped_topk_router",
    "vllm.model_executor.models.gemma4",
    "vllm.models.muse_spark.nvidia.model",
)


class Tensor:
    def __init__(self, values):
        self.data = np.asarray(values)
        self.shape = self.data.shape

    def __getitem__(self, key):
        return Tensor(self.data[key])


@pytest.fixture
def harness(modules, patch_utils_module):
    state = NS(context=None)

    envs = modules("vllm.envs", VLLM_MOE_SKIP_PADDING=True)
    modules(
        "vllm.forward_context",
        is_forward_context_available=lambda: state.context is not None,
        get_forward_context=lambda: state.context,
    )

    def get_moe_padding_mask(num_tokens):
        # Upstream 62d4bc3c body: slice without a length guard.
        if envs.VLLM_MOE_SKIP_PADDING and state.context is not None:
            is_padding = state.context.is_padding
            return is_padding[:num_tokens] if is_padding is not None else None
        return None

    mask_original = get_moe_padding_mask

    base = modules(
        "vllm.model_executor.layers.fused_moe.router.base_router",
        get_moe_padding_mask=mask_original,
    )
    consumers = [
        modules(name, get_moe_padding_mask=mask_original) for name in _CONSUMERS
    ]
    module = load_patch("vllm_sail/patch/bugfix/moe_short_padding_mask.py")
    module.install()
    return state, envs, base, consumers, mask_original


def test_short_mask_from_gathered_rows_is_dropped(harness):
    state, _, base, consumers, original = harness
    state.context = NS(is_padding=Tensor(np.zeros(2048, dtype=bool)))
    # The unguarded upstream body silently keeps 2048 rows for 4096 routed
    # rows, which is exactly what trips the topk_softmax size check.
    assert original(4096).shape[0] == 2048
    assert base.get_moe_padding_mask(4096) is None
    for consumer in consumers:
        assert consumer.get_moe_padding_mask is base.get_moe_padding_mask
        assert consumer.get_moe_padding_mask(4096) is None


def test_covering_mask_still_slices(harness):
    state, _, base, _, _ = harness
    state.context = NS(is_padding=Tensor([False, True, True, False]))
    assert base.get_moe_padding_mask(2).data.tolist() == [False, True]
    assert base.get_moe_padding_mask(4).data.tolist() == [False, True, True, False]


def test_env_off_returns_none(harness):
    state, envs, base, _, _ = harness
    state.context = NS(is_padding=Tensor([False, True]))
    envs.VLLM_MOE_SKIP_PADDING = False
    assert base.get_moe_padding_mask(1) is None


def test_no_context_or_no_mask_returns_none(harness):
    state, _, base, _, _ = harness
    state.context = None
    assert base.get_moe_padding_mask(1) is None
    state.context = NS(is_padding=None)
    assert base.get_moe_padding_mask(1) is None


def test_patch_preserves_original_bindings(harness, patch_utils_module):
    _, _, base, consumers, original = harness
    replacement = base.get_moe_padding_mask
    originals = getattr(replacement, patch_utils_module.PATCH_MARKER)
    target = "vllm.model_executor.layers.fused_moe.router.base_router"
    assert originals[f"{target}.get_moe_padding_mask"] is original
    for name, consumer in zip(_CONSUMERS, consumers):
        assert originals[f"{name}.get_moe_padding_mask"] is original
        assert consumer.get_moe_padding_mask is replacement


def test_late_imported_consumer_gets_patched_helper(harness):
    _, _, base, _, _ = harness
    # A module imported after install() binds the helper from base_router.
    assert base.get_moe_padding_mask.__name__ == "get_moe_padding_mask"
    assert getattr(base.get_moe_padding_mask, "__wrapped__", None) is not None


def test_reinstallation_is_rejected_without_replacing_active_patches(harness):
    _, _, base, consumers, _ = harness
    replacement = base.get_moe_padding_mask
    module = load_patch("vllm_sail/patch/bugfix/moe_short_padding_mask.py")
    with pytest.raises(RuntimeError, match="already patched"):
        module.install()
    assert base.get_moe_padding_mask is replacement
    for consumer in consumers:
        assert consumer.get_moe_padding_mask is replacement