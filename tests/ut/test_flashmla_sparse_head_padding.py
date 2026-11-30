# SPDX-License-Identifier: Apache-2.0
"""Tests for the FP8 sparse decode head-padding removal on PPU.

Upstream pads the FP8 sparse decode query heads to 64/128 because NVIDIA's
cute kernel only supports those head counts. PPU's kernel masks the partial
head tile internally, so the padding is redundant; the patch makes
``FlashMLASparseImpl._compute_fp8_decode_padded_heads`` return the real head
count on PPU and leaves every other platform on upstream's behaviour.
"""

from __future__ import annotations

import importlib

import pytest

pytest.importorskip("torch", reason="requires torch")
pytest.importorskip("vllm", reason="requires vLLM")

import vllm_sail  # noqa: E402
import vllm_sail.patch as patch_pkg  # noqa: E402
from vllm.platforms import current_platform  # noqa: E402
from vllm_sail.patch.enhancement.attention import (  # noqa: E402
    flashmla_sparse_head_padding as plugin,
)
from vllm_sail.patch.utils import PATCH_MARKER, PATCH_REGISTRY  # noqa: E402

_BACKEND = importlib.import_module("vllm.v1.attention.backends.mla.flashmla_sparse")
_TARGET = f"{plugin._MODULE}.FlashMLASparseImpl._compute_fp8_decode_padded_heads"


class _PlatformDouble:
    def __init__(self, ppu: bool) -> None:
        self._ppu = ppu

    def is_ppu(self) -> bool:
        return self._ppu


@pytest.fixture(scope="module")
def installed():
    vllm_sail.register()
    patch_pkg.install()
    return PATCH_REGISTRY


@pytest.fixture()
def platform(monkeypatch: pytest.MonkeyPatch):
    def _set(ppu: bool) -> _PlatformDouble:
        double = _PlatformDouble(ppu)
        monkeypatch.setattr(plugin, "current_platform", double)
        return double

    return _set


# ---------------------------------------------------------------------------
# Patch wiring
# ---------------------------------------------------------------------------
def test_target_is_registered(installed) -> None:
    registered = {record.target for record in installed}
    assert _TARGET in registered


def test_marker_lands_on_the_replacement(installed) -> None:
    implementation = vars(_BACKEND.FlashMLASparseImpl)[
        "_compute_fp8_decode_padded_heads"
    ].__func__
    markers = getattr(implementation, PATCH_MARKER, None)
    assert isinstance(markers, dict) and _TARGET in markers


def test_staticmethod_semantics_are_preserved(installed) -> None:
    """The upstream target is a staticmethod; the replacement must stay one."""
    assert isinstance(
        vars(_BACKEND.FlashMLASparseImpl)["_compute_fp8_decode_padded_heads"],
        staticmethod,
    )


# ---------------------------------------------------------------------------
# PPU: no padding
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_heads", [1, 8, 12, 16, 24, 32, 64, 96, 128])
def test_on_ppu_the_head_count_is_not_padded(installed, platform, num_heads: int) -> None:
    platform(ppu=True)
    assert _BACKEND.FlashMLASparseImpl._compute_fp8_decode_padded_heads(num_heads) == (
        num_heads
    )


def test_on_ppu_the_mixed_batch_chunk_keeps_its_head_token_budget(
    installed, platform
) -> None:
    """The chunk grows with the head count, so the transient memory is flat."""
    platform(ppu=True)
    budget = _BACKEND.FP8_MIXED_BATCH_CHUNK_TOKENS * 64
    for num_heads in (8, 12, 16, 64, 96):
        chunk = _BACKEND.fp8_mixed_batch_chunk_tokens(num_heads)
        assert chunk == budget // num_heads
        # The head-token budget is constant, so the transient memory of one
        # kernel call does not grow with the head count.
        assert chunk * num_heads <= budget


# ---------------------------------------------------------------------------
# Non-PPU: pure delegation to upstream
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("num_heads", "expected"), ((1, 64), (12, 64), (64, 64), (65, 128), (128, 128))
)
def test_off_ppu_keeps_the_upstream_padding(
    installed, platform, num_heads: int, expected: int
) -> None:
    platform(ppu=False)
    assert (
        _BACKEND.FlashMLASparseImpl._compute_fp8_decode_padded_heads(num_heads)
        == expected
    )


# ---------------------------------------------------------------------------
# Kernel parity (requires PPU): the padded heads must not change the real ones
# ---------------------------------------------------------------------------
@pytest.mark.requires_runtime
@pytest.mark.skipif(
    not current_platform.is_ppu(), reason="the FP8 sparse decode kernel needs PPU"
)
@pytest.mark.parametrize("num_tokens", (1, 4))
def test_fp8_sparse_decode_matches_the_padded_call(num_tokens: int) -> None:
    """Running 12 heads must give the same result as running 64 heads.

    The PPU kernel masks the partial head tile internally, so the first 12
    heads of a 64-head call and a 12-head call have to agree -- that is what
    makes the padding removable.
    """
    import torch
    from flash_mla import FlashMLASchedMeta, flash_mla_with_kvcache

    torch.manual_seed(0)
    device = "cuda"
    num_blocks, page_block_size = 4, 64
    bytes_per_token = 656  # 512B fp8 NoPE + 16B scales + 128B bf16 RoPE
    topk = 256

    cache = torch.zeros(
        num_blocks, page_block_size, 1, bytes_per_token, dtype=torch.uint8, device=device
    )
    nope = (torch.randn(num_blocks, page_block_size, 512, device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    cache[:, :, 0, :512] = nope.view(torch.uint8)
    scales = torch.rand(num_blocks, page_block_size, 4, device=device) + 0.5
    cache[:, :, 0, 512:528] = scales.view(torch.uint8)
    rope = torch.randn(
        num_blocks, page_block_size, 64, device=device, dtype=torch.bfloat16
    )
    cache[:, :, 0, 528:656] = rope.view(torch.uint8)

    num_tokens_total = num_blocks * page_block_size
    indices = torch.randint(
        0,
        num_tokens_total,
        (1, num_tokens, topk),
        device=device,
        dtype=torch.int32,
    )

    q_real = torch.randn(
        num_tokens, 12, 576, device=device, dtype=torch.bfloat16
    ) * 0.5
    q_padded = torch.randn(
        num_tokens, 64, 576, device=device, dtype=torch.bfloat16
    ) * 0.5
    q_padded[:, :12, :] = q_real

    kwargs = dict(
        block_table=None,
        cache_seqlens=None,
        head_dim_v=512,
        num_splits=None,
        softmax_scale=576**-0.5,
        causal=False,
        is_fp8_kvcache=True,
        indices=indices,
    )
    out_real, _ = flash_mla_with_kvcache(
        q_real.unsqueeze(0), cache, tile_scheduler_metadata=FlashMLASchedMeta(), **kwargs
    )
    out_padded, _ = flash_mla_with_kvcache(
        q_padded.unsqueeze(0),
        cache,
        tile_scheduler_metadata=FlashMLASchedMeta(),
        **kwargs,
    )

    assert out_real.shape == (1, num_tokens, 12, 512)
    assert out_padded.shape == (1, num_tokens, 64, 512)
    torch.testing.assert_close(
        out_real.float(),
        out_padded[:, :, :12, :].float(),
        rtol=2e-2,
        atol=2e-2,
    )
