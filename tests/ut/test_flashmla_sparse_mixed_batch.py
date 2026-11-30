# PPU FlashMLA sparse-MLA prefill path tests:
# 1. use_fp8_mixed_batch returns False on PPU for every head count (the prefill
#    takes the separate path: FP8 -> BF16 upconvert, then the BF16 sparse
#    prefill kernel), except for the configurations only the mixed batch serves
# 2. ShardQ is cleared on the impl for PPU (its sub-batch is hard-wired to the
#    mixed-batch kernel call upstream)
# 3. prefill_padding is dropped on PPU (alignment == head count, no padded rows)
# 4. the BF16 prefill kernel itself computes any head count 8..128 without
#    padding, verified against a full-attention fp32 oracle (requires PPU).

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

pytest.importorskip("torch", reason="requires torch")
pytest.importorskip("vllm", reason="requires vLLM")

import vllm_sail  # noqa: E402
import vllm_sail.patch as patch_pkg  # noqa: E402
from vllm.platforms import current_platform  # noqa: E402
from vllm_sail.patch.utils import PATCH_REGISTRY  # noqa: E402

_BACKEND = importlib.import_module("vllm.v1.attention.backends.mla.flashmla_sparse")
_PLUGIN = importlib.import_module(
    "vllm_sail.patch.enhancement.attention.flashmla_sparse_mixed_batch"
)


@pytest.fixture(scope="module")
def installed():
    vllm_sail.register()
    patch_pkg.install()
    return PATCH_REGISTRY


class _Platform:
    def __init__(self, ppu: bool) -> None:
        self._ppu = ppu

    def is_ppu(self) -> bool:
        return self._ppu


@pytest.fixture()
def platform(monkeypatch: pytest.MonkeyPatch):
    """Swap the platform the routing patch consults (no hardware needed)."""

    def _set(ppu: bool) -> None:
        monkeypatch.setattr(_PLUGIN, "current_platform", _Platform(ppu))

    return _set


def _set_parallel_config(
    monkeypatch: pytest.MonkeyPatch, *, dcp: int, pcp: int
) -> None:
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp, prefill_context_parallel_size=pcp
        )
    )
    monkeypatch.setattr(
        _PLUGIN, "get_current_vllm_config_or_none", lambda: vllm_config
    )


# ---------------------------------------------------------------------------
# 1. Routing: separate prefill/decode on PPU
# ---------------------------------------------------------------------------
@pytest.mark.requires_runtime
@pytest.mark.parametrize("num_heads", (8, 12, 16, 24, 32, 48, 64, 96, 128))
def test_use_fp8_mixed_batch_is_disabled_on_ppu(
    installed, platform, num_heads
) -> None:
    """Every head count takes the separate path on PPU.

    PPU's BF16 sparse prefill kernel needs no head padding, so upstream's
    reason for the mixed batch (padded-away head rows at high TP) is gone.
    """
    platform(ppu=True)
    assert _BACKEND.use_fp8_mixed_batch is _PLUGIN.use_fp8_mixed_batch
    assert _BACKEND.use_fp8_mixed_batch(num_heads, False, False) is False


@pytest.mark.requires_runtime
def test_ppu_keeps_mixed_batch_for_dcp_without_pcp(
    installed, platform, monkeypatch
) -> None:
    """DCP without PCP needs the LSE of every token: mixed batch only."""
    platform(ppu=True)
    _set_parallel_config(monkeypatch, dcp=2, pcp=1)
    upstream = _PLUGIN._upstream_use_fp8_mixed_batch
    assert _BACKEND.use_fp8_mixed_batch(12, False, False) is upstream(12, False, False)
    assert _BACKEND.use_fp8_mixed_batch(12, False, False) is True

    # PCP+DCP takes the separate path's KV gather, exactly like upstream.
    _set_parallel_config(monkeypatch, dcp=2, pcp=2)
    assert _BACKEND.use_fp8_mixed_batch(12, False, False) is False


@pytest.mark.requires_runtime
def test_ppu_keeps_the_upstream_gates(installed, platform) -> None:
    """HisSparse and PCP+DCP stay on the separate path (upstream's False)."""
    platform(ppu=True)
    assert _BACKEND.use_fp8_mixed_batch(12, True, False) is False
    assert _BACKEND.use_fp8_mixed_batch(12, False, True) is False


@pytest.mark.requires_runtime
def test_use_fp8_mixed_batch_upstream_on_non_ppu(installed, platform) -> None:
    """Non-PPU platforms see the untouched upstream decision."""
    platform(ppu=False)
    upstream = _PLUGIN._upstream_use_fp8_mixed_batch
    assert _BACKEND.use_fp8_mixed_batch(8, False, False) is upstream(8, False, False)
    assert _BACKEND.use_fp8_mixed_batch(8, False, False) is True
    assert _BACKEND.use_fp8_mixed_batch(48, False, False) is False


# ---------------------------------------------------------------------------
# 2. ShardQ: cleared on the impl for PPU
# ---------------------------------------------------------------------------
@pytest.mark.requires_runtime
def test_impl_init_is_wrapped(installed) -> None:
    assert _BACKEND.FlashMLASparseImpl.__init__ is _PLUGIN.impl_init


@pytest.mark.requires_runtime
@pytest.mark.parametrize(("ppu", "expected"), ((True, False), (False, True)))
def test_impl_init_clears_shardq_only_on_ppu(
    installed, platform, monkeypatch, ppu, expected
) -> None:
    """Upstream's __init__ leaves use_shardq True; PPU clears it afterwards.

    MLAAttention.__init__ reads ``impl.use_shardq`` right after construction,
    which is what switches the ShardQ sub-batch (hard-wired to the mixed-batch
    kernel call) off.
    """
    platform(ppu)
    calls = []

    def _fake_upstream_init(self, *args, **kwargs):
        calls.append((args, kwargs))
        self.use_shardq = True
        self.upstream_ran = True

    monkeypatch.setattr(_PLUGIN, "_upstream_impl_init", _fake_upstream_init)
    impl = object.__new__(_BACKEND.FlashMLASparseImpl)
    _BACKEND.FlashMLASparseImpl.__init__(
        impl, 12, 576, 0.1, kv_cache_dtype="fp8_ds_mla"
    )

    assert impl.upstream_ran is True
    assert calls == [((12, 576, 0.1), {"kv_cache_dtype": "fp8_ds_mla"})]
    assert impl.use_shardq is expected


# ---------------------------------------------------------------------------
# 3. The separate path's BF16 prefill call adds no padded head rows
# ---------------------------------------------------------------------------
@pytest.mark.requires_runtime
@pytest.mark.skipif(
    not current_platform.is_ppu(), reason="head padding is dropped only on PPU"
)
@pytest.mark.parametrize("num_heads", (8, 12, 16, 32, 48, 64, 96, 128))
def test_prefill_padding_adds_no_head_rows(installed, num_heads) -> None:
    """No padded query rows: the alignment equals the head count itself."""
    impl = object.__new__(_BACKEND.FlashMLASparseImpl)
    impl.num_heads = num_heads
    impl.prefill_padding = 64
    assert impl.prefill_padding == num_heads


# ---------------------------------------------------------------------------
# 4. Kernel oracle (PPU only)
# ---------------------------------------------------------------------------
@pytest.mark.requires_runtime
@pytest.mark.skipif(
    not current_platform.is_ppu(), reason="kernel oracle check requires PPU"
)
@pytest.mark.parametrize("num_heads", (8, 12, 16, 32, 48, 64, 96, 128))
def test_bf16_sparse_prefill_kernel_supports_unpadded_heads(num_heads) -> None:
    """The PPU prefill kernel computes unpadded head counts (fp32 oracle)."""
    import torch
    from flash_mla.flash_mla_interface import flash_mla_cuda

    torch.manual_seed(0)
    s_q, topk, d = 64, 512, 576
    q = torch.randn(s_q, num_heads, d, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(topk * 2, 1, d, device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(
        0, topk * 2, (s_q, 1, topk), device="cuda", dtype=torch.int32
    )
    invalid = torch.rand_like(indices.float()) < 0.1
    indices[invalid] = -1
    sm_scale = d**-0.5
    out, _, _ = flash_mla_cuda.sparse_prefill_fwd(
        q, kv, indices, sm_scale, 512, None, None, None
    )
    assert out.shape == (s_q, num_heads, 512)
    # fp32 full-attention oracle over the selected keys
    kvf = kv[:, 0].float()
    for i in range(0, s_q, 16):
        idx = indices[i, 0][(indices[i, 0] >= 0)].long()
        sc = torch.einsum("hd,nd->hn", q[i].float(), kvf[idx]) * sm_scale
        p = torch.softmax(sc, dim=-1)
        ref = torch.einsum("hn,nd->hd", p, kvf[idx][:, :512])
        err = (out[i].float() - ref).abs().max().item()
        assert err < 0.05, (num_heads, i, err)
