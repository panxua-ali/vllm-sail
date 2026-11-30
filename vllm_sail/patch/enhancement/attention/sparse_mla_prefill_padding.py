# SPDX-License-Identifier: Apache-2.0
"""PPU patch: drop the sparse MLA prefill head padding entirely.

Upstream's ``FlashMLASparseImpl`` hard-codes ``self.prefill_padding = 64``
and pads the prefill query heads up to it before calling ``flash_mla_sparse_fwd``,
because NVIDIA's cute sparse prefill kernel only runs ``h_q = 64`` or ``128``.

PPU's BF16 sparse prefill kernel (FlashMLA-for-sail) has no such requirement:

* the query-head tile follows the head count itself --
  ``SEQLENG_SWITCH_ALIGN(params.h_q, ...)`` in
  ``run_sparse_prefill_fwd_dispatch`` (``csrc/ppu/prefill/sparse/sparse_prefill.h``)
  picks ``kBlockM = 16`` for ``h_q <= 16``, ``32`` for ``h_q <= 32`` and ``64``
  above;
* partial head tiles are masked in the kernel: the Q load is bounded by
  ``params.h_q - m_block * kBlockM`` (``sparse_prefill_std.cuh``), and ``out`` /
  ``lse`` / ``max_logits`` are allocated as exactly ``[s_q, h_q, ...]`` by the
  API (``csrc/api/sparse_fwd.h``), so padded head rows would be computed and
  sliced off right after the call;
* the dedicated 8-head kernel (``H8Traits``) requires ``h_q == 8`` exactly with
  ``d_qk == 512`` -- padding a smaller count up to 8 is never needed, and it
  does not apply to the 576 DS-MLA layout anyway.

So every padded row is pure waste on PPU: the workspace is allocated wider and
the kernel computes and stores head rows that are sliced off after the call.

This patch turns ``FlashMLASparseImpl.prefill_padding`` into a data descriptor
that, on PPU, aligns the prefill query heads to the head count itself (i.e. no
padding) while the backend is constructed. It has to be a descriptor rather than
a late assignment: ``__init__`` sizes the prefill workspace (q/out tensors)
from ``self.prefill_padding``, so a post-init change would leave the workspace
wider than the kernel call and trip the shape guards.

Non-PPU platforms keep the upstream flat 64 unchanged.
"""

from __future__ import annotations

from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla import flashmla_sparse as _flashmla_sparse_backend

from vllm_sail.patch.utils import patch

_MODULE = "vllm.v1.attention.backends.mla.flashmla_sparse"

#: Upstream pads the prefill query heads to 64 rows (``self.prefill_padding
#: = 64``), the cute kernel's widest query-head tile.
_UPSTREAM_PREFILL_PADDING = 64


def _prefill_head_align(num_heads: int, upstream_align: int) -> int:
    """PPU prefill head alignment for ``num_heads`` (upstream's flat 64 when off).

    The PPU kernel picks its head tile from the head count
    (``SEQLENG_SWITCH_ALIGN``) and masks the remainder of the tile itself, so
    the alignment that adds no rows -- the head count itself -- is the right
    one for every head count.
    """
    if not current_platform.is_ppu() or num_heads <= 0:
        return upstream_align
    return num_heads


def _get_prefill_padding(self) -> int:
    return self.__dict__.get("_sail_prefill_padding", _UPSTREAM_PREFILL_PADDING)


def _set_prefill_padding(self, value: int) -> None:
    self.__dict__["_sail_prefill_padding"] = _prefill_head_align(
        getattr(self, "num_heads", 0), value
    )


patch(
    _MODULE,
    "FlashMLASparseImpl.prefill_padding",
    reason=(
        "Drop the prefill head padding on PPU: its BF16 sparse prefill kernel "
        "picks the query-head tile from the head count (SEQLENG_SWITCH_ALIGN, "
        "kBlockM = 16/32/64) and masks the partial head tile in its Q load "
        "and O/LSE stores, so upstream's flat 64 only makes the workspace "
        "wider and the kernel compute head rows that are sliced off after "
        "the call. A data descriptor is required because the value sizes the "
        "prefill workspace inside __init__."
    ),
    remove_when=(
        "upstream stops padding the sparse prefill query heads (e.g. derives "
        "the padding from the kernel's capabilities), or PPU's prefill kernel "
        "starts requiring a fixed head count."
    ),
    # Upstream only assigns ``self.prefill_padding`` inside ``__init__``; the
    # name does not exist in the class namespace, so this is an additive
    # descriptor install rather than a replacement of a class attribute.
    allow_missing=True,
)(
    property(
        _get_prefill_padding,
        _set_prefill_padding,
        doc=(
            "Prefill query-head alignment: upstream's flat 64, the head count "
            "itself (no padding) on PPU."
        ),
    )
)
