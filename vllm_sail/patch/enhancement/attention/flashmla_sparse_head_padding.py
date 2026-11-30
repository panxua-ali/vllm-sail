# SPDX-License-Identifier: Apache-2.0
"""PPU patch: drop the FP8 sparse decode kernel's query-head padding.

Upstream's ``FlashMLASparseImpl._compute_fp8_decode_padded_heads`` returns 64
(or 128) because NVIDIA's cute FP8 sparse *decode* kernel only supports
``h_q = 64`` or ``h_q = 128``. The backend therefore pads the query heads up
to that tile before the kernel call and slices the output back down
(``_fp8_flash_mla_kernel``: ``q_padded[:, :, :actual_num_heads, :] = q`` and
``out[:, :, :actual_num_heads, :]``).

PPU's FP8 sparse decode kernel (FlashMLA-for-sail
``run_sparse_decode_fwd_dispatch``) has no such restriction:

* the head-group count comes from the query itself
  (``ngroups = num_heads_ori / num_heads_k`` in ``csrc/api/sparse_decode.h``,
  so any head count works);
* the query heads are tiled with ``kBlockM`` and the remainder of the last
  tile is masked internally -- ``seqlen_q_max = params.ngroups -
  h_k_idx * kBlockM`` (``csrc/utils.h``) bounds the Q load
  (``csrc/ppu/decode/sparse/splitkv_mla.cuh``) and the output/LSE stores
  (``if (row < seqlen_q_max)``).

So the 64/128 padding is pure waste on PPU:

* the padded query rows are allocated, zero-filled and then loaded by the
  kernel (12 real heads -> 64 rows: 5.3x the Q traffic, 73 KB per token);
* the kernel writes the padded output and LSE rows, which vLLM then slices
  off, leaving a non-contiguous output that has to be copied again;
* the transient split-KV accumulators grow with the padded head count
  (``out_accum`` is ``(batch + num_sm_parts, 1, seqlen_q, 512)`` fp32 with
  ``seqlen_q = seqlen_q_ori * ngroups``), which is what makes the
  mixed-batch path chunk long prefills.

This patch returns the real head count on PPU, so the kernel sees exactly the
heads the model has. Two consequences worth knowing (the first, and the prefill
half of the second, concern the mixed-batch path, which on PPU only DCP without
PCP takes -- see ``flashmla_sparse_mixed_batch``):

* ``fp8_mixed_batch_chunk_tokens`` keeps the head-token budget constant
  (``FP8_MIXED_BATCH_CHUNK_TOKENS * 64 // padded_heads``), so the chunk grows
  from 8192 to 43690 tokens at 12 heads and the transient memory stays where
  it was -- only the number of kernel calls drops.
* the folded query length (``seqlen_q_ori * ngroups``) selects the kernel's
  ``kBlockM`` (``SEQLENG_SWITCH_ALIGN``). Without the padding a decode step
  folds to ``ngroups`` (12) instead of 64, so the kernel picks its 16-row
  tile instead of the 64-row one: 4x less query/attention math per token.
  A mixed-batch *prefill* chunk folds to ``chunk_tokens * ngroups`` -- far
  above 64 either way -- and keeps the 64-row tile; there the gain is only the
  skipped pad-row zero-fill/Q-load and the output/LSE slice.

Non-PPU platforms keep upstream's 64/128 padding untouched.
"""

from __future__ import annotations

from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla import flashmla_sparse as _flashmla_sparse_backend

from vllm_sail.patch.utils import patch

_MODULE = "vllm.v1.attention.backends.mla.flashmla_sparse"

_upstream_compute_fp8_decode_padded_heads = (
    _flashmla_sparse_backend.FlashMLASparseImpl._compute_fp8_decode_padded_heads
)


@patch(
    _MODULE,
    "FlashMLASparseImpl._compute_fp8_decode_padded_heads",
    reason=(
        "PPU's FP8 sparse decode kernel accepts any query-head count and "
        "masks the partial head tile internally (seqlen_q_max = ngroups - "
        "h_k_idx * kBlockM), so upstream's 64/128 padding is redundant: it "
        "allocates and zero-fills 5.3x the query rows, makes the kernel "
        "write 5.3x the output rows that are sliced off again, and inflates "
        "the split-KV accumulators. Dropping it keeps the transient memory "
        "unchanged (the mixed-batch chunk size compensates) and lets the "
        "kernel pick its 16-row tile for small folded query lengths."
    ),
    remove_when=(
        "upstream stops padding the FP8 sparse decode query heads (e.g. the "
        "decode kernel grows a per-platform head-count probe), or PPU's FP8 "
        "sparse decode kernel loses its partial-head-tile masking."
    ),
)
def _compute_fp8_decode_padded_heads(num_heads: int) -> int:
    if current_platform.is_ppu():
        # No padding: the kernel masks the partial head tile itself.
        return num_heads
    return _upstream_compute_fp8_decode_padded_heads(num_heads)
