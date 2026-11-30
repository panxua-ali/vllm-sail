# SPDX-License-Identifier: Apache-2.0
"""PPU patch: keep the sparse-MLA prefill off the FP8 mixed-batch kernel.

Upstream has two ways to attend an FP8 KV cache
(``vllm/vllm/v1/attention/backends/mla/flashmla_sparse.py``):

* **separate prefill/decode** -- the prefill rows are upconverted from FP8 to
  BF16 into a workspace (``ops.cp_gather_and_upconvert_fp8_kv_cache``) and run
  through the BF16 sparse *prefill* kernel (``flash_mla_sparse_fwd``); the
  decode rows keep using the FP8 sparse *decode* kernel.
* **mixed batch** -- every token of the step (prefill *and* decode) is packed
  into one call of the FP8 sparse *decode* kernel, which reads the FP8 cache
  rows directly; long steps are chunked by ``fp8_mixed_batch_chunk_tokens``.

Upstream selects the mixed batch when the per-rank head count is below
``MIN_HEADS_FOR_BF16_PREFILL`` (32). The reason is NVIDIA's BF16 prefill
kernel: it only runs ``h_q = 64`` or ``128``, so the backend pads the query
heads to 64 (``prefill_padding``) before every prefill call. At high TP a rank
holds few heads (12 for a 96-head model at TP=8), so 5.3x of the prefill head
rows would be padding, on top of the FP8 -> BF16 upconvert, while the FP8
decode kernel takes any head count -- hence "run the prefill tokens as decode
rows". From 32 heads per rank on, the padding waste is at most 2x and upstream
takes the separate path.

On PPU the premise of that trade is gone, so this patch pins the separate path:

* PPU's BF16 sparse prefill kernel tiles and masks the query heads itself, so
  no head is padded (``sparse_mla_prefill_padding``) and the prefill runs as
  real multi-token queries through the prefill kernel instead of ``s_q = 1``
  rows of the decode kernel, without the decode kernel's per-token split-KV
  accumulators and their 8192-token chunking.

Two upstream gates stay in force on PPU because only the mixed-batch path can
serve them: PCP+DCP (upstream itself decides False there) and DCP without PCP
(the separate path returns the LSE for decode rows only, while the DCP merge
needs it for every token; upstream rejects that combination at builder
construction otherwise).

ShardQ (``sparse_mla_shard_q``, on by default) is turned off for this backend
on PPU as well. ShardQ gives each TP rank a slice of the prefill tokens attended
with *all* heads, and upstream hard-wires that sub-batch to the mixed-batch
kernel call (``FlashMLASparseMetadataBuilder.build`` sets
``shardq_metadata.fp8_use_mixed_batch = True`` unconditionally), so with ShardQ
on, every prefill step of at least ``sparse_mla_shard_q_min_tokens`` tokens
would still run through the mixed-batch kernel whatever ``use_fp8_mixed_batch``
says. The price is that the indexer then scores every token on every rank again
(sharding the indexer by token is ShardQ's other half).
``FlashMLASparseImpl.__init__`` is wrapped to clear ``use_shardq`` after
construction: ``MLAAttention.__init__`` reads it right after the impl is built,
and the only in-``__init__`` use feeds the mixed-batch profile reservation,
which the separate path never takes.

Non-PPU platforms keep upstream's decisions untouched.
"""

from __future__ import annotations

from vllm.config import get_current_vllm_config_or_none
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla import flashmla_sparse as _flashmla_sparse_backend

from vllm_sail.patch.utils import patch

_MODULE = "vllm.v1.attention.backends.mla.flashmla_sparse"

_upstream_use_fp8_mixed_batch = _flashmla_sparse_backend.use_fp8_mixed_batch
_upstream_impl_init = _flashmla_sparse_backend.FlashMLASparseImpl.__init__


def _dcp_without_pcp() -> bool:
    """Whether this run uses DCP without PCP, which only the mixed batch serves."""
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return False
    parallel_config = vllm_config.parallel_config
    return (
        parallel_config.decode_context_parallel_size > 1
        and parallel_config.prefill_context_parallel_size == 1
    )


@patch(
    _MODULE,
    "use_fp8_mixed_batch",
    reason=(
        "PPU's BF16 sparse prefill kernel tiles and masks the query heads "
        "itself, so upstream's reason for the mixed batch -- padding the few "
        "per-rank heads to 64 before the BF16 prefill call at high TP -- does "
        "not apply. The prefill therefore takes the separate path (FP8 -> BF16 "
        "upconvert, then flash_mla_sparse_fwd) for every head count, and only "
        "the decode rows run through the FP8 sparse decode kernel. DCP without "
        "PCP keeps upstream's decision: the separate path returns no LSE for "
        "prefill rows, which the DCP merge needs."
    ),
    remove_when=(
        "upstream makes the mixed-batch choice a per-platform decision (e.g. a "
        "'the bf16 prefill kernel needs head padding' probe), or PPU's BF16 "
        "sparse prefill kernel starts requiring a fixed query-head count."
    ),
)
def use_fp8_mixed_batch(
    num_heads: int, use_hisparse: bool, pcp_dcp_kv_gather: bool
) -> bool:
    if current_platform.is_ppu() and not pcp_dcp_kv_gather and not _dcp_without_pcp():
        return False
    return _upstream_use_fp8_mixed_batch(num_heads, use_hisparse, pcp_dcp_kv_gather)


@patch(
    _MODULE,
    "FlashMLASparseImpl.__init__",
    reason=(
        "ShardQ's sub-batch (this rank's slice of the prefill tokens attended "
        "with all heads) is hard-wired to the mixed-batch kernel call by "
        "FlashMLASparseMetadataBuilder.build, so ShardQ has to be off for the "
        "prefill to stay on the separate prefill/decode path. Clearing "
        "use_shardq after construction is enough: MLAAttention.__init__ reads "
        "it right after the impl is built, and the only use inside __init__ "
        "feeds the mixed-batch profile reservation, which the separate path "
        "never takes."
    ),
    remove_when=(
        "upstream lets the ShardQ sub-batch run on the separate prefill/decode "
        "path, or vLLM exposes a backend-level ShardQ switch."
    ),
)
def impl_init(self, *args, **kwargs) -> None:
    _upstream_impl_init(self, *args, **kwargs)
    if current_platform.is_ppu():
        self.use_shardq = False
