# SPDX-License-Identifier: Apache-2.0
"""Charge the int8 grouped DeepGEMM warmup peak to the profile-run budget.

Zhenwu keeps the estimate-based KV cache sizing (see
``patch/enhancement/extensible_kv_cache.py``), so ``profile_run`` alone decides
the KV budget and everything warmed up after ``initialize_from_config`` must
fit in the slack it leaves. The int8 grouped DeepGEMM warmup
(``deepgemm_grouped_int8_gemm_nt_contiguous_warmup``) runs inside the post-KV
umbrella ``deep_gemm_warmup`` and allocates, per rank, an output tensor of
``MAX_M x n`` bfloat16 — about 5 GiB for Qwen3.7 w8a8 tp8 at
``max_num_batched_tokens`` — which the profile run never measured.

Run that single warmup right after ``GPUModelRunner.profile_run`` returns,
while ``memory_profiling`` is still open, so its peak lands in
``transient_peak_headroom``. The post-KV umbrella call stays unchanged and
becomes a no-op through ``GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE``.
Only this variant moves; the other DeepGEMM warmups keep their post-KV
schedule, the KV budget formula is untouched, and no env switch is added.
"""

from __future__ import annotations

import functools
import time

from vllm_sail.patch.utils import patch

_TARGET_MODULE = "vllm.v1.worker.gpu.model_runner"
_TARGET = f"{_TARGET_MODULE}.GPUModelRunner.profile_run"

#: Plugin load, used as the start of this process' startup timing log.
_PLUGIN_IMPORT_MONOTONIC = time.monotonic()


def _budget_grouped_int8_warmup(runner) -> None:
    """Warm the int8 grouped DeepGEMM variant up inside the profiling window."""
    from vllm.platforms import current_platform

    if not current_platform.is_ppu():
        return
    # kv_cache_memory_bytes sizes the cache manually; there is no budget to move.
    cache_config = getattr(runner, "cache_config", None)
    if getattr(cache_config, "kv_cache_memory_bytes", None) is not None:
        return

    from vllm_sail.patch.enhancement.kernel_warmup import (
        _ppu_deep_gemm_warmup_enabled,
    )

    if not _ppu_deep_gemm_warmup_enabled():
        return

    from vllm_sail.model_executor.warmup.deep_gemm_warmup import (
        _fused_moe_grouped_gemm_may_use_deep_gemm_int8,
        deepgemm_grouped_int8_gemm_nt_contiguous_warmup,
        get_compile_mode,
        set_compile_mode,
    )

    model = runner.get_model()
    if not any(
        _fused_moe_grouped_gemm_may_use_deep_gemm_int8(module)
        for module in model.modules()
    ):
        return

    from vllm.logger import init_logger

    logger = init_logger(__name__)
    max_tokens = runner.scheduler_config.max_num_batched_tokens

    started = time.monotonic()
    # Match the umbrella's compile mode so the kernels JIT'ed here are the ones
    # serving reuses; another mode could compile a second variant.
    previous_compile_mode = get_compile_mode()
    set_compile_mode(1)
    try:
        deepgemm_grouped_int8_gemm_nt_contiguous_warmup(model, max_tokens)
    finally:
        set_compile_mode(previous_compile_mode)

    logger.info(
        "vllm-sail: int8 grouped DeepGEMM profiling warmup took %.1f s "
        "(max_num_batched_tokens=%d)",
        time.monotonic() - started,
        max_tokens,
    )
    logger.info(
        "vllm-sail: int8 grouped DeepGEMM profiling warmup done; total "
        "startup elapsed %.1f s since vllm-sail plugin load",
        time.monotonic() - _PLUGIN_IMPORT_MONOTONIC,
    )


def install() -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_sail.patch.utils import PATCH_MARKER

    original = GPUModelRunner.profile_run
    if _TARGET in getattr(original, PATCH_MARKER, {}):
        return

    @functools.wraps(original)
    def profile_run(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        _budget_grouped_int8_warmup(self)
        return result

    patch(
        _TARGET_MODULE,
        "GPUModelRunner.profile_run",
        reason=(
            "On Zhenwu the KV budget comes from profile_run alone, while the int8 "
            "grouped DeepGEMM warmup runs after the KV cache is allocated and "
            "allocates a per-rank output buffer (about 5 GiB for Qwen3.7 w8a8 "
            "tp8) that the profile run never measured. Run that one warmup "
            "inside the profiling window so its peak is charged to the KV "
            "budget; the post-KV umbrella call then hits "
            "GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE and stays a no-op."
        ),
        affected_versions=">=0.34.0,<0.35.0",
        remove_when=(
            "Zhenwu enables the extensible KV cache (the driver VMM path is "
            "validated and patch/enhancement/extensible_kv_cache.py is gone), "
            "so post-profile warmup peaks are reserved through "
            "peak_activation_memory instead of the profile-run budget."
        ),
    )(profile_run)
