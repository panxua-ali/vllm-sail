# SPDX-License-Identifier: Apache-2.0
"""The int8 grouped DeepGEMM warmup peak joins the profile-run budget.

The hook must only run inside the ``memory_profiling`` window, only for the
int8 grouped variant and behind the existing gates, pass the post-KV call's
arguments, stay idempotent through the warmup cache, and leave a failed pass
pending for the post-KV call.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from tests.support.modules import load_patch
from tests.support.source import function

MODULE = "vllm_sail/patch/enhancement/deep_gemm_int8_profiling_warmup.py"
WARMUP = "deepgemm_grouped_int8_gemm_nt_contiguous_warmup"
DP_WORLD_SIZE = 8


class RecordingLogger:
    def __init__(self):
        self.records = []

    def info(self, message, *args):
        self.records.append((message, args))

    def warning(self, message, *args):
        self.records.append((message, args))


class FakeWarmup:
    """Mirror the warmup-cache contract of the real grouped int8 warmup."""

    def __init__(self, get_dp_group, compile_mode, *, fail_first=False):
        self.get_dp_group = get_dp_group
        self.compile_mode = compile_mode
        self.fail_first = fail_first
        self.invocations = []
        self.executed = []
        self.skipped = []
        self.compile_modes = []
        self.dp_world_sizes = []
        self.attempts = {}
        self._warmed = set()

    def __call__(self, model, max_tokens, pbar=None):
        self.invocations.append((model, max_tokens))
        self.compile_modes.append(self.compile_mode())
        self.dp_world_sizes.append(self.get_dp_group().world_size)
        key = (id(model), max_tokens)
        attempt = self.attempts.get(key, 0) + 1
        self.attempts[key] = attempt
        if self.fail_first and attempt == 1:
            raise RuntimeError("simulated JIT failure")
        if key in self._warmed:
            self.skipped.append(max_tokens)
            return
        self._warmed.add(key)
        self.executed.append((model, max_tokens))


@pytest.fixture
def harness(modules):
    def build(
        *,
        ppu=True,
        gate=True,
        int8=True,
        kv_cache_memory_bytes=None,
        fail_first=False,
        max_num_batched_tokens=8192,
    ):
        logger = RecordingLogger()
        mode = {"value": 0}
        model = NS(modules=lambda: ["moe"])
        group = NS(world_size=DP_WORLD_SIZE)
        get_dp_group = lambda: group  # noqa: E731

        modules("vllm.platforms", current_platform=NS(is_ppu=lambda: ppu))
        modules(
            "vllm_sail.patch.enhancement.kernel_warmup",
            _ppu_deep_gemm_warmup_enabled=lambda: gate,
        )
        modules("vllm.distributed.parallel_state", get_dp_group=get_dp_group)
        warmup = FakeWarmup(get_dp_group, lambda: mode["value"], fail_first=fail_first)
        modules(
            "vllm_sail.model_executor.warmup.deep_gemm_warmup",
            **{
                "_fused_moe_grouped_gemm_may_use_deep_gemm_int8": lambda m: int8,
                WARMUP: warmup,
                "get_compile_mode": lambda: mode["value"],
                "set_compile_mode": lambda value: mode.__setitem__("value", value),
            },
        )
        modules("vllm.logger", init_logger=lambda name: logger)

        class Runner:
            def __init__(self):
                self.cache_config = NS(kv_cache_memory_bytes=kv_cache_memory_bytes)
                self.scheduler_config = NS(
                    max_num_batched_tokens=max_num_batched_tokens
                )
                self.profile_inputs = []

            def get_model(self):
                return model

            def profile_run(self, randomize_inputs=False):
                self.profile_inputs.append(randomize_inputs)
                return "profile-result"

        modules("vllm.v1.worker.gpu.model_runner", GPUModelRunner=Runner)
        patch_module = load_patch(MODULE)
        patch_module.install()
        return NS(
            runner=Runner(),
            model=model,
            warmup=warmup,
            logger=logger,
            mode=mode,
            patch_module=patch_module,
        )

    return build


def _post_kv_arguments(runner):
    """The arguments kernel_warmup hands to the same warmup after the KV cache."""
    worker = NS(get_model=runner.get_model, scheduler_config=runner.scheduler_config)
    return worker.get_model(), worker.scheduler_config.max_num_batched_tokens


def test_early_warmup_uses_the_post_kv_arguments(harness):
    ctx = harness()
    ctx.runner.profile_run(randomize_inputs=True)

    # The model-side profile pass still runs first, with its arguments intact.
    assert ctx.runner.profile_inputs == [True]
    # Same model object and token budget as the post-KV umbrella call.
    assert ctx.warmup.executed == [_post_kv_arguments(ctx.runner)]
    # Profile_run is inside determine_available_memory, after the distributed
    # init that the MAX_M computation depends on.
    assert ctx.warmup.dp_world_sizes == [DP_WORLD_SIZE]
    # Same DeepGEMM compile mode the umbrella sets around its warmups.
    assert ctx.warmup.compile_modes == [1]
    # And the process default is restored afterwards.
    assert ctx.mode["value"] == 0


def test_post_kv_call_is_a_cache_noop(harness):
    ctx = harness()
    ctx.runner.profile_run()

    ctx.warmup(*_post_kv_arguments(ctx.runner))

    assert len(ctx.warmup.executed) == 1
    assert ctx.warmup.skipped == [ctx.runner.scheduler_config.max_num_batched_tokens]


def test_failed_early_warmup_is_retried_by_the_post_kv_call(harness):
    ctx = harness(fail_first=True)

    with pytest.raises(RuntimeError, match="simulated JIT failure"):
        ctx.runner.profile_run()

    # Nothing claims the pass succeeded, so the post-KV call still warms up.
    assert ctx.warmup.executed == []
    ctx.warmup(*_post_kv_arguments(ctx.runner))
    assert len(ctx.warmup.executed) == 1


@pytest.mark.parametrize(
    "options",
    [
        {"ppu": False},
        {"gate": False},
        {"kv_cache_memory_bytes": 1 << 30},
        {"int8": False},
    ],
)
def test_gate_off_skips_the_early_warmup(harness, options):
    ctx = harness(**options)
    ctx.runner.profile_run()

    assert ctx.runner.profile_inputs == [False]
    assert ctx.warmup.invocations == []
    assert ctx.mode["value"] == 0
    assert ctx.logger.records == []


def test_logs_profiling_and_total_startup_timings(harness):
    ctx = harness()
    ctx.runner.profile_run()

    assert len(ctx.logger.records) == 2
    profiling, profiling_args = ctx.logger.records[0]
    assert "profiling warmup took" in profiling
    assert profiling_args[0] >= 0.0
    assert profiling_args[1] == ctx.runner.scheduler_config.max_num_batched_tokens
    startup, startup_args = ctx.logger.records[1]
    assert "total startup elapsed" in startup
    assert startup_args[0] >= 0.0


class FakeWeight(NS):
    def __init__(self, size):
        super().__init__(size=lambda: size)


def _extract_grouped_int8_warmup(cache):
    def params_must_not_run(*args, **kwargs):
        raise AssertionError("cache hit did not return early")

    return function(
        "vllm_sail/model_executor/warmup/deep_gemm_warmup.py",
        "_deepgemm_grouped_int8_gemm_nt_contiguous_warmup",
        {
            "GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE": cache,
            "_get_grouped_gemm_params": params_must_not_run,
        },
    )


def test_grouped_int8_warmup_cache_makes_the_post_kv_call_free():
    w13_size = (8, 2048, 7168)
    w2_size = (8, 7168, 2048)
    cache = {w13_size, w2_size}
    warmup = _extract_grouped_int8_warmup(cache)
    w13, w2 = FakeWeight(w13_size), FakeWeight(w2_size)

    # Both weights already warmed: return before any allocation or JIT.
    assert warmup(w13, w2, None, None, 8, 8192) is None

    # A partially warmed pair still reaches the warmup body.
    cache.discard(w2_size)
    with pytest.raises(AssertionError, match="cache hit did not return early"):
        warmup(w13, w2, None, None, 8, 8192)
