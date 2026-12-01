# SPDX-License-Identifier: Apache-2.0
"""The int8 grouped DeepGEMM warmup peak joins the profile-run budget.

The hook must only run inside the ``memory_profiling`` window, only for the
int8 grouped variant and behind the existing gates, pass the post-KV call's
arguments, stay idempotent through the warmup cache, and leave the cache
unclaimed after a failed pass so a later call still warms up.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from tests.support.modules import load_patch
from tests.support.source import function

MODULE = "vllm_sail/patch/enhancement/deep_gemm_int8_profiling_warmup.py"
WARMUP = "deepgemm_grouped_int8_gemm_nt_contiguous_warmup"


class RecordingLogger:
    def __init__(self):
        self.records = []

    def info(self, message, *args):
        self.records.append((message, args))

    def warning(self, message, *args):
        self.records.append((message, args))


class FakeWeight(NS):
    def __init__(self, size):
        super().__init__(size=lambda: size, device=None)


class FakeTensor:
    def __init__(self, dtype):
        self.dtype = dtype


def _int8_gate_env():
    """Extract the real int8 predicate, stubbing only what the check reads."""

    class MoERunner:
        pass

    class PPUDeepGemmExperts:
        pass

    gate = function(
        "vllm_sail/model_executor/warmup/deep_gemm_warmup.py",
        "_fused_moe_grouped_gemm_may_use_deep_gemm_int8",
        {
            "ppu_envs": NS(VLLM_SAIL_MOE_BACKEND=None),
            "MoERunner": MoERunner,
            "PPUDeepGemmExperts": PPUDeepGemmExperts,
            "torch": NS(
                Tensor=FakeTensor,
                int8="int8",
                float32="float32",
                bfloat16="bfloat16",
            ),
        },
    )

    def make(kind):
        weight_dtype, quant_dtype, expert_cls = {
            "int8": ("int8", "int8", PPUDeepGemmExperts),
            "fp8": ("float8_e4m3fn", "float8_e4m3fn", PPUDeepGemmExperts),
            "bf16": ("bfloat16", "bfloat16", PPUDeepGemmExperts),
            "w4a8": ("int4", "int4", PPUDeepGemmExperts),
            "dense_experts": ("int8", "int8", object),
        }[kind]
        module = MoERunner()
        module.routed_experts = NS(
            w13_weight=FakeTensor(weight_dtype),
            w2_weight=FakeTensor(weight_dtype),
            w13_weight_scale_inv=FakeTensor("float32"),
            w2_weight_scale_inv=FakeTensor("float32"),
        )
        module._quant_method = NS(
            get_fused_moe_quant_config=lambda experts: NS(quant_dtype=quant_dtype),
            moe_kernel=NS(impl=NS(fused_experts=expert_cls())),
        )
        return module

    return gate, make


class FakeWarmup:
    """Mirror the warmup-cache contract of the real grouped int8 warmup."""

    def __init__(self, compile_mode, *, fail_first=False):
        self.compile_mode = compile_mode
        self.fail_first = fail_first
        self.invocations = []
        self.executed = []
        self.skipped = []
        self.compile_modes = []
        self.attempts = {}
        self._warmed = set()

    def __call__(self, model, max_tokens, pbar=None):
        self.invocations.append((model, max_tokens))
        self.compile_modes.append(self.compile_mode())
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
        moe_kind="int8",
        kv_cache_memory_bytes=None,
        fail_first=False,
        max_num_batched_tokens=8192,
    ):
        logger = RecordingLogger()
        mode = {"value": 0}
        int8_gate, make_moe = _int8_gate_env()
        modules_list = [] if moe_kind is None else [make_moe(moe_kind)]
        model = NS(modules=lambda: modules_list)

        modules("vllm.platforms", current_platform=NS(is_ppu=lambda: ppu))
        modules(
            "vllm_sail.patch.enhancement.kernel_warmup",
            _ppu_deep_gemm_warmup_enabled=lambda: gate,
        )
        warmup = FakeWarmup(lambda: mode["value"], fail_first=fail_first)
        modules(
            "vllm_sail.model_executor.warmup.deep_gemm_warmup",
            **{
                "_fused_moe_grouped_gemm_may_use_deep_gemm_int8": int8_gate,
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
    # Same DeepGEMM compile mode the umbrella sets around its warmups.
    assert ctx.warmup.compile_modes == [1]
    # And the process default is restored afterwards.
    assert ctx.mode["value"] == 0


@pytest.mark.parametrize(
    "kind,warms",
    [
        ("int8", True),
        ("fp8", False),
        ("bf16", False),
        ("w4a8", False),
        ("dense_experts", False),
    ],
)
def test_early_warmup_gate_matches_the_real_int8_predicate(harness, kind, warms):
    """The hook follows the real dtype/quant/experts gate, not a fixed flag."""
    ctx = harness(moe_kind=kind)
    ctx.runner.profile_run()

    assert bool(ctx.warmup.invocations) is warms
    assert ctx.mode["value"] == 0


def test_post_kv_call_is_a_cache_noop(harness):
    ctx = harness()
    ctx.runner.profile_run()

    ctx.warmup(*_post_kv_arguments(ctx.runner))

    assert len(ctx.warmup.executed) == 1
    assert ctx.warmup.skipped == [ctx.runner.scheduler_config.max_num_batched_tokens]


def test_failed_early_warmup_leaves_the_cache_unclaimed(harness):
    ctx = harness(fail_first=True)

    with pytest.raises(RuntimeError, match="simulated JIT failure"):
        ctx.runner.profile_run()

    # The failure propagates and nothing claims the pass succeeded, so a manual
    # later call still warms up.
    assert ctx.warmup.executed == []
    ctx.warmup(*_post_kv_arguments(ctx.runner))
    assert len(ctx.warmup.executed) == 1


@pytest.mark.parametrize(
    "options",
    [
        {"ppu": False},
        {"gate": False},
        {"kv_cache_memory_bytes": 1 << 30},
        {"moe_kind": "fp8"},
    ],
)
def test_gate_off_skips_the_early_warmup(harness, options):
    ctx = harness(**options)
    ctx.runner.profile_run()

    assert ctx.runner.profile_inputs == [False]
    assert ctx.warmup.invocations == []
    assert ctx.mode["value"] == 0
    assert ctx.logger.records == []


def test_logs_a_single_profiling_warmup_timing(harness):
    ctx = harness()
    ctx.runner.profile_run()

    assert len(ctx.logger.records) == 1
    profiling, profiling_args = ctx.logger.records[0]
    assert "profiling warmup took" in profiling
    assert profiling_args[0] >= 0.0
    assert profiling_args[1] == ctx.runner.scheduler_config.max_num_batched_tokens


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


class _Slice:
    def __getitem__(self, item):
        return self


def _extract_warmup_with_body(cache, gemm_calls):
    return function(
        "vllm_sail/model_executor/warmup/deep_gemm_warmup.py",
        "_deepgemm_grouped_int8_gemm_nt_contiguous_warmup",
        {
            "GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE": cache,
            "_get_grouped_gemm_params": (
                lambda w1, w2, num_topk, max_tokens: (2, 1, [0, 0], None)
            ),
            "_shard_m_values_chunked": lambda values: values,
            "get_deep_gemm_config": lambda *args, **kwargs: None,
            "m_grouped_int8_gemm_nt_nopad": lambda *args, **kwargs: gemm_calls.append(
                1
            ),
            "torch": NS(
                empty=lambda shape, device=None, dtype=None: _Slice(),
                int8="int8",
                float32="float32",
                bfloat16="bfloat16",
            ),
        },
    )


def test_grouped_int8_warmup_warms_each_weight_shape_once():
    w13_size = (8, 2048, 7168)
    w2_size = (8, 7168, 2048)
    cache, gemm_calls = set(), []
    warmup = _extract_warmup_with_body(cache, gemm_calls)

    warmup(FakeWeight(w13_size), FakeWeight(w2_size), None, None, 8, 8192)
    first_layer_calls = len(gemm_calls)
    assert first_layer_calls > 0
    assert cache == {w13_size, w2_size}

    # A second layer with the same weight shapes is a pure cache hit.
    warmup(FakeWeight(w13_size), FakeWeight(w2_size), None, None, 8, 8192)
    assert len(gemm_calls) == first_layer_calls


def test_warmed_int8_cache_zeroes_the_count_and_skips_the_umbrella():
    w13_size = (8, 2048, 7168)
    w2_size = (8, 7168, 2048)
    cache = {w13_size, w2_size}
    count = function(
        "vllm_sail/model_executor/warmup/deep_gemm_warmup.py",
        "_count_warmup_iterations_int8",
        {
            "INT8_GEMM_NT_WARMUP_CACHE": set(),
            "GROUPED_INT8_GEMM_NT_CONTIGUOUS_WARMUP_CACHE": cache,
            "_int8_linear_may_use_deep_gemm": lambda module: False,
            "_fused_moe_grouped_gemm_may_use_deep_gemm_int8": lambda module: True,
            "_extract_data_from_fused_moe_module": lambda module: (
                FakeWeight(w13_size),
                None,
                FakeWeight(w2_size),
                None,
                8,
            ),
            "_get_grouped_gemm_params": (
                lambda w1, w2, num_topk, max_tokens: (2, 1, [0, 0], None)
            ),
        },
    )
    model = NS(modules=lambda: [NS()])
    assert count(model, 8192) == 0

    mode_changes = []
    counts = {name: (lambda *a, **k: 0) for name in (
        "_count_warmup_iterations",
        "_count_warmup_iterations_int8",
        "_count_warmup_iterations_bf16",
        "_count_warmup_iterations_fp4",
        "_count_warmup_iterations_fp4_masked",
        "_count_warmup_iterations_w4a16",
        "_count_warmup_iterations_w4a16_masked",
        "_count_warmup_iterations_w4a8",
        "_count_warmup_iterations_w4a8_masked",
    )}
    umbrella = function(
        "vllm_sail/model_executor/warmup/deep_gemm_warmup.py",
        "deep_gemm_warmup",
        {
            **counts,
            "get_compile_mode": lambda: 0,
            "set_compile_mode": lambda value: mode_changes.append(value),
            "time": NS(time=lambda: 0.0),
        },
    )
    umbrella(model, 8192)
    assert mode_changes == []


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
