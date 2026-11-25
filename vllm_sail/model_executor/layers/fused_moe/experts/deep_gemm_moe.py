# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import (
    _resize_cache,
    swiglu_limit_func,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
    per_token_group_quant_fp8_packed_for_deepgemm,
)
from vllm.model_executor.layers.quantization.utils.int8_utils import (
    per_token_quant_int8,
)
# PPU MODIFICATION: native W4A8 weight replacement after device permutation
from vllm.model_executor.utils import replace_parameter
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kInt4Static32,
    kInt4W4A8StaticChannelSym,
    kInt8DynamicTokenSym,
    kInt8StaticChannelSym,
    kMxfp4Dynamic,
    kMxfp4Static,
)
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_deep_gemm
# PPU MODIFICATION: begin — native W4A8 masked experts expected_m estimation
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.utils.math_utils import round_up
# PPU MODIFICATION: end

import vllm_sail.envs as ppu_envs
from vllm_sail.model_executor.layers.fused_moe.deep_gemm_utils import (
    compute_aligned_M,
    deepgemm_moe_permute,
    deepgemm_unpermute_and_reduce,
)
from vllm_sail.model_executor.layers.quantization.utils.mxfp4_utils import (
    downcast_to_mxfp4,
)
from vllm_sail.utils.deep_gemm import (
    DeepGemmQuantScaleFMT,
    activation_and_mul,
    get_activation_mode,
    get_deep_gemm_config,
    get_mk_alignment_for_contiguous_layout,
    get_quant_mode,
    has_fused_act_quant,
    is_deep_gemm_supported,
    is_ppu_15,
    m_grouped_bf16_gemm_nt_nopad,
    m_grouped_fp4_gemm_nt_fused,
    m_grouped_fp4_gemm_nt_nopad,
    m_grouped_fp8_fp4_gemm_nt_fused,
    m_grouped_fp8_fp4_gemm_nt_nopad,
    m_grouped_fp8_gemm_nt_nopad,
    m_grouped_int8_gemm_nt_nopad,
    m_grouped_w4a16_gemm_nt_fused,
    m_grouped_w4a16_gemm_nt_nopad,
    moe_align_block_size,
    # PPU MODIFICATION: begin — native A8W4 INT8 masked GEMM + weight preprocess
    int8_int4_m_grouped_gemm_nt_masked,
    preprocess_a8w4_weight,
    # PPU MODIFICATION: end
)

logger = init_logger(__name__)


# Add for nvtx profiling
NVTX_PROFILE = ppu_envs.VLLM_SAIL_NVTX_PROFILE
if NVTX_PROFILE:
    try:
        from torch.cuda.nvtx import range_pop as th_nvtx_range_pop
        from torch.cuda.nvtx import range_push as th_nvtx_range_push
    except ImportError:
        NVTX_PROFILE = False

if not NVTX_PROFILE:

    def th_nvtx_range_push(label):
        pass

    def th_nvtx_range_pop():
        pass


def _valid_deep_gemm_shape(M: int, N: int, K: int) -> bool:
    align, align_k = get_mk_alignment_for_contiguous_layout()
    return align <= M and N % align == 0 and K % align_k == 0


def _valid_deep_gemm(
    hidden_states: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> bool:
    """
    Check if the given problem size is supported by the DeepGemm grouped
    gemm kernel.  All of M, N, K and the quantization block_shape must be
    aligned by `dg.get_m_alignment_for_contiguous_layout()`.
    """
    if not has_deep_gemm():
        logger.debug_once("DeepGemm disabled: deep_gemm not available.")
        return False

    _M = hidden_states.size(0)
    _, K, N = w2.size()

    if (current_platform.is_device_capability((8, 0))) and (
        w1.dtype in [torch.float8_e4m3fn] or w2.dtype in [torch.float8_e4m3fn]
    ):
        logger.debug_once(
            "DeepGemm disabled: invalid weight dtype(s). w1.dtype: %s, w2.dtype: %s on sm80",
            w1.dtype,
            w2.dtype,
        )
        return False

    if w1.dtype not in [
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int8,
        torch.uint8,
        torch.float8_e4m3fn,
    ] or w2.dtype not in [
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int8,
        torch.uint8,
        torch.float8_e4m3fn,
    ]:
        logger.debug_once(
            "DeepGemm disabled: invalid weight dtype(s). w1.dtype: %s, w2.dtype: %s",
            w1.dtype,
            w2.dtype,
        )
        return False

    if (
        not hidden_states.is_contiguous()
        or not w1.is_contiguous()
        or not w2.is_contiguous()
    ):
        logger.debug_once(
            "DeepGemm disabled: weights or activations not contiguous. "
            "hidden_states.is_contiguous(): %s, w1.is_contiguous(): %s, "
            "w2.is_contiguous(): %s",
            hidden_states.is_contiguous(),
            w1.is_contiguous(),
            w2.is_contiguous(),
        )
        return False

    return True


def _deepgemm_act_mul(
    input: torch.Tensor,
    activation: MoEActivation,
    quant_mode: Any,
    activation_config: ApplyMoEActivationConfig,
) -> tuple[torch.Tensor, ...] | torch.Tensor | None:
    """Run DeepGEMM's `activation_and_mul` with the epilogue `quant_mode`.

    The kernel folds the activation, the gate*up multiply and the quantization
    selected by `quant_mode` into a single launch. The quantizing epilogues
    return `(values, scales)`; `QuantMode.BF16` returns the activated values
    alone. Returns ``None`` when the activation (or its parameterization) is
    not implemented by that kernel, so the caller can fall back to
    `self.activation` followed by a separate quantize.

    The returned FP8 row scales are the plain per-token ``amax / 448``: a weight
    preprocessing inverse scale is *not* folded in here, the consuming W4A8
    GEMM applies it through its own ``inv_scale`` instead.
    """
    activation_mode = get_activation_mode()
    if activation == MoEActivation.SILU:
        limit = activation_config.clamp_limit
        if limit is not None and (
            activation_config.alpha != 1.0 or activation_config.beta != 0.0
        ):
            # alpha/beta only feed the SWIGLUOAI epilogue of the fallback; the
            # fused kernel implements the plain SwiGLU(-with-clamp) math.
            return None
        return activation_and_mul(
            activation_mode.SILU,
            quant_mode,
            input,
            swiglu_limit=None if limit is None else float(limit),
        )
    if activation == MoEActivation.SWIGLUSTEP:
        # `swiglustep_and_mul` clamps SiLU(gate) and up at a fixed 7.0, which is
        # exactly DeepGEMM's SILU_STEP with the same limit.
        return activation_and_mul(
            activation_mode.SILU_STEP, quant_mode, input, swiglu_limit=7.0
        )
    if activation == MoEActivation.SITU:
        beta = activation_config.activation_situ_beta
        if beta is None:
            # Mirror the upstream fallback, which refuses to guess a beta.
            return None
        linear_beta = activation_config.activation_situ_linear_beta
        if linear_beta is not None and linear_beta <= 0:
            # <= 0 means "unset" to the vLLM kernel; DeepGEMM wants None.
            linear_beta = None
        return activation_and_mul(
            activation_mode.SITU,
            quant_mode,
            input,
            beta=float(beta),
            linear_beta=None if linear_beta is None else float(linear_beta),
        )
    return None


def _fused_act_quant_available() -> bool:
    """Whether DeepGEMM's fused activation kernels may be used at all.

    `activation_and_mul` asserts `is_ppu1v5_device()` inside the C++ entry
    point, so the gate has to cover the device and not just the symbol
    availability of the installed DeepGEMM build.
    """
    return (
        ppu_envs.VLLM_SAIL_DEEPGEMM_MOE_FUSED_ACT_QUANT
        and has_fused_act_quant()
        and is_ppu_15()
    )


class PPUDeepGemmExperts(mk.FusedMoEExpertsModular):
    """DeepGemm-based fused MoE expert implementation."""

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        self.block_wise = quant_config.block_shape is not None

        if self.block_wise and not quant_config.use_int4_w4a16:
            assert (
                quant_config.block_shape[1]
                == get_mk_alignment_for_contiguous_layout(is_blockwise=self.block_wise)[
                    1
                ]
            )

        # Fused PPU kernels and the upstream fallback share the configuration
        # built by FusedMoEExperts.__init__ via from_configs(moe_config, quant_config).
        self.gemm1_clamp_limit = self.activation_config.clamp_limit
        self.gemm1_alpha = self.activation_config.alpha
        self.gemm1_beta = self.activation_config.beta

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return is_deep_gemm_supported()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (None, None),
            (kFp8Static128BlockSym, kFp8Dynamic128Sym),
            (kFp8StaticChannelSym, kFp8DynamicTokenSym),
            (kInt8StaticChannelSym, kInt8DynamicTokenSym),
            (kInt4Static32, None),
            (kMxfp4Static, None),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        # silu/swigluoai go through the fused alpha/beta kernel; swiglustep
        # uses the unfused activation path. The fused kernel reads packed w13
        # (gate = first half, up = second half), so it implements the
        # *uninterleaved* SwiGLU-OAI variant.
        return activation in [
            MoEActivation.SILU,
            MoEActivation.SWIGLUSTEP,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            MoEActivation.SITU,
        ]

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        # NOTE(rob): discovered an IMA with this combination. Needs investigation.
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    @staticmethod
    def _supports_bias() -> bool:
        return False

    def supports_expert_map(self) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        E, M, N, K, topk = super().moe_problem_size(a1, w1, w2, topk_ids)
        if self.quant_config.use_mxfp4_w4a16 or self.quant_config.use_int4_w4a16:
            N = w2.size(1) * 32
        return E, M, N, K, topk

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        block_m = get_mk_alignment_for_contiguous_layout(is_blockwise=self.block_wise)[
            0
        ]
        M_sum = compute_aligned_M(
            M, topk, local_num_experts, block_m, expert_tokens_meta
        )
        assert M_sum % block_m == 0

        activation_out_dim = self.adjust_N_for_activation(N, activation)
        workspace1 = (M_sum, max(activation_out_dim, K))
        workspace2 = (M_sum, max(N, K))
        output = (M, K)
        return (workspace1, workspace2, output)

    def _deepgemm_act_quant(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        activation: MoEActivation,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        """Run DeepGEMM's fused activation (+ A2 quant) when it fits `output`.

        `activation_and_mul` writes the activated (`[M, 2N] -> [M, N]`) result
        straight into the layout consumed by the second GEMM, replacing
        `self.activation` plus a separate quantize pass. FP8 destinations use
        the channel/block quantizing epilogue; BF16 destinations (w4a16 or an
        unquantized second GEMM) use the values-only epilogue and report no
        scales. Int8 has no equivalent epilogue, and the UE8M0-packed scale
        layout has no fused producer either.

        Returns ``None`` when the switch is off, the build/device lacks the
        kernels, or the activation/shape is not supported, so the caller keeps
        the two-kernel fallback.
        """
        if not _fused_act_quant_available():
            return None
        if input.dtype != torch.bfloat16 or not input.is_contiguous():
            return None
        # Every epilogue derives one row from both gate halves, so the
        # destination width pins the expected input width.
        if output.size(-1) * 2 != input.size(-1):
            return None

        quant_mode_enum = get_quant_mode()
        if output.dtype == torch.bfloat16:
            # Values-only epilogue: the second GEMM stays BF16, which is the
            # w4a16 and unquantized path.
            mode = getattr(quant_mode_enum, "BF16", None)
        elif output.dtype == torch.float8_e4m3fn:
            if DeepGemmQuantScaleFMT.from_oracle() == DeepGemmQuantScaleFMT.UE8M0:
                # Scales are packed 4-per-int32 for the GEMM; the fused
                # kernels can only emit float32 (or MX) scales.
                return None
            if self.block_shape is None:
                # Channel-wise A2 quant: one float32 scale per row.
                mode = getattr(quant_mode_enum, "FP8_CHANNEL", None)
            elif self.block_shape[1] != 128 or output.size(-1) % 128 != 0:
                # Block-wise A2 quant only covers 128-element groups.
                return None
            else:
                mode = getattr(quant_mode_enum, "FP8_BLOCK", None)
        else:
            # Int8 has no equivalent epilogue.
            return None

        if mode is None:
            return None
        fused = _deepgemm_act_mul(input, activation, mode, self.activation_config)
        if fused is None:
            return None
        # The epilogue decides: the quantizing modes append their scales, the
        # BF16 mode returns the values alone.
        return fused if isinstance(fused, tuple) else (fused, None)

    def _act_mul_quant(
        self, input: torch.Tensor, output: torch.Tensor, activation: MoEActivation
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale_fmt = DeepGemmQuantScaleFMT.from_oracle()

        M_sum, N = input.size()
        activation_out_dim = self.adjust_N_for_activation(N, activation)

        block_k = self.block_shape[1] if self.block_shape else activation_out_dim

        # 1. DeepGemm UE8M0: use packed per-token-group quant. The packed
        # scales only exist for an FP8 A2, so BF16 destinations skip this.
        if scale_fmt == DeepGemmQuantScaleFMT.UE8M0 and (
            output.dtype == torch.float8_e4m3fn
        ):
            act_out = torch.empty(
                (M_sum, activation_out_dim), dtype=input.dtype, device=input.device
            )
            self.activation(
                activation,
                act_out,
                input,
            )
            a2q, a2q_scale = per_token_group_quant_fp8_packed_for_deepgemm(
                act_out,
                block_k,
                out_q=output,
            )
            return a2q, a2q_scale

        # 2. Hopper / non-E8M0: prefer the fused activation+mul+quant kernel
        fused = self._deepgemm_act_quant(input, output, activation)
        if fused is not None:
            return fused

        # 3. fallback path for activations the fused kernel does not implement.
        act_out = torch.empty(
            (M_sum, activation_out_dim), dtype=input.dtype, device=input.device
        )

        if self.gemm1_clamp_limit is not None and activation == MoEActivation.SILU:
            swiglu_limit_func(
                act_out,
                input,
                self.gemm1_clamp_limit,
            )
        else:
            # Assign act path
            self.activation(
                activation,
                act_out,
                input,
            )
        if output.dtype == torch.float8_e4m3fn:
            block_k = self.block_shape[1] if self.block_shape else activation_out_dim
            return per_token_group_quant_fp8(
                act_out, block_k, column_major_scales=True, out_q=output
            )
        elif output.dtype == torch.int8:
            return per_token_quant_int8(act_out)
        else:
            return act_out, None

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        if self.quant_config.quant_dtype:
            assert a1q_scale is not None
            assert a2_scale is None
            assert self.w1_scale is not None
            assert self.w2_scale is not None
            quant_dtype = self.quant_config.quant_dtype
        else:
            quant_dtype = torch.bfloat16

        a1q = hidden_states
        if self.quant_config.use_mxfp4_w4a16 or self.quant_config.use_int4_w4a16:
            E = w1.size(0)
            K = hidden_states.size(-1)
            N = w2.size(1) * 32
        else:
            E, N, K = w1.size()
            assert w2.size(1) == K

        local_num_experts = w1.size(0)
        if global_num_experts == -1:
            global_num_experts = local_num_experts

        M_sum = compute_aligned_M(
            M=topk_ids.size(0),
            num_topk=topk_ids.size(1),
            local_num_experts=local_num_experts,
            alignment=get_mk_alignment_for_contiguous_layout(
                is_blockwise=self.block_wise
            )[0],
            expert_tokens_meta=expert_tokens_meta,
        )

        a1q_perm = _resize_cache(workspace13.view(dtype=quant_dtype), (M_sum, K))
        is_block_wise_quant = is_channel_wise_quant = False
        if self.quant_config.use_fp8_w8a8 or self.quant_config.use_int8_w8a8:
            is_block_wise_quant = self.block_shape is not None
            is_channel_wise_quant = not is_block_wise_quant

        a1q, a1q_scale, expert_ids, inv_perm, expert_num_tokens = deepgemm_moe_permute(
            aq=a1q,
            aq_scale=a1q_scale,
            topk_ids=topk_ids,
            local_num_experts=local_num_experts,
            expert_map=expert_map,
            expert_tokens_meta=expert_tokens_meta,
            aq_out=a1q_perm,
            is_block_wise_quant=is_block_wise_quant,
            is_channel_wise_quant=is_channel_wise_quant,
        )
        assert a1q.size(0) == M_sum

        mm1_out = _resize_cache(workspace2, (M_sum, N))

        nvtx_pushed = False
        if NVTX_PROFILE:
            if (
                ppu_envs.VLLM_SAIL_NVTX_DUMP_TOPK
                and not torch.cuda.is_current_stream_capturing()
            ):
                num_activated_experts = (expert_num_tokens > 0).sum().item()
                th_nvtx_range_push(
                    f"MoE,M_{hidden_states.shape[0]}_E_{w1.shape[0]}_H_{w1.shape[2]}_In_{w1.shape[1]}_topk_{topk_ids.shape[1]}_topkids{expert_num_tokens.flatten().cpu().tolist()}_unique_{num_activated_experts}"
                )
                nvtx_pushed = True

        # calculate expert_first_token_offset for deepgemm
        experts_for_rows = torch.zeros(
            local_num_experts, dtype=torch.int32, device="cuda"
        )
        counts = expert_num_tokens
        min_n = min(counts.size(0), local_num_experts)
        if min_n > 0:
            experts_for_rows[:min_n] = counts[:min_n]

        if quant_dtype == torch.float8_e4m3fn:
            m_grouped_fp8_gemm_nt_nopad(
                (a1q, a1q_scale),
                (w1, self.w1_scale),
                mm1_out,
                expert_ids,
                experts_for_rows,
            )
            activation_out_dim = self.adjust_N_for_activation(N, activation)
            quant_out = _resize_cache(
                workspace13.view(dtype=torch.float8_e4m3fn),
                (M_sum, activation_out_dim),
            )
            a2q, a2q_scale = self._act_mul_quant(
                input=mm1_out.view(-1, N), output=quant_out, activation=activation
            )

            mm2_out = _resize_cache(workspace2, (M_sum, K))
            m_grouped_fp8_gemm_nt_nopad(
                (a2q, a2q_scale),
                (w2, self.w2_scale),
                mm2_out,
                expert_ids,
                experts_for_rows,
            )
        elif quant_dtype == torch.int8:
            best_config = get_deep_gemm_config(M_sum, N, K, num_groups=E)
            m_grouped_int8_gemm_nt_nopad(
                (a1q, a1q_scale),
                (w1, self.w1_scale),
                mm1_out,
                expert_ids,
                experts_for_rows,
                configs=best_config,
            )
            activation_out_dim = self.adjust_N_for_activation(N, activation)
            quant_out = _resize_cache(
                workspace13.view(dtype=torch.int8), (M_sum, activation_out_dim)
            )

            a2q, a2q_scale = self._act_mul_quant(
                input=mm1_out.view(-1, N), output=quant_out, activation=activation
            )

            mm2_out = _resize_cache(workspace2, (M_sum, K))
            best_config = get_deep_gemm_config(
                a2q.shape[0],
                w2.shape[1],
                a2q.shape[-1],
                num_groups=E,
            )
            m_grouped_int8_gemm_nt_nopad(
                (a2q, a2q_scale),
                (w2, self.w2_scale),
                mm2_out,
                expert_ids,
                experts_for_rows,
                configs=best_config,
            )
        elif self.quant_config.use_mxfp4_w4a16 or self.quant_config.use_int4_w4a16:
            if self.quant_config.use_mxfp4_w4a16:
                w1_scale = self.w1_scale.view(torch.uint8)
                w2_scale = self.w2_scale.view(torch.uint8)
            else:
                w1_scale, w2_scale = self.w1_scale, self.w2_scale
            m_grouped_w4a16_gemm_nt_nopad(
                a1q,
                (w1, w1_scale),
                mm1_out,
                expert_ids,
                experts_for_rows,
            )
            activation_out_dim = self.adjust_N_for_activation(N, activation)
            quant_out = _resize_cache(workspace13, (M_sum, activation_out_dim))
            a2q, _ = self._act_mul_quant(
                input=mm1_out.view(-1, N), output=quant_out, activation=activation
            )
            mm2_out = _resize_cache(workspace2, (M_sum, K))
            m_grouped_w4a16_gemm_nt_nopad(
                a2q,
                (w2, w2_scale),
                mm2_out,
                expert_ids,
                experts_for_rows,
            )
        else:
            m_grouped_bf16_gemm_nt_nopad(a1q, w1, mm1_out, expert_ids, experts_for_rows)
            activation_out_dim = self.adjust_N_for_activation(N, activation)
            quant_out = _resize_cache(workspace13, (M_sum, activation_out_dim))
            a2q, a2q_scale = self._act_mul_quant(
                input=mm1_out.view(-1, N), output=quant_out, activation=activation
            )

            mm2_out = _resize_cache(workspace2, (M_sum, K))
            m_grouped_bf16_gemm_nt_nopad(a2q, w2, mm2_out, expert_ids, experts_for_rows)

        if apply_router_weight_on_input:
            assert topk_weights is not None
            # topk_weights = torch.ones_like(topk_weights)

        if nvtx_pushed:
            th_nvtx_range_pop()

        deepgemm_unpermute_and_reduce(
            a=mm2_out,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            inv_perm=inv_perm,
            expert_map=expert_map,
            output=output,
        )


class PPUDeepGemmExpertsW4FA16MMA(PPUDeepGemmExperts):
    @staticmethod
    def _supports_current_device() -> bool:
        # w4fa16_mma requires sm90+ on PPU; disable on sm80
        if current_platform.is_device_capability((8, 0)):
            return False
        return is_deep_gemm_supported()

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (kMxfp4Static, None),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        return mk.FusedMoEExpertsModular.moe_problem_size(self, a1, w1, w2, topk_ids)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        assert self.quant_config.use_mxfp4_w4a16

        a1q = hidden_states
        _, N, K = w1.size()
        K = K * 2

        local_num_experts = w1.size(0)
        if global_num_experts == -1:
            global_num_experts = local_num_experts

        assert w2.size(1) == K

        M_sum = compute_aligned_M(
            M=topk_ids.size(0),
            num_topk=topk_ids.size(1),
            local_num_experts=local_num_experts,
            alignment=get_mk_alignment_for_contiguous_layout()[0],
            expert_tokens_meta=expert_tokens_meta,
        )
        mm1_out = _resize_cache(workspace2, (M_sum, N))

        use_fused_path = ppu_envs.VLLM_SAIL_DEEPGEMM_MOE_TP_FUSED and expert_map is None

        if use_fused_path:
            # ── fused path: moe_align + GEMM1 fused (gather read) ──
            logger.info_once("Using PPU DeepGEMM fused moe.")
            (
                configs_list,
                m_rows,
                expert_ids_and_cumsum,
                sorted_token_ids,
                aligned_num_m_blocks,
                inv_perm,
                expert_ids,
            ) = moe_align_block_size(
                a1q,
                w1,
                topk_ids,
                perchannel_quant=False,
            )

            m_grouped_w4a16_gemm_nt_fused(
                a1q,
                (w1, self.w1_scale),
                mm1_out,
                m_rows,
                expert_ids_and_cumsum,
                sorted_token_ids,
                aligned_num_m_blocks,
                configs_list,
            )
            experts_for_rows = m_rows
            inv_perm = inv_perm.view(topk_ids.size(0), topk_ids.size(1))

        else:
            # ── nopad path: deepgemm_moe_permute + GEMM1 nopad ──
            a1q_perm = _resize_cache(workspace13.view(dtype=torch.bfloat16), (M_sum, K))
            is_block_wise_quant = is_channel_wise_quant = False
            a1q, _, expert_ids, inv_perm, expert_num_tokens = deepgemm_moe_permute(
                aq=a1q,
                aq_scale=a1q_scale,
                topk_ids=topk_ids,
                local_num_experts=local_num_experts,
                expert_map=expert_map,
                expert_tokens_meta=expert_tokens_meta,
                aq_out=a1q_perm,
                is_block_wise_quant=is_block_wise_quant,
                is_channel_wise_quant=is_channel_wise_quant,
            )
            assert a1q.size(0) == M_sum

            # calculate expert_first_token_offset for deepgemm
            experts_for_rows = torch.zeros(
                local_num_experts, dtype=torch.int32, device=a1q.device
            )
            counts = expert_num_tokens
            min_n = min(counts.size(0), local_num_experts)
            if min_n > 0:
                experts_for_rows[:min_n] = counts[:min_n]

            m_grouped_w4a16_gemm_nt_nopad(
                a1q,
                (w1, self.w1_scale),
                mm1_out,
                expert_ids,
                experts_for_rows,
            )

        activation_out_dim = self.adjust_N_for_activation(N, activation)
        quant_out = _resize_cache(workspace13, (M_sum, activation_out_dim))
        a2q, _ = self._act_mul_quant(
            input=mm1_out.view(-1, N), output=quant_out, activation=activation
        )
        mm2_out = _resize_cache(workspace2, (M_sum, K))
        m_grouped_w4a16_gemm_nt_nopad(
            a2q,
            (w2, self.w2_scale),
            mm2_out,
            expert_ids,
            experts_for_rows,
        )

        if apply_router_weight_on_input:
            assert topk_weights is not None

        deepgemm_unpermute_and_reduce(
            a=mm2_out,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            inv_perm=inv_perm,
            expert_map=expert_map,
            output=output,
        )


# PPU MXFP4 DeepGEMM Experts
class PPUDeepGemmExpertsMXFP4(mk.FusedMoEExpertsModular):
    """
    PPU DeepGEMM-based fused MoE expert implementation for MXFP4.

    This class implements MXFP4 x MXFP4 (both activations and weights are mxfp4)
    on PPU platform using DeepGEMM.
    """

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        # Fused PPU kernels and the upstream fallback share the configuration
        # built by FusedMoEExperts.__init__ via from_configs(moe_config, quant_config).
        self.gemm1_clamp_limit = self.activation_config.clamp_limit
        self.gemm1_alpha = self.activation_config.alpha
        self.gemm1_beta = self.activation_config.beta

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        # MXFP4 (w4a4) requires sm90+ on PPU; disable on sm80
        if current_platform.is_device_capability((8, 0)):
            return False
        return is_deep_gemm_supported()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (kMxfp4Static, kMxfp4Dynamic),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in [
            MoEActivation.SILU,
            MoEActivation.SWIGLUSTEP,
            MoEActivation.SWIGLUOAI,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            # Kimi-K3 latent MoE experts use the SiTU gated activation; the
            # betas flow via moe_config -> base activation() -> situ_and_mul.
            MoEActivation.SITU,
        ]

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    def supports_expert_map(self) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        block_m = get_mk_alignment_for_contiguous_layout(is_mxfp4=True)[0]
        M_sum = compute_aligned_M(
            M, topk, local_num_experts, block_m, expert_tokens_meta
        )
        assert M_sum % block_m == 0

        activation_out_dim = self.adjust_N_for_activation(N, activation)
        workspace1 = (M_sum, max(activation_out_dim, K))
        workspace2 = (M_sum, max(N, K))
        output = (M, K)
        return (workspace1, workspace2, output)

    def _deepgemm_act_quant(
        self,
        input: torch.Tensor,
        activation: MoEActivation,
        activation_out_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Run DeepGEMM's fused activation + MXFP4 quant when applicable.

        `activation_and_mul` folds the activation, the gate*up multiply and the
        MXFP4 downcast into a single kernel, replacing `self.activation` +
        `downcast_to_mxfp4`. It returns a `(uint8 (M, dim / 2), uint16 M-major
        scales)` pair (`QuantMode.MXFP4` defaults to `reorder_scale=True`),
        which is exactly what the nopad MXFP4 GEMM consumes.

        Returns ``None`` when the switch is off, the build/device lacks these
        entry points, or the activation/shape is not supported, so the caller
        falls back.
        """
        if not _fused_act_quant_available():
            return None
        if input.dtype != torch.bfloat16 or not input.is_contiguous():
            return None
        # The kernel packs two MXFP4 values per byte.
        if activation_out_dim % 2 != 0:
            return None

        return _deepgemm_act_mul(
            input,
            activation,
            get_quant_mode().MXFP4,
            self.activation_config,
        )

    def _act_mul_quant(
        self, input: torch.Tensor, output: torch.Tensor, activation: MoEActivation
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M_sum, N = input.size()
        activation_out_dim = self.adjust_N_for_activation(N, activation)

        fused = self._deepgemm_act_quant(input, activation, activation_out_dim)
        if fused is not None:
            return fused

        act_out = torch.empty(
            (M_sum, activation_out_dim), dtype=input.dtype, device=input.device
        )
        self.activation(
            activation,
            act_out,
            input,
        )
        a_q, a_scale = downcast_to_mxfp4(act_out, axis=1)
        return a_q, a_scale

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        assert self.quant_config.quant_dtype == "mxfp4"
        quant_dtype = torch.uint8

        a1q = hidden_states
        E, N, K = w1.size()

        local_num_experts = w1.size(0)
        if global_num_experts == -1:
            global_num_experts = local_num_experts

        # for mxfp4, pack 2 e2m1 qweight into 1 uint8
        # w1.size(2) is hidden_size // 2 and w2.size(1) is hidden_size
        assert w2.size(1) == K * 2

        M_sum = compute_aligned_M(
            M=topk_ids.size(0),
            num_topk=topk_ids.size(1),
            local_num_experts=local_num_experts,
            alignment=get_mk_alignment_for_contiguous_layout(is_mxfp4=True)[0],
            expert_tokens_meta=expert_tokens_meta,
        )

        # The fused path replaces `deepgemm_moe_permute` + nopad GEMM1 by a single
        # kernel pass (`moe_align_block_size` + gather-read fused GEMM1).
        use_fused_path = (
            ppu_envs.VLLM_SAIL_DEEPGEMM_MOE_TP_FUSED
            and expert_map is None
            # The fused fp4 MoE kernel only implements the bias-free epilogue.
            and self.quant_config._w1.bias is None
            and self.quant_config._w2.bias is None
            # Fused kernel constraints: K % 16 == 0 and N % 2 == 0.
            and K % 16 == 0
            and N % 2 == 0
            and a1q.is_contiguous()
        )

        if use_fused_path:
            # ── fused path: moe_align + GEMM1 fused (gather read) ──
            # The kernel writes the compact rows [0, numel), and M_sum equals
            # numel for mxfp4 (M alignment 1) when `expert_map` is None.
            assert M_sum == topk_ids.numel(), (
                f"fused mxfp4 MoE expects M_sum == numel, got M_sum={M_sum} "
                f"and numel={topk_ids.numel()}"
            )
            logger.info_once("Using PPU DeepGEMM fused moe (mxfp4).")
            (
                configs_list,
                m_rows,
                expert_ids_and_cumsum,
                sorted_token_ids,
                aligned_num_m_blocks,
                inv_perm,
                expert_ids,
            ) = moe_align_block_size(
                a1q,
                w1,
                topk_ids,
                perchannel_quant=False,
            )
            experts_for_rows = m_rows
            expert_num_tokens = m_rows
            inv_perm = inv_perm.view(topk_ids.size(0), topk_ids.size(1))
            # The fused kernel reads a plain contiguous (K-major) uint16 SFA,
            # while the activation quant emits a column-major scale view.
            if not a1q_scale.is_contiguous():
                a1q_scale = a1q_scale.contiguous()
        else:
            # ── nopad path: deepgemm_moe_permute + GEMM1 nopad ──
            a1q_perm = _resize_cache(workspace13.view(dtype=quant_dtype), (M_sum, K))
            is_block_wise_quant = self.block_shape is not None
            is_channel_wise_quant = not is_block_wise_quant

            a1q, a1q_scale, expert_ids, inv_perm, expert_num_tokens = (
                deepgemm_moe_permute(
                    aq=a1q,
                    aq_scale=a1q_scale,
                    topk_ids=topk_ids,
                    local_num_experts=local_num_experts,
                    expert_map=expert_map,
                    expert_tokens_meta=expert_tokens_meta,
                    aq_out=a1q_perm,
                    is_block_wise_quant=is_block_wise_quant,
                    is_channel_wise_quant=is_channel_wise_quant,
                )
            )
            assert a1q.size(0) == M_sum

            # calculate expert_first_token_offset for deepgemm
            experts_for_rows = torch.zeros(
                local_num_experts, dtype=torch.int32, device=a1q.device
            )
            counts = expert_num_tokens
            min_n = min(counts.size(0), local_num_experts)
            if min_n > 0:
                experts_for_rows[:min_n] = counts[:min_n]

        mm1_out = _resize_cache(workspace2, (M_sum, N))

        nvtx_pushed = False
        if NVTX_PROFILE:
            if (
                ppu_envs.VLLM_SAIL_NVTX_DUMP_TOPK
                and not torch.cuda.is_current_stream_capturing()
            ):
                num_activated_experts = (expert_num_tokens > 0).sum().item()
                th_nvtx_range_push(
                    f"MoE,M_{hidden_states.shape[0]}_E_{w1.shape[0]}_H_{w1.shape[2]}_In_{w1.shape[1]}_topk_{topk_ids.shape[1]}_topkids{expert_num_tokens.flatten().cpu().tolist()}_unique_{num_activated_experts}"
                )
                nvtx_pushed = True

        if use_fused_path:
            m_grouped_fp4_gemm_nt_fused(
                (a1q, a1q_scale),
                (w1, self.w1_scale),
                mm1_out,
                m_rows,
                expert_ids_and_cumsum,
                sorted_token_ids,
                aligned_num_m_blocks,
                configs_list,
            )
        else:
            m_grouped_fp4_gemm_nt_nopad(
                (a1q, a1q_scale),
                (w1, self.w1_scale),
                self.quant_config._w1.bias,
                mm1_out,
                expert_ids,
                experts_for_rows,
            )

        activation_out_dim = self.adjust_N_for_activation(N, activation)
        if self.gemm1_clamp_limit is not None and activation == MoEActivation.SILU:
            # deepseek_v4
            act_out = torch.empty(
                (M_sum, activation_out_dim), dtype=mm1_out.dtype, device=mm1_out.device
            )
            swiglu_limit_func(
                output=act_out,
                input=mm1_out.view(-1, N),
                swiglu_limit=self.gemm1_clamp_limit,
            )
            a2q, a2q_scale = downcast_to_mxfp4(act_out, axis=1)
        else:
            quant_out = _resize_cache(
                workspace13.view(dtype=torch.uint8),
                (M_sum, activation_out_dim),
            )
            a2q, a2q_scale = self._act_mul_quant(
                input=mm1_out.view(-1, N), output=quant_out, activation=activation
            )

        # for mxfp4, K is hidden_size // 2, need to set `K * 2` here
        mm2_out = _resize_cache(workspace2, (M_sum, K * 2))
        m_grouped_fp4_gemm_nt_nopad(
            (a2q, a2q_scale),
            (w2, self.w2_scale),
            self.quant_config._w2.bias,
            mm2_out,
            expert_ids,
            experts_for_rows,
        )

        if apply_router_weight_on_input:
            assert topk_weights is not None
            # topk_weights = torch.ones_like(topk_weights)

        if nvtx_pushed:
            th_nvtx_range_pop()

        deepgemm_unpermute_and_reduce(
            a=mm2_out,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            inv_perm=inv_perm,
            expert_map=expert_map,
            output=output,
        )

class PPUDeepGemmExpertsMXFP4W4A8(mk.FusedMoEExpertsModular):
    """PPU DeepGEMM fused MoE experts for MXFP4 weights with FP8 activations.

    W4A8: weights are packed MXFP4 (uint8, [E, N, K/2]) preprocessed by
    `deep_gemm.preprocess_weights_and_scales(W4A8_MXFP4_MMA, ...)` at load
    time; activations are per-token FP8. The weight-preprocessing inverse
    scales (`w13_inv_scale` / `w2_inv_scale`) are handed to the W4A8 GEMMs as
    their `inv_scale`, which applies each exactly once inside the kernel and
    keeps the activation row scales plain (`amax / 448`).
    """

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig):
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        self.gemm1_clamp_limit = self.activation_config.clamp_limit
        self.gemm1_alpha = self.activation_config.alpha
        self.gemm1_beta = self.activation_config.beta
        # Attached by the patched make_mxfp4_moe_quant_config; default to 1.0
        # when the quant config predates the w4a8 plumbing.
        self.w13_inv_scale = float(getattr(quant_config, "w13_inv_scale", 1.0))
        self.w2_inv_scale = float(getattr(quant_config, "w2_inv_scale", 1.0))

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        # W4A8-MXFP4-MMA requires sm90+ on PPU; disable on sm80. The fused
        # activation+quant kernel that A2 depends on only exists on PPU 1.5.
        if current_platform.is_device_capability((8, 0)):
            return False
        return is_deep_gemm_supported() and has_fused_act_quant() and is_ppu_15()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (kMxfp4Static, kFp8DynamicTokenSym),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        # Only the activations DeepGEMM's fused activation+quant kernel
        # implements: there is no unfused A2 path for W4A8.
        return activation in [
            MoEActivation.SILU,
            MoEActivation.SWIGLUSTEP,
            MoEActivation.SITU,
        ]

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    @staticmethod
    def _supports_bias() -> bool:
        return False

    def supports_expert_map(self) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        # w1 is [E, N, K/2] packed MXFP4; report the logical K so the
        # upstream pipeline sizes the A1 buffers correctly.
        E, N, K_half = w1.size()
        return E, a1.size(0), N, K_half * 2, topk_ids.size(1)

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        # Per-token activations: no M-block alignment requirement.
        M_sum = compute_aligned_M(
            M, topk, local_num_experts, 1, expert_tokens_meta
        )
        activation_out_dim = self.adjust_N_for_activation(N, activation)
        workspace1 = (M_sum, max(activation_out_dim, K))
        workspace2 = (M_sum, max(N, K))
        output = (M, K)
        return (workspace1, workspace2, output)

    def _act_mul_quant_fp8_channel(
        self, input: torch.Tensor, activation: MoEActivation
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Activation+mul with fused per-token FP8 quant (A2 of W4A8).

        Returns ``(a2q, a2q_scale)`` with plain `amax / 448` row-major [M, 1]
        scales; GEMM2 applies `w2_inv_scale` through its own `inv_scale`.

        There is deliberately no unfused fallback for W4A8: the activation, the
        gate*up multiply and the quantization all have to come from DeepGEMM, so
        an unsupported build/activation/device is a hard error instead of a
        silent (much slower and differently rounded) two-step path.
        """
        if not (has_fused_act_quant() and is_ppu_15()):
            raise RuntimeError(
                "PPUDeepGemmExpertsMXFP4W4A8 requires DeepGEMM's fused "
                "activation+quant kernels on PPU 1.5, but the installed "
                "deep_gemm build does not expose them"
            )
        if input.dtype != torch.bfloat16 or not input.is_contiguous():
            raise RuntimeError(
                "PPUDeepGemmExpertsMXFP4W4A8 fused activation+quant needs a "
                f"contiguous BF16 gate/up buffer, got dtype={input.dtype}, "
                f"shape={tuple(input.shape)}, contiguous={input.is_contiguous()}"
            )

        fused = _deepgemm_act_mul(
            input,
            activation,
            get_quant_mode().FP8_CHANNEL,
            self.activation_config,
        )
        if fused is None:
            raise ValueError(
                f"Activation {activation} is not supported by DeepGEMM's fused "
                "activation+quant kernel; PPUDeepGemmExpertsMXFP4W4A8 has no "
                "unfused fallback"
            )
        return fused

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        assert self.quant_config.quant_dtype == current_platform.fp8_dtype()
        assert a1q_scale is not None

        a1q = hidden_states
        E, N, K_half = w1.size()
        K = K_half * 2
        assert w2.size(1) == K

        local_num_experts = w1.size(0)
        if global_num_experts == -1:
            global_num_experts = local_num_experts

        M_sum = compute_aligned_M(
            M=topk_ids.size(0),
            num_topk=topk_ids.size(1),
            local_num_experts=local_num_experts,
            alignment=1,
            expert_tokens_meta=expert_tokens_meta,
        )

        mm1_out = _resize_cache(workspace2, (M_sum, N))

        use_fused_path = (
            ppu_envs.VLLM_SAIL_DEEPGEMM_MOE_TP_FUSED
            and expert_map is None
            and self.quant_config._w1.bias is None
            and self.quant_config._w2.bias is None
            and K % 16 == 0
            and N % 2 == 0
            and a1q.is_contiguous()
        )

        if use_fused_path:
            # ── fused path: moe_align + GEMM1 fused (gather read) ──
            logger.info_once("Using PPU DeepGEMM fused moe (w4a8).")
            (
                configs_list,
                m_rows,
                expert_ids_and_cumsum,
                sorted_token_ids,
                aligned_num_m_blocks,
                inv_perm,
                expert_ids,
            ) = moe_align_block_size(
                a1q,
                w1,
                topk_ids,
                perchannel_quant=False,
            )
            experts_for_rows = m_rows
            expert_num_tokens = m_rows
            inv_perm = inv_perm.view(topk_ids.size(0), topk_ids.size(1))
            a1q_scale = a1q_scale.contiguous()

            m_grouped_fp8_fp4_gemm_nt_fused(
                (a1q, a1q_scale),
                (w1, self.w1_scale),
                mm1_out,
                m_rows,
                expert_ids_and_cumsum,
                sorted_token_ids,
                aligned_num_m_blocks,
                configs_list,
                inv_scale=self.w13_inv_scale,
            )
        else:
            # ── nopad path: deepgemm_moe_permute + GEMM1 nopad ──
            a1q_perm = _resize_cache(
                workspace13.view(dtype=a1q.dtype), (M_sum, K)
            )
            a1q, a1q_scale, expert_ids, inv_perm, expert_num_tokens = (
                deepgemm_moe_permute(
                    aq=a1q,
                    aq_scale=a1q_scale,
                    topk_ids=topk_ids,
                    local_num_experts=local_num_experts,
                    expert_map=expert_map,
                    expert_tokens_meta=expert_tokens_meta,
                    aq_out=a1q_perm,
                    is_block_wise_quant=False,
                    is_channel_wise_quant=True,
                )
            )
            assert a1q.size(0) == M_sum

            # calculate expert_first_token_offset for deepgemm
            experts_for_rows = torch.zeros(
                local_num_experts, dtype=torch.int32, device=a1q.device
            )
            counts = expert_num_tokens
            min_n = min(counts.size(0), local_num_experts)
            if min_n > 0:
                experts_for_rows[:min_n] = counts[:min_n]

            m_grouped_fp8_fp4_gemm_nt_nopad(
                (a1q, a1q_scale),
                (w1, self.w1_scale),
                mm1_out,
                expert_ids,
                experts_for_rows,
                inv_scale=self.w13_inv_scale,
            )

        a2q, a2q_scale = self._act_mul_quant_fp8_channel(
            input=mm1_out.view(-1, N), activation=activation
        )

        # GEMM2 contracts over the (possibly 128-padded) packed K; pad the
        # activation with zero codes (zero * anything = 0 contribution).
        down_k = w2.size(2) * 2
        if a2q.size(-1) != down_k:
            a2q = torch.nn.functional.pad(a2q, (0, down_k - a2q.size(-1)))

        mm2_out = _resize_cache(workspace2, (M_sum, K))
        m_grouped_fp8_fp4_gemm_nt_nopad(
            (a2q, a2q_scale),
            (w2, self.w2_scale),
            mm2_out,
            expert_ids,
            experts_for_rows,
            inv_scale=self.w2_inv_scale,
        )

        if apply_router_weight_on_input:
            assert topk_weights is not None

        deepgemm_unpermute_and_reduce(
            a=mm2_out,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            inv_perm=inv_perm,
            expert_map=expert_map,
            output=output,
        )


def _w4a8_pad_to_multiple_of_16(value: int) -> int:
    """Pad ``value`` up to a multiple of 16 (acext expanded-row requirement)."""
    return value + (16 - value % 16) % 16


def _w4a8_batched_row_plan(
    expert_num_tokens: list[int], capacity: int
) -> tuple[list[int], list[bool], int]:
    """Reference plan for the expert-major flattening of a BatchedExperts buffer.

    Pure Python so the layout contract is unit-testable without torch or a
    device. ``apply`` builds the same mapping on-device with
    ``arange(E).repeat_interleave(capacity)``; this function is the specification
    that mapping is checked against.

    Args:
        expert_num_tokens: valid token count per local expert (length E).
        capacity: padded tokens per expert slot (T), identical for every expert.

    Returns:
        ``(row_expert_ids, row_is_valid, num_valid)`` for the ``E * capacity``
        flattened rows, ordered expert-major: row ``e * capacity + t`` belongs to
        local expert ``e`` and is valid iff ``t < expert_num_tokens[e]``.
    """
    row_expert_ids: list[int] = []
    row_is_valid: list[bool] = []
    for expert_id, num_tokens in enumerate(expert_num_tokens):
        for slot in range(capacity):
            row_expert_ids.append(expert_id)
            row_is_valid.append(slot < num_tokens)
    return row_expert_ids, row_is_valid, sum(row_is_valid)


def _w4a8_pack_int4_reference(values: list[int]) -> list[int]:
    """Pure-Python spec of DeepGemm's portable packed signed-INT4 convention.

    Empirical source: DeepGEMM-for-sail ``tests/quantization.py:12-23``
    ``pack_standard_int4_weight`` — view int8 as uint8, even-K element takes the
    low nibble (``& 0x0F``), odd-K element takes the high nibble (``<< 4``), OR
    them. Signed two's-complement nibbles (zero is 0, -8 is 0x8, 7 is 0x7).
    No torch/device needed so the convention is unit-testable; the on-device
    weight path is a byte-preserving ``int8 -> uint8`` view of the checkpoint
    pack followed by ``preprocess_a8w4_weight`` (device permutation).
    """
    assert len(values) % 2 == 0, "INT4 pack requires an even element count"
    packed: list[int] = []
    for i in range(0, len(values), 2):
        assert -8 <= values[i] <= 7 and -8 <= values[i + 1] <= 7
        lo = values[i] & 0x0F
        hi = values[i + 1] & 0x0F
        packed.append(lo | (hi << 4))
    return packed


def _w4a8_unpack_int4_reference(packed: list[int]) -> list[int]:
    """Inverse of :func:`_w4a8_pack_int4_reference` (sign-extend each nibble)."""
    values: list[int] = []
    for byte in packed:
        lo = byte & 0x0F
        hi = (byte >> 4) & 0x0F
        values.append(lo if lo < 8 else lo - 16)
        values.append(hi if hi < 8 else hi - 16)
    return values


def _w4a8_checkpoint_T_reference(packed: list[int]) -> list[int]:
    """Pure-Python spec of the K32-group 2-byte transpose ``T``.

    Source: DeepGEMM-for-sail ``common_preprocess.hpp:258-266`` — view each
    16-byte K32 group as ``[j1=2, j2=4, b=2]``, ``transpose(-3,-2)`` ->
    ``[j2=4, j1=2, b=2]``, flatten. ``new[j2*4+j1*2+b] = old[j1*8+j2*2+b]``.
    A synthetic single-card probe proved the checkpoint bytes are
    ALREADY in this ``T`` order (cos 0.9998), so feeding them straight to
    ``preprocess_a8w4_weight`` applies ``T`` a second time -> silent numeric
    error. ``T`` has order 3 (four 3-cycles + four fixed points on 16 bytes);
    it is NOT self-inverse.
    """
    assert len(packed) % 16 == 0, "T operates on whole 16-byte K32 groups"
    out = [0] * len(packed)
    for base in range(0, len(packed), 16):
        for j1 in range(2):
            for j2 in range(4):
                for b in range(2):
                    out[base + j2 * 4 + j1 * 2 + b] = packed[base + j1 * 8 + j2 * 2 + b]
    return out


def _w4a8_undo_checkpoint_T_reference(packed: list[int]) -> list[int]:
    """Inverse of :func:`_w4a8_checkpoint_T_reference` (``T^-1``, byte level).

    Recovers portable plain order from checkpoint ``T``-order bytes so that
    ``preprocess_a8w4_weight`` (whose internal ``T`` is unchanged) sees the
    portable input it expects. ``new[j1*8+j2*2+b] = old[j2*4+j1*2+b]``.
    Byte gather table (16-byte group): ``[0,1,4,5,8,9,12,13,2,3,6,7,10,11,14,15]``;
    nibble expansion == ``Tinv.first32`` from the A1b report. ``T^-1 != T``.
    """
    assert len(packed) % 16 == 0, "T^-1 operates on whole 16-byte K32 groups"
    out = [0] * len(packed)
    for base in range(0, len(packed), 16):
        for j1 in range(2):
            for j2 in range(4):
                for b in range(2):
                    out[base + j1 * 8 + j2 * 2 + b] = packed[base + j2 * 4 + j1 * 2 + b]
    return out


def _w4a8_undo_checkpoint_T(weight_u8: "torch.Tensor") -> "torch.Tensor":
    """Device ``T^-1``: undo the checkpoint's K32-group 2-byte transpose.

    ``weight_u8`` is contiguous uint8 ``[..., K/2]``. Reshape to
    ``[..., K/32, 4, 2, 2]``, ``transpose(-3,-2)`` -> ``[..., K/32, 2, 4, 2]``,
    flatten back to ``[..., K/2]``. This is the exact inverse of the ``T`` step
    inside ``preprocess_a8w4_weight`` (``common_preprocess.hpp:262``); applying
    it first cancels that step so the checkpoint's pre-existing ``T`` order is
    not permuted twice. Pure device reshape/transpose, no host loop, no sync.
    """
    *lead, k_half = weight_u8.shape
    assert k_half % 16 == 0, (
        f"W4A8 checkpoint T^-1 needs K/2={k_half} divisible by 16 (K%32==0)"
    )
    groups = k_half // 16
    x = weight_u8.reshape(*lead, groups, 4, 2, 2)
    x = x.transpose(-3, -2).flatten(-3).contiguous()
    return x.reshape(*lead, k_half)


class PPUAcextW4A8Int8Fallback(mk.FusedMoEExpertsModular):
    """Fallback only (NOT selected by default): acext-based W4A8-INT8 experts.

    This is the original assembly shell around **acext**
    ``fusedmoe_wrapper(use_int8_w4a8=True)``. It is retained as a fallback
    reference only: on-card runs showed it is structurally blocked on the
    current sail DeepEP LL prepare (``expects_unquantized_inputs=True`` ->
    ``defer_input_quant=True`` -> ``deepep_ll.py`` rejects defer). The default
    backend now uses :class:`PPUDeepGemmExpertsW4A8Int8` (DeepGemm native masked
    INT4xINT8). This class is not in the default candidate list; keep it for
    reference / future manual selection, do not delete.

    Layout: DeepEP low-latency dispatch produces ``BatchedExperts`` ``[E, T, K]``
    plus a device-side ``expert_num_tokens``. acext consumes a 2-D ``[M, K]``
    buffer with ``topk_ids``/``topk_weights``; the batched buffer is already
    expert-major and contiguous, so the conversion is a zero-copy ``reshape``
    plus a synthetic top-k=1 routing table (no host sync; ``expert_num_tokens_cpu``
    is None on this path). ``finalize_weight_and_reduce_impl`` returns
    ``TopKWeightAndReduceDelegate`` because the DeepEP LL combine applies the
    routing weights; the wrapper is fed **ones** so weights apply exactly once.
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int,
        num_dispatchers: int,
    ):
        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Fallback only: acext consumes the checkpoint pack after the legacy view
        # relabel [E, 2I, K/2] -> [E, K, I] (pack_factor = 8 // 4 = 2 for INT4).
        # Byte-preserving; mirrors the legacy W4AInt8MoEMethod relabel.
        pack_factor = 2
        w13 = layer.w13_weight
        s13 = w13.shape
        layer.w13_weight = torch.nn.Parameter(
            w13.view(s13[0], s13[2] * pack_factor, s13[1] // pack_factor),
            requires_grad=False,
        )
        w2 = layer.w2_weight
        s2 = w2.shape
        layer.w2_weight = torch.nn.Parameter(
            w2.view(s2[0], s2[2] * pack_factor, s2[1] // pack_factor),
            requires_grad=False,
        )

    @property
    def expects_unquantized_inputs(self) -> bool:
        # acext quantizes activations to INT8 per token inside the kernel, so
        # prepare must defer input quantization and dispatch BF16/FP16.
        return True

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def _supports_current_device() -> bool:
        from vllm_sail.model_executor.layers.fused_moe.experts.acext import (
            is_acext_supported,
        )

        return is_acext_supported()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (kInt4W4A8StaticChannelSym, kInt8DynamicTokenSym),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    @staticmethod
    def _supports_bias() -> bool:
        return False

    def supports_expert_map(self) -> bool:
        # DeepEP LL already delivers local-expert shards; no extra mapping.
        return False

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        # Weight application and reduction happen in the DeepEP combine kernel.
        return TopKWeightAndReduceDelegate()

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        # After the acext view relabel w1 is [E, K, I] and w2 is [E, I, K/2]:
        # the logical gate+up width is 2*I, not w1.size(1).
        E, K, intermediate = w1.size()
        N = 2 * intermediate
        M = a1.size(1) if a1.dim() == 3 else a1.size(0)
        return E, M, N, K, topk_ids.size(1)

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        # acext manages its own intermediates, so only the batched output buffer
        # has to be sized here.
        assert self.num_dispatchers is not None
        assert self.max_num_tokens is not None
        capacity = self.max_num_tokens * self.num_dispatchers
        return ((0,), (0,), (local_num_experts, capacity, K))

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        from vllm_sail.utils.acext import load_acext

        load_acext()
        from acext import fusedmoe_wrapper, get_enum_from_booleans

        assert activation == MoEActivation.SILU, (
            f"Only SiLU activation is supported, not {activation}."
        )
        assert hidden_states.dim() == 3, (
            "DeepEP LL batched activations must be [E, T, K], got "
            f"{tuple(hidden_states.shape)}"
        )
        assert expert_tokens_meta is not None
        expert_num_tokens = expert_tokens_meta.expert_num_tokens
        assert expert_num_tokens is not None, (
            "Batched W4A8 requires device-side expert_num_tokens"
        )
        # The proven legacy numeric path feeds acext unquantized activations and
        # lets the kernel do the per-token INT8 quantization. Fail loudly rather
        # than silently mis-feed a pre-quantized dispatch buffer.
        assert hidden_states.dtype in (torch.bfloat16, torch.float16), (
            "PPUDeepGemmExpertsW4A8Int8 expects BF16/FP16 activations (acext "
            f"quantizes internally), got {hidden_states.dtype}"
        )
        assert a1q_scale is None, (
            "PPUDeepGemmExpertsW4A8Int8 does not consume pre-quantized "
            "activation scales; enable deferred input quantization"
        )

        num_local_experts, capacity, K = hidden_states.shape
        assert w1.size(0) == num_local_experts and w1.size(1) == K, (
            f"acext w13 layout mismatch: w1={tuple(w1.shape)} vs "
            f"activations={tuple(hidden_states.shape)}"
        )

        device = hidden_states.device
        # Zero the slots DeepEP did not fill so padded rows cannot carry NaN/Inf
        # into the GEMM. Device-side mask: no host sync, CUDA-graph safe.
        slots = torch.arange(capacity, device=device)
        valid = slots.unsqueeze(0) < expert_num_tokens.unsqueeze(1)
        x = hidden_states * valid.unsqueeze(-1).to(hidden_states.dtype)
        x = x.reshape(num_local_experts * capacity, K)
        out = output.reshape(num_local_experts * capacity, K)

        # Synthetic top-k=1 routing: flattened row e*capacity+t belongs to local
        # expert e. See _w4a8_batched_row_plan for the reference specification.
        row_expert = torch.arange(
            num_local_experts, device=device, dtype=torch.int32
        ).repeat_interleave(capacity)
        row_ids = row_expert.unsqueeze(1)
        # Delegate: the DeepEP combine applies the real routing weights, so the
        # wrapper must not apply them a second time.
        row_weights = torch.ones(
            (num_local_experts * capacity, 1), dtype=torch.float32, device=device
        )

        # Q_type is an explicit constant. Never derive it from quant_config
        # flags: quant_dtype == torch.int8 makes use_int8_w8a8 True, which would
        # silently select the W8A8 kernel instead of W4A8.
        Q_type = get_enum_from_booleans(
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            use_fp8_w8a16=False,
            use_int8_w4a8=True,
        )

        # ep_rank=0 / ep_size=1: w1/w2 are already local-expert shards, so acext
        # must not filter experts a second time.
        fusedmoe_wrapper(
            x,
            w1,
            w2,
            row_weights,
            row_ids,
            out,
            _w4a8_pad_to_multiple_of_16(num_local_experts * capacity),
            self.quant_config.w1_scale,
            self.quant_config.w2_scale,
            None,
            None,
            None,
            None,
            0,
            1,
            Q_type,
        )


class PPUDeepGemmExpertsW4A8Int8(mk.FusedMoEExpertsModular):
    """Default MK W4A8 experts: DeepGemm native masked INT4-per-channel x INT8.

    GEMM is ``m_grouped_gemm_int8_int4_bf16_nt_masked`` (810E / AC_PPU0010 only;
    ``gemm.hpp:600``). Activations are dispatched by DeepEP LL **as INT8**:
    ``get_fused_moe_quant_config`` declares ``_a1.dtype = torch.int8`` with
    PER_TOKEN / ``block_shape=None``, which makes the LL factory pass
    ``use_int8=True``; the dispatch kernel quantizes the sent tokens
    channel-wise (``scale = amax/127``, one fp32 scale per token row) and this
    class consumes the received ``[E, T, K]`` int8 tensor plus ``[E, T, 1]``
    fp32 scales as-is, then runs gemm1 masked ->
    ``int8_persistent_masked_m_silu_mul_quant`` -> gemm2 masked.
    The masked kernel computes only rows ``< expert_num_tokens[e]``, so padded
    slots never enter the GEMM — this removes the R6 invalid-row hazard without
    a zeroing pass or any host sync (``expert_num_tokens_cpu`` stays None).
    Before the INT8 dispatch change this class quantized the whole padded
    ``[E, BNT x EP, K]`` bf16 recv buffer itself, which dominated the decode
    step because the buffer is orders of magnitude larger than the real
    token count.

    Weights: the checkpoint stores packed signed-INT4 in an int8 container,
    w13 ``[E, 2I, K/2]`` and w2 ``[E, K, I/2]``, with per-channel fp32 scales
    ``[E, n, 1]``. CORRECTION (synthetic single-card probe, cos 0.9998): the
    checkpoint bytes are ALREADY in the K32-group 2-byte transpose (``T``)
    order, NOT portable plain order as an earlier draft assumed.
    ``process_weights_after_loading`` therefore undoes ``T`` first
    (``_w4a8_undo_checkpoint_T``, device reshape/transpose) to recover portable
    plain order, then applies ``preprocess_a8w4_weight`` (whose internal
    ``T + R + XOR 0x88`` is unchanged; ``gemm.hpp:2039-2040``). Without the
    ``T^-1`` step the checkpoint's pre-existing ``T`` is permuted twice ->
    "runs, magnitude normal, content all wrong" (3QA 0/3). The nibble
    convention (even-K low, odd-K high, signed two's-complement) is taken from
    DeepGEMM ``tests/quantization.py:12-23`` ``pack_standard_int4_weight`` and
    locked by pure-Python UT round-trips; see ``_w4a8_pack_int4_reference`` and
    ``_w4a8_undo_checkpoint_T_reference``.

    Layout split: the above T-order contract applies to the
    ``mixed_precision_w4`` checkpoint (``weight_layout="acext_t_order"``,
    int8 container). The ``w4a8_int8`` checkpoint
    (``weight_layout="deepgemm_plain"``, uint8 container) is already in
    portable plain order and skips ``T^-1`` — real-byte golden cross-check
    4096/4096 on layers.3 experts.0 gate/down.

    Group count: ``E = w1.size(0)`` is the local routed-expert EP shard. The
    shared expert is a separate MK module and MTP experts stay bf16
    (unquantized), so neither enters this routed packed path; ``masked_m`` and
    the scales are sized by E, never by the global expert count.

    ``finalize_weight_and_reduce_impl`` returns ``TopKWeightAndReduceDelegate``:
    the DeepEP LL combine applies the routing weights, so the GEMM output stays
    unweighted bf16 ``[E, T, K]``.
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int,
        num_dispatchers: int,
        *,
        weight_layout: str = "acext_t_order",
    ):
        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )
        # Checkpoint byte-order discriminator. "acext_t_order" =
        # mixed_precision_w4 checkpoint (signed-INT4-in-int8, pre-T order,
        # needs T^-1 before preprocess); "deepgemm_plain" = w4a8_int8
        # checkpoint (signed-INT4-in-uint8, portable plain order, preprocess
        # directly). Verified on real checkpoint bytes, 4096/4096 value match.
        assert weight_layout in ("acext_t_order", "deepgemm_plain"), (
            f"Unknown W4A8 weight layout: {weight_layout!r}"
        )
        self.weight_layout = weight_layout
        # Shape constraints asserted at construction (gemm.hpp:604 k%32==0,
        # gemm.hpp:607 n%8==0). gemm1: K=hidden, N=2*inter; gemm2: K=inter,
        # N=hidden. Values are the model geometry, never padded to fit.
        hidden = moe_config.hidden_dim
        inter = moe_config.intermediate_size_per_partition
        assert hidden % 32 == 0, (
            f"W4A8 native masked gemm1 K=hidden={hidden} must be a multiple of "
            "32 (DeepGemm gemm.hpp:604)"
        )
        assert inter % 32 == 0, (
            f"W4A8 native masked gemm2 K=intermediate={inter} must be a "
            "multiple of 32 (DeepGemm gemm.hpp:604)"
        )
        assert (2 * inter) % 8 == 0, (
            f"W4A8 native masked gemm1 N=2*intermediate={2 * inter} must be a "
            "multiple of 8 (DeepGemm gemm.hpp:607)"
        )
        assert hidden % 8 == 0, (
            f"W4A8 native masked gemm2 N=hidden={hidden} must be a multiple of "
            "8 (DeepGemm gemm.hpp:607)"
        )
        self.gemm1_clamp_limit = self.activation_config.clamp_limit
        self.gemm1_alpha = self.activation_config.alpha
        self.gemm1_beta = self.activation_config.beta
        self.activation_situ_beta = (
            moe_config.activation_situ_beta
            if moe_config.activation_situ_beta is not None
            else 1.0
        )
        self.activation_situ_linear_beta = (
            moe_config.activation_situ_linear_beta
            if moe_config.activation_situ_linear_beta is not None
            else -1.0
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # A synthetic single-card probe (cos 0.9998) proved the
        # mixed_precision_w4 checkpoint bytes are ALREADY in the K32-group
        # 2-byte transpose (T) order, NOT portable plain order.
        # preprocess_a8w4_weight applies T again internally
        # (common_preprocess.hpp:262), so feeding that checkpoint straight in
        # permutes twice -> silent numeric error. Undo T first (T^-1, device
        # reshape/transpose) to recover portable plain order, then hand it to
        # the unchanged preprocess (T + R + XOR).
        # The w4a8_int8 (deepgemm-layout) checkpoint is ALREADY in
        # portable plain order (real-byte golden match 4096/4096 against the
        # T-order sibling decoded via T^-1), stored in a uint8 container.
        # For that layout skip T^-1 entirely — applying it would permute
        # plain-order bytes into garbage that still "runs". The kernel
        # contract requires uint8 rhs storage either way (DeepGEMM-for-sail
        # csrc/apis/gemm.hpp: "A8W4 rhs must use portable packed signed-INT4
        # torch.uint8 storage").
        # Per-channel scales are already fp32 [E, n, 1] contiguous from
        # create_weights and are read via quant_config (captured at
        # construction), so they must NOT be replaced here — a new tensor
        # object would leave quant_config.w*_scale stale.
        plain = self.weight_layout == "deepgemm_plain"
        expected_dtype = torch.uint8 if plain else torch.int8
        for name in ("w13_weight", "w2_weight"):
            weight = getattr(layer, name)
            assert weight.dtype == expected_dtype, (
                f"W4A8 layout {self.weight_layout!r} expects {expected_dtype} "
                f"packed checkpoint weight, got {weight.dtype} for {name}"
            )
            weight_u8 = weight.view(torch.uint8)
            if not plain:
                weight_u8 = _w4a8_undo_checkpoint_T(weight_u8)
            permuted = preprocess_a8w4_weight(weight_u8.contiguous())
            replace_parameter(layer, name, permuted)

    @property
    def expects_unquantized_inputs(self) -> bool:
        # INT8 dispatch: the prepare already delivers (int8, per-token fp32
        # scales), so it must NOT defer quantization to this class.
        return False

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def _supports_current_device() -> bool:
        # Native A8W4 INT8 masked kernel is 810E-only (AC_PPU0010 == (8, 0)).
        return (
            is_deep_gemm_supported()
            and current_platform.is_ppu()
            and current_platform.is_device_capability((8, 0))
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (kInt4W4A8StaticChannelSym, kInt8DynamicTokenSym),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    @staticmethod
    def _supports_bias() -> bool:
        return False

    def supports_expert_map(self) -> bool:
        return False

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceDelegate()

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        # w1 is preprocessed uint8 [E, 2I, K/2]; logical N=2I, K=2*w1.size(2).
        E, N, k_half = w1.size()
        K = k_half * 2
        M = a1.size(1) if a1.dim() == 3 else a1.size(0)
        return E, M, N, K, topk_ids.size(1)

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        assert self.num_dispatchers is not None
        assert self.max_num_tokens is not None
        capacity = self.max_num_tokens * self.num_dispatchers
        # gemm1 writes bf16 [E, T, N] into workspace13; silu_mul_quant allocates
        # its own int8 a2q; gemm2 writes the bf16 [E, T, K] output.
        workspace13 = (local_num_experts, capacity, max(K, N))
        workspace2 = (0,)
        output = (local_num_experts, capacity, K)
        return (workspace13, workspace2, output)

    def estimate_expected_m(
        self, global_num_experts: int, max_tokens_per_expert: int, topk: int
    ) -> int:
        dp_meta = (
            get_forward_context().dp_metadata
            if is_forward_context_available()
            else None
        )
        if dp_meta is None:
            logger.warning_once(
                "DPMetadata unavailable. Defaulting expected_m to "
                f"{max_tokens_per_expert}.",
                scope="local",
            )
            return max_tokens_per_expert
        total_num_tokens = dp_meta.num_tokens_across_dp_cpu.sum().item()
        total_num_tokens_replicated = total_num_tokens * topk
        assert global_num_experts != 0
        estimate = round_up(int(total_num_tokens_replicated // global_num_experts), 16)
        estimate = max(estimate, 16)
        estimate = min(max_tokens_per_expert, estimate)
        return estimate

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        from vllm_sail.model_executor.layers.fused_moe.experts.batched_deep_gemm_moe import (
            int8_persistent_masked_m_silu_mul_quant,
        )

        assert activation == MoEActivation.SILU, (
            f"Only SiLU activation is supported, not {activation}."
        )
        assert hidden_states.dim() == 3, (
            "DeepEP LL batched activations must be [E, T, K], got "
            f"{tuple(hidden_states.shape)}"
        )
        assert hidden_states.dtype == torch.int8, (
            "PPUDeepGemmExpertsW4A8Int8 expects the INT8 dispatch payload "
            f"(use_int8=True), got {hidden_states.dtype}"
        )
        assert a1q_scale is not None, (
            "PPUDeepGemmExpertsW4A8Int8 consumes the per-token scales that "
            "DeepEP INT8 dispatch produced; prepare must pass them through "
            "(they are not None when expects_unquantized_inputs is False)"
        )
        assert expert_tokens_meta is not None
        expert_num_tokens = expert_tokens_meta.expert_num_tokens
        assert expert_num_tokens is not None, (
            "Batched W4A8 requires device-side expert_num_tokens"
        )

        E, T, K = hidden_states.shape
        N = w1.size(1)
        assert w1.dtype == torch.uint8 and w2.dtype == torch.uint8, (
            "native masked INT4 weights must be preprocessed uint8"
        )
        assert w1.size(0) == E and w1.size(2) * 2 == K, (
            f"w13 layout mismatch: w1={tuple(w1.shape)} vs activations="
            f"{tuple(hidden_states.shape)}"
        )
        # w2 is [E, K, I/2] with I = N//2; gemm2 K=I, N=K.
        assert w2.size(0) == E and w2.size(1) == K and w2.size(2) * 2 == N // 2, (
            f"w2 layout mismatch: w2={tuple(w2.shape)}, expected [E, {K}, {N // 4}]"
        )
        # Defense-in-depth shape gate (gemm.hpp:604/607) on the actual GEMM dims.
        assert K % 32 == 0 and (N // 2) % 32 == 0, (
            f"masked INT4 requires K%32==0: gemm1 K={K}, gemm2 K={N // 2}"
        )
        assert N % 8 == 0 and K % 8 == 0, (
            f"masked INT4 requires N%8==0: gemm1 N={N}, gemm2 N={K}"
        )

        # Activations arrive already INT8-quantized by the DeepEP dispatch
        # kernel (channel-wise, scale = amax/127 per token row); consume them
        # as-is instead of quantizing the whole padded recv buffer here.
        workspace1 = _resize_cache(workspace13, (E, T, N))
        expected_m = self.estimate_expected_m(
            global_num_experts=global_num_experts,
            max_tokens_per_expert=T,
            topk=topk_ids.size(1),
        )

        int8_int4_m_grouped_gemm_nt_masked(
            (hidden_states, a1q_scale),
            (w1, self.quant_config.w1_scale),
            workspace1,
            expert_num_tokens,
            expected_m,
        )

        a2q, a2q_scale = int8_persistent_masked_m_silu_mul_quant(
            workspace1,
            expert_num_tokens,
            group_size=workspace1.shape[-1] // 2,
            swiglu_limit=self.gemm1_clamp_limit,
            alpha=self.gemm1_alpha,
            beta=self.gemm1_beta,
            is_situ=(activation == MoEActivation.SITU),
            situ_beta=self.activation_situ_beta,
            situ_linear_beta=self.activation_situ_linear_beta,
            # PPU MODIFICATION: begin -- C1 fix: round-to-nearest (half-away-from-
            # zero) to match the entry per_token_quant_int8 operator; the legacy
            # acext path rounds, the native masked path truncated. Default False
            # elsewhere keeps fp8 and W8A8 int8 byte-identical.
            use_rounding=True,
            # PPU MODIFICATION: end
        )

        int8_int4_m_grouped_gemm_nt_masked(
            (a2q, a2q_scale),
            (w2, self.quant_config.w2_scale),
            output,
            expert_num_tokens,
            expected_m,
        )
