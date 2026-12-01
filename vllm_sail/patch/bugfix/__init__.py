# SPDX-License-Identifier: Apache-2.0
"""Upstream fixes with explicit installation and dependency-free imports."""


def install() -> None:
    from vllm_sail.patch.bugfix import (
        async_llm_shutdown,
        deepseek_v41_replay_padding,
        dp_idle_mtp_dummy_batch,
        glm5_next_int8_mla_dequant,
        moe_short_padding_mask,
        numa_bind_default,
        pynccl_uint16_gather,
        qwen4_exp_hc_pad,
        qwen4_exp_ple_quant_scheme,
    )

    async_llm_shutdown.install()
    dp_idle_mtp_dummy_batch.install()
    deepseek_v41_replay_padding.install()
    glm5_next_int8_mla_dequant.install()
    moe_short_padding_mask.install()
    numa_bind_default.install()
    pynccl_uint16_gather.install()
    qwen4_exp_hc_pad.install()
    qwen4_exp_ple_quant_scheme.install()
