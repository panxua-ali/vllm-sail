# SPDX-License-Identifier: Apache-2.0
"""Tests for the sparse MLA prefill head-padding removal patch.

The patch drops ``FlashMLASparseImpl.prefill_padding`` from the flat 64 to the
head count itself on PPU (the kernel picks and masks its own head tile, so no
rows are added); on non-PPU platforms it must stay a pure pass-through of the
upstream value.
"""

from __future__ import annotations

import importlib

import pytest

pytest.importorskip("torch", reason="requires torch")
pytest.importorskip("vllm", reason="requires vLLM")

import vllm_sail  # noqa: E402
import vllm_sail.patch as patch_pkg  # noqa: E402
from vllm_sail.patch.enhancement.attention import (  # noqa: E402
    sparse_mla_prefill_padding as plugin,
)
from vllm_sail.patch.utils import PATCH_MARKER, PATCH_REGISTRY  # noqa: E402

_BACKEND = importlib.import_module("vllm.v1.attention.backends.mla.flashmla_sparse")
_TARGET = f"{plugin._MODULE}.FlashMLASparseImpl.prefill_padding"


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


def _new_impl(num_heads: int):
    """A bare impl instance: the descriptor needs no real __init__."""
    impl = object.__new__(_BACKEND.FlashMLASparseImpl)
    impl.num_heads = num_heads
    return impl


# ---------------------------------------------------------------------------
# Patch wiring
# ---------------------------------------------------------------------------
def test_target_is_registered(installed) -> None:
    registered = {record.target for record in installed}
    assert _TARGET in registered


def test_marker_lands_on_the_descriptor(installed) -> None:
    descriptor = getattr(plugin, "_get_prefill_padding", None)
    assert descriptor is not None
    markers = getattr(descriptor, PATCH_MARKER, None)
    assert isinstance(markers, dict) and _TARGET in markers


def test_descriptor_is_installed_on_the_impl_class(installed) -> None:
    descriptor = vars(_BACKEND.FlashMLASparseImpl)["prefill_padding"]
    assert isinstance(descriptor, property)
    assert descriptor.fset is not None, "the intrinsic assignment must be intercepted"


# ---------------------------------------------------------------------------
# PPU: no padded head rows at all
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "num_heads",
    [1, 8, 9, 12, 16, 17, 24, 32, 33, 48, 64, 96, 128],
)
def test_on_ppu_padding_adds_no_head_rows(
    installed, platform, num_heads: int
) -> None:
    platform(ppu=True)
    impl = _new_impl(num_heads)
    impl.prefill_padding = 64
    # The alignment is the head count itself, so upstream's ``round_up`` is a
    # no-op: no padded query rows are allocated, computed or sliced off.
    assert impl.prefill_padding == num_heads
    assert (num_heads + impl.prefill_padding - 1) // impl.prefill_padding == 1


@pytest.mark.parametrize("num_heads", [1, 12, 17, 33, 48, 64, 96, 128])
def test_on_ppu_setter_ignores_the_requested_alignment(
    installed, platform, num_heads: int
) -> None:
    """Whatever alignment upstream asks for, PPU keeps the head count."""
    platform(ppu=True)
    impl = _new_impl(num_heads)
    impl.prefill_padding = 128
    assert impl.prefill_padding == num_heads


def test_unset_padding_reads_as_upstream_default(installed, platform) -> None:
    """Before ``__init__`` assigns it, the attribute reads as upstream's 64.

    Only reachable on a half-constructed impl: upstream's ``__init__`` always
    assigns ``self.prefill_padding = 64`` before anything sizes the workspace.
    """
    platform(ppu=True)
    assert _new_impl(200).prefill_padding == 64


# ---------------------------------------------------------------------------
# Non-PPU: pure delegation to upstream
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("num_heads", [1, 16, 32, 64])
def test_off_ppu_keeps_the_upstream_padding(
    installed, platform, num_heads: int
) -> None:
    platform(ppu=False)
    impl = _new_impl(num_heads)
    impl.prefill_padding = 64
    assert impl.prefill_padding == 64


def test_non_positive_head_count_falls_back(installed, platform) -> None:
    platform(ppu=True)
    impl = _new_impl(0)
    impl.prefill_padding = 64
    assert impl.prefill_padding == 64
