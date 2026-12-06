"""Wave 1 Step 1e kernels: fused Decode Indexer scoring + explicit sparse ``block_k``.

CPU-runnable tests pin the public argument contract of
:func:`hhsa.kernels.triton_indexer_score.triton_indexer_score_decode` and the ``block_k``
contract of :func:`hhsa.kernels.triton_sparse.triton_sparse_attention` (including the
``ksel < 16`` clamp and the unchanged default tile). Numerical parity tests need CUDA
(ROCm exposes itself through the ``torch.cuda`` API), skip cleanly on CPU-only hosts, and
are ready for MI300X ROCm validation where they compare against
`TokenIndexer.score_from_qk` / `TokenIndexer.score_candidates` and the dense attention
reference.
"""

from __future__ import annotations

import pytest
import torch

from hhsa.core.contracts import AttentionInputs
from hhsa.core.indexer import IndexerConfig, TokenIndexer
from hhsa.kernels import triton_indexer_score as score_kernel
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.kernels.triton_sparse import (
    TRITON_AVAILABLE as SPARSE_TRITON_AVAILABLE,
    _resolve_block_k,
    triton_available as triton_sparse_available,
    triton_sparse_attention,
)

HIDDEN = 32

CUDA_INDEXER = pytest.mark.skipif(
    not score_kernel.triton_indexer_score_available(),
    reason="requires CUDA/ROCm and Triton",
)
CUDA_SPARSE = pytest.mark.skipif(
    not triton_sparse_available(),
    reason="requires CUDA/ROCm and Triton",
)


@pytest.fixture(autouse=True)
def _exact_fp32_reference():
    """Keep the PyTorch parity reference in true FP32 (never a TF32 downcast)."""
    previous_precision = torch.get_float32_matmul_precision()
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cpu_query(hq: int = 4, d: int = 8) -> torch.Tensor:
    return torch.randn((1, hq, 1, d))


def _cpu_keys(n: int = 8, d: int = 8) -> torch.Tensor:
    return torch.randn((1, 1, n, d))


def _cpu_selection(ksel: int = 4) -> torch.Tensor:
    return torch.zeros((1, 1, ksel), dtype=torch.int64)


def _make_indexer(
    dtype: torch.dtype, *, hq: int, d: int, with_w: bool, device: torch.device
) -> TokenIndexer:
    torch.manual_seed(1234)
    config = IndexerConfig(
        num_q_heads=hq,
        num_k_heads=1,
        head_dim=d,
        use_head_weights=with_w,
        use_qk_norm=True,
    )
    indexer = TokenIndexer(HIDDEN, config).to(device=device, dtype=dtype)
    indexer.eval()
    for param in indexer.parameters():
        param.requires_grad_(False)
    return indexer


def _project_decode(
    indexer: TokenIndexer,
    *,
    n_blk: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Project one Decode query and ``n_blk`` cached block keys through the reference API."""
    d = indexer.head_dim
    with torch.no_grad():
        hidden_q = torch.randn((1, 1, HIDDEN), device=device, dtype=dtype)
        q_pos = torch.full((1, 1), max(n_blk - 1, 0), device=device, dtype=torch.long)
        q_idx = indexer.project_q(hidden_q, q_pos)
        if n_blk > 0:
            hidden_k = torch.randn((1, n_blk, HIDDEN), device=device, dtype=dtype)
            k_pos = torch.arange(n_blk, device=device, dtype=torch.long).unsqueeze(0)
            k_idx = indexer.project_k(hidden_k, k_pos)
        else:
            k_idx = torch.empty((1, 1, 0, d), device=device, dtype=dtype)
        w_idx = indexer.project_w(hidden_q)
    return hidden_q, q_pos, q_idx, k_idx, w_idx


def _assert_score_close(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype) -> None:
    assert actual.dtype == torch.float32
    assert actual.shape == expected.shape
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    else:
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-3)


def _reference_score_from_qk(
    indexer: TokenIndexer,
    q_idx: torch.Tensor,
    k_idx: torch.Tensor,
    w_idx: torch.Tensor | None,
) -> torch.Tensor:
    """Call `TokenIndexer.score_from_qk` on its independent PyTorch reference path.

    Wave 1 inference integration may dispatch the same method to the fused Triton kernel
    under `no_grad`; that must not turn these parity tests into kernel-vs-kernel comparisons.
    The projected tensors are detached, so enabling grad here builds no autograd graph but
    selects the reference implementation.
    """
    with torch.enable_grad():
        return indexer.score_from_qk(q_idx, k_idx, w_idx)


def _reference_score_candidates(
    indexer: TokenIndexer,
    hidden_q: torch.Tensor,
    q_pos: torch.Tensor,
    k_idx: torch.Tensor,
    cand_slots: torch.Tensor,
) -> torch.Tensor:
    """Call `TokenIndexer.score_candidates` on its independent PyTorch reference path."""
    with torch.enable_grad():
        return indexer.score_candidates(hidden_q, q_pos, k_idx, cand_slots)


# ---------------------------------------------------------------------------
# CPU-runnable contract tests: fused Indexer scoring
# ---------------------------------------------------------------------------


def test_triton_indexer_score_available_matches_contract():
    assert isinstance(score_kernel.TRITON_AVAILABLE, bool)
    expected = score_kernel.TRITON_AVAILABLE and torch.cuda.is_available()
    assert score_kernel.triton_indexer_score_available() == expected


def test_indexer_score_decode_rejects_cpu_tensors():
    with pytest.raises(ValueError, match="q_idx must be a CUDA tensor"):
        score_kernel.triton_indexer_score_decode(_cpu_query(), _cpu_keys(), scaling=0.5)


@pytest.mark.parametrize(
    "q_shape,k_shape,error",
    [
        ((4, 1, 8), (1, 1, 8, 8), "q_idx must be 4D"),
        ((2, 4, 1, 8), (1, 1, 8, 8), "q_idx must hold exactly one Decode token"),
        ((1, 4, 2, 8), (1, 1, 8, 8), "q_idx must hold exactly one Decode token"),
        ((1, 0, 1, 8), (1, 1, 8, 8), "q_idx Hq"),
        ((1, 17, 1, 8), (1, 1, 8, 8), "q_idx Hq"),
        ((1, 4, 1, 0), (1, 1, 8, 0), "q_idx D"),
        ((1, 4, 1, 257), (1, 1, 8, 257), "q_idx D"),
        ((1, 4, 1, 8), (1, 1, 8), "k_idx must be 4D"),
        ((1, 4, 1, 8), (1, 2, 8, 8), "k_idx must have one batch element"),
        ((1, 4, 1, 8), (2, 1, 8, 8), "k_idx must have one batch element"),
        ((1, 4, 1, 8), (1, 1, 8, 7), "k_idx head dim"),
    ],
)
def test_indexer_score_decode_rejects_bad_shapes(q_shape, k_shape, error):
    with pytest.raises(ValueError, match=error):
        score_kernel.triton_indexer_score_decode(
            torch.randn(q_shape), torch.randn(k_shape), scaling=0.5
        )


@pytest.mark.parametrize(
    "q_dtype,k_dtype,name",
    [
        (torch.float64, torch.float32, "q_idx"),
        (torch.float32, torch.float16, "k_idx"),
        (torch.int32, torch.float32, "q_idx"),
    ],
)
def test_indexer_score_decode_rejects_unsupported_dtypes(q_dtype, k_dtype, name):
    q = torch.empty((1, 4, 1, 8), dtype=q_dtype)
    k = torch.empty((1, 1, 8, 8), dtype=k_dtype)
    with pytest.raises(ValueError, match=f"{name} must be FP32 or BF16"):
        score_kernel.triton_indexer_score_decode(q, k, scaling=0.5)


@pytest.mark.parametrize(
    "w_shape",
    [(1, 4, 2), (1, 5, 1), (4, 1), (1, 4, 1, 1), (1, 4)],
)
def test_indexer_score_decode_rejects_bad_weight_shape(w_shape):
    with pytest.raises(ValueError, match=r"w_idx must be \[1, 4, 1\]"):
        score_kernel.triton_indexer_score_decode(
            _cpu_query(), _cpu_keys(), torch.randn(w_shape), scaling=0.5
        )


def test_indexer_score_decode_rejects_bad_weight_dtype():
    with pytest.raises(ValueError, match="w_idx must be FP32 or BF16"):
        score_kernel.triton_indexer_score_decode(
            _cpu_query(), _cpu_keys(), torch.randn((1, 4, 1), dtype=torch.float16), scaling=0.5
        )


@pytest.mark.parametrize("cand_shape", [(1, 2, 4), (4,), (1, 1, 4, 1)])
def test_indexer_score_decode_rejects_bad_candidate_shape(cand_shape):
    cand = torch.zeros(cand_shape, dtype=torch.int64)
    with pytest.raises(ValueError, match=r"cand_slots must be \[1, 1, M\]"):
        score_kernel.triton_indexer_score_decode(
            _cpu_query(), _cpu_keys(), scaling=0.5, cand_slots=cand
        )


def test_indexer_score_decode_rejects_bad_candidate_dtype():
    cand = torch.zeros((1, 1, 4), dtype=torch.float32)
    with pytest.raises(ValueError, match="cand_slots must be int32 or int64"):
        score_kernel.triton_indexer_score_decode(
            _cpu_query(), _cpu_keys(), scaling=0.5, cand_slots=cand
        )


@pytest.mark.parametrize("scaling", [float("nan"), float("inf"), float("-inf")])
def test_indexer_score_decode_rejects_non_finite_scaling(scaling):
    with pytest.raises(ValueError, match="scaling must be finite"):
        score_kernel.triton_indexer_score_decode(_cpu_query(), _cpu_keys(), scaling=scaling)


def test_indexer_score_decode_rejects_non_numeric_scaling():
    with pytest.raises(TypeError, match="scaling must be a real number"):
        score_kernel.triton_indexer_score_decode(_cpu_query(), _cpu_keys(), scaling="0.5")


# ---------------------------------------------------------------------------
# CPU-runnable contract tests: sparse attention ``block_k``
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_block_k", [0, -16, 8, 15, 17, 96, 512, 64.0, True, "128"])
def test_sparse_attention_rejects_invalid_block_k(bad_block_k):
    q = torch.randn((1, 2, 1, 8))
    k = torch.randn((1, 1, 4, 8))
    with pytest.raises(ValueError, match="block_k"):
        triton_sparse_attention(q, k, k, _cpu_selection(), 0.5, block_k=bad_block_k)


@pytest.mark.parametrize("block_k", [16, 32, 64, 128, 256])
def test_sparse_attention_accepts_valid_block_k(block_k):
    """Valid tiles must pass the block_k gate and only then hit the device/availability gate."""
    q = torch.randn((1, 2, 1, 8))
    k = torch.randn((1, 1, 4, 8))
    error_type, message = (
        (ValueError, "must share a CUDA device")
        if SPARSE_TRITON_AVAILABLE
        else (RuntimeError, "triton is not available")
    )
    with pytest.raises(error_type, match=message):
        triton_sparse_attention(q, k, k, _cpu_selection(), 0.5, block_k=block_k)


@pytest.mark.skipif(not SPARSE_TRITON_AVAILABLE, reason="requires Triton")
@pytest.mark.parametrize(
    "block_k,ksel,expected",
    [
        (None, 1, 1),
        (None, 5, 8),
        (None, 64, 64),
        (None, 65, 64),
        (None, 4096, 64),  # untouched default: min(64, next_power_of_2(ksel))
        (16, 5, 8),  # ksel < 16 must clamp to a legal tile, not crash
        (16, 16, 16),
        (64, 4096, 64),
        (128, 5, 8),
        (128, 100, 128),
        (128, 129, 128),
        (256, 513, 256),
    ],
)
def test_resolve_block_k(block_k, ksel, expected):
    assert _resolve_block_k(block_k, ksel) == expected


# ---------------------------------------------------------------------------
# CUDA/ROCm parity: fused Indexer scoring vs TokenIndexer
# ---------------------------------------------------------------------------


@CUDA_INDEXER
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("n_out", [0, 1, 13, 127, 513, 4097])
@pytest.mark.parametrize("with_w", [False, True], ids=["w_none", "w_set"])
@pytest.mark.parametrize("use_cand", [False, True], ids=["full", "cand"])
def test_indexer_score_decode_matches_reference(dtype, n_out, with_w, use_cand):
    device = torch.device("cuda")
    hq, d = 4, 128
    indexer = _make_indexer(dtype, hq=hq, d=d, with_w=with_w, device=device)
    n_blk = 257 if use_cand else n_out
    hidden_q, q_pos, q_idx, k_idx, w_idx = _project_decode(
        indexer, n_blk=n_blk, dtype=dtype, device=device
    )

    with torch.no_grad():
        if use_cand:
            slots = torch.randint(0, max(n_blk, 1), (1, 1, n_out), device=device, dtype=torch.int64)
            expected = _reference_score_candidates(indexer, hidden_q, q_pos, k_idx, slots)
            actual = score_kernel.triton_indexer_score_decode(
                q_idx, k_idx, w_idx, scaling=indexer.scaling, cand_slots=slots
            )
        else:
            expected = _reference_score_from_qk(indexer, q_idx, k_idx, w_idx)
            actual = score_kernel.triton_indexer_score_decode(
                q_idx, k_idx, w_idx, scaling=indexer.scaling
            )

    _assert_score_close(actual, expected, dtype)


@CUDA_INDEXER
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("hq,d", [(1, 2), (2, 6), (3, 14), (4, 100), (8, 128), (16, 256)])
def test_indexer_score_decode_head_dim_matrix(dtype, hq, d):
    device = torch.device("cuda")
    indexer = _make_indexer(dtype, hq=hq, d=d, with_w=True, device=device)
    hidden_q, q_pos, q_idx, k_idx, w_idx = _project_decode(
        indexer, n_blk=37, dtype=dtype, device=device
    )
    with torch.no_grad():
        expected = _reference_score_from_qk(indexer, q_idx, k_idx, w_idx)
        actual = score_kernel.triton_indexer_score_decode(
            q_idx, k_idx, w_idx, scaling=indexer.scaling
        )
    _assert_score_close(actual, expected, dtype)


@CUDA_INDEXER
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_indexer_score_decode_negative_slots_clamp_to_zero(dtype):
    device = torch.device("cuda")
    indexer = _make_indexer(dtype, hq=4, d=128, with_w=True, device=device)
    hidden_q, q_pos, q_idx, k_idx, w_idx = _project_decode(
        indexer, n_blk=19, dtype=dtype, device=device
    )
    slots = torch.tensor([[[-1, 5, -9, 0, 6, 6, 18]]], device=device, dtype=torch.int64)
    with torch.no_grad():
        expected = _reference_score_candidates(indexer, hidden_q, q_pos, k_idx, slots)
        actual = score_kernel.triton_indexer_score_decode(
            q_idx, k_idx, w_idx, scaling=indexer.scaling, cand_slots=slots
        )
    _assert_score_close(actual, expected, dtype)

    # Both -1 and the explicit slot 0 must reproduce the reference slot-0 score.
    full = _reference_score_from_qk(indexer, q_idx, k_idx, w_idx)
    _assert_score_close(actual[:, :, 0], full[:, :, 0], dtype)
    _assert_score_close(actual[:, :, 2], full[:, :, 0], dtype)


@CUDA_INDEXER
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_indexer_score_decode_propagates_reference_nans(dtype):
    """A NaN dot product must not be silently converted to a zero ReLU score."""
    device = torch.device("cuda")
    indexer = _make_indexer(dtype, hq=4, d=128, with_w=False, device=device)
    q_idx = torch.randn((1, 4, 1, 128), device=device, dtype=dtype)
    k_idx = torch.randn((1, 1, 17, 128), device=device, dtype=dtype)
    q_idx[0, 0, 0, 0] = float("nan")

    expected = _reference_score_from_qk(indexer, q_idx, k_idx, None)
    actual = score_kernel.triton_indexer_score_decode(
        q_idx, k_idx, None, scaling=indexer.scaling
    )

    assert torch.isnan(expected).all()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)


@CUDA_INDEXER
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_indexer_score_decode_int32_candidate_slots(dtype):
    device = torch.device("cuda")
    indexer = _make_indexer(dtype, hq=4, d=128, with_w=True, device=device)
    hidden_q, q_pos, q_idx, k_idx, w_idx = _project_decode(
        indexer, n_blk=64, dtype=dtype, device=device
    )
    slots = torch.randint(0, 64, (1, 1, 21), device=device, dtype=torch.int32)
    with torch.no_grad():
        expected = _reference_score_candidates(
            indexer, hidden_q, q_pos, k_idx, slots.to(torch.long)
        )
        actual = score_kernel.triton_indexer_score_decode(
            q_idx, k_idx, w_idx, scaling=indexer.scaling, cand_slots=slots
        )
    _assert_score_close(actual, expected, dtype)


@CUDA_INDEXER
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_indexer_score_decode_bf16_head_weights(dtype):
    """BF16 `w_idx` must be upcast exactly like `TokenIndexer.score_from_qk`."""
    device = torch.device("cuda")
    indexer = _make_indexer(dtype, hq=4, d=128, with_w=True, device=device)
    _, _, q_idx, k_idx, w_idx = _project_decode(indexer, n_blk=73, dtype=dtype, device=device)
    assert w_idx is not None
    w_bf16 = w_idx.to(torch.bfloat16)
    with torch.no_grad():
        expected = _reference_score_from_qk(indexer, q_idx, k_idx, w_bf16)
        actual = score_kernel.triton_indexer_score_decode(
            q_idx, k_idx, w_bf16, scaling=indexer.scaling
        )
    _assert_score_close(actual, expected, dtype)


@CUDA_INDEXER
def test_indexer_score_decode_signed_weights_round_before_head_sum():
    device = torch.device("cuda")
    indexer = _make_indexer(torch.float32, hq=2, d=4, with_w=True, device=device)
    q = torch.tensor(
        [[[[2**21, 0, 0, 0]], [[2**21 + 256, 0, 0, 0]]]], dtype=torch.float32, device=device
    )
    k = torch.tensor([[[[1, 0, 0, 0]]]], dtype=torch.bfloat16, device=device)
    w = torch.tensor([[[-1.0], [1.0 - 2**-13]]], dtype=torch.float32, device=device)
    # The second weighted score is 2**20 - 1/64 before FP32 rounding. Fusing its
    # multiplication with the first head's -2**20 produces -1/64 instead of zero.
    expected = _reference_score_from_qk(indexer, q, k, w)
    actual = score_kernel.triton_indexer_score_decode(q, k, w, scaling=indexer.scaling)
    torch.testing.assert_close(expected, torch.zeros_like(expected), atol=0, rtol=0)
    _assert_score_close(actual, expected, torch.float32)


@CUDA_INDEXER
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("with_cand", [False, True], ids=["full", "cand"])
def test_indexer_score_decode_noncontiguous_inputs(dtype, with_cand):
    device = torch.device("cuda")
    hq, d, n_blk, m = 4, 128, 129, 37
    indexer = _make_indexer(dtype, hq=hq, d=d, with_w=True, device=device)

    # A single-token query's Tq stride is ignored by contiguity checks, so build q/w as
    # strided slices (with a non-zero storage offset) to guarantee genuinely non-contiguous
    # tensors; k is transposed so stride(2) == 1 and stride(3) == n_blk.
    q_nc = torch.randn((1, hq, 1, 2 * d), device=device, dtype=dtype)[..., 1::2]
    k_nc = torch.randn((1, 1, d, n_blk), device=device, dtype=dtype).permute(0, 1, 3, 2)
    w_nc = torch.randn((1, hq, 2), device=device, dtype=dtype)[..., 1::2]
    assert not q_nc.is_contiguous()
    assert not k_nc.is_contiguous()
    assert not w_nc.is_contiguous()

    with torch.no_grad():
        full = _reference_score_from_qk(indexer, q_nc, k_nc, w_nc)
        if with_cand:
            slots_base = torch.randint(0, n_blk, (1, 1, 2 * m), device=device, dtype=torch.int64)
            slots = slots_base[..., 1::2]
            assert not slots.is_contiguous()
            expected = torch.gather(full, -1, slots.clamp_min(0))
            actual = score_kernel.triton_indexer_score_decode(
                q_nc, k_nc, w_nc, scaling=indexer.scaling, cand_slots=slots
            )
        else:
            expected = full
            actual = score_kernel.triton_indexer_score_decode(
                q_nc, k_nc, w_nc, scaling=indexer.scaling
            )
    _assert_score_close(actual, expected, dtype)


@CUDA_INDEXER
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_indexer_score_decode_empty_outputs(dtype):
    device = torch.device("cuda")
    indexer = _make_indexer(dtype, hq=4, d=128, with_w=True, device=device)
    with torch.no_grad():
        hidden_q = torch.randn((1, 1, HIDDEN), device=device, dtype=dtype)
        q_pos = torch.zeros((1, 1), device=device, dtype=torch.long)
        q_idx = indexer.project_q(hidden_q, q_pos)
        w_idx = indexer.project_w(hidden_q)

    empty_k = torch.empty((1, 1, 0, 128), device=device, dtype=dtype)
    out = score_kernel.triton_indexer_score_decode(
        q_idx, empty_k, w_idx, scaling=indexer.scaling
    )
    assert out.shape == (1, 1, 0)
    assert out.dtype == torch.float32
    assert out.device == q_idx.device

    out = score_kernel.triton_indexer_score_decode(
        q_idx,
        empty_k,
        w_idx,
        scaling=indexer.scaling,
        cand_slots=torch.empty((1, 1, 0), device=device, dtype=torch.int32),
    )
    assert out.shape == (1, 1, 0)
    assert out.dtype == torch.float32

    # The reference ignores query values when no keys exist, including non-finite inputs.
    some_slots = torch.tensor([[[0, 1, 2]]], device=device, dtype=torch.int64)
    expected = _reference_score_candidates(indexer, hidden_q, q_pos, empty_k, some_slots)
    out = score_kernel.triton_indexer_score_decode(
        torch.full_like(q_idx, float("nan")),
        empty_k,
        w_idx,
        scaling=indexer.scaling,
        cand_slots=some_slots,
    )
    torch.testing.assert_close(out, expected, atol=0, rtol=0)

    k_idx = torch.randn((1, 1, 5, 128), device=device, dtype=dtype)
    empty_slots = torch.empty((1, 1, 0), device=device, dtype=torch.int64)
    out = score_kernel.triton_indexer_score_decode(
        q_idx, k_idx, w_idx, scaling=indexer.scaling, cand_slots=empty_slots
    )
    assert out.shape == (1, 1, 0)
    with torch.no_grad():
        expected = _reference_score_candidates(indexer, hidden_q, q_pos, k_idx, empty_slots)
    assert expected.shape == out.shape


# ---------------------------------------------------------------------------
# CUDA/ROCm parity: grouped sparse attention with explicit ``block_k``
# ---------------------------------------------------------------------------


@CUDA_SPARSE
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("split_k", [False, True], ids=["no_split", "split_k"])
@pytest.mark.parametrize("ksel", [5, 300])
@pytest.mark.parametrize("block_k", [None, 128, 256], ids=["default", "bk128", "bk256"])
def test_sparse_grouped_block_k_matches_dense(dtype, split_k, ksel, block_k):
    device = torch.device("cuda")
    b, hkv, hq, tk, d, dv = 2, 2, 4, 307, 128, 96
    rng = torch.Generator(device=device).manual_seed(7)

    def tensor(shape):
        # Transpose to exercise the real non-contiguous cache/head strides.
        return torch.randn(shape, generator=rng, device=device, dtype=dtype).transpose(1, 2)

    q = tensor((b, 1, hq, d))
    k = tensor((b, tk, hkv, d))
    v = tensor((b, tk, hkv, dv))
    q_pos = torch.full((b, 1), tk - 1, device=device, dtype=torch.long)
    k_pos = torch.arange(tk, device=device, dtype=torch.long).unsqueeze(0).expand(b, -1)
    slots = torch.stack(
        [torch.randperm(tk, generator=rng, device=device)[:ksel] for _ in range(b)]
    ).unsqueeze(1)
    valid = torch.zeros((b, 1, tk), device=device, dtype=torch.bool)
    valid.scatter_(-1, slots, True)
    inputs = AttentionInputs(
        query=q,
        key=k,
        value=v,
        query_positions=q_pos,
        key_positions=k_pos,
        valid_mask=valid,
        scaling=d**-0.5,
        layer_idx=0,
    )
    expected = dense_attention_reference(inputs).output
    actual = triton_sparse_attention(
        q, k, v, slots, inputs.scaling, grouped=True, split_k=split_k, block_k=block_k
    )
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    else:
        torch.testing.assert_close(actual, expected, atol=8e-3, rtol=1e-2)
