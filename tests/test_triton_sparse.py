"""Compare the CUDA gather kernel with the dense-mask reference."""

import pytest
import torch

from hhsa.core.contracts import AttentionInputs
from hhsa.kernels.torch_reference import dense_attention_reference
from hhsa.kernels.triton_sparse import triton_available, triton_sparse_attention

pytestmark = pytest.mark.skipif(not triton_available(), reason="requires CUDA and Triton")


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize(
    "dtype,d,dv,tq,dense_limit,heads_per_kv",
    [
        (torch.float32, 80, 96, 9, True, 2),
        (torch.float32, 80, 96, 9, False, 3),
        (torch.bfloat16, 128, 128, 9, False, 2),
        (torch.bfloat16, 128, 128, 1, False, 2),
        (torch.bfloat16, 256, 256, 5, False, 4),
    ],
)
def test_selected_slots_match_reference(dtype, d, dv, tq, dense_limit, heads_per_kv, grouped):
    device = torch.device("cuda")
    b, hkv, tk = 2, 2, 137
    hq = hkv * heads_per_kv
    rng = torch.Generator(device=device).manual_seed(42)

    def tensor(shape):
        # Transpose to exercise the actual non-contiguous cache/head strides.
        return torch.randn(shape, generator=rng, device=device, dtype=dtype).transpose(1, 2)

    q, k, v = tensor((b, tq, hq, d)), tensor((b, tk, hkv, d)), tensor((b, tk, hkv, dv))
    kpos = torch.rand((b, tk), generator=rng, device=device).argsort(dim=-1)
    qpos = torch.arange(tk - tq, tk, device=device).expand(b, tq).clone()
    slots = torch.arange(tk, device=device).expand(b, tq, tk)
    valid = kpos[:, None, :] <= qpos[:, :, None]
    if not dense_limit:
        # Each batch row has its own partition after permutation; test an empty row
        # followed by nonempty rows and selections crossing the kernel tile boundary.
        valid &= (kpos[:, None, :] >= 11) & ((kpos[:, None, :] % 5) != 0)
        valid[0, 0] = False
    selected = torch.where(valid, slots, -1)
    if not dense_limit:
        selected = torch.where(selected < 0, tk + 3, selected)
    inputs = AttentionInputs(
        query=q, key=k, value=v, query_positions=qpos, key_positions=kpos,
        valid_mask=valid, scaling=d**-0.5, layer_idx=0,
    )
    expected = dense_attention_reference(inputs).output
    actual = triton_sparse_attention(q, k, v, selected, inputs.scaling, grouped=grouped)
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    else:
        torch.testing.assert_close(actual, expected, atol=0.008, rtol=0.01)
    if not dense_limit:
        torch.testing.assert_close(actual[0, :, 0], torch.zeros_like(actual[0, :, 0]), atol=0, rtol=0)


def test_empty_selection_returns_zero():
    q = torch.ones((1, 2, 1, 32), device="cuda")
    kv = torch.ones((1, 1, 4, 32), device="cuda")
    selected = torch.empty((1, 1, 0), dtype=torch.int32, device="cuda")
    torch.testing.assert_close(triton_sparse_attention(q, kv, kv, selected, 0.5), torch.zeros_like(q))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decode_split_k_merges_unequal_and_empty_tiles(dtype):
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(292)
    q = torch.randn((2, 4, 1, 80), device=device, dtype=dtype, generator=rng)
    k = torch.randn((2, 2, 137, 80), device=device, dtype=dtype, generator=rng)
    v = torch.randn((2, 2, 137, 96), device=device, dtype=dtype, generator=rng)
    k[:, :, :64] *= 3
    positions = torch.arange(137, device=device).expand(2, -1)
    valid = torch.ones((2, 1, 137), device=device, dtype=torch.bool)
    valid[0] = False
    valid[1, :, 64:128] = False
    inputs = AttentionInputs(
        query=q, key=k, value=v, query_positions=positions[:, -1:], key_positions=positions,
        valid_mask=valid, scaling=80**-0.5, layer_idx=0,
    )
    slots = torch.where(valid, positions[:, None, :], -1)
    expected = dense_attention_reference(inputs).output
    result = triton_sparse_attention(q, k, v, slots, inputs.scaling, split_k=True)
    tol = (1e-5, 1e-4) if dtype == torch.float32 else (0.008, 0.01)
    torch.testing.assert_close(result, expected, atol=tol[0], rtol=tol[1])
    torch.testing.assert_close(result[0], torch.zeros_like(result[0]), atol=0, rtol=0)
