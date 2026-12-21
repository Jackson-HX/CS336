import pytest
import torch

from .adapters import get_flashattention_autograd_function_triton
from .test_attention import _attention_and_lse


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("causal", [False, True])
def test_flash_forward_partial_tiles(causal):
    torch.manual_seed(42)
    # Sliced rows exercise non-contiguous strides and different Q/K lengths.
    q, k, v = [torch.randn(2, 2 * n, 64, device="cuda", requires_grad=True)[:, ::2] for n in (67, 95, 95)]
    out = get_flashattention_autograd_function_triton().apply(q, k, v, causal)
    lse = out.grad_fn.saved_tensors[-1]
    expected, expected_lse = _attention_and_lse(q, k, v, causal)
    for actual, ref in ((out, expected), (lse, expected_lse)):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, ref, atol=1e-2, rtol=1e-2)
