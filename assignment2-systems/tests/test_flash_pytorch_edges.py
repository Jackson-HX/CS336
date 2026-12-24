import pytest
import torch

from .adapters import get_flashattention_autograd_function_pytorch
from .test_attention import _attention_and_lse


@pytest.mark.parametrize("causal", [True, False])
def test_flash_pytorch_chunk_boundary(causal):
    torch.manual_seed(42)
    inputs = [torch.randn(1, n, 16, requires_grad=True) for n in (1025, 39, 39)]
    out = get_flashattention_autograd_function_pytorch().apply(*inputs, causal)
    ref, lse = _attention_and_lse(*inputs, causal)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out.grad_fn.saved_tensors[-1], lse)
    grad = torch.randn_like(out)
    actual = torch.autograd.grad(out, inputs, grad)
    expected = torch.autograd.grad(ref, inputs, grad)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
