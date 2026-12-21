"""Full-sequence CUDA checks with a bounded-memory PyTorch reference."""

import pytest
import torch

from .adapters import get_flashattention_autograd_function_triton
from .test_attention import _attention_and_lse


@torch.no_grad()
def _reference_chunk(q, k, v, causal, start, stop):
    scores = (q[:, start:stop] @ k.transpose(-2, -1)) * (q.size(-1) ** -0.5)
    if causal:
        # Query positions are global, even when this chunk starts mid-sequence.
        rows = torch.arange(start, stop, device=q.device)
        cols = torch.arange(k.size(1), device=q.device)
        scores.masked_fill_(cols[None, :] > rows[:, None], -torch.inf)
    return scores.softmax(-1) @ v, scores.logsumexp(-1)


@pytest.mark.parametrize("causal", [False, True])
def test_chunk_reference(causal):
    generator = torch.Generator().manual_seed(42)
    q, k, v = [torch.randn(1, 67, 64, generator=generator) for _ in range(3)]
    expected = _attention_and_lse(q, k, v, causal)
    for start in range(0, 67, 32):
        stop = min(start + 32, 67)
        for actual, ref in zip(_reference_chunk(q, k, v, causal, start, stop), expected, strict=True):
            torch.testing.assert_close(actual, ref[:, start:stop])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("length", [8192, 16384])
@pytest.mark.parametrize("causal", [False, True])
def test_flash_forward_long(length, causal):
    generator = torch.Generator(device="cuda").manual_seed(42)
    q, k, v = [torch.randn(1, length, 64, device="cuda", dtype=torch.float32, generator=generator) for _ in range(3)]
    q.requires_grad_()
    out = get_flashattention_autograd_function_triton().apply(q, k, v, causal)
    (lse,) = [t for t in out.grad_fn.saved_tensors if t.shape == (1, length)]
    for start in range(0, length, 256):
        stop = min(start + 256, length)
        expected = _reference_chunk(q, k, v, causal, start, stop)
        for name, actual, ref in zip(("output", "lse"), (out.detach(), lse), expected, strict=True):
            torch.testing.assert_close(
                actual[:, start:stop],
                ref,
                atol=1e-3,
                rtol=1e-3,
                msg=lambda message: f"{name} rows [{start}, {stop}): {message}",
            )
