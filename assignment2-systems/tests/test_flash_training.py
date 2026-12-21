import pytest
import torch
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper

from .adapters import get_flashattention_autograd_function_triton
from .test_flash_forward_long import _reference_chunk


def _reference_grads(q, k, v, grad, causal):
    # Free each chunk's autograd graph before computing the next.
    inputs = [x.detach().requires_grad_() for x in (q, k, v)]
    for start in range(0, q.size(1), 256):
        stop = min(start + 256, q.size(1))
        out, _ = _reference_chunk(*inputs, causal, start, stop)
        out.backward(grad[:, start:stop])
    return [x.grad for x in inputs]


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("nq,nk", [(67, 95), (8192, 8192), (16384, 16384)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_flash_gradients(nq, nk, causal):
    torch.manual_seed(42)
    q, k, v = [torch.randn(1, 2 * n, 64, device="cuda")[:, ::2].requires_grad_() for n in (nq, nk, nk)]
    grad = torch.randn_like(q)
    get_flashattention_autograd_function_triton().apply(q, k, v, causal).backward(grad)
    for x, ref in zip((q, k, v), _reference_grads(q, k, v, grad, causal), strict=True):
        torch.testing.assert_close(x.grad, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("length", [64, 8192, 16384])
def test_training_step(length):
    if length > 64 and not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    device = "cpu" if length == 64 else "cuda"
    torch.manual_seed(42)
    model = BasicsTransformerLM(256, length, 128, 2, 2, 512).to(device)
    if device == "cuda":
        from cs336_systems.flash_attention import causal_attention
    else:

        def causal_attention(q, k, v):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

    weight = model.layers[0].attn.q_proj.weight
    before = weight.detach().clone()
    for index, layer in enumerate(model.layers):
        layer.attn.causal_attention_fn = causal_attention
        model.layers[index] = checkpoint_wrapper(layer)
    opt = AdamW(model.parameters(), weight_decay=0)
    tokens = torch.randint(256, (1, length + 1), device=device)
    loss = cross_entropy(model(tokens[:, :-1]), tokens[:, 1:])
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    opt.step()
    assert torch.isfinite(weight).all() and not torch.equal(before, weight)
