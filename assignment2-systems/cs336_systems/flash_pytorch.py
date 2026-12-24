"""Section 4.2.2: tiled reference forward and recomputation backward."""

import torch


def _scores(q, k, causal, offset=0):
    scores = (q.float() @ k.float().transpose(-1, -2)) * q.size(-1) ** -0.5
    if causal:
        rows = torch.arange(q.size(1), device=q.device) + offset
        cols = torch.arange(k.size(1), device=k.device)
        scores.masked_fill_(rows[:, None] < cols, -torch.inf)
    return scores


def _backward(q, k, v, out, do, lse, causal, offset):
    # Equations 13–19. Recover probabilities from the saved row log-normalizers.
    delta = (out.float() * do.float()).sum(-1, keepdim=True)
    p = (_scores(q, k, causal, offset) - lse.unsqueeze(-1)).exp()
    dv = p.transpose(-1, -2) @ do.float()
    dp = do.float() @ v.float().transpose(-1, -2)
    ds = p * (dp - delta) * q.size(-1) ** -0.5
    dq = ds @ k.float()
    dk = ds.transpose(-1, -2) @ q.float()
    return dq, dk, dv


_compiled_backward = torch.compile(_backward)


def flash_backward(ctx, grad_out):
    q, k, v, out, lse = ctx.saved_tensors
    fn = _compiled_backward if q.is_cuda else _backward
    # Bound the score workspace to [batch, 1024, N_K] for long sequences.
    dq = torch.empty_like(q)
    dk = torch.zeros_like(k, dtype=torch.float32)
    dv = torch.zeros_like(v, dtype=torch.float32)
    for i in range(0, q.size(1), 1024):
        rows = slice(i, i + 1024)
        dqi, dki, dvi = fn(q[:, rows], k, v, out[:, rows], grad_out[:, rows],
                           lse[:, rows], ctx.is_causal, i)
        dq[:, rows] = dqi
        dk.add_(dki)
        dv.add_(dvi)
    return (dq, dk.to(k.dtype), dv.to(v.dtype), None)[:len(ctx.needs_input_grad)]


class FlashAttentionPyTorch(torch.autograd.Function):
    backward = staticmethod(flash_backward)

    @staticmethod
    def forward(ctx, q, k, v, is_causal=False):
        out = torch.empty_like(q)
        lse = q.new_empty(q.shape[:2], dtype=torch.float32)
        tile = 32
        for i in range(0, q.size(1), tile):
            qi = q[:, i:i + tile]
            m = torch.full_like(qi[..., :1], -torch.inf, dtype=torch.float32)
            denom = torch.zeros_like(m)
            acc = torch.zeros_like(qi, dtype=torch.float32)
            for j in range(0, k.size(1), tile):
                s = _scores(qi, k[:, j:j + tile], is_causal, i - j)
                new_m = torch.maximum(m, s.amax(-1, keepdim=True))
                alpha = (m - new_m).exp()
                p = (s - new_m).exp()
                denom = alpha * denom + p.sum(-1, keepdim=True)
                acc = alpha * acc + p @ v[:, j:j + tile].float()
                m = new_m
            out[:, i:i + tile] = acc / denom
            lse[:, i:i + tile] = (m + denom.log()).squeeze(-1)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.is_causal = is_causal
        return out
