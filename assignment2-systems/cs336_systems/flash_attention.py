import torch
import triton
import triton.language as tl


# FlashAttention-2 forward kernel in Triton (CUDA).
# Check output and per-query log-sum-exp for causal and noncausal inputs.
@triton.jit
def flash_forward(
    Q,
    K,
    V,
    Out,
    L,
    stride_qb,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vk,
    stride_vd,
    stride_ob,
    stride_oq,
    stride_od,
    stride_lb,
    stride_lq,
    N_Q,
    N_K,
    scale,
    D: tl.constexpr,
    Bq: tl.constexpr,
    Bk: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    tile = tl.program_id(0)
    batch = tl.program_id(1)
    start = tile * Bq
    q_ptr = tl.make_block_ptr(
        Q + batch * stride_qb,
        (N_Q, D),
        (stride_qq, stride_qd),
        (start, 0),
        (Bq, D),
        (1, 0),
    )
    k_ptr = tl.make_block_ptr(
        K + batch * stride_kb,
        (N_K, D),
        (stride_kk, stride_kd),
        (0, 0),
        (Bk, D),
        (1, 0),
    )
    v_ptr = tl.make_block_ptr(
        V + batch * stride_vb,
        (N_K, D),
        (stride_vk, stride_vd),
        (0, 0),
        (Bk, D),
        (1, 0),
    )
    q = tl.load(q_ptr, boundary_check=(0,), padding_option="zero")
    rows = start + tl.arange(0, Bq)
    m = tl.full((Bq,), -float("inf"), tl.float32)
    denom = tl.zeros((Bq,), tl.float32)
    acc = tl.zeros((Bq, D), tl.float32)

    for col in range(0, N_K, Bk):
        k = tl.load(k_ptr, boundary_check=(0,), padding_option="zero")
        v = tl.load(v_ptr, boundary_check=(0,), padding_option="zero")
        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        cols = col + tl.arange(0, Bk)
        # Zero padding alone would give extra keys nonzero softmax mass.
        scores = tl.where(cols[None, :] < N_K, scores, -float("inf"))
        if IS_CAUSAL:
            scores = tl.where(rows[:, None] >= cols[None, :], scores, -float("inf"))

        # Express both accumulated sums relative to the new row maximum.
        new_m = tl.maximum(m, tl.max(scores, axis=1))
        alpha = tl.exp(m - new_m)
        p = tl.exp(scores - new_m[:, None])
        denom = alpha * denom + tl.sum(p, axis=1)
        acc = alpha[:, None] * acc + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        m = new_m
        k_ptr = tl.advance(k_ptr, (Bk, 0))
        v_ptr = tl.advance(v_ptr, (Bk, 0))

    o_ptr = tl.make_block_ptr(
        Out + batch * stride_ob,
        (N_Q, D),
        (stride_oq, stride_od),
        (start, 0),
        (Bq, D),
        (1, 0),
    )
    tl.store(o_ptr, (acc / denom[:, None]).to(q.dtype), boundary_check=(0,))
    tl.store(L + batch * stride_lb + rows * stride_lq, m + tl.log(denom), mask=rows < N_Q)


class FlashAttentionTriton(torch.autograd.Function):
    """Tiled attention with recomputation in backward."""

    @staticmethod
    def forward(ctx, q, k, v, is_causal=False):
        batch, n_q, d = q.shape
        if k.ndim != 3 or k.shape != v.shape or k.shape[::2] != (batch, d):
            raise ValueError("Expected Q [B, N_Q, D] and K, V [B, N_K, D]")
        if not q.is_cuda or not q.device == k.device == v.device:
            raise ValueError("Q, K and V must share a CUDA device")
        if not q.dtype == k.dtype == v.dtype or q.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Expected matching float32, float16 or bfloat16 inputs")
        n_k = k.shape[1]
        if min(batch, n_q, n_k) < 1 or d not in (16, 32, 64, 128):
            raise ValueError("Expected nonempty inputs and D in {16, 32, 64, 128}")
        o = torch.empty_like(q)
        lse = torch.empty((batch, n_q), device=q.device, dtype=torch.float32)
        bq, bk = 32, 32
        with torch.cuda.device(q.device):
            flash_forward[(triton.cdiv(n_q, bq), batch)](
                q,
                k,
                v,
                o,
                lse,
                *q.stride(),
                *k.stride(),
                *v.stride(),
                *o.stride(),
                *lse.stride(),
                n_q,
                n_k,
                d**-0.5,
                d,
                bq,
                bk,
                is_causal,
            )
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.is_causal = is_causal
        return o

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse = ctx.saved_tensors
        batch, nq, d = q.shape
        nk = k.size(1)
        # The backward kernel uses packed addressing, including for expanded dO.
        q, k, v, grad_out = (x.contiguous() for x in (q, k, v, grad_out))
        dq, dk, dv = (torch.empty_like(x) for x in (q, k, v))
        delta = (out.float() * grad_out.float()).sum(-1).contiguous()
        block = 32
        with torch.cuda.device(q.device):
            for compute_q, length in ((True, nq), (False, nk)):
                _flash_backward[(triton.cdiv(length, block), batch)](
                    q,
                    k,
                    v,
                    grad_out,
                    lse,
                    delta,
                    dq,
                    dk,
                    dv,
                    nq,
                    nk,
                    d**-0.5,
                    d,
                    block,
                    ctx.is_causal,
                    compute_q,
                )
        return (dq, dk, dv, None)[: len(ctx.needs_input_grad)]


@triton.jit
def _flash_backward(
    Q,
    K,
    V,
    DO,
    L,
    Delta,
    DQ,
    DK,
    DV,
    NQ,
    NK,
    scale,
    D: tl.constexpr,
    B: tl.constexpr,
    CAUSAL: tl.constexpr,
    COMPUTE_Q: tl.constexpr,
):
    # Each program owns one output tile. Two traversals avoid atomic additions.
    batch = tl.program_id(1)
    start = tl.program_id(0) * B
    fixed = start + tl.arange(0, B)
    features = tl.arange(0, D)
    acc = tl.zeros((B, D), tl.float32)
    if COMPUTE_Q:
        rows = fixed
        qi = batch * NQ + rows
        qoff = qi[:, None] * D + features[None, :]
        q = tl.load(Q + qoff, rows[:, None] < NQ, 0.0)
        grad = tl.load(DO + qoff, rows[:, None] < NQ, 0.0)
        lse = tl.load(L + qi, rows < NQ, 0.0)
        delta = tl.load(Delta + qi, rows < NQ, 0.0)
        lo = 0
        hi = NK
        if CAUSAL:
            hi = tl.minimum(NK, start + B)
    else:
        cols = fixed
        koff = (batch * NK + cols[:, None]) * D + features[None, :]
        k = tl.load(K + koff, cols[:, None] < NK, 0.0)
        v = tl.load(V + koff, cols[:, None] < NK, 0.0)
        dv = tl.zeros((B, D), tl.float32)
        lo = 0
        if CAUSAL:
            lo = start
        hi = NQ

    for offset in range(lo, hi, B):
        moving = offset + tl.arange(0, B)
        if COMPUTE_Q:
            cols = moving
            koff = (batch * NK + cols[:, None]) * D + features[None, :]
            k = tl.load(K + koff, cols[:, None] < NK, 0.0)
            v = tl.load(V + koff, cols[:, None] < NK, 0.0)
        else:
            rows = moving
            qi = batch * NQ + rows
            qoff = qi[:, None] * D + features[None, :]
            q = tl.load(Q + qoff, rows[:, None] < NQ, 0.0)
            grad = tl.load(DO + qoff, rows[:, None] < NQ, 0.0)
            lse = tl.load(L + qi, rows < NQ, 0.0)
            delta = tl.load(Delta + qi, rows < NQ, 0.0)

        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        valid = (rows[:, None] < NQ) & (cols[None, :] < NK)
        if CAUSAL:
            valid = valid & (rows[:, None] >= cols[None, :])
        p = tl.exp(tl.where(valid, scores - lse[:, None], -float("inf")))
        dp = tl.dot(grad, tl.trans(v), input_precision="ieee")
        ds = (p * (dp - delta[:, None]) * scale).to(q.dtype)
        if COMPUTE_Q:
            acc += tl.dot(ds, k, input_precision="ieee")
        else:
            acc += tl.dot(tl.trans(ds), q, input_precision="ieee")
            dv += tl.dot(tl.trans(p.to(grad.dtype)), grad, input_precision="ieee")

    if COMPUTE_Q:
        tl.store(DQ + qoff, acc, fixed[:, None] < NQ)
    else:
        tl.store(DK + koff, acc, fixed[:, None] < NK)
        tl.store(DV + koff, dv, fixed[:, None] < NK)


def causal_attention(q, k, v):
    """Fold heads into the batch axis after RoPE."""
    return FlashAttentionTriton.apply(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), True).reshape_as(q)
