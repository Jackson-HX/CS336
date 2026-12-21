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
    """Forward only. Save the row log-sum-exp for the later backward pass."""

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
