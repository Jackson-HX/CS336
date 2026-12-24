import torch
import triton
import triton.language as tl

from .flash_pytorch import flash_backward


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
    # One program owns one query tile for one batch element.
    # Step 1 — Map the two grid axes to query tile i and batch b.
    # Grid = (ceil(N_Q / Bq), batch_size). Local row a maps to r = i·Bq + a.
    i = tl.program_id(0)
    b = tl.program_id(1)
    start = i * Bq

    # Step 2 — Load Q_i once, shape [Bq, D]. Zero-pad rows r >= N_Q.
    # Q_i[a,d] = Q[b,r,d]. Offset = b·stride_qb + r·stride_qq + d·stride_qd.
    Q_ptr = tl.make_block_ptr(
        base=Q + b * stride_qb,
        shape=(N_Q, D),
        strides=(stride_qq, stride_qd),
        offsets=(start, 0),
        block_shape=(Bq, D),
        order=(1, 0),
    )

    Q_i = tl.load(Q_ptr, boundary_check=(0,), padding_option="zero")

    # Step 3 — Initialize FP32 running state before visiting any keys.
    # m = −∞ [Bq], ℓ = 0 [Bq], A = 0 [Bq, D].
    # A holds the unnormalized weighted sum. O is the final normalized output.
    m = tl.full((Bq,), float("-inf"), tl.float32)
    l = tl.zeros((Bq,), tl.float32)
    A = tl.zeros((Bq, D), tl.float32)


    # Step 4 — Loop over key tiles j = 0, …, ceil(N_K / Bk) − 1.
    # Local column t corresponds to global key index c = j·Bk + t.
    # Steps 5–10 belong INSIDE this loop.
    for j in range(tl.cdiv(N_K, Bk)):
        row_idx = j * Bk

        # Step 5 — Load K_j and V_j, each [Bk, D]. Zero-pad the last tile.
        # K_j[t,d] = K[b,c,d], V_j[t,d] = V[b,c,d] for c < N_K.
        K_ptr = tl.make_block_ptr(
            base=K + b * stride_kb,
            shape=(N_K, D),
            strides=(stride_kk, stride_kd),
            offsets=(row_idx, 0),
            block_shape=(Bk, D),
            order=(1, 0),
        )
        V_ptr = tl.make_block_ptr(
            base=V + b * stride_vb,
            shape=(N_K, D),
            strides=(stride_vk, stride_vd),
            offsets=(row_idx, 0),
            block_shape=(Bk, D),
            order=(1, 0),
        )
        K_j = tl.load(K_ptr, boundary_check=(0,), padding_option="zero")
        V_j = tl.load(V_ptr, boundary_check=(0,), padding_option="zero")

        # Step 6 — Compute scaled scores [Bq, Bk] and mask before reducing.
        # S = (Q_i K_jᵀ) · scale, where scale = 1/√D.
        # S[a,t] = −∞ if c >= N_K or (IS_CAUSAL and c > r).
        # A padded zero key alone gives score 0 and would affect the denominator.
        S_ij = tl.dot(Q_i, tl.trans(K_j), input_precision="ieee") * scale
        c = row_idx + tl.arange(0, Bk)
        valid = c[None, :] < N_K
        if IS_CAUSAL:
            r = start + tl.arange(0, Bq)
            valid = valid & (c[None, :] <= r[:, None])
        S_ij = tl.where(valid, S_ij, float("-inf"))

        # Step 7 — Update the maximum per row and rescale previous contributions.
        # m_new[a] = max(m[a], max_t S[a,t])
        # α[a] = exp(m[a] − m_new[a])                         [Bq]
        m_new = tl.maximum(m, tl.max(S_ij, axis=1))
        alpha = tl.exp(m - m_new)

        # Step 8 — Compute unnormalized weights using the new maximum.
        # P̃[a,t] = exp(S[a,t] − m_new[a])                     [Bq, Bk]

        P = tl.exp(S_ij - m_new[:, None])

        # Step 9 — Update the softmax denominator in FP32.
        # ℓ_new[a] = α[a] · ℓ[a] + Σ_t P̃[a,t]                 [Bq]

        l = alpha * l + tl.sum(P, axis=1)

        # Step 10 — Update the numerator, then carry m_new, ℓ_new, A_new forward.
        # A_new[a,d] = α[a] · A[a,d] + Σ_t P̃[a,t] · V_j[t,d]  [Bq, D]
        # Match V_j's dtype for the dot product input. Keep A in FP32.

        A = alpha[:, None] * A + tl.dot(P.to(V_j.dtype), V_j, input_precision="ieee")
        m = m_new

    # Step 11 — AFTER the loop, normalize once and compute natural-log LSE.
    # O_i[a,d] = A[a,d] / ℓ[a]                               [Bq, D]
    # L_i[a] = m[a] + ln(ℓ[a]) = log Σ_c exp(S_full[a,c])     [Bq]

    output = A / l[:, None]
    lse = m + tl.log(l)

    # Step 12 — Store only valid rows r < N_Q using each destination's strides.
    # Out[b,r,d] = O_i[a,d] in Q's dtype. L[b,r] = L_i[a] in FP32.
    out_ptr = tl.make_block_ptr(
        base=Out + b * stride_ob,
        shape=(N_Q, D),
        strides=(stride_oq, stride_od),
        offsets=(start, 0),
        block_shape=(Bq, D),
        order=(1, 0),
    )
    tl.store(out_ptr, output.to(Q_i.dtype), boundary_check=(0,))
    rows = start + tl.arange(0, Bq)
    tl.store(L + b * stride_lb + rows * stride_lq, lse, mask=rows < N_Q)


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

    backward = staticmethod(flash_backward)


class FlashAttentionTiled(FlashAttentionTriton):
    """Optional §4.2.3 backward for long-context training."""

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
    return FlashAttentionTiled.apply(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), True).reshape_as(q)
