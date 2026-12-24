import triton
import triton.language as tl

# FlashAttention-2 forward kernel in Triton (CUDA).
# Check output and per-query log-sum-exp for causal and noncausal inputs.
@triton.jit
def flash_forward(
    Q, K, V, O, L,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_Q, N_K,
    D: tl.constexpr,
    Bq: tl.constexpr,
    Bk: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    # One program owns one query tile for one batch element.
    # TODO 1 — Map the two grid axes to query tile i and batch b.
    # Grid = (ceil(N_Q / Bq), batch_size). Local row a maps to r = i·Bq + a.

    # TODO 2 — Load Q_i once, shape [Bq, D]. Zero-pad rows r >= N_Q.
    # Q_i[a,d] = Q[b,r,d]. Offset = b·stride_qb + r·stride_qq + d·stride_qd.

    # TODO 3 — Initialize FP32 running state before visiting any keys.
    # m = −∞ [Bq], ℓ = 0 [Bq], A = 0 [Bq, D].
    # A holds the unnormalized weighted sum. O is the final normalized output.

    # TODO 4 — Loop over key tiles j = 0, …, ceil(N_K / Bk) − 1.
    # Local column t corresponds to global key index c = j·Bk + t.
    # Steps 5–10 belong INSIDE this loop.

    #     TODO 5 — Load K_j and V_j, each [Bk, D]. Zero-pad the last tile.
    #     K_j[t,d] = K[b,c,d], V_j[t,d] = V[b,c,d] for c < N_K.

    #     TODO 6 — Compute scaled scores [Bq, Bk] and mask before reducing.
    #     S = (Q_i K_jᵀ) · scale, compute scale = 1/√D.
    #     S[a,t] = −∞ if c >= N_K or (IS_CAUSAL and c > r).
    #     A padded zero key alone gives score 0 and would affect the denominator.

    #     TODO 7 — Update the maximum per row and rescale previous contributions.
    #     m_new[a] = max(m[a], max_t S[a,t])
    #     α[a] = exp(m[a] − m_new[a])                         [Bq]

    #     TODO 8 — Compute unnormalized weights using the new maximum.
    #     P̃[a,t] = exp(S[a,t] − m_new[a])                     [Bq, Bk]

    #     TODO 9 — Update the softmax denominator in FP32.
    #     ℓ_new[a] = α[a] · ℓ[a] + Σ_t P̃[a,t]                 [Bq]

    #     TODO 10 — Update the numerator, then carry m_new, ℓ_new, A_new forward.
    #     A_new[a,d] = α[a] · A[a,d] + Σ_t P̃[a,t] · V_j[t,d]  [Bq, D]
    #     Match V_j's dtype for the dot product input. Keep A in FP32.

    # TODO 11 — AFTER the loop, normalize once and compute natural-log LSE.
    # O_i[a,d] = A[a,d] / ℓ[a]                               [Bq, D]
    # L_i[a] = m[a] + ln(ℓ[a]) = log Σ_c exp(S_full[a,c])     [Bq]

    # TODO 12 — Store only valid rows r < N_Q using each destination's strides.
    # O[b,r,d] = O_i[a,d] in Q's dtype. L[b,r] = L_i[a] in FP32.
    pass
