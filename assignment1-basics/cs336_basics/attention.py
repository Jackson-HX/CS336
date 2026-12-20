import torch

from cs336_basics.softmax import softmax
from cs336_basics.linear import Linear
from cs336_basics.rope import RotaryPositionalEmbedding


def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return attention outputs of shape (..., queries, d_v).

    Q has shape (..., queries, d_k), K has shape (..., keys, d_k),
    and V has shape (..., keys, d_v). The optional boolean mask has
    shape (..., queries, keys), where True allows attention.
    """
    # TODO: Compute query-key scores and check their shape.
    up = Q @ torch.transpose(K, -2, -1)    
    # TODO: Scale the scores by the square root of the key dimension.
    up /= ((K.shape[-1])**(1/2))
    
    if mask is not None: 
      inv_mask = ~mask
      up = up.masked_fill(inv_mask, float('-inf'))
    
    # TODO: Normalize across keys with your softmax.
    out = softmax(up, dim=-1)
    
    # TODO: Combine the values using the attention weights.
    return out @ V


class MultiHeadSelfAttention(torch.nn.Module):
    """Causal self-attention with optional rotary position embeddings."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int | None = None,
        theta: float | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        # TODO: Check divisibility and determine the per-head dimension.
        # TODO: Create the query, key, value, and output projections.
        # TODO: Configure optional RoPE using max_seq_len and theta.
        self.d_model = d_model
        self.num_heads = num_heads
        self.theta = theta
        self.device = device
        self.dtype = dtype
        assert(d_model % num_heads == 0)
        self.d_k = d_model // num_heads
        
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.o_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        if max_seq_len is not None and theta is not None:
          self.rope = RotaryPositionalEmbedding(theta, self.d_k, max_seq_len, device=device)
        else:
          self.rope = None
        
    def forward(
        self,
        in_features: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Preserve input shape (..., seq_len, d_model)."""
        # TODO: Project the input and split the projections into heads.
        # TODO: Handle optional RoPE for queries and keys.
        # TODO: Construct the causal mask.
        # TODO: Call scaled_dot_product_attention across all heads.
        # TODO: Recombine heads and apply the output projection.
        Q = self.q_proj(in_features)
        K = self.k_proj(in_features)
        V = self.v_proj(in_features)
        q_re = torch.reshape(Q, Q.shape[:-1]+(self.num_heads, self.d_k))
        q_re = torch.transpose(q_re, -3, -2)
        k_re = torch.reshape(K, K.shape[:-1]+(self.num_heads, self.d_k))
        k_re = torch.transpose(k_re, -3, -2)
        v_re = torch.reshape(V, V.shape[:-1]+(self.num_heads, self.d_k))
        v_re = torch.transpose(v_re, -3, -2)
        if self.rope is not None:
          if token_positions is None:
            new_tp = torch.arange(in_features.shape[-2], device=in_features.device)
          else:
            new_tp = token_positions.unsqueeze(-2)
          q_re = self.rope(q_re, new_tp)
          k_re = self.rope(k_re, new_tp)
          
        seq_len = in_features.shape[-2]
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), device=in_features.device, dtype=torch.bool))
        
        out = scaled_dot_product_attention(q_re, k_re, v_re, causal_mask)
        out_t = torch.transpose(out, -3, -2)
        out_tre = torch.reshape(out_t, in_features.shape)
        return self.o_proj(out_tre)