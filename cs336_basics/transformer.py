import torch

from cs336_basics.attention import MultiHeadSelfAttention
from cs336_basics.embedding import Embedding
from cs336_basics.linear import Linear
from cs336_basics.rmsnorm import RMSNorm
from cs336_basics.swiglu import SwiGLU


class TransformerBlock(torch.nn.Module):
    """Pre-norm Transformer block from Section 3.5, Figure 2."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        # TODO: Initialize two independent RMSNorm layers.
        # TODO: Initialize causal multi-head self-attention with RoPE.
        # TODO: Initialize the SwiGLU feed-forward network.
        self.ln1 = RMSNorm(d_model, 1e-5, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, 1e-5, device=device, dtype=dtype)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, max_seq_len, theta, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, in_features: torch.Tensor) -> torch.Tensor:
        """Preserve the input shape (batch, sequence_length, d_model)."""
        # TODO: Implement the attention sublayer and residual in equation (15).
        # TODO: Implement the feed-forward sublayer and its residual.
        fir_out = self.ln1(in_features)
        y = in_features + self.attn(fir_out)
        return y + self.ffn(self.ln2(y))


class TransformerLM(torch.nn.Module):
    """Transformer language model with rotary position embeddings."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        # TODO: Initialize token_embeddings.
        # TODO: Register num_layers independent TransformerBlock instances
        #       in a ModuleList named layers.
        # TODO: Initialize ln_final and lm_head.
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = torch.nn.ModuleList(TransformerBlock(d_model, num_heads, d_ff, context_length, rope_theta, device=device, dtype=dtype) for i in range(num_layers))
        self.ln_final = RMSNorm(d_model, 1e-5, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, in_indices: torch.Tensor) -> torch.Tensor:
        """Map token IDs (batch, seq_len) to logits (batch, seq_len, vocab_size)."""
        # TODO: Embed the token IDs.
        # TODO: Pass the hidden states through each block in order.
        # TODO: Apply final normalization and return unnormalized logits.
        embedded = self.token_embeddings(in_indices)
        for blk in self.layers:
          embedded = blk(embedded)
        rms = self.ln_final(embedded)
        return self.lm_head(rms)