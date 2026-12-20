"""A1 Section 6 — Generating text."""

import torch

from cs336_basics.tokenizer import Tokenizer
from cs336_basics.transformer import TransformerLM
from cs336_basics.softmax import softmax

def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> int:
    """Sample one token ID from next-token logits of shape (vocab_size,)."""
    # TODO: Temperature scaling and nucleus sampling.
    scaled_logit = logits / temperature
    softmaxed = softmax(scaled_logit, dim=-1)
    vals, indices = torch.sort(softmaxed, descending=True)
    cum_sum = torch.cumsum(vals, dim=-1)
    keep_mask = (cum_sum - vals) < top_p
    filtered_probs = keep_mask * vals
    normalized_probs = filtered_probs / filtered_probs.sum()
    sampled_idx = torch.multinomial(normalized_probs, num_samples=1)
    
    return indices[sampled_idx].item()

@torch.no_grad()    
def decode(
    model: TransformerLM,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    context_length: int,
    max_new_tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> str:
    """Return only the generated completion for a single prompt."""
    # TODO: Autoregressive generation within the model's context window.
    # TODO: Stop at <|endoftext|> or the new-token limit.
    model.eval()
    device = next(model.parameters()).device

    token_ids = tokenizer.encode(prompt)
    eos_id = tokenizer.reversed_vocab[b"<|endoftext|>"]
    generated = []

    if not token_ids:
        token_ids = [eos_id]

    for _ in range(max_new_tokens):
        # (1, T)
        x = torch.tensor(
            token_ids[-context_length:],
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)

        # (1, T, vocab_size)
        logits = model(x)

        # (vocab_size,)
        next_logits = logits[0, -1, :]

        # int
        next_token = sample_next_token(next_logits, temperature, top_p)

        if next_token == eos_id:
            break

        token_ids.append(next_token)
        generated.append(next_token)

    return tokenizer.decode(generated)
