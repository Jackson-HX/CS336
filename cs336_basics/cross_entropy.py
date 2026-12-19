import torch


def cross_entropy(
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """
    Args:
        inputs: (..., vocab_size) unnormalized logits
        targets: (...) correct token indices

    Returns:
        Scalar average cross-entropy loss.
    """

    max_logit = torch.max(inputs, dim=-1, keepdim=True).values
    subtracted = inputs - max_logit
    log_sub = torch.log(torch.sum(torch.exp(subtracted), dim=-1))
    o_y = torch.unsqueeze(targets, -1)
    o_y = torch.gather(inputs, dim=-1, index=o_y)
    o_y = torch.squeeze(o_y, -1)
    max_logit = torch.squeeze(max_logit, -1)
    cross_entropy = max_logit + log_sub - o_y
    return torch.mean(cross_entropy)
