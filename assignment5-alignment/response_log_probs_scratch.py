"""Scratch scaffold for A5 §4.2.1 get_response_log_probs."""

import torch


def get_response_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
) -> dict[str, torch.Tensor]:
    # TODO 1: Run the model on input_ids and obtain next-token logits.
    # Logits have shape (batch_size, sequence_length, vocabulary_size).
    logits = model(input_ids).logits
    
    # TODO 2: Convert logits to log probabilities over the vocabulary.
    log_probs = torch.log_softmax(logits, dim=-1)

    # TODO 3: Select the log probability of each target in labels.
    # The result should have shape (batch_size, sequence_length).
    selected = torch.gather(
        log_probs, 
        dim=-1, 
        index = labels.unsqueeze(-1)
    ).squeeze(-1)

    # TODO 4: Store the selected values under "log_probs".
    results = {"log_probs": selected}

    # TODO 5: If requested, compute entropy of each next-token distribution
    # and store it under "token_entropy".
    if return_token_entropy:
        probs = torch.exp(log_probs)
        prod = probs * log_probs
        entropy = -prod.sum(dim=-1)
        results["token_entropy"] = entropy
    
    # TODO 6: Return the results dictionary.
    return results
