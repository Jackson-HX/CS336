"""Scratch scaffold for A5 aggregate_loss_across_microbatch."""

from typing import Literal

import torch


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    # TODO 1: Mask out non-response token losses. Both inputs have shape (B, T).
    masked_loss = per_token_policy_gradient_loss * mask

    # TODO 2: For "sequence", sum valid losses and count valid tokens per row.
    if loss_normalization == "sequence":
        tmp_sum = masked_loss.sum(dim=1)
        valid_cnt = mask.sum(dim=1)

        # TODO 3: Average each sequence, then average over the batch.
        sequence_losses = tmp_sum / valid_cnt.clamp_min(1)
        loss = sequence_losses.mean()

    # TODO 4: For "constant", divide the masked loss sum by
    # normalization_constant. Check that the constant is provided and positive.
    if loss_normalization == "constant":
        if normalization_constant is None or normalization_constant <= 0:
            raise ValueError("A positive normalization constant is required.")

        loss = masked_loss.sum() / normalization_constant
    
    # TODO 5: Return the scalar tensor without detaching it.
    return loss
