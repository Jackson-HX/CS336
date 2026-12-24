"""Scratch scaffold for A5 group normalized rewards."""

from typing import Literal

import torch


def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
) -> tuple[torch.Tensor, dict[str, float]]:
    # TODO 1: Reshape flat rewards to (number_of_prompts, group_size).
    reshaped = raw_rewards.reshape(-1, group_size)
    
    # TODO 2: Compute per-group means, keeping the group dimension.
    per_group_means = reshaped.mean(dim=1, keepdim=True)
    
    # TODO 3: Apply the requested baseline ("mean" or "none").
    if baseline == "mean":
        temp = reshaped - per_group_means
    else:
        temp = reshaped

    # TODO 4: Apply normalization ("std", "none", or "mean").
    # Use the original rewards for group statistics and add advantage_eps
    # to the denominator. The handout specifies default torch.std().
    if advantage_normalizer == "std":
        group_std = reshaped.std(dim=1, keepdim=True)
        advantages = temp / (group_std + advantage_eps)
    elif advantage_normalizer == "mean":
        advantages = temp / (per_group_means + advantage_eps)
    else:
        advantages = temp

    # TODO 5: Flatten advantages back to the original shape.
    advantages = advantages.reshape_as(raw_rewards)

    # TODO 6: Return advantages and a metadata dictionary of statistics.
    metadata = {
        "mean_reward": raw_rewards.mean().item(),
        "mean_advantage": advantages.mean().item(),
    }
    return advantages, metadata