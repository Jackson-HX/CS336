"""Scratch scaffold for A5 §4.2.3 compute_rollout_rewards."""

from typing import Callable

import torch


def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    # TODO 1: Pair each response with its ground truth.
    pairs = list(zip(rollout_responses, repeated_ground_truths))

    # TODO 2: Call reward_fn on each pair and collect the reward dictionaries.
    scores = []
    for response, truth in pairs:
        scores.append(reward_fn(response, truth))

    # TODO 3: Build a 1D tensor of the total rewards.
    total_r = []
    format_r = []
    for reward in scores:
        total_r.append(reward["reward"])
        format_r.append(reward["format_reward"])
    total_r = torch.tensor(total_r)
    format_r = torch.tensor(format_r)
    
    # TODO 4: Compute mean total and format rewards for logging.
    mean_total = total_r.mean().item()
    mean_format = format_r.mean().item()

    # TODO 5: Return the reward tensor and metadata.
    metadata = {
        "mean_reward": mean_total,
        "mean_format_reward": mean_format,
    }
    
    return total_r, metadata
