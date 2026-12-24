"""Scratch scaffold for A5 policy-gradient loss."""

from typing import Literal

import torch


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    # TODO 1: Reshape each response's reward or advantage for broadcasting.
    reshaped = raw_rewards_or_advantages.reshape(-1, 1)
    
    # TODO 2: Handle "none" using the on-policy objective.
    if importance_reweighting_method == "none":
        per_token_loss = -reshaped * policy_log_probs
        
    # TODO 3: For "noclip", compute token importance ratios from log probabilities.
    if importance_reweighting_method == "noclip":
        ratio = torch.exp(policy_log_probs - old_log_probs)
        per_token_loss = -reshaped * ratio
    
    # TODO 4: For "grpo", apply the clipped token-level objective.
    if importance_reweighting_method == "grpo":
        ratio = torch.exp(policy_log_probs - old_log_probs)
        clipped_ratio = torch.clamp(
            ratio,
            min=1 - cliprange,
            max=1 + cliprange,
        )
        unclipped = ratio * reshaped
        clipped = clipped_ratio * reshaped
        per_token_loss = -torch.minimum(unclipped, clipped)
    
    # TODO 5: For "gspo", compute the masked sequence log-ratio and clip.
    if importance_reweighting_method == "gspo":
        if old_log_probs is None or cliprange is None or response_mask is None:
            raise ValueError("GSPO requires old_log_probs, cliprange, and response_mask.")
        log_ratio = policy_log_probs - old_log_probs
        masked_log_ratio = log_ratio * response_mask
        lengths = response_mask.sum(dim=1, keepdim=True)
        if (lengths == 0).any():
            raise ValueError("GSPO requires at least one response token per sequence.")
        sequence_log_ratio = masked_log_ratio.sum(dim=1, keepdim=True) / lengths
        ratio = torch.exp(sequence_log_ratio)
        clipped_ratio = torch.clamp(ratio, min=1 - cliprange, max=1 + cliprange)
        unclipped = ratio * reshaped
        clipped = clipped_ratio * reshaped
        per_token_loss = -torch.minimum(unclipped, clipped).expand_as(policy_log_probs)
    
    # TODO 6: Return the negative objective per token and logging metadata.
    metadata = {}
    if importance_reweighting_method in ("grpo", "gspo"):
        metadata["clip_fraction"] = (clipped < unclipped).float().mean().detach()
    return per_token_loss, metadata
