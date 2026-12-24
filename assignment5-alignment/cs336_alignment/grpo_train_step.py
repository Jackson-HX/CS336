"""Scratch scaffold for A5 §4.2.4 GRPO training step."""

from typing import Callable, Literal

import torch
from transformers import PreTrainedTokenizerBase

from cs336_alignment.aggregate_loss import aggregate_loss_across_microbatch
from cs336_alignment.group_normalized_rewards import compute_group_normalized_rewards
from cs336_alignment.policy_gradient_loss import compute_policy_gradient_loss
from cs336_alignment.response_log_probs import get_response_log_probs
from cs336_alignment.rollout_rewards import compute_rollout_rewards
from cs336_alignment.tokenization import tokenize_prompt_and_output


def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    batch_size = len(rollout_responses)
    if not (len(repeated_prompts) == len(repeated_ground_truths) == batch_size):
        raise ValueError("Prompts, responses, and ground truths must have equal lengths.")
    if group_size <= 0 or batch_size == 0 or batch_size % group_size:
        raise ValueError("The batch must contain complete, nonempty groups.")
    if gradient_accumulation_steps <= 0 or batch_size % gradient_accumulation_steps:
        raise ValueError("The batch size must be divisible by gradient_accumulation_steps.")
    if importance_reweighting_method != "none" and old_log_probs is None:
        raise ValueError("Off-policy training requires old_log_probs.")

    raw_rewards, reward_metadata = compute_rollout_rewards(
        reward_fn, rollout_responses, repeated_ground_truths
    )
    advantages, advantage_metadata = compute_group_normalized_rewards(
        raw_rewards, group_size, baseline, advantage_eps, advantage_normalizer
    )

    device = next(model.parameters()).device
    microbatch_size = batch_size // gradient_accumulation_steps
    optimizer.zero_grad(set_to_none=True)
    batch_loss = torch.zeros((), device=device)
    entropy_sum = torch.zeros((), device=device)
    token_count = torch.zeros((), device=device)
    loss_metadata: dict[str, torch.Tensor | float] = {}

    for start in range(0, batch_size, microbatch_size):
        end = start + microbatch_size
        encoded = tokenize_prompt_and_output(
            repeated_prompts[start:end], rollout_responses[start:end], tokenizer
        )
        input_ids = encoded["input_ids"].to(device)
        labels = encoded["labels"].to(device)
        response_mask = encoded["response_mask"].to(device)
        scores = get_response_log_probs(model, input_ids, labels, True)
        micro_old = None
        if old_log_probs is not None:
            micro_old = old_log_probs[start:end, :input_ids.shape[1]].to(device)
        token_loss, metrics = compute_policy_gradient_loss(
            advantages[start:end].to(device),
            scores["log_probs"],
            importance_reweighting_method,
            micro_old,
            cliprange,
            response_mask,
        )
        loss = aggregate_loss_across_microbatch(
            token_loss, response_mask, loss_normalization, normalization_constant
        )
        # Sequence means need averaging across microbatches. A fixed
        # denominator already accounts for the full batch.
        scaled_loss = loss / gradient_accumulation_steps if loss_normalization == "sequence" else loss
        scaled_loss.backward()
        batch_loss += scaled_loss.detach()
        entropy_sum += (scores["token_entropy"].detach() * response_mask).sum()
        token_count += response_mask.sum()
        for key, value in metrics.items():
            loss_metadata[key] = loss_metadata.get(key, 0.0) + value / gradient_accumulation_steps

    parameters = list(model.parameters())
    if max_grad_norm is not None:
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
    else:
        norms = [p.grad.detach().norm() for p in parameters if p.grad is not None]
        grad_norm = torch.stack(norms).norm() if norms else torch.zeros((), device=device)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    metadata = {
        **reward_metadata,
        **advantage_metadata,
        **loss_metadata,
        "loss": batch_loss,
        "grad_norm": grad_norm.detach(),
        "token_entropy": entropy_sum / token_count.clamp_min(1),
    }
    return batch_loss, metadata
