import math


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """Return the learning rate at iteration it (Section 4.4).

    cosine_cycle_iters is the iteration at which annealing ends.
    """
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters

    if it > cosine_cycle_iters:
        return min_learning_rate

    # Progress runs from 0 at the end of warmup to 1 at the end of annealing.
    progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    decay_factor = 0.5 * (1 + math.cos(math.pi * progress))
    return min_learning_rate + decay_factor * (max_learning_rate - min_learning_rate)
