from collections.abc import Iterable

import torch


def gradient_clipping(
    parameters: Iterable[torch.nn.Parameter],
    max_l2_norm: float,
) -> None:
    """Clip gradients in place using their combined L2 norm (Section 4.5)."""
    eps = 1e-6

    # TODO: Collect the available gradients. The iterable may be single-use.
    global_norm = 0
    parameters = list(parameters)
    for p in parameters:
      if p.grad is None:
        continue
      global_norm += torch.sum(p.grad ** 2)
    if global_norm == 0:
      return
    global_norm = torch.sqrt(global_norm)
    
    if global_norm > max_l2_norm:
      scale = max_l2_norm / (global_norm + eps)
      for p in parameters:
        if p.grad is None:
          continue
        p.grad.mul_(scale)
        
    