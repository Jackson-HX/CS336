import torch
import math

class AdamW(torch.optim.Optimizer):
    """CS336 Section 4.3, Algorithm 1 (page 32)."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        defaults = {}
        defaults["lr"] = lr
        defaults["betas"] = betas
        defaults["eps"] = eps
        defaults["weight_decay"] = weight_decay
        super().__init__(params, defaults)
        
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
          lr = group["lr"] # Get the learning rate.
          betas = group["betas"]
          eps = group["eps"]
          weight_decay = group["weight_decay"]
          for p in group["params"]:
            if p.grad is None:
              continue
              
            state = self.state[p] # Get state associated with p.
            if not state:
              state["m1"] = torch.zeros_like(p)
              state["m2"] = torch.zeros_like(p)
            m1 = state["m1"]
            m2 = state["m2"]
            t = state.get("t", 0) # Get iteration number from the state, or 0.
            grad = p.grad.data # Get the gradient of loss with respect to p.
            state["t"] = t + 1 # Increment iteration number.
            
            # AdamW Algo
            # unpack betas
            t = state.get("t", 0)
            adj_lr = lr * (math.sqrt(1 - betas[1] ** (t))) / (1 - betas[0] ** (t))
            # weight decay
            with torch.no_grad():
              p.mul_(1 - lr * weight_decay)
              #first momentum
              state["m1"] = betas[0] * m1 + (1 - betas[0]) * grad
              state["m2"] = betas[1] * m2 + (1 - betas[1]) * (grad ** 2)
              # weight updates
              p.sub_(adj_lr * state["m1"] / (torch.sqrt(state["m2"]) + eps))
              
        return loss