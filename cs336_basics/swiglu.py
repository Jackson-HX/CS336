import torch
import torch.nn
from cs336_basics.linear import Linear


def silu(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x) * x


class SwiGLU(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.device = device
        self.dtype = dtype
        
        self.w1 = Linear(d_model, d_ff, device, dtype)
        self.w3 = Linear(d_model, d_ff, device, dtype)
        self.w2 = Linear(d_ff, d_model, device, dtype)
        
        
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 𝑊2(SiLU(𝑊1𝑥) ⊙ 𝑊3𝑥)
        temp = self.w1(x)
        return self.w2(silu(temp) * self.w3(x))
