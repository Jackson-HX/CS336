import torch
import torch.nn

class RotaryPositionalEmbedding(torch.nn.Module):
  def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None = None) -> None:
    super().__init__()
    self.theta = theta
    self.d_k = d_k
    self.max_seq_len = max_seq_len
    self.device = device
    
    freqs = []
    for i in range(1, d_k // 2 + 1):
      inv_freq = 1 / (theta ** ((2 * i - 2) / d_k))
      freqs.append(inv_freq)    
    freqs = torch.tensor(freqs, device=device)
    positions = torch.arange(max_seq_len, device=device)
    angles = torch.outer(positions, freqs)
    
    self.register_buffer("cos", torch.cos(angles), persistent=False)
    self.register_buffer("sin", torch.sin(angles), persistent=False)
    
  def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
    sel_cos = self.cos[token_positions]
    sel_sin = self.sin[token_positions]
    
    reshaped_x = torch.reshape(x, (x.shape[:-1])+(self.d_k // 2, 2))
    x1 = reshaped_x[..., 0]
    x2 = reshaped_x[..., 1]
    
    # x1' = cosx1 - sinx2
    # x2' = sinx1 + cosx2
    x1_p = sel_cos * x1 - sel_sin * x2
    x2_p = sel_sin * x1 + sel_cos * x2
    return torch.stack([x1_p, x2_p], dim=-1).reshape_as(x)