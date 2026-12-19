import torch

def softmax(in_features: torch.Tensor, dim: int) -> torch.Tensor:
  max_val = torch.amax(in_features, dim, keepdim=True)
  entry = in_features - max_val
  exp = torch.exp(entry)
  total = torch.sum(exp, dim, keepdim=True)
  entry = exp / total
    
  return entry