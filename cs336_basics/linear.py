import torch
import torch.nn

class Linear(torch.nn.Module): 
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # matrix = outfeatures * infeatures
        weight_tensor = torch.empty(size=(out_features, in_features), device = device, dtype=dtype)
        self.weight = torch.nn.Parameter(weight_tensor)
        sigma = (2 / (in_features+out_features)) ** (1/2)
        torch.nn.init.trunc_normal_(self.weight, 0, sigma, -3 * sigma, 3 * sigma)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [sequence, input] * WT[in, out] = Y
        y = x @ self.weight.transpose(0, 1)
        return y
