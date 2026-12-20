import torch
import torch.nn

class RMSNorm(torch.nn.Module): 
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        
        # matrix = outfeatures * infeatures
        weight_tensor = torch.ones(size=(d_model,), device = device, dtype=dtype)
        self.weight = torch.nn.Parameter(weight_tensor)
        
        #sigma = (2 / (in_features+out_features)) ** (1/2)
        #torch.nn.init.trunc_normal_(self.weight, 0, sigma, -3 * sigma, 3 * sigma)'''
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        inv_rms = torch.rsqrt(x_float.square().mean(dim=-1, keepdim=True) + self.eps)
        return (x_float * inv_rms * self.weight).to(x.dtype)
