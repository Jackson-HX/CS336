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
      # (batch_size, sequence_length, d_model) -> Output of the same shape
      in_dtype = x.dtype
      x = x.to(torch.float32)
      # Your code here performing RMSNorm
      result = []
      for sequence in x:
        cur_seq = []
        for id in sequence:
          sq_sum = 0
          for feature in id:
            sq_sum += feature * feature
          sq_sum = (sq_sum / len(id) + self.eps) ** (1/2)
          cur_seq.append(id * self.weight / sq_sum)
        result.append(torch.stack(cur_seq))
      result = torch.stack(result)
      # Return the result in the original dtype
      return result.to(in_dtype)
