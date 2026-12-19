import torch
import torch.nn

class Embedding(torch.nn.Module): 
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype
        
        learned_table_tensor = torch.empty(size=(num_embeddings, embedding_dim), device=device, dtype=dtype)
        self.weight = torch.nn.Parameter(learned_table_tensor)
        torch.nn.init.trunc_normal_(self.weight, mean=0, std=1, a=-3, b=3)
        
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # (...,) token IDs -> (..., embedding_dim)
        return self.weight[token_ids]
