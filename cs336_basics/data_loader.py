import numpy.typing as npt
import torch


def get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return inputs and next-token targets, each shaped (batch_size, context_length)."""
    # TODO: Sample valid starting indices.
    ds_sz = len(dataset)
    start_indice = torch.randint(ds_sz - context_length, (batch_size,))
    indices = start_indice[:, None] + torch.arange(context_length)

    x = dataset[indices]
    y = dataset[indices + 1]
    
    return (
      torch.as_tensor(x, dtype=torch.long, device=device),
      torch.as_tensor(y, dtype=torch.long, device=device)
    )
