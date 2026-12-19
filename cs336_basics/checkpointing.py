import os
from typing import IO, BinaryIO

import torch


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
) -> None:
    """Save the training state to a path or binary stream."""
    # TODO: Save the model state, optimizer state, and iteration to out.
    my_ckp = {}
    my_ckp["model"] = model.state_dict()
    my_ckp["optimizer"] = optimizer.state_dict()
    my_ckp["iteration"] = iteration
    torch.save(my_ckp, out)


def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """Restore the supplied model and optimizer and return the saved iteration."""
    # TODO: Read the checkpoint from src and restore both states.
    # TODO: Return the saved iteration.
    ckp = torch.load(src)
    model.load_state_dict(ckp["model"])
    optimizer.load_state_dict(ckp["optimizer"])
    return ckp["iteration"]