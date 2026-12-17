"""Device alias and positional-encoding helper of the MANTa boundary predictor."""

import math

import torch

type Device = torch.device | str


def sinusoidal_positional_encoding(length: int, dim: int, device: Device) -> torch.Tensor:
    """Standard sinusoidal position encoding (Vaswani et al. 2017)."""
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(
        1
    )
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)
    # dim may be odd, so cos can have one column less than sin.
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
    return pe
