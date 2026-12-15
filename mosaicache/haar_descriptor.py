"""Haar statistics and second-order spectral innovation."""

import math
from typing import Dict, Optional, Sequence, Union

try:
    import torch
except ImportError:
    torch = None

SUBBANDS = ("LL", "LH", "HL", "HH")
Descriptor = Union["torch.Tensor", Sequence[float]]


def compute_haar_subbands(v_chunk: "torch.Tensor") -> Dict[str, "torch.Tensor"]:
    """Return four orthonormal Haar subbands of an (F, H, W, D) tensor."""
    if v_chunk.ndim != 4 or v_chunk.shape[1] % 2 or v_chunk.shape[2] % 2:
        raise ValueError("Expected an (F, H, W, D) tensor with even H and W.")

    x00 = v_chunk[:, 0::2, 0::2, :]
    x01 = v_chunk[:, 0::2, 1::2, :]
    x10 = v_chunk[:, 1::2, 0::2, :]
    x11 = v_chunk[:, 1::2, 1::2, :]
    return {
        "LL": 0.5 * (x00 + x01 + x10 + x11),
        "LH": 0.5 * (x00 - x01 + x10 - x11),
        "HL": 0.5 * (x00 + x01 - x10 - x11),
        "HH": 0.5 * (x00 - x01 - x10 + x11),
    }


def compute_descriptor_13d(v_chunk: "torch.Tensor", eps: float = 1e-6) -> "torch.Tensor":
    """Concatenate relative band scales, overall scale, frame differences, and biases."""
    if torch is None:
        raise RuntimeError("PyTorch is required to compute the Haar descriptor.")
    if v_chunk.dtype != torch.float64:
        v_chunk = v_chunk.float()
    subbands = compute_haar_subbands(v_chunk)
    eps_sq = eps * eps
    bar_ell, d_band, beta_band = [], [], []

    for band in SUBBANDS:
        h_b = subbands[band]
        energy = h_b.square().mean(dim=(1, 2, 3))
        ell_frame = 0.5 * energy.clamp_min(eps_sq).log()
        bar_ell.append(ell_frame.mean())
        d_band.append(ell_frame[-1] - ell_frame[0])
        beta_band.append(h_b.mean() / energy.mean().clamp_min(eps_sq).sqrt())

    bar_ell_t = torch.stack(bar_ell)
    m_t = bar_ell_t.mean()
    return torch.cat(
        (bar_ell_t - m_t, m_t.unsqueeze(0), torch.stack(d_band), torch.stack(beta_band))
    )


def compute_second_order_innovation(
    z_curr: Descriptor,
    z_prev1: Optional[Descriptor],
    z_prev2: Optional[Descriptor],
) -> float:
    """Return ||z_t - 2 z_{t-1} + z_{t-2}||₂, with a_0 = a_1 = 0."""
    if z_prev1 is None or z_prev2 is None:
        return 0.0
    if torch is not None and isinstance(z_curr, torch.Tensor):
        return torch.linalg.vector_norm(z_curr - 2 * z_prev1 + z_prev2).item()
    squared_norm = sum((c - 2 * p1 + p2)**2 for c, p1, p2 in zip(z_curr, z_prev1, z_prev2))
    return math.sqrt(squared_norm)
