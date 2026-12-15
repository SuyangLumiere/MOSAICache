"""Spatial phase-aligned pooling and compact RoPE coordinates."""

from typing import List, Tuple

try:
    import torch
except ImportError:
    torch = None


def _apply_2d_rope(
    x: "torch.Tensor",
    cos: "torch.Tensor",
    sin: "torch.Tensor",
    inverse: bool = False,
) -> "torch.Tensor":
    even, odd = x[..., 0::2], x[..., 1::2]
    sin = -sin if inverse else sin
    return torch.stack(
        (even * cos - odd * sin, even * sin + odd * cos), dim=-1
    ).flatten(-2)


def _axis_angles(positions: "torch.Tensor", pairs: int, base: float) -> "torch.Tensor":
    exponents = torch.arange(pairs, device=positions.device, dtype=positions.dtype)
    return positions[..., None] * base ** (-exponents / pairs)


def build_spatial_rope_tables(
    height: int,
    width: int,
    spatial_dim: int,
    base: float = 10000.0,
    device=None,
    dtype=None,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Return height/width cosine and sine tables of shape (H, W, D_spatial/2)."""
    if torch is None:
        raise RuntimeError("PyTorch is required to build RoPE tables.")
    if spatial_dim <= 0 or spatial_dim % 4:
        raise ValueError("spatial_dim must be a positive multiple of four.")

    pairs = spatial_dim // 4
    angle_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    rows = torch.arange(height, device=device, dtype=angle_dtype)
    cols = torch.arange(width, device=device, dtype=angle_dtype)
    theta_h = _axis_angles(rows, pairs, base)[:, None, :].expand(height, width, pairs)
    theta_w = _axis_angles(cols, pairs, base)[None, :, :].expand(height, width, pairs)
    theta = torch.cat((theta_h, theta_w), dim=-1)
    return theta.cos().to(dtype=dtype), theta.sin().to(dtype=dtype)


def _block_mean(x: "torch.Tensor") -> "torch.Tensor":
    return 0.25 * (
        x[..., 0::2, 0::2, :] + x[..., 0::2, 1::2, :]
        + x[..., 1::2, 0::2, :] + x[..., 1::2, 1::2, :]
    )


def phase_aligned_pool_2x2(
    k_frame: "torch.Tensor",
    v_frame: "torch.Tensor",
    spatial_cos: "torch.Tensor",
    spatial_sin: "torch.Tensor",
    time_dim: int = 0,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Pool (..., H, W, D) frames at the top-left phase of each 2×2 block."""
    if k_frame.shape[-3] % 2 or k_frame.shape[-2] % 2:
        raise ValueError("2×2 pooling requires even spatial dimensions.")

    k_dtype = torch.promote_types(torch.promote_types(k_frame.dtype, spatial_cos.dtype), torch.float32)
    k_time = k_frame[..., :time_dim].to(k_dtype)
    k_spatial = k_frame[..., time_dim:].to(k_dtype)
    rotated_mean = _block_mean(_apply_2d_rope(k_spatial, spatial_cos, spatial_sin))
    spatial_pool = _apply_2d_rope(
        rotated_mean, spatial_cos[::2, ::2], spatial_sin[::2, ::2], inverse=True
    )
    k_pool = torch.cat((_block_mean(k_time), spatial_pool), dim=-1)
    v_dtype = torch.promote_types(v_frame.dtype, torch.float32)
    v_pool = _block_mean(v_frame.to(v_dtype))
    return k_pool.to(k_frame.dtype), v_pool.to(v_frame.dtype)


def compact_temporal_reindex(
    num_memory_entries: int,
    num_recent_frames: int,
    num_current_frames: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Assign consecutive frame coordinates to Memory, Recent, and current."""
    recent_start = num_memory_entries
    current_start = recent_start + num_recent_frames
    return (
        list(range(recent_start)),
        list(range(recent_start, current_start)),
        list(range(current_start, current_start + num_current_frames)),
    )
