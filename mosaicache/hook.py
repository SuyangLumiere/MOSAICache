"""Multi-layer MOSAICache adapter for unrotated Wan2.1 KV tensors."""

from typing import Dict, List, Tuple

try:
    import torch
except ImportError:
    torch = None

from .cache_policy import MOSAICachePolicy
from .config import MOSAICacheConfig
from .haar_descriptor import compute_descriptor_13d
from .rope_pooling import (
    _apply_2d_rope,
    _axis_angles,
    build_spatial_rope_tables,
    compact_temporal_reindex,
    phase_aligned_pool_2x2,
)


class MOSAICacheAdapter:
    """Commit the finalized KV for each chunk and assemble history per layer."""

    def __init__(
        self,
        config: MOSAICacheConfig,
        num_layers: int = 30,
        video_seed: int = 17,
        time_rope_dim: int = 44,
        spatial_rope_dim: int = 84,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for MOSAICacheAdapter.")
        if num_layers < 1:
            raise ValueError("num_layers must be positive.")
        if time_rope_dim < 0 or time_rope_dim % 2 or spatial_rope_dim < 4 or spatial_rope_dim % 4:
            raise ValueError("RoPE requires an even time dimension and spatial_dim divisible by four.")
        self.cfg = config
        self.num_layers = num_layers
        self.video_seed = video_seed
        self.time_rope_dim = time_rope_dim
        self.spatial_rope_dim = spatial_rope_dim
        self.policies = [
            MOSAICachePolicy(config, video_seed=video_seed) for _ in range(num_layers)
        ]
        self._spatial_rope_cache: Dict[tuple, Tuple["torch.Tensor", "torch.Tensor"]] = {}

    def _get_spatial_rope(self, frame: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
        dtype = torch.float64 if frame.dtype == torch.float64 else torch.float32
        key = (frame.device, dtype)
        if key not in self._spatial_rope_cache:
            self._spatial_rope_cache[key] = build_spatial_rope_tables(
                self.cfg.latent_height, self.cfg.latent_width, self.spatial_rope_dim,
                device=frame.device, dtype=dtype,
            )
        return self._spatial_rope_cache[key]

    def _pool_frame(
        self, k: "torch.Tensor", v: "torch.Tensor",
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        cos, sin = self._get_spatial_rope(k)
        return phase_aligned_pool_2x2(k, v, cos, sin, time_dim=self.time_rope_dim)

    def _check_kv(self, k: "torch.Tensor", v: "torch.Tensor", num_frames: int) -> None:
        head_dim = self.time_rope_dim + self.spatial_rope_dim
        if (
            k.ndim != 6 or k.shape != v.shape or k.shape[0] != num_frames
            or k.shape[-3:] != (self.cfg.latent_height, self.cfg.latent_width, head_dim)
        ):
            raise ValueError(
                f"Expected matching KV shaped ({num_frames}, B, heads, "
                f"{self.cfg.latent_height}, {self.cfg.latent_width}, {head_dim})."
            )
        if k.device != v.device or k.dtype != v.dtype or not k.is_floating_point():
            raise ValueError("K and V must share a floating-point dtype and device.")

    def commit_chunk(
        self,
        chunk_idx: int,
        layer_kv: List[Tuple["torch.Tensor", "torch.Tensor"]],
    ) -> float:
        """Commit layer-wise (F, B, heads, H, W, D) KV and return the layer-0 score."""
        if len(layer_kv) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} layers, got {len(layer_kv)}.")
        for k, v in layer_kv:
            self._check_kv(k, v, self.cfg.chunk_frames)

        v0 = layer_kv[0][1].detach()
        descriptor = compute_descriptor_13d(
            v0.permute(0, 3, 4, 1, 2, 5).flatten(3), eps=self.cfg.descriptor_eps
        )

        innovation = None
        for policy, (k, v) in zip(self.policies, layer_kv):
            policy.update(
                chunk_idx, k.detach().clone(), v.detach().clone(), descriptor,
                pool_fn=self._pool_frame, innovation_a=innovation,
            )
            innovation = policy.chunk_innovations[chunk_idx]
        return innovation

    @staticmethod
    def _flatten(frames: "torch.Tensor") -> "torch.Tensor":
        return frames.permute(1, 2, 0, 3, 4, 5).flatten(2, 4)

    def _rotate_frames(
        self, frames: "torch.Tensor", times: List[int], stride: int = 1,
    ) -> "torch.Tensor":
        cos, sin = self._get_spatial_rope(frames)
        spatial = _apply_2d_rope(
            frames[..., self.time_rope_dim:].to(cos.dtype),
            cos[::stride, ::stride], sin[::stride, ::stride],
        )
        if self.time_rope_dim == 0:
            return spatial.to(frames.dtype)

        positions = torch.as_tensor(times, device=frames.device, dtype=cos.dtype)
        theta = _axis_angles(positions, self.time_rope_dim // 2, 10000.0)
        theta = theta[:, None, None, None, None, :]
        temporal = _apply_2d_rope(
            frames[..., :self.time_rope_dim].to(cos.dtype), theta.cos(), theta.sin()
        )
        return torch.cat((temporal, spatial), dim=-1).to(frames.dtype)

    def rotate_query(self, query: "torch.Tensor", times: List[int]) -> "torch.Tensor":
        """Rotate dense current queries (F, B, heads, H, W, D) and flatten for SDPA."""
        self._check_kv(query, query, len(times))
        return self._flatten(self._rotate_frames(query, times))

    def assemble_history(
        self,
        layer_idx: int,
        current_k: "torch.Tensor",
        current_v: "torch.Tensor",
        current_start_frame: int,
        *,
        apply_rope: bool = False,
    ) -> Tuple["torch.Tensor", "torch.Tensor", Tuple[List[int], List[int], List[int]]]:
        """Return flattened (B, heads, tokens, D) KV and compact frame coordinates.

        With apply_rope=True, rotate Native and dense keys on the full grid and
        Pooled keys at the top-left coordinates of their 2×2 source blocks.
        """
        current_frames = current_k.shape[0]
        self._check_kv(current_k, current_v, current_frames)
        memory, recent, _ = self.policies[layer_idx].assemble_readout(
            current_frames, current_start_frame
        )
        recent_frames = sum(chunk.end_frame - chunk.start_frame + 1 for chunk in recent)
        coords = compact_temporal_reindex(len(memory), recent_frames, current_frames)
        mem_times, rec_times, cur_times = coords

        k_parts, v_parts = [], []
        for entry, time in zip(memory, mem_times):
            k = entry.k.unsqueeze(0)
            if apply_rope:
                stride = self.cfg.pool_stride if entry.fidelity == "Pooled" else 1
                k = self._rotate_frames(k, [time], stride)
            k_parts.append(self._flatten(k))
            v_parts.append(self._flatten(entry.v.unsqueeze(0)))

        offset = 0
        for chunk in recent:
            k = chunk.k
            stop = offset + k.shape[0]
            if apply_rope:
                k = self._rotate_frames(k, rec_times[offset:stop])
            k_parts.append(self._flatten(k))
            v_parts.append(self._flatten(chunk.v))
            offset = stop

        if apply_rope:
            current_k = self._rotate_frames(current_k, cur_times)
        k_parts.append(self._flatten(current_k))
        v_parts.append(self._flatten(current_v))
        return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2), coords
