#!/usr/bin/env python3
"""Simulate a streaming MOSAICache rollout."""

import argparse
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mosaicache import haar_descriptor
from mosaicache.config import MOSAICacheConfig, PRESETS
from mosaicache.cache_policy import MOSAICachePolicy


def run_rollout(
    cfg: MOSAICacheConfig,
    num_chunks: int = 80,
    seed: int = 17,
    backend: str = "auto",
) -> None:
    if num_chunks < 1:
        raise ValueError("num_chunks must be positive.")
    use_torch = backend == "torch" or (
        backend == "auto" and haar_descriptor.torch is not None
    )

    policy = MOSAICachePolicy(cfg, video_seed=seed)
    rng = random.Random(seed)

    turning_points = {12, 24, 37, 51, 66}

    if use_torch:
        import torch
        from mosaicache.haar_descriptor import compute_descriptor_13d
        from mosaicache.rope_pooling import build_spatial_rope_tables, phase_aligned_pool_2x2

        torch.manual_seed(seed)
        h_lat, w_lat, d_head = cfg.latent_height, cfg.latent_width, 16
        cos, sin = build_spatial_rope_tables(h_lat, w_lat, spatial_dim=d_head)
        base_state = torch.randn(cfg.chunk_frames, h_lat, w_lat, d_head)

        def pool_fn(k_f, v_f):
            return phase_aligned_pool_2x2(k_f, v_f, cos, sin, time_dim=0)

        for t in range(num_chunks):
            scale = 1.8 if t in turning_points else 0.08
            base_state = 0.96 * base_state + scale * torch.randn_like(base_state)
            z_t = compute_descriptor_13d(base_state, eps=cfg.descriptor_eps)
            policy.update(
                chunk_idx=t,
                k_chunk=base_state,
                v_chunk=base_state,
                descriptor_z=z_t,
                pool_fn=pool_fn,
            )
            _, _, attn_tok = policy.assemble_readout(
                current_frames=cfg.chunk_frames,
                current_start_frame=(t + 1) * cfg.chunk_frames,
            )
        backend_name = f"PyTorch ({h_lat}x{w_lat} tensors)"
    else:
        z_state = [0.0] * 13
        for t in range(num_chunks):
            scale = 2.5 if t in turning_points else 0.05
            z_state = [0.98 * v + 0.02 + rng.gauss(0.0, scale) for v in z_state]
            policy.update(
                chunk_idx=t,
                k_chunk=None,
                v_chunk=None,
                descriptor_z=z_state,
            )
            _, _, attn_tok = policy.assemble_readout(
                current_frames=cfg.chunk_frames,
                current_start_frame=(t + 1) * cfg.chunk_frames,
            )
        backend_name = "Python"

    n_nat, n_pool = policy.composition_counts()
    mem_fe = policy.memory_tokens / cfg.tokens_per_frame
    rec_fe = policy.recent_tokens / cfg.tokens_per_frame
    attn_fe = attn_tok / cfg.tokens_per_frame
    retained = policy.retained_chunk_indices()
    gaps = [b - a for a, b in zip(retained, retained[1:])]

    latent_frames = num_chunks * cfg.chunk_frames
    print(f"MOSAICache rollout ({backend_name}): {num_chunks} chunks, "
          f"{latent_frames} latent frames, {latent_frames / 4:g}s")
    print(f"M={cfg.memory_fe}, R={cfg.recent_fe}, B={cfg.attention_cap_fe} FE; "
          f"p={cfg.slot_period}, delta={cfg.slot_radius}, s_nat={cfg.native_stride}")
    print(f"Memory: {n_nat} Native + {n_pool} Pooled, {mem_fe:.2f}/{cfg.memory_fe} FE")
    print(f"Recent: {rec_fe:.2f}/{cfg.recent_fe} FE")
    print(f"Attention: {attn_fe:.2f}/{cfg.attention_cap_fe} FE")
    if retained:
        print(f"Retained chunks: {retained[0]}–{retained[-1]}")
    if gaps:
        print(f"Retained chunk gaps: {min(gaps)}–{max(gaps)} chunks")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MOSAICache 60s streaming rollout demo.")
    parser.add_argument("--preset", choices=PRESETS, default="m12_r3")
    parser.add_argument("--chunks", type=int, default=80, help="80 chunks = 240 latent frames = 60s at 16fps.")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--backend", choices=["auto", "torch", "python"], default="auto")
    args = parser.parse_args()

    if args.chunks < 1:
        parser.error("--chunks must be positive.")
    run_rollout(PRESETS[args.preset](), args.chunks, args.seed, args.backend)


if __name__ == "__main__":
    main()
