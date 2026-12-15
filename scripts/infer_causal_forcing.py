#!/usr/bin/env python3
"""Run MOSAICache with Causal-Forcing's Wan2.1 long_video pipeline."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mosaicache import MOSAICachePolicy
from mosaicache.config import PRESETS


def check_schedule(cfg, num_chunks, seed):
    policy = MOSAICachePolicy(cfg, video_seed=seed)
    for t in range(num_chunks):
        descriptor = [0.01 * t + (0.5 if t % 15 == 0 else 0.0)] * 13
        policy.update(t, None, None, descriptor)
        _, _, tokens = policy.assemble_readout(cfg.chunk_frames, (t + 1) * cfg.chunk_frames)
        assert policy.memory_tokens <= cfg.memory_token_budget
        assert policy.recent_tokens <= cfg.recent_token_budget
        assert tokens <= cfg.attention_token_cap

    native, pooled = policy.composition_counts()
    print(
        f"Memory: {native} Native + {pooled} Pooled "
        f"({policy.memory_tokens / cfg.tokens_per_frame:.2f}/{cfg.memory_fe} FE), "
        f"Recent: {policy.recent_tokens / cfg.tokens_per_frame:.2f}/{cfg.recent_fe} FE."
    )


def generate(args, cfg, total_latent_frames):
    import torch
    from omegaconf import OmegaConf
    from torchvision.io import write_video

    from mosaicache.causal_forcing import use_mosaicache

    checkout = args.causal_forcing_root.expanduser().resolve()
    long_video = checkout / "long_video"
    checkpoint = args.checkpoint.expanduser().resolve(strict=True)
    output = args.output_dir.expanduser().resolve() / "sample.mp4"
    config_path = (
        args.config.expanduser().resolve(strict=True)
        if args.config is not None else long_video / "configs/rolling_forcing_dmd.yaml"
    )
    if not long_video.is_dir():
        raise FileNotFoundError(f"Causal-Forcing long_video directory: {long_video}")
    if not torch.cuda.is_available():
        raise RuntimeError("Causal-Forcing generation requires CUDA.")

    # Wan's model loader resolves wan_models relative to long_video.
    os.chdir(long_video)
    sys.path.insert(0, str(long_video))
    from pipeline.rolling_forcing_inference import CausalInferencePipeline
    from utils.misc import set_seed

    settings = OmegaConf.merge(OmegaConf.load("configs/default_config.yaml"), OmegaConf.load(config_path))
    if settings.independent_first_frame or settings.num_frame_per_block != cfg.chunk_frames:
        raise ValueError("Use the three-frame text-to-video Rolling Forcing configuration.")
    if total_latent_frames < len(settings.denoising_step_list) * cfg.chunk_frames:
        raise ValueError("The rollout must contain at least one full denoising window.")

    device = torch.device("cuda")
    set_seed(args.seed)
    pipeline = CausalInferencePipeline(settings, device=device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = state["generator" if args.no_ema else "generator_ema"]
    pipeline.generator.load_state_dict({
        name.replace("_fsdp_wrapped_module.", ""): param for name, param in weights.items()
    })
    del state, weights
    pipeline = pipeline.to(device=device, dtype=torch.bfloat16).eval()

    with torch.inference_mode(), use_mosaicache(pipeline, cfg, args.seed):
        noise = torch.randn(
            1, total_latent_frames, 16, cfg.latent_height * 2, cfg.latent_width * 2,
            device=device, dtype=torch.bfloat16,
        )
        video = pipeline.inference_rolling_forcing(noise=noise, text_prompts=[args.prompt])
        frames = (video[0].permute(0, 2, 3, 1) * 255).round().to(torch.uint8).cpu()

    output.parent.mkdir(parents=True, exist_ok=True)
    write_video(str(output), frames, fps=16)
    print(f"Saved {frames.shape[0]} frames to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--causal-forcing-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path, help="Defaults to the checkout's rolling_forcing_dmd.yaml.")
    parser.add_argument("--prompt", default="A wooden sailboat gliding across a calm river at sunset.")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--duration-sec", type=int, default=60)
    parser.add_argument("--latent-frames", type=int, help="Override the nominal duration.")
    parser.add_argument("--preset", choices=PRESETS, default="m12_r3")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/causal_forcing"))
    parser.add_argument("--no-ema", action="store_true", help="Use generator weights instead of generator_ema.")
    parser.add_argument("--dry-run", action="store_true", help="Check the schedule without model weights.")
    args = parser.parse_args()

    cfg = PRESETS[args.preset]()
    frames = args.latent_frames if args.latent_frames is not None else args.duration_sec * 4
    if frames < cfg.chunk_frames or frames % cfg.chunk_frames:
        parser.error(f"Latent frames must be a positive multiple of {cfg.chunk_frames}.")
    num_chunks = frames // cfg.chunk_frames

    if args.dry_run or (args.causal_forcing_root is None and args.checkpoint is None):
        print(f"{args.preset.upper()} schedule: {frames} latent frames, {num_chunks} chunks")
        check_schedule(cfg, num_chunks, args.seed)
    elif args.causal_forcing_root is None or args.checkpoint is None:
        parser.error("Pass both --causal-forcing-root and --checkpoint for generation.")
    else:
        generate(args, cfg, frames)


if __name__ == "__main__":
    main()
