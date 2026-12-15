# MOSAICache

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A lightweight, training-free heterogeneous KV-cache implementation for long-horizon autoregressive video diffusion (60s+ generation on Wan2.1 / Causal-Forcing).

<p align="center">
  <img src="assets/method_overview.png" alt="MOSAICache overview" width="98%">
</p>

## Features

- **Training-Free Drop-In Cache**: Plugs into existing autoregressive video diffusion models without retraining or weight modification.
- **Heterogeneous Memory**: Combines dense Recent frames, sparse Native keyframes (1 FE), and 2×2 Pooled long-range references (0.25 FE) under a strict KV-cache budget.
- **Phase-Aligned 3D-RoPE Pooling**: Preserves spatial RoPE alignment when pooling KV tokens and reindexes history with compact temporal coordinates.
- **Ready-to-Run Integration**: Includes a pure-Python reference mode for CPU verification and a hook for 60-second Wan2.1 + Causal-Forcing inference.

## Project Structure

```text
Mosaicache/
├── assets/
│   └── method_overview.png         # Method overview figure
├── bash/
│   ├── run_demo.sh                 # Run math checks, 60s rollout demo, and dry-run
│   └── run_causal_forcing_60s.sh   # Launch 60s Wan2.1 + Causal-Forcing inference
├── mosaicache/
│   ├── config.py                   # Cache configs and m12_r3 / m8_r3 / m4_r3 presets
│   ├── haar_descriptor.py          # 2-D Haar descriptor and innovation scoring
│   ├── rope_pooling.py             # Phase-aligned 2x2 RoPE pooling & temporal reindexing
│   ├── cache_policy.py             # Streaming slot selection, eviction, and readout
│   ├── hook.py                     # Multi-layer MOSAICacheAdapter
│   └── causal_forcing.py           # Context manager hooking Causal-Forcing
├── scripts/
│   ├── verify_math_properties.py   # Verify cache invariants and mathematical identities
│   ├── run_demo.py                 # Synthetic 80-chunk (60s) streaming rollout demo
│   └── infer_causal_forcing.py     # End-to-end CLI for Causal-Forcing generation
├── tests/
│   └── test_mosaicache.py          # Unit tests
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Installation

### CPU-Only (Policy & Verification)

No extra dependencies are required beyond Python 3.10+. Optionally install in editable mode:

```bash
pip install -e .
```

### GPU Inference (Wan2.1 + Causal-Forcing)

Tested on Linux x86-64 with Python 3.10, CUDA 12.4, and an NVIDIA GPU (≥ 32 GiB VRAM recommended for 60s generation):

```bash
python3.10 -m venv .venv
source .venv/bin/activate

python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl'
python -m pip install -e . --no-deps
```

## Usage

### 1. Quick Verification (CPU)

```bash
# Verify invariants & run a synthetic 80-chunk (60s) rollout
bash bash/run_demo.sh

# Run unit tests
python3 -m unittest discover -s tests -v
```

### 2. 60-Second Video Generation (Wan2.1 + Causal-Forcing)

Clone the pinned Causal-Forcing repository and download the Wan2.1-T2V-1.3B and Causal-Forcing checkpoints:

```bash
git clone https://github.com/thu-ml/Causal-Forcing.git ../Causal-Forcing
export CAUSAL_FORCING_ROOT="$(cd ../Causal-Forcing && pwd)"
git -C "$CAUSAL_FORCING_ROOT" checkout 4a35c2b775ba7c295d4c39e282bf6cc85a5cc21d

hf download Wan-AI/Wan2.1-T2V-1.3B \
  --local-dir "$CAUSAL_FORCING_ROOT/long_video/wan_models/Wan2.1-T2V-1.3B"
hf download zhuhz22/Causal-Forcing chunkwise/longvideo.pt \
  --local-dir "$CAUSAL_FORCING_ROOT/checkpoints"
export CHECKPOINT="$CAUSAL_FORCING_ROOT/checkpoints/chunkwise/longvideo.pt"
```

Run a quick 12-latent-frame smoke test or a full 60-second rollout (outputs `sample.mp4` at 16 fps):

```bash
# Smoke test (12 latent frames)
bash bash/run_causal_forcing_60s.sh \
  --latent-frames 12 \
  --output-dir outputs/smoke

# Full 60-second rollout (240 latent frames = 80 chunks)
bash bash/run_causal_forcing_60s.sh \
  --prompt "A wooden sailboat crossing a river at sunset." \
  --seed 17 \
  --preset m12_r3 \
  --output-dir outputs/causal_forcing_60s
```

Common CLI options for `scripts/infer_causal_forcing.py`:

| Flag | Default | Description |
| --- | --- | --- |
| `--preset` | `m12_r3` | History budget in frame equivalents (FE): `m12_r3` (15 FE), `m8_r3` (11 FE), `m4_r3` (7 FE). The current chunk is additional. |
| `--prompt` | sailboat prompt | Input text prompt |
| `--seed` | `17` | Random seed |
| `--duration-sec` | `60` | Target video duration in seconds (`duration_sec * 4` latent frames) |
| `--latent-frames` | `None` | Explicit latent frame count (multiple of 3; overrides `--duration-sec`) |
| `--no-ema` | `False` | Use `generator` instead of `generator_ema` weights |
| `--dry-run` | `False` | Check cache schedule on CPU without loading model weights |

### 3. Custom Pipeline Integration

Use `MOSAICacheAdapter` directly with unrotated `(F, B, heads, H, W, head_dim)` KV tensors:

```python
import torch.nn.functional as F
from mosaicache import MOSAICacheAdapter, MOSAICacheConfig

cfg = MOSAICacheConfig.canonical_m12_r3()
adapter = MOSAICacheAdapter(
    cfg,
    num_layers=30,
    video_seed=17,
    time_rope_dim=44,
    spatial_rope_dim=84,
)

# Inside each self-attention layer:
k_attn, v_attn, (_, _, cur_times) = adapter.assemble_history(
    layer_idx=layer_idx,
    current_k=k,
    current_v=v,
    current_start_frame=current_start_frame,
    apply_rope=True,
)
q_attn = adapter.rotate_query(q, cur_times)
out = F.scaled_dot_product_attention(q_attn, k_attn, v_attn)

# Once per finalized clean chunk across all layers:
adapter.commit_chunk(chunk_idx=chunk_idx, layer_kv=layer_kv)
```

## Acknowledgements

Built on top of [Wan2.1](https://github.com/Wan-Video/Wan2.1) and [Causal-Forcing](https://github.com/thu-ml/Causal-Forcing).

## License

This project is released under the [MIT License](LICENSE).
