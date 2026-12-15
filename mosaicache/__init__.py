"""MOSAICache: Training-free heterogeneous KV-cache for long-video diffusion."""

from .config import MOSAICacheConfig, PRESETS
from .haar_descriptor import (
    compute_haar_subbands,
    compute_descriptor_13d,
    compute_second_order_innovation,
)
from .rope_pooling import (
    build_spatial_rope_tables,
    phase_aligned_pool_2x2,
    compact_temporal_reindex,
)
from .cache_policy import CacheEntry, MOSAICachePolicy
from .hook import MOSAICacheAdapter

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "MOSAICacheConfig",
    "PRESETS",
    "CacheEntry",
    "MOSAICachePolicy",
    "MOSAICacheAdapter",
    "compute_haar_subbands",
    "compute_descriptor_13d",
    "compute_second_order_innovation",
    "build_spatial_rope_tables",
    "phase_aligned_pool_2x2",
    "compact_temporal_reindex",
]
