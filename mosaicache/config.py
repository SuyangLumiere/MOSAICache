"""MOSAICache configurations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MOSAICacheConfig:
    """Defaults use the 30×52 Wan2.1 patch grid and the M12/R3 budget."""

    chunk_frames: int = 3
    latent_height: int = 30
    latent_width: int = 52
    memory_fe: int = 12
    recent_fe: int = 3
    attention_cap_fe: int = 21
    slot_period: int = 3
    slot_radius: int = 1
    native_stride: int = 4
    descriptor_eps: float = 1e-6
    pool_stride: int = 2

    def __post_init__(self) -> None:
        if min(self.chunk_frames, self.latent_height, self.latent_width) < 1:
            raise ValueError("Chunk size and spatial dimensions must be positive.")
        if self.pool_stride != 2 or self.latent_height % 2 or self.latent_width % 2:
            raise ValueError("2×2 pooling requires pool_stride=2 and an even spatial grid.")
        if not 0 <= 2 * self.slot_radius < self.slot_period:
            raise ValueError("Slot neighborhoods require 0 <= 2 * slot_radius < slot_period.")
        if self.native_stride < 1 or self.descriptor_eps <= 0:
            raise ValueError("native_stride and descriptor_eps must be positive.")
        if min(self.memory_fe, self.recent_fe) < 0:
            raise ValueError("Cache budgets must be nonnegative.")
        if self.memory_fe + self.recent_fe > self.attention_cap_fe:
            raise ValueError("M + R exceeds the attention cap B.")

    @property
    def tokens_per_frame(self) -> int:
        return self.latent_height * self.latent_width

    @property
    def pooled_tokens_per_frame(self) -> int:
        return self.tokens_per_frame // self.pool_stride**2

    @property
    def memory_token_budget(self) -> int:
        return self.memory_fe * self.tokens_per_frame

    @property
    def recent_token_budget(self) -> int:
        return self.recent_fe * self.tokens_per_frame

    @property
    def attention_token_cap(self) -> int:
        return self.attention_cap_fe * self.tokens_per_frame

    @property
    def d_min(self) -> int:
        return self.slot_period - 2 * self.slot_radius

    @property
    def d_max(self) -> int:
        return self.slot_period + 2 * self.slot_radius

    @classmethod
    def canonical_m12_r3(cls) -> "MOSAICacheConfig":
        return cls()

    @classmethod
    def medium_m8_r3(cls) -> "MOSAICacheConfig":
        return cls(memory_fe=8)

    @classmethod
    def compact_m4_r3(cls) -> "MOSAICacheConfig":
        return cls(memory_fe=4)


PRESETS = {
    "m12_r3": MOSAICacheConfig.canonical_m12_r3,
    "m8_r3": MOSAICacheConfig.medium_m8_r3,
    "m4_r3": MOSAICacheConfig.compact_m4_r3,
}
