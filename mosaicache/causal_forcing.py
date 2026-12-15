"""Bind MOSAICache to the Causal-Forcing long_video pipeline."""

from contextlib import contextmanager
from functools import wraps
from types import MethodType

import torch.nn.functional as F

from .hook import MOSAICacheAdapter


@contextmanager
def use_mosaicache(pipeline, config, seed):
    """Use the rolling loop's existing clean pass to commit finalized KV."""
    layers = [block.self_attn for block in pipeline.generator.model.blocks]
    adapter = MOSAICacheAdapter(config, num_layers=len(layers), video_seed=seed)
    start_with_cache = pipeline.kv_cache_clean
    start_with_crossattn = getattr(pipeline, "crossattn_cache", None)
    denoising_steps = len(pipeline.denoising_step_list)
    denoising_windows = 0
    capture = False
    chunk_idx = 0
    layer_kv = []

    def initialize_kv_cache(self, batch_size, dtype, device):
        self.kv_cache_clean = [{} for _ in layers]

    def before_generator(_, args, kwargs):
        nonlocal denoising_windows, capture, chunk_idx
        if not kwargs.get("updating_cache"):
            denoising_windows += 1
            capture = False
            return
        # During warm-up the stock loop reruns a clean pass for the same prefix.
        capture = denoising_windows >= denoising_steps
        if capture:
            chunk_idx = kwargs["current_start"] // (config.tokens_per_frame * config.chunk_frames)
            layer_kv.clear()

    def after_generator(_, args, output):
        if capture:
            adapter.commit_chunk(chunk_idx, layer_kv)
            layer_kv.clear()

    def attention_forward(layer_idx, original):
        @wraps(original)
        def forward(
            x, seq_lens, grid_sizes, freqs, block_mask, kv_cache=None,
            current_start=0, cache_start=None, updating_cache=False,
        ):
            if kv_cache is None:
                return original(
                    x, seq_lens, grid_sizes, freqs, block_mask, kv_cache,
                    current_start, cache_start, updating_cache=updating_cache,
                )

            layer = layers[layer_idx]
            batch, tokens, _ = x.shape
            height, width = config.latent_height, config.latent_width
            frames = tokens // config.tokens_per_frame
            shape = (batch, frames, height, width, layer.num_heads, layer.head_dim)
            q = layer.norm_q(layer.q(x)).reshape(shape).permute(1, 0, 4, 2, 3, 5)
            k = layer.norm_k(layer.k(x)).reshape(shape).permute(1, 0, 4, 2, 3, 5)
            v = layer.v(x).reshape(shape).permute(1, 0, 4, 2, 3, 5)
            k_attn, v_attn, (_, _, times) = adapter.assemble_history(
                layer_idx, k, v, current_start // config.tokens_per_frame, apply_rope=True,
            )
            q_attn = adapter.rotate_query(q, times)
            output = F.scaled_dot_product_attention(q_attn, k_attn, v_attn)
            if updating_cache and capture:
                layer_kv.append((k, v))
            return layer.o(output.transpose(1, 2).flatten(2))

        return forward

    original_init = pipeline._initialize_kv_cache
    original_forwards = [layer.forward for layer in layers]
    pre_hook = pipeline.generator.register_forward_pre_hook(before_generator, with_kwargs=True)
    post_hook = pipeline.generator.register_forward_hook(after_generator)
    try:
        pipeline.kv_cache_clean = None
        pipeline._initialize_kv_cache = MethodType(initialize_kv_cache, pipeline)
        for idx, (layer, original) in enumerate(zip(layers, original_forwards)):
            layer.forward = attention_forward(idx, original)
        yield adapter
    finally:
        pre_hook.remove()
        post_hook.remove()
        pipeline._initialize_kv_cache = original_init
        pipeline.kv_cache_clean = start_with_cache
        pipeline.crossattn_cache = start_with_crossattn
        for layer, original in zip(layers, original_forwards):
            layer.forward = original
