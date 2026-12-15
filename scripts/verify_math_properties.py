#!/usr/bin/env python3
"""Verify Haar energy, RoPE pooling, and cache budgets."""

import argparse
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mosaicache import haar_descriptor
from mosaicache.config import PRESETS
from mosaicache.cache_policy import MOSAICachePolicy


def _rot2d(vec, theta):
    out = []
    for i in range(0, len(vec), 2):
        c, s = math.cos(theta[i // 2]), math.sin(theta[i // 2])
        out.append(vec[i] * c - vec[i + 1] * s)
        out.append(vec[i] * s + vec[i + 1] * c)
    return out


def verify_haar_pythagorean_python(seed: int = 17) -> float:
    rng = random.Random(seed)
    h, w, d = 8, 8, 6
    x = [[[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(w)] for _ in range(h)]
    total_energy = sum(v * v for row in x for pix in row for v in pix)
    ll_e = lh_e = hl_e = hh_e = 0.0
    for i in range(0, h, 2):
        for j in range(0, w, 2):
            for c in range(d):
                a, b = x[i][j][c], x[i][j + 1][c]
                cc, dd = x[i + 1][j][c], x[i + 1][j + 1][c]
                ll = 0.5 * (a + b + cc + dd)
                lh = 0.5 * (a - b + cc - dd)
                hl = 0.5 * (a + b - cc - dd)
                hh = 0.5 * (a - b - cc + dd)
                ll_e += ll * ll
                lh_e += lh * lh
                hl_e += hl * hl
                hh_e += hh * hh
    err = abs(total_energy - (ll_e + lh_e + hl_e + hh_e))
    assert err < 1e-10, f"Haar energy mismatch: {err}"
    return err


def verify_rope_identity_python(seed: int = 17) -> float:
    rng = random.Random(seed)
    d = 16
    q_rot = [rng.gauss(0.0, 1.0) for _ in range(d)]
    thetas = [[rng.uniform(-math.pi, math.pi) for _ in range(d // 2)] for _ in range(4)]
    ks = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(4)]
    theta_p0 = thetas[0]

    rot_ks = [_rot2d(k, th) for k, th in zip(ks, thetas)]
    mean_logit = 0.25 * sum(sum(qi * ki for qi, ki in zip(q_rot, rk)) for rk in rot_ks)

    avg_rot_k = [0.25 * sum(rk[i] for rk in rot_ks) for i in range(d)]
    neg_theta_p0 = [-t for t in theta_p0]
    k_pool = _rot2d(avg_rot_k, neg_theta_p0)

    readout_k = _rot2d(k_pool, theta_p0)
    pooled_logit = sum(qi * ki for qi, ki in zip(q_rot, readout_k))

    err = abs(mean_logit - pooled_logit)
    assert err < 1e-12, f"RoPE mean-logit identity violated: {err}"
    return err


def verify_rope_and_haar_torch(seed: int = 17):
    import torch
    from mosaicache.haar_descriptor import compute_haar_subbands
    from mosaicache.rope_pooling import build_spatial_rope_tables, phase_aligned_pool_2x2, _apply_2d_rope

    torch.manual_seed(seed)
    v = torch.randn(3, 30, 52, 16, dtype=torch.float64)
    bands = compute_haar_subbands(v)
    lhs = v.pow(2).sum().item()
    rhs = sum(b.pow(2).sum().item() for b in bands.values())
    haar_err = abs(lhs - rhs)
    assert haar_err < 1e-9, f"Haar energy mismatch: {haar_err}"

    h, w, d_spat = 8, 8, 32
    cos, sin = build_spatial_rope_tables(h, w, d_spat, dtype=torch.float64)
    k = torch.randn(1, 2, h, w, d_spat, dtype=torch.float64)
    v_f = torch.randn(1, 2, h, w, d_spat, dtype=torch.float64)
    q_rot = torch.randn(1, 2, 1, 1, d_spat, dtype=torch.float64)

    k_pool, _ = phase_aligned_pool_2x2(k, v_f, cos, sin, time_dim=0)
    k_pool_rot = _apply_2d_rope(k_pool, cos[0::2, 0::2, :], sin[0::2, 0::2, :], inverse=False)
    pooled_logits = (q_rot * k_pool_rot).sum(dim=-1)

    k_nat_rot = _apply_2d_rope(k, cos, sin, inverse=False)
    nat_logits = (q_rot * k_nat_rot).sum(dim=-1)
    mean_nat_logits = 0.25 * (
        nat_logits[..., 0::2, 0::2]
        + nat_logits[..., 0::2, 1::2]
        + nat_logits[..., 1::2, 0::2]
        + nat_logits[..., 1::2, 1::2]
    )
    rope_err = (pooled_logits - mean_nat_logits).abs().max().item()
    assert rope_err < 1e-12, f"RoPE mean-logit error: {rope_err}"
    return haar_err, rope_err


def verify_adapter_torch(seed: int) -> None:
    import torch
    from mosaicache import MOSAICacheAdapter, MOSAICacheConfig

    torch.manual_seed(seed)
    cfg = MOSAICacheConfig(latent_height=4, latent_width=4)
    adapter = MOSAICacheAdapter(cfg, num_layers=2)
    shape = (cfg.chunk_frames, 1, 2, 4, 4, 128)
    chunks = []
    for idx in range(4):
        layers = [
            (torch.randn(shape, dtype=torch.float64), torch.randn(shape, dtype=torch.float64))
            for _ in range(2)
        ]
        chunks.append(layers)
        adapter.commit_chunk(idx, layers)

    def reference_rope(frame, time):
        positions = (
            torch.full((4, 4), time, dtype=torch.float64),
            torch.arange(4, dtype=torch.float64)[:, None].expand(4, 4),
            torch.arange(4, dtype=torch.float64)[None, :].expand(4, 4),
        )
        angles = torch.cat([
            pos[..., None] / 10000 ** (torch.arange(pairs, dtype=torch.float64) / pairs)
            for pos, pairs in zip(positions, (22, 21, 21))
        ], dim=-1)
        key = torch.view_as_complex(frame.unflatten(-1, (-1, 2)))
        return torch.view_as_real(key * torch.polar(torch.ones_like(angles), angles)).flatten(-2)

    def average_blocks(frame):
        return frame.unflatten(-3, (2, 2)).unflatten(-2, (2, 2)).mean(dim=(-4, -2))

    current = torch.randn(shape, dtype=torch.float64)
    k, v, coords = adapter.assemble_history(1, current, current, 10, apply_rope=True)
    _, unrotated_v, _ = adapter.assemble_history(1, current, current, 10)
    assert coords == ([0, 1], [2], [3, 4, 5])
    torch.testing.assert_close(v, unrotated_v)
    memory, recent, tokens = adapter.policies[1].assemble_readout(3, 10)
    assert k.shape[2] == v.shape[2] == tokens == 84
    assert recent[0].start_frame == recent[0].end_frame == 9

    native, pooled = memory
    for entry, time, offset in ((native, 0, 0), (pooled, 1, 16)):
        source = chunks[entry.chunk_idx][1][0][entry.source_frame % cfg.chunk_frames]
        expected = reference_rope(source, time)
        if entry.fidelity == "Pooled":
            expected = average_blocks(expected)
        readout = k[:, :, offset:offset + entry.token_cost]
        torch.testing.assert_close(readout, expected.flatten(-3, -2), atol=1e-12, rtol=1e-12)
        assert entry.k.untyped_storage().nbytes() == entry.k.numel() * entry.k.element_size()

    query = adapter.rotate_query(current, coords[-1])
    expected_q = torch.cat([
        reference_rope(frame, time).flatten(-3, -2)
        for frame, time in zip(current, coords[-1])
    ], dim=2)
    torch.testing.assert_close(query, expected_q, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(k[:, :, -query.shape[2]:], query)


def verify_budget_and_gaps(num_chunks: int = 80, seed: int = 17) -> None:
    rng = random.Random(seed)
    for name, preset in PRESETS.items():
        cfg = preset()
        policy = MOSAICachePolicy(cfg, video_seed=seed)
        z_prev = [0.0] * 13
        for t in range(num_chunks):
            burst = 2.0 if t in (14, 29, 46, 63) else 0.05
            z_t = [v + 0.02 + rng.gauss(0.0, burst) for v in z_prev]
            z_prev = z_t
            policy.update(chunk_idx=t, k_chunk=None, v_chunk=None, descriptor_z=z_t)
            _, _, total_tok = policy.assemble_readout(
                current_frames=cfg.chunk_frames,
                current_start_frame=(t + 1) * cfg.chunk_frames,
            )
            assert policy.memory_tokens <= cfg.memory_token_budget
            assert policy.recent_tokens <= cfg.recent_token_budget
            assert total_tok <= cfg.attention_token_cap

        slots = sorted(policy.memory_slots.keys())
        for s_prev, s_curr in zip(slots, slots[1:]):
            r = s_curr - s_prev
            gap = policy.memory_slots[s_curr].chunk_idx - policy.memory_slots[s_prev].chunk_idx
            lo = r * cfg.slot_period - 2 * cfg.slot_radius
            hi = r * cfg.slot_period + 2 * cfg.slot_radius
            assert lo <= gap <= hi, f"[{name}] Gap {gap} outside [{lo}, {hi}] for r={r}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify MOSAICache mathematical invariants.")
    parser.add_argument("--backend", choices=["auto", "torch", "python"], default="auto")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    use_torch = args.backend == "torch" or (
        args.backend == "auto" and haar_descriptor.torch is not None
    )

    if use_torch:
        haar_err, rope_err = verify_rope_and_haar_torch(args.seed)
        verify_adapter_torch(args.seed)
        print("[PASS] Mixed-resolution adapter readout")
        backend_label = "PyTorch (float64)"
    else:
        haar_err = verify_haar_pythagorean_python(args.seed)
        rope_err = verify_rope_identity_python(args.seed)
        backend_label = "Pure-Python reference"

    verify_budget_and_gaps(num_chunks=80, seed=args.seed)

    print(f"[PASS] Backend: {backend_label}")
    print(f"[PASS] Haar Pythagorean energy identity (Eq. 2): max error = {haar_err:.2e}")
    print(f"[PASS] 3D-RoPE mean-logit identity (Eq. 8 / S18): max error = {rope_err:.2e}")
    print("[PASS] Bounded r-slot gaps rp +/- 2*delta (Eq. 6 / S11): verified across M12/R3, M8/R3, M4/R3")
    print("[PASS] Strict M*L, R*L, B*L token invariants (Eq. 1): verified over 80 chunks (60 s)")


if __name__ == "__main__":
    main()
