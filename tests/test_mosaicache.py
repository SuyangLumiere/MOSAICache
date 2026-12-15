"""Unit tests for MOSAICache (pure-Python + optional PyTorch checks)."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mosaicache import (
    MOSAICacheConfig,
    MOSAICachePolicy,
    PRESETS,
    compact_temporal_reindex,
    compute_second_order_innovation,
    haar_descriptor,
)
from scripts.verify_math_properties import (
    verify_adapter_torch,
    verify_budget_and_gaps,
    verify_haar_pythagorean_python,
    verify_rope_and_haar_torch,
    verify_rope_identity_python,
)


class TestMOSAICachePurePython(unittest.TestCase):
    def test_config_validation_and_presets(self) -> None:
        for name, factory in PRESETS.items():
            cfg = factory()
            self.assertEqual(cfg.tokens_per_frame, 1560, msg=name)
            self.assertEqual(cfg.pooled_tokens_per_frame, 390, msg=name)
            self.assertEqual(cfg.d_min, 1, msg=name)
            self.assertEqual(cfg.d_max, 5, msg=name)

        with self.assertRaises(ValueError):
            MOSAICacheConfig(latent_height=31)
        with self.assertRaises(ValueError):
            MOSAICacheConfig(memory_fe=20, recent_fe=3, attention_cap_fe=21)
        with self.assertRaises(ValueError):
            MOSAICacheConfig(slot_period=2, slot_radius=1)

    def test_second_order_innovation(self) -> None:
        self.assertEqual(compute_second_order_innovation([1.0, 2.0], None, None), 0.0)
        self.assertEqual(compute_second_order_innovation([2.0, 4.0], [1.0, 2.0], None), 0.0)
        # Constant-velocity trajectory has zero second-order innovation
        self.assertAlmostEqual(
            compute_second_order_innovation([3.0, 6.0], [2.0, 4.0], [1.0, 2.0]),
            0.0,
            places=12,
        )
        # Unit jump along axis 0 has innovation 1.0
        self.assertAlmostEqual(
            compute_second_order_innovation([4.0, 6.0], [2.0, 4.0], [1.0, 2.0]),
            1.0,
            places=12,
        )

    def test_compact_temporal_reindex(self) -> None:
        mem, rec, cur = compact_temporal_reindex(4, 3, 6)
        self.assertEqual(mem, [0, 1, 2, 3])
        self.assertEqual(rec, [4, 5, 6])
        self.assertEqual(cur, [7, 8, 9, 10, 11, 12])

    def test_haar_and_rope_identities_python(self) -> None:
        self.assertLess(verify_haar_pythagorean_python(seed=17), 1e-10)
        self.assertLess(verify_rope_identity_python(seed=17), 1e-12)

    def test_budget_and_slot_gaps_all_presets(self) -> None:
        verify_budget_and_gaps(num_chunks=80, seed=17)

    def test_chunk_zero_anchor_preserved(self) -> None:
        cfg = MOSAICacheConfig.canonical_m12_r3()
        policy = MOSAICachePolicy(cfg, video_seed=17)
        for t in range(10):
            score = 100.0 if t == 1 else 0.1
            policy.update(t, None, None, [float(t)] * 13, innovation_a=score)
        self.assertIn(0, policy.memory_slots)
        self.assertEqual(policy.memory_slots[0].chunk_idx, 0)
        self.assertEqual(policy.memory_slots[0].fidelity, "Native")


@unittest.skipIf(haar_descriptor.torch is None, "PyTorch is not installed")
class TestMOSAICacheTorch(unittest.TestCase):
    def test_haar_and_rope_torch(self) -> None:
        haar_err, rope_err = verify_rope_and_haar_torch(seed=17)
        self.assertLess(haar_err, 1e-9)
        self.assertLess(rope_err, 1e-12)

    def test_mixed_resolution_adapter_torch(self) -> None:
        verify_adapter_torch(seed=17)


if __name__ == "__main__":
    unittest.main()
