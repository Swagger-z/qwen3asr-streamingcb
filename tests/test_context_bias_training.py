"""Candidate curriculum tests."""

from __future__ import annotations

import unittest

from asr.contextual.training import curriculum_bucket, apply_teacher_forced_trie_bias, contextual_sidecar_loss
try:
    import torch
except ImportError:
    torch = None


class ContextBiasTrainingTests(unittest.TestCase):
    def test_curriculum_is_deterministic_and_final_is_frozen(self) -> None:
        self.assertEqual(curriculum_bucket("u1", 3, "warmup"), curriculum_bucket("u1", 3, "warmup"))
        self.assertEqual(curriculum_bucket("u1", 99, "frozen_trace"), "frozen_top50")
        with self.assertRaises(ValueError):
            curriculum_bucket("u1", 0, "online-changing-retriever")


@unittest.skipIf(torch is None, "PyTorch is optional")
class GatedTrieLossTests(unittest.TestCase):
    def test_max_not_sum_and_exact_empty_noop(self):
        logits = torch.zeros(1, 3, 8)
        gates = torch.tensor([[.8, .5]], requires_grad=True)
        edges = torch.tensor([[0, 0, 0, 2], [0, 0, 1, 2], [0, 1, 1, 3]])
        biased = apply_teacher_forced_trie_bias(logits, gates, edges, torch.tensor([1., 1., 10.]))
        self.assertAlmostEqual(biased[0, 0, 2].item(), 1.6, places=5)
        self.assertEqual(biased[0, 1, 3].item(), 4)
        self.assertTrue(torch.equal(logits, torch.zeros_like(logits)))
        self.assertIs(apply_teacher_forced_trie_bias(logits, gates, torch.empty(0, 4, dtype=torch.long),
                                                   torch.empty(0)), logits)
        zero = apply_teacher_forced_trie_bias(logits, torch.zeros_like(gates), edges, torch.ones(3))
        self.assertTrue(torch.equal(zero, logits))
        with self.assertRaises(ValueError):
            apply_teacher_forced_trie_bias(logits, gates, torch.tensor([[0, 3, 0, 2]]), torch.ones(1))

    def test_asr_ce_trains_attention_without_auxiliary_loss(self):
        from asr.contextual.cross_attention import ContextBiasCrossAttention
        module = ContextBiasCrossAttention(dropout=0.)
        output = module(torch.randn(1, 5, 1024), torch.randn(1, 2, 512), torch.randn(1, 2, 3))
        baseline = torch.zeros(1, 2, 8)
        biased = apply_teacher_forced_trie_bias(baseline, output.candidate_gates,
                    torch.tensor([[0, 0, 0, 3]]), torch.ones(1))
        ce = torch.nn.functional.cross_entropy(biased[:, 0], torch.tensor([3]))
        total, metrics = contextual_sidecar_loss(
            ce, output.candidate_gates, torch.tensor([[1., 0.]]),
            torch.ones(1, 2, dtype=torch.bool), output.no_bias_mass, biased, baseline,
            torch.zeros(1, 2, dtype=torch.bool), auxiliary_weight=0, kl_weight=0)
        self.assertGreater(metrics["asr_ce"].item(), 0)
        total.backward()
        self.assertGreater(module.attention.out_proj.weight.grad.abs().sum().item(), 0)

    def test_non_hotword_kl_is_nonzero_with_bias(self):
        baseline = torch.zeros(1, 2, 8)
        gates = torch.tensor([[.5]], requires_grad=True)
        biased = apply_teacher_forced_trie_bias(baseline, gates, torch.tensor([[0, 0, 0, 3]]), torch.ones(1))
        _, metrics = contextual_sidecar_loss(biased.sum() * 0, gates, torch.zeros_like(gates),
                     torch.ones_like(gates, dtype=torch.bool), torch.tensor([.5]), biased, baseline,
                     torch.ones(1, 2, dtype=torch.bool))
        self.assertGreater(metrics["safety_kl"].item(), 0)


if __name__ == "__main__":
    unittest.main()
