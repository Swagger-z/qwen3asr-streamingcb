"""Optional PyTorch shape, mask, no-bias, and zero-init parity tests."""

from __future__ import annotations

import unittest

try:
    import torch
except ImportError:
    torch = None

from asr.contextual.cross_attention import ContextBiasCrossAttention
from asr.contextual.transformers_fusion import Qwen3ASRContextBiasForConditionalGeneration


@unittest.skipIf(torch is None, "PyTorch is optional")
class ContextBiasAttentionTests(unittest.TestCase):
    def test_shapes_mask_and_zero_init_parity(self) -> None:
        module = ContextBiasCrossAttention(dropout=0.0).eval()
        speech = torch.randn(2, 7, 1024)
        hotwords = torch.randn(2, 3, 512)
        features = torch.randn(2, 3, 3)
        mask = torch.tensor([[True, True, False], [False, False, False]])
        output = module(speech, hotwords, features, mask, fuse=True)
        self.assertEqual(tuple(output.candidate_gates.shape), (2, 3))
        self.assertEqual(tuple(output.frame_gate.shape), (2, 7, 1))
        self.assertTrue(torch.equal(output.biased_speech, speech))
        self.assertTrue(torch.equal(output.candidate_gates[:, 2] * ~mask[:, 2], torch.zeros(2)))
        self.assertTrue(torch.isfinite(output.no_bias_mass).all())

    def test_empty_candidates_is_exact_bypass(self) -> None:
        module = ContextBiasCrossAttention(dropout=0.0).eval()
        speech = torch.randn(1, 2, 1024)
        output = module(speech, torch.empty(1, 0, 512), torch.empty(1, 0, 3), fuse=True)
        self.assertIs(output.biased_speech, speech)
        self.assertEqual(tuple(output.candidate_gates.shape), (1, 0))
        self.assertEqual(output.no_bias_mass.item(), 1.0)

    def test_gate_loss_reaches_attention_value_and_output_projections(self):
        module = ContextBiasCrossAttention(dropout=0.0)
        output = module(torch.randn(1, 5, 1024), torch.randn(1, 3, 512), torch.randn(1, 3, 3))
        (output.candidate_gates.sum() - output.no_bias_mass.sum()).backward()
        self.assertGreater(module.attention.in_proj_weight.grad[512:].abs().sum().item(), 0)
        self.assertGreater(module.attention.out_proj.weight.grad.abs().sum().item(), 0)
        self.assertGreater(module.gate_query.weight.grad.abs().sum().item(), 0)

    def test_no_bias_slot_stays_zero_after_nonzero_output_weights(self):
        module = ContextBiasCrossAttention(dropout=.1).train()
        with torch.no_grad():
            module.output.weight.fill_(.1)
        speech = torch.randn(2, 5, 1024)
        output = module(speech, torch.randn(2, 3, 512), torch.randn(2, 3, 3),
                        torch.zeros(2, 3, dtype=torch.bool), fuse=True)
        self.assertTrue(torch.equal(output.biased_speech, speech))
        self.assertTrue(torch.equal(output.candidate_gates, torch.zeros(2, 3)))
        self.assertTrue(torch.equal(output.no_bias_mass, torch.ones(2)))
        self.assertTrue(torch.equal(output.attention_entropy, torch.zeros(2)))

    def test_transformers_wrapper_freezes_qwen_and_preserves_old_frames(self) -> None:
        class FakeQwen(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.audio_tower = torch.nn.Identity()
                self.embedding = torch.nn.Embedding(4, 1024)

            def get_input_embeddings(self):
                return self.embedding

            def forward(self, speech):
                return self.audio_tower(speech)

        qwen = FakeQwen()
        sidecar = ContextBiasCrossAttention(dropout=0.0)
        wrapper = Qwen3ASRContextBiasForConditionalGeneration(qwen, sidecar)
        self.assertFalse(any(parameter.requires_grad for parameter in qwen.parameters()))
        speech = torch.randn(1, 5, 1024)
        hotwords = torch.randn(1, 2, 512)
        features = torch.randn(1, 2, 3)
        mask = torch.ones(1, 2, dtype=torch.bool)
        baseline = qwen(speech)
        with self.assertRaises(ValueError):
            wrapper(speech, context_embeddings=hotwords, context_features=features, context_mask=mask)
        initial = wrapper(speech, context_embeddings=hotwords, context_features=features,
                          context_mask=mask, recent_frame_count=2)
        self.assertTrue(torch.equal(initial, baseline))
        with torch.no_grad():
            sidecar.output.weight.fill_(0.01)
        changed = wrapper(speech, context_embeddings=hotwords, context_features=features,
                          context_mask=mask, recent_frame_count=2)
        self.assertTrue(torch.equal(changed[:, :3], baseline[:, :3]))


if __name__ == "__main__":
    unittest.main()
