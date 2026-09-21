"""Sparse token bias path, no-op, and session isolation tests."""

from __future__ import annotations

import unittest

from asr.contextual.catalog import HotwordCatalog
from asr.contextual.token_bias import SparseTokenBias, TransformersTokenTrieLogitsProcessor
from asr.contextual.injection import CandidateInjectionSnapshot, InjectionCandidate
from asr.contextual.types import HotwordEntry
from tests.fakes import CharTokenizer


class TokenBiasTests(unittest.TestCase):
    def test_multi_path_sparse_children(self) -> None:
        tokenizer = CharTokenizer()
        catalog = HotwordCatalog([HotwordEntry(id="alex", text="Alex", aliases=("ALEX",), weight=1.5)])
        bias = SparseTokenBias(catalog, tokenizer, base_bonus=2.0, max_bonus=4.0)
        root = bias.biases([], {"alex": 0.8})
        self.assertIn(ord("A"), root)
        self.assertIn(ord(" "), root)
        after_a = bias.biases([ord("A")], {"alex": 0.8})
        self.assertTrue({ord("l"), ord("L")} <= set(after_a))
        self.assertAlmostEqual(after_a[ord("l")], 2.4)

    def test_disabled_is_exact_noop_and_processors_are_isolated(self) -> None:
        tokenizer = CharTokenizer()
        catalog = HotwordCatalog([HotwordEntry(id="x", text="xy")])
        bias = SparseTokenBias(catalog, tokenizer)
        self.assertEqual(bias.biases([], {}), {})
        first = bias.processor({"x": 1.0})
        second = bias.processor({"x": 0.0})
        logits1 = [0.0] * 256
        logits2 = [0.0] * 256
        first([], logits1)
        second([], logits2)
        self.assertGreater(logits1[ord("x")], 0)
        self.assertEqual(logits2[ord("x")], 0)

    def test_snapshot_local_trie_seed_alias_and_midstream_start(self) -> None:
        tokenizer = CharTokenizer()
        catalog = HotwordCatalog([
            HotwordEntry(id="alpha", text="alpha", aliases=("ALPHA",)),
            HotwordEntry(id="beta", text="beta"),
        ])
        bias = SparseTokenBias(catalog, tokenizer)
        candidate = InjectionCandidate("alpha", "alpha", "ALPHA", 1, 1.0, 0.8, 4,
                                       0, 2000, 6000, learned_gate=0.5)
        snapshot = CandidateInjectionSnapshot(1, 2000, "c", "i", "q", "p",
                                              (candidate,), (True,), (True,))
        processor = bias.processor(candidate_snapshot=snapshot, seed_token_ids=[ord("z"), ord("a")])
        self.assertIn(ord("l"), processor.bonuses([]))
        self.assertAlmostEqual(processor.bonuses([])[ord("l")], 0.8)
        self.assertEqual(processor.selected_token_trace([ord("l"), ord("p")])[0]["token_id"], ord("l"))
        # Aho--Corasick restarts after unrelated generated tokens.
        self.assertIn(ord("l"), processor.bonuses([ord("!"), ord("a")]))
        self.assertNotIn(ord("b"), processor.bonuses([]))

    def test_empty_snapshot_and_closed_gate_are_exact_noops(self) -> None:
        tokenizer = CharTokenizer()
        catalog = HotwordCatalog([HotwordEntry(id="x", text="xy")])
        bias = SparseTokenBias(catalog, tokenizer)
        empty = CandidateInjectionSnapshot(0, 0, "", "", "", "")
        self.assertFalse(bias.processor(candidate_snapshot=empty).enabled)
        self.assertEqual(bias.processor({"x": 1.0}, gate_by_id={"x": 0.0}).bonuses([]), {})

    def test_next_token_can_restart_while_inside_another_prefix(self) -> None:
        tokenizer = CharTokenizer()
        catalog = HotwordCatalog([
            HotwordEntry(id="xy", text="xy"),
            HotwordEntry(id="za", text="za"),
        ])
        bias = SparseTokenBias(catalog, tokenizer)
        next_tokens = bias.biases([ord("x")], {"xy": 1.0, "za": 1.0})
        self.assertIn(ord("y"), next_tokens)
        self.assertIn(ord("z"), next_tokens)

    def test_transformers_processor_ignores_prompt_tokens(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is optional")
        tokenizer = CharTokenizer()
        catalog = HotwordCatalog([HotwordEntry(id="x", text="xy")])
        request = SparseTokenBias(catalog, tokenizer).processor({"x": 1.0})
        processor = TransformersTokenTrieLogitsProcessor(request, prompt_lengths=2)
        # The prompt ends in x, but generated transcript is empty: only a new
        # root path may start and prompt x must not activate the y continuation.
        scores = torch.zeros((1, 256))
        result = processor(torch.tensor([[9, ord("x")]]), scores)
        self.assertIs(result, scores)
        self.assertGreater(float(scores[0, ord("x")]), 0)
        self.assertEqual(float(scores[0, ord("y")]), 0)
        # A generated x is transcript state and therefore enables y.
        next_scores = torch.zeros((1, 256))
        processor(torch.tensor([[9, ord("x"), ord("x")]]), next_scores)
        self.assertGreater(float(next_scores[0, ord("y")]), 0)

    def test_transformers_k0_returns_same_scores_object(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is optional")
        tokenizer = CharTokenizer()
        catalog = HotwordCatalog([HotwordEntry(id="x", text="xy")])
        request = SparseTokenBias(catalog, tokenizer).processor({})
        processor = TransformersTokenTrieLogitsProcessor(request, prompt_lengths=1)
        scores = torch.randn((1, 256))
        before = scores.clone()
        result = processor(torch.tensor([[7]]), scores)
        self.assertIs(result, scores)
        self.assertTrue(torch.equal(scores, before))


if __name__ == "__main__":
    unittest.main()
