"""Dependency-light vLLM adapter registration and request payload tests."""

from __future__ import annotations

import unittest

from asr.backends.qwen3 import QwenVLLMBackend
from asr.backends.vllm_token_bias import _RequestTokenBias


class VLLMTokenBiasContractTests(unittest.TestCase):
    def test_vllm_014_fqcn_uses_colon(self) -> None:
        self.assertEqual(
            QwenVLLMBackend.TOKEN_BIAS_ADAPTER,
            "asr.backends.vllm_token_bias:ContextualTokenBiasLogitsProcessor",
        )

    def test_serialized_seed_and_path_are_request_local(self) -> None:
        request = _RequestTokenBias({
            "paths": [{"token_ids": [10, 11], "candidate_id": "x"}],
            "bonus_by_id": {"x": 2.5}, "seed_token_ids": [10],
            "max_hotword_tokens": 2,
        })
        logits = [0.0] * 32
        request([], logits)
        self.assertEqual(logits[11], 2.5)

    def test_failure_link_continuation_can_restart_another_path(self) -> None:
        request = _RequestTokenBias({
            "paths": [
                {"token_ids": [10, 11], "candidate_id": "x"},
                {"token_ids": [20, 21], "candidate_id": "y"},
            ],
            "bonus_by_id": {"x": 2.0, "y": 3.0},
            "max_hotword_tokens": 2,
        })
        logits = [0.0] * 32
        request([10], logits)
        self.assertEqual(logits[11], 2.0)
        self.assertEqual(logits[20], 3.0)


if __name__ == "__main__":
    unittest.main()
