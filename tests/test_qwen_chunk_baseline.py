"""Dependency-free tests for the no-hotword Qwen chunk sweep."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.decode_streaming import decode_utterance
from scripts.eval import evaluate_baseline_records


class _State:
    def __init__(self, chunk_samples: int) -> None:
        self.chunk_samples = chunk_samples
        self.buffer = np.zeros((0,), dtype=np.float32)
        self.chunk_id = 0
        self.text = ""
        self.language = "Chinese"


class _FakeASR:
    def init_streaming_state(self, **kwargs):
        self.init_kwargs = kwargs
        return _State(round(16_000 * kwargs["chunk_size_sec"]))

    def streaming_transcribe(self, pcm, state):
        state.buffer = np.concatenate((state.buffer, np.asarray(pcm, dtype=np.float32)))
        while len(state.buffer) >= state.chunk_samples:
            state.buffer = state.buffer[state.chunk_samples :]
            state.chunk_id += 1
            state.text += "字"
        return state

    def finish_streaming_transcribe(self, state):
        if len(state.buffer):
            state.buffer = np.zeros((0,), dtype=np.float32)
            state.chunk_id += 1
            state.text += "尾"
        return state


class QwenChunkBaselineTests(unittest.TestCase):
    def test_decode_uses_empty_context_and_flushes_tail(self) -> None:
        model = _FakeASR()
        result = decode_utterance(
            model,
            np.zeros(20_000, dtype=np.float32),
            chunk_ms=560,
            language="Chinese",
            unfixed_chunk_num=2,
            unfixed_token_num=5,
        )
        self.assertEqual(model.init_kwargs["context"], "")
        self.assertEqual(model.init_kwargs["chunk_size_sec"], 0.56)
        self.assertEqual(result["hypothesis"], "字字尾")
        self.assertEqual(
            [item["kind"] for item in result["partials"]], ["chunk", "chunk", "tail"]
        )

    def test_evaluator_uses_corpus_level_error_counts(self) -> None:
        metrics = evaluate_baseline_records(
            [
                {
                    "reference": "甲乙", "hypothesis": "甲", "chunk_ms": 560,
                    "duration_sec": 1, "elapsed_sec": 0.5, "rtf": 0.5,
                    "chunk_processing_ms": [10], "revision_chars_per_minute": 0,
                },
                {
                    "reference": "丙", "hypothesis": "丁", "chunk_ms": 560,
                    "duration_sec": 1, "elapsed_sec": 0.5, "rtf": 0.5,
                    "chunk_processing_ms": [20], "revision_chars_per_minute": 1,
                },
            ]
        )
        self.assertAlmostEqual(metrics["cer"], 2 / 3)
        self.assertEqual(metrics["chunk_processing_ms_p50"], 15)
        self.assertEqual(metrics["rtf"], 0.5)


if __name__ == "__main__":
    unittest.main()
