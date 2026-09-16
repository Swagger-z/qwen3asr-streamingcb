"""Prompt policy contract tests that do not require Qwen."""

from __future__ import annotations

import unittest

from types import SimpleNamespace
from scripts.run_prompt_injection_experiment import StickyPromptState, render_prompt, decode_trial, validate_inputs
from asr.eval.prompt_experiment import PromptSchedule, BoundedTranscriptState


class CharTokenizer:
    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, tokens, **kwargs):
        return "".join(map(chr, tokens))


def trace():
    return [{"utt_id": "u", "audio_cutoff_ms": stamp, "candidates": candidates}
            for stamp, candidates in [
                (2000, [{"id": "a", "text": "甲", "rank": 1}]),
                (4000, []), (6000, [])]]


class FakeBackend:
    tokenizer = CharTokenizer()

    def decode_accumulated(self, audio, context, prefix):
        text = prefix + ("甲" if context else "乙")
        return SimpleNamespace(raw_text=text, text=text, prompt_token_count=123,
                               generated_token_ids=(ord(text[-1]),), finish_reason="stop")


class PromptExperimentTests(unittest.TestCase):
    def test_fixed_template_is_ranked_and_bounded(self) -> None:
        prompt = render_prompt([
            {"id": "b", "text": "乙", "rank": 2},
            {"id": "a", "text": "甲", "rank": 1},
        ], 1)
        self.assertEqual(prompt, "Hotwords: 甲")
        self.assertEqual(render_prompt([], 50), "")

    def test_sticky_ttl_uses_audio_time(self) -> None:
        state = StickyPromptState(ttl_ms=4000)
        self.assertEqual(len(state.update([{"id": "a", "text": "甲", "rank": 1}], 2000)), 1)
        self.assertEqual(len(state.update([], 4000)), 1)
        self.assertEqual(state.update([], 6000), ())

    def test_static_never_reads_future_and_freezes_empty_first_refresh(self):
        state = PromptSchedule(trace(), "session-static")
        self.assertEqual(state.at(500), ())
        self.assertEqual(state.at(1999.99), ())
        self.assertEqual(state.at(2000)[0]["id"], "a")
        self.assertEqual(state.at(6000)[0]["id"], "a")
        empty_first = [{"audio_cutoff_ms": 0, "candidates": []}] + trace()
        self.assertEqual(PromptSchedule(empty_first, "session-static").at(6000), ())

    def test_sticky_identical_at_refresh_boundaries_for_both_chunk_sizes(self):
        fine, coarse = PromptSchedule(trace(), "sticky-dynamic"), PromptSchedule(trace(), "sticky-dynamic")
        for stamp in range(500, 6500, 500):
            selected = fine.at(stamp)
            if stamp % 2000 == 0:
                self.assertEqual(selected, coarse.at(stamp))
        self.assertEqual(fine.at(6000), ())
        # Skipping ASR decodes must still consume intermediate refreshes.
        self.assertEqual(PromptSchedule(trace(), "sticky-dynamic").at(6000), ())

    def test_bad_trace_fails_before_decode(self):
        for rows in ([], trace() + trace(), [{"audio_cutoff_ms": -1, "candidates": []}]):
            with self.assertRaises(ValueError):
                PromptSchedule(rows, "raw-dynamic")
        with self.assertRaises(ValueError):
            render_prompt([], -1)
        with self.assertRaises(ValueError):
            render_prompt([{"id": "a", "text": "A", "rank": 1}] * 2, 5)
        record = {"key": "u", "source": "x.wav", "target": "甲", "hotwords": ["甲"]}
        with self.assertRaises(ValueError):
            validate_inputs([record], [])
        with self.assertRaises(ValueError):
            validate_inputs([record, record], trace())

    def test_decode_metrics_and_k_zero_policy_parity(self):
        runs = [decode_trial(FakeBackend(), [0] * 96000, trace(), k=0, chunk_ms=500, policy=p)
                for p in ("raw-dynamic", "sticky-dynamic", "session-static")]
        self.assertEqual(len({r["hypothesis"] for r in runs}), 1)
        self.assertEqual(len({str([e["transcript_token_ids"] for e in r["events"]]) for r in runs}), 1)
        for run in runs:
            self.assertEqual(run["prompt_tokens_p50"], 123)
            self.assertTrue(all(e["context_tokens"] == 0 for e in run["events"]))
            self.assertEqual(run["revision_rate"], run["revision_tokens"] * 10)
            self.assertLessEqual(run["max_rollback_tokens"], 32)

    def test_commit_rewrite_and_invalid_bound_fail_closed(self):
        state = BoundedTranscriptState(CharTokenizer(), unfixed_chunks=0)
        state.accept("a" * 50)
        prefix, rollback = state.prefix()
        self.assertEqual(rollback, 5)
        self.assertEqual(prefix, "a" * 45)
        with self.assertRaises(RuntimeError):
            state.accept("b" + prefix)
        with self.assertRaises(ValueError):
            BoundedTranscriptState(CharTokenizer(), max_rollback_tokens=33)
        warmup = BoundedTranscriptState(CharTokenizer())
        warmup.accept("a" * 50)
        self.assertEqual(warmup.prefix()[1], 32)

    def test_unicode_boundary_and_session_isolation(self):
        class ByteTokenizer:
            def encode(self, text, **kwargs):
                return list(text.encode("utf-8"))
            def decode(self, tokens, **kwargs):
                return bytes(tokens).decode("utf-8", errors="replace")
        state = BoundedTranscriptState(ByteTokenizer(), rollback_tokens=1, unfixed_chunks=0)
        state.accept("你好")
        self.assertEqual(state.prefix(), ("你", 3))
        state.accept("你们")
        self.assertEqual(state.committed, "你")
        self.assertEqual(BoundedTranscriptState(ByteTokenizer()).committed, "")

    def test_missing_diagnostics_or_truncation_rejected(self):
        class BrokenBackend(FakeBackend):
            def decode_accumulated(self, *args):
                output = super().decode_accumulated(*args)
                output.finish_reason = "length"
                return output
        with self.assertRaises(RuntimeError):
            decode_trial(BrokenBackend(), [0] * 8000, trace(), k=5, chunk_ms=500, policy="raw-dynamic")
        result = decode_trial(BrokenBackend(), [0] * 8000, trace(), k=5, chunk_ms=500,
                              policy="raw-dynamic", allow_length_truncation=True)
        self.assertTrue(result["length_terminated"])
        self.assertGreater(result["length_terminated_events"], 0)


if __name__ == "__main__":
    unittest.main()
