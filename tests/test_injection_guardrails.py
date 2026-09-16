"""Fail-closed paired decision regressions."""

import copy
import math
import unittest

from scripts.evaluate_injection_guardrails import evaluate_guardrails, paired_ratio_ci


def record():
    pairing = {k: "a" * 64 for k in ("manifest_sha256", "retrieval_trace_sha256",
               "trace_metadata_sha256", "model_sha256", "code_sha256")}
    pairing.update(commit_policy="bounded_text_prefix_v1", rollback_tokens=5, max_rollback_tokens=32,
                   unfixed_chunks=2, seed=42, language="Chinese", max_new_tokens=256,
                   max_model_len=8192, gpu_memory_utilization=.25, versions={"qwen-asr": "0.0.6"},
                   enable_prefix_caching=False, mm_processor_cache_gb=0)
    return {"utt_id": "u", "reference": "北京北风", "hypothesis": "北京北风", "hotwords": ["北京"], "audio_sha256": "b" * 64,
            "duration_sec": 60, "elapsed_sec": 30, "rtf": .5,
            "revision_tokens": 1, "revision_rate": 1,
            "revision_rate_unit": "canonical_transcript_tokens_per_audio_minute",
            "committed_prefix_rewrites": 0, "max_rollback_tokens": 5,
            "chunk_ms": 500, "candidate_source": "retrieved", "pairing": pairing}


class InjectionGuardrailTests(unittest.TestCase):
    def test_identical_run_only_passes_explicit_safety_screen(self):
        data = {"u": record()}
        self.assertTrue(evaluate_guardrails(data, data, safety_only=True)["go"])
        self.assertFalse(evaluate_guardrails(data, data)["go"])

    def test_missing_metrics_fail_closed(self):
        for key in ("revision_rate", "committed_prefix_rewrites", "max_rollback_tokens", "pairing"):
            trial = record()
            del trial[key]
            with self.assertRaises(ValueError):
                evaluate_guardrails({"u": record()}, {"u": trial}, safety_only=True)

    def test_revision_1000x_no_longer_passes(self):
        trial = record()
        trial.update(revision_tokens=1000, revision_rate=1000)
        result = evaluate_guardrails({"u": record()}, {"u": trial}, safety_only=True)
        self.assertFalse(result["go"])
        self.assertEqual(result["revision_increase"], 999)

    def test_rewrite_rollback_and_zero_baseline_revision(self):
        for patch in ({"committed_prefix_rewrites": 1}, {"max_rollback_tokens": 33}):
            trial = record()
            trial.update(patch)
            self.assertFalse(evaluate_guardrails({"u": record()}, {"u": trial}, safety_only=True)["go"])
        base = record()
        base.update(revision_tokens=0, revision_rate=0)
        self.assertFalse(evaluate_guardrails({"u": base}, {"u": record()}, safety_only=True)["go"])

    def test_mismatch_nan_and_inconsistent_metrics_rejected(self):
        base = {"u": record()}
        with self.assertRaises(ValueError):
            evaluate_guardrails({**base, "missing": record()}, base)
        for patch in ({"reference": "different"}, {"chunk_ms": 2000}, {"rtf": math.nan},
                      {"revision_rate": 123}, {"rtf": .2}, {"audio_sha256": "c" * 64}):
            trial = record()
            trial.update(patch)
            with self.assertRaises(ValueError):
                evaluate_guardrails(base, {"u": trial})
        trial = copy.deepcopy(record())
        trial["pairing"]["seed"] = 0
        with self.assertRaises(ValueError):
            evaluate_guardrails(base, {"u": trial})

    def test_bootstrap_uses_corpus_ratios_not_mean_utterance_rates(self):
        estimate, ci = paired_ratio_ci([(0, 1, 1), (0, 0, 99)])
        self.assertEqual(estimate, .01)  # Not .5.
        self.assertIsNotNone(ci)
        self.assertEqual(paired_ratio_ci([(0, 0, 0)]), (0., None))

    def test_significant_bwer_benefit_and_safe_uwer(self):
        base = record()
        base["hypothesis"] = "南京北风"
        self.assertTrue(evaluate_guardrails({"u": base}, {"u": record()})["go"])


if __name__ == "__main__":
    unittest.main()
