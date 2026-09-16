"""Opt-in real-audio smoke tests; these do not establish experimental safety."""

import os
import unittest


@unittest.skipUnless(os.environ.get("RUN_PHASE_A_GPU") == "1", "set RUN_PHASE_A_GPU=1 on pinned CUDA")
class PhaseAGPUSmokeTests(unittest.TestCase):
    def test_actual_tokens_k_zero_parity_and_top50(self):
        from asr.audio_io import read_wav_mono_float
        from asr.backends import QwenVLLMBackend
        from scripts.run_prompt_injection_experiment import decode_trial
        audio = read_wav_mono_float(os.environ["QWEN_TEST_WAV"], 16000)[:33600]
        self.assertEqual(len(audio), 33600, "fixture requires at least 2.1 s")
        backend = QwenVLLMBackend.from_pretrained(
            model=os.environ["QWEN_MODEL_PATH"], language="Chinese",
            gpu_memory_utilization=.20, max_model_len=8192, max_new_tokens=128,
            seed=42, enforce_eager=True, enable_prefix_caching=False, mm_processor_cache_gb=0)
        candidates = [{"id": str(i), "text": f"测试词{i}", "rank": i + 1} for i in range(50)]
        trace = [{"audio_cutoff_ms": 2000, "candidates": candidates}]
        for chunk in (500, 2000):
            zero_runs = [decode_trial(backend, audio, trace, k=0, chunk_ms=chunk, policy=policy)
                         for policy in ("raw-dynamic", "sticky-dynamic", "session-static")]
            expected = [x["generated_token_ids"] for x in zero_runs[0]["events"]]
            for run in zero_runs:
                self.assertEqual([x["generated_token_ids"] for x in run["events"]], expected)
                self.assertTrue(all(x["prompt_tokens"] > 0 for x in run["events"]))
                self.assertEqual(run["committed_prefix_rewrites"], 0)
            for policy in ("raw-dynamic", "sticky-dynamic", "session-static"):
                run = decode_trial(backend, audio, trace, k=50, chunk_ms=chunk, policy=policy)
                self.assertEqual(len(run["events"][-1]["candidates"]), 50)
                self.assertGreater(run["events"][-1]["context_tokens"], 0)
                self.assertLessEqual(run["max_rollback_tokens"], 32)
                self.assertTrue(all(x["context"] == "" for x in run["events"] if x["audio_cutoff_ms"] < 2000))


if __name__ == "__main__":
    unittest.main()
