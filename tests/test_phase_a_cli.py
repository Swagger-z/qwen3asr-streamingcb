"""CPU-only end-to-end artifact/CLI checks with an explicit fake backend."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_prompt_injection_experiment as runner
from scripts import evaluate_injection_guardrails as evaluator
from test_prompt_injection_experiment import FakeBackend, trace


class PhaseACLITests(unittest.TestCase):
    def test_select_shard_is_deterministic_and_complete(self):
        records = [{"key": str(index)} for index in range(10)]
        shards = [runner.select_shard(records, index, 4) for index in range(4)]
        self.assertEqual([record["key"] for record in shards[0]], ["0", "4", "8"])
        self.assertEqual(
            sorted(record["key"] for shard in shards for record in shard),
            [str(index) for index in range(10)],
        )

    def test_run_metadata_complete_marker_and_strict_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model"
            model.mkdir()
            (model / "model.safetensors").write_bytes(b"fake test weights, not a model")
            audio = root / "dev.wav"
            audio.write_bytes(b"fake test audio, mocked loader")
            manifest = root / "dev.jsonl"
            manifest.write_text(json.dumps({"key": "u", "source": str(audio), "target": "甲乙",
                                           "hotwords": ["甲"], "split": "dev"}), encoding="utf-8")
            trace_path = root / "trace.jsonl"
            trace_path.write_text("\n".join(json.dumps(x) for x in trace()), encoding="utf-8")
            provenance = root / "trace.metadata.json"
            provenance.write_text(json.dumps({"split": "dev", "candidate_source": "retrieved",
                "catalog_sha256": "a" * 64, "index_sha256": "b" * 64, "checkpoint_sha256": "c" * 64}), encoding="utf-8")
            output = root / "run"
            args = ["runner", "--manifest", str(manifest), "--retrieval-trace", str(trace_path),
                    "--trace-metadata", str(provenance), "--model", str(model), "--output-dir", str(output),
                    "--k", "0", "--k", "5", "--chunk-ms", "500", "--policy", "raw-dynamic"]
            with patch("sys.argv", args), patch.object(runner, "read_wav_mono_float", return_value=[0] * 96000), \
                    patch.object(runner.QwenVLLMBackend, "from_pretrained", return_value=FakeBackend()), \
                    patch.object(runner.importlib.metadata, "version", return_value="test"):
                runner.main()
                with self.assertRaises(FileExistsError):
                    runner.main()
            self.assertTrue((output / "COMPLETE").is_file())
            metadata = json.loads((output / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["utterance_ids"], ["u"])
            baseline = output / "prompt_k0_raw-dynamic_500ms.jsonl"
            data = evaluator._load(baseline)
            self.assertEqual(data["u"]["audio_sha256"], runner.sha256(audio))
            result_path = output / "safety.json"
            eval_args = ["evaluator", "--baseline", str(baseline), "--candidate", str(baseline),
                         "--output", str(result_path), "--safety-only"]
            with patch("sys.argv", eval_args):
                evaluator.main()
            self.assertTrue(json.loads(result_path.read_text())["go"])
            metadata["utterance_ids"].append("missing")
            (output / "run.json").write_text(json.dumps(metadata))
            with patch("sys.argv", eval_args), self.assertRaises(ValueError):
                evaluator.main()

    def test_negative_control_leak_is_rejected(self):
        records = [{"key": "u", "target": "甲乙", "hotwords": ["甲"]}]
        with self.assertRaises(ValueError):
            runner.validate_control_candidates(records, {"u": trace()}, "all_negative")
        with self.assertRaises(ValueError):
            runner.validate_control_candidates(records, {"u": trace()}, "no_hotword")


if __name__ == "__main__":
    unittest.main()
