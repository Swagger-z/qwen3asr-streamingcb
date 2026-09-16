"""Phase A sampling and candidate trace preparation tests."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from scripts.prepare_phase_a_inputs import convert_traces, jsonl, prepare_sample, sha256


def write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class PhaseAInputTests(unittest.TestCase):
    def test_script_can_run_directly(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_phase_a_inputs.py"
        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("sample", result.stdout)

    def test_stratified_sample_is_exact_stable_and_audited(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wav = root / "audio.wav"
            with wave.open(str(wav), "wb") as writer:
                writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                writer.writeframes(b"\0\0" * 1600)
            rows = []
            for index in range(12):
                kind = "PER" if index < 6 else "ORG"
                entities = [{"text": f"词{index}", "hotword_id": f"g{index}", "entity_type": kind}]
                if index % 3 == 0:
                    entities.append({"text": f"附{index}", "hotword_id": f"x{index}", "entity_type": "LOC"})
                rows.append({"key": f"u{index}", "source": str(wav), "target": "文本", "entities": entities})
            source = root / "source.jsonl"
            write_jsonl(source, rows)
            first, second = root / "first.jsonl", root / "second.jsonl"
            prepare_sample(source, first, root / "first.json", size=8, seed=42)
            prepare_sample(source, second, root / "second.json", size=8, seed=42)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            sample = jsonl(first)
            self.assertEqual(len(sample), 8)
            self.assertTrue(all(row["split"] == "dev" and row["hotwords"] for row in sample))
            report = json.loads((root / "first.json").read_text())
            self.assertEqual(report["output_sha256"], sha256(first))
            self.assertEqual(sum(report["sample_strata"].values()), 8)

    def test_trace_sources_are_ranked_safe_and_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            catalog = [{"id": "gold", "text": "金词", "aliases": []}]
            catalog += [{"id": f"n{i}", "text": f"负词{i}", "aliases": []} for i in range(100)]
            catalog_path = root / "catalog.jsonl"
            write_jsonl(catalog_path, catalog)
            manifest = root / "manifest.jsonl"
            write_jsonl(manifest, [{"key": "u", "source": "unused", "target": "这里有金词",
                                    "hotwords": ["金词"], "target_hotword_ids": ["gold"]}])
            hits = [{"hotword_id": "gold", "variant": "金词", "rank": 1, "score": .9, "peak_frame": 1}]
            hits += [{"hotword_id": f"n{i}", "variant": f"负词{i}", "rank": i + 2,
                      "score": .8 - i / 1000, "peak_frame": 2} for i in range(60)]
            retrieval = root / "retrieval.jsonl"
            write_jsonl(retrieval, [{"utt_id": "u", "batches": [
                {"accumulated_audio_sec": 2., "hits": hits},
                {"accumulated_audio_sec": 3.1, "hits": hits}]}])
            index, checkpoint = root / "index.npz", root / "best.pt"
            index.write_bytes(b"index")
            checkpoint.write_bytes(b"checkpoint")
            output = root / "traces"
            convert_traces(retrieval, manifest, catalog_path, index, checkpoint, output)
            retrieved = jsonl(output / "retrieved.jsonl")[0]["candidates"]
            oracle = jsonl(output / "oracle_hard_negative.jsonl")[0]["candidates"]
            negative = jsonl(output / "all_negative.jsonl")[0]["candidates"]
            self.assertEqual([item["rank"] for item in retrieved], list(range(1, 51)))
            self.assertEqual(oracle[0]["id"], "gold")
            self.assertNotIn("gold", {item["id"] for item in negative})
            self.assertEqual(len(negative), 50)
            metadata = json.loads((output / "retrieved.metadata.json").read_text())
            self.assertEqual(metadata["candidate_source"], "retrieved")
            self.assertEqual(metadata["records"], 2)

    def test_trace_conversion_fails_with_too_few_safe_negatives(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            catalog = root / "catalog.jsonl"
            write_jsonl(catalog, [{"id": f"x{i}", "text": "命中", "aliases": []} for i in range(50)])
            manifest = root / "manifest.jsonl"
            write_jsonl(manifest, [{"key": "u", "source": "x", "target": "命中",
                                    "hotwords": ["命中"], "target_hotword_ids": ["x0"]}])
            retrieval = root / "retrieval.jsonl"
            hits = [{"hotword_id": f"x{i}", "variant": "命中", "rank": i + 1} for i in range(50)]
            write_jsonl(retrieval, [{"utt_id": "u", "batches": [{"accumulated_audio_sec": 2, "hits": hits}]}])
            index, checkpoint = root / "i", root / "c"
            index.write_bytes(b"i"); checkpoint.write_bytes(b"c")
            with self.assertRaises(ValueError):
                convert_traces(retrieval, manifest, catalog, index, checkpoint, root / "output")


if __name__ == "__main__":
    unittest.main()
