"""Tests for the public SeACo AISHELL-1 hotword benchmark converter."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class PrepareSeACoAishell1HotwordEvalTests(unittest.TestCase):
    def test_builds_disjoint_r1_hotword_and_control_categories(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            manifest = work / "dev.jsonl"
            manifest.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in (
                {"key": "u1", "source": "/audio/u1.wav", "target": "上海发布新闻"},
                {"key": "u2", "source": "/audio/u2.wav", "target": "微软推出产品"},
                {"key": "u3", "source": "/audio/u3.wav", "target": "今天发布新闻"},
                {"key": "u4", "source": "/audio/u4.wav", "target": "微软仍在这里"},
            )) + "\n", encoding="utf-8")
            (work / "hotword.txt").write_text("上海\n微软\n", encoding="utf-8")
            (work / "r1-hotword.txt").write_text("上海\n", encoding="utf-8")
            (work / "uttid").write_text("u1\nu2\n", encoding="utf-8")
            (work / "text").write_text("u1 上海发布新闻\nu2 微软推出产品\n", encoding="utf-8")
            output = work / "out"
            subprocess.run(
                [
                    sys.executable, str(root / "scripts" / "prepare_seaco_aishell1_hotword_eval.py"),
                    "--manifest", str(manifest), "--split", "dev",
                    "--hotword-list", str(work / "hotword.txt"),
                    "--r1-hotword-list", str(work / "r1-hotword.txt"),
                    "--uttids", str(work / "uttid"), "--output-dir", str(output),
                    "--official-text", str(work / "text"),
                    "--no-hotword-count", "1",
                ],
                check=True, capture_output=True, text=True,
            )
            rows = [json.loads(line) for line in (output / "subset.jsonl").read_text(
                encoding="utf-8").splitlines()]
            self.assertEqual([item["eval_category"] for item in rows],
                             ["r1_hotword", "hotword_non_r1", "no_hotword"])
            self.assertEqual([item["utt_id"] for item in rows], ["u1", "u2", "u3"])
            self.assertEqual(rows[0]["r1_hotwords"], ["上海"])
            self.assertEqual(rows[2]["target_hotword_ids"], [])
            self.assertEqual(len((output / "hotword_pool.jsonl").read_text(encoding="utf-8").splitlines()), 2)
            report = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["counts"], {"hotword_non_r1": 1, "no_hotword": 1, "r1_hotword": 1})

    def test_rejects_r1_term_outside_the_public_pool(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            manifest = work / "dev.jsonl"
            manifest.write_text('{"key":"u1","source":"a.wav","target":"上海"}\n', encoding="utf-8")
            (work / "hotword.txt").write_text("上海\n", encoding="utf-8")
            (work / "r1-hotword.txt").write_text("北京\n", encoding="utf-8")
            (work / "uttid").write_text("u1\n", encoding="utf-8")
            (work / "text").write_text("u1 上海\n", encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable, str(root / "scripts" / "prepare_seaco_aishell1_hotword_eval.py"),
                    "--manifest", str(manifest), "--split", "dev",
                    "--hotword-list", str(work / "hotword.txt"),
                    "--r1-hotword-list", str(work / "r1-hotword.txt"),
                    "--uttids", str(work / "uttid"), "--output-dir", str(work / "out"),
                    "--official-text", str(work / "text"),
                ],
                capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("absent from the full hotword pool", result.stderr)

    def test_requires_explicit_audit_override_for_official_text_mismatch(self) -> None:
        """A release-text discrepancy must fail unless its audit is requested."""
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            manifest = work / "dev.jsonl"
            manifest.write_text(
                '{"key":"u1","source":"a.wav","target":"约翰逊扮演草薙素子"}\n'
                '{"key":"u2","source":"b.wav","target":"普通样本"}\n',
                encoding="utf-8",
            )
            (work / "hotword.txt").write_text("约翰逊\n", encoding="utf-8")
            (work / "r1-hotword.txt").write_text("约翰逊\n", encoding="utf-8")
            (work / "uttid").write_text("u1\n", encoding="utf-8")
            (work / "text").write_text("u1 约翰逊扮演草素子\n", encoding="utf-8")
            command = [
                sys.executable, str(root / "scripts" / "prepare_seaco_aishell1_hotword_eval.py"),
                "--manifest", str(manifest), "--split", "dev",
                "--hotword-list", str(work / "hotword.txt"),
                "--r1-hotword-list", str(work / "r1-hotword.txt"),
                "--uttids", str(work / "uttid"), "--official-text", str(work / "text"),
            ]
            rejected = subprocess.run(
                [*command, "--output-dir", str(work / "rejected")],
                capture_output=True, text=True,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("manifest transcript differs from official SeACo text", rejected.stderr)
            accepted = subprocess.run(
                [*command, "--allow-official-text-mismatch", "--output-dir", str(work / "accepted")],
                check=True, capture_output=True, text=True,
            )
            self.assertEqual(accepted.returncode, 0)
            report = json.loads((work / "accepted" / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["official_text_mismatch_ids"], ["u1"])


if __name__ == "__main__":
    unittest.main()
