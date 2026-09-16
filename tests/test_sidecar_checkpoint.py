"""Sidecar provenance validation tests."""

from __future__ import annotations

import unittest

from asr.contextual.sidecar_checkpoint import SidecarCheckpointMetadata


class SidecarCheckpointTests(unittest.TestCase):
    def test_hash_mismatch_fails_closed(self) -> None:
        metadata = SidecarCheckpointMetadata(
            architecture="gated_trie", qwen_model="qwen", qwen_hash="q",
            glclap_hash="g", index_hash="i", calibrator_hash="c",
            tokenizer_hash="t", catalog_hash="h", config={},
        )
        metadata.validate({"qwen_hash": "q", "index_hash": "i"})
        with self.assertRaises(RuntimeError):
            metadata.validate({"index_hash": "different"})


if __name__ == "__main__":
    unittest.main()
