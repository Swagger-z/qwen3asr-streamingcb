"""Convert frozen GLCLAP streaming results into Stage-B candidate snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def _records(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number}: expected object")
                yield value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True,
                        help="streaming retrieval JSONL; repeat for shards")
    parser.add_argument("--output", required=True)
    parser.add_argument("--catalog-hash", required=True)
    parser.add_argument("--index-hash", required=True)
    parser.add_argument("--checkpoint-hash", required=True)
    return parser.parse_args()


def main() -> None:
    """Write one immutable Top-50 snapshot per retrieval refresh."""
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, int]] = set()
    count = 0
    with output.open("w", encoding="utf-8") as writer:
        for input_name in args.input:
            source = Path(input_name)
            for record in _records(source):
                utt_id = str(record.get("utt_id", record.get("key")))
                for batch in record.get("batches", ()):
                    cutoff_ms = int(round(float(batch["accumulated_audio_sec"]) * 1000))
                    key = (utt_id, cutoff_ms)
                    if key in seen:
                        raise ValueError(f"duplicate retrieval snapshot: {key}")
                    seen.add(key)
                    hits = list(batch.get("hits", ()))[:50]
                    candidates = [
                        {
                            "id": str(hit["hotword_id"]),
                            "text": str(hit["variant"]),
                            "aliases": [],
                            "variant": str(hit["variant"]),
                            "rank": int(hit["rank"]),
                            "raw_score": float(hit["score"]),
                            "peak_frame": int(hit.get("peak_frame", -1)),
                            "source": "retrieved",
                        }
                        for hit in hits
                    ]
                    if len(candidates) != 50:
                        raise ValueError(f"{key}: expected Top-50, found {len(candidates)}")
                    snapshot = {
                        "snapshot_version": 1,
                        "utt_id": utt_id,
                        "audio_cutoff_ms": cutoff_ms,
                        "catalog_hash": args.catalog_hash,
                        "index_hash": args.index_hash,
                        "checkpoint_hash": args.checkpoint_hash,
                        "candidates": candidates,
                    }
                    writer.write(json.dumps(snapshot, ensure_ascii=False,
                                            sort_keys=True) + "\n")
                    count += 1
    manifest = {
        "format_version": "frozen-retrieval-trace-v1",
        "snapshots": count,
        "inputs": [{"path": str(Path(item)), "sha256": _sha256(Path(item))}
                   for item in args.input],
        "catalog_hash": args.catalog_hash,
        "index_hash": args.index_hash,
        "checkpoint_hash": args.checkpoint_hash,
    }
    output.with_suffix(output.suffix + ".metadata.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
