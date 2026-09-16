"""Build cutoff-level sidecar examples from versioned forced alignments and retrieval traces."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


def visible_target(words: Iterable[Mapping[str, Any]], cutoff_ms: int,
                   margin_ms: int = 200) -> tuple[str, tuple[str, ...]]:
    """Return transcript ending before the safe boundary and omitted tail IDs."""
    visible: list[str] = []
    omitted: list[str] = []
    safe_end = cutoff_ms - margin_ms
    for index, word in enumerate(words):
        text = str(word["text"])
        end_ms = int(word["end_ms"])
        if end_ms <= safe_end:
            visible.append(text)
        elif int(word["start_ms"]) < cutoff_ms:
            omitted.append(str(word.get("id", index)))
    return "".join(visible), tuple(omitted)


def cutoff_grid(duration_ms: int, refresh_ms: int = 2000,
                perturbations_ms: tuple[int, ...] = (-200, 0, 200)) -> tuple[int, ...]:
    """Return bounded, unique 2 s cutoffs with boundary perturbations."""
    if duration_ms <= 0 or refresh_ms <= 0:
        raise ValueError("duration_ms and refresh_ms must be positive")
    values = {
        min(duration_ms, max(1, base + delta))
        for base in range(refresh_ms, duration_ms + refresh_ms, refresh_ms)
        for delta in perturbations_ms
    }
    return tuple(sorted(values))


def _jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number}: expected object")
                yield value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", required=True,
                        help="JSONL: utt_id, audio, duration_ms, words[{text,start_ms,end_ms}]")
    parser.add_argument("--retrieval-trace", required=True,
                        help="JSONL candidate snapshots keyed by utt_id/audio_cutoff_ms")
    parser.add_argument("--output", required=True)
    parser.add_argument("--refresh-ms", type=int, default=2000)
    parser.add_argument("--margin-ms", type=int, default=200)
    parser.add_argument("--dataset-version", required=True)
    return parser.parse_args()


def main() -> None:
    """Materialize deterministic cutoff examples without running online retrieval."""
    args = parse_args()
    trace_path = Path(args.retrieval_trace)
    traces: dict[tuple[str, int], dict[str, Any]] = {}
    traces_by_utt: dict[str, list[dict[str, Any]]] = {}
    for record in _jsonl(trace_path):
        utt_id = str(record["utt_id"])
        cutoff = int(record["audio_cutoff_ms"])
        traces[(utt_id, cutoff)] = record
        traces_by_utt.setdefault(utt_id, []).append(record)
    for values in traces_by_utt.values():
        values.sort(key=lambda item: int(item["audio_cutoff_ms"]))

    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as writer:
        for record in _jsonl(Path(args.alignment)):
            utt_id = str(record["utt_id"])
            words = record.get("words")
            if not isinstance(words, list) or any(
                not all(key in word for key in ("text", "start_ms", "end_ms")) for word in words
            ):
                raise ValueError(f"{utt_id}: versioned word alignment is required")
            duration_ms = int(record["duration_ms"])
            for cutoff in cutoff_grid(duration_ms, args.refresh_ms):
                exact = traces.get((utt_id, cutoff))
                if exact is None:
                    prior = [item for item in traces_by_utt.get(utt_id, ())
                             if int(item["audio_cutoff_ms"]) <= cutoff]
                    exact = prior[-1] if prior else None
                transcript, omitted = visible_target(words, cutoff, args.margin_ms)
                example = {
                    "format_version": "context-bias-training-v1",
                    "dataset_version": args.dataset_version,
                    "utt_id": utt_id,
                    "audio": record.get("audio", record.get("wav")),
                    "audio_cutoff_ms": cutoff,
                    "visible_transcript": transcript,
                    "ignored_boundary_word_ids": omitted,
                    "candidate_snapshot": exact,
                    # Preserve the utterance-level target IDs independently of
                    # whether the frozen Top-K happened to retrieve them.  The
                    # batch builder uses these IDs for candidate BCE labels.
                    "target_hotword_ids": list(record.get(
                        "target_hotword_ids", record.get("hotword_ids", ())
                    )),
                    "alignment_hash": record.get("alignment_hash"),
                }
                writer.write(json.dumps(example, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "format_version": "context-bias-training-v1",
        "dataset_version": args.dataset_version,
        "alignment_sha256": hashlib.sha256(Path(args.alignment).read_bytes()).hexdigest(),
        "retrieval_trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
        "refresh_ms": args.refresh_ms,
        "margin_ms": args.margin_ms,
        "perturbations_ms": [-200, 0, 200],
    }
    target.with_suffix(target.suffix + ".metadata.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
