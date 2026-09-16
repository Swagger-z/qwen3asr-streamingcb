"""Aggregate recognition and runtime metrics for a Qwen chunk-size sweep."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asr.eval.contextual_metrics import edit_distance
from asr.eval.streaming_metrics import percentile
from asr.eval.wer_cer import NORMALIZATION_VERSION, metric_units


def _records(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def evaluate_baseline_records(
    records: Iterable[Mapping[str, Any]], *, language: str = "zh"
) -> dict[str, Any]:
    """Return normalized micro CER/WER and latency for one chunk condition."""

    rows = list(records)
    if not rows:
        raise ValueError("at least one decoded record is required")
    language = language.strip().casefold()
    unit_errors = unit_refs = 0
    duration = elapsed = 0.0
    chunk_latencies: list[float] = []
    revision_rates: list[float] = []
    exact_matches = 0
    for row in rows:
        reference = str(row["reference"])
        hypothesis = str(row["hypothesis"])
        ref_units = metric_units(reference, language)
        hyp_units = metric_units(hypothesis, language)
        if not ref_units:
            raise ValueError(
                f"utterance {row.get('utt_id', '<unknown>')!r} has an empty normalized reference"
            )
        unit_errors += edit_distance(ref_units, hyp_units)
        unit_refs += len(ref_units)
        exact_matches += int(ref_units == hyp_units)
        duration += float(row.get("duration_sec", 0))
        elapsed += float(row.get("elapsed_sec", 0))
        chunk_latencies.extend(float(value) for value in row.get("chunk_processing_ms", ()))
        revision_rates.append(float(row.get("revision_chars_per_minute", 0)))
    metric_name = "cer" if language == "zh" else "wer"
    result = {
        "chunk_ms": int(rows[0]["chunk_ms"]),
        "metric_language": language,
        "primary_metric": metric_name,
        "normalization": NORMALIZATION_VERSION,
        "utterances": len(rows),
        "duration_sec": duration,
        "exact_match_rate": exact_matches / len(rows),
        "rtf": elapsed / max(duration, 1e-9),
        "utterance_rtf_mean": mean(float(row["rtf"]) for row in rows),
        "chunk_processing_ms_p50": percentile(chunk_latencies, 0.50),
        "chunk_processing_ms_p95": percentile(chunk_latencies, 0.95),
        "chunk_processing_ms_max": max(chunk_latencies, default=0.0),
        "revision_chars_per_minute_mean": mean(revision_rates),
    }
    result[metric_name] = unit_errors / unit_refs
    result[f"{metric_name}_errors"] = unit_errors
    result[f"{metric_name}_reference_units"] = unit_refs
    return result


def parse_args() -> argparse.Namespace:
    """Parse the chunk-sweep evaluation CLI."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--language", choices=("zh", "en"), default="zh")
    return parser.parse_args()


def main() -> None:
    """Evaluate every ``chunk_*ms.jsonl`` file and write one sorted summary."""

    args = parse_args()
    inputs = sorted(Path(args.input_dir).glob("chunk_*ms.jsonl"))
    if not inputs:
        raise ValueError(f"no chunk result files found in {args.input_dir}")
    results = sorted(
        (evaluate_baseline_records(_records(path), language=args.language) for path in inputs),
        key=lambda item: item["chunk_ms"],
    )
    payload = {"task": "qwen3_asr_no_hotword_chunk_baseline", "conditions": results}
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
