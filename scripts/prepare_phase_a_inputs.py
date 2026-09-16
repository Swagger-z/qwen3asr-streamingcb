"""Prepare a deterministic dev sample and Phase A prompt candidate traces."""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import sys
import unicodedata
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asr.data.manifest import manifest_key, manifest_source, manifest_target


def jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL object stream and reject duplicate utterance/catalog IDs."""
    rows = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{number}: expected object")
            rows.append(value)
    return rows


def sha256(path: str | Path) -> str:
    """Return the lowercase SHA256 of one artifact."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _duration(path: str | Path) -> float:
    with wave.open(str(path), "rb") as reader:
        if reader.getnchannels() != 1 or reader.getframerate() != 16000 or reader.getnframes() <= 0:
            raise ValueError(f"Phase A requires nonempty mono 16-kHz WAV: {path}")
        return reader.getnframes() / reader.getframerate()


def _quantiles(values: list[float]) -> tuple[float, float, float]:
    ordered = sorted(values)
    return tuple(ordered[round((len(ordered) - 1) * q)] for q in (.25, .5, .75))  # type: ignore[return-value]


def prepare_sample(source: str | Path, output: str | Path, report: str | Path,
                   *, size: int = 500, seed: int = 42) -> None:
    """Stratify by entity-type set, mention count and duration quartile.

    Every nonempty stratum gets one example when possible. Remaining capacity
    follows largest-remainder proportional allocation. Selection within a
    stratum uses SHA256(seed, utterance ID), making it stable across Python.
    """
    rows = jsonl(source)
    if not 0 < size <= len(rows):
        raise ValueError("sample size must be in [1, source record count]")
    keys = [manifest_key(row) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("source manifest contains duplicate utterance IDs")
    durations = [_duration(manifest_source(row)) for row in rows]
    cuts = _quantiles(durations)
    strata: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    for row, duration in zip(rows, durations):
        entities = row.get("entities")
        if not isinstance(entities, list) or not entities:
            raise ValueError(f"{manifest_key(row)}: nonempty gold entities required")
        types = "+".join(sorted({str(item["entity_type"]) for item in entities}))
        count = "1" if len(entities) == 1 else ("2" if len(entities) == 2 else "3+")
        quartile = bisect.bisect_right(cuts, duration)
        strata[f"types={types}|mentions={count}|duration_q={quartile + 1}"].append((row, duration))
    if size < len(strata):
        raise ValueError("sample is smaller than the number of nonempty strata")
    quotas = {name: 1 for name in strata}
    remaining = size - len(strata)
    weights = {name: remaining * len(items) / len(rows) for name, items in strata.items()}
    for name, value in weights.items():
        quotas[name] += math.floor(value)
    left = size - sum(quotas.values())
    for name in sorted(strata, key=lambda x: (-(weights[x] % 1), x)):
        if not left:
            break
        if quotas[name] < len(strata[name]):
            quotas[name] += 1
            left -= 1
    # Extremely small strata can cap a floor allocation. Redistribute any excess.
    overflow = 0
    for name in quotas:
        if quotas[name] > len(strata[name]):
            overflow += quotas[name] - len(strata[name])
            quotas[name] = len(strata[name])
    for name in sorted(strata, key=lambda x: (-len(strata[x]), x)):
        available = len(strata[name]) - quotas[name]
        take = min(available, overflow)
        quotas[name] += take
        overflow -= take
    if overflow or sum(quotas.values()) != size:
        raise RuntimeError("failed to allocate exact stratified sample")
    selected: list[dict[str, Any]] = []
    sampled_counts: Counter[str] = Counter()
    for name, items in sorted(strata.items()):
        ranked = sorted(items, key=lambda pair: hashlib.sha256(
            f"{seed}:{manifest_key(pair[0])}".encode()).hexdigest())
        for row, duration in ranked[:quotas[name]]:
            entities = row["entities"]
            hotwords = list(dict.fromkeys(str(item["text"]) for item in entities))
            hotword_ids = list(dict.fromkeys(str(item["hotword_id"]) for item in entities))
            selected.append({**row, "split": "dev", "duration_sec": duration,
                             "hotwords": hotwords, "hotword_ids": hotword_ids,
                             "target_hotword_ids": hotword_ids,
                             "boundary_group": row.get("boundary_group", "unspecified")})
            sampled_counts[name] += 1
    selected.sort(key=lambda row: manifest_key(row))
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    payload = {
        "format_version": "phase-a-dev-sample-v1", "split": "dev", "seed": seed,
        "source": str(Path(source).resolve()), "source_sha256": sha256(source),
        "source_records": len(rows), "sample_records": len(selected),
        "duration_quartile_boundaries_sec": cuts,
        "population_strata": {name: len(items) for name, items in sorted(strata.items())},
        "sample_strata": dict(sorted(sampled_counts.items())),
        "output": str(target.resolve()), "output_sha256": sha256(target),
    }
    report_path = Path(report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _normalized(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def _catalog(path: str | Path) -> dict[str, dict[str, Any]]:
    result = {}
    for row in jsonl(path):
        key = str(row["id"])
        if key in result:
            raise ValueError(f"duplicate catalog ID: {key}")
        aliases = row.get("aliases", [])
        if not isinstance(aliases, list):
            raise ValueError("catalog aliases must be a list")
        result[key] = {**row, "id": key, "text": str(row["text"]),
                       "aliases": [str(value) for value in aliases]}
    return result


def _candidate(hit: Mapping[str, Any], entry: Mapping[str, Any], rank: int,
               source: str = "retrieved") -> dict[str, Any]:
    return {"id": str(entry["id"]), "text": str(entry["text"]),
            "aliases": list(entry.get("aliases", [])), "variant": str(hit.get("variant", entry["text"])),
            "rank": rank, "raw_score": float(hit.get("score", 1.0)),
            "peak_frame": int(hit.get("peak_frame", -1)), "source": source}


def _ranked_unique(hits: Iterable[Mapping[str, Any]], catalog: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    result, seen = [], set()
    for hit in sorted(hits, key=lambda item: (int(item["rank"]), str(item["hotword_id"]))):
        key = str(hit["hotword_id"])
        if key in seen:
            continue
        if key not in catalog:
            raise ValueError(f"retrieval hit absent from catalog: {key}")
        seen.add(key)
        result.append(_candidate(hit, catalog[key], len(result) + 1))
    return result


def _occurs(entry: Mapping[str, Any], reference: str) -> bool:
    normalized = _normalized(reference)
    return any(value and value in normalized for value in
               (_normalized(str(entry["text"])), *(_normalized(str(x)) for x in entry.get("aliases", []))))


def convert_traces(retrieval: str | Path, manifest: str | Path, catalog_path: str | Path,
                   index: str | Path, checkpoint: str | Path, output_dir: str | Path) -> None:
    """Create retrieved, oracle+hard-negative and all-negative immutable traces."""
    records = jsonl(manifest)
    by_id = {manifest_key(row): row for row in records}
    if len(by_id) != len(records):
        raise ValueError("sample manifest contains duplicate utterance IDs")
    catalog = _catalog(catalog_path)
    retrieval_rows = jsonl(retrieval)
    retrieved_ids = [str(row["utt_id"]) for row in retrieval_rows]
    if len(set(retrieved_ids)) != len(retrieved_ids) or set(retrieved_ids) != set(by_id):
        raise ValueError("retrieval and sample utterance sets must match exactly")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    writers = {name: (output / f"{name}.jsonl").open("x", encoding="utf-8") for name in
               ("retrieved", "oracle_hard_negative", "all_negative")}
    counts = Counter()
    try:
        for result in retrieval_rows:
            utt_id = str(result["utt_id"])
            record = by_id[utt_id]
            gold_ids = list(dict.fromkeys(map(str, record["target_hotword_ids"])))
            missing = set(gold_ids) - set(catalog)
            if missing:
                raise ValueError(f"{utt_id}: gold IDs absent from catalog: {sorted(missing)}")
            batches = result.get("batches")
            if not isinstance(batches, list) or not batches:
                raise ValueError(f"{utt_id}: no retrieval refreshes")
            previous = -1
            for batch in batches:
                cutoff = round(float(batch["accumulated_audio_sec"]) * 1000)
                if cutoff <= previous:
                    raise ValueError(f"{utt_id}: non-increasing retrieval refresh time")
                previous = cutoff
                ranked = _ranked_unique(batch.get("hits", []), catalog)
                if len(ranked) < 50:
                    raise ValueError(f"{utt_id}@{cutoff}: need at least 50 unique retrieval hits")
                safe = [item for item in ranked if not _occurs(catalog[item["id"]], manifest_target(record))]
                if len(safe) < 50:
                    raise ValueError(f"{utt_id}@{cutoff}: Top-100 has fewer than 50 safe negatives")
                retrieved = [{**item, "rank": rank} for rank, item in enumerate(ranked[:50], 1)]
                negatives = [{**item, "rank": rank} for rank, item in enumerate(safe[:50], 1)]
                positives = [_candidate({}, catalog[key], rank, "oracle") for rank, key in enumerate(gold_ids, 1)]
                hard = [item for item in safe if item["id"] not in set(gold_ids)]
                oracle = positives + hard[:50 - len(positives)]
                oracle = [{**item, "rank": rank} for rank, item in enumerate(oracle, 1)]
                if len(oracle) != 50:
                    raise ValueError(f"{utt_id}@{cutoff}: cannot build oracle Top-50")
                for name, candidates in (("retrieved", retrieved),
                                         ("oracle_hard_negative", oracle),
                                         ("all_negative", negatives)):
                    row = {"utt_id": utt_id, "audio_cutoff_ms": cutoff, "candidates": candidates}
                    writers[name].write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    counts[name] += 1
    finally:
        for writer in writers.values():
            writer.close()
    hashes = {"catalog_sha256": sha256(catalog_path), "index_sha256": sha256(index),
              "checkpoint_sha256": sha256(checkpoint)}
    for name in writers:
        payload = {"format_version": "phase-a-candidate-trace-v1", "split": "dev",
                   "candidate_source": name, **hashes, "records": counts[name],
                   "manifest_sha256": sha256(manifest), "retrieval_output_sha256": sha256(retrieval),
                   "trace_sha256": sha256(output / f"{name}.jsonl")}
        with (output / f"{name}.metadata.json").open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")


def parse_args() -> argparse.Namespace:
    """Parse the sample or trace-conversion operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)
    sample = subparsers.add_parser("sample")
    sample.add_argument("--source", required=True)
    sample.add_argument("--output", required=True)
    sample.add_argument("--report", required=True)
    sample.add_argument("--size", type=int, default=500)
    sample.add_argument("--seed", type=int, default=42)
    traces = subparsers.add_parser("traces")
    traces.add_argument("--retrieval", required=True)
    traces.add_argument("--manifest", required=True)
    traces.add_argument("--catalog", required=True)
    traces.add_argument("--index", required=True)
    traces.add_argument("--checkpoint", required=True)
    traces.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    """Dispatch a reproducible Phase A data preparation operation."""
    args = parse_args()
    if args.operation == "sample":
        prepare_sample(args.source, args.output, args.report, size=args.size, seed=args.seed)
    else:
        convert_traces(args.retrieval, args.manifest, args.catalog, args.index,
                       args.checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
