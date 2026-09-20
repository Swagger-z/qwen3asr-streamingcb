"""Build a reproducible AISHELL-1 hotword test set from SeACo-Paraformer lists.

The public SeACo lists define the evaluation hotword pool and its R1 difficult
subset.  They must not be mixed with training-text fragments or inferred NER
annotations.  The generated master manifest has three disjoint categories:
``r1_hotword``, ``hotword_non_r1``, and ``no_hotword``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asr.contextual.catalog_prep import normalize_term, sha256_file, stable_catalog_id, write_jsonl
from asr.data.manifest import manifest_key, manifest_source, manifest_target
from asr.data.manifest_dataset import ManifestDataset


def _read_unique_terms(path: Path) -> list[str]:
    """Read a one-term-per-line public hotword list, preserving file order."""

    values: list[str] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        value = normalize_term(line)
        if not value:
            continue
        if value in seen:
            raise ValueError(f"{path}:{line_number}: duplicate hotword {value!r}")
        seen.add(value)
        values.append(value)
    if not values:
        raise ValueError(f"{path}: no hotwords found")
    return values


def _read_uttids(path: Path) -> set[str]:
    """Read the one-utterance-ID-per-line SeACo subset definition."""

    values = {line.strip().split()[0] for line in path.read_text(encoding="utf-8-sig").splitlines()
              if line.strip()}
    if not values:
        raise ValueError(f"{path}: no utterance IDs found")
    return values


def _read_official_text(path: Path) -> dict[str, str]:
    """Read the ``UTT_ID TRANSCRIPT`` public SeACo text file."""

    values: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.strip().split(maxsplit=1)
        if not fields:
            continue
        if len(fields) != 2 or not fields[1].strip():
            raise ValueError(f"{path}:{line_number}: expected 'UTT_ID TRANSCRIPT'")
        key, transcript = fields
        if key in values:
            raise ValueError(f"{path}:{line_number}: duplicate utterance ID {key!r}")
        values[key] = transcript
    if not values:
        raise ValueError(f"{path}: no official transcripts found")
    return values


def _matches(transcript: str, terms: list[str]) -> list[str]:
    """Return the public pool terms occurring in a normalized transcript."""

    compact = normalize_term(transcript)
    return [term for term in terms if term in compact]


def _entity(term: str, category: str, occurrence: int) -> dict[str, str]:
    """Return one manifest-compatible gold hotword mention."""

    hotword_id = stable_catalog_id("seaco-aishell1", term)
    return {
        "id": hotword_id,
        "hotword_id": hotword_id,
        "mention_id": f"{hotword_id}#seaco-{category}-{occurrence:02d}",
        "text": term,
        "entity_type": "r1_hotword" if category == "r1_hotword" else "hotword",
    }


def _output_record(record: dict[str, Any], *, category: str, matches: list[str],
                   r1_matches: list[str], split: str, official_text_match: bool | None) -> dict[str, Any]:
    """Preserve a source manifest record while attaching benchmark labels."""

    key = manifest_key(record)
    entities = [_entity(term, category, index) for index, term in enumerate(matches)]
    return {
        "key": key,
        "utt_id": key,
        "source_key": str(record.get("source_key", key)),
        "source": manifest_source(record),
        "audio": manifest_source(record),
        "target": manifest_target(record),
        "text": manifest_target(record),
        "language": "zh",
        "corpus": "aishell1",
        "split": split,
        "eval_category": category,
        "has_hotword": bool(matches),
        "has_r1_hotword": bool(r1_matches),
        "hotwords": matches,
        "r1_hotwords": r1_matches,
        "entities": entities,
        "target_hotword_ids": [item["hotword_id"] for item in entities],
        "metadata": {
            "source": "R1ckShi/SeACo-Paraformer public AISHELL-1 benchmark lists",
            "selection": "official_uttid" if matches else "deterministic_no_hotword_control",
            "pool_is_public_seaco_hotword_list": True,
            "official_seaco_text_match": official_text_match,
        },
    }


def _deterministic_control_keys(records: list[dict[str, Any]], count: int, seed: int) -> set[str]:
    """Choose a stable no-hotword control subset without using recognition output."""

    if count > len(records):
        raise ValueError(f"requested {count} no-hotword controls but only {len(records)} are eligible")
    ordered = sorted(
        records,
        key=lambda item: hashlib.sha256(f"{seed}:{manifest_key(item)}".encode("utf-8")).hexdigest(),
    )
    return {manifest_key(item) for item in ordered[:count]}


def main() -> None:
    """Create a SeACo-defined hotword pool and three-way AISHELL-1 subset."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Full AISHELL-1 dev or test JSONL")
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    parser.add_argument("--hotword-list", required=True, help="SeACo hotword.txt")
    parser.add_argument("--r1-hotword-list", required=True, help="SeACo r1-hotword.txt")
    parser.add_argument("--uttids", required=True, help="SeACo uttid subset list")
    parser.add_argument("--official-text", required=True, help="SeACo text file")
    parser.add_argument("--allow-official-text-mismatch", action="store_true",
                        help="Allow audited transcript mismatches; default fails closed")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--no-hotword-count", type=int, default=0,
                        help="Control count; 0 selects one control per official positive")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.no_hotword_count < 0:
        raise ValueError("--no-hotword-count must be non-negative")
    manifest_path = Path(args.manifest).resolve()
    hotword_path = Path(args.hotword_list).resolve()
    r1_path = Path(args.r1_hotword_list).resolve()
    uttid_path = Path(args.uttids).resolve()
    official_text_path = Path(args.official_text).resolve()
    output_dir = Path(args.output_dir).resolve()
    hotwords = _read_unique_terms(hotword_path)
    r1_hotwords = _read_unique_terms(r1_path)
    if not set(r1_hotwords) <= set(hotwords):
        raise ValueError("R1 hotword list contains terms absent from the full hotword pool")
    selected_ids = _read_uttids(uttid_path)
    official_text = _read_official_text(official_text_path)
    if selected_ids != set(official_text):
        missing_text = sorted(selected_ids - set(official_text))
        extra_text = sorted(set(official_text) - selected_ids)
        raise ValueError(
            "official uttid/text sets differ: "
            f"missing_text={missing_text[:3]}, extra_text={extra_text[:3]}"
        )
    dataset = ManifestDataset(manifest_path)
    records = list(dataset)
    by_key = {manifest_key(record): record for record in records}
    absent = sorted(selected_ids - set(by_key))
    if absent:
        raise ValueError(f"official SeACo uttids absent from manifest: {absent[:5]}")

    positives: list[dict[str, Any]] = []
    official_text_mismatches: list[str] = []
    for key in sorted(selected_ids):
        record = by_key[key]
        official_text_match = normalize_term(manifest_target(record)) == normalize_term(official_text[key])
        if not official_text_match:
            if not args.allow_official_text_mismatch:
                raise ValueError(f"{key}: manifest transcript differs from official SeACo text")
            official_text_mismatches.append(key)
        matches = _matches(manifest_target(record), hotwords)
        if not matches:
            raise ValueError(f"{key}: official hotword utterance contains no public pool term")
        r1_matches = [term for term in matches if term in set(r1_hotwords)]
        category = "r1_hotword" if r1_matches else "hotword_non_r1"
        positives.append(_output_record(record, category=category, matches=matches,
                                        r1_matches=r1_matches, split=args.split,
                                        official_text_match=official_text_match))

    eligible_controls = [
        record for record in records
        if manifest_key(record) not in selected_ids and not _matches(manifest_target(record), hotwords)
    ]
    control_count = args.no_hotword_count or len(positives)
    chosen_controls = _deterministic_control_keys(eligible_controls, control_count, args.seed)
    controls = [
        _output_record(by_key[key], category="no_hotword", matches=[], r1_matches=[], split=args.split,
                       official_text_match=None)
        for key in sorted(chosen_controls)
    ]
    grouped = {
        "r1_hotword": [item for item in positives if item["eval_category"] == "r1_hotword"],
        "hotword_non_r1": [item for item in positives if item["eval_category"] == "hotword_non_r1"],
        "no_hotword": controls,
    }
    master = [item for category in ("r1_hotword", "hotword_non_r1", "no_hotword")
              for item in grouped[category]]
    if len({item["utt_id"] for item in master}) != len(master):
        raise ValueError("generated subset contains duplicate utterance IDs")

    output_dir.mkdir(parents=True, exist_ok=True)
    pool_path = output_dir / "hotword_pool.jsonl"
    pool = [
        {
            "catalog_version": f"seaco-aishell1-{args.split}-public-v1",
            "id": stable_catalog_id("seaco-aishell1", term),
            "text": term,
            "aliases": [],
            "language": "zh",
            "weight": 1.0,
            "metadata": {
                "source": "R1ckShi/SeACo-Paraformer",
                "split": args.split,
                "is_r1_hotword": term in set(r1_hotwords),
                "role": "public_evaluation_hotword_pool",
            },
        }
        for term in hotwords
    ]
    write_jsonl(pool_path, pool)
    write_jsonl(output_dir / "subset.jsonl", master)
    for category, rows in grouped.items():
        write_jsonl(output_dir / f"{category}.jsonl", rows)
    report = {
        "format_version": "seaco-aishell1-hotword-eval-v2",
        "split": args.split,
        "seed": args.seed,
        "selection": {
            "r1_hotword": "official uttid contains one or more official R1 terms",
            "hotword_non_r1": "official uttid contains pool terms but no R1 term",
            "no_hotword": "not an official positive and contains no public pool term",
        },
        "counts": {key: len(value) for key, value in grouped.items()},
        "official_positive_utterances": len(positives),
        "official_text_mismatch_utterances": len(official_text_mismatches),
        "official_text_mismatch_ids": official_text_mismatches,
        "pool_terms": len(pool),
        "r1_pool_terms": len(r1_hotwords),
        "manifest_sha256": sha256_file(manifest_path),
        "hotword_list_sha256": sha256_file(hotword_path),
        "r1_hotword_list_sha256": sha256_file(r1_path),
        "uttids_sha256": sha256_file(uttid_path),
        "official_text_sha256": sha256_file(official_text_path),
        "pool_sha256": sha256_file(pool_path),
        "subset_sha256": sha256_file(output_dir / "subset.jsonl"),
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
