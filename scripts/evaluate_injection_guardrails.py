"""Fail-closed, utterance-paired safety and benefit decisions for frozen runs."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Sequence

from asr.eval.contextual_metrics import edit_distance, metric_tokens
from asr.eval.paper_metrics import partitioned_error_counts


def _load(path: Path) -> dict[str, dict[str, Any]]:
    records = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)
                key = str(record["utt_id"])
                if key in records:
                    raise ValueError(f"duplicate utterance: {key}")
                records[key] = record
    return records


def paired_ratio_ci(rows: Sequence[tuple[int, int, int]], *, samples: int = 2000,
                    seed: int = 42) -> tuple[float, tuple[float, float] | None]:
    """Bootstrap corpus error-rate differences, resampling utterances as pairs.

    Rows are (baseline errors, candidate errors, reference units). An empty
    reference partition has no quality evidence and therefore no passing CI.
    """
    denominator = sum(x[2] for x in rows)
    if denominator == 0:
        return 0.0, None
    estimate = sum(x[1] - x[0] for x in rows) / denominator
    rng = random.Random(seed)
    values = []
    for _ in range(samples):
        picked = [rows[rng.randrange(len(rows))] for _ in rows]
        units = sum(x[2] for x in picked)
        if units == 0:
            # Undefined draws cannot be dropped to manufacture significance.
            return estimate, None
        values.append(sum(x[1] - x[0] for x in picked) / units)
    values.sort()
    return estimate, (values[math.floor(.025 * samples)], values[math.ceil(.975 * samples) - 1])


def _validate_record(record: dict[str, Any]) -> None:
    required = ("reference", "hypothesis", "hotwords", "pairing", "chunk_ms", "candidate_source", "audio_sha256",
                "duration_sec", "elapsed_sec", "rtf", "revision_tokens", "revision_rate",
                "revision_rate_unit", "committed_prefix_rewrites", "max_rollback_tokens")
    for key in required:
        if key not in record:
            raise ValueError(f"missing required evidence: {key}")
    if not isinstance(record["reference"], str) or not metric_tokens(record["reference"], True):
        raise ValueError("nonempty reference required")
    if not isinstance(record["hypothesis"], str) or not isinstance(record["hotwords"], list):
        raise ValueError("invalid transcript/hotwords schema")
    audio_hash = record["audio_sha256"]
    if not isinstance(audio_hash, str) or len(audio_hash) != 64 or any(c not in "0123456789abcdef" for c in audio_hash):
        raise ValueError("invalid audio hash")
    if not all(isinstance(x, str) and x.strip() for x in record["hotwords"]):
        raise ValueError("hotwords must be nonempty strings")
    for key in ("duration_sec", "elapsed_sec", "rtf", "revision_tokens", "revision_rate",
                "committed_prefix_rewrites", "max_rollback_tokens", "chunk_ms"):
        value = record[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid numeric evidence: {key}")
    for key in ("revision_tokens", "committed_prefix_rewrites", "max_rollback_tokens", "chunk_ms"):
        if not isinstance(record[key], int):
            raise ValueError(f"integer count required: {key}")
    if record["duration_sec"] <= 0 or record["elapsed_sec"] <= 0 or record["chunk_ms"] <= 0:
        raise ValueError("positive audio duration, elapsed time and chunk required")
    if record["revision_rate_unit"] != "canonical_transcript_tokens_per_audio_minute":
        raise ValueError("unknown revision-rate unit")
    if not math.isclose(record["revision_rate"], record["revision_tokens"] * 60 / record["duration_sec"], rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError("revision_rate disagrees with revision_tokens")
    if not math.isclose(record["rtf"], record["elapsed_sec"] / record["duration_sec"], rel_tol=1e-6):
        raise ValueError("RTF disagrees with measured time")
    pairing = record["pairing"]
    if not isinstance(pairing, dict):
        raise ValueError("pairing provenance required")
    for key in ("manifest_sha256", "retrieval_trace_sha256", "trace_metadata_sha256",
                "model_sha256", "code_sha256"):
        value = pairing.get(key, "")
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"missing/invalid pairing hash: {key}")
    for key in ("commit_policy", "rollback_tokens", "max_rollback_tokens", "unfixed_chunks",
                "seed", "language", "max_new_tokens", "max_model_len", "gpu_memory_utilization", "versions",
                "enable_prefix_caching", "mm_processor_cache_gb"):
        if key not in pairing:
            raise ValueError(f"missing pairing config: {key}")
    if not 0 <= pairing["rollback_tokens"] <= pairing["max_rollback_tokens"] <= 32:
        raise ValueError("invalid configured rollback bound")


def evaluate_guardrails(baseline: dict[str, dict[str, Any]], candidate: dict[str, dict[str, Any]],
                        *, safety_only: bool = False) -> dict[str, Any]:
    """Reject missing/unpaired evidence; distinguish capacity safety from benefit.

    Quality CIs are applied to all supplied utterances (including explicit
    no-hotword/all-negative control runs). A safety-only pass does not establish
    efficacy or substitute for running both controls in the final decision.
    """
    if not baseline or set(baseline) != set(candidate):
        raise ValueError("baseline/candidate must cover exactly the same nonempty utterance set")
    ids = sorted(baseline)
    cer_rows, uwer_rows, bwer_rows = [], [], []
    provenance = baseline[ids[0]].get("pairing")
    chunk = baseline[ids[0]].get("chunk_ms")
    source = baseline[ids[0]].get("candidate_source")
    for key in ids:
        base, trial = baseline[key], candidate[key]
        for record in (base, trial):
            _validate_record(record)
            if record["pairing"] != provenance or record["chunk_ms"] != chunk or record["candidate_source"] != source:
                raise ValueError("incompatible frozen provenance, candidate source or chunk size")
        if (base["reference"] != trial["reference"] or base["hotwords"] != trial["hotwords"]
                or base["duration_sec"] != trial["duration_sec"] or base["audio_sha256"] != trial["audio_sha256"]):
            raise ValueError(f"unpaired reference, gold hotwords or audio duration: {key}")
        ref = metric_tokens(base["reference"], True)
        cer_rows.append((edit_distance(ref, metric_tokens(base["hypothesis"], True)),
                         edit_distance(ref, metric_tokens(trial["hypothesis"], True)), len(ref)))
        bp = partitioned_error_counts(base["reference"], base["hypothesis"], base["hotwords"])
        tp = partitioned_error_counts(trial["reference"], trial["hypothesis"], trial["hotwords"])
        uwer_rows.append((bp["unbiased_errors"], tp["unbiased_errors"], bp["unbiased_ref"]))
        bwer_rows.append((bp["biased_errors"], tp["biased_errors"], bp["biased_ref"]))
    cer, cer_ci = paired_ratio_ci(cer_rows)
    uwer, uwer_ci = paired_ratio_ci(uwer_rows)
    bwer, bwer_ci = paired_ratio_ci(bwer_rows)
    base_time = sum(baseline[x]["elapsed_sec"] for x in ids)
    trial_time = sum(candidate[x]["elapsed_sec"] for x in ids)
    rtf_increase = trial_time / base_time - 1
    base_revision = sum(baseline[x]["revision_tokens"] for x in ids)
    trial_revision = sum(candidate[x]["revision_tokens"] for x in ids)
    revision_increase = trial_revision / base_revision - 1 if base_revision else (0.0 if not trial_revision else None)
    # A broken baseline is not valid safety evidence either.
    rewrites = sum(r[x]["committed_prefix_rewrites"] for r in (baseline, candidate) for x in ids)
    rollback_ok = all(r[x]["max_rollback_tokens"] <= provenance["max_rollback_tokens"]
                      for r in (baseline, candidate) for x in ids)
    gates = {
        "quality_ci_upper_le_0_005": cer_ci is not None and cer_ci[1] <= .005,
        "uwer_ci_upper_le_0_005": uwer_ci is not None and uwer_ci[1] <= .005,
        "committed_prefix_rewrites_zero": rewrites == 0,
        "rollback_within_configured_bound": rollback_ok,
        "injection_rtf_increase_le_0_10": rtf_increase <= .10 + 1e-12,
        "revision_increase_le_0_20": revision_increase is not None and revision_increase <= .20 + 1e-12,
    }
    safety_pass = all(gates.values())
    benefit_pass = bwer_ci is not None and bwer_ci[1] < 0
    if not safety_only:
        gates["bwer_significantly_improved"] = benefit_pass
    return {
        "paired_utterances": len(ids), "cer_delta": cer, "cer_delta_ci95": cer_ci,
        "uwer_delta": uwer, "uwer_delta_ci95": uwer_ci, "bwer_delta": bwer, "bwer_delta_ci95": bwer_ci,
        "rtf_increase": rtf_increase, "revision_increase": revision_increase,
        "committed_prefix_rewrites": rewrites, "gates": gates, "go": all(gates.values()),
        "safety_pass": safety_pass, "benefit_pass": benefit_pass,
        "decision_scope": "supplied_run_safety_only" if safety_only else "supplied_run_safety_and_bwer",
        "candidate_source": source, "bootstrap_samples": 2000, "seed": 42,
    }


def main() -> None:
    """Write a decision only for complete, strictly paired run artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--safety-only", action="store_true", help="capacity screening; not an efficacy claim")
    args = parser.parse_args()
    baseline_path, candidate_path = Path(args.baseline), Path(args.candidate)
    for path in (baseline_path, candidate_path):
        if not (path.parent / "COMPLETE").is_file():
            raise ValueError(f"run incomplete: {path.parent}")
    baseline, candidate = _load(baseline_path), _load(candidate_path)
    for path, records in ((baseline_path, baseline), (candidate_path, candidate)):
        metadata = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
        if set(metadata["utterance_ids"]) != set(records):
            raise ValueError("arm coverage differs from frozen manifest in run.json")
    result = evaluate_guardrails(baseline, candidate, safety_only=args.safety_only)
    with Path(args.output).open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    if not result["go"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
