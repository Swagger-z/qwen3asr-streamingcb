"""Run a causal, bounded Phase A matrix on one versioned frozen dev trace."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable

from asr.audio_io import read_wav_mono_float
from asr.backends import QwenVLLMBackend
from asr.data.manifest import manifest_key, manifest_source, manifest_target
from asr.eval.prompt_experiment import (
    POLICIES, BoundedTranscriptState, PromptSchedule, StickyPromptState,
    encode_transcript, render_prompt,
)
from asr.eval.streaming_metrics import percentile
from asr.eval.contextual_metrics import metric_tokens


def _jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def sha256(path: Path) -> str:
    """Hash artifact bytes without loading model weights into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_inputs(records: list[dict[str, Any]], trace_rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Reject incomplete, duplicated or malformed input before loading a GPU model."""
    ids = [manifest_key(x) for x in records]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("manifest must be nonempty with unique utterance IDs")
    for record in records:
        manifest_source(record)
        if not manifest_target(record).strip() or "hotwords" not in record:
            raise ValueError("each dev record requires reference and gold hotwords (possibly [])")
        if not isinstance(record["hotwords"], list) or not all(isinstance(x, str) and x.strip() for x in record["hotwords"]):
            raise ValueError("hotwords must be a list of nonempty gold phrases")
        if record.get("split", "dev") != "dev":
            raise ValueError("Phase A screening only accepts dev records")
    traces: dict[str, list[dict[str, Any]]] = {}
    for row in trace_rows:
        traces.setdefault(str(row["utt_id"]), []).append(row)
    if set(traces) != set(ids):
        raise ValueError("manifest and trace utterance sets must match exactly")
    for values in traces.values():
        PromptSchedule(values, "raw-dynamic")  # Do not sort away source errors.
    return traces


def validate_control_candidates(records: list[dict[str, Any]], traces: dict[str, list[dict[str, Any]]],
                                source: str) -> None:
    """Reject leaked positives in all-negative/no-hotword controls."""
    if source not in ("all_negative", "no_hotword"):
        return
    for record in records:
        if source == "no_hotword" and record["hotwords"]:
            raise ValueError("no-hotword control has gold hotwords")
        ref = metric_tokens(manifest_target(record), True)
        for refresh in traces[manifest_key(record)]:
            for candidate in refresh["candidates"]:
                for text in [candidate["text"], *candidate.get("aliases", [])]:
                    phrase = metric_tokens(text, True)
                    if phrase and any(ref[i:i + len(phrase)] == phrase for i in range(len(ref) - len(phrase) + 1)):
                        raise ValueError("negative control candidate occurs in reference")


def decode_trial(backend: Any, audio: Any, trace: list[dict[str, Any]], *, k: int,
                 chunk_ms: int, policy: str, rollback_tokens: int = 5,
                 max_rollback_tokens: int = 32, unfixed_chunks: int = 2,
                 allow_length_truncation: bool = False) -> dict[str, Any]:
    """Decode one independent arm; each call freezes one causal candidate snapshot."""
    if chunk_ms <= 0 or len(audio) == 0 or not 0 <= k <= 50:
        raise ValueError("positive chunk size, nonempty audio and K in [0,50] required")
    schedule = PromptSchedule(trace, policy)
    state = BoundedTranscriptState(backend.tokenizer, rollback_tokens, max_rollback_tokens, unfixed_chunks)
    step = round(16 * chunk_ms)
    events = []
    started = time.perf_counter()
    for end in range(step, len(audio) + step, step):
        cutoff = min(len(audio), end)
        cutoff_ms = cutoff / 16  # Never round forward across a retrieval cutoff.
        selected = schedule.at(cutoff_ms)
        context = render_prompt(selected, k)
        prefix, rollback = state.prefix()
        call_started = time.perf_counter()
        decoded = backend.decode_accumulated(audio[:cutoff], context, prefix)
        decode_ms = (time.perf_counter() - call_started) * 1000
        if decoded.prompt_token_count is None or decoded.generated_token_ids is None:
            raise RuntimeError("backend must expose actual prompt/generated token diagnostics")
        length_terminated = decoded.finish_reason == "length"
        if length_terminated and not allow_length_truncation:
            raise RuntimeError(
                "generation hit max_new_tokens at "
                f"audio_cutoff_ms={cutoff_ms:.0f}, k={k}, chunk_ms={chunk_ms}, policy={policy}; "
                "increase it for all arms and rerun"
            )
        revision = state.accept(decoded.raw_text)
        events.append({
            "audio_cutoff_ms": cutoff_ms, "context": context,
            "candidates": list(selected[:k]), "refresh_count": schedule.cursor,
            "context_tokens": len(encode_transcript(backend.tokenizer, context)),
            "prompt_tokens": decoded.prompt_token_count,
            "generated_token_ids": list(decoded.generated_token_ids),
            "transcript_token_ids": list(state.ids), "raw_text": decoded.raw_text,
            "committed_prefix": prefix, "committed_prefix_rewrites": 0,
            "rollback_tokens": rollback, **revision,
            "partial": decoded.text, "decode_ms": decode_ms,
            "length_terminated": length_terminated,
        })
        if cutoff == len(audio):
            break
    elapsed = time.perf_counter() - started
    duration = len(audio) / 16000
    revisions = sum(x["revision_tokens"] for x in events)
    prompt_counts = [x["prompt_tokens"] for x in events]
    return {
        "hypothesis": events[-1]["partial"], "k": k, "prompt_policy": policy,
        "chunk_ms": chunk_ms, "revision_tokens": revisions,
        "revision_rate": revisions * 60 / duration,
        "revision_rate_unit": "canonical_transcript_tokens_per_audio_minute",
        "revision_chars": sum(x["revision_chars"] for x in events),
        "committed_prefix_rewrites": 0,
        "max_rollback_tokens": max(x["rollback_tokens"] for x in events),
        "prompt_token_counts": prompt_counts,
        "prompt_tokens_p50": percentile(prompt_counts, .5),
        "prompt_tokens_p95": percentile(prompt_counts, .95),
        "prompt_tokens_max": max(prompt_counts), "events": events,
        "length_terminated": any(event["length_terminated"] for event in events),
        "length_terminated_events": sum(event["length_terminated"] for event in events),
        "duration_sec": duration, "elapsed_sec": elapsed, "rtf": elapsed / duration,
    }


def parse_args() -> argparse.Namespace:
    """Parse bounded resource and experiment settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--retrieval-trace", required=True)
    parser.add_argument("--trace-metadata", required=True,
                        help="JSON: split=dev, candidate_source, catalog/index/checkpoint SHA256")
    parser.add_argument("--output-dir", required=True, help="new directory; never overwrite a run")
    parser.add_argument("--model", required=True, help="local pinned Qwen checkpoint directory")
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--k", type=int, action="append", dest="ks")
    parser.add_argument("--chunk-ms", type=int, action="append", dest="chunks")
    parser.add_argument("--policy", action="append", dest="policies", choices=POLICIES)
    parser.add_argument("--rollback-tokens", type=int, default=5)
    parser.add_argument("--max-rollback-tokens", type=int, default=32)
    parser.add_argument("--unfixed-chunks", type=int, default=2)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.25)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard-index", type=int, default=0,
                        help="Deterministic utterance shard index for data-parallel runs")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Total deterministic utterance shards")
    parser.add_argument("--allow-length-truncation", action="store_true",
                        help="Record finish_reason=length and continue; keep fail-fast by default")
    return parser.parse_args()


def select_shard(records: list[dict[str, Any]], shard_index: int, num_shards: int) -> list[dict[str, Any]]:
    """Select a deterministic round-robin utterance shard without reordering rows."""
    if num_shards <= 0 or not 0 <= shard_index < num_shards:
        raise ValueError("shard-index must be in [0, num-shards) and num-shards must be positive")
    selected = [record for position, record in enumerate(records) if position % num_shards == shard_index]
    if not selected:
        raise ValueError(f"shard {shard_index}/{num_shards} is empty")
    return selected


def main() -> None:
    """Freeze validated inputs, warm up, then run deterministic shuffled arms."""
    args = parse_args()
    ks, chunks = args.ks or [0, 5, 10, 20, 50], args.chunks or [500, 2000]
    policies = list(dict.fromkeys(args.policies or POLICIES))
    if any(not 0 <= k <= 50 for k in ks) or any(x <= 0 for x in chunks):
        raise ValueError("invalid K or chunk size")
    if not 0 < args.gpu_memory_utilization < 1 or args.max_new_tokens <= 0:
        raise ValueError("invalid engine budget")
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard-index/num-shards")
    BoundedTranscriptState(None, args.rollback_tokens, args.max_rollback_tokens, args.unfixed_chunks)
    all_records = list(_jsonl(Path(args.manifest)))
    records = select_shard(all_records, args.shard_index, args.num_shards)
    selected_ids = {manifest_key(record) for record in records}
    all_trace_rows = list(_jsonl(Path(args.retrieval_trace)))
    trace_rows = [row for row in all_trace_rows if str(row["utt_id"]) in selected_ids]
    traces = validate_inputs(records, trace_rows)
    trace_metadata = json.loads(Path(args.trace_metadata).read_text(encoding="utf-8"))
    if trace_metadata.get("split") != "dev" or trace_metadata.get("candidate_source") not in (
            "retrieved", "oracle_hard_negative", "all_negative", "no_hotword"):
        raise ValueError("trace metadata must identify dev and a supported candidate source")
    for key in ("catalog_sha256", "index_sha256", "checkpoint_sha256"):
        value = trace_metadata.get(key, "")
        if not isinstance(value, str) or len(value) != 64 or any(x not in "0123456789abcdef" for x in value):
            raise ValueError(f"missing/invalid trace provenance: {key}")
    validate_control_candidates(records, traces, trace_metadata["candidate_source"])
    model = Path(args.model)
    model_files = sorted(p for p in model.rglob("*") if p.is_file())
    if not model_files or not any(p.suffix == ".safetensors" for p in model_files):
        raise ValueError("model must be a local checkpoint with safetensors weights")
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError("use a new output directory; partial runs are not silently resumed")
    model_hashes = {str(p.relative_to(model)): sha256(p) for p in model_files}
    code_hashes = {str(p): sha256(p) for root in (Path("asr"), Path("scripts")) for p in sorted(root.rglob("*.py"))}
    pairing = {
        "manifest_sha256": sha256(Path(args.manifest)),
        "retrieval_trace_sha256": sha256(Path(args.retrieval_trace)),
        "shard_index": args.shard_index, "num_shards": args.num_shards,
        "trace_metadata_sha256": sha256(Path(args.trace_metadata)),
        "model_sha256": hashlib.sha256(json.dumps(model_hashes, sort_keys=True).encode()).hexdigest(),
        "code_sha256": hashlib.sha256(json.dumps(code_hashes, sort_keys=True).encode()).hexdigest(),
        "commit_policy": "bounded_text_prefix_v1", "rollback_tokens": args.rollback_tokens,
        "max_rollback_tokens": args.max_rollback_tokens, "unfixed_chunks": args.unfixed_chunks,
        "allow_length_truncation": args.allow_length_truncation,
        "seed": args.seed, "language": args.language,
        "max_new_tokens": args.max_new_tokens, "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enable_prefix_caching": False, "mm_processor_cache_gb": 0,
        "versions": {p: importlib.metadata.version(p) for p in ("qwen-asr", "vllm", "transformers")},
    }
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "resolved_config": vars(args), "ks": ks, "chunks": chunks, "policies": policies,
        "utterance_ids": [manifest_key(record) for record in records],
        "full_utterance_count": len(all_records),
        "pairing": pairing, "trace_metadata": trace_metadata, "model_files": model_hashes,
        "code_files": code_hashes, "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
    }
    (output / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    backend = QwenVLLMBackend.from_pretrained(
        model=args.model, language=args.language, gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len, max_new_tokens=args.max_new_tokens, seed=args.seed,
        enable_prefix_caching=False, mm_processor_cache_gb=0,
    )
    warmup = read_wav_mono_float(manifest_source(records[0]), 16000)[:32000]
    for _ in range(3):
        backend.decode_accumulated(warmup, "", "")
    rng = random.Random(args.seed)
    cells = [(k, chunk, policy) for k in dict.fromkeys(ks) for chunk in dict.fromkeys(chunks)
             for policy in (policies if k else ["raw-dynamic"])]
    writers = {cell: (output / f"prompt_k{cell[0]}_{cell[2]}_{cell[1]}ms.jsonl").open("x", encoding="utf-8") for cell in cells}
    try:
        for record in records:
            utt_id = manifest_key(record)
            audio_sha256 = sha256(Path(manifest_source(record)))
            audio = read_wav_mono_float(manifest_source(record), 16000)
            order = list(cells)
            rng.shuffle(order)
            for k, chunk, policy in order:
                result = decode_trial(backend, audio, traces[utt_id], k=k, chunk_ms=chunk, policy=policy,
                                      rollback_tokens=args.rollback_tokens,
                                      max_rollback_tokens=args.max_rollback_tokens, unfixed_chunks=args.unfixed_chunks,
                                      allow_length_truncation=args.allow_length_truncation)
                result.update(utt_id=utt_id, reference=manifest_target(record), hotwords=record["hotwords"],
                              pairing=pairing, candidate_source=trace_metadata["candidate_source"],
                              audio_sha256=audio_sha256)
                if "boundary_group" in record:
                    result["boundary_group"] = record["boundary_group"]
                writer = writers[(k, chunk, policy)]
                writer.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                writer.flush()
            print(json.dumps({"completed_utt_id": utt_id, "arms": len(cells)}), flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    (output / "COMPLETE").write_text("complete\n", encoding="utf-8")


if __name__ == "__main__":
    main()
