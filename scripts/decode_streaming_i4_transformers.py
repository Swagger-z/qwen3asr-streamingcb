"""Paired accumulated-audio Transformers I0/I4 streaming evaluation.

Each refresh re-feeds all audio seen so far and appends only after a bounded,
stable transcript prefix. Candidate tensors come from the latest frozen
retrieval snapshot whose cutoff does not exceed the audio cutoff.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from asr.contextual.cross_attention import ContextBiasCrossAttention
from asr.contextual.injection import load_platt_calibrators
from asr.contextual.glclap import HotwordEmbeddingIndex
from asr.contextual.glclap_model import load_qwen_transformers
from asr.contextual.sidecar_checkpoint import load_sidecar_checkpoint
from asr.contextual.transformers_fusion import Qwen3ASRContextBiasForConditionalGeneration
from asr.eval.prompt_experiment import BoundedTranscriptState
from scripts.build_context_bias_batches import _candidate_tensors, _prompt
from scripts.evaluate_transformers_i4 import _decode, _jsonl, _summary


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_trace(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load a frozen retrieval trace, rejecting duplicate or unsorted cutoffs."""
    result: dict[str, list[dict[str, Any]]] = {}
    seen: set[tuple[str, int]] = set()
    for snapshot in _jsonl(path):
        utt_id = str(snapshot.get("utt_id", ""))
        cutoff = int(snapshot.get("audio_cutoff_ms", -1))
        if not utt_id or cutoff < 0:
            raise ValueError("every frozen snapshot needs utt_id and nonnegative cutoff")
        key = (utt_id, cutoff)
        if key in seen:
            raise ValueError(f"duplicate frozen retrieval snapshot: {key}")
        seen.add(key)
        result.setdefault(utt_id, []).append(snapshot)
    for utt_id, snapshots in result.items():
        snapshots.sort(key=lambda item: int(item["audio_cutoff_ms"]))
        if any(len(item.get("candidates", ())) > 50 for item in snapshots):
            raise ValueError(f"{utt_id}: frozen trace contains more than Top-50")
    return result


def latest_snapshot(snapshots: list[dict[str, Any]], cutoff_ms: int) -> dict[str, Any] | None:
    """Return the newest request-local snapshot available at this audio time."""
    eligible = [item for item in snapshots if int(item["audio_cutoff_ms"]) <= cutoff_ms]
    return eligible[-1] if eligible else None


def _load_waveform(path: str) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        raise ValueError(f"{path}: expected 16 kHz, found {sample_rate}")
    return np.asarray(audio, dtype=np.float32), sample_rate


def _cutoffs(duration_ms: int, chunk_ms: int) -> list[int]:
    if duration_ms <= 0 or chunk_ms <= 0:
        raise ValueError("audio duration and chunk size must be positive")
    values = list(range(chunk_ms, duration_ms, chunk_ms))
    return values + [duration_ms]


def _positive_texts(row: dict[str, Any]) -> list[str]:
    return list(dict.fromkeys(
        str(entity["text"]) for entity in row.get("entities", ()) if entity.get("text")
    ))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--retrieval-trace", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--sidecar", required=True)
    parser.add_argument("--calibrator", required=True,
                        help="Platt calibrator used when the sidecar was trained")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--chunk-ms", type=int, choices=(500, 2000), required=True)
    parser.add_argument("--recent-window-ms", type=int, default=2200)
    parser.add_argument("--rollback-tokens", type=int, default=5)
    parser.add_argument("--max-rollback-tokens", type=int, default=32)
    parser.add_argument("--unfixed-chunks", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--verify-k0-parity", action="store_true")
    parser.add_argument("--resume", action="store_true")
    for name in ("qwen-hash", "glclap-hash", "sidecar-index-hash",
                 "sidecar-catalog-hash", "evaluation-index-hash",
                 "evaluation-catalog-hash", "calibrator-hash", "tokenizer-hash"):
        parser.add_argument(f"--{name}", required=True)
    return parser.parse_args()


def main() -> None:
    """Run paired refresh-by-refresh decoding and write per-utterance traces."""
    import torch

    args = parse_args()
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("require 0 <= shard-index < num-shards")
    paths = {name: Path(getattr(args, name.replace("-", "_"))).resolve()
             for name in ("manifest", "retrieval_trace", "index", "sidecar", "calibrator")}
    output = Path(args.output).resolve()
    run_path = output.with_suffix(output.suffix + ".run.json")
    if (output.exists() or run_path.exists()) and not args.resume:
        raise FileExistsError(f"run artifacts exist; use --resume: {output}")
    if args.resume and output.exists() and not run_path.exists():
        raise ValueError("resume output is missing its run manifest")
    if _sha256(paths["index"]) != args.evaluation_index_hash:
        raise ValueError("index hash differs from the frozen evaluation configuration")
    run_manifest = {
        "format_version": "transformers-i4-streaming-run-v1",
        "inputs": {name: {"path": str(path), "sha256": _sha256(path)}
                   for name, path in paths.items()},
        "chunk_ms": args.chunk_ms, "recent_window_ms": args.recent_window_ms,
        "rollback_tokens": args.rollback_tokens,
        "max_rollback_tokens": args.max_rollback_tokens,
        "unfixed_chunks": args.unfixed_chunks,
        "max_new_tokens": args.max_new_tokens,
        "num_shards": args.num_shards, "shard_index": args.shard_index,
        "hashes": {name: getattr(args, name) for name in (
            "qwen_hash", "glclap_hash", "sidecar_index_hash",
            "sidecar_catalog_hash", "evaluation_index_hash",
            "evaluation_catalog_hash", "calibrator_hash", "tokenizer_hash",
        )},
    }
    if run_path.exists():
        if json.loads(run_path.read_text(encoding="utf-8")) != run_manifest:
            raise ValueError("resume run manifest differs from requested configuration")
    else:
        run_path.parent.mkdir(parents=True, exist_ok=True)
        run_path.write_text(
            json.dumps(run_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    model, processor = load_qwen_transformers(
        args.model, torch_dtype=torch.bfloat16, device_map="auto")
    model_device = next(model.parameters()).device
    sidecar = ContextBiasCrossAttention().to(model_device, dtype=torch.bfloat16).eval()
    metadata = load_sidecar_checkpoint(args.sidecar, sidecar, {
        "qwen_hash": args.qwen_hash, "glclap_hash": args.glclap_hash,
        "index_hash": args.sidecar_index_hash, "calibrator_hash": args.calibrator_hash,
        "tokenizer_hash": args.tokenizer_hash, "catalog_hash": args.sidecar_catalog_hash,
    })
    calibrators, loaded_calibrator_hash = load_platt_calibrators(paths["calibrator"])
    if loaded_calibrator_hash != args.calibrator_hash:
        raise ValueError("calibrator file hash differs from --calibrator-hash")
    wrapper = Qwen3ASRContextBiasForConditionalGeneration(model, sidecar).eval()
    index = HotwordEmbeddingIndex.load(args.index)
    trace = load_trace(paths["retrieval_trace"])
    for snapshots in trace.values():
        for snapshot in snapshots:
            if snapshot.get("index_hash") != args.evaluation_index_hash:
                raise ValueError("retrieval trace/index hash mismatch")
            if snapshot.get("catalog_hash") != args.evaluation_catalog_hash:
                raise ValueError("retrieval trace/catalog hash mismatch")
    base_prompt = _prompt(processor)
    output.parent.mkdir(parents=True, exist_ok=True)
    results = list(_jsonl(output)) if output.exists() else []
    completed = {str(row["utt_id"]) for row in results}
    if len(completed) != len(results):
        raise ValueError("resume output contains duplicate utterance IDs")
    parity_checked = False
    with output.open("a" if output.exists() else "w", encoding="utf-8") as writer:
        for input_index, row in enumerate(_jsonl(paths["manifest"])):
            if input_index % args.num_shards != args.shard_index:
                continue
            utt_id = str(row.get("utt_id", row.get("key", "")))
            if not utt_id:
                raise ValueError("manifest row is missing utt_id/key")
            if utt_id in completed:
                continue
            audio_path = str(row.get("audio", row.get("source", "")))
            audio, sample_rate = _load_waveform(audio_path)
            duration_ms = int(math.ceil(len(audio) * 1000 / sample_rate))
            snapshots = trace.get(utt_id, [])
            states = {
                arm: BoundedTranscriptState(
                    processor.tokenizer, args.rollback_tokens,
                    args.max_rollback_tokens, args.unfixed_chunks,
                ) for arm in ("i0", "i4")
            }
            refreshes: list[dict[str, Any]] = []
            arm_seconds = {"i0": 0.0, "i4": 0.0}
            for cutoff_ms in _cutoffs(duration_ms, args.chunk_ms):
                waveform = audio[:max(1, min(len(audio), math.ceil(cutoff_ms * 16)))]
                snapshot = latest_snapshot(snapshots, cutoff_ms)
                arm_outputs: dict[str, str] = {}
                diagnostics: dict[str, Any] = {}
                for arm in ("i0", "i4"):
                    prefix, rollback = states[arm].prefix()
                    inputs = processor(
                        text=[base_prompt + prefix], audio=[waveform],
                        return_tensors="pt", padding=True,
                    ).to(model_device).to(model.dtype)
                    started = time.perf_counter()
                    if arm == "i0" or snapshot is None or not snapshot.get("candidates"):
                        generated = model.generate(
                            **inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
                    else:
                        supervision = {
                            str(item["id"]): {"state": "negative"}
                            for item in snapshot["candidates"][:50]
                        }
                        embeddings, features, mask, _, _, _ = _candidate_tensors(
                            snapshot, index, supervision, cutoff_ms,
                            calibrators=calibrators,
                            language=str(row.get("language", "zh")),
                        )
                        generated = wrapper.generate(
                            **inputs,
                            context_embeddings=embeddings.to(model_device, dtype=model.dtype),
                            context_features=features.to(model_device, dtype=model.dtype),
                            context_mask=mask.to(model_device),
                            recent_window_ms=args.recent_window_ms,
                            audio_duration_ms=cutoff_ms,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=False,
                        )
                    elapsed = time.perf_counter() - started
                    arm_seconds[arm] += elapsed
                    continuation = _decode(processor, generated, inputs["input_ids"].shape[1])
                    raw = prefix + continuation
                    revisions = states[arm].accept(raw)
                    arm_outputs[arm] = raw
                    diagnostics[arm] = {
                        "prefix": prefix, "rollback_tokens": rollback,
                        **revisions, "decode_sec": elapsed,
                    }
                context_output = wrapper.last_context_output
                if args.verify_k0_parity and not parity_checked:
                    plain = model.generate(
                        **inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
                    empty = wrapper.generate(
                        **inputs, context_embeddings=None, max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                    )
                    plain_text = _decode(processor, plain, inputs["input_ids"].shape[1])
                    empty_text = _decode(processor, empty, inputs["input_ids"].shape[1])
                    if empty_text != plain_text:
                        raise RuntimeError("K=0 wrapper output differs from baseline")
                    parity_checked = True
                refreshes.append({
                    "audio_cutoff_ms": cutoff_ms,
                    "snapshot_cutoff_ms": (int(snapshot["audio_cutoff_ms"])
                                            if snapshot is not None else None),
                    "candidate_count": (len(snapshot.get("candidates", ()))
                                        if snapshot is not None else 0),
                    "i0": arm_outputs["i0"], "i4": arm_outputs["i4"],
                    "i0_diagnostics": diagnostics["i0"],
                    "i4_diagnostics": diagnostics["i4"],
                    "residual_norm": (float(context_output.residual_norm.mean().cpu())
                                      if context_output is not None else None),
                })
            result = {
                "utt_id": utt_id,
                "reference": str(row.get("text", row.get("target", ""))),
                "positive_hotwords": _positive_texts(row),
                "i0": states["i0"].raw, "i4": states["i4"].raw,
                "i0_sec": arm_seconds["i0"], "i4_sec": arm_seconds["i4"],
                "duration_sec": duration_ms / 1000.0,
                "refreshes": refreshes,
            }
            writer.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
            writer.flush()
            results.append(result)
            completed.add(utt_id)
            if args.limit and len(results) >= args.limit:
                break
    summary = _summary(results)
    total_audio = sum(row["duration_sec"] for row in results)
    summary.update({
        "diagnostic_scope": "transformers_accumulated_audio_streaming",
        "chunk_ms": args.chunk_ms,
        "recent_window_ms": args.recent_window_ms,
        "num_shards": args.num_shards, "shard_index": args.shard_index,
        "manifest_sha256": _sha256(paths["manifest"]),
        "retrieval_trace_sha256": _sha256(paths["retrieval_trace"]),
        "index_sha256": _sha256(paths["index"]),
        "sidecar_sha256": _sha256(paths["sidecar"]),
        "checkpoint_format": metadata.format_version,
        "i0_rtf": sum(row["i0_sec"] for row in results) / total_audio,
        "i4_rtf": sum(row["i4_sec"] for row in results) / total_audio,
        "revision_chars_i0": sum(
            refresh["i0_diagnostics"]["revision_chars"]
            for row in results for refresh in row["refreshes"]),
        "revision_chars_i4": sum(
            refresh["i4_diagnostics"]["revision_chars"]
            for row in results for refresh in row["refreshes"]),
        "max_rollback_i0": max(
            refresh["i0_diagnostics"]["rollback_tokens"]
            for row in results for refresh in row["refreshes"]),
        "max_rollback_i4": max(
            refresh["i4_diagnostics"]["rollback_tokens"]
            for row in results for refresh in row["refreshes"]),
    })
    output.with_suffix(output.suffix + ".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
