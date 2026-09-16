"""Evaluate the pinned official Qwen3-ASR streaming baseline by chunk size."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from asr.audio_io import read_wav_mono_array
from asr.backends import QwenVLLMBackend
from asr.config import load_config, require_mapping
from asr.data.manifest import manifest_key, manifest_source, manifest_target


def _jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield value


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _longest_common_prefix(left: str, right: str) -> int:
    count = 0
    for left_char, right_char in zip(left, right):
        if left_char != right_char:
            break
        count += 1
    return count


def decode_utterance(
    asr_model: Any,
    waveform: np.ndarray,
    *,
    chunk_ms: int,
    language: str | None,
    unfixed_chunk_num: int,
    unfixed_token_num: int,
    sample_rate: int = 16_000,
) -> dict[str, Any]:
    """Decode one ``[samples]`` waveform and return text plus streaming diagnostics."""

    if chunk_ms <= 0:
        raise ValueError("chunk_ms must be positive")
    chunk_samples = max(1, round(sample_rate * chunk_ms / 1000))
    state = asr_model.init_streaming_state(
        context="",
        language=language,
        unfixed_chunk_num=unfixed_chunk_num,
        unfixed_token_num=unfixed_token_num,
        chunk_size_sec=chunk_ms / 1000,
    )
    events: list[dict[str, Any]] = []
    previous = ""
    rewritten_chars = 0
    first_nonempty_audio_sec: float | None = None
    started = time.perf_counter()

    full_samples = len(waveform) - len(waveform) % chunk_samples
    for start in range(0, full_samples, chunk_samples):
        call_started = time.perf_counter()
        asr_model.streaming_transcribe(waveform[start : start + chunk_samples], state)
        processing_ms = (time.perf_counter() - call_started) * 1000
        current = str(getattr(state, "text", "") or "")
        rewritten_chars += len(previous) - _longest_common_prefix(previous, current)
        cutoff_sec = (start + chunk_samples) / sample_rate
        if current and first_nonempty_audio_sec is None:
            first_nonempty_audio_sec = cutoff_sec
        events.append(
            {
                "kind": "chunk",
                "chunk_id": int(getattr(state, "chunk_id", len(events) + 1)) - 1,
                "audio_cutoff_sec": cutoff_sec,
                "processing_ms": processing_ms,
                "text": current,
            }
        )
        previous = current

    tail = waveform[full_samples:]
    if len(tail):
        asr_model.streaming_transcribe(tail, state)
    finish_started = time.perf_counter()
    asr_model.finish_streaming_transcribe(state)
    finish_ms = (time.perf_counter() - finish_started) * 1000
    final_text = str(getattr(state, "text", "") or "")
    rewritten_chars += len(previous) - _longest_common_prefix(previous, final_text)
    if len(tail):
        if final_text and first_nonempty_audio_sec is None:
            first_nonempty_audio_sec = len(waveform) / sample_rate
        events.append(
            {
                "kind": "tail",
                "chunk_id": int(getattr(state, "chunk_id", len(events) + 1)) - 1,
                "audio_cutoff_sec": len(waveform) / sample_rate,
                "processing_ms": finish_ms,
                "text": final_text,
            }
        )
    elapsed_sec = time.perf_counter() - started
    duration_sec = len(waveform) / sample_rate
    return {
        "hypothesis": final_text,
        "detected_language": str(getattr(state, "language", "") or ""),
        "duration_sec": duration_sec,
        "elapsed_sec": elapsed_sec,
        "rtf": elapsed_sec / max(duration_sec, 1e-9),
        "first_nonempty_audio_sec": first_nonempty_audio_sec,
        "revision_chars": rewritten_chars,
        "revision_chars_per_minute": rewritten_chars / max(duration_sec / 60, 1e-9),
        "chunk_processing_ms": [event["processing_ms"] for event in events],
        "partials": events,
    }


def _write_run_metadata(
    output: Path,
    *,
    args: argparse.Namespace,
    config: Mapping[str, Any],
    model: str,
    chunk_sizes: Sequence[int],
    records: int,
) -> None:
    payload = {
        "task": "qwen3_asr_no_hotword_chunk_baseline",
        "context": "",
        "hotword_count": 0,
        "retriever_enabled": False,
        "token_bias_enabled": False,
        "model": model,
        "manifest": str(Path(args.manifest).resolve()),
        "manifest_sha256": _sha256(args.manifest),
        "config": str(Path(args.config).resolve()),
        "config_sha256": _sha256(args.config),
        "resolved_config": config,
        "chunk_ms": list(chunk_sizes),
        "records": records,
        "git_commit": _git_commit(),
        "versions": {
            package: _version(package)
            for package in ("qwen-asr", "vllm", "transformers", "numpy")
        },
        "python": sys.version,
        "platform": platform.platform(),
    }
    (output / "run.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    """Parse the reproducible no-hotword chunk sweep CLI."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/qwen/chunk_baseline.yaml")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--chunk-ms", type=int, action="append", default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--override", action="append", default=[])
    return parser.parse_args()


def main() -> None:
    """Load Qwen once and decode the same manifest at every configured chunk size."""

    args = parse_args()
    config = load_config(args.config, args.override)
    backend_cfg = dict(require_mapping(config, "backend"))
    streaming_cfg = dict(require_mapping(config, "streaming"))
    experiment_cfg = dict(require_mapping(config, "experiment"))
    model = str(backend_cfg.pop("model", "Qwen/Qwen3-ASR-0.6B"))
    language = backend_cfg.pop("language", None)
    sample_rate = int(streaming_cfg.get("sample_rate", 16_000))
    unfixed_chunk_num = int(streaming_cfg.get("unfixed_chunk_num", 2))
    unfixed_token_num = int(streaming_cfg.get("unfixed_token_num", 5))
    chunk_sizes = args.chunk_ms or [int(value) for value in experiment_cfg["chunk_ms"]]
    if not chunk_sizes or any(value <= 0 for value in chunk_sizes):
        raise ValueError("at least one positive chunk size is required")
    if len(set(chunk_sizes)) != len(chunk_sizes):
        raise ValueError("chunk sizes must be unique")
    records = list(_jsonl(args.manifest))
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")
        records = records[: args.limit]
    if not records:
        raise ValueError("manifest contains no records")

    seen_ids: set[str] = set()
    for index, record in enumerate(records, 1):
        utt_id = manifest_key(record)
        if utt_id in seen_ids:
            raise ValueError(f"manifest record {index}: duplicate utterance id {utt_id!r}")
        seen_ids.add(utt_id)
        if not manifest_target(record).strip():
            raise ValueError(f"manifest record {index}: reference transcript is empty")

    output_dir = Path(args.output_dir)
    destinations = [output_dir / "run.json"] + [
        output_dir / f"chunk_{chunk_ms:04d}ms.jsonl" for chunk_ms in chunk_sizes
    ]
    existing = [str(path) for path in destinations if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "refusing to overwrite existing baseline outputs: " + ", ".join(existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    backend = QwenVLLMBackend.from_pretrained(model=model, language=language, **backend_cfg)
    _write_run_metadata(
        output_dir,
        args=args,
        config=config,
        model=model,
        chunk_sizes=chunk_sizes,
        records=len(records),
    )

    for chunk_ms in chunk_sizes:
        destination = output_dir / f"chunk_{chunk_ms:04d}ms.jsonl"
        with destination.open("w", encoding="utf-8", newline="\n") as writer:
            for index, record in enumerate(records, 1):
                waveform = read_wav_mono_array(manifest_source(record), sample_rate)
                result = decode_utterance(
                    backend.asr_model,
                    waveform,
                    chunk_ms=chunk_ms,
                    language=language,
                    unfixed_chunk_num=unfixed_chunk_num,
                    unfixed_token_num=unfixed_token_num,
                    sample_rate=sample_rate,
                )
                result.update(
                    {
                        "utt_id": manifest_key(record),
                        "reference": manifest_target(record),
                        "chunk_ms": chunk_ms,
                    }
                )
                writer.write(json.dumps(result, ensure_ascii=False) + "\n")
                writer.flush()
                print(f"chunk_ms={chunk_ms} record={index}/{len(records)} utt_id={result['utt_id']}")


if __name__ == "__main__":
    main()
