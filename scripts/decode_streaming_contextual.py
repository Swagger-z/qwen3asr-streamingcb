"""Run Qwen3-ASR accumulated-audio streaming with contextual control."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from asr.audio_io import read_wav_mono_float
from asr.backends import QwenVLLMBackend
from asr.config import load_config, require_mapping
from asr.contextual.catalog import HotwordCatalog
from asr.contextual.glclap import AccumulatedAudioRetrievalSession, HotwordEmbeddingIndex
from asr.contextual.injection import GLCLAPCandidateProvider, load_platt_calibrators
from asr.contextual.cross_attention import ContextBiasCrossAttention
from asr.contextual.cross_attention_runtime import TorchCandidateGateRuntime
from asr.contextual.sidecar_checkpoint import load_sidecar_checkpoint
from asr.contextual.session import ContextualSessionConfig, ContextualStreamingSession
from asr.contextual.trace import TraceWriter
from asr.data.manifest import manifest_key, manifest_source, manifest_target


def _jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    """Parse the reproducible contextual decoding CLI."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trace-dir")
    parser.add_argument("--override", action="append", default=[])
    return parser.parse_args()


def main() -> None:
    """Decode every PCM16 WAV record in a JSONL manifest."""

    args = parse_args()
    config = load_config(args.config, args.override)
    backend_cfg = dict(require_mapping(config, "backend"))
    session_cfg = ContextualSessionConfig(**dict(require_mapping(config, "session")))
    feed_step_ms = int(config.get("runtime", {}).get("feed_step_ms", 100))
    model = str(backend_cfg.pop("model", "Qwen/Qwen3-ASR-0.6B"))
    language = backend_cfg.pop("language", None)
    backend = QwenVLLMBackend.from_pretrained(model=model, language=language, **backend_cfg)
    catalog = HotwordCatalog.from_jsonl(args.catalog)
    injection_cfg = dict(config.get("candidate_injection", {}))
    retrieval_runtime = None
    retrieval_index = None
    calibrators = None
    calibrator_hash = ""
    checkpoint_hash = ""
    gate_model = None
    if session_cfg.enable_candidate_injection:
        from asr.contextual.glclap_runtime import build_glclap_runtime

        glclap_config_path = injection_cfg.get("glclap_config")
        retrieval_checkpoint = injection_cfg.get("retrieval_checkpoint")
        index_path = injection_cfg.get("index")
        calibrator_path = injection_cfg.get("calibrator")
        if not all((glclap_config_path, retrieval_checkpoint, index_path, calibrator_path)):
            raise ValueError("candidate injection requires glclap_config, retrieval_checkpoint, index, and calibrator")
        glclap_config = load_config(glclap_config_path)
        retrieval_model, retrieval_runtime, _processor, _payload = build_glclap_runtime(
            glclap_config, checkpoint=retrieval_checkpoint
        )
        retrieval_model.eval()
        retrieval_index = HotwordEmbeddingIndex.load(index_path)
        retrieval_index.to(next(retrieval_model.adapters.parameters()).device)
        calibrators, calibrator_hash = load_platt_calibrators(calibrator_path)
        checkpoint_hash = _sha256(retrieval_checkpoint)
        if session_cfg.enable_cross_attention_gate:
            import torch
            gate_path = injection_cfg.get("gate_checkpoint")
            if not gate_path:
                raise ValueError("cross-attention gate requires gate_checkpoint")
            gate_model = ContextBiasCrossAttention().to(
                next(retrieval_model.adapters.parameters()).device, dtype=torch.float32
            )
            load_sidecar_checkpoint(gate_path, gate_model, {
                "glclap_hash": checkpoint_hash,
                "index_hash": _sha256(index_path),
                "calibrator_hash": calibrator_hash,
            })
            gate_model.eval()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    trace_dir = Path(args.trace_dir) if args.trace_dir else None
    if trace_dir:
        trace_dir.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as writer:
        for record in _jsonl(args.manifest):
            utt_id = manifest_key(record)
            waveform = read_wav_mono_float(manifest_source(record), session_cfg.sample_rate)
            enabled = record.get("hotword_ids") or list(catalog.entries)
            trace = TraceWriter(trace_dir / f"{utt_id}.jsonl") if trace_dir else None
            try:
                candidate_provider = None
                retrieval_session = None
                gate_runtime = None
                if session_cfg.enable_candidate_injection:
                    candidate_provider = GLCLAPCandidateProvider(
                        catalog, calibrators,
                        enter_threshold=float(injection_cfg.get("enter_threshold", session_cfg.enter_threshold)),
                        exit_threshold=float(injection_cfg.get("exit_threshold", session_cfg.exit_threshold)),
                        refresh_ms=int(injection_cfg.get("refresh_ms", 2000)),
                        max_candidates=int(injection_cfg.get("max_candidates", 50)),
                        catalog_hash=_sha256(args.catalog), index_hash=_sha256(injection_cfg["index"]),
                        checkpoint_hash=checkpoint_hash, calibrator_hash=calibrator_hash,
                    )
                    retrieval_session = AccumulatedAudioRetrievalSession(
                        retrieval_runtime, retrieval_index,
                        chunk_size_sec=float(injection_cfg.get("refresh_ms", 2000)) / 1000,
                        sample_rate=session_cfg.sample_rate,
                        top_k=int(injection_cfg.get("max_candidates", 50)),
                    )
                    if gate_model is not None:
                        gate_runtime = TorchCandidateGateRuntime(
                            gate_model, retrieval_runtime.encode_qwen_post_projector_pcm,
                            lambda snapshot: retrieval_index.embeddings_for(snapshot.attention_candidates()),
                            sample_rate=session_cfg.sample_rate,
                            recent_audio_ms=int(injection_cfg.get("recent_audio_ms", 2000)),
                            left_overlap_ms=int(injection_cfg.get("left_overlap_ms", 200)),
                            checkpoint_hash=_sha256(injection_cfg["gate_checkpoint"]),
                        )
                session = ContextualStreamingSession(
                    backend,
                    catalog,
                    session_cfg,
                    enabled_ids=enabled,
                    static_context=str(record.get("context", "")),
                    candidate_provider=candidate_provider,
                    retrieval_session=retrieval_session,
                    candidate_gate_runtime=gate_runtime,
                    trace_writer=trace,
                )
                step_samples = max(1, round(session_cfg.sample_rate * feed_step_ms / 1000))
                started = time.perf_counter()
                partials = []
                for position in range(0, len(waveform), step_samples):
                    result = session.step(waveform[position : position + step_samples])
                    if result.chunk_id >= 0:
                        partials.append(result.partial_text)
                final = session.finish()
                elapsed = time.perf_counter() - started
            finally:
                if trace is not None:
                    trace.close()
            output_record = {
                "utt_id": utt_id,
                "reference": manifest_target(record, required=False),
                "hypothesis": final.partial_text,
                "stable_text": final.stable_text,
                "hotwords": [catalog.entries[item].text for item in enabled],
                "boundary_group": record.get("boundary_group", "unspecified"),
                "duration_sec": len(waveform) / session_cfg.sample_rate,
                "elapsed_sec": elapsed,
                "rtf": elapsed / max(1e-9, len(waveform) / session_cfg.sample_rate),
                "revision_rate": final.debug.get("revision_count_total", 0) / max(1, len(final.stable_text)),
                "partials": partials,
            }
            writer.write(json.dumps(output_record, ensure_ascii=False) + "\n")
            writer.flush()


if __name__ == "__main__":
    main()
