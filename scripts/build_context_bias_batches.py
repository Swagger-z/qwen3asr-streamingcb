"""Materialize deterministic Stage-B tensor batches from cutoff JSONL.

The existing sidecar trainer consumes one-record tensor batches.  This builder
keeps frozen Qwen/GLCLAP sources outside the training loop and stores variable
length audio examples without padding a large cache.  It currently targets the
AuT residual-fusion route; teacher-forced trie edges can be added without
changing this on-disk contract.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


def _jsonl(path: Path):
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number}: expected object")
                yield value


def _prompt(processor: Any) -> str:
    messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]},
    ]
    base = processor.apply_chat_template(messages, add_generation_prompt=True,
                                          tokenize=False)
    return base + "language Chinese<asr_text>"


def _load_audio(path: str, cutoff_ms: int) -> np.ndarray:
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        raise ValueError(f"{path}: expected 16 kHz, found {sample_rate}")
    count = max(1, min(len(audio), math.ceil(cutoff_ms * 16)))
    return np.asarray(audio[:count], dtype=np.float32)


def _candidate_tensors(snapshot: dict[str, Any] | None, index: Any,
                       positive_ids: set[str]):
    import torch

    candidates = [] if snapshot is None else list(snapshot.get("candidates", ()))
    candidates = candidates[:50]
    if not candidates:
        return (
            torch.empty((1, 0, 512), dtype=torch.float32),
            torch.empty((1, 0, 3), dtype=torch.float32),
            torch.empty((1, 0), dtype=torch.bool),
            torch.empty((1, 0), dtype=torch.float32),
        )
    objects = [SimpleNamespace(id=item["id"], variant=item.get("variant", ""))
               for item in candidates]
    embeddings = index.embeddings_for(objects)
    features = []
    labels = []
    for item in candidates:
        rank = max(1, int(item.get("rank", len(features) + 1)))
        raw_score = float(item.get("raw_score", 0.0))
        # Frozen-trace proxy; replace with the fitted Platt calibrator when its
        # AISHELL-NER dev calibration artifact is available.
        confidence = min(1.0, max(0.0, (raw_score + 1.0) * 0.5))
        features.append((confidence, 1.0 / rank, 0.0))
        labels.append(1.0 if str(item["id"]) in positive_ids else 0.0)
    return (
        torch.from_numpy(embeddings).unsqueeze(0),
        torch.tensor(features, dtype=torch.float32).unsqueeze(0),
        torch.ones((1, len(candidates)), dtype=torch.bool),
        torch.tensor(labels, dtype=torch.float32).unsqueeze(0),
    )


def _labels_and_mask(processor: Any, prompt: str, transcript: str,
                     audio: np.ndarray, hotword_texts: set[str]):
    import torch

    # The audio placeholder expansion depends on waveform length, so tokenize
    # prompt and prompt+transcript separately to locate the exact prefix.
    full = processor(text=[prompt + transcript], audio=[audio],
                     return_tensors="pt", padding=True)
    prefix = processor(text=[prompt], audio=[audio], return_tensors="pt",
                       padding=True)
    input_ids = full["input_ids"]
    labels = input_ids.clone()
    prompt_tokens = int(prefix["input_ids"].shape[1])
    labels[:, :prompt_tokens] = -100
    # ``non_hotword_mask`` indexes logits, while labels are shifted left by one
    # inside the trainer.  Thus a transcript token at input position p is
    # controlled by logit position p-1.
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    mask[:, :-1] = labels[:, 1:] != -100
    transcript_ids = processor.tokenizer(
        transcript, add_special_tokens=False, return_offsets_mapping=True
    )
    offsets = transcript_ids.get("offset_mapping", ())
    expected = input_ids.shape[1] - prompt_tokens
    # Fail closed: when tokenizer context changes token boundaries, retain KL on
    # every visible token instead of excluding an unrelated span.
    if len(offsets) == expected:
        for hotword in sorted({item for item in hotword_texts if item},
                              key=len, reverse=True):
            start = transcript.find(hotword)
            while start >= 0:
                end = start + len(hotword)
                for token_index, (begin, finish) in enumerate(offsets):
                    if begin < end and finish > start:
                        input_position = prompt_tokens + token_index
                        if input_position:
                            mask[:, input_position - 1] = False
                start = transcript.find(hotword, start + 1)
    return full, labels, mask, prompt_tokens


def _teacher_forced_trie_edges(processor: Any, input_ids: Any, labels: Any,
                               prompt_tokens: int, snapshot: dict[str, Any],
                               positive_ids: set[str]):
    """Build transcript-only ``[N,4]`` edges for gated-trie training.

    Each edge is ``(batch, logit_position, candidate, next_token)``.  Candidate
    tokens are matched only against the visible transcript suffix, never the
    chat prompt or audio placeholders.
    """
    import torch

    transcript_ids = input_ids[0, prompt_tokens:].tolist()
    edges: list[tuple[int, int, int, int]] = []
    weights: list[float] = []
    for candidate_index, candidate in enumerate(snapshot.get("candidates", ())[:50]):
        if str(candidate.get("id", "")) not in positive_ids:
            continue
        token_ids = processor.tokenizer(
            str(candidate.get("variant", candidate.get("text", ""))),
            add_special_tokens=False,
        )["input_ids"]
        if not token_ids or len(token_ids) > len(transcript_ids):
            continue
        raw_score = float(candidate.get("raw_score", 0.0))
        confidence = min(1.0, max(0.0, (raw_score + 1.0) * 0.5))
        for begin in range(len(transcript_ids) - len(token_ids) + 1):
            if transcript_ids[begin:begin + len(token_ids)] != token_ids:
                continue
            for relative, token in enumerate(token_ids):
                input_position = prompt_tokens + begin + relative
                logit_position = input_position - 1
                if logit_position < 0 or labels[0, input_position].item() == -100:
                    continue
                edges.append((0, logit_position, candidate_index, int(token)))
                weights.append(confidence)
    return (torch.tensor(edges, dtype=torch.long) if edges else
            torch.empty((0, 4), dtype=torch.long),
            torch.tensor(weights, dtype=torch.float32))


def build_record(example: dict[str, Any], processor: Any, index: Any,
                 *, include_trie_edges: bool = False) -> dict[str, Any]:
    import torch

    audio = _load_audio(str(example["audio"]), int(example["audio_cutoff_ms"]))
    transcript = str(example.get("visible_transcript", ""))
    if not transcript:
        raise ValueError(f"{example.get('utt_id')}: empty visible transcript")
    positive_ids = {str(item) for item in example.get("target_hotword_ids", ())}
    snapshot = example.get("candidate_snapshot") or {}
    hotword_texts = {
        str(item.get("text", item.get("variant", "")))
        for item in snapshot.get("candidates", ())
        if str(item.get("id", "")) in positive_ids
    }
    prompt = _prompt(processor)
    qwen_inputs, labels, non_hotword_mask, prompt_tokens = _labels_and_mask(
        processor, prompt, transcript, audio, hotword_texts)
    qwen_inputs["labels"] = labels
    if "input_features" in qwen_inputs:
        qwen_inputs["input_features"] = qwen_inputs["input_features"].to(
            dtype=torch.bfloat16)
    embeddings, features, context_mask, candidate_labels = _candidate_tensors(
        example.get("candidate_snapshot"), index, positive_ids)
    # Approximately newest 2 s plus 200 ms; wrapper clamps to actual frame count.
    result = {
        "utt_id": str(example["utt_id"]),
        "audio_cutoff_ms": int(example["audio_cutoff_ms"]),
        "qwen_inputs": {key: value for key, value in qwen_inputs.items()
                        if hasattr(value, "shape")},
        "context_embeddings": embeddings,
        "context_features": features,
        "context_mask": context_mask,
        "candidate_labels": candidate_labels,
        "non_hotword_mask": non_hotword_mask,
        "recent_frame_count": 32,
    }
    if include_trie_edges:
        edges, weights = _teacher_forced_trie_edges(
            processor, qwen_inputs["input_ids"], labels, prompt_tokens, snapshot,
            positive_ids,
        )
        result["trie_edge_schema"] = "transcript_teacher_forced_v1"
        result["trie_edges"] = edges
        result["trie_weights"] = weights
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoffs", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="/data/zhengjie/resources/pretrain_models/Qwen3-ASR-0.6B")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--require-candidates", action="store_true")
    parser.add_argument("--include-trie-edges", action="store_true",
                        help="Add transcript-only teacher-forced edges for gated-trie training")
    return parser.parse_args()


def main() -> None:
    import torch
    from asr.contextual.glclap import HotwordEmbeddingIndex
    from qwen_asr.inference.qwen3_asr import Qwen3ASRProcessor

    args = parse_args()
    processor = Qwen3ASRProcessor.from_pretrained(args.model,
                                                   fix_mistral_regex=True)
    index = HotwordEmbeddingIndex.load(args.index)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    skipped_empty = 0
    for example in _jsonl(Path(args.cutoffs)):
        if args.require_candidates and not example.get("candidate_snapshot"):
            continue
        try:
            records.append(build_record(example, processor, index,
                                        include_trie_edges=args.include_trie_edges))
        except ValueError as exc:
            if "empty visible transcript" in str(exc):
                skipped_empty += 1
                continue
            raise
        if args.limit and len(records) >= args.limit:
            break
    torch.save(records, output)
    report = {"records": len(records), "skipped_empty": skipped_empty,
              "cutoffs": str(Path(args.cutoffs)), "index": str(Path(args.index)),
              "format_version": "context-bias-tensor-batches-v1"}
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
