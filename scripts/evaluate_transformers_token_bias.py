"""Paired offline I0/I2/I3 evaluation on fixed AISHELL-NER candidates.

I2 applies calibrated request-local token-trie bonuses.  I3 first predicts one
candidate gate from frozen AuT and GLCLAP features, then applies the same trie.
Neither route writes hotwords into the Qwen prompt or modifies installed model
code.  This entrypoint is intentionally full-utterance/offline; streaming
refresh experiments use a different protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Iterable

from asr.contextual.catalog import HotwordCatalog
from asr.contextual.cross_attention import ContextBiasCrossAttention
from asr.contextual.glclap import HotwordEmbeddingIndex
from asr.contextual.glclap_model import load_qwen_transformers
from asr.contextual.injection import load_platt_calibrators
from asr.contextual.sidecar_checkpoint import load_sidecar_checkpoint
from asr.contextual.token_bias import SparseTokenBias, TransformersTokenTrieLogitsProcessor
from asr.contextual.transformers_fusion import Qwen3ASRContextBiasForConditionalGeneration
from asr.eval.contextual_metrics import edit_distance
from asr.eval.paper_metrics import partitioned_error_counts
from asr.eval.wer_cer import NORMALIZATION_VERSION, normalize_asr_text
from scripts.build_context_bias_batches import (
    _calibrated_confidence,
    _candidate_tensors,
    _load_audio,
    _prompt,
)
from scripts.evaluate_injection_guardrails import paired_ratio_ci


class _TokenizerWithoutSpecials:
    """Expose the trie tokenizer contract without BOS/EOS injection."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def encode(self, text: str) -> list[int]:
        """Encode one trie spelling without model control tokens."""
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def decode(self, token_ids: Iterable[int]) -> str:
        """Decode token IDs through the wrapped tokenizer."""
        return str(self.tokenizer.decode(list(token_ids)))


def _jsonl(path: Path):
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected object")
            yield row


def load_final_snapshots(path: Path) -> dict[str, dict[str, Any]]:
    """Load the latest frozen retrieval snapshot for every utterance."""
    result: dict[str, dict[str, Any]] = {}
    for row in _jsonl(path):
        utt_id = str(row.get("utt_id", ""))
        if not utt_id:
            raise ValueError(f"{path}: retrieval snapshot lacks utt_id")
        previous = result.get(utt_id)
        order = (int(row.get("audio_cutoff_ms", 0)), int(row.get("snapshot_version", 0)))
        previous_order = ((int(previous.get("audio_cutoff_ms", 0)),
                           int(previous.get("snapshot_version", 0))) if previous else (-1, -1))
        if order >= previous_order:
            result[utt_id] = row
    return result


def _audio_duration_ms(path: str) -> int:
    import soundfile as sf

    info = sf.info(path)
    if info.samplerate <= 0:
        raise ValueError(f"{path}: invalid sample rate")
    return max(1, round(info.frames * 1000 / info.samplerate))


def _retrieved_candidates(row: dict[str, Any]) -> list[dict[str, Any]]:
    snapshot = row.get("candidate_snapshot") or {}
    candidates = snapshot.get("candidates", row.get("candidates", ()))
    return [dict(item) for item in candidates]


def _positive_ids(row: dict[str, Any]) -> list[str]:
    values = row.get("oracle_positive_ids") or row.get("target_hotword_ids") or ()
    result = [str(value) for value in values if str(value)]
    if not result:
        result = [str(item.get("hotword_id", item.get("id", "")))
                  for item in row.get("entities", ())]
    return list(dict.fromkeys(value for value in result if value))


def _positive_texts(row: dict[str, Any], catalog: HotwordCatalog) -> list[str]:
    values = row.get("oracle_positive_texts") or row.get("hotwords") or ()
    result = [str(value) for value in values if str(value)]
    if not result:
        result = [str(item.get("text", "")) for item in row.get("entities", ())]
    if not result:
        result = [catalog.entries[value].text for value in _positive_ids(row)
                  if value in catalog.entries]
    return list(dict.fromkeys(value for value in result if value))


def select_candidates(row: dict[str, Any], catalog: HotwordCatalog, source: str,
                      top_k: int) -> list[dict[str, Any]]:
    """Select fixed retrieved or oracle-plus-negative candidates."""
    if not 0 <= top_k <= 50:
        raise ValueError("top_k must be in [0,50]")
    if top_k == 0:
        return []
    retrieved = _retrieved_candidates(row)
    if source == "retrieved":
        selected = retrieved
    elif source == "oracle":
        positives = _positive_ids(row)
        if len(positives) > top_k:
            raise ValueError(f"{len(positives)} oracle entities exceed top_k={top_k}")
        absent = [value for value in positives if value not in catalog.entries]
        if absent:
            raise ValueError(f"oracle entities absent from catalog: {absent[:5]}")
        selected = [{
            "id": value,
            "text": catalog.entries[value].text,
            "variant": catalog.entries[value].text,
            "raw_score": 1.0,
            "calibrated_confidence": 1.0,
        } for value in positives]
        used = set(positives)
        for item in retrieved:
            hotword_id = str(item.get("id", ""))
            if hotword_id and hotword_id not in used and hotword_id in catalog.entries:
                selected.append(item)
                used.add(hotword_id)
                if len(selected) == top_k:
                    break
        # Stable fill is independent of ASR output and therefore cannot leak
        # recognition errors into the oracle condition.
        if len(selected) < top_k:
            stable_ids = sorted(
                (value for value in catalog.entries if value not in used),
                key=lambda value: hashlib.sha256(
                    f"42:{row.get('utt_id', row.get('key', ''))}:{value}".encode()).hexdigest(),
            )
            selected.extend({
                "id": value,
                "text": catalog.entries[value].text,
                "variant": catalog.entries[value].text,
                "raw_score": -1.0,
                "calibrated_confidence": 0.0,
            } for value in stable_ids[:top_k - len(selected)])
    else:
        raise ValueError(f"unknown candidate source: {source}")
    result = []
    seen: set[str] = set()
    for item in selected:
        hotword_id = str(item.get("id", ""))
        if not hotword_id or hotword_id in seen or hotword_id not in catalog.entries:
            continue
        seen.add(hotword_id)
        value = dict(item)
        value.setdefault("text", catalog.entries[hotword_id].text)
        value.setdefault("variant", value["text"])
        value["rank"] = len(result) + 1
        result.append(value)
        if len(result) == top_k:
            break
    if len(result) != top_k:
        raise ValueError(f"{source} condition only contains {len(result)}/{top_k} candidates")
    return result


def _decode(processor: Any, generated: Any, prompt_tokens: int) -> str:
    sequences = getattr(generated, "sequences", generated)
    return processor.batch_decode(
        sequences[:, prompt_tokens:], skip_special_tokens=True,
        clean_up_tokenization_spaces=False)[0]


def _paired_summary(rows: list[dict[str, Any]], method: str,
                    candidate_source: str) -> dict[str, Any]:
    if not rows:
        raise ValueError("at least one paired evaluation row is required")
    totals = {key: 0 for key in (
        "ref", "i0", "biased", "biased_ref", "i0_biased", "method_biased",
        "unbiased_ref", "i0_unbiased", "method_unbiased")}
    cer_pairs = []
    bcer_pairs = []
    gold_occurrences = recall_i0 = recall_method = 0
    predicted_candidates = true_candidate_hits = 0
    effective_rows = 0
    effective = {key: 0 for key in (
        "ref", "i0", "method", "biased_ref", "i0_biased", "method_biased")}
    for row in rows:
        reference = normalize_asr_text(row["reference"], "zh")
        baseline = normalize_asr_text(row["i0"], "zh")
        biased = normalize_asr_text(row[method], "zh")
        error_i0 = edit_distance(list(reference), list(baseline))
        error_method = edit_distance(list(reference), list(biased))
        totals["ref"] += len(reference)
        totals["i0"] += error_i0
        totals["biased"] += error_method
        cer_pairs.append((error_i0, error_method, len(reference)))
        hotwords = [normalize_asr_text(value, "zh") for value in row["positive_hotwords"]]
        c0 = partitioned_error_counts(reference, baseline, hotwords, character=True)
        cm = partitioned_error_counts(reference, biased, hotwords, character=True)
        totals["biased_ref"] += c0["biased_ref"]
        totals["unbiased_ref"] += c0["unbiased_ref"]
        totals["i0_biased"] += c0["biased_errors"]
        totals["method_biased"] += cm["biased_errors"]
        totals["i0_unbiased"] += c0["unbiased_errors"]
        totals["method_unbiased"] += cm["unbiased_errors"]
        bcer_pairs.append((c0["biased_errors"], cm["biased_errors"], c0["biased_ref"]))
        missing_i0 = False
        for word in hotwords:
            gold_occurrences += 1
            found_i0 = word in baseline
            recall_i0 += found_i0
            recall_method += word in biased
            missing_i0 |= not found_i0
        candidate_texts = [normalize_asr_text(value, "zh") for value in row["candidate_texts"]]
        for value in candidate_texts:
            if value and value in biased:
                predicted_candidates += 1
                true_candidate_hits += value in hotwords
        if missing_i0 and any(value in set(row["candidate_ids"])
                              for value in row["positive_ids"]):
            effective_rows += 1
            effective["ref"] += len(reference)
            effective["i0"] += error_i0
            effective["method"] += error_method
            effective["biased_ref"] += c0["biased_ref"]
            effective["i0_biased"] += c0["biased_errors"]
            effective["method_biased"] += cm["biased_errors"]
    cer_delta, cer_ci = paired_ratio_ci(cer_pairs)
    bcer_delta, bcer_ci = paired_ratio_ci(bcer_pairs)
    recall_value = recall_method / gold_occurrences if gold_occurrences else None
    precision_value = true_candidate_hits / predicted_candidates if predicted_candidates else None
    f1 = (2 * precision_value * recall_value / (precision_value + recall_value)
          if precision_value is not None and recall_value is not None
          and precision_value + recall_value else None)
    return {
        "records": len(rows), "method": method, "candidate_source": candidate_source,
        "normalization": NORMALIZATION_VERSION, "reference_chars": totals["ref"],
        "cer_i0": totals["i0"] / totals["ref"],
        f"cer_{method}": totals["biased"] / totals["ref"],
        f"cer_delta_{method}_minus_i0": cer_delta, "cer_delta_ci95": cer_ci,
        "biased_reference_chars": totals["biased_ref"],
        "bcer_i0": totals["i0_biased"] / totals["biased_ref"] if totals["biased_ref"] else None,
        f"bcer_{method}": (totals["method_biased"] / totals["biased_ref"]
                            if totals["biased_ref"] else None),
        f"bcer_delta_{method}_minus_i0": bcer_delta if totals["biased_ref"] else None,
        "bcer_delta_ci95": bcer_ci,
        "ucer_i0": (totals["i0_unbiased"] / totals["unbiased_ref"]
                    if totals["unbiased_ref"] else None),
        f"ucer_{method}": (totals["method_unbiased"] / totals["unbiased_ref"]
                            if totals["unbiased_ref"] else None),
        "hotword_occurrences": gold_occurrences,
        "hotword_recall_i0": recall_i0 / gold_occurrences if gold_occurrences else None,
        f"hotword_recall_{method}": recall_value,
        f"candidate_term_precision_{method}": precision_value,
        f"candidate_term_f1_{method}": f1,
        "effective_i0_error_and_gold_in_topk_records": effective_rows,
        "effective_cer_i0": (effective["i0"] / effective["ref"]
                             if effective["ref"] else None),
        f"effective_cer_{method}": (effective["method"] / effective["ref"]
                                     if effective["ref"] else None),
        "effective_bcer_i0": (effective["i0_biased"] / effective["biased_ref"]
                              if effective["biased_ref"] else None),
        f"effective_bcer_{method}": (
            effective["method_biased"] / effective["biased_ref"]
            if effective["biased_ref"] else None),
        "changed_records": sum(row["i0"] != row[method] for row in rows),
        "mean_i0_sec": sum(row["i0_sec"] for row in rows) / len(rows),
        f"mean_{method}_sec": sum(row[f"{method}_sec"] for row in rows) / len(rows),
        "diagnostic_scope": "full_utterance_transformers_offline_token_bias",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--retrieval-trace",
                        help="Optional refresh trace; latest snapshot per utterance is used")
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--index", help="Required for I3 candidate embeddings")
    parser.add_argument("--calibrator", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", choices=("i2", "i3"), required=True)
    parser.add_argument("--candidate-source", choices=("oracle", "retrieved"), required=True)
    parser.add_argument("--sidecar", help="Required for I3; must be a gated_trie checkpoint")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--base-bonus", type=float, default=2.0)
    parser.add_argument("--max-bonus", type=float, default=4.0)
    parser.add_argument("--recent-window-ms", type=int, default=2200)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    for name in ("qwen-hash", "glclap-hash", "index-hash", "calibrator-hash",
                 "tokenizer-hash", "catalog-hash"):
        parser.add_argument(f"--{name}", default="")
    return parser.parse_args()


def main() -> None:
    """Run paired I0 and I2/I3 full-utterance decoding."""
    import torch
    from transformers import LogitsProcessorList

    args = parse_args()
    if not 0 <= args.top_k <= 50:
        raise ValueError("--top-k must be in [0,50]")
    if not 0 <= args.base_bonus <= 4 or not 0 <= args.max_bonus <= 4:
        raise ValueError("bonus values must be in [0,4]")
    if args.method == "i3" and not args.sidecar:
        raise ValueError("--sidecar is required for I3")
    if args.method == "i3" and not args.index:
        raise ValueError("--index is required for I3")
    model, processor = load_qwen_transformers(
        args.model, torch_dtype=torch.bfloat16, device_map="auto")
    model_device = next(model.parameters()).device
    catalog = HotwordCatalog.from_jsonl(args.catalog)
    index = HotwordEmbeddingIndex.load(args.index) if args.index else None
    calibrators, calibrator_file_hash = load_platt_calibrators(args.calibrator)
    tokenizer = _TokenizerWithoutSpecials(processor.tokenizer)
    gate_wrapper = None
    metadata = None
    if args.method == "i3":
        sidecar = ContextBiasCrossAttention().to(model_device, dtype=torch.bfloat16).eval()
        metadata = load_sidecar_checkpoint(args.sidecar, sidecar, {
            "qwen_hash": args.qwen_hash, "glclap_hash": args.glclap_hash,
            "index_hash": args.index_hash, "calibrator_hash": args.calibrator_hash,
            "tokenizer_hash": args.tokenizer_hash, "catalog_hash": args.catalog_hash,
        })
        if metadata.architecture != "gated_trie":
            raise RuntimeError(f"I3 requires gated_trie checkpoint, found {metadata.architecture}")
        gate_wrapper = Qwen3ASRContextBiasForConditionalGeneration(model, sidecar).eval()
    prompt = _prompt(processor)
    final_snapshots = (load_final_snapshots(Path(args.retrieval_trace))
                       if args.retrieval_trace else {})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for row in _jsonl(Path(args.manifest)):
        utt_id = str(row.get("utt_id", row.get("key", "")))
        if final_snapshots:
            if utt_id not in final_snapshots:
                raise ValueError(f"{utt_id}: no frozen retrieval snapshot")
            row = dict(row)
            row["candidate_snapshot"] = final_snapshots[utt_id]
        audio_path = str(row.get("audio", row.get("source")))
        cutoff_ms = int(row.get(
            "audio_cutoff_ms",
            _audio_duration_ms(audio_path),
        ))
        audio = _load_audio(audio_path, cutoff_ms)
        inputs = processor(text=[prompt], audio=[audio], return_tensors="pt", padding=True)
        inputs = inputs.to(model_device).to(model.dtype)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        started = time.perf_counter()
        baseline = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        i0_sec = time.perf_counter() - started
        candidates = select_candidates(row, catalog, args.candidate_source, args.top_k)
        language = str(row.get("language", "zh"))
        confidences = {
            str(item["id"]): _calibrated_confidence(item, calibrators, language)
            for item in candidates
        }
        gates = {str(item["id"]): 1.0 for item in candidates}
        gate_diagnostics: dict[str, Any] = {}
        if args.method == "i3" and candidates:
            frozen_snapshot = row.get("candidate_snapshot") or {}
            snapshot = {
                "audio_cutoff_ms": int(frozen_snapshot.get("audio_cutoff_ms", cutoff_ms)),
                "candidates": candidates,
            }
            positive_ids = set(_positive_ids(row))
            supervision = {str(item["id"]): {
                "state": "positive" if str(item["id"]) in positive_ids else "negative"
            } for item in candidates}
            embeddings, features, mask, _, _, _ = _candidate_tensors(
                snapshot, index, supervision, cutoff_ms,
                calibrators=calibrators, language=language)
            with torch.no_grad():
                gate_wrapper(
                    **inputs, context_embeddings=embeddings.to(model_device, dtype=model.dtype),
                    context_features=features.to(model_device, dtype=model.dtype),
                    context_mask=mask.to(model_device), fuse_context=False,
                    recent_window_ms=min(args.recent_window_ms, cutoff_ms),
                    audio_duration_ms=cutoff_ms, use_cache=False)
            context_output = gate_wrapper.last_context_output
            if context_output is None:
                raise RuntimeError("I3 gate sidecar did not run")
            gate_values = context_output.candidate_gates[0].float().cpu().tolist()
            gates = {str(item["id"]): float(value)
                     for item, value in zip(candidates, gate_values)}
            gate_diagnostics = {
                "candidate_gates": gates,
                "no_bias_mass": float(context_output.no_bias_mass.mean().cpu()),
                "attention_entropy": float(context_output.attention_entropy.mean().cpu()),
            }
        sparse_bias = SparseTokenBias(
            catalog, tokenizer, enabled_ids=confidences,
            base_bonus=args.base_bonus, max_bonus=args.max_bonus)
        request = sparse_bias.processor(confidences, gate_by_id=gates)
        logits_processors = LogitsProcessorList([
            TransformersTokenTrieLogitsProcessor(request, prompt_tokens)
        ])
        started = time.perf_counter()
        biased = model.generate(
            **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
            logits_processor=logits_processors)
        method_sec = time.perf_counter() - started
        baseline_ids = getattr(baseline, "sequences", baseline)
        biased_ids = getattr(biased, "sequences", biased)
        if args.top_k == 0 and not torch.equal(baseline_ids, biased_ids):
            raise RuntimeError("K=0 violated exact token parity")
        result = {
            "utt_id": utt_id,
            "reference": row.get("reference_raw", row.get("reference", row.get("text", ""))),
            "i0": _decode(processor, baseline, prompt_tokens),
            args.method: _decode(processor, biased, prompt_tokens),
            "positive_ids": _positive_ids(row),
            "positive_hotwords": _positive_texts(row, catalog),
            "candidate_ids": [str(item["id"]) for item in candidates],
            "candidate_texts": [str(item.get("text", item.get("variant", ""))) for item in candidates],
            "candidate_confidences": confidences,
            "top_k": args.top_k, "base_bonus": args.base_bonus,
            "i0_sec": i0_sec, f"{args.method}_sec": method_sec,
            **gate_diagnostics,
        }
        rows.append(result)
        if args.limit and len(rows) >= args.limit:
            break
    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary = _paired_summary(rows, args.method, args.candidate_source)
    summary.update({
        "top_k": args.top_k, "base_bonus": args.base_bonus, "max_bonus": args.max_bonus,
        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        "catalog_sha256": hashlib.sha256(Path(args.catalog).read_bytes()).hexdigest(),
        "index_sha256": (hashlib.sha256(Path(args.index).read_bytes()).hexdigest()
                          if args.index else None),
        "calibrator_sha256": calibrator_file_hash,
        "sidecar_sha256": (hashlib.sha256(Path(args.sidecar).read_bytes()).hexdigest()
                            if args.sidecar else None),
        "retrieval_trace_sha256": (
            hashlib.sha256(Path(args.retrieval_trace).read_bytes()).hexdigest()
            if args.retrieval_trace else None),
        "checkpoint_format": metadata.format_version if metadata else None,
    })
    output.with_suffix(output.suffix + ".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
