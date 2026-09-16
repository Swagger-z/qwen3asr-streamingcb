"""Train an independent gate or residual-fusion sidecar from cached tensor batches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from asr.contextual.cross_attention import ContextBiasCrossAttention
from asr.contextual.glclap_model import load_qwen_transformers
from asr.contextual.sidecar_checkpoint import (
    SidecarCheckpointMetadata,
    load_sidecar_checkpoint,
    save_sidecar_checkpoint,
)
from asr.contextual.training import apply_teacher_forced_trie_bias, contextual_sidecar_loss
from asr.contextual.transformers_fusion import Qwen3ASRContextBiasForConditionalGeneration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", required=True,
                        help="torch file containing records with qwen_inputs/context tensors and labels")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-ASR-0.6B")
    parser.add_argument("--architecture", required=True, choices=("gated_trie", "aut_residual_fusion"))
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--auxiliary-weight", type=float, default=0.1)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--base-bonus", type=float, default=2.0)
    parser.add_argument("--init-sidecar",
                        help="Optional compatible sidecar checkpoint used to warm start training")
    for name in ("qwen-hash", "glclap-hash", "index-hash", "calibrator-hash", "tokenizer-hash", "catalog-hash"):
        parser.add_argument(f"--{name}", required=True)
    return parser.parse_args()


def main() -> None:
    """Optimize only sidecar parameters; Qwen remains frozen and in eval mode."""
    import torch

    args = parse_args()
    qwen, _processor = load_qwen_transformers(args.model, torch_dtype=torch.bfloat16,
                                               device_map="auto")
    # qwen-asr==0.0.6 exposes generation on the outer multimodal wrapper, but
    # its training forward is implemented by the nested thinker.  Calling the
    # outer object directly dispatches to nn.Module._forward_unimplemented.
    qwen = getattr(qwen, "thinker", qwen)
    sidecar = ContextBiasCrossAttention().to(next(qwen.parameters()).device, dtype=torch.bfloat16)
    init_metadata = None
    if args.init_sidecar:
        init_metadata = load_sidecar_checkpoint(args.init_sidecar, sidecar)
        if init_metadata.architecture != args.architecture:
            raise ValueError(
                f"init sidecar architecture {init_metadata.architecture!r} "
                f"does not match requested {args.architecture!r}"
            )
    wrapper = Qwen3ASRContextBiasForConditionalGeneration(qwen, sidecar)
    trainable = [parameter for parameter in wrapper.parameters() if parameter.requires_grad]
    if set(map(id, trainable)) != set(map(id, sidecar.parameters())):
        raise RuntimeError("only sidecar parameters may be trainable")
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    batches = torch.load(Path(args.batches), map_location="cpu", weights_only=False)
    wrapper.train()
    history = []
    for _epoch in range(args.epochs):
        for step, record in enumerate(batches):
            device = next(sidecar.parameters()).device
            qwen_inputs = {key: value.to(device) if hasattr(value, "to") else value
                           for key, value in record["qwen_inputs"].items()}
            dtype = next(sidecar.parameters()).dtype
            context = record["context_embeddings"].to(device=device, dtype=dtype)
            features = record["context_features"].to(device=device, dtype=dtype)
            mask = record["context_mask"].to(device)
            with torch.no_grad():
                baseline = qwen(**qwen_inputs)
            current = wrapper(
                **qwen_inputs, context_embeddings=context, context_features=features,
                context_mask=mask, recent_frame_count=record.get("recent_frame_count"),
                fuse_context=args.architecture == "aut_residual_fusion",
            )
            sidecar_output = wrapper.last_context_output
            if sidecar_output is None:
                continue
            labels = qwen_inputs["labels"][:, 1:]
            if not (labels != -100).any():
                raise ValueError("batch has no visible transcript labels")
            if args.architecture == "gated_trie":
                if record.get("trie_edge_schema") != "transcript_teacher_forced_v1":
                    raise ValueError("gated-trie training requires explicit transcript-only teacher-forced trie edges")
                edges = record["trie_edges"].to(device)
                # Validate bounds in the bias primitive before indexing labels.
                current_logits = apply_teacher_forced_trie_bias(
                    current.logits, sidecar_output.candidate_gates,
                    edges, record["trie_weights"].to(device=device, dtype=dtype),
                    base_bonus=args.base_bonus,
                )
                if edges.numel():
                    if (edges[:, 1] >= labels.shape[1]).any() or (labels[edges[:, 0], edges[:, 1]] == -100).any():
                        raise ValueError("trie edges must predict visible transcript labels, not prompt or tail")
                asr_ce = torch.nn.functional.cross_entropy(
                    current_logits[:, :-1].float().reshape(-1, current_logits.shape[-1]),
                    labels.reshape(-1), ignore_index=-100,
                )
            else:
                current_logits, asr_ce = current.logits, current.loss
            visible = torch.nn.functional.pad(labels != -100, (0, 1), value=False)
            safety_mask = record["non_hotword_mask"].to(device=device, dtype=torch.bool)
            if safety_mask.shape != visible.shape:
                raise ValueError("non_hotword_mask must index prediction logits [B,L]")
            total, _metrics = contextual_sidecar_loss(
                asr_ce, sidecar_output.candidate_gates,
                record["candidate_labels"].to(device), mask, sidecar_output.no_bias_mass,
                current_logits, baseline.logits,
                safety_mask & visible,
                auxiliary_weight=args.auxiliary_weight, kl_weight=args.kl_weight,
            )
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            history.append({"epoch": _epoch, "step": step,
                            "total": float(total.detach().cpu()),
                            **{key: float(value.cpu()) for key, value in _metrics.items()}})
    metadata = SidecarCheckpointMetadata(
        architecture=args.architecture, qwen_model=args.model, qwen_hash=args.qwen_hash,
        glclap_hash=args.glclap_hash, index_hash=args.index_hash,
        calibrator_hash=args.calibrator_hash, tokenizer_hash=args.tokenizer_hash,
        catalog_hash=args.catalog_hash,
        config={"epochs": args.epochs, "learning_rate": args.learning_rate,
                "attention_schema": "attended_gate_v2", "base_bonus": args.base_bonus,
                "auxiliary_weight": args.auxiliary_weight, "kl_weight": args.kl_weight,
                "init_sidecar": args.init_sidecar,
                "init_sidecar_format": (init_metadata.format_version
                                        if init_metadata is not None else None)},
        format_version="context-bias-sidecar-v2",
    )
    save_sidecar_checkpoint(args.output, sidecar, metadata, optimizer)
    report = {"batches": len(batches), "epochs": args.epochs,
              "updates": len(history), "history": history,
              "metadata": metadata.to_dict() if hasattr(metadata, "to_dict") else metadata.__dict__}
    Path(str(args.output) + ".train.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
