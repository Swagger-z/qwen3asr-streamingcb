# Top-50 streaming contextual injection implementation

This implementation keeps Qwen3-ASR and GLCLAP frozen and adds two independent
repository-local sidecars:

- `gated_trie`: cross-attention predicts candidate gates, then a request-local
  Aho--Corasick trie applies sparse token bonuses;
- `aut_residual_fusion`: a zero-initialized residual is inserted after the
  official AuT projector by a temporary Transformers forward hook.

Both features are disabled by default. The vLLM path registers
`asr.backends.vllm_token_bias.ContextualTokenBiasLogitsProcessor` when the
backend is constructed, and transports only serialized request state through
`SamplingParams.extra_args`. It does not use a global candidate registry.

## Data contracts

`CandidateInjectionSnapshot` is immutable and contains no more than 50 unique
candidates. `mask` is the attention set and `bias_mask` is the 0.55/0.35
hysteretic trie subset. `GLCLAPCandidateProvider` expires a missing candidate
at `last_seen_ms + 2 * refresh_ms` and bounds state with stable ordering.

The sidecar input shapes are:

```text
speech:             [B,T,1024]
hotword embeddings: [B,K,512]
numeric features:   [B,K,3]    # confidence, reciprocal rank, age
candidate mask:     [B,K]
```

The module uses inner dimension 256, four heads, dropout 0.1, an explicit
zero-value no-bias slot, and a zero-initialized output projection.

## Reproduction sequence

Run these commands inside the `qwen3-asr` Conda environment from the repository
root. Paths are examples and must point at immutable artifacts.

```bash
python -m scripts.fit_candidate_calibrator \
  --input artifacts/context_bias/aishell_ner_dev_retrieval.jsonl \
  --output artifacts/context_bias/calibrator.json

python -m scripts.prepare_context_bias_training \
  --alignment artifacts/context_bias/forced_alignment_v1.jsonl \
  --retrieval-trace artifacts/context_bias/frozen_top50.jsonl \
  --output artifacts/context_bias/train_cutoffs.jsonl \
  --dataset-version aishell-ner-qwen-fa-v1

python -m scripts.run_prompt_injection_experiment \
  --manifest artifacts/glclap-multilingual/aishell_ner_dev.jsonl \
  --retrieval-trace artifacts/context_bias/frozen_top50.jsonl \
  --output-dir outputs/prompt_capacity \
  --model /data/models/Qwen3-ASR-0.6B
```

Train gate and fusion checkpoints separately; never reuse one architecture's
checkpoint for the other:

```bash
python -m scripts.train_context_bias_sidecar \
  --batches artifacts/context_bias/train_batches.pt \
  --output artifacts/context_bias/gated_trie.pt \
  --architecture gated_trie \
  --qwen-hash QWEN_SHA --glclap-hash GLCLAP_SHA --index-hash INDEX_SHA \
  --calibrator-hash CAL_SHA --tokenizer-hash TOK_SHA --catalog-hash CAT_SHA

python -m scripts.train_context_bias_sidecar \
  --batches artifacts/context_bias/train_batches.pt \
  --output artifacts/context_bias/aut_residual_fusion.pt \
  --architecture aut_residual_fusion \
  --qwen-hash QWEN_SHA --glclap-hash GLCLAP_SHA --index-hash INDEX_SHA \
  --calibrator-hash CAL_SHA --tokenizer-hash TOK_SHA --catalog-hash CAT_SHA
```

The tensor-batch file is a list of mappings containing `qwen_inputs`,
`context_embeddings`, `context_features`, `context_mask`, `candidate_labels`,
`non_hotword_mask`, and optionally `recent_frame_count`. `qwen_inputs` must
include labels so visible-transcript CE is available. Boundary-intersecting
tokens must already be masked to `-100` by the batch builder.

### AISHELL-1 Stage-B warm-up and retrieval-aware run

The batch builder keeps `target_hotword_ids` alongside every cutoff. Candidate
BCE labels come from those IDs, never from a mutable `source` field. Its
`non_hotword_mask` indexes prediction logits and excludes fully visible positive
phrase tokens from KL. This is the concrete 4,096-utterance AISHELL-1 sequence:

```bash
python -m scripts.build_frozen_retrieval_trace \
  --input outputs/context_bias/aishell1_train_v1/retrieval_gpu1.jsonl \
  --input outputs/context_bias/aishell1_train_v1/retrieval_gpu2.jsonl \
  --input outputs/context_bias/aishell1_train_v1/retrieval_gpu3.jsonl \
  --input outputs/context_bias/aishell1_train_v1/retrieval_gpu4.jsonl \
  --output outputs/context_bias/aishell1_train_v1/prepared/frozen_retrieved_top50_trace.jsonl \
  --catalog-hash CATALOG_SHA --index-hash INDEX_SHA --checkpoint-hash GLCLAP_SHA

python -m scripts.prepare_context_bias_training \
  --alignment outputs/context_bias/aishell1_train_v1/prepared/alignment_words.jsonl \
  --retrieval-trace outputs/context_bias/aishell1_train_v1/prepared/frozen_retrieved_top50_trace.jsonl \
  --output outputs/context_bias/aishell1_train_v1/prepared/retrieval_aware_cutoffs.jsonl \
  --dataset-version aishell1-train-context-retrieved-v1

python -m scripts.build_context_bias_batches \
  --cutoffs outputs/context_bias/aishell1_train_v1/prepared/retrieval_aware_stageb4096.jsonl \
  --index outputs/context_bias/aishell1_train_v1/prepared/index_aishell1_context.npz \
  --output outputs/context_bias/aishell1_train_v1/prepared/gated_trie_stageb4096_batches.pt \
  --require-candidates --include-trie-edges

CUDA_VISIBLE_DEVICES=1 python -m scripts.train_context_bias_sidecar \
  --batches outputs/context_bias/aishell1_train_v1/prepared/retrieval_aware_stageb4096_batches.pt \
  --output outputs/context_bias/aishell1_train_v1/prepared/retrieval_aware_stageb4096_sidecar.pt \
  --architecture aut_residual_fusion \
  --init-sidecar outputs/context_bias/aishell1_train_v1/prepared/stageb4096_sidecar.pt \
  --qwen-hash QWEN_SHA --glclap-hash GLCLAP_SHA --index-hash INDEX_SHA \
  --calibrator-hash raw-score-affine-v1 --tokenizer-hash TOK_SHA --catalog-hash CAT_SHA
```

`raw-score-affine-v1` is explicitly provisional, not a substitute for the final
index-matched Platt calibrator. Do not transfer a calibrator across a material
catalog or score-distribution shift without a held-out calibration check.

Evaluate every run against the identical frozen-trace baseline:

```bash
python -m scripts.evaluate_injection_guardrails \
  --baseline outputs/I0.jsonl --candidate outputs/I3.jsonl \
  --output outputs/I3.guardrails.json
```

Exit status 2 means at least one strict guardrail failed. The direct-fusion
vLLM model plugin is intentionally conditional: implement/register it only
after the Transformers I4 result passes both the hotword benefit and safety
gates. Until then I4 is a Transformers-only ablation.

## Tests

```bash
python -m unittest discover -s tests -v
RUN_CONTEXTUAL_STRESS=1 python -m unittest tests.test_contextual_stress -v
```

GPU integration must additionally validate the registered vLLM adapter,
empty-candidate per-token parity, actual 0.6B/1.7B model hashes, and CUDA memory
and latency traces before a test-set run is authorized.

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.smoke_vllm_token_bias \
  --model /data/zhengjie/resources/pretrain_models/Qwen3-ASR-0.6B \
  --decode-silence
```
