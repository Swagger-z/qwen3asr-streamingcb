# Phase A: corrected runner and validation protocol

## Scope and changed contracts

The runner is an explicitly **bounded-text-prefix-v1 controlled baseline**, not
a claim of bitwise parity with official Qwen streaming. It preserves all existing
default backend behavior; additional backend diagnostics are optional fields.
No Qwen/vLLM installed sources are patched.

- Session-static freezes the first *available* refresh (including an empty one).
  A 2000 ms retrieval may not affect a 500 ms decode. A truly pre-session list
  must have timestamp zero. An oracle pre-session experiment is labelled oracle,
  never compared as a causal retrieved-list system.
- Raw-dynamic consumes each refresh once. Sticky expires four seconds after
  its last **retrieval** observation, irrespective of ASR chunk size. Current
  refresh candidates take priority in the bounded 50-entry cache; remaining
  slots can retain old entries. Prompts use rank/ID ordering.
- Prefix retention is checked against previously committed text, avoiding false
  BPE-boundary violations. Rollback counts refer to canonical transcript tokens
  (add_special_tokens=False), never prompt tokens. All calls, including warmup,
  obey the configured maximum (at most 32). The retained prefix becomes committed
  before each decode. UTF-8 replacement-character prefixes are rejected.
- Revision is canonical token deletion from the previous hypothesis's longest
  common prefix, normalized per audio minute; character revisions are recorded
  separately. Generated token IDs are retained independently for parity checks.
- prompt_tokens is the engine's actual prompt_token_ids length, including the
  template, transcript prefix and multimodal expansion. context_tokens counts
  only the hotword text. A length-truncated generation aborts the run.
- Missing traces, duplicate IDs/cutoffs, inconsistent inputs and missing engine
  diagnostics are errors. Reruns require a new output directory. COMPLETE appears
  only after every arm finishes. No automatic resume or test-set selection.
- Startup and three warmups are excluded. Arm order is shuffled per utterance
  using seed 42. K=0 has one shared raw-dynamic baseline per chunk size.
  Prefix and multimodal processor caching are disabled for every arm to prevent
  cross-arm reuse of the same audio from contaminating the latency comparison.

## Input contracts

Use a separately frozen, stratified 500-utterance **dev** manifest first; do not
reuse test traces or create a new subset for each arm. Each manifest row needs
key/source/target (or utt_id/audio/text), split=dev, and gold hotwords (a list,
possibly empty). Gold phrases are independent of what the retriever returned.
The runner does not yet construct the stratified subset or oracle/negative traces.

Trace JSONL, one complete refresh per row, in strictly increasing audio time per
utterance:

```json
{"utt_id":"dev-u1","audio_cutoff_ms":2000,"candidates":[{"id":"hw1","text":"北京","rank":1}]}
{"utt_id":"dev-u1","audio_cutoff_ms":4000,"candidates":[]}
```

Explicit empty refreshes distinguish empty retrieval from a missing trace. All
manifest IDs must appear in the trace; no extra IDs are accepted. Preserve raw
scores/aliases as additional candidate fields for auditing. Generate genuine
2-second refreshes from a frozen checkpoint/index; the runner replays, not
recomputes, retrieval. Use separate runs for retrieved, oracle_hard_negative,
all_negative and no_hotword conditions. Negative controls reject any candidate
text/alias appearing in the reference.

trace_metadata.json must contain split=dev, candidate_source, and actual
catalog_sha256/index_sha256/checkpoint_sha256 (64 lowercase hexadecimal
characters). These declared source hashes must be verified when producing the
trace; the runner hashes the trace and metadata bytes as well. No synthetic
hashes should be used for real experiments.

## Exact commands (from repository root, pinned Linux environment)

```bash
conda activate qwen3-asr
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
RUN_CONTEXTUAL_STRESS=1 python -m unittest discover -s tests -p test_contextual_stress.py -v

# Supply a real AISHELL-NER DEV waveform, >= 2.1 seconds.
CUDA_VISIBLE_DEVICES=0 RUN_PHASE_A_GPU=1 \
  QWEN_MODEL_PATH=/data/zhengjie/resources/pretrain_models/Qwen3-ASR-0.6B \
  QWEN_TEST_WAV=/absolute/path/to/dev.wav \
  python -m unittest discover -s tests -p test_phase_a_gpu.py -v

# Run only after input construction/audit and smoke verification.
CUDA_VISIBLE_DEVICES=0 python -m scripts.run_prompt_injection_experiment \
  --model /data/zhengjie/resources/pretrain_models/Qwen3-ASR-0.6B \
  --manifest artifacts/phase_a/dev500.jsonl \
  --retrieval-trace artifacts/phase_a/retrieved.jsonl \
  --trace-metadata artifacts/phase_a/retrieved.metadata.json \
  --output-dir outputs/phase_a/retrieved_run001 \
  --gpu-memory-utilization 0.25 --seed 42

python -m scripts.evaluate_injection_guardrails \
  --baseline outputs/phase_a/retrieved_run001/prompt_k0_raw-dynamic_500ms.jsonl \
  --candidate outputs/phase_a/retrieved_run001/prompt_k50_sticky-dynamic_500ms.jsonl \
  --output outputs/phase_a/retrieved_run001/k50_sticky_500ms_safety.json \
  --safety-only
```

Check GPU availability before selecting a GPU. The smoke uses artificial Top-50
words only to test interfaces, timing causality and K=0 generated-token parity;
it is **not** evidence that Top-50 is safe for recognition.

## Decisions and BWER/UWER

Evaluation rejects partial/mismatched utterance coverage, changed references,
gold phrases, duration, chunk sizes, source, code/model/trace hashes or commit
configuration. Missing/nonfinite metrics are never substituted with zero.
Audio bytes are hashed per utterance and must also agree in each pair.
CER/UWER CIs bootstrap paired utterances and recompute **corpus error-count
ratios**, 2000 samples, seed 42. A partition without reference units supplies
no passing CI. Zero baseline revision plus nonzero trial revision fails.

Quality gates are conservatively applied to all supplied utterances. The
all-negative and no-hotword controls must still be run separately. --safety-only
means capacity screening only; without that flag, significant BWER improvement
is additionally required. A passing individual file is not a final I1–I5
decision; cross-boundary metrics, both control conditions and the full selection
protocol remain necessary. RTF here excludes retrieval trace generation; report
online retrieval costs separately.

BWER/UWER partition reference units by complete hotword occurrence spans, taking
the union of repeated/overlapping phrases. Insertions strictly within a phrase
are biased; insertions at/outside its boundary are unbiased. Whole-phrase
hallucination is additionally measured through the separate hotword FAR metric.

## Gate training repair

The attended_gate_v2 sidecar's candidate gates depend on actual cross-attention
output. No-bias mass/entropy use the real pre-dropout attention probabilities.
Attention V/out projections have no biases, keeping the no-bias value exactly
zero even after training. Nonempty fusion requires explicit recent_frame_count.
Old sidecar checkpoints are **not compatible** with this revised architecture;
strict state-dict loading rejects them. Retraining is required.

Gated-trie cached batches now require trie_edge_schema=transcript_teacher_forced_v1,
trie_edges (int64 [N,4]) and trie_weights ([N]). Each edge is
(batch, logit position, candidate index, next token ID); position t predicts
labels[t+1]. Build edges from transcript-only teacher-forced prefixes and phrase
paths, never prompt tokens. Weights are calibrated confidence times catalog
weight. Bonuses use max over candidates and cap at 4. ASR CE and non-hotword KL
use these biased logits; auxiliary BCE still supervises candidate/no-bias output.
Incomplete caches fail instead of silently dropping ASR supervision. Cache
construction and full real-model training remain separate validation work.
