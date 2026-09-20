# SeACo-Paraformer AISHELL-1 public hotword evaluation

This evaluation replaces the earlier AISHELL-NER-derived catalog with the
public AISHELL-1 hotword lists released by
[SeACo-Paraformer](https://github.com/R1ckShi/SeACo-Paraformer).  It must be
used for decoding evaluation as a *fixed session catalog*, rather than as a
set of entities mined from the evaluation transcript.

For each split, the public `hotword.txt`, `r1-hotword.txt`, and `uttid` files
define the benchmark.  The builder checks that the R1 list is a subset of the
pool and keeps source-file SHA-256 values in `report.json`.

## Disjoint subsets

`r1_hotword` contains official SeACo positive utterances with at least one R1
term.  `hotword_non_r1` contains the remaining official positive utterances.
Together these are the hotword utterances.  `no_hotword` is a deterministic,
seed-42 control set of equal size: it is not an official positive and contains
no term from the corresponding public pool.  The three files are disjoint;
the combined `subset.jsonl` is their exact union.

During an I0/I4 comparison, all three subsets must use the same catalog,
retriever refresh policy, and Top-K setting.  In particular, `no_hotword` is
not a K=0 test: retaining candidates there measures false activation and
ordinary-ASR safety.  K=0 remains a separate parity control.

## Reproduction

The following commands were run in the `zj_tts` container with the
`qwen3-asr` environment.  Public source lists are stored under
`outputs/context_bias/seaco_aishell1_public_v1/source/` after acquisition.

```bash
python -m scripts.prepare_seaco_aishell1_hotword_eval \
  --manifest /data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/aishell_dev.jsonl \
  --split dev \
  --hotword-list outputs/context_bias/seaco_aishell1_public_v1/source/dev/hotword.txt \
  --r1-hotword-list outputs/context_bias/seaco_aishell1_public_v1/source/dev/r1-hotword.txt \
  --uttids outputs/context_bias/seaco_aishell1_public_v1/source/dev/uttid \
  --official-text outputs/context_bias/seaco_aishell1_public_v1/source/dev/text \
  --allow-official-text-mismatch \
  --output-dir outputs/context_bias/seaco_aishell1_public_v2/dev

python -m scripts.prepare_seaco_aishell1_hotword_eval \
  --manifest /data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/aishell/aishell_test.jsonl \
  --split test \
  --hotword-list outputs/context_bias/seaco_aishell1_public_v1/source/test/hotword.txt \
  --r1-hotword-list outputs/context_bias/seaco_aishell1_public_v1/source/test/r1-hotword.txt \
  --uttids outputs/context_bias/seaco_aishell1_public_v1/source/test/uttid \
  --official-text outputs/context_bias/seaco_aishell1_public_v1/source/test/text \
  --output-dir outputs/context_bias/seaco_aishell1_public_v2/test
```

The dev release has one audited text discrepancy,
`BAC009S0728W0406`: the local AISHELL transcription contains `草薙素子`,
whereas the public file contains `草素子`.  The associated public hotword is
`约翰逊`, which is present in both strings.  The exception is therefore
explicitly enabled only for dev and is recorded in the resulting report; test
has zero text mismatches.

## Outputs

Each split directory includes `hotword_pool.jsonl`, one JSONL per category,
the combined `subset.jsonl`, and `report.json`.  `hotword_pool.jsonl` is the
only catalog input for future SeACo decoding traces.  The per-utterance
`hotwords` and `r1_hotwords` fields are metric targets, not decoder prompt
content.
