cd /data/zhengjie/research/qwen3asr-posttraining/qwen3asr-streamingcb-v2

EXP_DIR="${PWD}/glclap_zh_mixed/train/frozen"
QWEN_MODEL=/data/zhengjie/resources/pretrain_models/Qwen3-ASR-0.6B
MANIFEST=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/AISHELL-NER/test_boundary.jsonl
GPU_ID=4

# 计算一个严格大于所有测试音频长度的 refresh 间隔。
OFFLINE_CHUNK_SEC="$(python - "$MANIFEST" <<'PY'
import json
import sys
import wave
from asr.data.manifest import manifest_source

longest = 0.0
with open(sys.argv[1], encoding="utf-8") as stream:
    for line in stream:
        if not line.strip():
            continue
        record = json.loads(line)
        with wave.open(manifest_source(record), "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()
        longest = max(longest, duration)
print(longest + 1.0)
PY
)"

# best / last 分别运行离线和流式，总计四次推理。
for tag in best last; do
    CHECKPOINT="${EXP_DIR}/${tag}.pt"
    INDEX="${EXP_DIR}/aishell_ner_10000_${tag}pt.npz"
    RESULT_DIR="${EXP_DIR}/retrieval_${tag}pt"

    for mode in offline streaming; do
        if [[ "$mode" == offline ]]; then
            CHUNK_SEC="$OFFLINE_CHUNK_SEC"
        else
            CHUNK_SEC=2.0
        fi

        CUDA_VISIBLE_DEVICES="$GPU_ID" \
        python scripts/decode_streaming_retrieval.py \
            --config configs/glclap/qwen_post_projector_frozen.yaml \
            --checkpoint "$CHECKPOINT" \
            --index "$INDEX" \
            --manifest "$MANIFEST" \
            --output "${RESULT_DIR}/${mode}.jsonl" \
            --trace-dir "${RESULT_DIR}/traces_${mode}" \
            --override "model.qwen_model=${QWEN_MODEL}" \
            --override "streaming.chunk_size_sec=${CHUNK_SEC}" \
            --override "streaming.feed_step_ms=100" \
            --override "streaming.top_k=50"

        python scripts/eval_hotword_retrieval.py \
            --input "${RESULT_DIR}/${mode}.jsonl" \
            --output "${RESULT_DIR}/${mode}_metrics.json"
    done
done