CUDA_VISIBLE_DEVICES=1,2,3,4 python scripts/decode_streaming.py \
  --config configs/qwen/chunk_baseline.yaml \
  --manifest /data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/hkust_wo_st/test.jsonl \
  --output-dir outputs/qwen_chunk_baseline/smoke \
  --override backend.model=/data/zhengjie/resources/pretrain_models/Qwen3-ASR-0.6B \

python scripts/eval.py \
  --input-dir outputs/qwen_chunk_baseline/smoke \
  --output outputs/qwen_chunk_baseline/smoke/metrics.json