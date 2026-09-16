# generate npz
export QWEN_MODEL=/data/zhengjie/resources/pretrain_models/Qwen3-ASR-0.6B
export CATALOG=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/hotwords/aishell_ner_10k.jsonl
export CONFIG=configs/glclap/multilingual_frozen.yaml

python scripts/build_glclap_index.py \
  --config "$CONFIG" \
  --checkpoint /data/zhengjie/research/qwen3asr-posttraining/qwen3asr-streamingcb-v2/outputs/glclap_zh_mixed/train/frozen/last.pt \
  --catalog "$CATALOG" \
  --output /data/zhengjie/research/qwen3asr-posttraining/qwen3asr-streamingcb-v2/outputs/glclap_zh_mixed/train/frozen/aishell_ner_10000_lastpt.npz \
  --override "model.qwen_model=$QWEN_MODEL"

python scripts/build_glclap_index.py \
  --config "$CONFIG" \
  --checkpoint /data/zhengjie/research/qwen3asr-posttraining/qwen3asr-streamingcb-v2/outputs/glclap_zh_mixed/train/frozen/best.pt \
  --catalog "$CATALOG" \
  --output /data/zhengjie/research/qwen3asr-posttraining/qwen3asr-streamingcb-v2/outputs/glclap_zh_mixed/train/frozen/aishell_ner_10000_bestpt.npz \
  --override "model.qwen_model=$QWEN_MODEL"