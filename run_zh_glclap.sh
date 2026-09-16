python -m torch.distributed.run --standalone --nproc_per_node=4 \
  scripts/train_glclap_retriever.py \
  --config configs/glclap/multilingual_frozen.yaml \
  --manifest /data/zhengjie/research/qwen3asr-posttraining/qwen3asr-streamingcb-v2/artifacts/glclap-multilingual/chinese_mix.jsonl \
  --dev-manifest aishell-ner=/data/zhengjie/research/SLAM-LLM/examples/asr_librispeech/datasets/AISHELL-NER/dev_entities.jsonl \
  --negative-catalog zh=/data/zhengjie/research/qwen3asr-posttraining/qwen3asr-streamingcb-v2/artifacts/glclap-multilingual/zh.train-neg.10k.jsonl \
  --output-dir /data/zhengjie/research/qwen3asr-posttraining/qwen3asr-streamingcb-v2/outputs/glclap_zh_mixed/train/frozen \
  --override training.global_batch_size=384 \
  --override training.seed=42 \
  --override evaluation.selection_metric=recall_at_50