python scripts/eval_prep/extract_eval_inputs.py \
    --metadata=output/dataset_magicodec_131k_60s_dev_metadata.jsonl \
    --sampling_p=0.03 \
    --sampling_seed=42

rtss.separate \
    --input_dir=output/eval/dataset_magicodec_131k_60s_dev_metadata \
    --llm_model_path=Qwen3-1.7B-magicodec-no-bpe-131k-test/Qwen3-1.7B-magicodec-no-bpe-131k-test-F16.gguf \
    --delay_secs=0.8 \
    --seed=42

# Provision the full-protocol evaluation runtimes and models per README.md.
rtss.eval \
    --input_dir=output/eval/dataset_magicodec_131k_60s_dev_metadata \
    --input_filter CallFriend_eng \
    --metrics all \
    --gpu
