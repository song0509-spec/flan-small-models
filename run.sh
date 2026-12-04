#!/bin/bash
# Full pipeline for one model size: train two LoRA adapters, then evaluate all three models.
#   bash run.sh Qwen/Qwen2.5-1.5B-Instruct ""       # 1.5B run (result files have no prefix)
#   bash run.sh Qwen/Qwen2.5-0.5B-Instruct 05b_     # 0.5B run (result files start with 05b_)
# Tested on a free Colab T4 (each training run takes about 25-60 minutes).
set -e
export MODEL_NAME=${1:-Qwen/Qwen2.5-1.5B-Instruct}
P=${2:-}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python train_sft.py --out adapters/${P}sft_instr
python train_sft.py --out adapters/${P}sft_noinstr --no_instruction

python eval_gsm8k.py --name ${P}base
python eval_gsm8k.py --name ${P}sft_instr --lora adapters/${P}sft_instr
python eval_gsm8k.py --name ${P}sft_noinstr --lora adapters/${P}sft_noinstr

python eval_unseen.py --name ${P}base
python eval_unseen.py --name ${P}sft_instr --lora adapters/${P}sft_instr
python eval_unseen.py --name ${P}sft_noinstr --lora adapters/${P}sft_noinstr

cp adapters/${P}sft_instr/train_log.json results/train_log_${P}sft_instr.json
cp adapters/${P}sft_noinstr/train_log.json results/train_log_${P}sft_noinstr.json
echo "done: results/ (run analyze.py for paired tests and error analysis)"
