# Does Instruction Tuning Help Small Models?

A small-scale follow-up to **FLAN** ([Wei et al., *Finetuned Language Models Are Zero-Shot Learners*, ICLR 2022](https://arxiv.org/abs/2109.01652)).

FLAN found that instruction tuning on 60+ datasets helps ~100B-parameter models on unseen task types, but makes models of 8B and below *worse*. This project asks the same question at a scale that fits on a free GPU:

> If I instruction-tune a **0.5B** and a **1.5B** model on **one** task, do they get better or worse at tasks they never saw? And does the instruction itself matter?

## Setup

| Model | Training data | Instruction in training? |
|---|---|---|
| Base | none (Qwen2.5-Instruct as released) | – |
| SFT, with instruction | 3,000 GSM8K training problems | yes (math system prompt) |
| SFT, no instruction | same 3,000 problems | no (FLAN's "no template" ablation) |

Run at two sizes: `Qwen/Qwen2.5-0.5B-Instruct` and `Qwen/Qwen2.5-1.5B-Instruct`.

**Fine-tuning** (`train_sft.py`): LoRA, r = 8, α = 16, dropout 0.05, on the attention projections (q, k, v, o). AdamW, lr 2e-4, cosine schedule with 5% warmup, effective batch 32 (8 × 4 accumulation), 1 epoch (94 steps), max length 1024. Loss is on the solution tokens only. Each run takes 25–60 minutes on a free Colab T4.

**Evaluation**
- *In-task* (`eval_gsm8k.py`): first 100 GSM8K test questions, zero-shot, greedy decoding, up to 768 new tokens, answer read from `\boxed{}`.
- *Unseen tasks* (`eval_unseen.py`): BoolQ, RTE, ARC-Easy, ARC-Challenge, OpenBookQA, HellaSwag, WinoGrande (five FLAN clusters, no math), 300 questions each (RTE: all 277). Scored like FLAN: the prompt lists the options and the option the model rates most likely is its answer (rank classification).
- *Statistics and error analysis* (`analyze.py`): exact McNemar tests on paired right/wrong outcomes, accuracy by number of reasoning steps, and an arithmetic check of every `<<a*b=c>>` calculator annotation.

## Results

Accuracy in %.

| Model | GSM8K | BoolQ | RTE | ARC-E | ARC-C | OBQA | HellaS. | Wino. | Unseen avg |
|---|---|---|---|---|---|---|---|---|---|
| 1.5B base | 74 | 78.0 | 79.8 | 92.3 | 76.7 | 72.0 | 67.3 | 53.0 | 74.2 |
| 1.5B SFT, instruction | 46 | 77.7 | 79.4 | 91.3 | 76.3 | 72.3 | 68.3 | 51.3 | 73.8 |
| 1.5B SFT, no instruction | 42 | 79.3 | 78.7 | 90.7 | 76.0 | 74.7 | 66.7 | 51.7 | 74.0 |
| 0.5B base | 42 | 68.3 | 75.1 | 63.7 | 39.7 | 41.0 | 33.0 | 49.3 | 52.9 |
| 0.5B SFT, instruction | 32 | 70.3 | 75.8 | 69.3 | 46.3 | 48.7 | 31.0 | 50.3 | 56.0 |
| 0.5B SFT, no instruction | 31 | 70.0 | 72.6 | 68.7 | 44.0 | 50.0 | 37.3 | 49.0 | 55.9 |

### Findings

1. **1.5B: no transfer, and math got worse.** Unseen-task accuracy did not move (every change under 3 points). GSM8K accuracy fell from 74% to 46% (32 questions right → wrong, 4 wrong → right; McNemar p < 0.001).
2. **Why: the model copied GSM8K's answer format.** After tuning, answers were 4× shorter (995 → 244 characters) and 98/100 used GSM8K's `<<calc>>` tags. Arithmetic stayed correct (96% of calculator steps are right), but wrong answers skipped reasoning steps (24 of 54 are shorter than the reference solution).
3. **0.5B: math tuning helped unseen tasks.** Unseen average rose 52.9 → 56.0, mostly on ARC and OpenBookQA (+4 to +9). Paired over 2,077 questions: 178 wrong → right vs 113 right → wrong (p < 0.001). GSM8K fell 42 → 32, not significant (p = 0.13).
4. **The instruction made no difference at either size.** In FLAN, removing instructions cost 18 points. Here the gap is at most 4 points and not significant (p = 0.50). With one task the instruction is always the same text, so there is nothing to learn from it.

**Takeaway:** single-task tuning is not instruction tuning: the model learns the data, not how to follow instructions.

### Limitations

- One run per model; 100 GSM8K questions and ~300 per unseen task. With these sizes only changes of roughly 12 points (GSM8K) or 6 points (single unseen task) are reliably detectable.
- Two sizes and one training task, not FLAN's 60+ datasets.
- Both base models were already instruction-tuned by Qwen, unlike FLAN's pretrained-only base model.
- The 0.5B unseen-task gain could partly reflect a shift in answer-letter preference under rank classification; shuffling option order would test this.

## Repository layout

```
common.py          model loading, system prompt, GSM8K answer extraction
train_sft.py       LoRA SFT on GSM8K (--no_instruction drops the system prompt)
eval_gsm8k.py      in-task evaluation
eval_unseen.py     7 unseen tasks, FLAN-style rank classification
analyze.py         McNemar tests, accuracy by difficulty, arithmetic check
make_report.py     summary table and figures for the 1.5B run
run.sh             full pipeline for one model size
results/           all outputs (1.5B files have no prefix, 0.5B files start with 05b_)
slides/            final presentation (with speaker notes)
```

## Reproduce

On a GPU machine (a free Colab T4 works):

```bash
pip install -r requirements.txt
mkdir -p results
bash run.sh Qwen/Qwen2.5-1.5B-Instruct ""
bash run.sh Qwen/Qwen2.5-0.5B-Instruct 05b_
python make_report.py
```

`analyze.py` needs the GSM8K test set as JSONL (one `{"question", "answer"}` object per line):

```bash
python -c "from datasets import load_dataset; import json; ds=load_dataset('openai/gsm8k','main',split='test'); open('gsm8k_test.jsonl','w').writelines(json.dumps({'question':q,'answer':a})+'\n' for q,a in zip(ds['question'],ds['answer']))"
python analyze.py results gsm8k_test.jsonl        # 1.5B
python analyze.py results gsm8k_test.jsonl 05b_   # 0.5B
```

Note: the saved 1.5B GSM8K files include every model response. The saved 0.5B files keep accuracy only; their paired statistics are in `results/05b_analysis.json`.

## Author

Keyu Song
