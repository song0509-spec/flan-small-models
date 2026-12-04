"""LoRA SFT on GSM8K, (r=8, alpha=16, attention-only,
lr 2e-4 cosine, 5% warmup, effective batch 32, 1 epoch, max length 1024).

Loss is computed on the assistant (solution) tokens only.

Usage:
  python train_sft.py --out adapters/sft_instr            # with instruction (system prompt)
  python train_sft.py --out adapters/sft_noinstr --no_instruction
"""
import argparse, json, math, os, random, time
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import get_cosine_schedule_with_warmup

from common import MATH_SYSTEM_PROMPT, gsm8k_gt, load_model, device

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=3000)
p.add_argument("--no_instruction", action="store_true")
p.add_argument("--micro_bs", type=int, default=8)
p.add_argument("--accum", type=int, default=4)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--max_len", type=int, default=1024)
p.add_argument("--max_steps", type=int, default=-1, help="for timing tests")
args = p.parse_args()

random.seed(42); torch.manual_seed(42)
model, tok = load_model(padding_side="right")
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(
    task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none"))
# keep the small LoRA weights in fp32 so the optimizer is stable under fp16/bf16
for prm in model.parameters():
    if prm.requires_grad:
        prm.data = prm.data.float()
model.print_trainable_parameters()
model.train()

ds = load_dataset("openai/gsm8k", "main", split="train").select(range(args.n))


def encode(ex):
    reasoning = ex["answer"].split("####")[0].strip()
    solution = reasoning + "\n\n" + f"\\boxed{{{gsm8k_gt(ex['answer'])}}}"
    msgs = [] if args.no_instruction else [{"role": "system", "content": MATH_SYSTEM_PROMPT}]
    msgs.append({"role": "user", "content": ex["question"]})
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": solution}], tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"][: args.max_len]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return f_ids, labels[: len(f_ids)]


data = [encode(ex) for ex in ds]
order = list(range(len(data)))
random.shuffle(order)
batches = [order[i:i + args.micro_bs] for i in range(0, len(order), args.micro_bs)]
total_steps = math.ceil(len(batches) / args.accum)
if args.max_steps > 0:
    total_steps = min(total_steps, args.max_steps)

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total_steps), total_steps)

log = []
t0 = time.time()
step, run_loss = 0, 0.0
dev = device()
for bi, b in enumerate(batches):
    L = max(len(data[i][0]) for i in b)
    ids = torch.full((len(b), L), tok.pad_token_id)
    lab = torch.full((len(b), L), -100)
    att = torch.zeros((len(b), L), dtype=torch.long)
    for r, i in enumerate(b):
        x, y = data[i]
        ids[r, :len(x)] = torch.tensor(x); lab[r, :len(y)] = torch.tensor(y); att[r, :len(x)] = 1
    out = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev))
    (out.loss / args.accum).backward()
    run_loss += out.loss.item() / args.accum
    if (bi + 1) % args.accum == 0 or bi == len(batches) - 1:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        step += 1
        el = time.time() - t0
        log.append({"step": step, "loss": run_loss, "elapsed_s": round(el, 1)})
        print(f"step {step}/{total_steps} loss {run_loss:.4f} elapsed {el/60:.1f} min "
              f"eta {el/step*(total_steps-step)/60:.1f} min", flush=True)
        run_loss = 0.0
        if step >= total_steps:
            break

os.makedirs(args.out, exist_ok=True)
model.save_pretrained(args.out)
json.dump({"args": vars(args), "log": log}, open(os.path.join(args.out, "train_log.json"), "w"), indent=1)
print("saved", args.out)
