"""Zero-shot GSM8K accuracy on the first 100 test questions (same prompt for every
model), greedy decoding.

Usage:
  python eval_gsm8k.py --name base
  python eval_gsm8k.py --name sft_instr --lora adapters/sft_instr
"""
import argparse, json, os
import torch
from datasets import load_dataset

from common import MATH_SYSTEM_PROMPT, load_model, device, gsm8k_gt, extract_model_answer, answers_match

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--lora", default=None)
p.add_argument("--n", type=int, default=100)
p.add_argument("--bs", type=int, default=20)
p.add_argument("--max_new", type=int, default=768)
args = p.parse_args()

ds = load_dataset("openai/gsm8k", "main", split="test").select(range(args.n))
model, tok = load_model(args.lora)
records, correct = [], 0
for s in range(0, len(ds), args.bs):
    b = ds.select(range(s, min(s + args.bs, len(ds))))
    prompts = [tok.apply_chat_template([{"role": "system", "content": MATH_SYSTEM_PROMPT},
                                        {"role": "user", "content": q}], tokenize=False,
                                       add_generation_prompt=True) for q in b["question"]]
    enc = tok(prompts, return_tensors="pt", padding=True).to(device())
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False)
    for i in range(len(b)):
        resp = tok.decode(out[i][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        gt, pred = gsm8k_gt(b[i]["answer"]), extract_model_answer(resp)
        ok = answers_match(pred, gt)
        correct += ok
        records.append({"question": b[i]["question"], "gt": gt, "pred": pred, "correct": ok, "response": resp})
    print(f"{args.name}: {s + len(b)}/{len(ds)} done, running acc {correct / (s + len(b)):.3f}", flush=True)

os.makedirs("results", exist_ok=True)
json.dump({"acc": correct / len(ds), "n": len(ds), "records": records},
          open(f"results/gsm8k_{args.name}.json", "w"), indent=1)
print(f"{args.name} GSM8K zero-shot acc = {correct / len(ds):.3f}")
