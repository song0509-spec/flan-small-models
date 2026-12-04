"""Zero-shot evaluation on task types the GSM8K fine-tune never saw.

FLAN-style setup: each example is phrased as a natural-language instruction with an
OPTIONS list, and the answer is picked by rank classification (the option whose first
answer token gets the highest probability). No exemplars are given.

Usage:
  python eval_unseen.py --name base
  python eval_unseen.py --name sft_instr --lora adapters/sft_instr
"""
import argparse, json, os, random
import torch
from datasets import load_dataset

from common import load_model, device

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--lora", default=None)
p.add_argument("--n", type=int, default=300)
args = p.parse_args()

LETTERS = "ABCDE"


def sample(ds, n, seed=0):
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    return ds.select(sorted(idx[:n]))


def mc_block(choices):
    return "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))


def build_tasks(n):
    tasks = {}

    # Reading comprehension (FLAN cluster: reading comprehension)
    ds = sample(load_dataset("google/boolq", split="validation"), n)
    tasks["BoolQ"] = [(
        f"{ex['passage']}\n\nBased on the passage, {ex['question']}?\n\nOPTIONS:\n- yes\n- no\n\n"
        "Answer with yes or no.", ["yes", "no"], 0 if ex["answer"] else 1) for ex in ds]

    # Natural language inference (FLAN cluster: NLI)
    ds = load_dataset("nyu-mll/glue", "rte", split="validation")
    tasks["RTE"] = [(
        f"Premise: {ex['sentence1']}\nHypothesis: {ex['sentence2']}\n\n"
        "Does the premise entail the hypothesis?\n\nOPTIONS:\n- yes\n- no\n\nAnswer with yes or no.",
        ["yes", "no"], ex["label"]) for ex in ds]

    # Closed-book QA (FLAN cluster: closed-book QA)
    for cfg, name in [("ARC-Easy", "ARC-Easy"), ("ARC-Challenge", "ARC-Challenge")]:
        ds = sample(load_dataset("allenai/ai2_arc", cfg, split="test"), n)
        items = []
        for ex in ds:
            ch = ex["choices"]["text"]
            gold = ex["choices"]["label"].index(ex["answerKey"])
            items.append((f"Question: {ex['question']}\n\nOPTIONS:\n{mc_block(ch)}\n\n"
                          "Answer with the letter of the correct option.", list(LETTERS[:len(ch)]), gold))
        tasks[name] = items

    # Commonsense (FLAN cluster: commonsense)
    ds = sample(load_dataset("allenai/openbookqa", "main", split="test"), n)
    tasks["OpenBookQA"] = [(
        f"Question: {ex['question_stem']}\n\nOPTIONS:\n{mc_block(ex['choices']['text'])}\n\n"
        "Answer with the letter of the correct option.", list("ABCD"),
        ex["choices"]["label"].index(ex["answerKey"])) for ex in ds]

    ds = sample(load_dataset("Rowan/hellaswag", split="validation"), n)
    tasks["HellaSwag"] = [(
        f"What is the most natural continuation?\n\n{ex['ctx']}\n\nOPTIONS:\n{mc_block(ex['endings'])}\n\n"
        "Answer with the letter of the correct option.", list("ABCD"), int(ex["label"])) for ex in ds]

    # Coreference (FLAN cluster: coreference)
    ds = sample(load_dataset("allenai/winogrande", "winogrande_xl", split="validation"), n)
    tasks["WinoGrande"] = [(
        f"Fill in the blank (_) in the sentence.\n\n{ex['sentence']}\n\nOPTIONS:\n"
        f"A. {ex['option1']}\nB. {ex['option2']}\n\nAnswer with the letter of the correct option.",
        ["A", "B"], int(ex["answer"]) - 1) for ex in ds]
    return tasks


def option_token_ids(tok, opt):
    # first token of each casing/spacing variant of the option
    ids = set()
    for v in {opt, opt.capitalize(), opt.lower(), " " + opt, " " + opt.capitalize()}:
        ids.add(tok(v, add_special_tokens=False)["input_ids"][0])
    return sorted(ids)


@torch.no_grad()
def run(model, tok, items, bs=8):
    hits = []
    for s in range(0, len(items), bs):
        chunk = items[s:s + bs]
        prompts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                           add_generation_prompt=True) for q, _, _ in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to(device())
        logp = torch.log_softmax(model(**enc).logits[:, -1, :].float(), dim=-1)  # left padding
        for r, (_, opts, gold) in enumerate(chunk):
            scores = [torch.logsumexp(logp[r, option_token_ids(tok, o)], 0).item() for o in opts]
            hits.append(int(max(range(len(opts)), key=lambda i: scores[i]) == gold))
    return sum(hits) / len(items), hits


if __name__ == "__main__":
    tasks = build_tasks(args.n)
    model, tok = load_model(args.lora)
    res = {}
    for name, items in tasks.items():
        acc, hits = run(model, tok, items)
        res[name] = {"acc": acc, "n": len(items), "correct": hits}  # per-example 0/1 for paired tests
        print(f"{args.name:14s} {name:14s} {res[name]['acc']:.3f} (n={len(items)})", flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(f"results/unseen_{args.name}.json", "w"), indent=1)
