"""Extra analysis of the saved GSM8K outputs (no new model runs).

- accuracy by problem difficulty (number of calculation steps in the reference solution)
- exact McNemar tests on the paired right/wrong outcomes
- arithmetic check of every <<a*b=c>> calculator annotation the tuned models wrote
- step count of wrong vs right answers

Usage: python analyze.py RESULTS_DIR GSM8K_TEST_JSONL [PREFIX]
  PREFIX is "" for the 1.5B run and "05b_" for the 0.5B run. Writes RESULTS_DIR/{PREFIX}analysis.json
"""
import json, math, re, sys

res_dir, gold_path = sys.argv[1], sys.argv[2]
prefix = sys.argv[3] if len(sys.argv) > 3 else ""
MODELS = ["base", "sft_instr", "sft_noinstr"]
R = {m: json.load(open(f"{res_dir}/gsm8k_{prefix}{m}.json"))["records"] for m in MODELS}
n = len(R["base"])
gold = [json.loads(l) for l in open(gold_path)][:n]
assert all(r["question"] == g["question"] for m in MODELS for r, g in zip(R[m], gold))
steps = [g["answer"].count("<<") for g in gold]


def mcnemar(b, c):
    """Exact two-sided McNemar test on the discordant counts b, c."""
    k, m = min(b, c), b + c
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0


def paired(a, b):
    x = sum(R[a][i]["correct"] and not R[b][i]["correct"] for i in range(n))
    y = sum(R[b][i]["correct"] and not R[a][i]["correct"] for i in range(n))
    return {"only_" + a: x, "only_" + b: y, "p": mcnemar(x, y)}


def calc_check(resp):
    ok = bad = 0
    for expr, val in re.findall(r"<<([^=<>]+)=([^<>]+)>>", resp):
        try:
            v = eval(expr.replace("x", "*").replace("^", "**"), {"__builtins__": {}})
            good = abs(v - float(val.replace(",", ""))) < 1e-2
            ok += good
            bad += not good
        except Exception:
            pass
    return ok, bad


bins = {"1-2": lambda s: s <= 2, "3": lambda s: s == 3, "4": lambda s: s == 4, "5+": lambda s: s >= 5}
out = {"by_steps": {}, "paired": {}, "calc": {}}
for b, f in bins.items():
    idx = [i for i in range(n) if f(steps[i])]
    out["by_steps"][b] = {"n": len(idx), **{m: 100 * sum(R[m][i]["correct"] for i in idx) / len(idx) for m in MODELS}}
out["paired"]["base_vs_sft_instr"] = paired("base", "sft_instr")
out["paired"]["base_vs_sft_noinstr"] = paired("base", "sft_noinstr")
out["paired"]["sft_instr_vs_sft_noinstr"] = paired("sft_instr", "sft_noinstr")
for m in MODELS:
    checks = [calc_check(r["response"]) for r in R[m]]
    wrong = [i for i in range(n) if not R[m][i]["correct"]]
    right = [i for i in range(n) if R[m][i]["correct"]]
    written = [r["response"].count("<<") for r in R[m]]
    out["calc"][m] = {
        "annotations_correct": sum(c[0] for c in checks), "annotations_wrong": sum(c[1] for c in checks),
        "wrong_answers": len(wrong), "wrong_with_arith_slip": sum(checks[i][1] > 0 for i in wrong),
        "wrong_fewer_steps_than_gold": sum(written[i] < steps[i] for i in wrong),
        "right_answers": len(right), "right_fewer_steps_than_gold": sum(written[i] < steps[i] for i in right),
        "avg_len_chars": sum(len(r["response"]) for r in R[m]) / n,
    }
json.dump(out, open(f"{res_dir}/{prefix}analysis.json", "w"), indent=1)
print(json.dumps(out, indent=1))
