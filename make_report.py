"""Collect results/*.json into one summary table (results/summary.md, results/summary.json)
and two figures (results/fig_unseen.png, results/fig_gsm8k.png)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = [("base", "Base (no tuning)"),
          ("sft_instr", "SFT on GSM8K, with instruction"),
          ("sft_noinstr", "SFT on GSM8K, no instruction")]
COLORS = ["#9AA5B1", "#2F6FB3", "#E08A2E"]


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


gsm = {m: load(f"results/gsm8k_{m}.json") for m, _ in MODELS}
uns = {m: load(f"results/unseen_{m}.json") for m, _ in MODELS}
tasks = list(next(v for v in uns.values() if v).keys())

summary = {}
lines = ["| Model | GSM8K (in-task) | " + " | ".join(tasks) + " | Unseen avg |",
         "|---|---|" + "---|" * len(tasks) + "---|"]
for m, label in MODELS:
    if not uns[m]:
        continue
    accs = [uns[m][t]["acc"] for t in tasks]
    avg = sum(accs) / len(accs)
    g = gsm[m]["acc"] if gsm[m] else None
    summary[m] = {"gsm8k": g, "unseen": dict(zip(tasks, accs)), "unseen_avg": avg}
    lines.append(f"| {label} | {'' if g is None else f'{g:.0%}'} | "
                 + " | ".join(f"{a:.1%}" for a in accs) + f" | {avg:.1%} |")
if "base" in summary:
    lines.append("")
    for m, label in MODELS[1:]:
        if m in summary:
            d = {t: summary[m]["unseen"][t] - summary["base"]["unseen"][t] for t in tasks}
            lines.append(f"Change vs base, {label}: "
                         + ", ".join(f"{t} {v * 100:+.1f}" for t, v in d.items())
                         + f" | avg {(summary[m]['unseen_avg'] - summary['base']['unseen_avg']) * 100:+.1f} pts")

open("results/summary.md", "w").write("\n".join(lines) + "\n")
json.dump(summary, open("results/summary.json", "w"), indent=1)
print("\n".join(lines))

# Figure 1: unseen-task accuracy per task, grouped bars
present = [(m, l, c) for (m, l), c in zip(MODELS, COLORS) if m in summary]
labels = tasks + ["Average"]
fig, ax = plt.subplots(figsize=(11, 4.2))
w = 0.8 / len(present)
for k, (m, l, c) in enumerate(present):
    vals = [summary[m]["unseen"][t] * 100 for t in tasks] + [summary[m]["unseen_avg"] * 100]
    ax.bar([i + (k - (len(present) - 1) / 2) * w for i in range(len(labels))], vals, w, label=l, color=c)
ax.set_xticks(range(len(labels)), labels)
ax.set_ylabel("Zero-shot accuracy (%)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
plt.tight_layout()
plt.savefig("results/fig_unseen.png", dpi=200)

# Figure 2: GSM8K in-task accuracy
fig, ax = plt.subplots(figsize=(5, 3.6))
pg = [(l, summary[m]["gsm8k"] * 100, c) for m, l, c in present if summary[m]["gsm8k"] is not None]
ax.bar([p[0].replace(", ", ",\n") for p in pg], [p[1] for p in pg], color=[p[2] for p in pg])
for i, p in enumerate(pg):
    ax.text(i, p[1] + 1, f"{p[1]:.0f}%", ha="center")
ax.set_ylabel("GSM8K zero-shot accuracy (%)")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("results/fig_gsm8k.png", dpi=200)
print("saved results/summary.md, results/fig_unseen.png, results/fig_gsm8k.png")
