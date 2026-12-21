# plots training loss and learning rate from the kaggle logs
# the log prints the loss of one batch every 25 steps, so the curves are a bit noisy
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LOGS = [ROOT / "experiments/kaggle_log.txt", ROOT / "experiments/kaggle_log_b.txt"]
OUT = ROOT / "experiments/figures/training_curves.png"

# read every training run: setup, rank, seed -> list of (step, loss, lr)
runs = {}
for log in LOGS:
    key = None
    for line in log.read_text().splitlines():
        cmd = re.match(r"\$ python scripts/run_experiment.py --setup (\w+)(?: --rank (\d+))?.*--seed (\d+)", line)
        if cmd:
            key = (cmd.group(1), cmd.group(2), int(cmd.group(3)))
            continue
        st = re.match(r"step\s+(\d+)/300 loss ([\d.]+) lr ([\d.e+-]+)", line)
        if st and key:
            runs.setdefault(key, []).append((int(st.group(1)), float(st.group(2)), float(st.group(3))))

print("training runs found:", len(runs))
for k, v in sorted(runs.items()):
    print(k, "first loss", v[0][1], "last loss", v[-1][1])

COLORS = {("lora", "32"): "#0F6E56", ("qlora", "32"): "#534AB7", ("lora", "8"): "#5DCAA5", ("qlora", "8"): "#AFA9EC"}
NAMES = {("lora", "32"): "LoRA r32", ("qlora", "32"): "QLoRA r32", ("lora", "8"): "LoRA r8", ("qlora", "8"): "QLoRA r8"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.28})

for cfg in [("lora", "8"), ("qlora", "8"), ("lora", "32"), ("qlora", "32")]:
    seeds = [runs[(cfg[0], cfg[1], s)] for s in (1, 2, 3) if (cfg[0], cfg[1], s) in runs]
    steps = np.array([p[0] for p in seeds[0]])
    losses = np.array([[p[1] for p in r] for r in seeds])
    mean = losses.mean(axis=0)
    bold = cfg[1] == "32"
    a1.plot(steps, mean, color=COLORS[cfg], lw=2.2 if bold else 1.3, marker="o", ms=3.5 if bold else 2.5,
            label=f"{NAMES[cfg]} (mean of 3 seeds)", zorder=3 if bold else 2)
    if bold:
        a1.fill_between(steps, losses.min(axis=0), losses.max(axis=0), color=COLORS[cfg], alpha=0.13, lw=0)

a1.set_xlabel("training step")
a1.set_ylabel("cross-entropy loss (answer tokens)")
a1.set_title("Training loss: 300 steps, batch 8", loc="left", fontsize=11)
a1.set_ylim(0, 2.0)
a1.grid(color="#e6e6e6", lw=0.6)
a1.legend(frameon=False, fontsize=8.5)
a1.text(298, 1.9, "shaded = min to max over 3 seeds", ha="right", fontsize=8, color="#666666")

lr_run = runs[("lora", "32", 1)]
a2.plot([p[0] for p in lr_run], [p[2] * 1e4 for p in lr_run], color="#333333", lw=1.8, marker="o", ms=3)
a2.set_xlabel("training step")
a2.set_ylabel("learning rate (x 1e-4)")
a2.set_title("Learning rate: warm-up, then linear decay", loc="left", fontsize=11)
a2.grid(color="#e6e6e6", lw=0.6)

for a in (a1, a2):
    a.spines["top"].set_visible(False)
    a.spines["right"].set_visible(False)
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print("saved", OUT)
