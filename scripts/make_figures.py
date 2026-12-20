"""Figures for the slides, made from the saved files (no GPU needed).

    python scripts/make_figures.py

Reads experiments/predictions/, experiments/hallucinations/ and experiments/runs.csv,
writes PNG files to experiments/figures/.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from complaints.bootstrap import paired_bootstrap  # noqa: E402
from complaints.data import read_jsonl  # noqa: E402
from complaints.metrics import item_scores  # noqa: E402
from complaints.schema import FIELDS  # noqa: E402

OUT = ROOT / "experiments" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
MODEL = "Qwen2.5-1.5B-Instruct"
SETUPS = {"Few-shot": "fewshot_k4", "LoRA r32": "lora_r32", "QLoRA r32": "qlora_r32"}
SEEDS = [1, 2, 3]
LANGS = ["kk", "ru", "mixed"]

# colors: one fixed color per setup (same in every figure)
COLOR = {"Few-shot": "#257de0", "LoRA r32": "#f47230", "QLoRA r32": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight",
})


def load(setup, seed):
    return read_jsonl(ROOT / "experiments/predictions" / f"test__{SETUPS[setup]}_{MODEL}_s{seed}.jsonl")


def em(rows, key="mean_em"):
    return 100 * np.mean([item_scores(r, r["gold"])[key] for r in rows]) if rows else float("nan")


def round_bars(bars):
    # small rounding is not available for plain bars, so keep them flat and thin
    for b in bars:
        b.set_linewidth(0)


preds = {s: [load(s, seed) for seed in SEEDS] for s in SETUPS}

# ---------------------------------------------------------------- 1. main result
mean = {s: np.mean([em(p) for p in preds[s]]) for s in SETUPS}
std = {s: np.std([em(p) for p in preds[s]], ddof=1) for s in SETUPS}

fig, ax = plt.subplots(figsize=(7, 3.0))
names = list(SETUPS)[::-1]
y = np.arange(len(names))
bars = ax.barh(y, [mean[n] for n in names], height=0.55, color=[COLOR[n] for n in names],
               xerr=[std[n] for n in names], error_kw={"ecolor": INK2, "capsize": 3, "lw": 1})
round_bars(bars)
for yi, n in zip(y, names):
    ax.text(mean[n] + std[n] + 1.2, yi, f"{mean[n]:.1f} ± {std[n]:.1f}", va="center", fontsize=11, color=INK)
ax.set_yticks(y)
ax.set_yticklabels(names, fontsize=12, color=INK)
ax.set_xlim(0, 100)
ax.set_xlabel("mean exact match over 4 fields, % (test set, 308 complaints, 3 seeds)")
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.set_title("LoRA almost doubles the accuracy of few-shot prompting")
fig.savefig(OUT / "main_result.png")
plt.close(fig)

# ---------------------------------------------------------------- 2. bootstrap CIs
def per_item(setup):
    scores, groups = {}, {}
    for rows in preds[setup]:
        for r in rows:
            scores.setdefault(r["id"], []).append(item_scores(r, r["gold"])["mean_em"])
            groups[r["id"]] = r.get("group", r["id"])
    return {k: np.mean(v) for k, v in scores.items()}, groups


items = {s: per_item(s) for s in SETUPS}
pairs = [("LoRA r32", "Few-shot"), ("QLoRA r32", "Few-shot"), ("LoRA r32", "QLoRA r32")]
res = []
for a, b in pairs:
    sa, ga = items[a]
    sb, _ = items[b]
    ids = sorted(sa)
    r = paired_bootstrap([sa[i] for i in ids], [sb[i] for i in ids], n_boot=10000, seed=0,
                         groups=[ga[i] for i in ids])
    res.append((f"{a} vs {b}", 100 * r["diff"], 100 * r["ci_low"], 100 * r["ci_high"]))

fig, ax = plt.subplots(figsize=(7, 2.6))
for i, (label, d, lo, hi) in enumerate(res[::-1]):
    significant = lo > 0 or hi < 0
    c = INK if significant else INK2
    ax.plot([lo, hi], [i, i], color=c, lw=2.5, solid_capstyle="round")
    ax.plot(d, i, "o", ms=8, color=c, mec="white", mew=2)
    note = "" if significant else "  (not significant)"
    ax.text(hi + 1.0, i, f"{d:+.1f}  [{lo:+.1f}, {hi:+.1f}]{note}", va="center", fontsize=10, color=c)
ax.axvline(0, color=INK2, lw=1, ls="--")
ax.set_yticks(range(len(res)))
ax.set_yticklabels([r[0] for r in res[::-1]], fontsize=11, color=INK)
ax.set_xlim(-5, 55)
ax.set_xlabel("difference in mean exact match, points (95% CI, paired bootstrap over 217 groups)")
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.set_title("The LoRA gain is far above zero, LoRA vs QLoRA is a tie")
fig.savefig(OUT / "bootstrap_ci.png")
plt.close(fig)

# ---------------------------------------------------------------- 3. by language
n_lang = Counter(r["gold"]["language"] for r in preds["LoRA r32"][0])
fig, ax = plt.subplots(figsize=(7, 3.4))
x = np.arange(len(LANGS))
w = 0.26
for i, s in enumerate(SETUPS):
    vals = [[em([r for r in p if r["gold"]["language"] == lang]) for p in preds[s]] for lang in LANGS]
    m = [np.mean(v) for v in vals]
    sd = [np.std(v, ddof=1) for v in vals]
    bars = ax.bar(x + (i - 1) * (w + 0.02), m, w, yerr=sd, color=COLOR[s], label=s,
                  error_kw={"ecolor": INK2, "capsize": 2.5, "lw": 1})
    round_bars(bars)
    for xi, mi in zip(x, m):
        ax.text(xi + (i - 1) * (w + 0.02), 2, f"{mi:.0f}", ha="center", va="bottom", fontsize=9, color="white",
                fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([f"{lang}  (n = {n_lang[lang]})" for lang in LANGS], fontsize=11, color=INK)
ax.set_ylim(0, 100)
ax.set_ylabel("mean exact match, %")
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.legend(ncol=3, loc="upper left", fontsize=10)
ax.set_title("Kazakh gains the most, but stays 16 points below Russian")
fig.savefig(OUT / "by_language.png")
plt.close(fig)

# ---------------------------------------------------------------- 4. by field
field_names = {"product": "product", "problem_type": "problem type", "customer_request": "request",
               "language": "language"}
fig, ax = plt.subplots(figsize=(7, 3.4))
x = np.arange(len(FIELDS))
for i, s in enumerate(SETUPS):
    m = [np.mean([em(p, f) for p in preds[s]]) for f in FIELDS]
    bars = ax.bar(x + (i - 1) * (w + 0.02), m, w, color=COLOR[s], label=s)
    round_bars(bars)
    for xi, mi in zip(x, m):
        ax.text(xi + (i - 1) * (w + 0.02), 2, f"{mi:.0f}", ha="center", va="bottom", fontsize=9, color="white",
                fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([field_names[f] for f in FIELDS], fontsize=11, color=INK)
ax.set_ylim(0, 100)
ax.set_ylabel("exact match, %")
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.legend(ncol=3, loc="upper left", fontsize=10)
ax.set_title("Product and problem type stay hard after fine-tuning")
fig.savefig(OUT / "by_field.png")
plt.close(fig)

# ---------------------------------------------------------------- 5. cost
runs = [r for r in csv.DictReader(open(ROOT / "experiments/runs.csv"))
        if r["status"] == "ok" and r["split"] == "test" and r["model"].endswith(MODEL)]


def col(setup, name):
    v = [float(r[name]) for r in runs if r["run"].startswith(SETUPS[setup] + "_")
         and not r["run"].endswith("nomerge") and r[name] not in ("", "nan")]
    return np.mean(v) if v else 0.0


panels = [("Latency per request", lambda s: col(s, "latency_ms_mean") / 1000, "{:.1f} s"),
          ("Training memory (GPU)", lambda s: col(s, "train_peak_mb") / 1000, "{:.1f} GB"),
          ("Inference memory (GPU)", lambda s: col(s, "infer_peak_mb") / 1000, "{:.1f} GB")]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
for ax, (title, fn, fmt) in zip(axes, panels):
    names = list(SETUPS)
    vals = [fn(s) for s in names]
    bars = ax.bar(range(3), vals, 0.6, color=[COLOR[s] for s in names])
    round_bars(bars)
    top = max(vals)
    for i, v in enumerate(vals):
        ax.text(i, v + top * 0.03, "no training" if v == 0 else fmt.format(v), ha="center", va="bottom",
                fontsize=10, color=INK if v else INK2)
    ax.set_xticks(range(3))
    ax.set_xticklabels(names, fontsize=10, color=INK)
    ax.set_ylim(0, top * 1.25)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title(title, fontsize=11)
fig.suptitle("QLoRA saves memory but is 2.6x slower than LoRA (one T4 GPU)", x=0.01, ha="left",
             fontsize=13, fontweight="bold", y=1.04)
fig.savefig(OUT / "cost.png")
plt.close(fig)

# ---------------------------------------------------------------- 6. hallucination types
kinds = [("H-problem", "wrong problem"), ("H-done", "action claimed done"), ("H-fact", "invented detail")]
counts = {}
for s in SETUPS:
    c, n = Counter(), 0
    for seed in SEEDS:
        for r in read_jsonl(ROOT / "experiments/hallucinations" / f"test__{SETUPS[s]}_{MODEL}_s{seed}.jsonl"):
            if r["verdict"] == "empty":
                continue
            n += 1
            for t in r.get("types") or []:
                c[t] += 1
    counts[s] = {k: 100 * c[k] / n for k, _ in kinds}

fig, ax = plt.subplots(figsize=(7, 3.2))
x = np.arange(len(kinds))
for i, s in enumerate(SETUPS):
    m = [counts[s][k] for k, _ in kinds]
    bars = ax.bar(x + (i - 1) * (w + 0.02), m, w, color=COLOR[s], label=s)
    round_bars(bars)
    for xi, mi in zip(x, m):
        ax.text(xi + (i - 1) * (w + 0.02), mi + 0.6, f"{mi:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
ax.set_xticks(x)
ax.set_xticklabels([f"{k}\n{d}" for k, d in kinds], fontsize=10, color=INK)
ax.set_ylabel("% of replies (LLM judge)")
ax.set_ylim(0, 38)
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.legend(ncol=3, loc="upper right", fontsize=10, bbox_to_anchor=(1.0, 1.02))
ax.set_title("Few-shot invents things, LoRA mostly answers the wrong problem")
fig.savefig(OUT / "hallucination_types.png")
plt.close(fig)

print("figures written to", OUT)


# ================================================================ slide figures (wide, for the deck)
TEAL_DARK = "#0b6e8a"
plt.rcParams["savefig.bbox"] = "standard"  # keep the exact size of the slide picture box


def panel_title(ax, text):
    ax.set_title(text, fontsize=12, fontweight="bold", loc="center", color=INK)


# ---------------------------------------------------------------- slide 3: seeds strip + CI forest
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.9, 4.4), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.55})
names = list(SETUPS)[::-1]
for yi, n in enumerate(names):
    vals = [em(p) for p in preds[n]]
    a1.plot([min(vals), max(vals)], [yi, yi], color=COLOR[n], lw=2, alpha=0.5, solid_capstyle="round")
    a1.scatter(vals, [yi] * 3, s=42, color=COLOR[n], edgecolor="white", lw=1.5, zorder=3)
    a1.scatter([np.mean(vals)], [yi], s=90, marker="D", color=COLOR[n], edgecolor="white", lw=2, zorder=4)
    a1.text(np.mean(vals), yi + 0.28, f"{np.mean(vals):.1f}", ha="center", va="bottom", fontsize=11,
            fontweight="bold", color=INK)
a1.set_yticks(range(3))
a1.set_yticklabels(names, fontsize=11, color=INK)
a1.set_ylim(-0.6, 2.7)
a1.set_xlim(25, 80)
a1.set_xlabel("mean exact match, %  (dots = 3 seeds, \u25c6 = mean)", fontsize=9)
a1.xaxis.grid(True, color=GRID)
a1.set_axisbelow(True)
panel_title(a1, "Test accuracy, 308 complaints")

for i, (label, d, lo, hi) in enumerate(res[::-1]):
    sig = lo > 0 or hi < 0
    c = INK if sig else INK2
    a2.plot([lo, hi], [i, i], color=c, lw=3, solid_capstyle="round")
    a2.scatter([d], [i], s=70, color=c, edgecolor="white", lw=2, zorder=3)
    if sig:
        a2.text(d, i + 0.22, f"{d:+.1f}  [{lo:+.1f}, {hi:+.1f}]", ha="center", va="bottom", fontsize=9, color=c)
    else:
        a2.text(hi + 1.5, i, f"{d:+.1f}  [{lo:+.1f}, {hi:+.1f}]\nnot significant", ha="left", va="center",
                fontsize=9, color=c)
a2.axvline(0, color="#ec4647", lw=1.2, ls="--")
a2.text(0.6, -0.55, "no difference", color="#ec4647", fontsize=8, va="bottom")
a2.set_yticks(range(3))
a2.set_yticklabels([r[0].replace(" vs ", "\nvs ") for r in res[::-1]], fontsize=9.5, color=INK)
a2.set_ylim(-0.6, 2.8)
a2.set_xlim(-5, 42)
a2.set_xlabel("difference, points (95% CI, paired bootstrap, 217 groups)", fontsize=9)
a2.xaxis.grid(True, color=GRID)
a2.set_axisbelow(True)
panel_title(a2, "95% confidence intervals")
fig.subplots_adjust(left=0.13, right=0.96, top=0.9, bottom=0.17)
fig.savefig(OUT / "slide_results.png", dpi=270)
plt.close(fig)

# ---------------------------------------------------------------- slide 4: dumbbell by language + confusion matrix
from complaints.schema import ALLOWED  # noqa: E402

fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 4.07), gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.45})
langs = LANGS[::-1]
for yi, lang in enumerate(langs):
    vals = {s: np.mean([em([r for r in p if r["gold"]["language"] == lang]) for p in preds[s]]) for s in SETUPS}
    a1.plot([vals["Few-shot"], max(vals["LoRA r32"], vals["QLoRA r32"])], [yi, yi], color=GRID, lw=6,
            solid_capstyle="round", zorder=1)
    for s in SETUPS:
        a1.scatter([vals[s]], [yi], s=110, color=COLOR[s], edgecolor="white", lw=2, zorder=3,
                   label=s if yi == 0 else None)
    a1.text(vals["Few-shot"] - 2.5, yi, f"{vals['Few-shot']:.0f}", ha="right", va="center", fontsize=10, color=INK)
    a1.text(vals["LoRA r32"], yi + 0.22, f"{vals['LoRA r32']:.0f}", ha="center", va="bottom", fontsize=10,
            color=INK, fontweight="bold")
a1.set_yticks(range(3))
a1.set_yticklabels([f"{lang}\nn = {n_lang[lang]}" for lang in langs], fontsize=10, color=INK)
a1.set_ylim(-0.5, 2.9)
a1.set_xlim(15, 90)
a1.set_xlabel("mean exact match, %", fontsize=9)
a1.xaxis.grid(True, color=GRID)
a1.set_axisbelow(True)
a1.legend(loc="upper left", fontsize=8.5, ncol=3, handletextpad=0.2, columnspacing=0.8, bbox_to_anchor=(-0.02, 1.02))
panel_title(a1, "Gain by complaint language")

types = ALLOWED["problem_type"]
short = {"damaged": "damaged", "wrong_or_incomplete": "wrong /\nincomplete", "late": "late",
         "poor_quality": "poor\nquality"}
cm = np.zeros((4, 4))
for p in preds["LoRA r32"]:
    for r in p:
        if r["valid_json"]:
            gi = types.index(r["gold"]["problem_type"])
            pt = r["fields"]["problem_type"]
            if pt in types:
                cm[gi, types.index(pt)] += 1
pct = 100 * cm / cm.sum(axis=1, keepdims=True)
a2.imshow(pct, cmap="Blues", vmin=0, vmax=100)
for i in range(4):
    for j in range(4):
        a2.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center", fontsize=10,
                color="white" if pct[i, j] > 55 else INK, fontweight="bold" if i == j else "normal")
a2.set_xticks(range(4))
a2.set_xticklabels([short[t] for t in types], fontsize=8.5, color=INK)
a2.set_yticks(range(4))
a2.set_yticklabels([short[t] for t in types], fontsize=8.5, color=INK)
a2.set_xlabel("predicted by LoRA", fontsize=9)
a2.set_ylabel("gold label", fontsize=9)
for s in a2.spines.values():
    s.set_visible(False)
a2.tick_params(length=0)
panel_title(a2, "Problem type mix-ups, LoRA (%)")
fig.subplots_adjust(left=0.13, right=0.96, top=0.9, bottom=0.17)
fig.savefig(OUT / "slide_errors.png", dpi=270)
plt.close(fig)

# ---------------------------------------------------------------- slide 5: cost bubbles + rank slope
fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.9, 4.4), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.4})
for s in SETUPS:
    lat = col(s, "latency_ms_mean") / 1000
    mem = col(s, "infer_peak_mb") / 1000
    a1.scatter([lat], [mean[s]], s=mem * 420, color=COLOR[s], alpha=0.85, edgecolor="white", lw=2, zorder=3)
    a1.annotate(f"{s}\n{lat:.1f} s · {mem:.1f} GB", (lat, mean[s]), xytext=(0, -34 if s != "Few-shot" else 30),
                textcoords="offset points", ha="center", va="center", fontsize=9, color=INK)
a1.set_xlim(2, 9.5)
a1.set_ylim(25, 85)
a1.set_xlabel("latency per request, s  (T4, batch 1)", fontsize=9)
a1.set_ylabel("mean exact match, %", fontsize=9)
a1.yaxis.grid(True, color=GRID)
a1.xaxis.grid(True, color=GRID)
a1.set_axisbelow(True)
a1.text(9.3, 27, "bubble size = GPU memory\nat inference", ha="right", va="bottom", fontsize=8, color=INK2)
panel_title(a1, "Accuracy vs speed and memory")

val = {}
for rk in ("8", "32"):
    for sp in ("val_synthetic", "val_real"):
        v = [float(r["mean_em"]) for r in csv.DictReader(open(ROOT / "experiments/runs.csv"))
             if r["status"] == "ok" and r["setup"] == "lora" and r["rank"] == rk and r["split"] == sp
             and r["model"].endswith(MODEL)]
        val[(rk, sp)] = 100 * np.mean(v)
for rk, style, c in (("8", "--", "#f4a06f"), ("32", "-", COLOR["LoRA r32"])):
    ys = [val[(rk, "val_synthetic")], val[(rk, "val_real")]]
    a2.plot([0, 1], ys, style, color=c, lw=2.5, marker="o", ms=8, mec="white", mew=1.5)
    a2.text(-0.06, ys[0], f"r{rk}  {ys[0]:.1f}", ha="right", va="center", fontsize=10, color=INK)
    a2.text(1.06, ys[1] + (1.2 if rk == "32" else -1.2), f"{ys[1]:.1f}  r{rk}", ha="left", va="center",
            fontsize=10, color=INK)
a2.set_xticks([0, 1])
a2.set_xticklabels(["synthetic\nvalidation", "real\nvalidation"], fontsize=10, color=INK)
a2.set_xlim(-0.75, 1.6)
a2.set_ylim(65, 100)
a2.set_ylabel("LoRA mean exact match, %", fontsize=9)
a2.yaxis.grid(True, color=GRID)
a2.set_axisbelow(True)
panel_title(a2, "Rank 32 vs rank 8")
fig.subplots_adjust(left=0.13, right=0.96, top=0.9, bottom=0.17)
fig.savefig(OUT / "slide_cost.png", dpi=270)
plt.close(fig)
print("slide figures written")

# ---------------------------------------------------------------- slide 2: data flow (Sankey)
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.patches import PathPatch, FancyBboxPatch  # noqa: E402


def real_counts():
    out = Counter()
    for split, path in (("test", "data/test/test.jsonl"), ("val_real", "data/val/val_real.jsonl")):
        for r in read_jsonl(ROOT / path):
            src = "kaspi" if r["id"].startswith("man_") else "appstore"
            out[(src, split)] += 1
    return out


rc = real_counts()
n_train = len(read_jsonl(ROOT / "data/synthetic/train.jsonl"))
n_valsyn = len(read_jsonl(ROOT / "data/val/val_synthetic.jsonl"))
n_batches = sum(len(read_jsonl(f)) for f in sorted((ROOT / "data/synthetic/batches").glob("batch_*.jsonl")))
n_rejected = len(read_jsonl(ROOT / "data/synthetic/batches/rejected.jsonl"))
n_generated = n_batches + n_rejected
n_dropped = n_generated - n_train - n_valsyn

left = [("Kaspi reviews", rc[("kaspi", "test")] + rc[("kaspi", "val_real")], "#7a5cff"),
        ("App Store reviews", rc[("appstore", "test")] + rc[("appstore", "val_real")], "#257de0"),
        ("LLM-written (synthetic)", n_generated, "#9aa5b8")]
right = [("Test: real, frozen", rc[("kaspi", "test")] + rc[("appstore", "test")], INK),
         ("Validation, real", rc[("kaspi", "val_real")] + rc[("appstore", "val_real")], INK),
         ("Train", n_train, "#f47230"),
         ("Validation, synthetic", n_valsyn, "#f4a06f"),
         ("Dropped by checks", n_dropped, "#c9ced8")]
flows = [(0, 0, rc[("kaspi", "test")]), (0, 1, rc[("kaspi", "val_real")]),
         (1, 0, rc[("appstore", "test")]), (1, 1, rc[("appstore", "val_real")]),
         (2, 2, n_train), (2, 3, n_valsyn), (2, 4, n_dropped)]


def node_positions(nodes, scale, gap, min_h):
    pos, y = [], 1.0
    for _, n, _ in nodes:
        h = max(n * scale, min_h)
        pos.append((y - h, y))
        y -= h + gap
    return pos


fig, ax = plt.subplots(figsize=(8.6, 4.07))
ax.set_xlim(0, 1)
ax.set_ylim(-0.02, 1.02)
ax.axis("off")
total = sum(n for _, n, _ in left)
scale = 0.80 / total
min_h = 0.035
lp = node_positions(left, scale, 0.05, min_h)
rp = node_positions(right, scale, 0.035, min_h)
xl, xr, w = 0.30, 0.66, 0.018
loff = [lo for lo, hi in lp]
roff = [lo for lo, hi in rp]
lsum = [hi - lo for lo, hi in lp]
rsum = [hi - lo for lo, hi in rp]
lcount = [n for _, n, _ in left]
rcount = [n for _, n, _ in right]
lused = [0.0] * len(left)
rused = [0.0] * len(right)
for i, j, n in flows:
    hl = lsum[i] * n / lcount[i]
    hr = rsum[j] * n / rcount[j]
    y0a = lp[i][1] - lused[i]
    y0b = y0a - hl
    y1a = rp[j][1] - rused[j]
    y1b = y1a - hr
    lused[i] += hl
    rused[j] += hr
    xm = (xl + w + xr) / 2
    verts = [(xl + w, y0a), (xm, y0a), (xm, y1a), (xr, y1a), (xr, y1b), (xm, y1b), (xm, y0b), (xl + w, y0b),
             (xl + w, y0a)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4,
             MPath.CURVE4, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=left[i][2], alpha=0.35, lw=0))
for (name, n, c), (lo, hi) in zip(left, lp):
    ax.add_patch(FancyBboxPatch((xl, lo), w, hi - lo, boxstyle="round,pad=0,rounding_size=0.004", fc=c, lw=0))
    ax.text(xl - 0.015, (lo + hi) / 2, f"{name}\n{n:,}", ha="right", va="center", fontsize=10, color=INK)
for (name, n, c), (lo, hi) in zip(right, rp):
    ax.add_patch(FancyBboxPatch((xr, lo), w, hi - lo, boxstyle="round,pad=0,rounding_size=0.004", fc=c, lw=0))
    bold = "bold" if name.startswith("Test") else "normal"
    ax.text(xr + w + 0.015, (lo + hi) / 2, f"{name}  {n:,}", ha="left", va="center", fontsize=10, color=INK,
            fontweight=bold)
# the line between real and synthetic data
ysep = (lp[1][0] + lp[2][1]) / 2
ax.plot([0.02, 0.98], [ysep + 0.005, ysep + 0.005], ls=(0, (4, 3)), color="#ec4647", lw=1)
ax.text(0.02, ysep - 0.03, "real above the line,\nsynthetic below.\nmax Jaccard of a synthetic text\nto any real test/val text: 0.32",
        ha="left", va="top", fontsize=8.5, color="#ec4647")
ax.set_title("Where every complaint went", fontsize=12, fontweight="bold", loc="center", color=INK)
fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.03)
fig.savefig(OUT / "slide_data_flow.png", dpi=270)
plt.close(fig)
print("data flow:", left, right)

# ---------------------------------------------------------------- backup slide: hallucination types (slide size)
fig, ax = plt.subplots(figsize=(8.9, 4.4))
x = np.arange(len(kinds))
bw = 0.26
for i, s in enumerate(SETUPS):
    m = [counts[s][k] for k, _ in kinds]
    bars = ax.bar(x + (i - 1) * (bw + 0.02), m, bw, color=COLOR[s], label=s)
    for xi, mi in zip(x, m):
        ax.text(xi + (i - 1) * (bw + 0.02), mi + 0.6, f"{mi:.1f}", ha="center", va="bottom", fontsize=10, color=INK)
ax.set_xticks(x)
ax.set_xticklabels(["wrong problem\n(H-problem)", "action claimed done\n(H-done)", "invented detail\n(H-fact)"],
                   fontsize=10.5, color=INK)
ax.set_ylabel("% of replies, test set, 3 seeds", fontsize=10)
ax.set_ylim(0, 36)
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.legend(ncol=3, loc="upper right", fontsize=10)
ax.set_title("Hallucinated replies by type (LLM judge, written rubric)", fontsize=12, fontweight="bold",
             loc="center", color=INK)
fig.subplots_adjust(left=0.09, right=0.98, top=0.9, bottom=0.16)
fig.savefig(OUT / "slide_hallucinations.png", dpi=270)
plt.close(fig)
