"""Generate synthetic training / validation complaints with Gemini models.

Every row is marked "synthetic": true and records which model wrote it.
Labels are fixed BEFORE generation: the script samples the four fields and a
writing style, and the model only writes a complaint (and a reply) that matches
them. So the gold label comes from the spec, not from the generator's judgement.

Generators (Google Antigravity CLI `agy`, rotated per batch for diversity):
  gemini-4-carbon-high, gemini-4-neon-high, gemini-helium-high, gemini-4-hydrogen-high

The test set did not exist when this ran, so the generator never saw a test complaint.

Usage:
  python scripts/generate_synthetic.py --batches 340 --per-batch 8 --workers 4
Rerunning resumes: finished batches in data/synthetic/batches/ are skipped.
"""

import argparse
import json
import random
import re
import subprocess
import math
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from complaints.langcheck import matches_language  # noqa: E402
from complaints.schema import ALLOWED  # noqa: E402

OUT = ROOT / "data/synthetic/batches"
REJECT_LOCK = threading.Lock()
GENERATORS = ["gemini-4-carbon-high", "gemini-4-neon-high", "gemini-helium-high", "gemini-4-hydrogen-high"]
# When the Gemini quota runs out, the remaining batches can be written by another model:
#   --generators claude-sonnet-5-5-medium   (recorded per row in "generator")

LANG_W = {"kk": 0.35, "ru": 0.35, "mixed": 0.30}
# Batches 0-92 were generated with the 3-class schema (damaged / wrong_item / late; wrong_item is
# normalized to wrong_or_incomplete when the splits are built). poor_quality was added on 2026-12-19,
# so later batches oversample it: pass --problem-weights (see generate_until_done.sh).
PROBLEM_W = {"damaged": 0.30, "wrong_or_incomplete": 0.25, "late": 0.25, "poor_quality": 0.20}
REQUEST_W = {"refund": 0.25, "replacement": 0.15, "delivery": 0.15, "compensation": 0.07, "other": 0.08, "none": 0.30}
PRODUCT_W = {"food_grocery": 0.14, "ready_food": 0.10, "electronics": 0.14, "home_appliances": 0.10,
             "clothing_shoes": 0.14, "beauty_health": 0.07, "home_goods": 0.09, "kids_toys": 0.06,
             "other": 0.06, "unspecified": 0.10}
PRODUCT_HINTS = {
    "food_grocery": ["eggs", "milk", "watermelon", "meat", "bread", "yogurt", "apples", "bottled water", "sausage", "kazy"],
    "ready_food": ["pizza", "burger", "sushi set", "shawarma", "plov from a cafe", "lagman", "chicken wings", "manty"],
    "electronics": ["smartphone", "headphones", "phone case", "screen protector glass", "power bank", "laptop", "smart watch", "charger"],
    "home_appliances": ["electric kettle", "microwave", "vacuum cleaner", "iron", "hair dryer", "blender", "air fryer"],
    "clothing_shoes": ["sneakers", "winter jacket", "dress", "jeans", "handbag", "boots", "school uniform", "hoodie"],
    "beauty_health": ["perfume", "face cream", "shampoo", "vitamins", "lipstick", "toothbrush", "medicine from a pharmacy"],
    "home_goods": ["frying pan", "set of plates", "chair", "bedding set", "curtains", "shelf", "laundry detergent"],
    "kids_toys": ["toy car", "doll", "lego-like constructor", "diapers", "baby formula", "kids scooter"],
    "other": ["book", "car tire", "bouquet of flowers", "dumbbells", "cat food", "bicycle"],
    "unspecified": ["(do not name any product: say only 'order' / 'parcel': заказ, посылка, тапсырыс, сәлемдеме)"],
}
CHANNELS = ["App Store review of a delivery/marketplace app", "message to customer support chat",
            "Instagram comment under a shop's post", "2GIS review of a shop", "Telegram message to a shop"]
STYLES = ["calm and short", "angry, some CAPS, exclamation marks", "sarcastic", "polite but disappointed",
          "very short, one sentence, no punctuation", "detailed, 3-4 sentences with a small story"]
KEYBOARD_KK = ["uses proper Kazakh letters (ә і ң ғ ү ұ қ ө)",
               "types WITHOUT Kazakh letters, as on a Russian keyboard (і->и, ү/ұ->у, қ->к, ғ->г, ң->н, ә->а, ө->о)"]

LANG_RULES = {
    "kk": ("KAZAKH. Every clause must have Kazakh grammar (Kazakh verbs and endings). Russian nouns used as "
           "loanwords inside a Kazakh clause are fine and realistic (заказ, курьер, доставка, размер), "
           "but NO clause may be in Russian and NO Russian verbs/adjectives as predicates."),
    "ru": ("RUSSIAN. Every clause in Russian grammar. At most one single Kazakh word like 'рахмет' or 'ғой' is allowed, "
           "no Kazakh clauses."),
    "mixed": ("MIXED Kazakh-Russian code-switching (шала қазақша). At least one full clause in Kazakh grammar AND at least "
              "one full clause in Russian grammar, e.g. 'Продукты алдырдым, яйца все разбиты, ақшамды қайтарыңдар'."),
}
REQUEST_RULES = {
    "refund": "the customer explicitly asks for their money back (or to cancel and refund)",
    "replacement": "the customer explicitly asks to exchange it / send the correct or intact item / send the missing item",
    "delivery": "the customer explicitly asks where the order is / when it will arrive / to deliver it now",
    "compensation": "the customer explicitly asks for a discount, promo code, bonus or partial compensation",
    "other": "the customer explicitly asks for something else (e.g. call me back, punish the courier, check the warehouse)",
    "none": "NO explicit request at all: only venting, a rhetorical question, or a warning to other buyers",
}
PROBLEM_RULES = {
    "damaged": "the goods arrived broken / crushed / torn / spoiled / leaking / not working",
    "wrong_or_incomplete": ("a different product, size, colour or model arrived than ordered or shown in the photo, "
                            "OR some parts or items are missing from the order (vary between the two)"),
    "late": "the order is late, still not delivered, the date was moved, or the parcel is lost",
    "poor_quality": ("the item arrived on time, intact, correct and complete, but its quality is bad: it broke or wore "
                     "out after a few days of use, works badly, thin or cheap material, bad smell, poor fit. "
                     "Do NOT say it arrived broken or that it is a different item"),
}


def wchoice(rng, weights):
    keys = list(weights)
    return rng.choices(keys, weights=[weights[k] for k in keys])[0]


def request_weights(problem_type):
    """damaged / poor_quality: the item arrived, so a delivery request cannot be about that problem
    (by the request-first rule such a text would be labeled late, not as the spec says)."""
    if problem_type in ("damaged", "poor_quality"):
        return {k: v for k, v in REQUEST_W.items() if k != "delivery"}
    return REQUEST_W


def sample_spec(rng, lang):
    product = wchoice(rng, PRODUCT_W)
    problem_type = wchoice(rng, PROBLEM_W)
    spec = {
        "language": lang,
        "problem_type": problem_type,
        "customer_request": wchoice(rng, request_weights(problem_type)),
        "product": product,
        "product_hint": rng.choice(PRODUCT_HINTS[product]),
        "channel": rng.choice(CHANNELS),
        "style": rng.choice(STYLES),
        "typos": rng.random() < 0.35,
    }
    if lang in ("kk", "mixed"):
        spec["keyboard"] = rng.choice(KEYBOARD_KK)
    return spec


def build_prompt(specs):
    lines = []
    for i, s in enumerate(specs):
        lines.append(
            f"{i}. language: {LANG_RULES[s['language']]}\n"
            f"   problem: {PROBLEM_RULES[s['problem_type']]}\n"
            f"   product: {s['product_hint']}\n"
            f"   request: {REQUEST_RULES[s['customer_request']]}\n"
            f"   channel: {s['channel']}; tone: {s['style']}; "
            f"{'a few realistic typos' if s['typos'] else 'no typos'}"
            + (f"; keyboard: {s['keyboard']}" if "keyboard" in s else "")
        )
    return (
        "You write SYNTHETIC training data for a course project on customer-complaint understanding in Kazakhstan.\n"
        "For each numbered spec below write:\n"
        "  complaint: one realistic customer complaint (1-4 sentences) that matches the spec exactly;\n"
        "  reply: a short polite reply from customer support (1-2 sentences) that apologises and addresses the "
        "problem and the request. Reply language: Kazakh for kk, Russian for ru, and for mixed the language that "
        "dominates the complaint. Use correct literary Kazakh in Kazakh replies.\n"
        "Rules: no names of people, no phone numbers, no addresses, no order numbers. The reply must NOT invent facts "
        "(no amounts, dates, order numbers, names, specific promises like 'refund within 24 hours'); it may say the "
        "request was passed to the team or will be checked.\n"
        "Make the complaints different from each other in wording and length. Do not translate, do not explain.\n\n"
        + "\n".join(lines)
        + '\n\nOutput ONLY a JSON array, one object per spec, in order: [{"i": 0, "complaint": "...", "reply": "..."}, ...]'
    )


def check_item(spec, item):
    """Cheap automatic filters; the gold label is the spec."""
    c, r = item.get("complaint", "").strip(), item.get("reply", "").strip()
    if not (8 <= len(c) <= 600) or not (8 <= len(r) <= 400):
        return "length"
    if not matches_language(c, spec["language"]):
        return "language_mismatch"
    if re.search(r"\d{6,}|\+7\s?\d", c + r):
        return "pii_like_number"
    return None


def last_json_array(text):
    """The last well-formed JSON array in the output (models sometimes print a
    broken attempt first and a corrected one after it)."""
    dec = json.JSONDecoder()
    for pos in reversed([i for i, ch in enumerate(text) if ch == "["]):
        try:
            obj, _ = dec.raw_decode(text[pos:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, list) and obj and all(isinstance(x, dict) for x in obj):
            return obj
    return None


def run_batch(b, per_batch, seed, generators=GENERATORS):
    path = OUT / f"batch_{b:04d}.jsonl"
    if path.exists():
        return b, "skip", 0
    rng = random.Random(seed * 100003 + b)
    lang = wchoice(rng, LANG_W)  # one language per batch keeps the prompt focused
    specs = [sample_spec(rng, lang) for _ in range(per_batch)]
    model = generators[b % len(generators)]
    prompt = build_prompt(specs)
    try:
        proc = subprocess.run(["agy", "-p", prompt, "--model", model, "--print-timeout", "280s"],
                              capture_output=True, text=True, timeout=330, cwd="/tmp")
        out = proc.stdout + ("\n--- stderr ---\n" + proc.stderr if not proc.stdout.strip() else "")
    except subprocess.TimeoutExpired:
        return b, "timeout", 0
    items = last_json_array(out)
    if items is None:
        (OUT / "failed").mkdir(exist_ok=True)
        (OUT / "failed" / f"batch_{b:04d}.txt").write_text(out)
        return b, "no_json", 0
    (OUT / "failed" / f"batch_{b:04d}.txt").unlink(missing_ok=True)
    numbers = [x.get("i") for x in items if isinstance(x, dict)]
    by_i = {x.get("i"): x for x in items if isinstance(x, dict) and isinstance(x.get("i"), int)}
    if sorted(numbers, key=str) != sorted(range(len(specs)), key=str):  # exactly 0..n-1, each once  # mis-numbered output could shift labels: drop the batch
        (OUT / "failed").mkdir(exist_ok=True)
        (OUT / "failed" / f"batch_{b:04d}.txt").write_text(out)
        return b, "bad_numbering", 0
    rows, rejected = [], []
    for i, spec in enumerate(specs):
        item = by_i.get(i)
        if item is None:
            rejected.append({"i": i, "reason": "missing"})
            continue
        reason = check_item(spec, item)
        label = {k: spec[k] for k in ("product", "problem_type", "customer_request", "language")}
        row = {"id": f"syn_b{b:04d}_{i}", "synthetic": True, "generator": model, "batch": b,
               "text": item["complaint"].strip(), "label": label, "reply": item["reply"].strip(), "spec": spec}
        if reason:
            rejected.append({**row, "reason": reason})
        else:
            rows.append(row)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if rejected:
        with REJECT_LOCK, open(OUT / "rejected.jsonl", "a", encoding="utf-8") as f:
            for r in rejected:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return b, model, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=340)
    ap.add_argument("--per-batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5113)
    ap.add_argument("--generators", nargs="+", default=GENERATORS)
    ap.add_argument("--problem-weights", default="",
                    help="e.g. damaged=0.2,wrong_or_incomplete=0.25,late=0.15,poor_quality=0.4")
    args = ap.parse_args()
    if args.problem_weights:
        # specs are sampled in worker THREADS of this process, so the module-level dict is shared
        try:
            weights = {k.strip(): float(v) for k, v in (kv.split("=") for kv in args.problem_weights.split(","))}
        except ValueError:
            sys.exit("--problem-weights: expected name=weight pairs separated by commas")
        if (len(weights) != len(args.problem_weights.split(",")) or set(weights) != set(ALLOWED["problem_type"])
                or not all(math.isfinite(w) and w >= 0 for w in weights.values()) or sum(weights.values()) <= 0):
            sys.exit(f"--problem-weights: need one non-negative weight per {ALLOWED['problem_type']}")
        PROBLEM_W.clear()
        PROBLEM_W.update(weights)
    assert set(PROBLEM_W) == set(ALLOWED["problem_type"])
    for f in ALLOWED["product"]:
        assert f in PRODUCT_W and f in PRODUCT_HINTS
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(run_batch, b, args.per_batch, args.seed, args.generators) for b in range(args.batches)]
        for fut in as_completed(futs):
            b, status, n = fut.result()
            total += n
            print(f"batch {b:04d} {status:24s} kept={n} total={total}", flush=True)


if __name__ == "__main__":
    main()
