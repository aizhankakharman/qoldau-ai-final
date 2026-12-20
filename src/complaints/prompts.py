"""Prompt used by all three setups.

Few-shot: system prompt + k example dialogues + the complaint.
LoRA / QLoRA: system prompt + the complaint (the examples are learned instead).
The system prompt is the same in every setup, so the only difference between
setups is the adaptation method.
"""

import random

from .schema import ALLOWED, format_target

SYSTEM_PROMPT = (
    "You process customer complaints from Kazakhstan about goods that arrived damaged, wrong or "
    "incomplete, late, or of poor quality. Complaints are in Kazakh, Russian or a mix of both.\n"
    "Answer in two parts.\n"
    "Line 1: a JSON object with exactly these keys and one allowed value each:\n"
    f'  "product": one of {ALLOWED["product"]}\n'
    f'  "problem_type": one of {ALLOWED["problem_type"]}: damaged = arrived broken, spoiled or not '
    "working; wrong_or_incomplete = not what was ordered or shown, or parts missing; late = late or not "
    "delivered; poor_quality = arrived fine but quality is bad (broke after use, bad material, poor fit). "
    "If several apply, take the one the customer's request is about, otherwise "
    "damaged > wrong_or_incomplete > late > poor_quality\n"
    f'  "customer_request": one of {ALLOWED["customer_request"]}\n'
    f'  "language": one of {ALLOWED["language"]} (kk = Kazakh, ru = Russian, mixed = both)\n'
    "Line 2: a short polite reply to the customer in the language of the complaint "
    "(for a mixed complaint, its main language). Do not invent order numbers, amounts, dates or names."
)


def build_messages(text, shots=()):
    """Chat messages for one complaint. `shots` are training rows used as examples."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for s in shots:
        messages.append({"role": "user", "content": s["text"]})
        messages.append({"role": "assistant", "content": format_target(s["label"], s["reply"])})
    messages.append({"role": "user", "content": text})
    return messages


def select_shots(train_rows, k, seed):
    """Pick k few-shot examples from the training set.

    The seed decides which examples are used: this is what "3 seeds" means for
    the prompting baseline (greedy decoding itself has no randomness).
    One example per language first (kk, ru, mixed), then the rest; no two
    examples share a problem_type while that is possible (with k=4 and four
    problem types, every type is shown once).
    """
    rng = random.Random(seed)
    rows = sorted(train_rows, key=lambda r: r["id"])
    chosen, used_problems = [], set()
    for lang in ["kk", "ru", "mixed"][:k]:
        pool = [r for r in rows if r["label"]["language"] == lang
                and r["label"]["problem_type"] not in used_problems and len(r["text"]) < 300]
        pick = rng.choice(pool)
        chosen.append(pick)
        used_problems.add(pick["label"]["problem_type"])
    while len(chosen) < k:
        rest = [r for r in rows if r not in chosen and len(r["text"]) < 300]
        unused = [r for r in rest if r["label"]["problem_type"] not in used_problems]
        pick = rng.choice(unused or rest)
        chosen.append(pick)
        used_problems.add(pick["label"]["problem_type"])
    rng.shuffle(chosen)
    return chosen
