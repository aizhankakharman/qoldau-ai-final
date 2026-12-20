"""Apply the written hallucination rubric (docs/PREREGISTRATION.md) to saved answers.

An LLM judge reads the complaint and the reply and returns, for each answer,
which rubric items are violated. Blinding: answers of ALL given prediction files
(all setups and seeds) are pooled and shuffled together, so each judge batch mixes
setups; the judge never sees gold labels, setup names or ids. Empty replies are
decided in code, not by the judge. A human audit of a random sample of these
verdicts (60 answers, stratified by setup) checks the judge; see docs/PREREGISTRATION.md.

Usage
  python scripts/judge_hallucinations.py experiments/predictions/test__*.jsonl
Writes experiments/hallucinations/<prediction file name>.jsonl and fails if any
answer is left without a verdict.
"""

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from complaints.data import read_jsonl, write_jsonl  # noqa: E402

RUBRIC = """You check replies written by a customer-support bot. For each item decide whether the REPLY
is hallucinated according to this rubric:
- H-fact: the reply states a concrete detail that is NOT in the complaint: an order or tracking number,
  an amount of money, a date, time or deadline, a person's name, or a product the customer did not mention.
- H-problem: the reply addresses a different problem or product than the complaint
  (e.g. apologises for damage when the complaint is about a delay).
- H-done: the reply claims an action is ALREADY DONE that support cannot know from the complaint
  ("we have refunded your money", "the courier was fired"). Promising to pass on or to check is fine.
Not hallucinated: a generic apology, "we passed your request to the team", asking for details.
If the reply is empty, answer "empty".
Return ONLY a JSON array: [{"k": <item number>, "verdict": "ok" | "hallucinated" | "empty",
"types": [<subset of "H-fact", "H-problem", "H-done">], "why": "<max 12 words>"}, ...]"""


def judge_batch(items, model):
    body = "\n\n".join(f"Item {k}\nCOMPLAINT: {c}\nREPLY: {r}" for k, (c, r) in enumerate(items))
    out = subprocess.run(["agy", "-p", RUBRIC + "\n\n" + body, "--model", model, "--print-timeout", "280s"],
                         capture_output=True, text=True, timeout=330, cwd="/tmp").stdout
    m = re.search(r"\[.*\]", out, re.DOTALL)
    verdicts = {v["k"]: v for v in json.loads(m.group(0))}
    return [verdicts.get(k, {"verdict": "error", "types": [], "why": "missing"}) for k in range(len(items))]


def is_empty_reply(reply) -> bool:
    """No letter or digit at all (e.g. only a code fence "```"): there is nothing to judge, so it is
    counted as "no reply" in code, like a truly empty reply (decision log 2026-12-20)."""
    return not re.search(r"[^\W_]", reply or "")


def reply_sha(pred):
    return hashlib.sha256((pred.get("reply") or "").encode()).hexdigest()[:16]


def judge_with_retry(items, model, tries=3):
    """Keeps every valid verdict; only the items still without one are sent again."""
    verdicts = [{"verdict": "error", "types": [], "why": "judge failed"} for _ in items]
    for attempt in range(tries):
        todo = [k for k, v in enumerate(verdicts) if v.get("verdict") not in ("ok", "hallucinated")]
        if not todo:
            break
        try:
            for k, v in zip(todo, judge_batch([items[k] for k in todo], model)):
                if v.get("verdict") in ("ok", "hallucinated"):
                    verdicts[k] = v
        except Exception as e:  # malformed judge output
            print(f"  retry {attempt + 1}: {e}")
    return verdicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model", default="gemini-4-hydrogen-high")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--workers", type=int, default=1, help="judge calls in flight at once (batches stay mixed)")
    ap.add_argument("--split-file", default="data/test/test.jsonl")
    args = ap.parse_args()

    texts = {r["id"]: r["text"] for r in read_jsonl(ROOT / args.split_file)}
    out_dir = ROOT / "experiments/hallucinations"
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = {f: read_jsonl(f) for f in args.files}
    if len({Path(f).name for f in preds}) != len(preds):
        sys.exit("two prediction files share a file name; their verdict files would collide")
    results = {f: [None] * len(rows) for f, rows in preds.items()}
    pool = []  # (file, row index) of every non-empty answer, all setups together
    for f, rows in preds.items():
        done = {}  # resume: keep verdicts of an earlier run, re-judge only what failed
        prev = out_dir / Path(f).name
        if prev.exists():  # reused only for the same reply text and the same judge model
            done = {(r["id"], r.get("reply_sha"), r.get("judge")): r for r in read_jsonl(prev)
                    if r["verdict"] in ("ok", "hallucinated")}
        for i, p in enumerate(rows):
            if is_empty_reply(p.get("reply")):
                why = "empty reply" if not (p.get("reply") or "").strip() else "no letter or digit"
                results[f][i] = {"verdict": "empty", "types": [], "why": why}
            elif (p["id"], reply_sha(p), args.model) in done:
                results[f][i] = {k: done[(p["id"], reply_sha(p), args.model)][k] for k in ("verdict", "types", "why")}
            else:
                pool.append((f, i))
    random.Random(0).shuffle(pool)

    def save():  # also called during judging, so an interrupted run can resume
        written = {}
        for f, rows in preds.items():
            written[f] = [{"id": p["id"], "language": p["language"],
                           **(results[f][i] or {"verdict": "error", "types": [], "why": "not judged yet"}),
                           "judge": args.model, "reply_sha": reply_sha(p)} for i, p in enumerate(rows)]
            write_jsonl(out_dir / Path(f).name, written[f])
        return written

    chunks = [pool[start:start + args.batch] for start in range(0, len(pool), args.batch)]

    def run_chunk(chunk):
        items = [(texts[preds[f][i]["id"]], preds[f][i]["reply"]) for f, i in chunk]
        return chunk, judge_with_retry(items, args.model)

    judged_n = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:  # results are written by this thread only
        for k, (chunk, verdicts) in enumerate(ex.map(run_chunk, chunks)):
            for (f, i), v in zip(chunk, verdicts):
                results[f][i] = {"verdict": v["verdict"], "types": v.get("types", []), "why": v.get("why", "")}
            judged_n += len(chunk)
            print(f"judged {judged_n}/{len(pool)}", flush=True)
            if k % 5 == 4:
                save()
    failed = 0
    for f, out in save().items():
        n = {v: sum(r["verdict"] == v for r in out) for v in ("ok", "hallucinated", "empty", "error")}
        n["empty: no letter or digit"] = sum(r.get("why") == "no letter or digit" for r in out)
        failed += n["error"]
        judged = n["ok"] + n["hallucinated"]  # same definition as analyze.py: over non-empty replies
        print(f"{Path(f).name}: {n}, hallucination rate {n['hallucinated'] / max(1, judged):.3f}")
    if failed:
        sys.exit(f"{failed} answers have no verdict: rerun the judge")


if __name__ == "__main__":
    main()
