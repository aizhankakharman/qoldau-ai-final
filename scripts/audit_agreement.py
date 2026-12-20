"""Agreement between the hallucination judge and the human audit (docs/PREREGISTRATION.md).

    python scripts/audit_agreement.py experiments/hallucination_audit/human_audit.json

Reads the audit sample (tools/make_hallucination_audit.py), the human verdicts downloaded from
audit.html and the judge's verdicts (experiments/hallucinations/), and writes
experiments/hallucination_audit/agreement.{json,md}: per setup and overall, the share of answers
where judge and human agree, Cohen's kappa, and each side's hallucination rate on the sample.
"""

import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from complaints.data import read_jsonl  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from judge_hallucinations import reply_sha  # noqa: E402  (the judge's own hash of the reply text)

AUDIT = ROOT / "experiments" / "hallucination_audit"


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in pairs) / n
    pa = sum(a for a, _ in pairs) / n
    pb = sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def main():
    human_path = Path(sys.argv[1]) if len(sys.argv) > 1 else AUDIT / "human_audit.json"
    sample = json.loads((AUDIT / "sample.json").read_text(encoding="utf-8"))
    human = json.loads(human_path.read_text(encoding="utf-8"))
    sha = hashlib.sha256(json.dumps(sample, ensure_ascii=False, indent=1).encode()).hexdigest()[:12]
    if human.get("sample_sha") != sha:
        sys.exit(f"human verdicts are for sample {human.get('sample_sha')}, the sample on disk is {sha}")
    hv = {it["k"]: it["verdict"] for it in human["items"] if it.get("verdict") in ("ok", "hallucinated")}
    missing = [it["k"] for it in sample if it["k"] not in hv]
    if missing:
        sys.exit(f"{len(missing)} sample items have no human verdict: {missing[:10]}")
    judge = {}
    for f in {it["file"] for it in sample}:
        for r in read_jsonl(ROOT / "experiments" / "hallucinations" / f):
            judge[(f, r["id"])] = r
    pairs = defaultdict(list)
    for it in sample:
        row = judge.get((it["file"], it["id"])) or {}
        if row and row.get("reply_sha") != reply_sha(it):
            sys.exit(f"judge verdict for {it['file']} {it['id']} is for another reply text: rerun the judge")
        j = row.get("verdict")
        if j not in ("ok", "hallucinated"):
            sys.exit(f"no judge verdict for {it['file']} {it['id']}: run the judge first")
        pair = (j == "hallucinated", hv[it["k"]] == "hallucinated")
        pairs[it["setup"]].append(pair)
        pairs["all"].append(pair)
    out = {}
    for name, ps in pairs.items():
        out[name] = {"n": len(ps), "agreement": sum(a == b for a, b in ps) / len(ps), "kappa": kappa(ps),
                     "judge_rate": sum(a for a, _ in ps) / len(ps), "human_rate": sum(b for _, b in ps) / len(ps)}
    clean = {k: {kk: (None if isinstance(vv, float) and math.isnan(vv) else vv) for kk, vv in v.items()}
             for k, v in out.items()}
    (AUDIT / "agreement.json").write_text(json.dumps(clean, indent=1))
    md = ["| setup | n | agreement | Cohen's kappa | judge: hallucinated | human: hallucinated |", "|---|---|---|---|---|---|"]
    for name in ["fewshot", "lora", "qlora", "all"]:
        if name in out:
            o = out[name]
            md.append(f"| {name} | {o['n']} | {100 * o['agreement']:.0f}% | "
                      f"{'n/a' if math.isnan(o['kappa']) else format(o['kappa'], '.2f')} | "
                      f"{100 * o['judge_rate']:.0f}% | {100 * o['human_rate']:.0f}% |")
    (AUDIT / "agreement.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
