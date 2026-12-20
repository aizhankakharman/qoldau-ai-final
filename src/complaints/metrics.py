"""Scoring of saved predictions.

Main metric: exact-match accuracy averaged over the four JSON fields.
An answer whose JSON is invalid scores 0 on all four fields.
"""

import re

from .schema import FIELDS, normalize_label

KK_LETTERS = re.compile(r"[әіңғүұқөһ]", re.IGNORECASE)


def item_scores(pred, gold):
    """Per-item scores: one 0/1 value per field and their mean.

    pred: dict with keys "fields" (normalized dict or None) and "valid_json" (bool)
    gold: label dict
    """
    gold = normalize_label(gold)
    if not pred["valid_json"] or pred["fields"] is None:
        per_field = {f: 0.0 for f in FIELDS}
    else:
        per_field = {f: float(pred["fields"][f] == gold[f]) for f in FIELDS}
    return {**per_field, "mean_em": sum(per_field.values()) / len(FIELDS)}


def reply_language_ok(reply, gold_language):
    """Reply language check: kk -> Kazakh letters present, ru -> none,
    mixed -> either language is accepted. Used for error analysis only."""
    has_kk = bool(KK_LETTERS.search(reply or ""))
    if gold_language == "kk":
        return has_kk
    if gold_language == "ru":
        return not has_kk
    return True


def summarize(rows):
    """rows: list of saved prediction records (see scripts/run_experiment.py).
    Returns aggregate metrics, overall and per language."""
    def agg(subset):
        n = len(subset)
        if n == 0:
            return {"n": 0}
        out = {"n": n}
        scores = [item_scores(r, r["gold"]) for r in subset]
        for k in FIELDS + ["mean_em"]:
            out[k] = sum(s[k] for s in scores) / n
        out["valid_json"] = sum(r["valid_json"] for r in subset) / n
        out["reply_lang_ok"] = sum(reply_language_ok(r["reply"], r["gold"]["language"]) for r in subset) / n
        return out

    result = {"all": agg(rows)}
    for lang in ["kk", "ru", "mixed"]:
        result[lang] = agg([r for r in rows if r["gold"]["language"] == lang])
    return result
