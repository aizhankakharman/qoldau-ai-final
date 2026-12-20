"""Duplicate / near-duplicate detection with character 5-gram Jaccard similarity.

Near-duplicates (same author, same case, copy-pasted text) must stay in one
split, otherwise the model is tested on something it has effectively seen.
"""

import re


def shingles(text, n=5):
    t = re.sub(r"\s+", " ", text.lower()).strip()
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def near_duplicate_pairs(texts_a, texts_b=None, threshold=0.6):
    """All pairs (i, j, sim) with sim >= threshold. Within one list if texts_b is None."""
    sa = [shingles(t) for t in texts_a]
    sb = sa if texts_b is None else [shingles(t) for t in texts_b]
    pairs = []
    for i, x in enumerate(sa):
        start = i + 1 if texts_b is None else 0
        for j in range(start, len(sb)):
            s = jaccard(x, sb[j])
            if s >= threshold:
                pairs.append((i, j, s))
    return pairs


def max_similarity(texts_a, texts_b):
    """For every text in A, the highest similarity to any text in B (leakage check)."""
    sb = [shingles(t) for t in texts_b]
    out = []
    for t in texts_a:
        x = shingles(t)
        out.append(max((jaccard(x, y) for y in sb), default=0.0))
    return out
