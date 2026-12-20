"""Collect public App Store reviews (Kazakhstan storefront) as raw candidates.

Source: Apple's public customer-reviews RSS feed
  https://itunes.apple.com/kz/rss/customerreviews/page=N/id=APP_ID/sortby=mostrecent/json
This is an official public feed (no HTML scraping, no login). It returns at most
the 500 most recent reviews per app (10 pages x 50).

Outputs
  data/raw/private/appstore_raw.jsonl  full feed records incl. reviewer nickname (local only, gitignored,
                                       shown at the defense as the original files)
  data/raw/pool.jsonl                  candidates for labeling: no nickname, PII scrubbed later in labeling;
                                       `group` = hash of the nickname so one author never spans two splits

Only reviews with rating <= 3 are kept as candidates: complaints are what we need.
"""

import argparse
import re
import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

APPS = {
    "kaspi": 1195076505, "wildberries": 597880187, "ozon": 407804998,
    "arbuz": 1406103840, "airba_fresh": 1619246461, "magnum_go": 1505755497,
    "glovo": 951812684, "wolt": 943905271, "post_kz": 1134852843,
    "yandex_eats": 1078986931, "temu": 1641486558, "lamoda": 777645417,
    "technodom": 1435756761, "sulpak": 6443963597, "flip": 1247349929,
    "cdek": 1384376966, "mechta": 1610963362, "jana_post": 1460570242,
}
# Words that signal a goods problem (damaged / wrong / late), Russian and Kazakh,
# incl. Kazakh typed without Kazakh letters. Used ONLY to order the labeling queue;
# whether a review is in scope is decided by hand.
GOODS_RE = re.compile(
    r"(сломан|разбит|поврежд|испорч|брак|помят|мят[аы]|порван|протух|тухл|просроч|протек|не работа|"
    r"не тот|не та |не то |не того|перепут|другой товар|другую|не мой|не хватал|недолож|не положил|"
    r"не привез|не доставил|опозд|задерж|до сих пор|не пришл|потерял|переносят|перенесли|жду|ждал|"
    r"сынған|сынып|сынык|бүлін|булин|зақым|закым|езіп|езип|жетпеді|жетпеди|кешік|кешик|әкелмеді|акелмеди|"
    r"басқа тауар|баска|жеткізбе|жеткизбе|келмеді|келмеди|бұзылған|бузылган|бұзылып|бузылып|шіріген|шириген|алмадым|алған жоқ)",
    re.IGNORECASE)
FEED = "https://itunes.apple.com/kz/rss/customerreviews/page={page}/id={app_id}/sortby={sort}/json"


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "dssc5113-course-project/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def collect(app, app_id, sort):
    rows = []
    for page in range(1, 11):
        try:
            data = fetch(FEED.format(page=page, app_id=app_id, sort=sort))
        except Exception as e:  # feed ends or temporary error
            print(f"  {app} page {page}: {e}")
            break
        entries = data.get("feed", {}).get("entry", [])
        if isinstance(entries, dict):
            entries = [entries]
        entries = [e for e in entries if "im:rating" in e and "content" in e]
        if not entries:
            break
        for e in entries:
            rows.append({
                "review_id": e["id"]["label"],
                "app": app,
                "app_id": app_id,
                "date": e.get("updated", {}).get("label", ""),
                "rating": int(e["im:rating"]["label"]),
                "author": e.get("author", {}).get("name", {}).get("label", ""),
                "title": e["title"]["label"],
                "text": e["content"]["label"],
                "url": f"https://apps.apple.com/kz/app/id{app_id}?see-all=reviews",
            })
        time.sleep(1.0)  # be polite to the feed
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rating", type=int, default=3)
    args = ap.parse_args()

    private = ROOT / "data/raw/private"
    private.mkdir(parents=True, exist_ok=True)
    seen, raw = set(), []
    for app, app_id in APPS.items():
        for sort in ("mostrecent", "mosthelpful"):
            rows = collect(app, app_id, sort)
            new = [r for r in rows if r["review_id"] not in seen]
            seen.update(r["review_id"] for r in new)
            raw.extend(new)
            print(f"{app:12s} {sort:11s} fetched={len(rows):4d} new={len(new):4d}")

    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(private / "appstore_raw.jsonl", "w", encoding="utf-8") as f:
        for r in raw:
            f.write(json.dumps({**r, "collected_at": stamp}, ensure_ascii=False) + "\n")

    pool, texts = [], set()
    for r in raw:
        if r["rating"] > args.max_rating:
            continue
        text = (r["title"].strip() + ". " + r["text"].strip()).strip()
        key = " ".join(text.lower().split())
        if key in texts:  # exact duplicate text
            continue
        texts.add(key)
        pool.append({
            "id": f"as_{r['app']}_{r['review_id']}",
            "source": "appstore",
            "app": r["app"],
            "url": r["url"],
            "date": r["date"][:10],
            "rating": r["rating"],
            "group": "author_" + hashlib.sha256(r["author"].encode()).hexdigest()[:12],
            "text": text,
            "relevance": len(GOODS_RE.findall(text)),
        })
    pool.sort(key=lambda p: -p["relevance"])  # stable: likely goods complaints first
    with open(ROOT / "data/raw/pool.jsonl", "w", encoding="utf-8") as f:
        for p in pool:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"raw reviews: {len(raw)}  candidates (rating<={args.max_rating}, deduplicated): {len(pool)}")


if __name__ == "__main__":
    main()
