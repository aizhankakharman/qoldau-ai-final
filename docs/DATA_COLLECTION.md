# How the real complaints were collected

Two sources, both public. The Kazakh product reviews from kaspi.kz were collected from public
product pages (1 to 3 star reviews, with their URLs) and labeled by me (profile name `colleague` in
the data); see the decision log in `docs/PREREGISTRATION.md`.

## 1. App Store reviews (automatic, official feed)

`python scripts/collect_appstore.py` reads Apple's public RSS feed of customer reviews for
18 shopping and delivery apps in the Kazakhstan storefront (Kaspi, Wildberries, Ozon, Arbuz,
Airba Fresh, MagnumGO, Glovo, Wolt, Post.kz, Yandex Eats, Temu, Lamoda, Technodom, Sulpak, Flip,
CDEK, Mechta, Jana Post): the 500 most recent and 500 most helpful reviews per app.
No HTML scraping and no login. Reviews with 1–3 stars become labeling candidates
(`data/raw/pool.jsonl`), sorted so that texts with goods-problem words come first.
The full feed records, with reviewer nicknames, stay on my laptop (`data/raw/private/`) and are
shown at the defense as the original files. The nickname is replaced by a hash (`group`), so one
author never ends up in two splits.

Collected on 2026-12-19: 7,984 reviews, 5,150 candidates with 1–3 stars.

## 2. Kaspi product reviews (Kazakh and mixed complaints)

The App Store feed has very few Kazakh complaints about goods, so Kazakh and mixed complaints
come from product reviews on kaspi.kz. They were collected with a small script that ran in a
normal browser session and read Kaspi's public review data for product pages (reviews with
1 to 3 stars), one request every 10 seconds, as `Crawl-delay: 10` in kaspi.kz/robots.txt asks;
product pages are not disallowed there. No login was used. The script was written with an AI
assistant (Claude). Reviewer names and order numbers were not kept; each review is stored with
its product URL, date and rating.

Each review is entered through the labeling tool (`/add` page) with platform, URL and date,
which appends it to `data/raw/manual.jsonl`. Several complaints from one author or about one
case get the same `case_id`, so they stay in one split.

## 3. Labeling

`python3 tools/label_app.py` → http://127.0.0.1:8765. For each candidate: in scope or not
(`docs/LABELING_RULES.md` §0), the four fields, and a privacy-cleaned text. Labels are appended
to `data/labels/labels.jsonl` (latest line per id wins). No model suggests labels.

## 4. Freezing the test set

`python3 scripts/build_real_splits.py` merges near-duplicates into groups, puts about 15% of
groups into `data/val/val_real.jsonl` and the rest into `data/test/test.jsonl` (≥ 300 complaints),
writes `data/test/SHA256SUMS` and `data/test/split_report.json`, and checks leakage against the
synthetic training set. The test set is committed and pushed before any training run.
