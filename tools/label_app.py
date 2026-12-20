"""Local stdlib-only web tool for hand-labeling complaints (DSSC5113, option C).

Run:
    python3 tools/label_app.py
Serves http://127.0.0.1:8765 (binds to 127.0.0.1 only).
"""

import argparse
import hmac
import re
import datetime
import html
import json
import sys
import threading
import time
from collections import Counter
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from complaints.privacy import has_kazakh_letters, scrub  # noqa: E402
from complaints.schema import ALLOWED, FIELDS  # noqa: E402

TARGET_INCLUDED = 360
PLATFORMS = (
    "google_play",
    "2gis",
    "kaspi_reviews",
    "instagram",
    "telegram",
    "other",
)

# Short one-line rule reminders adapted directly from docs/LABELING_RULES.md.
RULE_REMINDERS = {
    "include": (
        "Keep complaints about goods: arrived damaged, wrong or incomplete, late / not at all, "
        "or poor quality. Drop app/UI/payment/price-only, refund-delay-only, courier "
        "rudeness-only, praise, spam, or <3 words."
    ),
    "text_clean": (
        "Remove or replace people's names, phones, addresses, order/tracking/card numbers "
        "with [NAME], [PHONE], [ADDRESS], [ORDER]. Shop and app names stay."
    ),
    "product": (
        "Pick the category of the goods the complaint is about (several products: take the "
        "one the problem is about or first named; shop/service name alone -> unspecified). "
        "Only from the text: the source link does not count; no item named -> unspecified."
    ),
    "problem_type": (
        "Two problems in one complaint: take the problem the customer's request is about; "
        "otherwise priority damaged > wrong_or_incomplete > late > poor_quality. "
        "Broke after a period of use = poor_quality; arrived broken = damaged."
    ),
    "customer_request": (
        "Only an explicit request counts (do not infer refund from anger; rhetorical "
        "question -> none; order-status question -> delivery; two requests -> first)."
    ),
    "language": (
        "Unit is the clause (grammar): loanwords do not make it mixed; Kazakh without "
        "Kazakh letters is still kk; >=1 Russian and >=1 Kazakh clause -> mixed."
    ),
}


def _esc(value: object) -> str:
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def _norm_text_key(text: str) -> str:
    return " ".join((text or "").lower().split())


def _is_included(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("yes", "true", "1")
    return False


def _parse_include_input(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("yes", "true", "1"):
            return True
        if v in ("no", "false", "0"):
            return False
    raise ValueError("Please select 'yes' or 'no' for include.")


def _seconds_since(rendered_at: str) -> float | None:
    """Seconds between rendering the item page and saving it (audit of rubber-stamping)."""
    try:
        sec = time.time() - float(rendered_at)
    except (TypeError, ValueError):
        return None
    return round(sec, 1) if 0 <= sec < 86400 else None


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


class ReferenceChanged(ValueError):
    """The other annotator re-saved the label between rendering the review page and saving it."""


class LabelStore:
    """File-backed store for raw pools and append-only human labels."""

    def __init__(self, base_dir: Path | str = ROOT, annotator: str = "", review: bool = False,
                 blind_n: int | None = None) -> None:
        self.base_dir = Path(base_dir)
        # owner's labels -> labels.jsonl; a second annotator gets a separate file,
        # so their labels never mix silently with the owner's (used for agreement)
        self.annotator = (annotator or "").strip().lower()
        if self.annotator and not re.fullmatch(r"[a-z0-9_]{1,32}", self.annotator):
            # a name that cannot become a file name must not fall back to the owner's labels.jsonl
            raise ValueError("annotator name: latin letters, digits and _ only (e.g. aigerim)")
        if review and self.annotator:
            raise ValueError("review mode is for the owner only (no --annotator)")
        self.pool_path = self.base_dir / "data" / "raw" / "pool.jsonl"
        self.manual_path = self.base_dir / "data" / "raw" / "manual.jsonl"
        name = f"labels_{self.annotator}.jsonl" if self.annotator else "labels.jsonl"
        self.labels_path = self.base_dir / "data" / "labels" / name
        # Review mode (owner): the queue is the items the other annotators labeled. A fixed
        # random subset is labeled blind first (their labels hidden: honest agreement);
        # on the rest their label is pre-filled and the owner confirms or corrects it.
        self.review = review
        self.blind_path = self.base_dir / "data" / "labels" / "review_blind_ids.json"
        self._blind: list[str] = self._load_or_freeze_blind(blind_n) if review else []

    def load_reference_labels(self) -> dict[str, dict]:
        """Latest label per id from the other annotators' files (labels_<name>.jsonl).
        An id labeled by several of them: the alphabetically first annotator's label."""
        ref: dict[str, dict] = {}
        for path in sorted((self.base_dir / "data" / "labels").glob("labels_*.jsonl"), reverse=True):
            latest: dict[str, dict] = {}
            for row in _read_jsonl(path):
                if row.get("id"):
                    latest[str(row["id"])] = row
            ref.update(latest)  # reverse order: the first annotator is written last and wins
        return ref

    def _load_or_freeze_blind(self, n_arg: int | None) -> list[str]:
        """The blind subset is drawn once and written to disk, so it never changes later
        (new labels by the others, a restart) and an item already seen pre-filled never
        becomes 'blind'. Stratified: an equal share from each annotator, seed 0."""
        if self.blind_path.exists():
            frozen = json.loads(self.blind_path.read_text(encoding="utf-8"))
            if not isinstance(frozen.get("ids"), list):
                raise ValueError(f"{self.blind_path} has no 'ids' list; restore it from git history or a backup")
            if n_arg is not None and frozen.get("n_requested") != n_arg:
                print(f"review: blind subset already frozen in {self.blind_path.name} "
                      f"({len(frozen['ids'])} ids); --blind {n_arg} ignored", file=sys.stderr)
            return list(frozen["ids"])
        n = 60 if n_arg is None else n_arg
        if n < 1:
            raise ValueError("--blind must be at least 1")
        import random
        # ids the owner already labeled are not drawn: they are not in the review queue, and an
        # item the owner has seen (pre-filled or not) must never count as blind
        own = set(self.load_latest_labels())
        known = {str(it.get("id", "")) for it in self.load_manual() + self.load_pool()}
        by_annotator: dict[str, list[str]] = {}
        for item_id, row in self.load_reference_labels().items():
            if item_id not in own and item_id in known:
                by_annotator.setdefault(str(row.get("annotator", "")), []).append(item_id)
        if not by_annotator:
            raise ValueError("review mode: no labels_<name>.jsonl to review yet")
        rng = random.Random(0)
        per = max(1, n // len(by_annotator))
        ids: list[str] = []
        for name in sorted(by_annotator):
            pool = sorted(by_annotator[name])
            ids += rng.sample(pool, min(per, len(pool)))
        # an annotator with fewer items than their share: fill up from the others
        taken = set(ids)
        rest = sorted(i for v in by_annotator.values() for i in v if i not in taken)
        ids += rng.sample(rest, min(max(0, n - len(ids)), len(rest)))
        ids = rng.sample(ids, min(n, len(ids)))  # also trims when n < number of annotators
        if len(ids) < n:
            raise ValueError(f"review: only {len(ids)} reviewable labels, fewer than --blind {n}; "
                             f"wait for more labels or pass a smaller --blind")
        self.blind_path.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        tmp = self.blind_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(
            {"seed": 0, "n_requested": n, "per_annotator": per, "created_at": stamp,
             "annotators": {k: len(v) for k, v in sorted(by_annotator.items())}, "ids": ids},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.replace(self.blind_path)  # atomic: a half-written file can never be read as the frozen draw
        drawn = Counter(str(self.load_reference_labels()[i].get("annotator", "")) for i in ids)
        print(f"review: froze a blind subset of {len(ids)} (requested {n}): {dict(sorted(drawn.items()))}",
              file=sys.stderr)
        return ids

    def missing_reference_items(self) -> list[str]:
        """Ids the others labeled that are not in pool/manual: they cannot be reviewed."""
        known = {str(it.get("id", "")) for it in self.load_manual() + self.load_pool()}
        return sorted(set(self.load_reference_labels()) - known)

    def review_kind(self, item_id: str) -> str:
        """'blind' | 'prefilled' | 'own' (not labeled by anyone else) | '' (not review mode)."""
        if not self.review:
            return ""
        if item_id in self._blind:
            return "blind"
        return "prefilled" if item_id in self.load_reference_labels() else "own"

    def load_pool(self) -> list[dict]:
        return _read_jsonl(self.pool_path)

    def load_manual(self) -> list[dict]:
        return _read_jsonl(self.manual_path)

    def load_ordered_items(
        self,
        app: str = "",
        kk_only: bool = False,
        source: str = "",
    ) -> list[dict]:
        """Return candidate items ordered: manual first, then Kazakh-letter pool, then rest."""
        manual = self.load_manual()
        pool = self.load_pool()
        seen_ids: set[str] = set()
        combined: list[dict] = []
        for item in manual + pool:
            item_id = str(item.get("id", ""))
            if not item_id or item_id in seen_ids:
                continue
            seen_ids.add(item_id)
            combined.append(item)

        def _sort_tier(item: dict) -> int:
            # manual first; then pool items with goods-problem words ("relevance",
            # set by scripts/collect_appstore.py), Kazakh ones before Russian; then the rest
            if item.get("source") == "manual":
                return 0
            relevant = int(item.get("relevance", 0) or 0) > 0
            kazakh = has_kazakh_letters(str(item.get("text", "")))
            if relevant and kazakh:
                return 1
            if relevant:
                return 2
            return 3

        combined.sort(key=_sort_tier)
        if self.review:
            # only what the others labeled; the blind subset first, in its frozen order
            ref = self.load_reference_labels()
            blind_pos = {item_id: i for i, item_id in enumerate(self._blind)}
            combined = [it for it in combined if str(it.get("id", "")) in ref]
            combined.sort(key=lambda it: blind_pos.get(str(it.get("id", "")), len(blind_pos)))

        out: list[dict] = []
        for item in combined:
            if source and item.get("source") != source:
                continue
            if app:
                item_app = item.get("app") or item.get("platform") or ""
                item_plat = item.get("platform") or ""
                if app not in (item_app, item_plat):
                    continue
            if kk_only and not has_kazakh_letters(str(item.get("text", ""))):
                continue
            out.append(item)
        return out

    def get_item(self, item_id: str) -> dict | None:
        for item in self.load_manual() + self.load_pool():
            if item.get("id") == item_id:
                return item
        return None

    def distinct_apps(self) -> list[str]:
        apps: set[str] = set()
        for item in self.load_manual() + self.load_pool():
            val = item.get("app") or item.get("platform")
            if val:
                apps.add(str(val))
        return sorted(apps)

    def load_all_label_events(self) -> list[dict]:
        return _read_jsonl(self.labels_path)

    def load_latest_labels(self) -> dict[str, dict]:
        """Latest line for an id wins."""
        latest: dict[str, dict] = {}
        for row in self.load_all_label_events():
            item_id = row.get("id")
            if item_id:
                latest[str(item_id)] = row
        return latest

    def get_unlabeled_queue(
        self,
        app: str = "",
        kk_only: bool = False,
        source: str = "",
    ) -> list[dict]:
        labeled_ids = set(self.load_latest_labels().keys())
        return [
            item
            for item in self.load_ordered_items(app=app, kk_only=kk_only, source=source)
            if item.get("id") not in labeled_ids
        ]

    def save_label(
        self,
        item_id: str,
        include: bool | str,
        text_clean: str = "",
        product: str = "",
        problem_type: str = "",
        customer_request: str = "",
        language: str = "",
        note: str = "",
        review_seconds: float | None = None,
        reference_seen: str | None = None,
    ) -> dict:
        """Validate and append a label record to data/labels/labels.jsonl."""
        clean_id = (item_id or "").strip()
        if not clean_id:
            raise ValueError("Missing item id.")

        inc = _parse_include_input(include)
        field_values = {
            "product": (product or "").strip(),
            "problem_type": (problem_type or "").strip(),
            "customer_request": (customer_request or "").strip(),
            "language": (language or "").strip(),
        }

        if inc:
            missing_or_bad = [
                f for f in FIELDS if field_values[f] not in ALLOWED[f]
            ]
            if missing_or_bad:
                raise ValueError(
                    "Invalid or missing required fields for included complaint: "
                    + ", ".join(missing_or_bad)
                )
        else:
            for f in FIELDS:
                if field_values[f] and field_values[f] not in ALLOWED[f]:
                    raise ValueError(f"Invalid value for {f}: {field_values[f]}")

        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        record = {
            "id": clean_id,
            "include": inc,
            "text_clean": text_clean if text_clean is not None else "",
            "product": field_values["product"],
            "problem_type": field_values["problem_type"],
            "customer_request": field_values["customer_request"],
            "language": field_values["language"],
            "note": (note or "").strip(),
            "labeled_at": stamp,
            "annotator": self.annotator or "owner",
        }
        if not self.annotator:
            # What the owner saw the FIRST time they labeled this id decides the mode, and the
            # other label is snapshotted as it was then (the others keep re-saving; latest wins
            # there). Later re-saves, in review mode or not, inherit both.
            events = [r for r in self.load_all_label_events() if str(r.get("id")) == clean_id]
            stamped = next((r for r in events if "review_mode" in r), None)
            if stamped is not None:
                record["review_mode"] = stamped["review_mode"]
                record["reference"] = stamped.get("reference")
            elif events and self.review:
                record["review_mode"] = "own"  # labeled independently before the review
                record["reference"] = None
            elif self.review:
                kind = self.review_kind(clean_id)
                ref = self.load_reference_labels().get(clean_id)
                if kind == "prefilled" and ref is not None and reference_seen is not None \
                        and str(ref.get("labeled_at", "")) != reference_seen:
                    # the other annotator re-saved after the page was shown: the snapshot would
                    # not be what the owner confirmed
                    raise ReferenceChanged("Помощник только что изменил эту метку. Показана новая версия: проверь ещё раз.")
                record["review_mode"] = kind
                record["reference"] = (
                    {k: ref.get(k) for k in ("annotator", "labeled_at", "include", *FIELDS)} if ref else None
                )
            if review_seconds is not None and "review_mode" in record:
                record["review_seconds"] = review_seconds

        self.labels_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.labels_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def next_manual_id(self) -> str:
        """Compute next free manual ID: man_0001, man_0002, ..."""
        max_num = 0
        for item in self.load_manual():
            raw_id = str(item.get("id", ""))
            if raw_id.startswith("man_"):
                suffix = raw_id[4:]
                if suffix.isdigit():
                    max_num = max(max_num, int(suffix))
        return f"man_{max_num + 1:04d}"

    def find_duplicate_ids(self, text: str) -> list[str]:
        target = _norm_text_key(text)
        if not target:
            return []
        dups: list[str] = []
        for item in self.load_manual() + self.load_pool():
            if _norm_text_key(str(item.get("text", ""))) == target:
                dups.append(str(item.get("id", "")))
        return dups

    def add_manual(
        self,
        text: str,
        platform: str,
        url: str = "",
        date_seen: str = "",
        case_id: str = "",
    ) -> tuple[dict, list[str]]:
        """Append a manual complaint to data/raw/manual.jsonl.

        Returns (record, duplicate_ids_found_before_insert).
        """
        raw_text = (text or "").strip()
        if not raw_text:
            raise ValueError("Complaint text must not be empty.")
        plat = (platform or "").strip()
        if plat not in PLATFORMS:
            raise ValueError(f"Platform must be one of: {', '.join(PLATFORMS)}")

        clean_url = (url or "").strip()
        clean_date = (date_seen or "").strip() or datetime.date.today().isoformat()
        clean_case = (case_id or "").strip()

        duplicates = self.find_duplicate_ids(raw_text)
        new_id = self.next_manual_id()
        group = clean_case if clean_case else (clean_url if clean_url else new_id)

        record = {
            "id": new_id,
            "source": "manual",
            "app": plat,
            "platform": plat,
            "url": clean_url,
            "date": clean_date,
            "rating": None,
            "group": group,
            "text": raw_text,
        }

        self.manual_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.manual_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record, duplicates

    def get_stats(self) -> dict:
        latest = self.load_latest_labels()
        pool_count = len(self.load_pool())
        manual_count = len(self.load_manual())

        by_language = {k: 0 for k in ALLOWED["language"]}
        by_problem = {k: 0 for k in ALLOWED["problem_type"]}
        by_product = {k: 0 for k in ALLOWED["product"]}
        by_request = {k: 0 for k in ALLOWED["customer_request"]}

        included = 0
        excluded = 0
        for row in latest.values():
            if _is_included(row.get("include")):
                included += 1
                lang = row.get("language", "")
                if lang in by_language:
                    by_language[lang] += 1
                prob = row.get("problem_type", "")
                if prob in by_problem:
                    by_problem[prob] += 1
                prod = row.get("product", "")
                if prod in by_product:
                    by_product[prod] += 1
                req = row.get("customer_request", "")
                if req in by_request:
                    by_request[req] += 1
            else:
                excluded += 1

        review: dict = {}
        if self.review:
            known = {str(it.get("id", "")) for it in self.load_manual() + self.load_pool()}
            ref_ids = set(self.load_reference_labels()) & known
            blind = set(self._blind)
            # blind done = what agreement.py will use: items whose owner label is stamped blind
            blind_stamped = {i for i, r in latest.items() if r.get("review_mode") == "blind"}
            review = {
                "blind_done": len(blind & blind_stamped), "blind_total": len(blind),
                "prefilled_done": len((ref_ids - blind) & set(latest)),
                "prefilled_total": len(ref_ids - blind),
            }
        return {"annotator": self.annotator,
            "review": review,
            "pool_total": pool_count,
            "manual_total": manual_count,
            "candidates_total": pool_count + manual_count,
            "labeled_total": len(latest),
            "included_total": included,
            "excluded_total": excluded,
            "target_included": TARGET_INCLUDED,
            "by_language": by_language,
            "by_problem_type": by_problem,
            "by_product": by_product,
            "by_customer_request": by_request,
        }


_DEFAULT_STORE = LabelStore(ROOT)


def configure(base_dir: Path | str, annotator: str = "", review: bool = False, blind_n: int | None = None) -> LabelStore:
    """Configure module-level default storage base directory (for tests)."""
    global _DEFAULT_STORE
    _DEFAULT_STORE = LabelStore(base_dir, annotator, review=review, blind_n=blind_n)
    return _DEFAULT_STORE


_CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
       max-width: 980px; margin: 0 auto; padding: 16px 20px 48px; color: #1f2328;
       background: #f6f8fa; line-height: 1.45; }
header { display: flex; justify-content: space-between; align-items: center;
         border-bottom: 1px solid #d0d7de; padding-bottom: 10px; margin-bottom: 16px; }
nav a { margin-right: 14px; text-decoration: none; color: #0969da; font-weight: 600; }
nav a:hover { text-decoration: underline; }
.card { background: #ffffff; border: 1px solid #d0d7de; border-radius: 6px;
        padding: 14px 16px; margin-bottom: 14px; }
.meta { font-size: 0.9rem; color: #57606a; display: flex; flex-wrap: wrap; gap: 14px; }
.meta span strong { color: #1f2328; }
pre.raw-text { white-space: pre-wrap; word-wrap: break-word; background: #f6f8fa;
               border: 1px solid #d0d7de; border-radius: 4px; padding: 12px;
               font-size: 1rem; margin: 8px 0 0; }
textarea, input[type="text"], input[type="date"], select {
    width: 100%; box-sizing: border-box; padding: 8px; border: 1px solid #d0d7de;
    border-radius: 4px; font-size: 0.95rem; font-family: inherit; }
fieldset { border: 1px solid #d0d7de; border-radius: 6px; padding: 10px 12px;
           margin: 0 0 12px; background: #fff; }
fieldset.active-group { border-color: #0969da; box-shadow: 0 0 0 2px rgba(9,105,218,0.2); }
legend { font-weight: 700; padding: 0 6px; }
table.rules { border-collapse: collapse; margin: 8px 0 14px; font-size: 0.88rem; }
table.rules td, table.rules th { border: 1px solid #d0d7de; padding: 4px 8px; text-align: left; vertical-align: top; }
.rule-hint { font-size: 0.84rem; color: #57606a; margin: 2px 0 8px; }
.options { display: flex; flex-wrap: wrap; gap: 8px 14px; }
.opt-label { display: inline-flex; align-items: center; gap: 5px; cursor: pointer;
             padding: 3px 7px; border-radius: 4px; background: #f6f8fa;
             border: 1px solid #e1e4e8; font-size: 0.92rem; }
.opt-label:hover { background: #eaeef2; }
.key-badge { font-size: 0.75rem; color: #57606a; font-family: monospace; }
.actions { display: flex; gap: 10px; align-items: center; margin-top: 12px; }
button, .btn { padding: 8px 16px; border-radius: 5px; border: 1px solid #d0d7de;
               background: #f6f8fa; color: #1f2328; font-size: 0.95rem;
               text-decoration: none; cursor: pointer; font-weight: 600; }
button.primary { background: #1f883d; color: #fff; border-color: #1f883d; }
button.primary:hover { background: #1a7f37; }
.btn:hover { background: #eaeef2; }
.alert-err { background: #ffebe9; border: 1px solid #ff8182; color: #a40e26;
             padding: 10px 12px; border-radius: 6px; margin-bottom: 12px; }
.alert-warn { background: #fff8c5; border: 1px solid #d4a72c; color: #7d4e00;
              padding: 10px 12px; border-radius: 6px; margin-bottom: 12px; }
.alert-ok { background: #dafbe1; border: 1px solid #4ac26b; color: #116329;
            padding: 10px 12px; border-radius: 6px; margin-bottom: 12px; }
table { border-collapse: collapse; width: 100%; margin-top: 6px; }
th, td { border: 1px solid #d0d7de; padding: 6px 10px; text-align: left; font-size: 0.92rem; }
th { background: #f6f8fa; }
.progress-wrap { background: #eaeef2; border-radius: 6px; height: 22px; overflow: hidden; margin: 8px 0; }
.progress-bar { background: #1f883d; height: 100%; }
.filters { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.filters select, .filters input[type="text"] { width: auto; }
.shortcuts { font-size: 0.83rem; color: #57606a; }
code { background: #eaeef2; padding: 1px 5px; border-radius: 3px; font-size: 0.85em; }
"""

_SHORTCUT_JS = """
(function() {
  const shownAt = performance.now();  // this script is at the end of the body: the page is on screen
  const groups = Array.from(document.querySelectorAll('fieldset[data-group]'));
  if (!groups.length) return;
  let activeIdx = 0;
  function setActive(idx) {
    activeIdx = ((idx % groups.length) + groups.length) % groups.length;
    groups.forEach((g, i) => g.classList.toggle('active-group', i === activeIdx));
  }
  setActive(0);
  groups.forEach((g, i) => {
    g.addEventListener('click', () => setActive(i));
    g.addEventListener('focusin', () => setActive(i));
  });

  function isTyping(el) {
    if (!el) return false;
    const tag = el.tagName;
    if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
    if (tag === 'INPUT') {
      const t = (el.type || '').toLowerCase();
      return t === 'text' || t === 'date' || t === 'url' || t === 'search';
    }
    return false;
  }

  document.addEventListener('keydown', function(e) {
    const form = document.getElementById('label-form');
    const inTextarea = document.activeElement && document.activeElement.tagName === 'TEXTAREA';
    if (e.key === 'Enter' && form && (!inTextarea || e.ctrlKey || e.metaKey)) {
      // a held key (auto-repeat) never saves; on a page with another annotator's label
      // pre-filled, Enter does nothing for the first 1.5 s, so a double tap on the previous
      // page cannot confirm this one unread
      if (e.repeat || (form.dataset.prefilled === '1' && performance.now() - shownAt < 1500)) {
        e.preventDefault();
        return;
      }
    }
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter' && form) {
      e.preventDefault();
      form.submit();
      return;
    }
    if (isTyping(document.activeElement)) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;

    const groupKeys = {'q': 0, 'w': 1, 'e': 2, 'r': 3, 't': 4};
    const k = e.key.toLowerCase();
    if (k in groupKeys && groupKeys[k] < groups.length) {
      e.preventDefault();
      setActive(groupKeys[k]);
      return;
    }
    if (k === 'y' || k === 'n') {
      const val = k === 'y' ? 'yes' : 'no';
      const radio = document.querySelector('input[name="include"][value="' + val + '"]');
      if (radio) {
        e.preventDefault();
        radio.checked = true;
        setActive(val === 'yes' ? 1 : 0);
      }
      return;
    }
    if (/^[0-9]$/.test(e.key)) {
      const idx = e.key === '0' ? 9 : (parseInt(e.key, 10) - 1);
      const radios = groups[activeIdx].querySelectorAll('input[type="radio"]');
      if (idx >= 0 && idx < radios.length) {
        e.preventDefault();
        radios[idx].checked = true;
        if (activeIdx + 1 < groups.length) setActive(activeIdx + 1);
      }
      return;
    }
    if (e.key === 'Enter' && form) {
      e.preventDefault();
      form.submit();
      return;
    }
    if (k === 's') {
      const skip = document.getElementById('btn-skip');
      if (skip) { e.preventDefault(); window.location.href = skip.href; }
      return;
    }
    if (k === 'p') {
      const prev = document.getElementById('btn-prev');
      if (prev) { e.preventDefault(); window.location.href = prev.href; }
      return;
    }
  });
})();
"""


def _filter_qs(app: str = "", kk_only: bool = False, source: str = "", extra: dict | None = None) -> str:
    params: dict[str, str] = {}
    if app:
        params["app"] = app
    if kk_only:
        params["kk"] = "1"
    if source:
        params["source"] = source
    if extra:
        for k, v in extra.items():
            if v is not None and v != "":
                params[k] = str(v)
    return urllib.parse.urlencode(params)


def _inline_md(text: str) -> str:
    html = _esc(text)
    html = re.sub(r"`([^`]+)`", r"<code>\1</code>", html)
    return re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", html)


def _markdown_html(md: str) -> str:
    """Just enough Markdown for docs/LABELING_RULES.md: headings, lists, tables, paragraphs."""
    out, table = [], []

    def flush_table() -> None:
        if table:
            rows = [r for r in table if not re.fullmatch(r"\|?[\s:|-]+\|?", r)]
            cells = [[_inline_md(c.strip()) for c in r.strip().strip("|").split("|")] for r in rows]
            head = "".join(f"<th>{c}</th>" for c in cells[0])
            body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in cells[1:])
            out.append(f'<table class="rules"><tr>{head}</tr>{body}</table>')
            table.clear()

    for line in md.splitlines():
        if line.lstrip().startswith("|"):
            table.append(line)
            continue
        flush_table()
        m = re.match(r"(#{1,4})\s+(.*)", line)
        if m:
            level = min(len(m.group(1)) + 1, 4)
            out.append(f"<h{level}>{_inline_md(m.group(2))}</h{level}>")
        elif re.match(r"\s*[-*]\s+", line):
            indent = len(line) - len(line.lstrip())
            out.append(f'<div style="margin-left:{12 + indent * 8}px">• {_inline_md(line.strip()[2:])}</div>')
        elif line.strip():
            out.append(f"<p>{_inline_md(line.strip())}</p>")
    flush_table()
    return "\n".join(out)


def _page_layout(title: str, body_html: str, stats: dict) -> str:
    inc = stats["included_total"]
    tgt = stats["target_included"]
    rv = stats.get("review") or {}
    review_meta = (
        f'<span>Вслепую: <strong>{rv["blind_done"]} / {rv["blind_total"]}</strong></span>'
        f'<span>Проверка: <strong>{rv["prefilled_done"]} / {rv["prefilled_total"]}</strong></span>'
        if rv else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{_esc(title)} — DSSC5113 Labeling Tool</title>
  <style>{_CSS}</style>
</head>
<body>
  <header>
    <nav>
      <a href="/guide">Как размечать</a>
      <a href="/">Queue</a>
      {'' if stats.get("annotator") else '<a href="/add">Add Manual</a>'}
      <a href="/stats">Stats</a>
      <a href="/rules">Rules</a>
    </nav>
    <div class="meta">
      {review_meta}
      <span>Included: <strong>{inc} / {tgt}</strong></span>
      <span>Labeled: <strong>{stats["labeled_total"]} / {stats["candidates_total"]}</strong></span>
    </div>
  </header>
  {body_html}
</body>
</html>
"""


def _render_filter_bar(store: LabelStore, app: str, kk_only: bool, source: str, unlabeled_count: int) -> str:
    apps = store.distinct_apps()
    app_opts = ['<option value="">All apps / platforms</option>']
    for a in apps:
        sel = " selected" if a == app else ""
        app_opts.append(f'<option value="{_esc(a)}"{sel}>{_esc(a)}</option>')

    src_all = " selected" if not source else ""
    src_man = " selected" if source == "manual" else ""
    src_app = " selected" if source == "appstore" else ""
    kk_chk = " checked" if kk_only else ""

    return f"""
<div class="card">
  <form method="get" action="/" class="filters">
    <label>App/Platform:
      <select name="app">{''.join(app_opts)}</select>
    </label>
    <label>Source:
      <select name="source">
        <option value=""{src_all}>all</option>
        <option value="manual"{src_man}>manual</option>
        <option value="appstore"{src_app}>appstore</option>
      </select>
    </label>
    <label><input type="checkbox" name="kk" value="1"{kk_chk}> Kazakh letters only (kk=1)</label>
    <button type="submit">Filter</button>
    <a class="btn" href="/">Reset</a>
    <span class="meta">Unlabeled matching queue: <strong>{unlabeled_count}</strong></span>
  </form>
</div>
"""


def _render_radio_group(
    group_idx: int,
    key_hint: str,
    name: str,
    title: str,
    values: list[str],
    selected_value: str,
    reminder: str,
) -> str:
    opts: list[str] = []
    for idx, val in enumerate(values):
        chk = " checked" if selected_value == val else ""
        digit = str(idx + 1) if idx < 9 else ("0" if idx == 9 else "")
        badge = f'<span class="key-badge">[{digit}]</span>' if digit else ""
        opts.append(
            f'<label class="opt-label">'
            f'<input type="radio" name="{_esc(name)}" value="{_esc(val)}"{chk}>'
            f'{_esc(val)} {badge}</label>'
        )
    return f"""
<fieldset data-group="{group_idx}">
  <legend>{_esc(title)} <span class="key-badge">(focus: {key_hint})</span></legend>
  <div class="rule-hint">{_esc(reminder)}</div>
  <div class="options">{''.join(opts)}</div>
</fieldset>
"""


def _compute_nav_links(
    store: LabelStore,
    current_id: str,
    app: str,
    kk_only: bool,
    source: str,
) -> tuple[str | None, str | None]:
    """Return (prev_url, skip_url) preserving active filters."""
    ordered = store.load_ordered_items(app=app, kk_only=kk_only, source=source)
    latest = store.load_latest_labels()
    labeled_ids = set(latest.keys())

    ids = [str(it.get("id", "")) for it in ordered]
    prev_id: str | None = None
    skip_id: str | None = None

    if current_id in ids:
        idx = ids.index(current_id)
        if idx > 0:
            prev_id = ids[idx - 1]
        elif latest:
            # Fall back to most recently appended label event if at start of list
            events = store.load_all_label_events()
            for ev in reversed(events):
                ev_id = str(ev.get("id", ""))
                if ev_id and ev_id != current_id and store.get_item(ev_id) is not None:
                    prev_id = ev_id
                    break

        n = len(ids)
        for step in range(1, n + 1):
            cand = ids[(idx + step) % n]
            if cand != current_id and cand not in labeled_ids:
                skip_id = cand
                break
    else:
        unlabeled = [i for i in ids if i not in labeled_ids and i != current_id]
        if unlabeled:
            skip_id = unlabeled[0]

    prev_url = (
        "/item?" + _filter_qs(app, kk_only, source, {"id": prev_id})
        if prev_id
        else None
    )
    skip_url = (
        "/item?" + _filter_qs(app, kk_only, source, {"id": skip_id})
        if skip_id
        else None
    )
    return prev_url, skip_url


def _render_item_section(
    store: LabelStore,
    item: dict,
    app: str = "",
    kk_only: bool = False,
    source: str = "",
    form_override: dict | None = None,
    error_msg: str = "",
) -> str:
    item_id = str(item.get("id", ""))
    raw_text = str(item.get("text", ""))
    scrubbed_text, replacements = scrub(raw_text)

    latest = store.load_latest_labels()
    existing = latest.get(item_id)
    review_kind = store.review_kind(item_id)
    reference = store.load_reference_labels().get(item_id) if review_kind == "prefilled" else None

    # Determine form values:
    # - On validation error (form_override), preserve what the human just submitted.
    # - On revisiting an already-labeled item, show what the human previously saved.
    # - On any unlabeled item, NOTHING is preselected; text_clean is prefilled by scrub().
    if form_override is not None:
        inc_sel = form_override.get("include", "")
        text_clean_val = form_override.get("text_clean", scrubbed_text)
        field_sel = {f: form_override.get(f, "") for f in FIELDS}
        note_val = form_override.get("note", "")
    elif existing is not None:
        inc_sel = "yes" if _is_included(existing.get("include")) else "no"
        text_clean_val = str(existing.get("text_clean", scrubbed_text))
        field_sel = {f: str(existing.get(f, "")) for f in FIELDS}
        note_val = str(existing.get("note", ""))
    elif review_kind == "prefilled" and reference is not None:
        # review: the other annotator's label is pre-filled; the owner confirms or corrects it
        inc_sel = "yes" if _is_included(reference.get("include")) else "no"
        text_clean_val = str(reference.get("text_clean") or scrubbed_text)
        field_sel = {f: str(reference.get(f, "")) for f in FIELDS}
        note_val = ""
    else:
        inc_sel = ""
        text_clean_val = scrubbed_text
        field_sel = {f: "" for f in FIELDS}
        note_val = ""

    raw_url = str(item.get("url") or "")
    if raw_url.startswith(("http://", "https://")):
        url_html = f'<a href="{_esc(raw_url)}" target="_blank" rel="noopener noreferrer">{_esc(raw_url)}</a>'
    elif raw_url:
        url_html = _esc(raw_url)
    else:
        url_html = "—"

    app_or_plat = item.get("platform") or item.get("app") or "—"
    rating = item.get("rating")
    rating_str = str(rating) if rating is not None and rating != "" else "—"
    date_str = str(item.get("date") or item.get("date_seen") or "—")
    has_kk = "yes" if has_kazakh_letters(raw_text) else "no"

    banners: list[str] = []
    if error_msg:
        banners.append(f'<div class="alert-err"><strong>Validation error:</strong> {_esc(error_msg)}</div>')
    if existing is not None and not error_msg:
        banners.append(
            f'<div class="alert-warn">Already labeled at <strong>{_esc(existing.get("labeled_at", ""))}</strong>. '
            f'Saving again appends a new record (latest wins).</div>'
        )
    elif review_kind == "blind" and not error_msg:
        banners.append(
            '<div class="alert-warn"><strong>Вслепую.</strong> Чужую метку здесь не показываем: '
            'размечай сам с нуля (это для честного согласия разметчиков).</div>'
        )
    elif review_kind == "prefilled" and reference is not None and not error_msg:
        banners.append(
            f'<div class="alert-ok"><strong>Проверка.</strong> Подставлена разметка '
            f'<strong>{_esc(reference.get("annotator", ""))}</strong>. Прочитай текст и проверь каждое поле: '
            f'верно — Enter, неверно — исправь и Enter.</div>'
        )

    repl_info = ""
    if replacements:
        summary = ", ".join(f"{_esc(tok)}" for _, tok in replacements)
        repl_info = f' (auto-scrubbed {len(replacements)}: {summary})'

    prev_url, skip_url = _compute_nav_links(store, item_id, app, kk_only, source)
    prev_btn = (
        f'<a id="btn-prev" class="btn" href="{_esc(prev_url)}">Previous [p]</a>'
        if prev_url
        else '<span class="btn" style="opacity:0.45;cursor:default;">Previous</span>'
    )
    skip_btn = (
        f'<a id="btn-skip" class="btn" href="{_esc(skip_url)}">Skip [s]</a>'
        if skip_url
        else '<span class="btn" style="opacity:0.45;cursor:default;">Skip</span>'
    )

    prefilled_flag = "1" if (existing is None and form_override is None and reference is not None) else ""
    rendered_at = (form_override or {}).get("rendered_at") or f"{time.time():.3f}"
    reference_seen = (form_override or {}).get("reference_seen") or (
        str(reference.get("labeled_at", "")) if reference is not None and existing is None else "")
    groups_html = [
        _render_radio_group(
            0, "q | y/n", "include", "include (in scope?)", ["yes", "no"], inc_sel, RULE_REMINDERS["include"]
        ),
        _render_radio_group(
            1, "w", "product", "product", list(ALLOWED["product"]), field_sel["product"], RULE_REMINDERS["product"]
        ),
        _render_radio_group(
            2, "e", "problem_type", "problem_type", list(ALLOWED["problem_type"]),
            field_sel["problem_type"], RULE_REMINDERS["problem_type"]
        ),
        _render_radio_group(
            3, "r", "customer_request", "customer_request", list(ALLOWED["customer_request"]),
            field_sel["customer_request"], RULE_REMINDERS["customer_request"]
        ),
        _render_radio_group(
            4, "t", "language", "language", list(ALLOWED["language"]),
            field_sel["language"], RULE_REMINDERS["language"]
        ),
    ]

    return f"""
{''.join(banners)}
<div class="card">
  <div class="meta">
    <span>ID: <strong><a href="/item?id={_esc(urllib.parse.quote(item_id))}">{_esc(item_id)}</a></strong></span>
    <span>Source: <strong>{_esc(item.get("source", "—"))}</strong></span>
    <span>App/Platform: <strong>{_esc(app_or_plat)}</strong></span>
    <span>Date: <strong>{_esc(date_str)}</strong></span>
    <span>Rating: <strong>{_esc(rating_str)}</strong></span>
    <span>Kazakh letters: <strong>{has_kk}</strong></span>
    <span>URL: {url_html}</span>
  </div>
  <pre class="raw-text">{_esc(raw_text)}</pre>
</div>

<form id="label-form" method="post" action="/item" data-prefilled="{prefilled_flag}">
  <input type="hidden" name="id" value="{_esc(item_id)}">
  <input type="hidden" name="rendered_at" value="{_esc(rendered_at)}">
  <input type="hidden" name="reference_seen" value="{_esc(reference_seen)}">
  <input type="hidden" name="f_app" value="{_esc(app)}">
  <input type="hidden" name="f_kk" value="{'1' if kk_only else ''}">
  <input type="hidden" name="f_source" value="{_esc(source)}">

  {''.join(groups_html)}

  <div class="card">
    <label for="text_clean"><strong>text_clean</strong>{_esc(repl_info) if not repl_info else repl_info}</label>
    <div class="rule-hint">{_esc(RULE_REMINDERS["text_clean"])}</div>
    <textarea id="text_clean" name="text_clean" rows="4">{_esc(text_clean_val)}</textarea>

    <div style="margin-top:10px;">
      <label for="note"><strong>note</strong> (optional)</label>
      <input type="text" id="note" name="note" value="{_esc(note_val)}">
    </div>

    <div class="actions">
      <button type="submit" class="primary">Save &amp; next [Enter]</button>
      {skip_btn}
      {prev_btn}
    </div>
  </div>
</form>

<div class="card shortcuts">
  <strong>Keyboard shortcuts</strong> (active outside text fields):
  <code>y</code> / <code>n</code> set include yes/no &middot;
  <code>q</code> <code>w</code> <code>e</code> <code>r</code> <code>t</code> focus group &middot;
  <code>1</code>–<code>9</code>, <code>0</code> pick option in focused group &amp; advance &middot;
  <code>Enter</code> (or <code>Ctrl/Cmd+Enter</code> from anywhere) Save &amp; next &middot;
  <code>s</code> Skip &middot; <code>p</code> Previous.
</div>
<script>{_SHORTCUT_JS}</script>
"""


def _render_add_page(
    store: LabelStore,
    form_vals: dict | None = None,
    error_msg: str = "",
    created: dict | None = None,
    duplicates: list[str] | None = None,
) -> str:
    vals = form_vals or {}
    plat_sel = vals.get("platform", PLATFORMS[0])
    text_val = vals.get("text", "")
    url_val = vals.get("url", "")
    date_val = vals.get("date_seen", datetime.date.today().isoformat())
    case_val = vals.get("case_id", "")

    banners: list[str] = []
    if error_msg:
        banners.append(f'<div class="alert-err">{_esc(error_msg)}</div>')
    if duplicates:
        dup_links = ", ".join(
            f'<a href="/item?id={_esc(urllib.parse.quote(d))}">{_esc(d)}</a>' for d in duplicates
        )
        banners.append(
            f'<div class="alert-warn"><strong>Duplicate warning:</strong> identical text already existed in '
            f'{dup_links} (not blocked).</div>'
        )
    if created is not None:
        cid = str(created["id"])
        banners.append(
            f'<div class="alert-ok">Saved manual complaint <strong>{_esc(cid)}</strong> '
            f'(group: <code>{_esc(created["group"])}</code>). '
            f'<a href="/item?id={_esc(urllib.parse.quote(cid))}">Label {_esc(cid)} now &rarr;</a></div>'
        )

    plat_opts = "".join(
        f'<option value="{_esc(p)}"{" selected" if p == plat_sel else ""}>{_esc(p)}</option>'
        for p in PLATFORMS
    )
    next_id = store.next_manual_id()

    body = f"""
{''.join(banners)}
<div class="card">
  <h2 style="margin-top:0;">Add manual complaint (next ID: <code>{_esc(next_id)}</code>)</h2>
  <p class="rule-hint">Copy a public complaint text by hand. Do not invent or synthesize text.
  Several complaints at once: put a line with only <code>---</code> between them (URL and case_id are then left empty).</p>
  <form method="post" action="/add">
    <div style="margin-bottom:10px;">
      <label for="platform"><strong>Platform</strong></label>
      <select id="platform" name="platform">{plat_opts}</select>
    </div>
    <div style="margin-bottom:10px;">
      <label for="text"><strong>Raw complaint text</strong> (required)</label>
      <textarea id="text" name="text" rows="5" required>{_esc(text_val)}</textarea>
    </div>
    <div style="margin-bottom:10px;">
      <label for="url"><strong>Public URL</strong> (optional)</label>
      <input type="text" id="url" name="url" value="{_esc(url_val)}" placeholder="https://...">
    </div>
    <div style="margin-bottom:10px;">
      <label for="date_seen"><strong>Date seen</strong> (default today)</label>
      <input type="date" id="date_seen" name="date_seen" value="{_esc(date_val)}">
    </div>
    <div style="margin-bottom:12px;">
      <label for="case_id"><strong>case_id</strong> (optional: same author / same case =&gt; same case_id)</label>
      <input type="text" id="case_id" name="case_id" value="{_esc(case_val)}">
    </div>
    <button type="submit" class="primary">Add to manual.jsonl</button>
  </form>
</div>
"""
    return _page_layout("Add Manual Complaint", body, store.get_stats())


def _render_stats_page(store: LabelStore) -> str:
    st = store.get_stats()
    inc = st["included_total"]
    tgt = st["target_included"]
    pct = min(100.0, (inc / tgt * 100.0) if tgt else 0.0)
    remaining = max(0, tgt - inc)

    def _rows(mapping: dict[str, int]) -> str:
        return "".join(
            f"<tr><td><code>{_esc(k)}</code></td><td>{v}</td></tr>"
            for k, v in mapping.items()
        )

    body = f"""
<div class="card">
  <h2 style="margin-top:0;">Labeling Progress</h2>
  <p>Included complaints: <strong>{inc} / {tgt}</strong> ({pct:.1f}% &mdash; {remaining} remaining to target)</p>
  <div class="progress-wrap"><div class="progress-bar" style="width:{pct:.1f}%"></div></div>
  <table>
    <tr><th>Metric</th><th>Count</th></tr>
    <tr><td>Total candidates (pool + manual)</td><td>{st["candidates_total"]} ({st["pool_total"]} pool, {st["manual_total"]} manual)</td></tr>
    <tr><td>Total labeled items</td><td>{st["labeled_total"]}</td></tr>
    <tr><td>Included items</td><td>{st["included_total"]}</td></tr>
    <tr><td>Excluded items (out of scope)</td><td>{st["excluded_total"]}</td></tr>
    <tr><td>Unlabeled remaining</td><td>{max(0, st["candidates_total"] - st["labeled_total"])}</td></tr>
  </table>
</div>

<div class="card">
  <h3 style="margin-top:0;">Included by language</h3>
  <table>
    <tr><th>language</th><th>Count</th></tr>
    {_rows(st["by_language"])}
  </table>
</div>

<div class="card">
  <h3 style="margin-top:0;">Included by problem_type</h3>
  <table>
    <tr><th>problem_type</th><th>Count</th></tr>
    {_rows(st["by_problem_type"])}
  </table>
</div>

<div class="card">
  <h3 style="margin-top:0;">Included by product</h3>
  <table>
    <tr><th>product</th><th>Count</th></tr>
    {_rows(st["by_product"])}
  </table>
</div>

<div class="card">
  <h3 style="margin-top:0;">Included by customer_request</h3>
  <table>
    <tr><th>customer_request</th><th>Count</th></tr>
    {_rows(st["by_customer_request"])}
  </table>
</div>
"""
    return _page_layout("Stats", body, st)


class LabelHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], handler_cls: type[BaseHTTPRequestHandler], store: LabelStore,
                 token: str = ""):
        super().__init__(server_address, handler_cls)
        self.store = store
        self.token = token  # when set (shared through a tunnel), every request must carry it
        self.write_lock = threading.Lock()  # one writer at a time (threaded server)


class LabelRequestHandler(BaseHTTPRequestHandler):
    server: LabelHTTPServer

    def log_message(self, fmt: str, *args: object) -> None:
        # Quiet concise single-line stderr log; the access token is never written to the log
        sys.stderr.write("[label_app] " + re.sub(r"token=[^&\s\"]+", "token=***", fmt % args) + "\n")

    def _send_html(self, status: int, content: str) -> None:
        data = content.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _redirect(self, location: str) -> None:
        self.send_response(303)
        self.send_header("Location", location)
        self.end_headers()

    def _read_form(self) -> dict[str, str]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        parsed = urllib.parse.parse_qs(raw, keep_blank_values=True)
        return {k: vals[0] if vals else "" for k, vals in parsed.items()}

    # what a second annotator may do: read the queue and items, save labels. Nothing else.
    ANNOTATOR_ROUTES = {("GET", "/"), ("GET", "/item"), ("GET", "/stats"), ("GET", "/rules"), ("GET", "/guide"), ("POST", "/item")}

    def _authorized(self, method: str) -> bool:
        """With a token: the first visit uses ?token=..., which sets a cookie and redirects
        to the same page without the token, so it does not stay in the address bar."""
        parsed = urllib.parse.urlsplit(self.path)
        if self.server.store.annotator and (method, parsed.path) not in self.ANNOTATOR_ROUTES:
            self._send_html(403, "<p>Not available to a second annotator.</p>")
            return False
        token = self.server.token
        if not token:
            return True
        cookies = dict(c.strip().split("=", 1) for c in self.headers.get("Cookie", "").split(";") if "=" in c)
        if hmac.compare_digest(cookies.get("lt", "").encode(), token.encode()):
            return True
        query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        if method == "GET" and hmac.compare_digest(query.pop("token", [""])[0].encode(), token.encode()):
            secure = "; Secure" if self.headers.get("X-Forwarded-Proto") == "https" else ""
            self._pending_cookie = f"lt={token}; Path=/; HttpOnly; SameSite=Lax{secure}"
            self._redirect(parsed.path + ("?" + urllib.parse.urlencode(query, doseq=True) if query else ""))
            return False
        self._send_html(403, "<h1>403</h1><p>Open the link with its token.</p>")
        return False

    def end_headers(self) -> None:
        self.send_header("Referrer-Policy", "no-referrer")
        cookie = getattr(self, "_pending_cookie", None)
        if cookie:
            self.send_header("Set-Cookie", cookie)
            self._pending_cookie = None
        super().end_headers()

    def do_GET(self) -> None:
        if not self._authorized("GET"):
            return
        store = self.server.store
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        app_f = (qs.get("app", [""])[0]).strip()
        kk_f = (qs.get("kk", [""])[0]).strip() == "1"
        source_f = (qs.get("source", [""])[0]).strip()

        if path == "/":
            unlabeled = store.get_unlabeled_queue(app=app_f, kk_only=kk_f, source=source_f)
            filter_html = _render_filter_bar(store, app_f, kk_f, source_f, len(unlabeled))
            if unlabeled:
                body = filter_html + _render_item_section(
                    store, unlabeled[0], app=app_f, kk_only=kk_f, source=source_f
                )
            else:
                body = filter_html + (
                    '<div class="card"><h3>No unlabeled items matching current queue filters.</h3>'
                    '<p>Add manual items via <a href="/add">/add</a>, adjust filters above, '
                    'or check progress on <a href="/stats">/stats</a>.</p></div>'
                )
            self._send_html(200, _page_layout("Queue", body, store.get_stats()))
            return

        if path == "/item":
            item_id = (qs.get("id", [""])[0]).strip()
            item = store.get_item(item_id) if item_id else None
            if item is None:
                body = f'<div class="alert-err">Item not found: <code>{_esc(item_id)}</code></div>'
                self._send_html(404, _page_layout("Not Found", body, store.get_stats()))
                return
            unlabeled = store.get_unlabeled_queue(app=app_f, kk_only=kk_f, source=source_f)
            body = _render_filter_bar(store, app_f, kk_f, source_f, len(unlabeled)) + _render_item_section(
                store, item, app=app_f, kk_only=kk_f, source=source_f
            )
            self._send_html(200, _page_layout(f"Item {item_id}", body, store.get_stats()))
            return

        if path == "/add":
            self._send_html(200, _render_add_page(store))
            return

        if path == "/stats":
            self._send_html(200, _render_stats_page(store))
            return

        if path in ("/rules", "/guide"):
            name, title = (("LABELING_RULES.md", "Labeling rules") if path == "/rules"
                           else ("ANNOTATOR_GUIDE_RU.md", "Как размечать"))
            doc = store.base_dir / "docs" / name
            text = doc.read_text(encoding="utf-8") if doc.exists() else f"docs/{name} not found"
            self._send_html(200, _page_layout(title, f'<div class="card">{_markdown_html(text)}</div>',
                                              store.get_stats()))
            return

        self._send_html(404, _page_layout("Not Found", '<div class="alert-err">Page not found.</div>', store.get_stats()))

    def do_POST(self) -> None:
        if not self._authorized("POST"):
            return
        form = self._read_form()  # read the body before taking the lock
        with self.server.write_lock:
            self._handle_post(form)

    def _handle_post(self, form: dict[str, str]) -> None:
        store = self.server.store
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        if path == "/item":
            item_id = form.get("id", "").strip()
            app_f = form.get("f_app", "").strip()
            kk_f = form.get("f_kk", "").strip() == "1"
            source_f = form.get("f_source", "").strip()

            item = store.get_item(item_id) if item_id else None
            if item is None:
                body = f'<div class="alert-err">Item not found: <code>{_esc(item_id)}</code></div>'
                self._send_html(404, _page_layout("Not Found", body, store.get_stats()))
                return

            # Compute next unlabeled candidate relative to current position before/after saving
            ordered = store.load_ordered_items(app=app_f, kk_only=kk_f, source=source_f)
            ordered_ids = [str(it.get("id", "")) for it in ordered]

            try:
                store.save_label(
                    item_id=item_id,
                    include=form.get("include", ""),
                    text_clean=form.get("text_clean", ""),
                    product=form.get("product", ""),
                    problem_type=form.get("problem_type", ""),
                    customer_request=form.get("customer_request", ""),
                    language=form.get("language", ""),
                    note=form.get("note", ""),
                    review_seconds=_seconds_since(form.get("rendered_at", "")),
                    reference_seen=form.get("reference_seen", ""),  # empty = shown with no other label
                )
            except ReferenceChanged as err:
                unlabeled = store.get_unlabeled_queue(app=app_f, kk_only=kk_f, source=source_f)
                body = _render_filter_bar(store, app_f, kk_f, source_f, len(unlabeled)) + _render_item_section(
                    store, item, app=app_f, kk_only=kk_f, source=source_f, error_msg=str(err))
                self._send_html(409, _page_layout(f"Changed — {item_id}", body, store.get_stats()))
                return
            except ValueError as err:
                unlabeled = store.get_unlabeled_queue(app=app_f, kk_only=kk_f, source=source_f)
                body = _render_filter_bar(store, app_f, kk_f, source_f, len(unlabeled)) + _render_item_section(
                    store,
                    item,
                    app=app_f,
                    kk_only=kk_f,
                    source=source_f,
                    form_override=form,
                    error_msg=str(err),
                )
                self._send_html(400, _page_layout(f"Error — {item_id}", body, store.get_stats()))
                return

            labeled_ids = set(store.load_latest_labels().keys())
            next_id: str | None = None
            if item_id in ordered_ids and ordered_ids:
                start_idx = ordered_ids.index(item_id)
                n = len(ordered_ids)
                for step in range(1, n + 1):
                    cand = ordered_ids[(start_idx + step) % n]
                    if cand not in labeled_ids:
                        next_id = cand
                        break
            else:
                rem = [cid for cid in ordered_ids if cid not in labeled_ids]
                if rem:
                    next_id = rem[0]

            if next_id:
                self._redirect("/item?" + _filter_qs(app_f, kk_f, source_f, {"id": next_id}))
            else:
                fqs = _filter_qs(app_f, kk_f, source_f)
                self._redirect("/?" + fqs if fqs else "/")
            return

        if path == "/add":
            # several complaints at once: separate them with a line that is just ---
            parts = [p.strip() for p in re.split(r"(?m)^\s*---\s*$", form.get("text", "")) if p.strip()] or [""]
            try:
                if form.get("platform", "") not in PLATFORMS:  # validate before writing any part
                    raise ValueError(f"Platform must be one of: {', '.join(PLATFORMS)}")
                duplicates = []
                for part in parts:
                    created, dups = store.add_manual(
                        text=part,
                        platform=form.get("platform", ""),
                        url=form.get("url", "") if len(parts) == 1 else "",
                        date_seen=form.get("date_seen", ""),
                        case_id=form.get("case_id", "") if len(parts) == 1 else "",
                    )
                    duplicates += dups
                if len(parts) > 1:
                    created = {**created, "id": f"{len(parts)} complaints, last {created['id']}"}
            except ValueError as err:
                self._send_html(400, _render_add_page(store, form_vals=form, error_msg=str(err)))
                return

            # Clear text/url/case_id for next entry while keeping platform & date
            next_defaults = {
                "platform": form.get("platform", PLATFORMS[0]),
                "date_seen": form.get("date_seen", datetime.date.today().isoformat()),
            }
            self._send_html(
                200,
                _render_add_page(store, form_vals=next_defaults, created=created, duplicates=duplicates),
            )
            return

        self._send_html(404, _page_layout("Not Found", '<div class="alert-err">Not found.</div>', store.get_stats()))


def make_server(
    base_dir: Path | str = ROOT,
    host: str = "127.0.0.1",
    port: int = 8765,
    annotator: str = "",
    token: str = "",
    review: bool = False,
    blind_n: int | None = None,
) -> LabelHTTPServer:
    if host != "127.0.0.1":
        raise ValueError("Server must bind to 127.0.0.1 only.")
    store = configure(base_dir, annotator, review=review, blind_n=blind_n)
    return LabelHTTPServer((host, port), LabelRequestHandler, store, token)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Local complaint labeling server (127.0.0.1 only).")
    ap.add_argument("--base-dir", type=Path, default=ROOT, help="Project/storage root directory.")
    ap.add_argument("--port", type=int, default=8765, help="Port on 127.0.0.1 (default: 8765).")
    ap.add_argument("--annotator", default="", help="second annotator name: labels go to labels_<name>.jsonl")
    ap.add_argument("--token", default="", help="require ?token=... (use when shared through a tunnel)")
    ap.add_argument("--review", action="store_true",
                    help="owner reviews the other annotators' labels: a frozen blind subset first, then pre-filled")
    ap.add_argument("--blind", type=int, default=None, help="size of the blind subset, default 60 (drawn once, then frozen)")
    args = ap.parse_args(argv)
    args.annotator = args.annotator.strip()
    if args.annotator and not args.token:
        ap.error("--annotator is meant for sharing through a tunnel: give --token too")
    if args.review and args.annotator:
        ap.error("--review is for the owner: do not combine it with --annotator")
    if args.token and not re.fullmatch(r"[A-Za-z0-9_-]{16,}", args.token):
        ap.error("--token: at least 16 characters from A-Z a-z 0-9 _ - (python -c 'import secrets; print(secrets.token_hex(8))')")

    try:
        server = make_server(base_dir=args.base_dir, host="127.0.0.1", port=args.port,
                             annotator=args.annotator, token=args.token, review=args.review, blind_n=args.blind)
    except ValueError as err:
        ap.error(str(err))
    if args.review:
        missing = server.store.missing_reference_items()
        if missing:
            print(f"review: {len(missing)} labeled ids are not in pool/manual and cannot be reviewed: "
                  f"{missing[:5]}", file=sys.stderr)
    print(f"Labeling tool listening on http://127.0.0.1:{args.port} (base_dir={args.base_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
