"""Unit tests for privacy scrubbing and local labeling tool storage/queue logic."""

import json
import sys
import urllib.parse
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from complaints.privacy import has_kazakh_letters, scrub  # noqa: E402
from complaints.schema import ALLOWED  # noqa: E402
from tools import label_app  # noqa: E402


class PrivacyTests(unittest.TestCase):
    def test_scrub_phones_three_formats(self) -> None:
        s1, r1 = scrub("звоните +7 701 123 45 67")
        self.assertEqual(s1, "звоните [PHONE]")
        self.assertEqual(r1, [("+7 701 123 45 67", "[PHONE]")])

        s2, r2 = scrub("тел 87071234567")
        self.assertEqual(s2, "тел [PHONE]")
        self.assertEqual(r2, [("87071234567", "[PHONE]")])

        s3, r3 = scrub("номер +7 (727) 250-12-34!")
        self.assertEqual(s3, "номер [PHONE]!")
        self.assertEqual(r3, [("+7 (727) 250-12-34", "[PHONE]")])

    def test_scrub_email_and_order_numbers(self) -> None:
        s_mail, r_mail = scrub("почта user.test@example.kz тут")
        self.assertEqual(s_mail, "почта [EMAIL] тут")
        self.assertEqual(r_mail, [("user.test@example.kz", "[EMAIL]")])

        s_ord, r_ord = scrub("код 1234567890")
        self.assertEqual(s_ord, "код [ORDER]")
        self.assertEqual(r_ord, [("1234567890", "[ORDER]")])

        s_spaced, r_spaced = scrub("карта 4400 4301 1234 5678")
        self.assertEqual(s_spaced, "карта [ORDER]")
        self.assertEqual(r_spaced, [("4400 4301 1234 5678", "[ORDER]")])

    def test_scrub_preserves_prices_sizes_dates(self) -> None:
        sample = "5000 тг, 42 размер, 12.12"
        cleaned, repl = scrub(sample)
        self.assertEqual(cleaned, sample)
        self.assertEqual(repl, [])

    def test_has_kazakh_letters(self) -> None:
        self.assertTrue(has_kazakh_letters("сөз"))
        self.assertTrue(has_kazakh_letters("ҚАЗАҚ"))
        self.assertFalse(has_kazakh_letters("обычный текст 123"))
        self.assertFalse(has_kazakh_letters(""))


class LabelStoreTests(unittest.TestCase):
    def test_storage_round_trip_latest_wins_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = label_app.configure(tmp)
            first_prod = ALLOWED["product"][0]
            second_prod = ALLOWED["product"][1]
            prob = ALLOWED["problem_type"][0]
            req = ALLOWED["customer_request"][0]
            lang = ALLOWED["language"][0]

            store.save_label(
                item_id="item_1",
                include="yes",
                text_clean="clean v1",
                product=first_prod,
                problem_type=prob,
                customer_request=req,
                language=lang,
                note="first",
            )
            store.save_label(
                item_id="item_1",
                include="yes",
                text_clean="clean v2",
                product=second_prod,
                problem_type=prob,
                customer_request=req,
                language=lang,
                note="updated",
            )

            # Append-only log preserves both lines, latest line wins
            all_events = store.load_all_label_events()
            self.assertEqual(len(all_events), 2)
            latest = store.load_latest_labels()
            self.assertEqual(len(latest), 1)
            self.assertEqual(latest["item_1"]["product"], second_prod)
            self.assertEqual(latest["item_1"]["text_clean"], "clean v2")
            self.assertEqual(latest["item_1"]["note"], "updated")

            # Invalid value is rejected
            with self.assertRaises(ValueError):
                store.save_label(
                    item_id="item_2",
                    include="yes",
                    text_clean="clean",
                    product="__invalid_product__",
                    problem_type=prob,
                    customer_request=req,
                    language=lang,
                )

            # Missing required field when include=yes is rejected
            with self.assertRaises(ValueError):
                store.save_label(
                    item_id="item_2",
                    include="yes",
                    text_clean="clean",
                    product=first_prod,
                    problem_type="",
                    customer_request=req,
                    language=lang,
                )

            # Excluded item does not require the four fields
            excluded = store.save_label(item_id="item_3", include="no", text_clean="skip")
            self.assertFalse(excluded["include"])
            stats = store.get_stats()
            self.assertEqual(stats["labeled_total"], 2)
            self.assertEqual(stats["included_total"], 1)
            self.assertEqual(stats["excluded_total"], 1)

    def test_add_manual_numbering_groups_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            manual_path = base / "data" / "raw" / "manual.jsonl"
            manual_path.parent.mkdir(parents=True, exist_ok=True)
            existing = {
                "id": "man_0002",
                "source": "manual",
                "app": "2gis",
                "platform": "2gis",
                "url": "",
                "date": "2026-12-19",
                "rating": None,
                "group": "man_0002",
                "text": "existing stub",
            }
            manual_path.write_text(json.dumps(existing) + "\n", encoding="utf-8")

            store = label_app.LabelStore(base)
            self.assertEqual(store.next_manual_id(), "man_0003")

            created, dups = store.add_manual(
                text="existing stub",
                platform="telegram",
                url="https://t.me/test/1",
                date_seen="2026-12-19",
                case_id="",
            )
            self.assertEqual(created["id"], "man_0003")
            self.assertEqual(created["group"], "https://t.me/test/1")
            self.assertEqual(dups, ["man_0002"])

            created2, dups2 = store.add_manual(
                text="fresh stub",
                platform="other",
                url="https://example.com/x",
                case_id="case_A",
            )
            self.assertEqual(created2["id"], "man_0004")
            self.assertEqual(created2["group"], "case_A")
            self.assertEqual(dups2, [])

    def test_queue_ordering_filters_and_xss_escaping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            raw_dir = base / "data" / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            pool_rows = [
                {
                    "id": "as_1",
                    "source": "appstore",
                    "app": "app_a",
                    "url": "javascript:alert(1)",
                    "date": "2026-12-01",
                    "rating": 1,
                    "group": "g1",
                    "text": "plain text <script>alert(1)</script> +7 701 123 45 67",
                },
                {
                    "id": "as_2",
                    "source": "appstore",
                    "app": "app_b",
                    "url": "https://example.com",
                    "date": "2026-12-02",
                    "rating": 2,
                    "group": "g2",
                    "text": "қазақша мәтін",
                    "relevance": 1,
                },
            ]
            (raw_dir / "pool.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in pool_rows) + "\n",
                encoding="utf-8",
            )
            store = label_app.LabelStore(base)
            store.add_manual(text="manual entry", platform="2gis")

            # Order: manual first, then relevant Kazakh pool item, then the rest
            q = store.get_unlabeled_queue()
            self.assertEqual([it["id"] for it in q], ["man_0001", "as_2", "as_1"])

            # Filters
            self.assertEqual([it["id"] for it in store.get_unlabeled_queue(kk_only=True)], ["as_2"])
            self.assertEqual([it["id"] for it in store.get_unlabeled_queue(source="manual")], ["man_0001"])
            self.assertEqual([it["id"] for it in store.get_unlabeled_queue(app="app_a")], ["as_1"])

            # Escaping & no pre-checked radio on unlabeled item
            rendered = label_app._render_item_section(store, pool_rows[0])
            self.assertNotIn("<script>alert(1)</script>", rendered)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", rendered)
            self.assertNotIn('href="javascript:', rendered)
            self.assertIn("[PHONE]", rendered)
            self.assertNotIn(" checked>", rendered)


class SharedAccessTests(unittest.TestCase):
    """Second annotator behind a tunnel: token required, separate label file, no /add."""

    def setUp(self) -> None:
        import threading
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        (base / "data" / "raw").mkdir(parents=True)
        (base / "data" / "raw" / "pool.jsonl").write_text("")
        self.server = label_app.make_server(base_dir=base, port=0, annotator="Colleague", token="tok123tok123tok123")
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def get(self, path, cookie=None, method="GET"):
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1])
        conn.request(method, path, body="" if method == "POST" else None, headers={"Cookie": cookie} if cookie else {})
        r = conn.getresponse()
        r.read()
        return r.status, r.getheader("Set-Cookie"), r.getheader("Location")

    def test_token_cookie_redirect_and_separate_file(self) -> None:
        self.assertEqual(self.get("/")[0], 403)
        self.assertEqual(self.get("/?token=wrong")[0], 403)
        status, cookie, location = self.get("/item?id=x&token=tok123tok123tok123")
        self.assertEqual(status, 303)
        self.assertEqual(location, "/item?id=x")  # token removed from the address
        jar = cookie.split(";")[0]
        self.assertEqual(self.get("/stats", jar)[0], 200)
        self.assertEqual(self.server.store.labels_path.name, "labels_colleague.jsonl")

    def test_annotator_cannot_add_complaints(self) -> None:
        jar = self.get("/?token=tok123tok123tok123")[1].split(";")[0]
        self.assertEqual(self.get("/add", jar)[0], 403)
        self.assertEqual(self.get("/add", jar, method="POST")[0], 403)

    def test_non_latin_annotator_name_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            label_app.LabelStore(self.tmp.name, annotator="Айгерим")


class ReviewModeTests(unittest.TestCase):
    """Owner reviews the others' labels: frozen blind subset first (nothing shown), then pre-filled."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        raw = self.base / "data" / "raw"
        raw.mkdir(parents=True)
        pool = [{"id": f"as_{i}", "source": "appstore", "app": "app_a", "text": f"доставка опоздала {i}",
                 "relevance": 1} for i in range(1, 7)]
        manual = [{"id": f"man_{i:04d}", "source": "manual", "platform": "kaspi_reviews",
                   "text": f"сынып келді {i}"} for i in range(1, 5)]
        (raw / "pool.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pool))
        (raw / "manual.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in manual))
        colleague = label_app.LabelStore(self.base, annotator="colleague")
        for i in range(1, 5):
            colleague.save_label(f"man_{i:04d}", "yes", "сынып келді", "unspecified", "damaged", "none", "kk")
        self.helper = label_app.LabelStore(self.base, annotator="helper")
        for i in range(1, 5):
            self.helper.save_label(f"as_{i}", "yes", "доставка опоздала", "unspecified", "late", "none", "ru")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_queue_is_others_labels_blind_first_and_frozen(self) -> None:
        store = label_app.LabelStore(self.base, review=True, blind_n=4)
        blind = json.loads(store.blind_path.read_text())["ids"]
        self.assertEqual(len(blind), 4)
        self.assertEqual(sum(b.startswith("man_") for b in blind), 2)  # stratified: 2 per annotator
        queue = [it["id"] for it in store.get_unlabeled_queue()]
        self.assertEqual(sorted(queue), sorted([f"man_{i:04d}" for i in range(1, 5)] + [f"as_{i}" for i in range(1, 5)]))
        self.assertEqual(queue[:4], blind)  # as_5, as_6 (nobody labeled them) are not in the queue
        # new labels by the others and a restart do not change the blind subset
        self.helper.save_label("as_5", "no")
        again = label_app.LabelStore(self.base, review=True, blind_n=50)
        self.assertEqual(again._blind, blind)
        self.assertIn("as_5", [it["id"] for it in again.get_unlabeled_queue()])

    def test_blind_hides_and_prefilled_shows_the_other_label(self) -> None:
        store = label_app.LabelStore(self.base, review=True, blind_n=4)
        blind = store._blind
        other = next(i for i in [f"man_{k:04d}" for k in range(1, 5)] + [f"as_{k}" for k in range(1, 5)]
                     if i not in blind)
        page_blind = label_app._render_item_section(store, store.get_item(blind[0]))
        self.assertNotIn(" checked>", page_blind)
        self.assertIn("Вслепую", page_blind)
        page_pre = label_app._render_item_section(store, store.get_item(other))
        self.assertIn('value="yes" checked>', page_pre)
        self.assertIn("Проверка", page_pre)
        # what the owner saw is recorded with the label
        rec_b = store.save_label(blind[0], "yes", "t", "unspecified", "damaged", "none", "kk")
        rec_p = store.save_label(other, "yes", "t", "unspecified", "late", "none", "ru")
        self.assertEqual(rec_b["review_mode"], "blind")
        self.assertEqual(rec_p["review_mode"], "prefilled")
        self.assertIn(rec_p["reference"]["annotator"], ("colleague", "helper"))
        self.assertEqual(rec_p["reference"]["problem_type"], "late" if other.startswith("as_") else "damaged")
        self.assertIn('data-prefilled="1"', page_pre)
        self.assertIn('data-prefilled=""', page_blind)
        self.assertEqual(store.labels_path.name, "labels.jsonl")
        st = store.get_stats()["review"]
        self.assertEqual((st["blind_done"], st["blind_total"], st["prefilled_done"], st["prefilled_total"]), (1, 4, 1, 4))

    def test_mode_is_inherited_and_reference_is_snapshotted(self) -> None:
        # the owner labeled man_0001 on their own before the review: never blind, stamped 'own'
        label_app.LabelStore(self.base).save_label("man_0001", "yes", "t", "unspecified", "damaged", "none", "kk")
        store = label_app.LabelStore(self.base, review=True, blind_n=4)
        self.assertNotIn("man_0001", store._blind)
        self.assertEqual(store.save_label("man_0001", "no")["review_mode"], "own")
        # a blind item re-saved later outside review mode stays blind, with the same snapshot
        b = next(i for i in store._blind if i.startswith("as_"))  # the helper said 'late'
        first = store.save_label(b, "yes", "t", "unspecified", "late", "none", "ru")
        plain = label_app.LabelStore(self.base)
        again = plain.save_label(b, "yes", "t", "unspecified", "damaged", "none", "ru")
        self.assertEqual(again["review_mode"], "blind")
        self.assertEqual(again["reference"], first["reference"])
        # the helper re-saving after the owner's review does not change what agreement compares to
        p = next(i for i in [f"as_{k}" for k in range(1, 5)] if i not in store._blind)
        rec = store.save_label(p, "yes", "t", "unspecified", "late", "none", "ru")
        self.helper.save_label(p, "yes", "t", "unspecified", "damaged", "none", "ru")
        from scripts.agreement import build
        owner = store.load_latest_labels()
        self.assertEqual(owner[p]["reference"]["problem_type"], rec["reference"]["problem_type"])
        out, _ = build(store.load_all_label_events())
        self.assertEqual(out["prefilled"]["fields"]["problem_type"]["changed"], 0)
        self.assertEqual(out["blind"]["items"], 1)  # pre-filled and 'own' items never enter kappa
        # kappa uses the label given blind (late = the helper's), not the later correction (damaged)
        self.assertEqual(out["blind"]["fields"]["problem_type"]["agreement"], 1.0)
        # 'own' is inherited outside review mode too
        self.assertEqual(plain.save_label("man_0001", "no")["review_mode"], "own")

    def test_reference_changed_while_reviewing_is_refused(self) -> None:
        store = label_app.LabelStore(self.base, review=True, blind_n=4)
        p = next(i for i in [f"as_{k}" for k in range(1, 5)] if i not in store._blind)
        shown = store.load_reference_labels()[p]["labeled_at"]
        page = label_app._render_item_section(store, store.get_item(p))
        self.assertIn(f'name="reference_seen" value="{shown}"', page)
        self.assertIn("e.repeat", page)  # the Enter guard is served with the page
        with self.assertRaises(label_app.ReferenceChanged):
            store.save_label(p, "yes", "t", "unspecified", "late", "none", "ru", reference_seen="2000-01-01T00:00:00Z")
        self.assertEqual(store.save_label(p, "yes", "t", "unspecified", "late", "none", "ru",
                                          reference_seen=shown)["review_mode"], "prefilled")

    def test_http_validation_error_keeps_timing_and_stale_reference_gets_409(self) -> None:
        import http.client
        import threading
        server = label_app.make_server(base_dir=self.base, port=0, review=True, blind_n=4)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            store = server.store
            p = next(i for i in [f"as_{k}" for k in range(1, 5)] if i not in store._blind)
            shown = store.load_reference_labels()[p]["labeled_at"]
            conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1])
            hdr = {"Content-Type": "application/x-www-form-urlencoded"}
            # missing include -> 400; the page keeps the original render time and reference version
            conn.request("POST", "/item", headers=hdr, body=urllib.parse.urlencode(
                {"id": p, "rendered_at": "1700000000.000", "reference_seen": shown}))
            r = conn.getresponse()
            page = r.read().decode()
            self.assertEqual(r.status, 400)
            self.assertIn('name="rendered_at" value="1700000000.000"', page)
            self.assertIn(f'name="reference_seen" value="{shown}"', page)
            # a stale (or empty) reference version -> 409, nothing saved, the current version shown
            for stale in ("2000-01-01T00:00:00Z", ""):
                conn.request("POST", "/item", headers=hdr, body=urllib.parse.urlencode(
                    {"id": p, "include": "no", "reference_seen": stale}))
                r = conn.getresponse()
                page = r.read().decode()
                self.assertEqual(r.status, 409)
                self.assertIn(f'name="reference_seen" value="{shown}"', page)
            self.assertNotIn(p, store.load_latest_labels())
        finally:
            server.shutdown()
            server.server_close()

    def test_short_blind_draw_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            label_app.LabelStore(self.base, review=True, blind_n=50)
        self.assertFalse((self.base / "data" / "labels" / "review_blind_ids.json").exists())

    def test_review_server_saves_mode_and_seconds(self) -> None:
        import http.client
        import threading
        import time as _t
        server = label_app.make_server(base_dir=self.base, port=0, review=True, blind_n=4)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1])
            conn.request("GET", "/")
            page = conn.getresponse().read().decode()
            self.assertIn("Вслепую", page)
            b = server.store._blind[0]
            body = urllib.parse.urlencode({"id": b, "include": "yes", "text_clean": "t", "product": "unspecified",
                                           "problem_type": "late", "customer_request": "none", "language": "ru",
                                           "rendered_at": f"{_t.time() - 7:.3f}"})
            conn.request("POST", "/item", body=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
            self.assertEqual(conn.getresponse().status, 303)
            rec = server.store.load_latest_labels()[b]
            self.assertEqual(rec["review_mode"], "blind")
            self.assertGreaterEqual(rec["review_seconds"], 6)
        finally:
            server.shutdown()
            server.server_close()

    def test_review_is_owner_only(self) -> None:
        with self.assertRaises(ValueError):
            label_app.LabelStore(self.base, annotator="helper", review=True)


if __name__ == "__main__":
    unittest.main()
