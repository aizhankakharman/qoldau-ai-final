import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from complaints.bootstrap import paired_bootstrap  # noqa: E402
from complaints.metrics import item_scores  # noqa: E402
from complaints.prompts import select_shots  # noqa: E402
from complaints.schema import format_target, normalize_value, parse_output  # noqa: E402

GOLD = {"product": "electronics", "problem_type": "damaged", "customer_request": "refund", "language": "kk"}


class SchemaTests(unittest.TestCase):
    def test_round_trip(self):
        fields, reply, valid = parse_output(format_target(GOLD, "Кешіріңіз!"))
        self.assertTrue(valid)
        self.assertEqual(fields, GOLD)
        self.assertEqual(reply, "Кешіріңіз!")

    def test_normalization(self):
        self.assertEqual(normalize_value("problem_type", " Late_Delivery "), "late")
        self.assertEqual(normalize_value("problem_type", "wrong_item"), "wrong_or_incomplete")
        self.assertEqual(normalize_value("problem_type", "Incomplete"), "wrong_or_incomplete")
        self.assertEqual(normalize_value("problem_type", "poor_quality"), "poor_quality")
        self.assertEqual(normalize_value("language", "KZ"), "kk")
        self.assertEqual(normalize_value("customer_request", "not_specified"), "none")
        self.assertEqual(normalize_value("product", "laptop"), "laptop")  # not in list -> stays wrong

    def test_invalid_json(self):
        self.assertFalse(parse_output('{"product": "electronics", "problem_type": ')[2])
        self.assertFalse(parse_output('{"product": "electronics"}\nreply')[2])  # missing fields
        self.assertFalse(parse_output("no json at all")[2])


class MetricTests(unittest.TestCase):
    def test_invalid_json_scores_zero(self):
        s = item_scores({"valid_json": False, "fields": None}, GOLD)
        self.assertEqual(s["mean_em"], 0.0)

    def test_partial(self):
        pred = dict(GOLD, language="mixed")
        s = item_scores({"valid_json": True, "fields": pred}, GOLD)
        self.assertEqual(s["mean_em"], 0.75)


class BootstrapTests(unittest.TestCase):
    def test_identical_systems(self):
        r = paired_bootstrap([1, 0, 1, 1], [1, 0, 1, 1], n_boot=200)
        self.assertEqual((r["diff"], r["ci_low"], r["ci_high"]), (0.0, 0.0, 0.0))

    def test_clear_win(self):
        r = paired_bootstrap([1] * 50, [0] * 50, n_boot=200)
        self.assertEqual(r["ci_low"], 1.0)


class ShotTests(unittest.TestCase):
    def test_one_per_language_and_deterministic(self):
        rows = [{"id": f"{l}{i}", "text": "x", "reply": "y",
                 "label": dict(GOLD, language=l, problem_type=p)}
                for l in ["kk", "ru", "mixed"] for i, p in enumerate(["damaged", "wrong_or_incomplete", "late"] * 3)]
        a = select_shots(rows, 4, seed=1)
        self.assertEqual(len(a), 4)
        self.assertEqual({r["label"]["language"] for r in a}, {"kk", "ru", "mixed"})
        self.assertEqual([r["id"] for r in a], [r["id"] for r in select_shots(rows, 4, seed=1)])



class SchemaChangeTests(unittest.TestCase):
    def test_four_problem_types_and_old_name(self):
        from complaints.schema import ALLOWED, is_valid_label
        self.assertEqual(ALLOWED["problem_type"], ["damaged", "wrong_or_incomplete", "late", "poor_quality"])
        old = {"product": "electronics", "problem_type": "wrong_item", "customer_request": "refund", "language": "kk"}
        self.assertFalse(is_valid_label(old))
        self.assertTrue(is_valid_label({f: normalize_value(f, v) for f, v in old.items()}))

    def test_four_shots_cover_four_problem_types(self):
        from complaints.prompts import select_shots
        rows = [{"id": f"{l}{p}{i}", "text": "t", "label": {"language": l, "problem_type": p}}
                for l in ["kk", "ru", "mixed"] for p in ["damaged", "wrong_or_incomplete", "late", "poor_quality"]
                for i in range(3)]
        for seed in (1, 2, 3):
            shots = select_shots(rows, 4, seed)
            self.assertEqual({s["label"]["problem_type"] for s in shots},
                             {"damaged", "wrong_or_incomplete", "late", "poor_quality"})
            self.assertTrue({"kk", "ru", "mixed"} <= {s["label"]["language"] for s in shots})

if __name__ == "__main__":
    unittest.main()
