"""Cohen's kappa used for inter-annotator agreement."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.agreement import kappa  # noqa: E402


class KappaTests(unittest.TestCase):
    def test_known_values(self) -> None:
        self.assertAlmostEqual(kappa(list("aabb"), list("aabb")), 1.0)
        # po = 0.5, pe = 0.5 -> 0
        self.assertAlmostEqual(kappa(list("abab"), list("aabb")), 0.0)
        # textbook 2x2: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> po .7, pe .5 -> .4
        a = ["y"] * 25 + ["n"] * 25
        b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
        self.assertAlmostEqual(kappa(a, b), 0.4)
        self.assertIsNone(kappa(["x", "x"], ["x", "x"]))
        self.assertIsNone(kappa([], []))


if __name__ == "__main__":
    unittest.main()
