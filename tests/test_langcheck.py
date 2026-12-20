import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from complaints.langcheck import kazakh_signals, matches_language  # noqa: E402

RUSSIAN = [
    "Привезли другой размер, верните деньги",
    "Купил пирожок, он испорчен. Дорогой магазин, разберитесь",
    "Сон пропал, жду посылку третью неделю, по посылкам никакой информации",
    "Долгой доставки такой не видел, мы не едим уже два часа",
]
KAZAKH_NO_LETTERS = [
    "Ноутбук алмас бурын ойланып алыныздар, менин заказым али жеткен жок.",
    "Саламатсыздар ма, ботинка заказым али келмеди. Курьер качан алып келеди",
    "космша аркылы алган худи жыртылп келген сон бутинине ауыстырп бериниздерши",
]


class LangCheckTests(unittest.TestCase):
    def test_russian_has_no_kazakh_signal(self):
        for t in RUSSIAN:
            self.assertEqual(kazakh_signals(t), 0, t)
            self.assertTrue(matches_language(t, "ru"), t)

    def test_kazakh_without_kazakh_letters_is_detected(self):
        for t in KAZAKH_NO_LETTERS:
            self.assertGreaterEqual(kazakh_signals(t), 1, t)
            self.assertTrue(matches_language(t, "kk"), t)

    def test_one_kazakh_word_allowed_in_russian(self):
        self.assertTrue(matches_language("Рахмет за доставку, но коробка мятая", "ru"))
        self.assertFalse(matches_language("Заказ кешігіп келді, ақшамды верните", "ru"))


if __name__ == "__main__":
    unittest.main()
