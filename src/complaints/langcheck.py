"""Cheap Kazakh-vs-Russian signal used only to filter synthetic rows whose text
does not match the language they were asked to be written in.

A word counts as a Kazakh signal if it
  - contains a Kazakh-only letter (ә і ң ғ ү ұ қ ө һ), or
  - IS one of a few Kazakh words (also as typed on a Russian keyboard: "жок", "кайда"), or
  - STARTS with a Kazakh stem ("кешигип", "акшамды", "заказым").
Matching is per whole word, so Russian words that merely contain such letters
("другой", "пирожок", "дорогой") are never counted. Russian words that start
like a stem were excluded from the lists ("сон", "тезис", "посылкам").
"""

import re

KK_LETTERS = re.compile(r"[әіңғүұқөһ]", re.IGNORECASE)
WORD = re.compile(r"\w+", re.UNICODE)

KK_WORDS = {
    "жок", "гой", "мен", "бул", "кеше", "бугин", "енди", "менин", "сенин", "ушин", "неге",
    "еди", "кайда", "качан", "кашан", "керек", "жана", "тез", "оте", "тагы", "болды", "ешким", "нашар",
}
KK_PREFIXES = (
    "тапсырыс", "жеткиз", "кешик", "келмед", "келди", "келип", "маган", "сиздер", "акша", "кайтар",
    "берип", "бергем", "бердим", "бериниз", "беринздер", "емес", "бирак", "мулдем", "хабарлас",
    "алдыр", "жибер", "сураймын", "сураган", "ауыстыр", "акелип", "айтыныз", "куттим", "кутип",
    "отырмын", "заказым", "заказды", "курьерге", "карасам", "жыртыл", "сынып", "бузыл", "жарылып",
    "езип", "шириг", "ашсам", "барлык", "жауап", "калай", "кандай",
)


def is_kazakh_word(word):
    w = word.lower()
    return bool(KK_LETTERS.search(w)) or w in KK_WORDS or w.startswith(KK_PREFIXES)


def kazakh_signals(text):
    """Number of words that look Kazakh."""
    return sum(1 for w in WORD.findall(text) if is_kazakh_word(w))


def matches_language(text, language):
    """ru: at most one Kazakh word ('рахмет', 'ғой' are allowed by the generation spec);
    kk / mixed: at least one Kazakh word."""
    n = kazakh_signals(text)
    return n <= 1 if language == "ru" else n >= 1
