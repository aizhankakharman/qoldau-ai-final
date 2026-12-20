"""Output schema, normalization rules and output parser.

Fixed before any training (see docs/PREREGISTRATION.md). The same rules are
applied to every setup: few-shot, LoRA and QLoRA.

A model answer has two parts:
    line 1:   a JSON object with exactly the four fields below
    line 2+:  a short polite reply to the customer
"""

import json
import re

FIELDS = ["product", "problem_type", "customer_request", "language"]

# All four fields are closed lists, so exact match is well defined.
ALLOWED = {
    "product": [
        "food_grocery",     # groceries, produce, drinks, eggs, meat
        "ready_food",       # restaurant / cafe meals: pizza, burger, sushi
        "electronics",      # phones, laptops, headphones, chargers, cases, screen glass
        "home_appliances",  # kettle, microwave, vacuum, iron, washing machine
        "clothing_shoes",   # clothes, shoes, bags, belts, jewellery
        "beauty_health",    # cosmetics, perfume, hygiene, medicines
        "home_goods",       # furniture, kitchenware, decor, bedding, cleaning products
        "kids_toys",        # toys, baby goods, diapers
        "other",            # a named product outside the lists above (books, auto parts, flowers, sport)
        "unspecified",      # no product can be identified ("заказ", "посылка", "тапсырыс")
    ],
    "problem_type": [
        # priority when a complaint has several: damaged > wrong_or_incomplete > late > poor_quality
        "damaged",              # arrived broken, crushed, torn, spoiled, leaking, not working
        "wrong_or_incomplete",  # not what was ordered or shown (product, size, colour, model), or parts/items missing
        "late",                 # delivered late, still not delivered, lost in transit
        "poor_quality",         # arrived intact, right and complete, but quality is bad: broke or wore out
                                # after use, works badly, bad material or smell, poor fit
    ],
    "customer_request": [
        "refund",           # money back, cancel with money back
        "replacement",      # exchange, send the right / intact item, send the missing item
        "delivery",         # deliver it now / tell me where the order is and when it arrives
        "compensation",     # discount, promo code, bonus, partial compensation
        "other",            # an explicit request not listed (call me back, punish the courier)
        "none",             # no explicit request: venting, warning other buyers
    ],
    "language": ["kk", "ru", "mixed"],
}

# Normalization of model outputs. Applied identically to every setup and to
# gold labels. Keys are compared after lowercasing and stripping.
SYNONYMS = {
    "product": {
        "food": "food_grocery", "grocery": "food_grocery", "groceries": "food_grocery",
        "restaurant_food": "ready_food", "meal": "ready_food", "fast_food": "ready_food",
        "appliances": "home_appliances", "appliance": "home_appliances",
        "clothing": "clothing_shoes", "clothes": "clothing_shoes", "shoes": "clothing_shoes",
        "beauty": "beauty_health", "cosmetics": "beauty_health", "health": "beauty_health",
        "home": "home_goods", "furniture": "home_goods", "household": "home_goods",
        "toys": "kids_toys", "kids": "kids_toys",
        "unknown": "unspecified", "none": "unspecified", "n/a": "unspecified", "": "unspecified",
    },
    "problem_type": {
        "damage": "damaged", "broken": "damaged",  # "defective" is not mapped: damaged or poor_quality
        "wrong_item": "wrong_or_incomplete", "wrong": "wrong_or_incomplete",
        "wrong_product": "wrong_or_incomplete", "missing": "wrong_or_incomplete",
        "missing_item": "wrong_or_incomplete", "incomplete": "wrong_or_incomplete",
        "late_delivery": "late", "delay": "late", "delayed": "late", "not_delivered": "late",
        "quality": "poor_quality", "bad_quality": "poor_quality", "low_quality": "poor_quality",
    },
    "customer_request": {
        "money_back": "refund", "return": "refund", "cancel": "refund",
        "exchange": "replacement", "replace": "replacement",
        "delivery_status": "delivery", "deliver": "delivery", "status": "delivery",
        "discount": "compensation", "promo": "compensation",
        "not_specified": "none", "no_request": "none", "": "none",
    },
    "language": {
        "kz": "kk", "kaz": "kk", "kazakh": "kk", "қазақ": "kk",
        "rus": "ru", "russian": "ru",
        "mix": "mixed", "kk-ru": "mixed", "ru-kk": "mixed",
    },
}


def normalize_value(field, value):
    """Lowercase, strip, map synonyms. Values outside the allowed list stay as
    they are and therefore never match a gold label."""
    if value is None:
        value = ""
    v = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    if field == "language":
        v = v.replace("_", "-")
    v = SYNONYMS[field].get(v, v)
    return v


def normalize_label(label):
    return {f: normalize_value(f, label.get(f)) for f in FIELDS}


_JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)


def parse_output(text):
    """Split a raw model answer into (fields, reply, valid_json).

    valid_json is True only if the first {...} block parses as a JSON object
    that contains all four fields. If it is False, the answer scores 0 on all
    four fields (scoring rule from the assignment).
    """
    match = _JSON_RE.search(text or "")
    if not match:
        return None, (text or "").strip(), False
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, text[match.end():].strip(), False
    if not isinstance(obj, dict) or not all(f in obj for f in FIELDS):
        return None, text[match.end():].strip(), False
    reply = text[match.end():].strip()
    reply = re.sub(r"^(reply|ответ|жауап)\s*:\s*", "", reply, flags=re.IGNORECASE)
    return normalize_label(obj), reply, True


def format_target(label, reply):
    """The exact text a fine-tuned model is trained to produce."""
    obj = {f: label[f] for f in FIELDS}
    return json.dumps(obj, ensure_ascii=False) + "\n" + reply.strip()


def is_valid_label(label):
    return all(label.get(f) in ALLOWED[f] for f in FIELDS)
