# Labeling rules

Fixed before training. Every real complaint in `data/test/` and `data/val/` is
labeled by hand with these rules. The allowed values live in
`src/complaints/schema.py` (`ALLOWED`).

## 0. Is it in scope?

Keep a text only if it is a customer complaint about goods that arrived **damaged**,
**wrong or incomplete**, **late / not at all**, or that are of **poor quality**.

Drop (mark `include = no`):
- complaints only about the app, the interface, missing Kazakh UI, payments, bank cards, prices;
- complaints only about a refund that is not coming back, with no goods problem described;
- courier rudeness with no goods problem;
- praise, questions, spam, texts under 3 words.

If a review describes a goods problem **and** something else (app bugs, rude support),
keep it and label only the goods problem.

## 1. `problem_type`: damaged / wrong_or_incomplete / late / poor_quality

| value | when |
|---|---|
| `damaged` | arrived broken, cracked, crushed, dented, torn, leaking, spoiled, expired, or does not work (no period of use mentioned): "сынып келді", "істемейді", "вмятина бар" |
| `wrong_or_incomplete` | not what was ordered or shown: another product, size, colour, model or material, "not as in the photo/description"; parts, accessories or items missing; someone else's order: "басқа түсі келді", "суреттегідей емес", "бір бөлшегі жоқ", "2 шт бергенмін, 1 келді" |
| `late` | arrived after the promised time, still not delivered, delivery date moved, lost parcel |
| `poor_quality` | arrived on time, intact, right and complete, but the customer is unhappy with its quality: broke or wore out **after a period of use**, works badly, thin or cheap material, bad smell, poor fit, "smaller than I expected": "2 күннен кейін сынып қалды", "сапасы нашар", "иісі жаман", "размер маломерит" |

**Two problems in one complaint.** Take the problem the customer's request is about.
If the request does not decide it, use the priority
`damaged > wrong_or_incomplete > late > poor_quality`.

- "Везли 5 дней, и чайник пришёл разбитый, верните деньги" → `damaged` (refund is about the broken kettle).
- "Курьер опоздал на час и привёз не тот размер" → `wrong_or_incomplete`.
- "Суреттегідей емес, сапасы да нашар" → `wrong_or_incomplete` (priority over `poor_quality`).
- **Size.** The delivered size differs from the size ordered ("M бергем, L келді") → `wrong_or_incomplete`.
  The ordered size came but fits badly, or the text does not say ("размер маломерит", "өлшемі кіші") → `poor_quality`.
- **Food.** Spoiled, rotten, expired, mouldy → `damaged`. Edible but tasteless or not fresh-tasting → `poor_quality`.
- **Price.** Only the price ("тым қымбат") → `include = no`. Quality not worth the price
  ("бағасына сай емес", "не стоит своих денег") → `poor_quality`.
- Only "do not buy" with no reason is not a goods problem → `include = no`.

Schema history: `wrong_item` was renamed to `wrong_or_incomplete` and `poor_quality` was added on
2026-12-19, before any real complaint was labeled, after a first look at Kazakh Kaspi reviews
showed that many negative reviews are about quality. Old synthetic rows labeled `wrong_item` are
normalized to `wrong_or_incomplete` (`src/complaints/schema.py`, `SYNONYMS`).

## 2. `product`: fixed category list

Pick the category of the goods the complaint is about.

| value | examples |
|---|---|
| `food_grocery` | eggs, milk, vegetables, meat, water, groceries in general ("продукты", "азық-түлік") |
| `ready_food` | pizza, burger, sushi, shawarma, a meal from a cafe or restaurant |
| `electronics` | phone, laptop, headphones, charger, phone case, screen protector glass |
| `home_appliances` | kettle, microwave, vacuum cleaner, iron, hair dryer, washing machine |
| `clothing_shoes` | clothes, shoes, sneakers, bags, belts, jewellery |
| `beauty_health` | cosmetics, perfume, shampoo, vitamins, medicines |
| `home_goods` | furniture, dishes, pans, decor, bedding, cleaning products |
| `kids_toys` | toys, baby food, diapers, kids' clothes go to `clothing_shoes` |
| `other` | a named product outside these lists: books, auto parts, flowers, sport goods, pet food |
| `unspecified` | no product is named: "заказ", "посылка", "тапсырыс", "затым" |

- Several products: take the one the problem is about; if it is about all of them, take the first named.
- A shop or service name is not a product: "заказ с Magnum опоздал" → `unspecified`
  unless goods are named ("продукты" → `food_grocery`).
- Use only the complaint text. The source page (e.g. the Kaspi product page a review was left on)
  is not seen by the model: if the text does not name the item, the product is `unspecified`
  ("Сынып келді" on a page for glasses → `unspecified`, `damaged`). An item that is only implied
  by a verb ("кидім" = I wore it) is not named: the product is still `unspecified`.

## 3. `customer_request`

| value | when |
|---|---|
| `refund` | wants money back, or cancellation with money back |
| `replacement` | wants an exchange, the right item, an intact item, or the missing item sent |
| `delivery` | wants the order delivered, asks where it is or when it will arrive |
| `compensation` | wants a discount, promo code, bonus or partial compensation |
| `other` | an explicit request that is not in the list: "call me", "punish the courier" |
| `none` | no explicit request: venting, rhetorical questions, "do not order here" |

- Only an **explicit** request counts. Do not infer a refund from anger.
- A rhetorical question ("как так можно?", "қалай сатасыздар?") is `none`.
- A question about the order status ("где мой заказ?", "қашан келеді?") is `delivery`.
- Two requests: take the first one.

## 4. `language`: kk / ru / mixed

The unit is the **clause** (a predicate with its words).

- `kk`: every clause has Kazakh grammar. Russian nouns used as loanwords inside a Kazakh
  clause do not make it mixed: "заказым 2 апта кешігіп келді", "курьер жұмыртқаны езіп әкепті" → `kk`.
  Kazakh written without Kazakh letters ("кешигип келди") is still `kk`.
- `ru`: every clause has Russian grammar. Single Kazakh words ("рахмет", "ғой") inside a
  Russian sentence do not make it mixed.
- `mixed`: at least one clause is Russian and at least one is Kazakh, or a clause has a Russian
  predicate in a Kazakh frame: "приложение өзі неудобный", "заказ бергем, а привезли другой" → `mixed`.

## 5. Privacy (before anything goes into the repository)

Remove or replace with `[NAME]`, `[PHONE]`, `[ADDRESS]`, `[ORDER]`:
names of people, phone numbers, addresses, order or tracking numbers, card numbers.
Shop and app names stay. Reviewer nicknames are never stored in the repository.

## 6. Labeled examples (illustrative)

| complaint | product | problem_type | customer_request | language |
|---|---|---|---|---|
| "Заказ 2 апта кешігіп келді, доставкаларыңыз мүлдем нашар" | unspecified | late | none | kk |
| "Привезли не тот размер кроссовок, хочу обменять" | clothing_shoes | wrong_or_incomplete | replacement | ru |
| "Футболка екі рет кигеннен кейін жыртылып кетті, сапасы өте нашар" | clothing_shoes | poor_quality | none | kk |
| "Телефонға защитное стекло алғам, сынып келді, ақшамды қайтарыңдар" | electronics | damaged | refund | kk |
| "Продукты алдырдым, яйца все разбиты, верните деньги" | food_grocery | damaged | refund | mixed |
| "Посылка не пришла уже 3 недели, где она?" | unspecified | late | delivery | ru |

These examples are written to illustrate the rules. They are not part of any data split.
