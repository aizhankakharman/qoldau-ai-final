# DSSC5113 final project, option C: cheapest way to adapt a small LLM to Kazakh and Russian complaints

## Research question

I want to know which way of adapting a small open LLM (at most 1.5B parameters) works best for
the compute it costs: few-shot prompting, LoRA or QLoRA. The task is to read a real customer
complaint in Kazakh, Russian or mixed language and turn it into a JSON with four fields plus a
short reply.

**Hypothesis** (written before the experiments, see [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md)):
LoRA trained on synthetic complaints will be better than 4-shot prompting on real complaints
(95% paired bootstrap CI above 0), especially for Kazakh and mixed complaints. QLoRA will be
within 3 points of LoRA, will use less memory but will be slower.

## Task

Input: a complaint about goods that came damaged, wrong or incomplete, late, or with poor quality.

Output:
- line 1: JSON `{"product", "problem_type", "customer_request", "language"}`, values come from
  fixed lists in [`src/complaints/schema.py`](src/complaints/schema.py)
- line 2: a short polite reply in the same language as the complaint

Model: Qwen2.5-1.5B-Instruct.

## Results

Test set: 308 real complaints, I evaluated on it only once. Numbers are mean over 3 seeds
(+/- std). EM = exact match per field, averaged over the 4 fields. GPU: one NVIDIA T4 on Kaggle.
Full tables and error examples are in [`experiments/results.md`](experiments/results.md)
(made by `scripts/analyze.py`).

| setup | mean EM | product | problem | request | language | valid JSON | hallucinated replies | train peak GPU | infer peak GPU | latency | train time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| few-shot (4 examples) | 37.9 +/- 4.1 | 26.1 | 57.5 | 30.0 | 38.2 | 100 | 38.9 +/- 4.2 | - | 3.3 GB | 4.3 s | - |
| **LoRA r32** | **71.0 +/- 0.4** | 48.9 | 61.9 | 83.1 | 90.0 | 100 | 22.8 +/- 0.2 | 10.5 GB | 3.1 GB | 3.1 s | 12.2 min |
| QLoRA r32 (NF4) | 70.1 +/- 0.6 | 49.5 | 60.1 | 82.6 | 88.4 | 100 | 26.1 +/- 2.2 | 8.6 GB | 1.3 GB | 7.9 s | 12.5 min |

Paired bootstrap over complaint groups (10,000 resamples, 95% CI):
- LoRA vs few-shot: **+33.1 [+30.6, +35.5]**
- QLoRA vs few-shot: +32.2 [+29.9, +34.5]
- LoRA vs QLoRA: +0.9 [-0.4, +2.1], not significant

By language (mean EM, n = 171 kk / 120 ru / 17 mixed):

| setup | kk | ru | mixed |
|---|---|---|---|
| few-shot | 28.1 | 52.8 | 31.4 |
| LoRA r32 | 64.8 | 81.1 | 62.3 |
| QLoRA r32 | 63.1 | 81.0 | 64.7 |

Mixed has only 17 complaints, so this number is not very reliable.

**Hallucinations.** An LLM judge (Gemini) checked the replies with a fixed rubric and did not
see which setup made them. My hand check of 60 verdicts (20 per setup) is not finished yet, the
sample is in `experiments/hallucination_audit/`. So for now these rates come only from the judge.
Few-shot often makes up details (55 replies) or says that something was already done (86). LoRA
almost never does this (0 and 5). Almost all LoRA hallucinations (208 of 211) apologise for the
wrong problem, for example for a delay when the goods were spoiled. In 156 of these 208 (75%)
the `problem_type` field is also wrong.

**Was the hypothesis right?** Yes, mostly. LoRA is much better than few-shot and the CI is far
above 0. The gain is biggest for Kazakh (+36.7 points, Russian +28.3). QLoRA is within 1 point
of LoRA and uses less memory, like I expected.

**Negative results.**
1. QLoRA saves little memory for a 1.5B model: only 18% less in training (8.6 vs 10.5 GB),
   because activations take most of the memory, not the weights. But inference is 2.6x slower
   (7,917 vs 3,082 ms per request). The unmerged LoRA control (seed 1 only) takes 5.0 s, so
   about 3 s come from 4-bit de-quantization and about 2 s from not merging the adapter.
2. I chose rank 32 over rank 8 with my pre-registered rule (+1.06 points), but on real
   validation both ranks are the same (73.0 vs 73.0). The whole gain was on synthetic validation
   (93.5 vs 91.4).
3. Even after fine-tuning, Kazakh is 16 points below Russian, and `product` is the weakest
   field (49%).

## Data

| split | what | size | file |
|---|---|---|---|
| train | synthetic complaints written by LLMs, marked `synthetic: true` | 1,312 (kk 474, ru 499, mixed 339) | `data/synthetic/train.jsonl` |
| val (synthetic) | held-out synthetic batches | 169 | `data/val/val_synthetic.jsonl` |
| val (real) | about 15% of the real complaint groups | 53 | `data/val/val_real.jsonl` |
| **test** | **real complaints, labeled by hand, frozen before training** | **308** (kk 171, ru 120, mixed 17) | `data/test/test.jsonl` |

Real complaints come from App Store reviews of delivery and marketplace apps and from Kazakh
product reviews on kaspi.kz. How I collected them and froze the test set:
[`docs/DATA_COLLECTION.md`](docs/DATA_COLLECTION.md). All decisions are in the decision log in
[`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md).

The test set has no synthetic text. The SHA256 of the test file is in `data/test/SHA256SUMS`
and the same hash is saved in all 10 test runs in `experiments/runs.csv`. The split scripts also
remove synthetic rows that are too close to real test or validation texts (character 5-gram
Jaccard >= 0.6).

## Labeling rules

The full rules are in [`docs/LABELING_RULES.md`](docs/LABELING_RULES.md). In short:

- **problem_type**: `damaged`, `wrong_or_incomplete`, `late`, `poor_quality`. If there are two
  problems, I take the one the request is about, otherwise the priority is
  damaged > wrong_or_incomplete > late > poor_quality.
- **product**: one of 10 categories (`food_grocery`, `ready_food`, `electronics`,
  `home_appliances`, `clothing_shoes`, `beauty_health`, `home_goods`, `kids_toys`, `other`,
  `unspecified`). Only the complaint text is used.
- **customer_request**: `refund`, `replacement`, `delivery`, `compensation`, `other`, `none`.
  Only an explicit request counts.
- **language**: `kk`, `ru`, `mixed`. Russian loanwords inside a Kazakh sentence are still `kk`.
  A Russian verb or a whole Russian clause makes it `mixed`.
- Names, phones, addresses and order numbers are replaced with `[NAME]`, `[PHONE]` and so on.

**Ambiguous cases** (how I decided):
- two problems in one text: "Курьер опоздал на час и привёз не тот размер" → `wrong_or_incomplete`
  (higher priority than `late`)
- size: the wrong size came ("M бергем, L келді") → `wrong_or_incomplete`; the right size fits badly
  ("размер маломерит") → `poor_quality`
- food: spoiled or expired → `damaged`; edible but tasteless → `poor_quality`
- only the price ("тым қымбат") or only "do not buy" with no reason → not a goods complaint, left out
- a shop name is not a product: "заказ с Magnum опоздал" → `unspecified`

**Labeled examples** (written to show the rules, not part of any split):

| complaint | product | problem_type | customer_request | language |
|---|---|---|---|---|
| "Заказ 2 апта кешігіп келді, доставкаларыңыз мүлдем нашар" | unspecified | late | none | kk |
| "Привезли не тот размер кроссовок, хочу обменять" | clothing_shoes | wrong_or_incomplete | replacement | ru |
| "Футболка екі рет кигеннен кейін жыртылып кетті, сапасы өте нашар" | clothing_shoes | poor_quality | none | kk |
| "Телефонға защитное стекло алғам, сынып келді, ақшамды қайтарыңдар" | electronics | damaged | refund | kk |
| "Продукты алдырдым, яйца все разбиты, верните деньги" | food_grocery | damaged | refund | mixed |
| "Посылка не пришла уже 3 недели, где она?" | unspecified | late | delivery | ru |

## Weights

Trained weights (LoRA r32 and QLoRA r32, seed 1; LoRA is the main model):
https://github.com/aizhankakharman/qoldau-ai-final/releases/tag/v1.0

All 12 adapters (LoRA and QLoRA, ranks 8 and 32, seeds 1-3) were trained in the Kaggle kernels
`dssc5113-complaints-runner` (LoRA) and `dssc5113-complaints-runner-b` (QLoRA). The test runs
used exactly these files (sha256 per file in `experiments/attached_adapters_ta.json` and
`experiments/attached_adapters_tb.json`).

## Inference demo (one command)

Download and unzip the weights, then:

```bash
pip install -r requirements.txt
python scripts/demo.py --adapter <adapter folder> "Заказ 2 апта кешігіп келді, ақшамды қайтарыңдар"
python scripts/demo.py --fewshot "Привезли не тот размер кроссовок"
```

It works on CUDA, Apple MPS or CPU and prints the JSON and the reply.

## How to reproduce

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m unittest discover tests            # unit tests
python3 scripts/collect_appstore.py                    # raw App Store reviews
python3 tools/label_app.py                             # labeling tool, http://127.0.0.1:8765
python3 scripts/build_real_splits.py --annotators colleague helper   # freeze test / real val
python3 scripts/generate_synthetic.py                  # synthetic training data
python3 scripts/build_synthetic_splits.py
# experiments: one Kaggle GPU kernel per plan, each line in plans/*.txt is one run
bash scripts/kaggle/push_run.sh plans/val_lora.txt                 && bash scripts/kaggle/fetch.sh
LANE=b bash scripts/kaggle/push_run.sh plans/val_qlora_pilot.txt   && LANE=b bash scripts/kaggle/fetch.sh
# test set, once, with the adapters from the validation kernels
LANE=ta KERNEL_SOURCES=<user>/dssc5113-complaints-runner   bash scripts/kaggle/push_run.sh plans/test_a.txt
LANE=tb KERNEL_SOURCES=<user>/dssc5113-complaints-runner-b bash scripts/kaggle/push_run.sh plans/test_b.txt
python3 scripts/judge_hallucinations.py --workers 4 experiments/predictions/test__{fewshot,lora,qlora}*_s?.jsonl
python3 tools/make_hallucination_audit.py              # blind sample of 60 for the hand check
python3 scripts/audit_agreement.py                     # judge vs human agreement
python3 scripts/analyze.py                             # all numbers in this README
python3 scripts/make_figures.py                        # all figures in experiments/figures/ (slides too)
```

Every run, also the failed ones, is one row in [`experiments/runs.csv`](experiments/runs.csv)
with seed, hardware, library versions, git commit and the exact command. Kaggle logs are in
`experiments/kaggle_log_*.txt`. All predictions are in `experiments/predictions/`.

`notebooks/analysis.ipynb` recomputes the main numbers from the saved predictions (no GPU): one
complaint traced from raw output to score, the main table, the bootstrap CI, results by language and cost.
