# Pre-registration (written before any experiment)

## Research question

Which adaptation of an open LLM with at most 1.5B parameters (few-shot prompting, LoRA,
or LoRA on a 4-bit model, QLoRA) gives the best field accuracy per unit of compute when it
turns real Kazakh, Russian and mixed customer complaints into a four-field JSON and a reply?

## Hypotheses

- **H1 (main).** LoRA trained on synthetic complaints beats 4-shot prompting on mean field
  exact match on the real test set, and the 95% paired-bootstrap CI of the difference excludes 0.
- **H2.** The gain is largest on Kazakh and mixed complaints, because the base model's few-shot
  ability is weakest there.
- **H3.** QLoRA is within 3 points of LoRA in mean exact match, needs less GPU memory to hold the
  base model, but trains and answers more slowly because the 4-bit weights are de-quantized on the fly.
- **H4.** All setups score lower on real complaints than on synthetic validation complaints
  (synthetic-to-real gap); the gap is largest for `product` and `language`.

## Data

- **Test:** at least 300 real complaints, collected and labeled by hand (`docs/LABELING_RULES.md`),
  committed and pushed before any training. Evaluated once, at the end.
- **Validation:** real complaints labeled with the same rules (about 15% of labeled groups, split by
  author/case group) plus held-out synthetic batches.
- **Training:** synthetic complaints only, written by LLMs from label specs fixed by a script
  (`scripts/generate_synthetic.py`), every row `synthetic: true` with its generator recorded.
  Generated before the test set existed.

## Setups (identical system prompt, greedy decoding, max 200 new tokens)

| setup | what changes | seeds mean |
|---|---|---|
| few-shot | 4 examples from the training set in the prompt (one kk, one ru, one mixed, one random) | which 4 examples are drawn |
| LoRA | rank r in {8, 32}, alpha = 2r, all linear layers, dropout 0.05, lr 2e-4, 300 steps, batch 8 | LoRA init and data order |
| QLoRA | the chosen LoRA setup on an NF4 4-bit base with double quantization | LoRA init and data order |

Seeds: 1, 2, 3 for every setup in the main comparison.

## Choices made on validation only

1. **Base model**, among `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen3.5-0.8B`,
   `LiquidAI/LFM2.5-1.2B-Instruct`: highest few-shot mean exact match on synthetic validation
   (seed 1), because real validation does not exist before labeling.
2. **LoRA rank** 8 vs 32: higher selection score = mean of (mean EM on real validation,
   mean EM on synthetic validation), averaged over seeds. Ties (< 1 point) go to the smaller rank.
   Each validation run saves its adapter; the test set is evaluated with exactly these saved
   adapters (`--load-adapter`), not by retraining. Test runs need `--final`, refuse to overwrite
   existing test predictions and check `data/test/SHA256SUMS`.

## Metrics

- **Main:** exact match per field after normalization (`src/complaints/schema.py`), averaged over
  the four fields. Invalid JSON scores 0 on all four fields.
- **CI for the main comparison:** for each test complaint, average its score over the 3 seeds of
  each setup; paired bootstrap (10,000 resamples), 95% percentile interval of `LoRA - few-shot`.
  The resampling unit is the group (complaints by the same author or near-duplicates), so
  complaints that are not independent are drawn together. Also reported: mean and standard
  deviation over seeds.
- **Decoding:** greedy (no sampling, repetition penalty 1.0, thinking mode off), at most 200 new
  tokens, the same for all setups.
- **Inference precision:** fp16 weights and activations for all setups. LoRA is merged into the
  fp16 base. QLoRA cannot be merged into 4-bit weights and is served unmerged (NF4 base, fp16
  adapters); an unmerged-LoRA latency row (`--no-merge`) separates "unmerged adapters" from
  "4-bit de-quantization".
- **Table for all three setups:** per-field accuracy, valid-JSON rate, hallucination rate, peak GPU
  memory (training and inference, `torch.cuda.max_memory_allocated`), latency per request
  (batch size 1, mean of 30 requests after warm-up, GPU synchronized), training time.
  Hardware: one NVIDIA T4 (Kaggle).
- **Error analysis:** every metric split by language (kk / ru / mixed), plus an error gallery.

## Hallucination rubric

The reply part of an answer is **hallucinated** if at least one holds:

- **H-fact:** it states a concrete detail that is not in the complaint: an order or tracking
  number, an amount of money, a date, time or deadline, a person's name, or a product the
  customer did not mention.
- **H-problem:** it addresses a different problem or product than the complaint (apologises for
  damage when the complaint is about a delay).
- **H-done:** it claims an action is already done that support cannot know from the complaint
  ("we have refunded your money", "the courier has been fired"). Promising to pass the request on
  or to check is fine.

Not hallucinated: a generic apology, "we passed your request to the team", asking for details.
An empty reply is counted as "no reply", not as hallucinated.

Measurement: an LLM judge (prompt in `scripts/judge_hallucinations.py`) applies this rubric to every
non-empty test answer. Answers of all setups and seeds are pooled and shuffled, so the judge does not
know which setup wrote an answer. Empty replies are counted in code. I check a random sample of 60
answers (20 per setup) by hand and report the agreement between the judge and me, per setup.

## Decision log

- **2026-12-19, base model (pilot, rule 1 above):** few-shot, seed 1, all 84 rows of synthetic
  validation, T4. Mean exact match: Qwen2.5-1.5B-Instruct **58.9**, Qwen3.5-0.8B 56.0,
  LFM2.5-1.2B-Instruct 43.2 (valid JSON 100 / 100 / 97.6). Chosen: **Qwen/Qwen2.5-1.5B-Instruct**.
  Noted, not used for the choice: Qwen3.5-0.8B was better on Kazakh rows (51.7 vs 45.0) and
  trains about 15x slower on a T4 (no fast kernel for its linear-attention layers).
  Log: `experiments/logs/pilot_base_model_*`.
- **2026-12-19, QLoRA memory:** the GPU smoke run showed QLoRA training with more memory than LoRA
  (9.3 vs 8.4 GB, Qwen2.5-1.5B). Cause: `prepare_model_for_kbit_training` upcasts embeddings and
  lm_head to fp32. Removed; after the fix QLoRA trains at 6.5 GB vs 8.4 GB for LoRA.
- **2026-12-19, problem_type schema change (before any real complaint was labeled):** `wrong_item`
  renamed to `wrong_or_incomplete`, `poor_quality` added; priority
  `damaged > wrong_or_incomplete > late > poor_quality`. Reason: the first Kazakh Kaspi reviews
  showed that many negative reviews are about quality, which the 3-class schema excluded. Effect on
  the task: the input is widened from "damaged, wrong or late goods" to also include poor-quality
  goods; this is stated in the report. The synthetic rows generated before the change (723 kept after
  filtering at the time) keep their labels (wrong_item normalized to wrong_or_incomplete); later
  batches oversample poor_quality. A delivery request is never paired with damaged or poor_quality
  (the item arrived, so by the request-first rule the text would be labeled late, not as the spec
  says); the 51 earlier rows with such a pair (mostly damaged + delivery) are dropped when the
  splits are built. Normalization maps
  "broken" to damaged; "defective" is deliberately not mapped (it could mean damaged or
  poor_quality), so a model answering "defective" scores 0 on problem_type in every setup. The
  base-model pilot above used the 3-class schema; it is re-run on the new synthetic validation and
  both results are kept.
- **2026-12-20, real data: labeling and freeze (before any training on the final data):** the real
  complaints were labeled by hand in `tools/label_app.py` following `docs/LABELING_RULES.md`. I
  labeled all of them myself: the Kazakh Kaspi product reviews (221, profile name `colleague` in the
  data) and the App Store reviews (229 labeled, many out of scope, profile name `helper`). Each item
  was labeled once, so no inter-annotator agreement is reported (a limitation); the blind review mode
  (`--review`) was built but not used because of the deadline. Frozen with
  `scripts/build_real_splits.py`: **test 308**, **val_real 53**, split by group (255 groups)
  stratified by language; SHA256 in `data/test/SHA256SUMS`. Test languages: kk 171, ru 120, mixed 17
  (the mixed estimate has a wide interval). Language is confounded with source and problem type
  (Kazakh rows are mostly Kaspi reviews about quality and wrong items; Russian rows are mostly App
  Store reviews about late delivery), so the error analysis is also split by language x
  problem_type. This public repository was created on 2026-12-20 for submission; the test file is
  unchanged since the freeze: its SHA256 is in `data/test/SHA256SUMS` and the same hash is recorded
  in all 10 test runs of `experiments/runs.csv`.
- **2026-12-20, synthetic data completed by another model:** the Gemini quota stayed exhausted, so
  the remaining batches are written by `claude-sonnet-5-5-medium` through the same generator and
  filters (recorded per row in `generator`), oversampling poor_quality (0.5), which the earlier
  batches lacked. The synthetic splits are rebuilt after the freeze, and any synthetic row that is
  a near-copy (Jaccard >= 0.6) of a real test or val_real complaint is dropped.
- **2026-12-20, LoRA rank chosen on validation: r = 32.** Selection score (rule above) r32 83.22 ±
  0.24 vs r8 82.16 ± 0.30 (3 seeds each): a difference of 1.06 points, just above the 1-point tie
  threshold, so the pre-registered rule picks r32. On real validation alone the two ranks are equal
  (72.96 vs 72.95); the whole difference comes from synthetic validation. QLoRA goes to the test at
  r32, as pre-registered. The test runs load the validation-trained adapters attached on Kaggle
  from the validation kernel's output (`KERNEL_SOURCES`, `scripts/kaggle/attach_adapters.py`): the
  plan pins the training commit (`b7f7511`) and the sha256 of every adapter file is recorded in
  `experiments/attached_adapters_<lane>.json`.
- **2026-12-20, test results and the hallucination judge.** The test set was evaluated once (lanes
  ta and tb; logs `experiments/kaggle_log_ta.txt`, `_tb.txt`). The judge (`gemini-4-hydrogen-high`
  through the Antigravity CLI) was run on the 9 main test runs with 4 concurrent calls; batches stay
  pooled and shuffled across setups. One few-shot reply consisted only of a code fence ("```"): the
  judge answered "empty" for it, which the script did not accept. Rule added: a reply with no letter
  or digit counts as empty, decided in code like a truly empty reply (1 of 2,772 replies). The human
  audit sample (60 = 3 x 20, seed 5113, `tools/make_hallucination_audit.py`) was drawn after this
  rule and before I looked at any verdict.
