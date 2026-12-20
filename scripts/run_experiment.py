"""One experiment run: few-shot, LoRA or QLoRA, one seed.

Validation (model, rank and hyperparameter choices):
  python scripts/run_experiment.py --setup fewshot --seed 1
  python scripts/run_experiment.py --setup lora --rank 8 --seed 1 --save-adapter
Test, once, at the end (needs --final; refuses to overwrite earlier test predictions):
  python scripts/run_experiment.py --setup lora --rank 8 --seed 1 --load-adapter outputs/<run>/adapter --splits test --final

Writes
  experiments/predictions/<split>__<run>.jsonl   one line per complaint (raw output, parsed fields, gold)
  experiments/runs.csv                          one line per (run, split), failed runs included
  outputs/<run>/adapter/                        LoRA weights (published separately, not in git)
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from complaints.data import read_jsonl, write_jsonl  # noqa: E402
from complaints.metrics import summarize  # noqa: E402
from complaints.prompts import build_messages, select_shots  # noqa: E402
from complaints.schema import format_target, parse_output  # noqa: E402

SPLIT_FILES = {
    "train": "data/synthetic/train.jsonl",
    "val_synthetic": "data/val/val_synthetic.jsonl",  # held-out synthetic batches
    "val_real": "data/val/val_real.jsonl",            # real complaints, hand-labeled, same rules as test
    "test": "data/test/test.jsonl",
}
LOG_FIELDS = [
    "timestamp_utc", "run", "status", "setup", "model", "seed", "rank", "alpha", "lr", "steps", "batch",
    "shots", "merged", "split", "n", "mean_em", "em_product", "em_problem_type", "em_customer_request",
    "em_language", "valid_json", "em_kk", "em_ru", "em_mixed", "trainable_params", "train_time_s",
    "train_peak_mb", "infer_peak_mb", "latency_ms_mean", "latency_ms_median", "final_train_loss",
    "n_truncated", "shots_ids", "adapter", "test_sha256", "device", "torch", "transformers", "git",
    "command", "error",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device_and_dtype():
    if torch.cuda.is_available():
        return "cuda", torch.float16  # T4 has no fast bf16
    if torch.backends.mps.is_available():
        return "mps", torch.float32  # local smoke tests only
    return "cpu", torch.float32


def chat_prompt(tok, text, shots=()):
    """Rendered chat prompt. enable_thinking=False keeps 'thinking' templates (Qwen3.5)
    from spending the token budget on <think>; other templates ignore it."""
    return tok.apply_chat_template(build_messages(text, shots), add_generation_prompt=True,
                                   tokenize=False, enable_thinking=False)


def load_model(args, device, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"  # decoder-only generation needs left padding
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"dtype": dtype}
    if args.setup == "qlora":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",          # NormalFloat4, the QLoRA data type
            bnb_4bit_use_double_quant=True,     # quantize the quantization constants too
            bnb_4bit_compute_dtype=torch.float16,
        )
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if args.setup != "qlora":
        model.to(device)
    return tok, model


def add_lora(model, args):
    from peft import LoraConfig, get_peft_model

    # QLoRA: get_peft_model directly on the 4-bit model, no prepare_model_for_kbit_training.
    # That helper upcasts every non-quantized weight to fp32 (embeddings and lm_head: 233M
    # parameters for Qwen2.5-1.5B), which made QLoRA train with MORE memory than LoRA in the
    # GPU smoke run (9.3 GB vs 8.4 GB). Without it both setups keep non-adapter weights in fp16
    # and train under the same autocast; the only difference left is the 4-bit base.
    config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha or 2 * args.rank,
        lora_dropout=0.05,
        target_modules="all-linear",   # every linear layer of the transformer blocks, not lm_head
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)
    # trainable LoRA weights in fp32 for stable optimizer updates; the frozen base stays fp16 / 4-bit
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model


def encode_example(tok, row, max_len):
    """Prompt tokens are masked with -100: the loss is computed only on the
    answer (JSON line + reply), not on the system prompt or the complaint."""
    prompt_ids = tok(chat_prompt(tok, row["text"]), add_special_tokens=False)["input_ids"]
    target_ids = tok(format_target(row["label"], row["reply"]), add_special_tokens=False)["input_ids"]
    target_ids = target_ids + [tok.eos_token_id]
    ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    return ids[:max_len], labels[:max_len], len(ids) > max_len


def train(model, tok, examples, args, device):
    """Plain PyTorch training loop. Loss = cross-entropy of the next token,
    averaged over answer tokens only."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    warmup = max(1, int(0.05 * args.steps))

    def lr_at(step):  # linear warm-up, then linear decay to 0
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (args.steps - step) / (args.steps - warmup))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train()
    model.config.use_cache = False
    rng = random.Random(args.seed)
    order, losses = [], []
    pad = tok.pad_token_id
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            if len(order) < args.batch_size:  # new shuffled pass over the data
                order += rng.sample(range(len(examples)), len(examples))
            batch = [examples[i] for i in order[:args.batch_size]]
            del order[:args.batch_size]
            width = max(len(ids) for ids, _ in batch)
            input_ids = torch.tensor([ids + [pad] * (width - len(ids)) for ids, _ in batch], device=device)
            labels = torch.tensor([lab + [-100] * (width - len(lab)) for _, lab in batch], device=device)
            attn = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in batch], device=device)
            # Logits are computed only from the position before the earliest answer token onwards:
            # the prompt is masked anyway, and full-vocabulary logits over the long prompt
            # (152k-248k tokens of vocabulary) do not fit a T4 in fp32.
            first_answer = min(next(i for i, t in enumerate(lab) if t != -100) for _, lab in batch)
            keep = width - (first_answer - 1)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attn, logits_to_keep=keep).logits
            # logits[:, j] is sequence position width-keep+j and predicts the next token
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                                   labels[:, width - keep + 1:].reshape(-1), ignore_index=-100)
            scaler.scale(loss / args.grad_accum).backward()
            step_loss += loss.item() / args.grad_accum
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(step_loss)
        if step % 25 == 0 or step == args.steps - 1:
            print(f"step {step:4d}/{args.steps} loss {step_loss:.4f} lr {sched.get_last_lr()[0]:.2e}", flush=True)
    opt.zero_grad(set_to_none=True)  # free gradients before inference is measured
    return losses


def prepare_for_inference(model, args, device, dtype):
    """Same numeric path for every setup at inference: fp16 weights and activations.
    LoRA is merged into the fp16 base (the deployed form). QLoRA cannot be merged
    into 4-bit weights, so it is served unmerged: base in NF4, adapters in fp16."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad = None
    if device == "cuda":
        for p in model.parameters():
            if p.dtype == torch.float32:  # LoRA weights; norms / embeddings upcast by prepare_model_for_kbit_training
                p.data = p.data.to(dtype)
    if args.setup == "lora" and not args.no_merge:
        model = model.merge_and_unload()
    model.config.use_cache = True
    return model


@torch.no_grad()
def generate(model, tok, prompts, args, device, batch_size):
    outputs = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        # pure greedy decoding: no sampling, no repetition penalty from the model's generation_config
        out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                             repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id)
        for row in out[:, enc["input_ids"].shape[1]:]:
            outputs.append(tok.decode(row, skip_special_tokens=True))
    return outputs


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def measure_latency(model, tok, prompts, args, device):
    """Latency per request = wall time of one complaint at batch size 1 (as a
    support bot would serve it). Peak memory is measured in the same loop."""
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    generate(model, tok, prompts[:2], args, device, 1)  # warm-up, not timed
    times = []
    for p in prompts[:args.latency_n]:
        sync(device)
        t0 = time.perf_counter()
        generate(model, tok, [p], args, device, 1)
        sync(device)
        times.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else float("nan")
    return 1000 * float(np.mean(times)), 1000 * float(np.median(times)), peak


def git_commit():
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def test_sha256():
    """The test file must be byte-identical to the frozen, committed one."""
    digest = hashlib.sha256((ROOT / SPLIT_FILES["test"]).read_bytes()).hexdigest()
    frozen = (ROOT / "data/test/SHA256SUMS").read_text().split()[0]
    if digest != frozen:
        raise RuntimeError(f"data/test/test.jsonl changed after freezing ({digest} != {frozen})")
    return digest


def check_adapter(args, run_name):
    """The adapter must be exactly the one trained by the validation run of this setup/rank/seed:
    directory name, adapter_config.json and the run_meta.json written when it was saved."""
    adapter = Path(args.load_adapter)
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    meta_path = adapter / "run_meta.json"
    if not meta_path.exists():
        raise RuntimeError(f"{meta_path} missing: cannot tell how this adapter was trained")
    meta = json.loads(meta_path.read_text())
    expected = run_name.removesuffix("_nomerge")
    problems = []
    if adapter.parent.name != expected or meta["run"] != expected:
        problems.append(f"trained as {meta['run']}, this run is {expected}")
    if cfg["r"] != args.rank or cfg["lora_alpha"] != (args.alpha or 2 * args.rank):
        problems.append(f"r={cfg['r']} alpha={cfg['lora_alpha']}")
    if cfg["base_model_name_or_path"] != args.model or meta["model"] != args.model:
        problems.append(f"base model {cfg['base_model_name_or_path']}")
    if meta.get("limit"):
        problems.append("trained with --limit (a smoke run)")
    if problems:
        raise RuntimeError(f"adapter {adapter} does not match: " + "; ".join(problems))
    return meta


def check_log_header():
    path = ROOT / "experiments/runs.csv"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        if header != LOG_FIELDS:
            sys.exit("experiments/runs.csv has a different header: move it aside, do not mix formats")


def log_run(row):
    path = ROOT / "experiments/runs.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", choices=["fewshot", "lora", "qlora"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--splits", nargs="+", default=["val_real", "val_synthetic"])
    ap.add_argument("--final", action="store_true", help="required to evaluate on the test split (done once)")
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=0, help="0 = 2 * rank")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)  # effective batch 8
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--gen-batch-size", type=int, default=16)
    ap.add_argument("--latency-n", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only the first N rows of each split")
    ap.add_argument("--name", default="", help="run name suffix, e.g. 'highlr'")
    ap.add_argument("--save-adapter", action="store_true")
    ap.add_argument("--load-adapter", default="", help="evaluate a saved adapter instead of training")
    ap.add_argument("--no-merge", action="store_true", help="serve LoRA unmerged (latency control)")
    args = ap.parse_args()

    if "test" in args.splits and not args.final:
        sys.exit("the test split is evaluated once, at the end: add --final")
    if "test" in args.splits and args.limit:
        sys.exit("--limit cannot be used on the test split")
    if "test" in args.splits and args.name:
        sys.exit("--name is for validation variants; test runs use the main run names")
    if args.load_adapter and args.setup == "fewshot":
        sys.exit("--load-adapter needs --setup lora or qlora")
    if args.no_merge and args.setup != "lora":
        sys.exit("--no-merge only applies to LoRA (QLoRA is always unmerged)")
    if "nomerge" in args.name.split("_") and not args.no_merge:
        sys.exit("'nomerge' in --name is reserved for --no-merge runs")
    check_log_header()  # before any work: a format clash must not surface after test predictions exist
    if "test" in args.splits and args.setup != "fewshot" and not args.load_adapter:
        sys.exit("test runs of lora/qlora use the adapter chosen on validation: give --load-adapter")
    if args.no_merge:
        args.name = (args.name + "_" if args.name else "") + "nomerge"
    set_seed(args.seed)
    device, dtype = device_and_dtype()
    model_tag = args.model.split("/")[-1]
    run_name = f"{args.setup}" + (f"_r{args.rank}" if args.setup != "fewshot" else f"_k{args.shots}")
    run_name += f"_{model_tag}_s{args.seed}" + (f"_{args.name}" if args.name else "")
    if "test" in args.splits and (ROOT / f"experiments/predictions/test__{run_name}.jsonl").exists():
        sys.exit(f"test predictions for {run_name} already exist; the test set is evaluated once")
    import transformers
    trained = args.setup != "fewshot"
    base = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run": run_name,
        "setup": args.setup, "model": args.model, "seed": args.seed,
        "rank": args.rank if trained else 0, "alpha": (args.alpha or 2 * args.rank) if trained else 0,
        "lr": args.lr if trained else 0, "steps": args.steps if trained else 0,
        "batch": args.batch_size * args.grad_accum if trained else 0,
        "shots": args.shots if not trained else 0,
        "merged": args.setup == "lora" and not args.no_merge, "adapter": args.load_adapter,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else f"{device}:{platform.machine()}",
        "torch": torch.__version__, "transformers": transformers.__version__, "git": git_commit(),
        "command": "python " + " ".join(sys.argv),
    }
    try:
        sha = test_sha256() if "test" in args.splits else ""
        train_rows = read_jsonl(ROOT / SPLIT_FILES["train"])
        if args.load_adapter:
            adapter_meta = check_adapter(args, run_name)
            for k in ("lr", "steps", "batch", "alpha"):
                base[k] = adapter_meta[k]
        tok, model = load_model(args, device, dtype)
        stats = {"trainable_params": 0, "train_time_s": 0.0, "train_peak_mb": float("nan"),
                 "final_train_loss": float("nan"), "n_truncated": 0}
        shots = []
        if args.setup == "fewshot":
            shots = select_shots(train_rows, args.shots, args.seed)
        elif args.load_adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, args.load_adapter)
            for k in ("trainable_params", "train_time_s", "train_peak_mb", "final_train_loss", "n_truncated"):
                stats[k] = adapter_meta[k]
        else:
            model = add_lora(model, args)
            stats["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
            encoded = [encode_example(tok, r, args.max_len) for r in train_rows]  # not timed
            stats["n_truncated"] = sum(t for _, _, t in encoded)
            examples = [(ids, lab) for ids, lab, _ in encoded]
            if device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            sync(device)
            t0 = time.perf_counter()
            losses = train(model, tok, examples, args, device)
            sync(device)
            stats["train_time_s"] = time.perf_counter() - t0
            if device == "cuda":
                stats["train_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
            stats["final_train_loss"] = float(np.mean(losses[-20:]))
            if args.save_adapter:
                adapter_dir = ROOT / "outputs" / run_name / "adapter"
                model.save_pretrained(adapter_dir)
                # what trained this adapter; a test run reads its settings and cost from here
                meta = {k: base[k] for k in ("run", "setup", "model", "seed", "rank", "alpha", "lr", "steps", "batch",
                                             "git", "timestamp_utc", "command")}
                meta.update({"max_len": args.max_len, "limit": args.limit, **stats,
                             "train_time_s": round(stats["train_time_s"], 1),
                             "train_peak_mb": round(stats["train_peak_mb"], 1)})
                (adapter_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
        if trained:
            model = prepare_for_inference(model, args, device, dtype)

        for split in args.splits:
            rows = read_jsonl(ROOT / SPLIT_FILES[split])
            if args.limit:
                rows = rows[:args.limit]
            prompts = [chat_prompt(tok, r["text"], shots) for r in rows]
            raw = generate(model, tok, prompts, args, device, args.gen_batch_size)
            preds = []
            for r, out in zip(rows, raw):
                fields, reply, valid = parse_output(out)
                preds.append({"id": r["id"], "group": r.get("group", r["id"]), "language": r["label"]["language"], "gold": r["label"],
                              "raw": out, "fields": fields, "reply": reply, "valid_json": valid})
            lat_mean, lat_median, infer_peak = measure_latency(model, tok, prompts, args, device)
            # predictions are written only after the run has fully succeeded (test runs cannot be redone)
            write_jsonl(ROOT / f"experiments/predictions/{split}__{run_name}.jsonl", preds)
            m = summarize(preds)
            log_run({**base, **stats, "status": "ok", "split": split, "n": m["all"]["n"],
                     "mean_em": round(m["all"]["mean_em"], 4),
                     **{f"em_{k}": round(m["all"][k], 4)
                        for k in ["product", "problem_type", "customer_request", "language"]},
                     "valid_json": round(m["all"]["valid_json"], 4),
                     **{f"em_{lang}": round(m[lang].get("mean_em", float("nan")), 4) for lang in ["kk", "ru", "mixed"]},
                     "train_time_s": round(stats["train_time_s"], 1),
                     "train_peak_mb": round(stats["train_peak_mb"], 1), "infer_peak_mb": round(infer_peak, 1),
                     "latency_ms_mean": round(lat_mean, 1), "latency_ms_median": round(lat_median, 1),
                     "final_train_loss": round(stats["final_train_loss"], 4),
                     "trainable_params": int(stats["trainable_params"]), "n_truncated": int(stats["n_truncated"]),
                     "shots_ids": " ".join(s["id"] for s in shots), "test_sha256": sha if split == "test" else ""})
            print(json.dumps({"split": split, **{k: round(v, 4) for k, v in m["all"].items() if k != "n"}}))
    except Exception as e:
        traceback.print_exc()
        log_run({**base, "status": "failed", "split": ",".join(args.splits), "error": f"{type(e).__name__}: {e}"[:300]})
        raise


if __name__ == "__main__":
    main()
