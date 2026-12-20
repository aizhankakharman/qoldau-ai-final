"""One-command inference demo on a new complaint.

  python scripts/demo.py --adapter outputs/<run>/adapter "Заказ 2 апта кешігіп келді, ақшамды қайтарыңдар"
  python scripts/demo.py --fewshot "Привезли не тот размер кроссовок"

Runs on CUDA, Apple MPS or CPU. Prints the parsed JSON and the reply.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from complaints.data import read_jsonl  # noqa: E402
from complaints.prompts import build_messages, select_shots  # noqa: E402
from complaints.schema import parse_output  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", help="path or HF repo of a LoRA adapter")
    ap.add_argument("--fewshot", action="store_true", help="no adapter, 4 examples in the prompt")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device != "cpu" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    shots = select_shots(read_jsonl(ROOT / "data/synthetic/train.jsonl"), 4, args.seed) if args.fewshot else []
    prompt = tok.apply_chat_template(build_messages(args.text, shots), add_generation_prompt=True, tokenize=False)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
    raw = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    fields, reply, valid = parse_output(raw)
    print("raw output:\n" + raw + "\n")
    print("valid JSON:", valid)
    print(json.dumps(fields, ensure_ascii=False, indent=2))
    print("reply:", reply)


if __name__ == "__main__":
    main()
