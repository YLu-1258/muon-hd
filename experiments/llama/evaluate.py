"""Score zero-shot accuracy on official test questions."""
import argparse
import json
import random
import re
import time
from decimal import Decimal
from pathlib import Path

import torch

from experiments.llama import data
from experiments.llama.train import GEMMA

TASKS = (*data.TRAIN_TASKS, "aime24", "aime25")
NUMBER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"


def boxed_answer(text):
    for match in reversed(list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))):
        depth = 1
        for index in range(match.end(), len(text)):
            if text[index] in "{}" and text[index - 1] != "\\":
                depth += 1 if text[index] == "{" else -1
                if depth == 0:
                    return text[match.end():index]
    return None


def numeric_answer(text):
    # Accept an explicit final-answer line, a box, or a standalone number.
    for pattern in (rf"####\s*({NUMBER})\s*\.?\s*$",
                    rf"(?im)^\s*(?:the )?(?:final )?answer\s*(?:is|:)\s*\$?({NUMBER})\$?\.?\s*$"):
        matches = re.findall(pattern, text)
        if matches:
            return Decimal(matches[-1].replace(",", ""))
    candidate = (boxed_answer(text) or text.strip()).strip().strip("$").strip()
    return Decimal(candidate.replace(",", "")) if re.fullmatch(NUMBER, candidate) else None


def gsm8k_flexible_correct(completion, gold):
    actual = numeric_answer(completion)
    if actual is None:
        numbers = re.findall(NUMBER, completion)
        if numbers:
            actual = Decimal(numbers[-1].replace(",", ""))
    return actual is not None and actual == numeric_answer(gold)


def grade(task, completion, gold):
    if task == "math":
        from math_verify import parse, verify

        expected = boxed_answer(gold)
        if expected is None:
            return False, False
        expected = parse(f"${expected}$", fallback_mode="no_fallback")
        box = boxed_answer(completion)
        actual = parse(f"${box}$" if box is not None else completion, fallback_mode="no_fallback")
        return bool(actual) and verify(expected, actual), bool(actual)

    expected, actual = numeric_answer(gold), numeric_answer(completion)
    if task.startswith("aime") and actual is not None:
        if actual != actual.to_integral_value() or not 0 <= actual <= 999:
            actual = None
    return actual is not None and actual == expected, actual is not None


@torch.inference_mode()
def predict(model, tokenizer, task, examples, device, max_new_tokens, prompt_format="auto"):
    if prompt_format == "plain" or not tokenizer.chat_template:
        prompts = [data.plain_prompt(question) for question, _ in examples]
        batch = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(device)
    else:
        prompts = [[{"role": "user", "content": question}] for question, _ in examples]
        batch = tokenizer.apply_chat_template(prompts, tokenize=True, add_generation_prompt=True,
                                              padding=True, return_dict=True, return_tensors="pt").to(device)
    if task in ("mmlu", "race"):
        label_ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in data.CHOICES]
        if any(len(ids) != 1 for ids in label_ids):
            raise ValueError("Choice letters must be single tokens")
        scores = model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1, [ids[0] for ids in label_ids]]
        return [data.CHOICES[i] for i in scores.argmax(dim=-1).tolist()]
    tokens = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                            pad_token_id=tokenizer.pad_token_id, temperature=None, top_p=None, top_k=None)
    return tokenizer.batch_decode(tokens[:, batch.input_ids.shape[1]:], skip_special_tokens=True)


def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = json.loads((args.checkpoint / "config.json").read_text()) if args.checkpoint else {}
    model_id = config.get("model", args.model)
    revision = config.get("model_revision", args.model_revision or GEMMA.get(model_id, "main"))
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype,
                                                attn_implementation="sdpa")
    best = None
    if args.checkpoint:
        best = json.loads((args.checkpoint / "best.json").read_text())
        state = torch.load(args.checkpoint / "best.pt", weights_only=True, map_location="cpu", mmap=True)
        model.load_state_dict(state)
        del state
    model.to(args.device).eval()

    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(model=model_id, model_revision=revision, dtype=str(dtype), seed=args.seed,
                    limit_per_non_aime_task=args.limit, batch_size=args.batch_size,
                    prompt_format=args.prompt_format,
                    max_new_tokens=args.max_new_tokens, checkpoint=str(args.checkpoint) if best else None,
                    best_checkpoint=best, tasks={})
    shard_count = getattr(args, "num_shards", 1)
    shard_index = getattr(args, "shard_index", 0)
    if shard_count > 1:
        manifest.update(num_shards=shard_count, shard_index=shard_index)
    for task in args.tasks:
        start = time.monotonic()
        split = "train" if task == "aime24" else "test"
        rows = data.load_rows(task, split)
        indices = list(range(len(rows)))
        if args.limit and not task.startswith("aime") and args.limit < len(rows):
            indices = sorted(random.Random(args.seed).sample(indices, args.limit))
        indices = indices[shard_index::shard_count]
        if not indices:
            raise ValueError(f"Empty evaluation shard for {task}")
        correct = parsed = flexible_correct = 0
        with (args.output / f"{task}.jsonl").open("w") as output:
            for start_index in range(0, len(indices), args.batch_size):
                batch = indices[start_index:start_index + args.batch_size]
                examples = [data.example_text(tokenizer, task, rows[i], args.prompt_format) for i in batch]
                completions = predict(model, tokenizer, task, examples, args.device, args.max_new_tokens,
                                      args.prompt_format)
                for i, (_, gold), completion in zip(batch, examples, completions, strict=True):
                    hit, valid = (completion == gold, True) if task in ("mmlu", "race") else grade(task, completion, gold)
                    correct += hit
                    parsed += valid
                    row = dict(index=i, prediction=completion, correct=hit, parsed=valid)
                    if task == "gsm8k":
                        row["flexible_correct"] = gsm8k_flexible_correct(completion, gold)
                        flexible_correct += row["flexible_correct"]
                    output.write(json.dumps(row) + "\n")
                output.flush()
                print(f"{task}: {min(start_index + len(batch), len(indices))}/{len(indices)} scored", flush=True)
        manifest["tasks"][task] = dict(correct=correct, total=len(indices), available=len(rows), parsed=parsed,
                                       accuracy=correct / len(indices), seconds=time.monotonic() - start,
                                       dataset=data.DATASETS[task], revision=data.REVISIONS[task], split=split)
        if task == "gsm8k":
            manifest["tasks"][task].update(flexible_correct=flexible_correct,
                                           flexible_accuracy=flexible_correct / len(indices))
        target = args.output / "summary.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.replace(target)
        print(f"{task}: {correct}/{len(indices)} (parsed {parsed}/{len(indices)})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="google/gemma-3-1b-it")
    parser.add_argument("--model-revision")
    parser.add_argument("--checkpoint", type=Path, help="Use the best development checkpoint in this training run")
    parser.add_argument("--prompt-format", choices=["auto", "plain"], default="auto")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--limit", type=int, help="Seeded subset size per non-AIME task")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.batch_size, args.max_new_tokens) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size, token limit and example limit must be positive")
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Tasks must be distinct")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("Require num-shards >= 1 and 0 <= shard-index < num-shards")
    run(args)


if __name__ == "__main__":
    main()
