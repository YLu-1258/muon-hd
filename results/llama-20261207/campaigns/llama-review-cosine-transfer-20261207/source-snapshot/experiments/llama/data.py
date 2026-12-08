"""Task formatting and disjoint training and development splits."""
import random
import fcntl
import hashlib
import json
import os
from pathlib import Path

import torch

DATASETS = {
    "gsm8k": "openai/gsm8k", "math": "EleutherAI/hendrycks_math", "mmlu": "cais/mmlu",
    "race": "ehovy/race", "aime24": "HuggingFaceH4/aime_2024", "aime25": "opencompass/AIME2025",
}
REVISIONS = {
    "gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "math": "21a5633873b6a120296cce3e2df9d5550074f4a3",
    "mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
    "race": "2fec9fd81f1dc971569a9b729c43f2f0e6436637",
    "aime24": "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
    "aime25": "a6ad95f611d72cf628a80b58bd0432ef6638f958",
}
TRAIN_TASKS = ("gsm8k", "math", "mmlu", "race")
MATH_SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus")
CHOICES = "ABCD"


def load_rows(task, split, revision=None):
    from datasets import concatenate_datasets, load_dataset

    dataset = DATASETS[task]
    revision = revision or REVISIONS[task]
    if task == "math":
        return concatenate_datasets([
            load_dataset(dataset, subject, split=split, revision=revision) for subject in MATH_SUBJECTS
        ])
    if task == "aime25":
        return concatenate_datasets([
            load_dataset(dataset, config, split=split, revision=revision)
            for config in ("AIME2025-I", "AIME2025-II")
        ])
    config = {"gsm8k": "main", "mmlu": "all", "race": "all"}.get(task)
    return load_dataset(dataset, config, split=split, revision=revision)


def prompt_and_answer(task, row):
    if task == "gsm8k":
        return f"{row['question']}\nShow your work and put the final number after ####.", row["answer"]
    if task in ("mmlu", "race"):
        options = row["choices"] if task == "mmlu" else row["options"]
        choices = "\n".join(f"{letter}. {option}" for letter, option in zip(CHOICES, options, strict=True))
        passage = f"Passage:\n{row['article']}\n\n" if task == "race" else ""
        answer = CHOICES[row["answer"]] if task == "mmlu" else row["answer"]
        return f"{passage}{row['question']}\n{choices}\nReply with only A, B, C, or D.", answer
    problem = row.get("problem") or row.get("question") or row.get("Problem")
    answer = row["solution"] if task == "math" else next(row[k] for k in ("answer", "Answer") if k in row)
    return f"{problem}\nShow your work and put the final answer in \\boxed{{}}.", str(answer)


def split_indices(length, val_size, seed):
    if val_size < 1 or val_size >= length:
        raise ValueError('Require nonempty train/selection splits')
    indices = list(range(length))
    random.Random(seed).shuffle(indices)
    return dict(validation=indices[:val_size], train=indices[val_size:])


def plain_prompt(question):
    return f"Question: {question}\nAnswer: "


def example_text(tokenizer, task, row, prompt_format="auto"):
    # Preserve the archived base-Llama GSM8K prompt, including for local weights.
    if task == "gsm8k" and (prompt_format == "plain" or not tokenizer.chat_template):
        return row["question"], row["answer"]
    return prompt_and_answer(task, row)


def encode_example(tokenizer, question, answer, max_length, drop_long=False):
    prefix = tokenizer.encode(plain_prompt(question), add_special_tokens=False)
    response = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    if drop_long and len(prefix) + len(response) > max_length:
        return None
    ids = (prefix + response)[:max_length]
    labels = ([-100]*len(prefix) + ids[len(prefix):])[:len(ids)]
    return dict(input_ids=ids, labels=labels)


def encode_chat(tokenizer, task, row, max_length):
    question, answer = prompt_and_answer(task, row)
    messages = [{"role": "user", "content": question}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    full = tokenizer.apply_chat_template([*messages, {"role": "assistant", "content": answer}],
                                        tokenize=True, return_dict=False)
    if full[:len(prefix)] != prefix:
        raise ValueError("The chat template's generation prompt is not a prefix of the training example")
    # An incomplete answer would supervise a truncated rationale or omit its answer.
    if len(full) > max_length:
        return None
    return dict(input_ids=full, labels=[-100] * len(prefix) + full[len(prefix):])


def prepare(args, tokenizer=None):
    cache = os.environ.get("MUON_DATA_CACHE")
    if not cache or args.smoke:
        return _prepare(args, tokenizer)
    settings = {key: getattr(args, key) for key in (
        "model", "model_revision", "task", "dataset_revision", "prompt_format",
        "train_size", "val_size", "max_length", "split_seed")}
    settings["code"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    settings["tokenizer"] = tokenizer.init_kwargs
    key = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()
    root = Path(cache)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{key}.pt"
    with (root / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            return torch.load(path, weights_only=True)
        result = _prepare(args, tokenizer)
        tmp = path.with_suffix(".tmp")
        torch.save(result, tmp)
        tmp.replace(path)
        return result


def _prepare(args, tokenizer=None):
    chat = not args.smoke and args.prompt_format == "auto" and bool(tokenizer.chat_template)
    if args.smoke:
        generator = torch.Generator().manual_seed(args.seed+100)
        raw = []
        for _ in range(48):
            ids = torch.randint(1, 32, (12,), generator=generator).tolist()
            raw.append(dict(input_ids=ids, labels=[-100]*4+ids[4:]))
        splits = split_indices(len(raw), 8, args.split_seed)
        sources = {split: "synthetic" for split in splits}
        datasets = {split: raw for split in splits}
    else:
        task = args.task
        train_split = "auxiliary_train" if task == "mmlu" else "train"
        train = load_rows(task, train_split, args.dataset_revision)
        if task in ("gsm8k", "math"):
            splits = split_indices(len(train), args.val_size, args.split_seed)
            sources = dict(train=train_split, validation=train_split)
            datasets = dict(train=train, validation=train)
        else:
            validation = load_rows(task, "validation", args.dataset_revision)
            rng = random.Random(args.split_seed)
            splits = dict(train=rng.sample(range(len(train)), len(train)),
                          validation=rng.sample(range(len(validation)), min(args.val_size, len(validation))))
            sources = dict(train=train_split, validation="validation")
            datasets = dict(train=train, validation=validation)
    splits["train"] = splits["train"][:args.train_size]
    result, dropped = {}, {}
    for split, indices in splits.items():
        kept, encoded = [], []
        for i in indices:
            row = datasets[split][i]
            if args.smoke:
                example = row
            elif chat:
                example = encode_chat(tokenizer, args.task, row, args.max_length)
            elif args.task == "gsm8k":
                example = encode_example(tokenizer, row["question"], row["answer"], args.max_length)
            else:
                example = encode_example(tokenizer, *prompt_and_answer(args.task, row), args.max_length,
                                         drop_long=True)
            if example and any(label != -100 for label in example["labels"][1:]):
                kept.append(i)
                encoded.append(example)
        dropped[split] = len(indices) - len(kept)
        splits[split], result[split] = kept, encoded
        if not encoded:
            raise ValueError(f'No response tokens remain in {split} after truncation')
    dropped_key = "dropped_no_response" if args.task == "gsm8k" and not chat else "dropped_examples"
    return result, dict(indices=splits, source_splits=sources, **{dropped_key: dropped})


def collate(examples, pad_id, device):
    length = max(len(row['input_ids']) for row in examples)
    data = dict(input_ids=[], labels=[], attention_mask=[])
    for row in examples:
        n = length-len(row['input_ids'])
        data['input_ids'].append(row['input_ids']+[pad_id]*n)
        data['labels'].append(row['labels']+[-100]*n)
        data['attention_mask'].append([1]*len(row['input_ids'])+[0]*n)
    return {key: torch.tensor(value, device=device) for key, value in data.items()}


def sample(dataset, size, generator):
    return [dataset[i] for i in torch.randint(len(dataset), (size,), generator=generator).tolist()]
