"""Read-only CPU audit of Llama prediction archives. Run from the repository root."""
import argparse
import csv
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random
import re
from fractions import Fraction
import logging
import os

from experiments.llama import data, evaluate as ev

REPORT = Path("reports/accuracy-audit")
SEARCH = Path("runs/llama-four-task-search-20261209")
SUBMIT = Path("runs/llama-submission-20261212")
GOLD = {}


def read(path):
    return json.loads(path.read_text())


def files():
    for root in [*sorted(Path("runs").glob("llama*")), Path("results")]:
        for p in sorted(root.rglob("*.jsonl")):
            if p.stem in ev.TASKS:
                yield p


def write_csv(path, rows, fields=None):
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_gold(task):
    ds = data.load_rows(task, "train" if task == "aime24" else "test")
    if task == "mmlu":
        return ["ABCD"[x] for x in ds["answer"]]
    if task == "race":
        return list(ds["answer"])
    return [data.prompt_and_answer(task, row)[1] for row in ds]


def norm(s):
    s = re.sub(r"\\(?:left|right|,|!|;|:|quad|qquad| )|\s", "", s.strip())
    return s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")


def rational(s):
    # Only rewrite a full fraction. A mixed number like 12\frac35 must never become 123/5.
    if re.search(r"\d\s+\d", s):
        return None
    s = norm(s)
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(\d+)\}", s)
    if m:
        s = m[1] + m[2] + "/" + m[3]
    if re.fullmatch(r"[+-]?(?:\d+/\d+|\d+(?:\.\d*)?|\.\d+)", s):
        try:
            return Fraction(s)
        except (ValueError, ZeroDivisionError):
            pass
    return None


def terminal_rhs(text):
    # Diagnostic only. A terminal equation can still be an intermediate calculation.
    t = text.strip()
    end = re.search(r"\\end\{(?:align\*?|equation\*?|aligned|eqnarray\*?)\}[.,]?$", t)
    if end:
        last = t[:end.start()].split(r"\\")[-1]
        if "=" in last:
            return last.rsplit("=", 1)[-1].strip(" &.,\n")
    return None


@lru_cache(maxsize=30000)
def parsed(s, latex_only=False):
    from math_verify import parse, LatexExtractionConfig
    opts = dict(extraction_config=[LatexExtractionConfig()]) if latex_only else {}
    return parse(s, fallback_mode="no_fallback", **opts)


def math_check(pair):
    from math_verify import verify
    i, text = pair
    ref = ev.boxed_answer(GOLD["math"][i])
    box = ev.boxed_answer(text)
    gold = parsed(f"${ref}$")
    pred = parsed(f"${box}$" if box is not None else text)
    replay = bool(pred) and verify(gold, pred)
    flags = []
    if not gold:
        flags.append("gold_unparsed")
    if box is not None:
        cand = box
        if replay:
            flags.append("accepted_box")
    else:
        cand = terminal_rhs(text)
        if replay:
            flags.append("accepted_unboxed")
            if re.search(r"(?:\\\\|&|[+\-=*^/]|\\\w*|\{)$", text.strip()):
                flags.append("unfinished_ending")
    # Restrict parser inputs to math spans, without the separate plain-number fallback.
    # Keep this diagnostic separate from the archived grading rule.
    strict = False
    if cand:
        a, b = rational(ref), rational(cand)
        if norm(ref) == norm(cand):
            strict = True
        elif a is not None and b is not None:
            strict = a == b
        else:
            g, p = parsed(f"${ref}$", True), parsed(f"${cand}$", True)
            strict = bool(g and p and verify(g, p))
        if strict and not replay:
            flags.append("possible_miss_box" if box is not None else "possible_miss_rhs")
        if replay and not strict and box is not None:
            flags.append("box_parse_disagreement")
    return bool(replay), bool(pred), bool(strict), flags


def key(i, text):
    return f"{i}-" + hashlib.sha256(text.encode()).hexdigest()


def replay_math(cache, workers):
    logging.disable(logging.WARNING)
    GOLD["math"] = load_gold("math")
    seen = set()
    if cache.exists():
        for line in cache.open():
            seen.add(json.loads(line)[0])
    def work():
        for path in files():
            if path.stem != "math":
                continue
            for line in path.open():
                if not line.endswith("\n"):
                    continue
                row = json.loads(line)
                i, text = row["index"], row["prediction"]
                k = key(i, text)
                if k not in seen:
                    seen.add(k)
                    yield i, text
    with mp.get_context("fork").Pool(workers) as pool, cache.open("a") as fp:
        for n, result in enumerate(pool.imap(score_pair, work(), chunksize=32), 1):
            fp.write(json.dumps(result) + "\n")
            if n % 5000 == 0:
                fp.flush()
                print(n, "distinct MATH responses replayed", flush=True)
    print("MATH replay complete", len(seen), flush=True)


def score_pair(pair):
    return key(*pair), math_check(pair)


def numeric_check(task, text, gold):
    hit, valid = ev.grade(task, text, gold)
    flags = []
    cleaned = re.sub(r"\^\{?\\circ\}?$", "", gold) if task.startswith("aime") else gold
    expected = ev.numeric_answer(cleaned)
    if expected is None:
        raise ValueError(f"Missing numeric key for {task}")
    if cleaned != gold:
        flags.append("gold_degree")
    if task == "gsm8k" and not hit and ev.gsm8k_flexible_correct(text, gold):
        flags.append("last_number_only")
    # Check additional explicit numeric forms. Never compare an arbitrary number in a rationale.
    value = ev.numeric_answer(text)
    if value is None:
        a = ev.boxed_answer(text)
        if not a:
            m = re.search(r"(?i)(?:####|\b(?:final )?answer\s*(?:is|:))\s*([^\n]{1,60})\s*\Z", text)
            a = m[1] if m else text.strip() if len(text.strip()) < 60 else ""
        a = re.sub(r"\^\{?\\circ\}?$|\\?%$|°$", "", a.strip().strip(".$").lstrip(r"\$"))
        value = rational(a)
    alt = value is not None and value == expected
    if alt and not hit:
        flags.append("possible_numeric_miss")
    return hit, valid, alt, flags


def unboxed_review(text, ref):
    """Identify possible extraction misses for review only. Never use gold to choose an answer."""
    if not ref or len(ref) > 90:
        return []
    flags = []
    if text.rstrip().endswith(r"\boxed{" + ref):
        flags.append("incomplete_box")
    if len(ref) >= 2 and "$" + ref + "$" in text[-120:]:
        flags.append("reference_in_tail")
    if re.search(r"(?im)^\s*(?:the )?(?:final )?answer\s*(?:is|:)\s*\$?"+re.escape(ref)+r"\$?\.?\s*$", text):
        flags.append("explicit_answer_match")
    return flags


def expected_indices(man, n, task):
    idx = list(range(n))
    k = man.get("limit_per_non_aime_task")
    if k and k < n and not task.startswith("aime"):
        idx = sorted(random.Random(man["seed"]).sample(idx, k))
    return idx[man.get("shard_index", 0)::man.get("num_shards", 1)]


def audit(cache):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(Path(os.environ.get("MUON_MODEL", "Llama-3.2-checkpoints/Llama-3.2-1B")).expanduser() / "tokenizer.json"))
    results, review, duplicates, pending = [], [], [], []
    known = {}
    if not __debug__:
        raise RuntimeError("Run without -O, the coverage checks require assertions")
    cache_data = dict(json.loads(line) for line in cache.open())
    for t in ev.TASKS:
        if t not in GOLD:
            GOLD[t] = load_gold(t)
    shards = defaultdict(list)
    for path in files():
        task = path.stem
        meta = path.with_name("summary.json")
        man = read(meta) if meta.exists() else {}
        s = man.get("tasks", {}).get(task)
        if not s:
            pending.append(str(path))
            continue
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        identity = (task, digest)
        golds = GOLD[task]
        indices = expected_indices(man, len(golds), task)
        assert (s["dataset"], s["revision"], s["split"], s["available"]) == (
            data.DATASETS[task], data.REVISIONS[task], "train" if task=="aime24" else "test", len(golds)), path
        if identity in known:
            first, prev, idx = known[identity]
            assert indices == idx and all(s[k] == prev[k] for k in ("total","parsed","correct","accuracy")), path
            if task == "gsm8k":
                assert s["flexible_correct"] == prev["flexible_correct"], path
            duplicates.append(dict(file=str(path), identical_to=first, sha256=digest))
            if path.parts[0] == "results":
                continue
        else:
            known[identity] = str(path), s, indices
        if "num_shards" in man:
            shards[man["checkpoint"], task].extend(indices)
        c = Counter()
        seen = []
        for line in raw.splitlines():
            r = json.loads(line)
            i, text, hit = r["index"], r["prediction"], r["correct"]
            seen.append(i)
            gold = golds[i]
            flags = []
            tokens = ""
            if task in ("mmlu", "race"):
                assert text in ("A","B","C","D") and gold in ("A","B","C","D")
                new, valid, alt = text == gold, True, text == gold
            elif task == "math":
                new, valid, alt, flags = cache_data[key(i, text)]
                flags = list(flags)
                if hit and ev.boxed_answer(text) is not None:
                    c["boxed_hits"] += 1
                if not hit and ev.boxed_answer(text) is None:
                    flags.extend(unboxed_review(text, ev.boxed_answer(gold)))
                if "accepted_unboxed" in flags:
                    tokens = len(tokenizer.encode(text, add_special_tokens=False).ids)
                    if tokens >= 0.95*man["max_new_tokens"]:
                        flags.append("near_budget")
                    if "near_budget" in flags or "unfinished_ending" in flags:
                        flags.append("unboxed_at_risk")
            else:
                new, valid, alt, flags = numeric_check(task, text, gold)
                if task == "gsm8k":
                    flex = ev.gsm8k_flexible_correct(text, gold)
                    assert flex == r["flexible_correct"], (path, i)
                    c["flex"] += flex
            if hit != new:
                flags.append("replay_changed")
            if valid != r["parsed"]:
                flags.append("parse_changed")
            c.update(flags)
            c["hits"] += hit
            c["replayed"] += new
            c["parsed"] += r["parsed"]
            c["alternative"] += alt
            flagged = [f for f in flags if f not in ("accepted_box","gold_degree","gold_unparsed","unboxed_at_risk")]
            if flagged:
                ref = ev.boxed_answer(gold) if task=="math" else gold.split("####")[-1].strip()
                review.append(dict(file=str(path), index=i, reference=ref, saved_correct=hit,
                                   diagnostic_correct=alt, unboxed_tokens=tokens, flags=" ".join(flagged)))
        assert seen == indices, path
        assert (len(seen), c["hits"], c["parsed"]) == (s["total"],s["correct"],s["parsed"]), path
        assert abs(s["accuracy"]-c["hits"]/len(seen)) < 1e-10, path
        if task == "gsm8k":
            assert c["flex"] == s["flexible_correct"], path
        keys = ("hits","replayed","alternative","replay_changed","parse_changed","boxed_hits",
                "accepted_unboxed","unfinished_ending","possible_miss_box","possible_miss_rhs",
                "box_parse_disagreement","last_number_only","possible_numeric_miss","gold_degree","gold_unparsed","near_budget","unboxed_at_risk")
        results.append(dict(file=str(path),task=task,n=len(seen),**{k:c[k] for k in keys},sha256=digest))
    for (_, task), indices in shards.items():
        assert sorted(indices) == list(range(len(GOLD[task])))
    REPORT.mkdir(parents=True, exist_ok=True)
    write_csv(REPORT/"files.csv",results)
    write_csv(REPORT/"review.csv",review)
    write_csv(REPORT/"duplicates.csv",duplicates)
    (REPORT/"incomplete.txt").write_text("".join(p+"\n" for p in pending))
    print("Audited",len(results),"files",sum(r["n"] for r in results),"records",len(known),"distinct hashes")
    print("Pending",pending)
    summaries(results)
    issues = []
    for i, solution in enumerate(GOLD["math"]):
        ref = ev.boxed_answer(solution)
        g = parsed(f"${ref}$")
        strict = parsed(f"${ref}$", True)
        if not g or not strict or str(g) != str(strict):
            issues.append(dict(task="math", index=i, reference=ref, parsed=str(g), latex_only=str(strict)))
    for task in ("aime24", "aime25", "gsm8k"):
        for i, ref in enumerate(GOLD[task]):
            if ev.numeric_answer(ref) is None:
                issues.append(dict(task=task, index=i, reference=ref, parsed="None", latex_only=""))
    write_csv(REPORT/"reference_flags.csv", issues)


def summaries(results):
    lookup = {Path(r["file"]).parent.resolve():r for r in results}
    by_search = defaultdict(list)
    selection = read(SEARCH/"evaluation-selection.json")
    for name, spec in read(SUBMIT/"plan.json")["cosine"].items():
        selection[name+"/cosine3"] = spec
    original = read(SEARCH/"results.json")
    for name, spec in selection.items():
        task, seed, method = name.split("/")
        r = lookup.get(Path(spec["evaluation"]).resolve())
        if not r:
            assert method == "cosine3" and task == "math", name
            continue
        assert r["task"] == task
        summary = read(Path(spec["evaluation"])/"summary.json")
        checkpoint = spec["checkpoint"] if method=="cosine3" else spec["candidate"]["path"]
        assert Path(summary["checkpoint"]).resolve() == Path(checkpoint).resolve(), name
        if name in original:
            assert abs(original[name]["test_accuracy"]-r["hits"]/r["n"]) < 1e-10, name
        by_search[task,method].append(r)
    table = []
    for (task, method), rows in sorted(by_search.items()):
        def total(k):
            return sum(r[k] for r in rows)
        n = total("n")
        table.append(dict(task=task,method=method,seeds=len(rows),n=n,correct=total("hits"),
                          saved_pct=round(100*total("hits")/n,4),
                          box_only_pct=round(100*total("boxed_hits")/n,4) if task=="math" else "",
                          screened_pct=round(100*(total("hits")-total("unboxed_at_risk"))/n,4) if task=="math" else "",
                          diagnostic_pct=round(100*total("alternative")/n,4),
                          unboxed=total("accepted_unboxed"),near_budget=total("near_budget"),unfinished=total("unfinished_ending"),
                          possible_misses=total("possible_miss_box")+total("possible_miss_rhs")+total("possible_numeric_miss"),
                          last_number_only=total("last_number_only")))
    write_csv(REPORT/"search.csv",table)


if __name__ == "__main__":
    import tempfile
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache", type=Path, help="Reuse only for the same data, code and grader version")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        cache = args.cache or Path(tmp)/"math.jsonl"
        replay_math(cache,args.workers)
        audit(cache)
