"""Regrade archived outputs on CPU without changing the running study or its primary metric."""
from collections import Counter, defaultdict
import argparse
import csv
import gzip
import hashlib
import json
import logging
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.llama import grading_v2 as v2
from scripts.audit_saved_accuracy import (data, expected_indices, load_gold, read,
                                          SEARCH, SUBMIT, write_csv)

OUT = Path("reports/accuracy-v2")
KEYS = {}


def checked(path, task, meta, raw):
    s = meta["tasks"][task]
    if (s["dataset"] != data.DATASETS[task] or s["revision"] != data.REVISIONS[task]
        or s["available"] != len(KEYS[task]) or s["split"] != ("train" if task=="aime24" else "test")):
        raise ValueError(f"Dataset mismatch: {path}")
    rows = list(map(json.loads, raw.splitlines()))
    if [r["index"] for r in rows] != expected_indices(meta,len(KEYS[task]),task):
        raise ValueError(f"Index mismatch: {path}")
    hits = sum(r["correct"] for r in rows)
    if len(rows)!=s["total"] or hits!=s["correct"] or abs(hits/len(rows)-s["accuracy"])>1e-10:
        raise ValueError(f"Count mismatch: {path}")
    return rows


def score(batch):
    task, rows = batch
    out = []
    for row in rows:
        i = row["index"]
        answer = v2.extract(row["prediction"])
        hit = v2.equivalent(task, KEYS[task][i], answer)
        out.append((i,int(row["correct"]),int(hit),answer.source,answer.value))
    return out


def summarize(results):
    names = read(SEARCH/"evaluation-selection.json")
    for k, spec in read(SUBMIT/"plan.json")["cosine"].items():
        names[k+"/cosine3"] = spec
    by_path = {Path(r["file"]).parent.resolve():r for r in results}
    per_seed = []
    series = defaultdict(list)
    for name, spec in sorted(names.items()):
        task, seed, method = name.split("/")
        if task not in ("gsm8k","math"):
            continue
        path = Path(spec["evaluation"]).resolve()
        r = by_path[path]
        model = spec["checkpoint"] if method=="cosine3" else spec["candidate"]["path"]
        if Path(read(path/"summary.json")["checkpoint"]).resolve()!=Path(model).resolve():
            raise ValueError(name)
        if r["n"] != len(KEYS[task]) or r["task"]!=task:
            raise ValueError(name)
        per_seed.append(dict(method=method,seed=seed,**r))
        series[task,method].append(r)
    write_csv(OUT/"per_seed.csv",per_seed)
    totals = []
    for (task,method), rows in sorted(series.items()):
        if len(rows)!=3:
            raise ValueError(method)
        counts = {k:sum(r[k] for r in rows) for k in ("n","old","v2","added","removed")}
        pct = [100*r["v2"]/r["n"] for r in rows]
        from statistics import stdev
        totals.append(dict(task=task,method=method,**counts,
                      old_pct=round(100*counts["old"]/counts["n"],4),
                      v2_pct=round(100*counts["v2"]/counts["n"],4),v2_sd=round(stdev(pct),4)))
    write_csv(OUT/"search.csv",totals)


def campaign_predictions():
    folders = {Path(v["evaluation"]) for v in read(SEARCH/"evaluation-selection.json").values()}
    plan = read(SUBMIT/"plan.json")
    folders.update(Path(v["evaluation"]) for v in plan["cosine"].values())
    folders.update(Path(v["output"]) for v in plan["following"].values())
    for folder in sorted(folders):
        for task in sorted(v2.TASKS):
            path = folder / (task + ".jsonl")
            if path.is_file():
                yield path


def run(workers, reuse=False):
    logging.disable(logging.WARNING)
    OUT.mkdir(exist_ok=True,parents=True)
    for t in v2.TASKS:
        KEYS[t] = [v2.reference(t, g) for g in load_gold(t)]
    fingerprint = hashlib.sha256(Path(v2.__file__).read_bytes()+json.dumps(KEYS,sort_keys=True).encode()).hexdigest()
    saved = {}
    prior = OUT/"files.csv"
    dest = OUT/"decisions.csv.gz"
    if reuse and prior.is_file() and dest.is_file() and read(OUT/"version.json")["fingerprint"]==fingerprint:
        with prior.open() as fp:
            paths = {r["file"]:r["sha256"] for r in csv.DictReader(fp)}
        with gzip.open(dest,"rt") as fp:
            for f, idx, old, new, source, value in list(csv.reader(fp))[1:]:
                saved.setdefault(paths[f],{}).setdefault(int(idx),(int(idx),int(old),int(new),source,value))
        saved = {k:list(v.values()) for k,v in saved.items()}
    versions = dict(name=v2.VERSION, fingerprint=fingerprint, revisions={k:data.REVISIONS[k] for k in KEYS})
    results, changes, duplicate, pending = [], [], [], []
    first, shards = {}, defaultdict(list)
    with TemporaryDirectory(dir=OUT) as tmp, mp.get_context("fork").Pool(workers) as pool:
        temp = Path(tmp)/"decisions.csv.gz"
        with gzip.open(temp,"wt",newline="") as dst:
            writer = csv.writer(dst)
            writer.writerow(["file","index","old","v2","source","extracted"])
            for path in campaign_predictions():
                task = path.stem
                if task not in v2.TASKS:
                    continue
                manifest = path.with_name("summary.json")
                if not manifest.exists() or task not in (meta:=read(manifest)).get("tasks",{}):
                    pending.append(str(path))
                    continue
                raw = path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                rows = checked(path,task,meta,raw)
                if digest in first:
                    duplicate.append(dict(file=str(path),same_as=first[digest]))
                first.setdefault(digest,str(path))
                if "num_shards" in meta:
                    shards[meta["checkpoint"],task].extend(r["index"] for r in rows)
                if digest not in saved:
                    batches = ((task, rows[j:j+48]) for j in range(0,len(rows),48))
                    saved[digest] = [z for chunk in pool.imap(score,batches) for z in chunk]
                counts = Counter()
                for row, dec in zip(rows, saved[digest], strict=True):
                    i,old,new,source,value = dec
                    if (i,old)!=(row["index"],row["correct"]):
                        raise ValueError(path)
                    writer.writerow((path,*dec))
                    counts["old"] += old
                    counts["v2"] += new
                    counts["extracted"] += bool(value)
                    if old!=new:
                        counts["added" if new else "removed"]+=1
                        changes.append(dict(file=str(path),index=i,old=old,v2=new,source=source,
                                            extracted=value,reference=KEYS[task][i]))
                results.append(dict(file=str(path),task=task,n=len(rows),**{k:counts[k] for k in
                             ("old","v2","added","removed","extracted")},sha256=digest))
                if len(results)%10==0:
                    print(len(results),"files",flush=True)
        for (_,task),ids in shards.items():
            if sorted(ids)!=list(range(len(KEYS[task]))):
                raise ValueError(f"Incomplete {task} shards")
        summarize(results)
        write_csv(OUT/"files.csv",results)
        write_csv(OUT/"changes.csv",changes,["file","index","old","v2","source","extracted","reference"])
        write_csv(OUT/"mirrors.csv",duplicate,["file", "same_as"])
        versions.update(pending=pending,files=len(results),rows=sum(r["n"] for r in results))
        temp.replace(dest)
        (OUT/"version.json").write_text(json.dumps(versions,indent=2)+"\n")
    print(versions)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=10)
    ap.add_argument("--reuse",action="store_true")
    ap.add_argument("--search",type=Path,default=SEARCH)
    ap.add_argument("--followup",type=Path,default=SUBMIT)
    ap.add_argument("--output",type=Path,default=OUT)
    args = ap.parse_args()
    SEARCH, SUBMIT, OUT = args.search, args.followup, args.output
    run(args.workers,args.reuse)
