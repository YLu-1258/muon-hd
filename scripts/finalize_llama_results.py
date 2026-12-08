"""Push final result artifacts once the authorized experiment campaign completes."""
import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]
RUN=REPO/'runs/llama-review-followup-20261207'
COSINE=REPO/'runs/llama-review-cosine-transfer-20261207'
OUTPUT=REPO/'results/llama-20261207'
RECORD=REPO/'reports/final-github-push'
BRANCH='gemma-lr-sweep-benchmarks'
REMOTE='https://github.com/YLu-1258/muon-hd.git'


def git(*args,**kwargs):
    return subprocess.check_output(['git',*args],cwd=REPO,text=True,**kwargs).strip()


def record(state,**fields):
    RECORD.mkdir(parents=True,exist_ok=True)
    data=dict(state=state,updated_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),**fields)
    tmp=RECORD/'status.json.tmp';tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(RECORD/'status.json')
    print(json.dumps(data),flush=True)


def complete():
    for root in (RUN,COSINE):
        state=json.loads((root/'status.json').read_text())
        if state.get('state')!='complete':return False
        if not state.get('stages') or any(v.get('state')!='complete' for v in state['stages'].values()):return False
    return True


def finalize():
    if git('branch','--show-current')!=BRANCH:raise RuntimeError('Branch changed; refusing to publish to the wrong branch')
    if git('remote','get-url','origin')!=REMOTE:raise RuntimeError('Origin changed; refusing to publish to a different repository')
    if git('diff','--cached','--name-only'):raise RuntimeError('Unrelated staged changes exist; preserving the index')
    dirty=git('status','--porcelain','--untracked-files=no')
    if dirty:raise RuntimeError('Tracked worktree changes exist; preserving other work before final publishing')
    subprocess.run(['git','fetch','origin',BRANCH],cwd=REPO,check=True)
    remote=git('rev-parse',f'origin/{BRANCH}')
    head=git('rev-parse','HEAD')
    if remote!=head:raise RuntimeError('Local and remote branch differ; manual reconciliation required, no force push')
    from experiments.llama.campaign import eval_result
    selections=json.loads((RUN/'evaluation/selection.json').read_text())
    for name,item in selections.items():
        if eval_result(RUN/'evaluation'/name,item['tasks']) is None:
            raise RuntimeError(f'Incomplete official test coverage: {name}')
    for name in json.loads((COSINE/'evaluation-selection.json').read_text()):
        if eval_result(COSINE/'evaluation'/name,['gsm8k']) is None:
            raise RuntimeError(f'Incomplete cosine test coverage: {name}')
    from experiments.llama.reviewer_report import write_report
    from scripts.publish_monday_results import build
    from scripts.snapshot_llama_results import main as snapshot
    write_report(RUN)
    build()
    text=(REPO/'MONDAY_RESULTS.md').read_text()
    text=text.replace('# Monday results package','# Final Llama experiment results',1)
    text=re.sub(r' Deadline: December 7, 6 p.m. Pacific\.', '',text,count=1)
    text=text.replace('All original experiment conditions remain scheduled. Work unfinished at the deadline continues afterward. A completed subset is not presented as completion of the expanded study.',
                      'All declared stages in the reviewer campaign and cosine extension have completed. The earlier deadline snapshot is preserved separately.')
    benchmarks=json.loads((RUN/'benchmark-seed-statistics.json').read_text())
    rows=['','## Final full-test results across seeds','','| Comparison / task | Seeds | Accuracy %, mean ± sample SD |',
          '| --- | ---: | ---: |']
    for name,value in sorted(benchmarks.items()):
        sd=f" ± {100*value['sd']:.2f}" if value['sd'] is not None else ''
        rows.append(f"| {name} | {value['n']} | {100*value['mean']:.2f}{sd} |")
    rows += ['', 'Task checkpoints are chosen by development CE. AIME uses MATH checkpoints; no AIME training. The table includes all verified full-test evaluations, including null results.']
    text=text.replace('## Training charts','\n'.join(rows)+'\n\n## Training charts',1)
    (REPO/'FINAL_RESULTS.md').write_text(text)
    subprocess.run(['uv','run','--with','reportlab','python','scripts/export_experiment_summary.py','FINAL_RESULTS.md'],cwd=REPO,check=True)
    snapshot()
    manifest=json.loads((OUTPUT/'SNAPSHOT.json').read_text())
    for name,item in manifest['files_manifest'].items():
        path=OUTPUT/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise RuntimeError(f'Snapshot hash mismatch: {name}')
        if path.stat().st_size>50_000_000:raise RuntimeError(f'Unexpected large artifact: {name}')
        if path.suffix in ('.pt','.safetensors','.tmp'):raise RuntimeError(f'Unexpected checkpoint: {name}')
    index=OUTPUT/'README.md';text=index.read_text()
    first=text.index('Snapshot taken');last=text.index('\n\n## Reports',first)
    text=text[:first]+f"Final snapshot taken **{manifest['finished_utc']}**. All reviewer and cosine-extension stages completed. Contains **{manifest['files']} evidence files** plus this index and manifest."+text[last:]
    text=text.replace('## Reports\n','## Reports\n\n- [Final complete results](FINAL_RESULTS.md) / [standalone PDF](FINAL_RESULTS.pdf)\n',1)
    text=text.replace('the follow-up cross-task test evaluations are still pending.','the completed follow-up test evaluations appear in the final report linked above.')
    text=text.replace('| Nine matched cross-task endpoint controls | Running |','| Nine matched cross-task endpoint controls | Complete |')
    text=text.replace('| Remaining cross-task/full-test evaluations | Pending |','| Remaining cross-task/full-test evaluations | Complete |')
    index.write_text(text)
    readme=REPO/'README.md';text=readme.read_text()
    text=text.replace('Some endpoint controls and cross-task test evaluations are still in progress at this snapshot; see the results index before interpreting completion.',
        'All declared reviewer and cosine-extension stages are complete; see the results index and final report for the full results.')
    readme.write_text(text)
    subprocess.run(['git','add','--','results/llama-20261207','README.md'],cwd=REPO,check=True)
    staged=git('diff','--cached','--name-only').splitlines()
    if not staged or any(p!='README.md' and not p.startswith('results/llama-20261207/') for p in staged):raise RuntimeError('Unexpected final publication scope')
    subprocess.run(['git','diff','--cached','--check'],cwd=REPO,check=True)
    subprocess.run(['git','commit','-m','Publish final Llama reviewer and cosine experiment results'],cwd=REPO,check=True)
    commit=git('rev-parse','HEAD')
    record('committed',commit=commit)
    for attempt in range(3):
        pushed=subprocess.run(['git','push','origin',f'HEAD:refs/heads/{BRANCH}'],cwd=REPO)
        if pushed.returncode==0:break
        if attempt==2:raise RuntimeError(f'Push failed after three attempts; local commit {commit} preserved')
        time.sleep(30*(attempt+1))
    published=git('ls-remote','--heads','origin',BRANCH).split()[0]
    if published!=commit:raise RuntimeError('Remote commit verification failed')
    record('pushed',commit=commit,url=f'https://github.com/YLu-1258/muon-hd/commit/{commit}')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    RECORD.mkdir(parents=True,exist_ok=True)
    with (RECORD/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=json.loads((RECORD/'status.json').read_text()) if (RECORD/'status.json').exists() else {}
        if previous.get('state')=='pushed':return
        while not complete():
            state=json.loads((RUN/'status.json').read_text())
            record('waiting',campaign_state=state.get('state'),check_interval_seconds=3600)
            if not args.watch:return
            time.sleep(3600)
        try:finalize()
        except Exception as error:
            record('failed',error=str(error));raise


if __name__=='__main__':main()
