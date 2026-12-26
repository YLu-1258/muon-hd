"""Staged v19 campaign. Run from repository root; one process per GPU."""
import argparse
import csv
import fcntl
import hashlib
import json
import sys
import time
from pathlib import Path
from run import Job, execute_jobs
from experiments.llama.intervention import complete, rows, read
from experiments.llama.data import REVISIONS


def conditions(phase, gain, decay, replay):
    hd = ['--mode','multiplicative','--beta','.75']
    spectral = ['--mode','spectral-asymmetric','--beta','.75']
    fixed = ['--mode','fixed']
    def g(k): return ['--mode','gain-asymmetric','--beta','.75','--gain',str(k)]
    if phase == 'sweep':
        return {'hd':hd, **{f'gain-{k}':g(k) for k in (2,3,5,8,12)}, 'spectral':spectral, 'random-sign':spectral+['--randomize-sign']}
    if phase == 'controls':
        return {'fixed-high':fixed,'fixed-low':fixed+['--lr','.000125'], 'warmup-5pct':fixed+['--warmup-steps','12'], 'warmup-10pct':fixed+['--warmup-steps','25'], 'decay':fixed+['--schedule','exponential','--end-factor',str(decay)], 'replay':fixed+['--replay',str(replay)]}
    if phase == 'diagnostic': return {'exact-diagnostic':['--mode','spectral-diagnostic','--beta','.75']}
    if phase == 'recovery': return {f'switch-{k}':fixed+['--switch-after',str(k),'--switch-lr','.000125'] for k in (5,20,40)}
    return {'hd':hd,'selected-gain':g(gain),'spectral':spectral,'fixed-low':fixed+['--lr','.000125']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',required=True,choices=['sweep','controls','confirm','transfer','diagnostic','recovery'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',required=True)
    p.add_argument('--task',choices=list(REVISIONS),default='race')
    p.add_argument('--seeds',nargs='+',type=int,default=[1,2,3])
    p.add_argument('--gpus',nargs='+',default=['0','1','2','3'])
    p.add_argument('--gain',type=float)
    p.add_argument('--decay-end-factor',type=float)
    p.add_argument('--replay',type=Path)
    p.add_argument('--initial',type=float,default=.002)
    p.add_argument('--save-best',action='store_true')
    p.add_argument('--plan-only',action='store_true')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if not 1<=len(a.gpus)<=4 or len(set(a.gpus))!=len(a.gpus) or len(set(a.seeds))!=len(a.seeds): p.error('Use 1–4 distinct GPUs and distinct seeds')
    if a.phase in ('confirm','transfer') and a.gain is None: p.error('Freeze --gain from development sweep first')
    if a.phase=='controls' and (a.decay_end_factor is None or not 0<a.decay_end_factor<=1 or not a.replay or not a.replay.is_file()): p.error('Controls require calibrated decay and independent replay metrics')
    root=a.output.resolve(); root.mkdir(parents=True,exist_ok=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan={}; steps=5 if a.phase=='diagnostic' else 250
        if a.smoke: steps=45 if a.phase in ('controls','recovery') else 5
        for seed in a.seeds:
            for name,opts in conditions(a.phase,a.gain,a.decay_end_factor,a.replay.resolve() if a.replay else None).items():
                key=f'{a.task}/seed-{seed}/{name}'
                cmd=[sys.executable,'-m','experiments.llama.train','--model',a.model,'--model-revision','local','--task',a.task,'--dataset-revision',REVISIONS[a.task],'--prompt-format','plain' if a.task=='gsm8k' else 'auto','--seed',str(seed),'--split-seed','42','--steps',str(steps),'--eval-every','2','--batch-size','128','--microbatch','1','--validation-microbatch','4','--val-size','256','--max-length','1024','--lr',str(a.initial),'--output',str(root/key),*opts]
                if a.save_best: cmd+=['--save-best','--checkpoint-dtype','bfloat16']
                if a.smoke: cmd+=['--smoke','--device','cpu','--batch-size','4','--val-size','8']
                plan[key]=cmd
        manifest={'steps':steps,'commands':plan,'replay_sha256':hashlib.sha256(a.replay.read_bytes()).hexdigest() if a.replay else None}
        path=root/'plan.json'
        if path.exists() and read(path)!=manifest: raise RuntimeError('Plan changed; use a fresh output directory')
        path.write_text(json.dumps(manifest,indent=2))
        print(f'{len(plan)} runs, {len(a.gpus)} slots',flush=True)
        if a.plan_only:return
        jobs=[]
        for key,cmd in plan.items():
            out=root/key
            if complete(out,steps):continue
            if out.exists():out.rename(out.with_name(out.name+f'.incomplete-{time.time_ns()}'))
            out.parent.mkdir(parents=True,exist_ok=True)
            log=root/'logs'/(key.replace('/','__')+'.log');log.parent.mkdir(exist_ok=True)
            if log.exists():log.rename(log.with_suffix(f'.{time.time_ns()}.log'))
            jobs.append(Job(key,cmd,log))
        failures=execute_jobs(jobs,a.gpus)
        summary=[]; matched={}
        for key in plan:
            out=root/key
            if not complete(out,steps):continue
            group=key.rsplit('/',1)[0]
            metadata=[read(out/f) for f in ('split.json','sampling.json','model.json')]
            if group in matched and matched[group]!=metadata:raise RuntimeError(f'Unmatched run {key}')
            matched[group]=metadata
            rr=rows(out)
            summary.append(dict(run=key,final_loss=rr[-1]['validation_loss'],best_loss=min(r['validation_loss'] for r in rr[1:] if 'validation_loss' in r),lr20=rr[min(20,steps)]['rates']['global'],seconds=rr[-1]['seconds']))
        if summary:
            with (root/'summary.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
        if failures or len(summary)!=len(plan):raise RuntimeError('Incomplete jobs; rerun identical command')

if __name__=='__main__':main()
