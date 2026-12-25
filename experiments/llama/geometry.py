"""Spectral HD campaign using completed pilot configs; one process per GPU."""
import argparse
import csv
import fcntl
import json
import math
import time
from pathlib import Path
from run import Job, execute_jobs
from experiments.llama.intervention import LOW, HIGH, read, rows, complete, command


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--pilot', type=Path, default=Path('results/intervention-pilot'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpus', nargs='+', default=['0','1','2','3'])
    p.add_argument('--tasks', nargs='+', choices=['gsm8k','race'], default=['gsm8k','race'])
    p.add_argument('--seeds', nargs='+', type=int, default=[1,2,3])
    p.add_argument('--modes', nargs='+', choices=['multiplicative','spectral','spectral-exact','gain','gain-asymmetric','spectral-asymmetric'], default=['multiplicative','spectral'])
    p.add_argument('--beta', type=float, default=.75)
    p.add_argument('--plan-only', action='store_true')
    a = p.parse_args()
    if len(set(a.gpus)) != len(a.gpus): p.error('Duplicate GPUs')
    root = a.output.resolve(); pilot = a.pilot.resolve()
    if root == pilot: p.error('Use a separate output directory')
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = {}; hours = 0
        for task in a.tasks:
            for seed in a.seeds:
                for initial, source in [(LOW,'LH'),(HIGH,'HL')]:
                    donor=pilot/task/f'seed-{seed}'/f'{source}-20'
                    cfg=read(donor/'config.json')
                    if not complete(donor,cfg['steps']): raise RuntimeError(f'Incomplete pilot {donor}')
                    if cfg['model'] != a.model: raise RuntimeError(f'Use pilot model path: {cfg["model"]}')
                    for mode in a.modes:
                        cfg.update(mode=mode,beta=a.beta,lr=initial)
                        name=f'{task}/seed-{seed}/{mode}-{initial:g}'
                        cmd=command(cfg,root/name,a.model,None,None)[:-4]
                        plan[name]=dict(command=cmd,donor=str(donor),steps=cfg['steps'],task=task,seed=seed,role=mode,initial_lr=initial)
                        hours+=rows(donor)[-1]['seconds']/3600
        manifest=dict(plan=plan,pilot=str(pilot))
        path=root/'plan.json'
        if path.exists() and read(path)!=manifest: raise RuntimeError('Plan changed; use new output directory')
        path.write_text(json.dumps(manifest,indent=2))
        print(f'{len(plan)} runs; estimated {hours:.2f} baseline GPU-hours from pilot (spectral overhead excluded)',flush=True)
        if a.plan_only:return
        jobs=[]
        for name,item in plan.items():
            out=root/name
            if complete(out,item['steps']):continue
            if out.exists():out.rename(out.with_name(out.name+f'.incomplete-{time.time_ns()}'))
            log=root/'logs'/(name.replace('/','__')+'.log');log.parent.mkdir(exist_ok=True)
            if log.exists():log.rename(log.with_suffix(f'.{time.time_ns()}.log'))
            out.parent.mkdir(parents=True,exist_ok=True)
            jobs.append(Job(name,item['command'],log))
        if execute_jobs(jobs,a.gpus):raise RuntimeError('Jobs failed; rerun same command')
        summary=[];curves=[]
        for name,item in plan.items():
            out=root/name; donor=Path(item['donor']); rr=rows(out); old=rows(donor)
            if not complete(out,item['steps']):raise RuntimeError(f'Incomplete {name}')
            for file in ('split.json','sampling.json','model.json'):
                if read(out/file)!=read(donor/file):raise RuntimeError(f'{name}: mismatch {file}')
            if any('intervention' in r for r in rr): raise RuntimeError(f'Unexpected switch {name}')
            summary.append(dict(name=name,task=item['task'],seed=item['seed'],role=item['role'],initial_lr=item['initial_lr'],best_loss=min(r['validation_loss'] for r in rr if r['step'] and 'validation_loss' in r),final_loss=rr[-1]['validation_loss'],seconds=rr[-1]['seconds']))
            for r in rr:
                if 'validation_loss' in r:curves.append(dict(name=name,step=r['step'],loss=r['validation_loss'],lr=r['rates']['global']))
        for filename,records in [('summary.csv',summary),('curves.csv',curves)]:
            with (root/filename).open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

if __name__=='__main__':main()
