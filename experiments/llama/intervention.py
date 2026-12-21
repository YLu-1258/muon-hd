"""Matched LR-switch campaign; run from repository root."""
import argparse
import csv
import json
import math
import sys
import time
import fcntl
from pathlib import Path
from run import Job, execute_jobs

LOW, HIGH = .000125, .002
DEFAULT = Path('results/llama-four-task-search-20261209/training')

def read(path):
    return json.loads(path.read_text())

def rows(path):
    return [json.loads(x) for x in (path/'metrics.jsonl').read_text().splitlines()]

def complete(path, steps):
    try:
        return read(path/'status.json')['state']=='complete' and [r['step'] for r in rows(path)]==list(range(steps+1))
    except (OSError, ValueError, KeyError):
        return False

def locate(base, name):
    path = base/name
    return path if path.exists() else base.parents[2]/"reused"/base.parent.name/base.name/name

def command(cfg, output, model, k, rate):
    args = [sys.executable, '-m', 'experiments.llama.train']
    keys = 'mode lr beta granularity steps eval_every batch_size microbatch validation_microbatch schedule end_factor warmup_steps aux_lr seed split_seed val_size max_length model_revision task prompt_format dataset_revision train_size device checkpoint_dtype'.split()
    for key in keys:
        if cfg.get(key) is not None:
            args += ['--'+key.replace('_','-'), str(cfg[key])]
    for key in ['no_gradient_checkpointing','smoke']:
        if cfg.get(key): args.append('--'+key.replace('_','-'))
    return args+['--model',model,'--output',str(output),'--switch-after',str(k),'--switch-lr',str(rate)]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,help='Same local model checkpoint as original runs')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--baseline',type=Path,default=DEFAULT)
    p.add_argument('--tasks',nargs='+',choices=['gsm8k','math','mmlu','race'],default=['gsm8k','race'])
    p.add_argument('--seeds',nargs='+',type=int,default=[1,2,3])
    p.add_argument('--switches',nargs='+',type=int,default=[20])
    p.add_argument('--gpus',nargs='+',default=['0','1','2','3'])
    p.add_argument('--forced-hd',action='store_true')
    p.add_argument('--plan-only',action='store_true')
    a=p.parse_args()
    if len(set(a.gpus))!=len(a.gpus) or len(set(a.switches))!=len(a.switches): p.error('Duplicate GPUs or switches')
    root=a.output.resolve(); root.mkdir(parents=True,exist_ok=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan={}; controls={}; hours=0
        for task in a.tasks:
            for seed in a.seeds:
                base=a.baseline.resolve()/task/f'seed-{seed}'
                for role, mode, initial, target in [('HL','fixed',HIGH,LOW),('LH','fixed',LOW,HIGH)]+([('HD-reset','hd',HIGH,LOW)] if a.forced_hd else []):
                    donor=locate(base,f'{mode}-{initial:g}'); cfg=read(donor/'config.json')
                    if not complete(donor,cfg['steps']): raise RuntimeError(f'Incomplete donor: {donor}')
                    if cfg['lr']!=initial or cfg['seed']!=seed or cfg['task']!=task or cfg['schedule']!='constant' or cfg['warmup_steps'] or cfg['mode']!=('fixed' if mode=='fixed' else 'multiplicative'): raise RuntimeError(f'Unexpected donor config: {donor}')
                    for k in a.switches:
                        if not 0<k<cfg['steps']: raise ValueError('Switch outside run')
                        name=f'{task}/seed-{seed}/{role}-{k}'
                        plan[name]=dict(command=command(cfg,root/name,a.model,k,target),donor=str(donor),steps=cfg['steps'],k=k,rate=target,role=role,task=task,seed=seed)
                        hours+=rows(donor)[-1]['seconds']/3600
                for role,mode,rate in [('LL','fixed',LOW),('HH','fixed',HIGH)]+([('HD-high','hd',HIGH),('HD-low','hd',LOW)] if a.forced_hd else []):
                    controls[f'{task}/seed-{seed}/{role}']=str(locate(base,f'{mode}-{rate:g}'))
        manifest=dict(plan=plan,controls=controls)
        path=root/'plan.json'
        if path.exists() and read(path)!=manifest: raise RuntimeError('Plan changed; use a new output directory')
        path.write_text(json.dumps(manifest,indent=2))
        print(f'{len(plan)} new runs; historical wall time sum {hours:.2f} GPU-hours',flush=True)
        if a.plan_only:return
        jobs=[]
        for name,item in plan.items():
            out=root/name
            if complete(out,item['steps']):continue
            if out.exists():out.rename(out.with_name(out.name+f'.incomplete-{time.time_ns()}'))
            log=root/'logs'/(name.replace('/','__')+'.log'); log.parent.mkdir(exist_ok=True)
            if log.exists():log.rename(log.with_suffix(f'.{time.time_ns()}.log'))
            out.parent.mkdir(parents=True,exist_ok=True)
            jobs.append(Job(name,item['command'],log))
        if execute_jobs(jobs,a.gpus): raise RuntimeError('Jobs failed; rerun same command to retry')
        summary=[]; curves=[]
        for name,item in plan.items():
            out=root/name; donor=Path(item['donor']); rr=rows(out); old=rows(donor)
            if not complete(out,item['steps']):raise RuntimeError(f'Incomplete {name}')
            for file in ['split.json','sampling.json','model.json']:
                if file=='model.json' and not (donor/file).exists():
                    print(f'WARNING: {donor} lacks model.json; verify local checkpoint identity',flush=True); continue
                if read(out/file)!=read(donor/file):raise RuntimeError(f'{name}: mismatch {file}')
            k=item['k']; rate=item['rate']
            if rr[k+1].get('intervention')!={'after':k,'rate':rate} or not math.isclose(rr[k+1]['rates']['global'],rate):raise RuntimeError(f'Incorrect switch {name}')
            prefix=max(abs(x['validation_loss']-y['validation_loss']) for x,y in zip(rr[:k+1],old[:k+1]) if 'validation_loss' in x)
            control_role={'HL':'LL','LH':'HH','HD-reset':'HD-low'}[item['role']]
            control=Path(controls[f"{item['task']}/seed-{item['seed']}/{control_role}"])
            if not complete(control,item['steps']):raise RuntimeError(f'Incomplete control {control}')
            for file in ['split.json','sampling.json','model.json']:
                if file=='model.json' and not (control/file).exists():
                    print(f'WARNING: {control} lacks model.json; verify local checkpoint identity',flush=True); continue
                if read(out/file)!=read(control/file):raise RuntimeError(f'{name}: control mismatch {file}')
            cr=rows(control)
            best=lambda r:min(x['validation_loss'] for x in r if x['step']>0 and 'validation_loss' in x)
            summary.append(dict(name=name,task=item['task'],seed=item['seed'],role=item['role'],switch_after=k,best_loss=best(rr),final_loss=rr[-1]['validation_loss'],control_best=best(cr),control_final=cr[-1]['validation_loss'],final_gap=rr[-1]['validation_loss']-cr[-1]['validation_loss'],prefix_max_abs_loss_difference=prefix,seconds=rr[-1]['seconds']))
            for label, series in [('switch',rr),('donor',old),('target_control',cr)]:
                for r in series:
                    if 'validation_loss' in r:curves.append(dict(name=name,series=label,step=r['step'],loss=r['validation_loss'],lr=r['rates']['global']))
        for filename,records in [('summary.csv',summary),('curves.csv',curves)]:
            with (root/filename).open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

if __name__=='__main__':main()
