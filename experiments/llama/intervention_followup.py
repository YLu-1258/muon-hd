"""Follow-up campaign using completed pilot configs; one process per GPU."""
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
    p.add_argument('--skip-controls', action='store_true')
    p.add_argument('--hd-controls', action='store_true', help='Also rerun uncorrected high-start HD (3 runs)')
    p.add_argument('--plan-only', action='store_true')
    a = p.parse_args()
    if len(set(a.gpus)) != len(a.gpus): p.error('Duplicate GPUs')
    root = a.output.resolve(); pilot = a.pilot.resolve()
    if root == pilot: p.error('Use a separate output directory')
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = {}; hours = 0
        for task in ('gsm8k','race'):
            for seed in (1,2,3):
                for role, source, k, rate, reset, hd in ([('LL','LH',None,None,False,False),('HH','HL',None,None,False,False)] if not a.skip_controls else []) + ([('HL-5','HL',5,LOW,False,False),('HL-40','HL',40,LOW,False,False),('HL-reset-20','HL',20,LOW,True,False),('HD-reset-20','HL',20,LOW,False,True)] + ([('HD-high','HL',None,None,False,True)] if a.hd_controls else []) if task=='race' else []):
                    donor = pilot/task/f'seed-{seed}'/f'{source}-20'
                    cfg = read(donor/'config.json')
                    if not complete(donor,cfg['steps']): raise RuntimeError(f'Incomplete pilot {donor}')
                    if cfg['model'] != a.model: raise RuntimeError(f'Use pilot model path: {cfg["model"]}')
                    if hd: cfg.update(mode='multiplicative',beta=.75)
                    name=f'{task}/seed-{seed}/{role}'
                    cmd=command(cfg,root/name,a.model,k,rate)
                    if k is None: cmd=cmd[:-4]
                    if reset: cmd.append('--reset-muon-momentum')
                    plan[name]=dict(command=cmd,donor=str(donor),steps=cfg['steps'],k=k,rate=rate,role=role,task=task,seed=seed,reset=reset,hd=hd)
                    hours+=rows(donor)[-1]['seconds']/3600
        manifest=dict(plan=plan,pilot=str(pilot))
        path=root/'plan.json'
        if path.exists() and read(path)!=manifest: raise RuntimeError('Plan changed; use new output directory')
        path.write_text(json.dumps(manifest,indent=2))
        print(f'{len(plan)} runs; estimated {hours:.2f} GPU-hours from pilot',flush=True)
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
            k=item['k']; rate=item['rate']
            events=[r for r in rr if 'intervention' in r]
            if k is None:
                if events:raise RuntimeError(f'Unexpected switch {name}')
            elif len(events)!=1 or events[0]['step']!=k+1 or events[0]['intervention']!={'after':k,'rate':rate} or not math.isclose(events[0]['rates']['global'],rate) or bool(events[0].get('muon_momentum_reset'))!=item['reset']:
                raise RuntimeError(f'Incorrect intervention {name}')
            prefix_end=min(k or 20,20)
            prefix=None if item['hd'] else max(abs(x['validation_loss']-y['validation_loss']) for x,y in zip(rr[:prefix_end+1],old[:prefix_end+1]) if 'validation_loss' in x)
            runtime=read(out/'runtime.json'); prior=read(donor/'runtime.json')
            same_env=all(runtime.get(key)==prior.get(key) for key in ('gpu','torch','cuda','python'))
            summary.append(dict(name=name,task=item['task'],seed=item['seed'],role=item['role'],switch_after=k,best_loss=min(r['validation_loss'] for r in rr if r['step'] and 'validation_loss' in r),final_loss=rr[-1]['validation_loss'],prefix_max_abs_loss_difference=prefix,same_pilot_environment=same_env,seconds=rr[-1]['seconds']))
            for r in rr:
                if 'validation_loss' in r:curves.append(dict(name=name,step=r['step'],loss=r['validation_loss'],lr=r['rates']['global']))
        for filename,records in [('summary.csv',summary),('curves.csv',curves)]:
            with (root/filename).open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

if __name__=='__main__':main()
