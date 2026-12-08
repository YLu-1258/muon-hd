"""Unattended, resumable Llama reproduction of RESULTS.md and HANDOFF.md."""
import argparse
import fcntl
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.llama import campaign as c
from experiments.llama.compare import compare
from experiments.llama.data import REVISIONS, TRAIN_TASKS
from report import metrics, plot
from run import Job, MODES, RATES, beta_jobs, execute_jobs, lr_jobs


class Reproduction:
    def __init__(self, args):
        self.args = args
        self.root = args.output.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = c.read_json(self.root / 'status.json') or {'stages': {}}
        self.state.setdefault('stages', {})
        self.state.update(state='running', pid=os.getpid())
        self.save()

    def save(self):
        self.state['updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        c.write_json(self.root / 'status.json', self.state)

    def event(self, **event):
        event['utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        with (self.root / 'events.jsonl').open('a') as f:
            f.write(json.dumps(event) + '\n')
        print(json.dumps(event), flush=True)

    def stage(self, name, work):
        if self.state['stages'].get(name, {}).get('state') == 'complete':
            self.event(stage=name, state='verified previously complete; skipping')
            return True
        for attempt in range(1, 4):
            started = time.monotonic()
            record = self.state['stages'].setdefault(name, {})
            record.update(state='running', attempt=attempt)
            self.save()
            self.event(stage=name, state='running', attempt=attempt)
            try:
                work()
            except Exception as error:
                traceback.print_exc()
                record.update(state='failed', error=str(error), traceback=traceback.format_exc())
                self.event(stage=name, state='failed', attempt=attempt, error=str(error))
            else:
                record.update(state='complete')
                record.pop('error', None)
                record.pop('traceback', None)
                self.event(stage=name, state='complete', attempt=attempt)
            record['elapsed_seconds'] = record.get('elapsed_seconds', 0) + time.monotonic() - started
            self.save()
            if record['state'] == 'complete':
                return True
            if attempt < 3:
                time.sleep(10)
        return False

    def settings(self, name, steps, every, overrides=()):
        return SimpleNamespace(output=self.root / name, model=self.args.model,
            model_revision=self.args.model_revision, steps=steps, eval_every=every,
            microbatch=1, eval_batch_size=4, smoke=False, tasks=list(TRAIN_TASKS),
            gpus=self.args.gpus, training_overrides=['--validation-microbatch','4',*overrides])

    def train(self, args, phase, plans):
        result = c.train_stage(args, phase, plans)
        for task, trials in result.items():
            fingerprints = {r['split_sha256'] for r in trials.values() if r['state'] == 'complete'}
            if len(fingerprints) > 1:
                raise ValueError(f'Inconsistent splits in {args.output}/{task}/{phase}')
        return result

    def sweep(self, name, steps, every, rates, starts):
        args = self.settings(name, steps, every, ['--batch-size','8','--val-size','64',
            '--train-size','1536','--max-length','512'])
        jobs = lr_jobs(rates, ['fixed','multiplicative'], starts, .5)
        results = self.train(args, 'grid', {'gsm8k':(jobs,{})})['gsm8k']
        selections = {role:c.best_run(results.values(), fixed=role=='fixed') for role in ('fixed','hd')}
        c.write_json(args.output / 'selection.json', selections)
        if all(r['state']=='complete' for r in results.values()):
            for tolerance in (.01,.05):
                c.write_json(args.output / f'efficiency-{tolerance:g}.json', compare(args.output / 'gsm8k/grid', tolerance))

    def paired(self):
        args = self.settings('paired20',20,5,['--batch-size','8','--val-size','48',
            '--train-size','1024','--max-length','1024'])
        jobs = lr_jobs([.0003],['fixed','multiplicative'],[.0003],.5)
        self.train(args,'grid',{task:(jobs,{}) for task in ('math','mmlu','race')})

    def paper_grid(self):
        args = self.settings('paper120',120,10)
        self.train(args,'grid',{'gsm8k':(lr_jobs(RATES,MODES),{})})

    def paper_beta(self):
        args = self.settings('paper120',120,10)
        refs={'Fixed at ablation start':'../grid/fixed-0.002',
              'Multiplicative beta=0.02':'../grid/multiplicative-0.002'}
        self.train(args,'beta',{'gsm8k':(beta_jobs(.002,c.BETAS),refs)})
        self.train(args,'control',{'gsm8k':({'paper-control':['--mode','fixed','--lr','.00186']},{})})

    def evaluation(self, long_aime=False):
        selection=c.read_json(self.root / 'short40/selection.json')
        if set(selection) != {'fixed','hd'}:
            raise RuntimeError('Short-sweep checkpoint selection is unavailable')
        choices={'base':None,**{role:self.root/'short40'/r['path'] for role,r in selection.items()}}
        folder=self.root / ('aime1024' if long_aime else 'sampled256')
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'logs').mkdir(exist_ok=True)
        tasks=['aime24','aime25'] if long_aime else [*TRAIN_TASKS,'aime24','aime25']
        jobs=[]
        expected={}
        commands={}
        for task in tasks:
            for role,checkpoint in choices.items():
                name=f'{task}-{role}'
                output=folder/name
                total=30 if task.startswith('aime') else 256
                def valid(path, task=task, total=total):
                    summary=c.read_json(path/'summary.json')
                    predictions=metrics(path/f'{task}.jsonl')
                    score=summary.get('tasks',{}).get(task,{})
                    expected_ids = (list(range(total)) if task.startswith('aime') else
                                    sorted(random.Random(17).sample(range(c.TEST_SIZES[task]),total)))
                    return (score.get('total')==total and score.get('available')==c.TEST_SIZES[task]
                            and [r['index'] for r in predictions]==expected_ids)
                expected[name]=(output,valid)
                command=[sys.executable,'-m','experiments.llama.evaluate','--model',self.args.model,
                    '--model-revision',self.args.model_revision,'--tasks',task,'--limit','256',
                    '--batch-size','4','--max-new-tokens','1024' if long_aime else '256','--output',str(output)]
                if checkpoint: command.extend(['--checkpoint',str(checkpoint)])
                commands[name]=command
                if not valid(output):
                    log=folder/'logs'/f'{name}.log'
                    c.archive_incomplete(output,log)
                    jobs.append(Job(name,command,log))
        c.check_manifest(folder/'plan.json',commands)
        self.execute(jobs)
        missing=[name for name,(path,valid) in expected.items() if not valid(path)]
        if missing: raise RuntimeError(f'Incomplete evaluations: {missing}')
        c.write_json(folder/'summary.json',{name:c.read_json(path/'summary.json') for name,(path,_) in expected.items()})

    def diagnostics(self):
        selection=c.read_json(self.root/'short40/selection.json')
        if set(selection)!={'fixed','hd'}: raise RuntimeError('Short sweep selection missing')
        folder=self.root/'diagnostics'
        folder.mkdir(parents=True,exist_ok=True)
        jobs=[]
        for role in ('base','fixed','hd'):
            output=folder/f'teacher-forcing-{role}.json'
            if len(c.read_json(output).get('examples',[]))==64: continue
            command=[sys.executable,'-m','experiments.llama.diagnose','--model',self.args.model,'--output',str(output)]
            if role!='base': command.extend(['--checkpoint',str(self.root/'short40'/selection[role]['path'])])
            jobs.append(Job(role,command,folder/f'{role}.log'))
        self.execute(jobs)
        if any(len(c.read_json(folder/f'teacher-forcing-{role}.json').get('examples',[]))!=64 for role in ('base','fixed','hd')):
            raise RuntimeError('Incomplete teacher-forcing diagnostics')
        predictions={role:metrics(self.root/f'sampled256/gsm8k-{role}/gsm8k.jsonl') for role in ('base','fixed','hd')}
        if any(len(rows)!=256 for rows in predictions.values()): raise RuntimeError('Sampled GSM8K predictions missing')
        baseline={r['index']:r for r in predictions['base']}
        comparisons={}
        for role,rows in predictions.items():
            comparisons[role]=dict(calculator_markup=sum('<<' in r['prediction'] for r in rows),
                gained=sum(r['correct'] and not baseline[r['index']]['correct'] for r in rows),
                lost=sum(not r['correct'] and baseline[r['index']]['correct'] for r in rows))
        split=c.read_json(self.root/'short40'/selection['fixed']['path']/'split.json')['indices']['train']
        draws=torch.randint(len(split),(40*8,),generator=torch.Generator().manual_seed(1)).tolist()
        c.write_json(folder/'generation-analysis.json',dict(comparisons=comparisons,
            training_draws=len(draws),distinct_training_rows=len({split[i] for i in draws})))

    def execute(self,jobs):
        for job in jobs: self.event(job=job.name,command=job.command,log=str(job.log))
        failed=execute_jobs(jobs,self.args.gpus)
        if failed: raise RuntimeError(f'Failed jobs: {failed}')

    def mnist(self):
        root=self.root/'mnist'
        root.mkdir(parents=True,exist_ok=True)
        (root/'logs').mkdir(exist_ok=True)
        names=['adam','adam-hd','adam-hdm','adamw','adamw-hd','adamw-hdm']
        jobs=[]
        c.check_manifest(root/'suite.json',dict(suite='mnist',jobs={n:['--method',n] for n in names},extra=[]))
        for name in names:
            output=root/name
            if c.read_json(output/'status.json').get('state')=='complete': continue
            log=root/'logs'/f'{name}.log'
            c.archive_incomplete(output,log)
            jobs.append(Job(name,[sys.executable,'-m','experiments.mnist.train','--method',name,'--output',str(output)],log))
        self.execute(jobs)
        for name in names:
            rows=metrics(root/name/'metrics.jsonl')
            if c.read_json(root/name/'status.json').get('state')!='complete' or not rows or rows[-1].get('epoch')!=100:
                raise RuntimeError(f'Incomplete MNIST {name}')
        plot(root)

    def full(self):
        args=self.settings('full250',250,2)
        args.output.mkdir(parents=True,exist_ok=True)
        c.check_manifest(args.output/'plan.json',{k:v for k,v in vars(args).items() if k not in ('gpus','output')})
        c.run_campaign(args)

    def report(self):
        training=[]
        for status in self.root.rglob('status.json'):
            if 'attempts' in status.parts or not (status.parent/'config.json').exists(): continue
            rows=metrics(status.parent/'metrics.jsonl')
            dev=[r for r in rows if r['step']>0 and 'validation_loss' in r]
            config=c.read_json(status.parent/'config.json')
            state=c.read_json(status)
            training.append(dict(path=str(status.parent.relative_to(self.root)),state=state,config=config,
                best=min(dev,key=lambda r:r['validation_loss'],default=None),last=rows[-1] if rows else None))
        c.write_json(self.root/'training-inventory.json',training)
        total_seconds=sum(r['last'].get('update_seconds',0) for r in training if r['last'])
        costs={}
        for run in training:
            if not run['last']: continue
            group='/'.join(run['path'].split('/')[:-1])
            cost=costs.setdefault(group,dict(trials=0,updates=0,recorded_update_seconds=0,aggregate_run_seconds=0))
            cost['trials']+=1
            cost['updates']+=run['last']['step']
            cost['recorded_update_seconds']+=run['last'].get('update_seconds',0)
            cost['aggregate_run_seconds']+=run['last']['seconds']
        summary=dict(stages=self.state['stages'],training_runs=len(training),
                     aggregate_recorded_update_seconds=total_seconds,
                     costs_by_phase=costs,
                     note='Update time excludes validation and checkpoint writes; MNIST has no update timer.')
        c.write_json(self.root/'summary.json',summary)
        lines=['# Llama reproduction results','',f'Updated: {self.state["updated_utc"]}','',
               '| Run | State | Best development loss | Best step | Final development loss | Final LR |',
               '| --- | --- | ---: | ---: | ---: | ---: |']
        for run in training:
            best,last=run['best'],run['last']
            if not best or not last: continue
            lines.append(f"| {run['path']} | {run['state']['state']} | {best['validation_loss']:.6f} | {best['step']} | {last.get('validation_loss',float('nan')):.6f} | {last['rates']['global']:.8g} |")
        lines.extend(['',f'Aggregate recorded training update time: {total_seconds/3600:.3f} GPU hours.',
            'Detailed evaluation counts and predictions are in sampled256/, aime1024/, and full250/evaluation/.',
            'Stage failures, if any, are recorded in status.json and events.jsonl.'])
        lines.extend(['','## Benchmark counts','','| Evaluation | Correct / total | Accuracy | Flexible GSM8K |',
                      '| --- | ---: | ---: | ---: |'])
        for folder in ('sampled256','aime1024','full250/evaluation'):
            for path in sorted((self.root/folder).glob('*/summary.json')):
                for task,score in c.read_json(path).get('tasks',{}).items():
                    flexible=f"{score['flexible_correct']}/{score['total']}" if 'flexible_correct' in score else '—'
                    lines.append(f"| {folder}/{path.parent.name}/{task} | {score['correct']}/{score['total']} | {100*score['accuracy']:.2f}% | {flexible} |")
        (self.root/'RESULTS.md').write_text('\n'.join(lines)+'\n')

    def run(self):
        stages=[
            ('pilot24',lambda:self.sweep('pilot24',24,4,[.0003,.001,.003,.01,.03],[.001,.01])),
            ('short40',lambda:self.sweep('short40',40,5,[.00003,.0001,.0003,.001,.003],[.0003,.001])),
            ('paired20',self.paired),('sampled256',self.evaluation),
            ('aime1024',lambda:self.evaluation(True)),('diagnostics',self.diagnostics),
            ('mnist',self.mnist),('paper120-grid',self.paper_grid),('paper120-beta',self.paper_beta),
            ('full250',self.full)]
        for name,work in stages:
            self.stage(name,work)
            self.report()
        self.state['state']='complete' if all(s['state']=='complete' for s in self.state['stages'].values()) else 'failed'
        self.save()
        self.report()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True)
    parser.add_argument('--model-revision',default='local')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--gpus',nargs='+',required=True)
    args=parser.parse_args()
    args.model=str(Path(args.model).resolve())
    args.output=args.output.resolve()
    if not Path(args.model,'model.safetensors').is_file(): parser.error('Expected a local 1B model.safetensors')
    if len(set(args.gpus))!=len(args.gpus): parser.error('GPU allocation must be distinct')
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'.orchestrator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def stop(signum,frame): raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,stop)
        run=Reproduction(args)
        c.check_manifest(args.output/'plan.json',dict(model=args.model,model_revision=args.model_revision,
            datasets=REVISIONS,training_microbatch=1,evaluation_batch=4,
            protocols=['Gemma pilot24 on Llama 1B','short40','paired20','sampled256','aime1024',
                       'teacher-forcing64','MNIST100','paper120','full250']))
        try:
            run.run()
        except BaseException as error:
            run.state.update(state='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
            run.save()
            raise


if __name__=='__main__':
    main()
