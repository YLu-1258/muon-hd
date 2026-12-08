"""Resumable, predeclared reviewer-follow-up experiments for Llama 3.2 1B."""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from experiments.llama import campaign as c
from experiments.llama.data import REVISIONS
from experiments.llama.reproduce import Reproduction
from report import metrics
from run import Job, execute_jobs

FINE_RATES = (.00025, .0005, .001, .0015, .001791, .00186, .002)
SEARCH_RATES = (.0005, .001, .0015, .001791, .002)
MULT_BETAS = (.02, .1, .5, .75, .95)
ADD_BETAS = (1e-6, 1e-5, 1e-4, .001)
CROSS_RATES = (.0005, .001, .00125, .0015, .00175)
CROSS_TASKS = ('math', 'mmlu', 'race')


def fixed_name(rate):
    return f'fixed-{rate:g}'


def mult_name(beta):
    return f'mult-{beta:g}'


def core_conditions(smoke=False):
    if smoke:
        return {'fixed-0.002':['--mode','fixed','--lr','.002'],
                'mult-0.75':['--mode','multiplicative','--lr','.002','--beta','.75'],
                'cosine-0.002':['--mode','fixed','--lr','.002','--schedule','cosine']}
    result = {fixed_name(rate):['--mode','fixed','--lr',str(rate)] for rate in FINE_RATES}
    result.update({mult_name(beta):['--mode','multiplicative','--lr','.002','--beta',str(beta)] for beta in MULT_BETAS})
    result.update({f'add-{beta:g}':['--mode','additive','--lr','.002','--beta',str(beta)] for beta in ADD_BETAS})
    result.update({f'{kind}-{rate:g}':['--mode','fixed','--lr',str(rate),'--schedule',kind]
                   for kind in ('cosine','linear') for rate in (.002,.001)})
    result['cosine-warmup12']=['--mode','fixed','--lr','.002','--schedule','cosine','--warmup-steps','12']
    return result


class Reviewer(Reproduction):
    def spec(self, name, task, seed, steps, options, every=2):
        return dict(name=name,task=task,seed=seed,steps=4 if self.args.smoke else steps,
                    every=2 if self.args.smoke else every,options=options)

    def command(self, spec, output):
        command=[sys.executable,'-m','experiments.llama.train','--model',self.args.model,
            '--model-revision','local','--task',spec['task'],'--dataset-revision',REVISIONS[spec['task']],
            '--seed',str(spec['seed']),'--split-seed','42','--steps',str(spec['steps']),
            '--eval-every',str(spec['every']),'--batch-size','128','--microbatch','1',
            '--validation-microbatch','4','--val-size','256','--max-length','1024',
            '--aux-lr','2e-5','--granularity','global','--prompt-format','plain' if spec['task']=='gsm8k' else 'auto',
            '--schedule','constant','--warmup-steps','0','--end-factor','0',
            '--save-best','--checkpoint-dtype','bfloat16',*spec['options'],'--output',str(output)]
        if self.args.smoke:
            command.extend(['--smoke','--device','cpu','--batch-size','4','--warmup-steps','0'])
        return command

    def result(self, path, steps=None, every=None):
        path=Path(path)
        config=c.read_json(path/'config.json')
        if not config: return None
        args=SimpleNamespace(output=self.root,steps=steps or config['steps'],eval_every=every or config['eval_every'])
        result=c.trial_result(path,args)
        if result is not None:
            result['config']=config
            result['sampling']=c.read_json(path/'sampling.json')
        return result

    def training(self, phase, specs, gpus=None):
        directory=self.root/phase
        logs=directory/'logs'
        logs.mkdir(parents=True,exist_ok=True)
        commands={s['name']:self.command(s,directory/s['name']) for s in specs}
        c.check_manifest(directory/'plan.json',dict(specs=specs,commands=commands))
        jobs=[]
        for spec in specs:
            output=directory/spec['name']
            log=logs/(spec['name'].replace('/','__')+'.log')
            output.parent.mkdir(parents=True,exist_ok=True)
            if self.result(output,spec['steps'],spec['every']) is None:
                c.archive_incomplete(output,log)
                jobs.append(Job(spec['name'],commands[spec['name']],log))
        for job in jobs: self.event(stage=phase,job=job.name,command=job.command,log=str(job.log))
        execute_jobs(jobs,gpus or self.args.gpus)
        results={s['name']:self.result(directory/s['name'],s['steps'],s['every']) for s in specs}
        c.write_json(directory/'results.json',results)
        missing=[name for name,result in results.items() if result is None]
        if missing: raise RuntimeError(f'{phase}: incomplete jobs {missing}')
        groups={}
        for result in results.values():
            if result['state']!='complete': continue
            cfg=result['config']
            group=(cfg['task'],cfg['seed'],cfg['steps'])
            groups.setdefault(group,set()).add((result['split_sha256'],result['sampling'].get('position_sha256')))
        if any(len(values)!=1 for values in groups.values()):
            raise RuntimeError(f'Mismatched splits or sampled batches in {phase}')
        return results

    def core(self):
        conditions=core_conditions(self.args.smoke)
        # Put the principal paired comparisons on the first GPU wave.
        first=['fixed-0.002','mult-0.75','fixed-0.00186','fixed-0.001791']
        order=[n for n in first if n in conditions]+[n for n in conditions if n not in first]
        specs=[self.spec(f'seed-{seed}/{name}','gsm8k',seed,120,conditions[name])
               for name in order for seed in self.args.seeds]
        self.training('core120',specs)

    def core_endpoints(self):
        specs=[]
        aliases={}
        for seed in self.args.seeds:
            names=[mult_name(beta) for beta in (MULT_BETAS if not self.args.smoke else [.75])]
            trials=[self.result(self.root/'core120'/f'seed-{seed}'/name) for name in names]
            complete=[r for r in trials if r and r['state']=='complete']
            if not complete: raise RuntimeError(f'No complete adaptive run at seed {seed}')
            sources={'beta75':self.result(self.root/'core120'/f'seed-{seed}/mult-0.75'),
                     'best_dev':min(complete,key=lambda r:r['best']['validation_loss']),
                     'best_final':min(complete,key=lambda r:r['last']['validation_loss'])}
            aliases[str(seed)]={}
            used=set()
            for role,source in sources.items():
                if source is None or source['state']!='complete':
                    raise RuntimeError(f'Endpoint source {seed}/{role} did not complete')
                name=f"seed-{seed}/from-{Path(source['path']).name}"
                rate=float(f"{source['last']['rates']['global']:.8g}")
                aliases[str(seed)][role]=dict(path=f'core-endpoints/{name}',source=source['path'],rate=rate)
                if name not in used:
                    specs.append(self.spec(name,'gsm8k',seed,120,['--mode','fixed','--lr',str(rate)]))
                    used.add(name)
        c.check_manifest(self.root/'core-endpoint-provenance.json',aliases)
        self.training('core-endpoints',specs)

    def fine_and_historical(self):
        specs=[]
        if not self.args.smoke:
            paper=self.previous/'paper120/gsm8k/beta/beta-0.75'
            endpoint=metrics(paper/'metrics.jsonl')[-1]['rates']['global']
            for name,rate in [('reviewer-literal',.001791),('replication-beta75-endpoint',endpoint)]:
                specs.append(self.spec(f'gsm8k/{name}','gsm8k',0,120,['--mode','fixed','--lr',str(rate)],10))
        old=c.read_json(self.previous/'full250/summary.json')
        for task in self.cross_tasks:
            for rate in (CROSS_RATES if not self.args.smoke else [.001]):
                specs.append(self.spec(f'{task}/{fixed_name(rate)}',task,0,250,['--mode','fixed','--lr',str(rate)]))
        for task in (['gsm8k',*self.cross_tasks] if not self.args.smoke else self.cross_tasks):
            selected=old['selections'][task]['hd']
            rate=float(f"{selected['last']['rates']['global']:.8g}")
            specs.append(self.spec(f'{task}/winning-beta-endpoint',task,0,250,['--mode','fixed','--lr',str(rate)]))
        self.training('fine-discovery',specs)

    def cross(self):
        old=c.read_json(self.previous/'full250/summary.json')
        specs=[]
        provenance={}
        for task in self.cross_tasks:
            paths=[*list((self.root/'fine-discovery'/task).glob('fixed-*'))]
            candidates=[self.result(p) for p in paths]
            candidates=[r for r in candidates if r and r['state']=='complete']
            prior=old['selections'][task]['fixed']
            candidates.append(dict(path=str(self.previous/'full250'/prior['path']),
                                   initial_lr=prior['initial_lr'],best=prior['best']))
            # The prior best fixed already includes the coarse grid and beta-0.5 endpoint.
            fixed=min(candidates,key=lambda r:r['best']['validation_loss'])
            adaptive=old['selections'][task]['hd']
            provenance[task]=dict(fixed_source=fixed['path'],fixed_lr=fixed['initial_lr'],
                                  beta=adaptive['beta'],adaptive_source=str(self.previous/'full250'/adaptive['path']))
            conditions={'fixed-selected':['--mode','fixed','--lr',str(fixed['initial_lr'])],
                        'hd-selected':['--mode','multiplicative','--lr','.002','--beta',str(adaptive['beta'])],
                        'cosine-0.002':['--mode','fixed','--lr','.002','--schedule','cosine']}
            for name,options in conditions.items():
                for seed in self.args.seeds:
                    specs.append(self.spec(f'{task}/seed-{seed}/{name}',task,seed,250,options))
        c.check_manifest(self.root/'cross-selection.json',provenance)
        self.training('cross250',specs)

    def cross_endpoints(self):
        specs=[]
        sources={}
        for task in self.cross_tasks:
            for seed in self.args.seeds:
                path=self.root/'cross250'/task/f'seed-{seed}/hd-selected'
                trial=self.result(path)
                if not trial or trial['state']!='complete': raise RuntimeError(f'Incomplete endpoint donor {path}')
                rate=float(f"{trial['last']['rates']['global']:.8g}")
                name=f'{task}/seed-{seed}/matched-endpoint'
                sources[name]=dict(source=str(path.relative_to(self.root)),rate=rate)
                specs.append(self.spec(name,task,seed,250,['--mode','fixed','--lr',str(rate)]))
        c.check_manifest(self.root/'cross-endpoint-provenance.json',sources)
        self.training('cross-endpoints',specs)

    def overhead(self):
        if self.args.smoke: return
        methods=[('fixed',['--mode','fixed','--lr','.002']),
                 ('multiplicative',['--mode','multiplicative','--lr','.002','--beta','.75']),
                 ('additive',['--mode','additive','--lr','.002','--beta','1e-5'])]
        specs=[]
        for rep in range(3):
            for name,options in methods[rep:]+methods[:rep]:
                specs.append(self.spec(f'rep-{rep}/{name}','gsm8k',1,8,options,every=8))
        # One GPU and serial rotated order for the timing comparison.
        self.training('overhead',specs,gpus=[self.args.gpus[-1]])

    def math_budget_probe(self):
        if self.args.smoke: return
        import random
        old=c.read_json(self.previous/'full250/summary.json')
        directory=self.root/'math-budget-probe'
        (directory/'logs').mkdir(parents=True,exist_ok=True)
        ids=sorted(random.Random(17).sample(range(5000),256))
        jobs=[]
        commands={}
        for role in ('base','fixed','hd'):
            output=directory/role
            command=[sys.executable,'-m','experiments.llama.evaluate','--model',self.args.model,
                     '--tasks','math','--limit','256','--seed','17','--batch-size','4',
                     '--max-new-tokens','1024','--output',str(output)]
            if role!='base':
                command.extend(['--checkpoint',str(self.previous/'full250'/old['selections']['math'][role]['path'])])
            commands[role]=command
            if ([r['index'] for r in metrics(output/'math.jsonl')]!=ids
                    or c.read_json(output/'summary.json').get('tasks',{}).get('math',{}).get('total')!=256):
                log=directory/'logs'/f'{role}.log'
                c.archive_incomplete(output,log)
                jobs.append(Job(role,command,log))
        c.check_manifest(directory/'plan.json',commands)
        self.execute(jobs)
        result={}
        for role in ('base','fixed','hd'):
            new=metrics(directory/role/'math.jsonl')
            if [r['index'] for r in new]!=ids: raise RuntimeError('Incomplete matched MATH budget probe')
            prior={r['index']:r for r in metrics(self.previous/f'full250/evaluation/math-{role}/math.jsonl')}
            result[role]=dict(total=256,correct_512=sum(prior[i]['correct'] for i in ids),
                correct_1024=sum(r['correct'] for r in new),
                gained=sum(r['correct'] and not prior[r['index']]['correct'] for r in new),
                lost=sum(not r['correct'] and prior[r['index']]['correct'] for r in new))
        c.write_json(directory/'comparison.json',dict(results=result,
            note='Same old selected checkpoints and same 256 questions. Diagnostic generation-budget comparison; not a full-test score.'))

    def evaluations(self):
        aliases=c.read_json(self.root/'core-endpoint-provenance.json')
        plan={}
        for seed in self.args.seeds:
            base=self.root/'core120'/f'seed-{seed}'
            groups={'fixed':[fixed_name(r) for r in FINE_RATES],
                    'adaptive':[mult_name(b) for b in MULT_BETAS],
                    'additive':[f'add-{b:g}' for b in ADD_BETAS],
                    'schedule':[n for n in core_conditions() if n.startswith(('cosine','linear'))]}
            if self.args.smoke: groups={'fixed':['fixed-0.002'],'adaptive':['mult-0.75'],'schedule':['cosine-0.002']}
            for group,names in groups.items():
                candidates=[self.result(base/n) for n in names]
                candidates=[r for r in candidates if r and r['state']=='complete']
                if not candidates:
                    if group=='additive': continue
                    raise RuntimeError(f'No checkpoint for {seed}/{group}')
                chosen=min(candidates,key=lambda r:r['best']['validation_loss'])
                plan[f'gsm8k-seed-{seed}-{group}']=dict(tasks=['gsm8k'],checkpoint=chosen['path'])
            for role,path in [('beta75',f'core120/seed-{seed}/mult-0.75'),
                              ('matched-endpoint',aliases[str(seed)]['beta75']['path'])]:
                plan[f'gsm8k-seed-{seed}-{role}']=dict(tasks=['gsm8k'],checkpoint=path)
            if not self.args.smoke:
                plan[f'gsm8k-seed-{seed}-fixed-literal']=dict(tasks=['gsm8k'],checkpoint=f'core120/seed-{seed}/fixed-0.00186')
        for task in self.cross_tasks:
            for seed in self.args.seeds:
                for name in ['fixed-selected','hd-selected','cosine-0.002','matched-endpoint']:
                    phase='cross-endpoints' if name=='matched-endpoint' else 'cross250'
                    path=f'{phase}/{task}/seed-{seed}/{name}'
                    plan[f'{task}-seed-{seed}-{name}']=dict(tasks=[task],checkpoint=path)
                    if task=='math':
                        plan[f'aime-seed-{seed}-{name}']=dict(tasks=['aime24','aime25'],checkpoint=path)
        if not self.args.smoke:
            for spec in c.read_json(self.root/'fine-discovery/plan.json')['specs']:
                if spec['name'].endswith(('winning-beta-endpoint','reviewer-literal','replication-beta75-endpoint')):
                    plan['historical-'+spec['name'].replace('/','-')]=dict(tasks=[spec['task']],checkpoint='fine-discovery/'+spec['name'])
        directory=self.root/'evaluation'
        (directory/'logs').mkdir(parents=True,exist_ok=True)
        c.check_manifest(directory/'selection.json',plan)
        commands={}
        pending=[]
        for name,selection in plan.items():
            output=directory/name
            tasks=selection['tasks']
            command=[sys.executable,'-m','experiments.llama.evaluate','--model',self.args.model,
                     '--checkpoint',str(self.root/selection['checkpoint']),'--tasks',*tasks,
                     '--batch-size','16','--max-new-tokens','1024' if tasks[0].startswith('aime') else '512',
                     '--prompt-format','plain' if tasks==['gsm8k'] else 'auto','--output',str(output)]
            commands[name]=command
            if self.args.smoke: continue
            if c.eval_result(output,tasks) is None:
                log=directory/'logs'/f'{name}.log'
                c.archive_incomplete(output,log)
                pending.append(Job(name,command,log))
        c.check_manifest(directory/'plan.json',commands)
        if self.args.smoke: return
        self.execute(pending)
        incomplete=[name for name,s in plan.items() if c.eval_result(directory/name,s['tasks']) is None]
        if incomplete: raise RuntimeError(f'Incomplete full-test evaluations: {incomplete}')

    def publish(self):
        from experiments.llama.reviewer_report import write_report
        write_report(self.root,self.args.smoke)

    def run(self):
        for name,work in [('core120',self.core),('core-endpoints',self.core_endpoints),
                          ('math-budget-probe',self.math_budget_probe),
                          ('fine-discovery',self.fine_and_historical),('cross250',self.cross),
                          ('cross-endpoints',self.cross_endpoints),('evaluation',self.evaluations),
                          ('overhead',self.overhead)]:
            self.stage(name,work)
            try: self.publish()
            except Exception as error:
                self.event(report_error=str(error))
        self.stage('report',self.publish)
        self.state['state']='complete' if all(s['state']=='complete' for s in self.state['stages'].values()) else 'failed'
        self.save()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--previous',type=Path,default=Path('runs/llama-reproduction-20261206-experiments'))
    parser.add_argument('--gpus',nargs='+',default=[str(i) for i in range(10)])
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    args.model=str(Path(args.model).resolve())
    args.output=args.output.resolve()
    args.previous=args.previous.resolve()
    args.seeds=[1] if args.smoke else [1,2,3]
    if args.smoke: args.gpus=['']
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'.orchestrator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def stop(signum,frame): raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,stop)
        runner=Reviewer(args)
        runner.previous=args.previous
        runner.cross_tasks=['math'] if args.smoke else list(CROSS_TASKS)
        design=dict(model=args.model,previous=str(args.previous),seeds=args.seeds,split_seed=42,
                    smoke=args.smoke,core_conditions=core_conditions(args.smoke),fine_rates=list(CROSS_RATES),
                    search=dict(fixed=[fixed_name(r) for r in SEARCH_RATES],adaptive=[mult_name(b) for b in MULT_BETAS],
                        updates_per_candidate=120,candidates_per_family=5,budget_per_family=600,
                        selection='best post-update development CE; report final CE independently',
                        prior_information='Candidate sets are informed by completed seed-0 experiments, not blind tuning.'),
                    endpoint_selection='Always beta .75, plus best-development and best-final donors; charge discovery separately',
                    cross_selection='Freeze fixed rate and adaptive beta using seed 0 before evaluating seeds 1,2,3',
                    evaluation='Full official test; batch 16; 512 generated tokens; AIME 1024; never select with test scores')
        c.check_manifest(args.output/'design.json',design)
        try: runner.run()
        except BaseException as error:
            runner.state.update(state='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
            runner.save()
            raise


if __name__=='__main__':
    main()
