"""Prioritize paper-ready GSM8K/schedule evidence before the Monday 6 p.m. deadline."""
import argparse
import fcntl
import signal
import sys
from pathlib import Path
from types import SimpleNamespace

from experiments.llama import campaign as c
from experiments.llama.cosine_transfer import CosineTransfer
from experiments.llama.reviewer import Reviewer, FINE_RATES, MULT_BETAS, ADD_BETAS, CROSS_TASKS, fixed_name, mult_name, core_conditions
from run import Job


class DeadlineReviewer(Reviewer):
    def priority_evaluations(self):
        aliases=c.read_json(self.root/'core-endpoint-provenance.json')
        plan={}
        for seed in self.args.seeds:
            base=self.root/'core120'/f'seed-{seed}'
            groups={'fixed':[fixed_name(r) for r in FINE_RATES],
                    'adaptive':[mult_name(b) for b in MULT_BETAS],
                    'additive':[f'add-{b:g}' for b in ADD_BETAS],
                    'schedule':[n for n in core_conditions() if n.startswith(('cosine','linear'))]}
            if self.args.smoke:
                groups={'fixed':['fixed-0.002'],'adaptive':['mult-0.75'],'schedule':['cosine-0.002']}
            for group,names in groups.items():
                candidates=[self.result(base/n) for n in names]
                candidates=[r for r in candidates if r and r['state']=='complete']
                if not candidates:
                    if group=='additive': continue
                    raise RuntimeError(f'No complete checkpoint for seed {seed}/{group}')
                chosen=min(candidates,key=lambda r:r['best']['validation_loss'])
                plan[f'gsm8k-seed-{seed}-{group}']=chosen['path']
            for role,path in [('beta75',f'core120/seed-{seed}/mult-0.75'),
                              ('matched-endpoint',aliases[str(seed)]['beta75']['path'])]:
                plan[f'gsm8k-seed-{seed}-{role}']=path
            if not self.args.smoke:
                plan[f'gsm8k-seed-{seed}-fixed-literal']=f'core120/seed-{seed}/fixed-0.00186'
        directory=self.root/'evaluation'
        (directory/'logs').mkdir(parents=True,exist_ok=True)
        c.check_manifest(directory/'priority-selection.json',plan)
        commands,jobs={},[]
        for name,path in plan.items():
            output=directory/name
            command=[sys.executable,'-m','experiments.llama.evaluate','--model',self.args.model,
                '--checkpoint',str(self.root/path),'--tasks','gsm8k','--batch-size','16',
                '--max-new-tokens','512','--prompt-format','plain','--output',str(output)]
            commands[name]=command
            if not self.args.smoke and c.eval_result(output,['gsm8k']) is None:
                log=directory/'logs'/f'{name}.log'
                c.archive_incomplete(output,log); jobs.append(Job(name,command,log))
        c.check_manifest(directory/'priority-plan.json',commands)
        self.execute(jobs)
        if not self.args.smoke and any(c.eval_result(directory/n,['gsm8k']) is None for n in plan):
            raise RuntimeError('Incomplete priority full-test evaluations')

    def cosine_extension(self):
        directory=self.args.cosine_output.resolve()
        directory.mkdir(parents=True,exist_ok=True)
        with (directory/'.orchestrator.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            args=SimpleNamespace(**vars(self.args))
            args.output=directory; args.previous=self.root
            runner=CosineTransfer(args); runner.previous=self.root
            runner.run()
            if runner.state['state']!='complete': raise RuntimeError('Cosine extension incomplete')

    def run(self):
        priority=[('core120',self.core),('core-endpoints',self.core_endpoints),
                  ('priority-evaluation',self.priority_evaluations),
                  ('cosine-extension',self.cosine_extension),('overhead',self.overhead)]
        remainder=[('math-budget-probe',self.math_budget_probe),('fine-discovery',self.fine_and_historical),
                   ('cross250',self.cross),('cross-endpoints',self.cross_endpoints),('evaluation',self.evaluations)]
        for name,work in priority+([] if self.args.priority_only else remainder):
            self.stage(name,work)
            try: self.publish()
            except Exception as error: self.event(report_error=str(error))
        self.stage('report',self.publish)
        self.state['state']='complete' if all(s['state']=='complete' for s in self.state['stages'].values()) else 'failed'
        self.save()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--cosine-output',type=Path,required=True)
    p.add_argument('--gpus',nargs='+',default=[str(i) for i in range(10)])
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--priority-only',action='store_true',help='Synthetic smoke only')
    args=p.parse_args()
    if args.priority_only and not args.smoke: p.error('--priority-only is smoke-only; preserve all authorized work')
    args.model=str(Path(args.model).resolve());args.output=args.output.resolve();args.previous=args.previous.resolve()
    args.seeds=[1] if args.smoke else [1,2,3]
    if args.smoke: args.gpus=['']
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'.orchestrator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def stop(signum,frame): raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,stop)
        runner=DeadlineReviewer(args);runner.previous=args.previous
        runner.cross_tasks=['math'] if args.smoke else list(CROSS_TASKS)
        c.check_manifest(args.output/'deadline-priority.json',dict(
            deadline='2026-12-07T18:00:00-08:00',cosine_output=str(args.cosine_output.resolve()),
            change='Execution order only; all original conditions, budgets, and selection criteria retained',
            priority=['core120','core-endpoints','priority-evaluation','cosine-extension','overhead'],
            remainder=['math-budget-probe','fine-discovery','cross250','cross-endpoints','evaluation'],
            smoke=args.smoke))
        runner.event(deadline_priority=True,deadline_pacific='December 7, 6 p.m.')
        try: runner.run()
        except BaseException as error:
            runner.state.update(state='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
            runner.save(); raise


if __name__=='__main__': main()
