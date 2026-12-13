"""Frozen confirmation runs and diagnostic controls for the four-task study."""
import argparse
import ast
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

from scripts import launch_four_task_search as study

PRIOR = study.REPO / 'runs/llama-four-task-search-20261209'
ROOT = study.REPO / 'runs/llama-submission-20261212'
START = .000125
BETA = (.1, .5)
RACE = [('fixed', START), ('hd', START), ('fixed', .00025), ('cosine', .0005)]


def evaluation(root, name, task, source):
    output = root/'evaluation'/name
    cmd = [sys.executable, '-m', 'experiments.llama.evaluate', '--checkpoint', str(source),
           '--tasks', task, '--batch-size', '16', '--max-new-tokens', '512', '--prompt-format',
           'plain' if task == 'gsm8k' else 'auto', '--output', str(output)]
    return dict(name='eval/'+name, output=str(output), command=cmd, kind='evaluation', task=task)


def verify_commands(jobs):
    flags = {}
    for job in jobs:
        module = job['command'][2]
        if module not in flags:
            tree = ast.parse((study.REPO/Path(*module.split('.')).with_suffix('.py')).read_text())
            flags[module] = {arg.value for call in ast.walk(tree) if isinstance(call, ast.Call)
                             and getattr(call.func, 'attr', '') == 'add_argument' for arg in call.args
                             if isinstance(arg, ast.Constant)}
        options = {x for x in job['command'] if x.startswith('--')}
        if options - flags[module] or options & {'--limit', '--smoke', '--train-size'}:
            raise ValueError(job['name'])
    if len({j['output'] for j in jobs}) != len(jobs) or len({j['name'] for j in jobs}) != len(jobs):
        raise ValueError('Duplicate jobs')


def make_plan(root, prior_root=PRIOR):
    prior_root = prior_root.resolve()
    prior = study.read(prior_root/'plan.json')
    choices = study.read(prior_root/'evaluation-selection.json')
    if not choices or not (prior_root/'results.json').is_file():
        raise ValueError('Complete the four-task search before planning the follow-up')
    previous = {Path(v['candidate']['path']).resolve():v['evaluation'] for v in choices.values()}
    for seed in study.SEEDS:
        folder = study.OLD_COSINE/f'evaluation/seed-{seed}/cosine-grid-selected'
        summary = study.read(folder/'summary.json')
        if summary:
            previous.setdefault(Path(summary['checkpoint']).resolve(), str(folder.resolve()))
    initial, training, following, cosine, donors = [], [], {}, {}, {}
    def score_control(candidate, name):
        checkpoint = Path(candidate['path']).resolve()
        task = candidate['task']
        if checkpoint in previous:
            path = Path(previous[checkpoint])
            if (not study.valid_eval(path, task) or
                    Path(study.read(path/'summary.json')['checkpoint']).resolve() != checkpoint):
                raise ValueError(f'Invalid prior evaluation at {path}')
            return str(path), True
        job = evaluation(root, name, task, checkpoint)
        initial.append(job)
        return job['output'], False

    def add(name, cfg):
        path = root/'training'/name
        job = dict(name=name, task=cfg['task'], kind='training', output=str(path),
                   config=cfg, command=study.training_command(cfg, path))
        training.append(job)
        following[name] = evaluation(root, name, cfg['task'], path)

    for seed in range(4, 9):
        for family, rate in RACE:
            add(f'race-confirm/seed-{seed}/{family}-{rate:g}', study.settings('race',seed,family,rate))
    for task in ('math', 'race', 'mmlu', 'gsm8k'):
        for seed in study.SEEDS:
            key = f'{task}/seed-{seed}'
            candidates = [c for c in prior['candidates'] if c['task']==task and c['seed']==seed
                          and c['family']=='cosine' and c['rate'] in study.COARSE]
            assert sorted(c['rate'] for c in candidates) == list(study.COARSE)
            for c in candidates:
                assert study.completed(Path(c['path']), study.settings(task,seed,'cosine',c['rate']))
            winner = min(candidates, key=lambda c: study.read(Path(c['path'])/'best.json')['validation_loss'])
            checkpoint = Path(winner['path'])
            path, reused = score_control(winner, 'coarse-cosine/'+key)
            cosine[key] = dict(checkpoint=str(checkpoint), evaluation=path, peak=winner['rate'],
                               candidates=[c['path'] for c in candidates], reused=reused)
            donor = choices[key+'/low_hd_0.000125']
            source = Path(donor['candidate']['path'])
            assert study.completed(source, study.settings(task,seed,'hd',START))
            assert study.valid_eval(Path(donor['evaluation']),task)
            last = study.rows(source/'metrics.jsonl')[-1]
            lr = last['rates']['global']
            assert math.isfinite(lr) and lr>0
            donors[key] = dict(checkpoint=str(source), evaluation=donor['evaluation'], rate=lr,
                               step=last['step'], start=START, beta=.75)
            add('restart/'+key,study.settings(task,seed,'fixed',lr))
    controls = {}
    for seed in study.SEEDS:
        # A new sweep need not select the fixed rate used by the sensitivity study.
        name = f'mmlu/seed-{seed}/fixed-{START:g}'
        control = next(c for c in prior['candidates'] if c['name']==name)
        assert study.completed(Path(control['path']), study.settings('mmlu',seed,'fixed',START))
        path, _ = score_control(control, f'mmlu-control/seed-{seed}')
        controls[str(seed)] = dict(candidate=control, evaluation=path)
        for beta in BETA:
            cfg = study.settings('mmlu',seed,'hd',START)
            cfg['beta'] = beta
            add(f'mmlu-beta/seed-{seed}/beta-{beta:g}',cfg)
    assert len(training) == len(following) == 38
    verify_commands(initial+training+list(following.values()))
    assert Path(study.MODEL,'config.json').is_file()
    return dict(training=training, initial=initial, following=following, cosine=cosine, donors=donors,
                prior=str(prior_root), controls=controls, model=study.MODEL, protocol=dict(
                    race='Seeds 4 through 8. Four frozen arms. Primary contrast HD vs fixed 0.000125. Report all paired differences separately from discovery seeds.',
                    restart='Seeds 1 through 3. Restart base weights with constant terminal LR from matched 0.000125 HD run. Charge donor separately.',
                    sensitivity='MMLU seeds 1 through 3. Compare beta 0.1 and 0.5 against 0.75 and constant 0.000125. Exploratory.',
                    cosine='Retrospective restriction of nine peaks to the three coarse rates, selected by validation loss only. Charge all three.',
                    evaluation='Best post-update validation CE, then full official tests. Keep all arms. Same fixed split and matched training examples within seed.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--prior', type=Path, default=PRIOR, help='Completed four-task run directory')
    parser.add_argument('--gpus', nargs='+', default=['0'])
    parser.add_argument('--publish', action='store_true',
                        help='Opt in to the original project-specific Git publication step')
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True,exist_ok=True)
    if len(set(args.gpus))!=len(args.gpus):
        parser.error('Duplicate device')
    with (root/'.launcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan = study.read(root/'plan.json')
        prior = args.prior.resolve()
        if args.plan:
            prepared = make_plan(root, prior)
            if plan and plan!=prepared:
                raise ValueError('Refusing to change the frozen plan')
            study.write(root/'plan.json',prepared)
            if not plan:
                study.write(root/'status.json',dict(state='planned',cpu_only=True))
            count = len(prepared['initial']) + len(prepared['following'])
            print(f'CPU plan verified. 38 full training jobs, {count} official evaluations.')
            print([j['name'] for j in prepared['initial']])
            return
        if not plan or plan!=make_plan(root, prior):
            raise ValueError('Recheck the frozen plan and inputs')
        for file in ('scripts/launch_submission_batch.py','scripts/launch_four_task_search.py',
                     'experiments/llama/train.py','experiments/llama/data.py','experiments/llama/evaluate.py',
                     'experiments/llama/optim.py','common/hd.py','common/log.py','vendor/muon/muon.py'):
            dst = root/'source-snapshot'/file
            dst.parent.mkdir(parents=True,exist_ok=True)
            if not dst.exists():
                shutil.copy2(study.REPO/file,dst)
        try:
            study.event(root,state='launch',pid=os.getpid(),gpus=args.gpus)
            study.queue(root, plan['initial']+plan['training'], args.gpus, 'submission',
                        after_training=plan['following'])
            study.write(root/'status.json',dict(state='reporting',pid=os.getpid()))
            subprocess.run([sys.executable,'-m','scripts.report_submission_batch',str(root)],
                           check=True,cwd=study.REPO)
            study.write(root/'status.json',dict(state='complete',training=len(plan['training']),
                        evaluations=len(plan['initial'])+len(plan['following']),
                        finished_utc=datetime.now(timezone.utc).isoformat()))
        except BaseException as error:
            study.write(root/'status.json',dict(state='failed',error=repr(error)))
            raise
        if not args.publish:
            return
        try:
            study.publish(root,dict(candidates=[]))
            study.write(root/'publication.json',dict(state='pushed'))
        except Exception as error:
            study.write(root/'publication.json',dict(state='failed',error=repr(error)))
            raise


if __name__=='__main__':
    main()
