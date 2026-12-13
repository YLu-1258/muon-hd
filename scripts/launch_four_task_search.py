"""CPU-only --plan; resumable full-run queue for cosine and HD search efficiency."""
import argparse
import ast
from collections import deque
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
TASKS = ('gsm8k', 'math', 'mmlu', 'race')
SEEDS = (1, 2, 3)
FINE = (.0000625, .000125, .00025, .0005, .001, .002, .004)
COARSE = (.000125, .0005, .002)
COSINE = tuple(sorted(set(FINE) | {.0015, .001791}))
HD = (.0000625, *COARSE)
PREVIOUS = REPO/'runs/llama-review-followup-20261207'
OLD_COSINE = REPO/'runs/llama-review-cosine-transfer-20261207'
MODEL = str(Path(os.environ.get('MUON_MODEL', REPO/'Llama-3.2-checkpoints/Llama-3.2-1B')).expanduser().resolve())
REVISIONS = dict(gsm8k='740312add88f781978c0658806c59bc2815b9866',
                 math='21a5633873b6a120296cce3e2df9d5550074f4a3',
                 mmlu='c30699e8356da336a370243923dbaf21066bb9fe',
                 race='2fec9fd81f1dc971569a9b729c43f2f0e6436637')
TOTALS = dict(gsm8k=1319, math=5000, mmlu=14042, race=4934)
BRANCH = 'gemma-lr-sweep-benchmarks'


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def settings(task, seed, family, rate):
    return dict(model=MODEL, model_revision='local', task=task, dataset_revision=REVISIONS[task],
                seed=seed, split_seed=42, steps=120 if task == 'gsm8k' else 250, eval_every=2,
                batch_size=128, microbatch=1, validation_microbatch=4, val_size=256,
                max_length=1024, aux_lr=2e-5, granularity='global',
                prompt_format='plain' if task == 'gsm8k' else 'auto', warmup_steps=0,
                end_factor=0.0, save_best=True, checkpoint_dtype='bfloat16',
                mode='multiplicative' if family == 'hd' else 'fixed', lr=rate,
                beta=.75 if family == 'hd' else 0., schedule='cosine' if family == 'cosine' else 'constant',
                ns_steps=5, muon_momentum=.95, weight_decay=0.)


def training_command(cfg, output):
    command = [sys.executable, '-m', 'experiments.llama.train']
    for key, value in cfg.items():
        if key in ('ns_steps', 'muon_momentum', 'weight_decay'):
            continue  # Recorded implementation constants, not CLI options.
        command.append('--'+key.replace('_', '-'))
        if value is not True:
            command.append(str(value))
    return command + ['--output', str(output)]


def completed(path, cfg):
    actual = read(path/'config.json')
    if any(actual.get(k) != v for k, v in cfg.items()):
        return False
    if read(path/'status.json').get('state') != 'complete' or not (path/'best.pt').is_file():
        return False
    if not read(path/'sampling.json').get('position_sha256'):
        return False
    log = rows(path/'metrics.jsonl')
    if [r['step'] for r in log] != list(range(cfg['steps']+1)):
        return False
    validation = [r for r in log if 'validation_loss' in r]
    if [r['step'] for r in validation] != list(range(0, cfg['steps']+1, 2)):
        return False
    if not all(math.isfinite(r['validation_loss']) for r in validation):
        return False
    best = min(validation[1:], key=lambda r: r['validation_loss'])
    return read(path/'best.json') == {k: best[k] for k in ('step', 'validation_loss')}


def make_plan(root):
    existing = []
    for folder in (PREVIOUS/'core120', PREVIOUS/'cross250', OLD_COSINE/'training'):
        for file in folder.rglob('config.json'):
            if 'attempts' not in file.parts:
                existing.append((file.parent.resolve(), read(file)))
    candidates, commands = [], []
    # Interleave tasks and seeds; prioritize paired coarse searches before refinements.
    conditions = [(family, rate) for rate in COARSE for family in ('fixed', 'hd')]
    conditions += [('hd', .0000625)]
    conditions += [('cosine', rate) for rate in COSINE]
    conditions += [('fixed', rate) for rate in FINE if rate not in COARSE]
    for family, rate in conditions:
        for seed in SEEDS:
            for task in TASKS:
                cfg = settings(task, seed, family, rate)
                name = f'{task}/seed-{seed}/{family}-{rate:g}'
                sources = [p for p, c in existing if all(c.get(k) == v for k, v in cfg.items())]
                source = next((p for p in sources if completed(p, cfg)), None)
                path = source or root/'training'/name
                item = dict(name=name, task=task, seed=seed, family=family, rate=rate,
                            path=str(path), reused=source is not None, config=cfg)
                candidates.append(item)
                if source is None:
                    commands.append(dict(name=name, output=str(path), config=cfg,
                                         command=training_command(cfg, path), kind='training'))
    assert len(candidates) == 4*3*(len(FINE)+len(COSINE)+len(HD))
    assert len({c['name'] for c in candidates}) == len(candidates)
    assert set(COARSE) <= set(FINE) and set(COARSE) <= set(HD)
    priority = list(dict.fromkeys([*COARSE, .0000625, *COSINE]))
    rank = {c['name']: (priority.index(c['rate']), c['seed'], TASKS.index(c['task']),
                        ('fixed','hd','cosine').index(c['family'])) for c in candidates}
    candidates.sort(key=lambda c: rank[c['name']])
    commands.sort(key=lambda j: rank[j['name']])
    tree = ast.parse((REPO/'experiments/llama/train.py').read_text())
    supported = {a.value for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument'
                 for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)
                 and a.value.startswith('--')}
    for job in commands:
        unknown = {a for a in job['command'] if a.startswith('--')} - supported
        if unknown:
            raise ValueError(f'Unsupported training options: {unknown}')
    design = dict(tasks=TASKS, seeds=SEEDS, fine_fixed_rates=FINE, coarse_rates=COARSE,
                  hd_rates=HD, hd_beta=.75, cosine_peaks=COSINE,
                  training_budget=dict(gsm8k=120, math=250, mmlu=250, race=250),
                  selection='Minimum post-update validation CE per family and seed; never test-selected.',
                  quality=dict(primary_relative_validation_tolerance=.01, secondary=.05,
                               descriptive_test_accuracy_margin_percentage_points=1.),
                  cost='Charge all candidates, including reused runs, at measured GPU update time and logged run time. '
                       'Report official evaluation time separately and allocation time for all new attempts.',
                  low_start_reference=dict(gsm8k=[.00025,.0005], math=[.0005,.0005],
                                           mmlu=[.0005,.0005], race=[.0005,.0005]),
                  prior_information='Starts, grids, and beta .75 informed by earlier experiments. '
                                    'This tests an informed search, not zero-prior tuning.',
                  caveat='Full training horizons match the earlier study; no GPU smoke runs. '
                         'Boundary winners will be flagged rather than called globally optimal.',
                  total_candidates=len(candidates), new_training_runs=len(commands),
                  reused_training_runs=sum(c['reused'] for c in candidates))
    return dict(design=design, candidates=candidates, training_jobs=commands)


def event(root, **value):
    value['utc'] = datetime.now(timezone.utc).isoformat()
    with (root/'events.jsonl').open('a') as handle:
        handle.write(json.dumps(value)+'\n')
    print(json.dumps(value), flush=True)


def valid_eval(path, task):
    summary = read(path/'summary.json')
    score = summary.get('tasks', {}).get(task, {})
    if score.get('total') != TOTALS[task] or score.get('available') != TOTALS[task]:
        return False
    predictions = rows(path/f'{task}.jsonl')
    return ([r['index'] for r in predictions] == list(range(TOTALS[task])) and
            sum(r['correct'] for r in predictions) == score['correct'])


def queue(root, jobs, gpus, phase, *, after_training=None):
    after_training = after_training or {}
    def done(job):
        path = Path(job['output'])
        return completed(path, job['config']) if job.get('kind', phase) == 'training' else valid_eval(path, job['task'])
    pending = deque()
    active, failed = {}, []
    finished = 0
    for job in jobs:
        if not done(job):
            pending.append((job, 1))
            continue
        finished += 1
        if job['name'] in after_training:
            follow = after_training[job['name']]
            if done(follow):
                finished += 1
            else:
                pending.append((follow, 1))
    (root/'logs'/phase).mkdir(parents=True, exist_ok=True)
    last_status = 0
    try:
        while pending or active:
            for gpu, entry in list(active.items()):
                job, attempt, proc, started = entry
                code = proc.poll()
                if code is None:
                    continue
                elapsed = time.monotonic()-started
                ok = code == 0 and done(job)
                event(root, phase=job.get('kind', phase), job=job['name'], gpu=gpu, attempt=attempt,
                      state='complete' if ok else 'failed', returncode=code, gpu_allocated_seconds=elapsed)
                del active[gpu]
                if ok:
                    finished += 1
                    if job['name'] in after_training:
                        pending.appendleft((after_training[job['name']], 1))
                elif attempt < 2:
                    pending.append((job, attempt+1))
                else:
                    failed.append(job['name'])
            for gpu in gpus:
                if gpu in active or not pending:
                    continue
                job, attempt = pending.popleft()
                output = Path(job['output'])
                output.parent.mkdir(parents=True, exist_ok=True)
                if output.exists():
                    archive = root/'attempts'/job['name']/str(time.time_ns())
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    output.rename(archive)
                log = root/'logs'/phase/(job['name'].replace('/', '__')+f'-{time.time_ns()}.log')
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='1',
                           MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
                           MUON_DATA_CACHE=os.environ.get('MUON_DATA_CACHE', str(REPO/'.cache/tokenized-data-cache')))
                with log.open('w') as handle:
                    process = subprocess.Popen(job['command'], cwd=REPO, env=env,
                                               stdout=handle, stderr=subprocess.STDOUT)
                active[gpu] = job, attempt, process, time.monotonic()
                event(root, phase=job.get('kind', phase), job=job['name'], state='started', gpu=gpu,
                      attempt=attempt, pid=process.pid, log=str(log))
            if time.monotonic()-last_status > 5:
                write(root/'status.json', dict(state='running', phase=phase, pid=os.getpid(),
                      completed=finished, total=len(jobs)+len(after_training), queued=len(pending), failed=failed,
                      active={str(g): dict(name=e[0]['name'], pid=e[2].pid) for g,e in active.items()}))
                last_status = time.monotonic()
            time.sleep(.5)
    finally:
        for _, _, proc, _ in active.values():
            proc.terminate()
        for _, _, proc, _ in active.values():
            proc.wait()
    if failed:
        raise RuntimeError(f'{phase} failed: {failed}')


def select(root, plan):
    selections, jobs, unique = {}, [], {}
    streams = {}
    for candidate in plan['candidates']:
        path = Path(candidate['path'])
        if not completed(path, candidate['config']):
            raise RuntimeError(f'Incomplete candidate: {path}')
        split = read(path/'split.json')['indices']
        fingerprint = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
        streams.setdefault((candidate['task'], candidate['seed']), set()).add(
            (fingerprint, read(path/'sampling.json')['position_sha256']))
    assert all(len(v) == 1 for v in streams.values()), 'Unmatched training data streams'
    for task in TASKS:
        for seed in SEEDS:
            candidates = [c for c in plan['candidates'] if c['task'] == task and c['seed'] == seed]
            families = dict(fine_fixed=[c for c in candidates if c['family']=='fixed'],
                            coarse_fixed=[c for c in candidates if c['family']=='fixed' and c['rate'] in COARSE],
                            coarse_hd=[c for c in candidates if c['family']=='hd' and c['rate'] in COARSE],
                            cosine=[c for c in candidates if c['family']=='cosine'])
            for rate in (.0000625, .000125):
                families[f'low_hd_{rate:g}'] = [c for c in candidates if c['family']=='hd' and c['rate']==rate]
            for family, portfolio in families.items():
                chosen = min(portfolio, key=lambda c: read(Path(c['path'])/'best.json')['validation_loss'])
                key = f'{task}/seed-{seed}/{family}'
                path = chosen['path']
                if path not in unique:
                    output = root/'evaluation'/chosen['name']
                    unique[path] = str(output)
                    command = [sys.executable, '-m', 'experiments.llama.evaluate', '--checkpoint', path,
                               '--tasks', task, '--batch-size', '16', '--max-new-tokens', '512',
                               '--prompt-format', 'plain' if task == 'gsm8k' else 'auto', '--output', str(output)]
                    jobs.append(dict(name=chosen['name'], kind='evaluation', task=task,
                                     output=str(output), command=command))
                selections[key] = dict(candidate=chosen, evaluation=unique[path],
                                       portfolio=[c['name'] for c in portfolio])
    write(root/'evaluation-selection.json', selections)
    write(root/'evaluation-plan.json', jobs)
    return selections, jobs


def summarize(root, plan, selections):
    inventory, low = {}, {}
    for candidate in plan['candidates']:
        path = Path(candidate['path'])
        log = rows(path/'metrics.jsonl')
        inventory[candidate['name']] = dict(best=read(path/'best.json'), final=log[-1])
        if candidate['family'] == 'hd':
            initial, final = candidate['rate'], log[-1]['rates']['global']
            lo, hi = plan['design']['low_start_reference'][candidate['task']]
            def distance(rate):
                return max(math.log(lo/rate), math.log(rate/hi), 0.)
            low[candidate['name']] = dict(initial=initial, final=final, final_over_initial=final/initial,
                prior_fixed_target=[lo, hi], initial_log_distance=distance(initial),
                final_log_distance=distance(final), moved_closer=distance(final)<distance(initial),
                ever_within_10_percent=any(.9*lo <= r['rates']['global'] <= 1.1*hi for r in log),
                best_checkpoint_lr=log[read(path/'best.json')['step']]['rates']['global'])
    results = {}
    for name, selection in selections.items():
        item = selection['candidate']
        task = item['task']
        baseline = inventory[selections[f"{task}/seed-{item['seed']}/fine_fixed"]['candidate']['name']]['best']['validation_loss']
        best = inventory[item['name']]['best']['validation_loss']
        score = read(Path(selection['evaluation'])/'summary.json')['tasks'][task]
        baseline_eval = selections[f"{task}/seed-{item['seed']}/fine_fixed"]['evaluation']
        baseline_accuracy = read(Path(baseline_eval)/'summary.json')['tasks'][task]['accuracy']
        results[name] = dict(selected_lr=item['rate'], best_validation_loss=best,
            validation_ratio_to_fine_fixed=best/baseline, within_1_percent=best<=1.01*baseline,
            within_5_percent=best<=1.05*baseline, test_accuracy=score['accuracy'],
            test_delta_percentage_points=100*(score['accuracy']-baseline_accuracy),
            within_1_test_percentage_point=score['accuracy']>=baseline_accuracy-.01,
            candidate_count=len(selection['portfolio']),
            search_update_gpu_seconds=sum(inventory[n]['final']['update_seconds'] for n in selection['portfolio']),
            search_logged_run_gpu_seconds=sum(inventory[n]['final']['seconds'] for n in selection['portfolio']),
            official_evaluation_seconds=score['seconds'])
    write(root/'results.json', results)
    write(root/'low-start-trajectories.json', low)
    efficiency = {}
    for task in TASKS:
        for seed in SEEDS:
            prefix = f'{task}/seed-{seed}'
            hd, fine, coarse = (results[f'{prefix}/{family}']
                                for family in ('coarse_hd','fine_fixed','coarse_fixed'))
            ratio = hd['search_update_gpu_seconds']/fine['search_update_gpu_seconds']
            hd_total = hd['search_logged_run_gpu_seconds']+hd['official_evaluation_seconds']
            fine_total = fine['search_logged_run_gpu_seconds']+fine['official_evaluation_seconds']
            efficiency[prefix] = dict(update_gpu_time_ratio_hd_over_fine=ratio,
                run_plus_evaluation_gpu_time_ratio=hd_total/fine_total,
                validation_ratio_hd_over_coarse_fixed=hd['best_validation_loss']/coarse['best_validation_loss'],
                primary_quality_and_update_time_win=hd['within_1_percent'] and ratio<1,
                secondary_quality_and_update_time_win=hd['within_5_percent'] and ratio<1,
                primary_plus_test_margin=hd['within_1_percent'] and ratio<1 and hd['within_1_test_percentage_point'])
    write(root/'efficiency-verdict.json', efficiency)
    events = rows(root/'events.jsonl')
    write(root/'allocation-cost.json', dict(new_process_gpu_seconds=sum(e.get('gpu_allocated_seconds',0) for e in events),
        failed_process_gpu_seconds=sum(e.get('gpu_allocated_seconds',0) for e in events if e.get('state')=='failed'),
        note='Includes all recorded new attempts; scientific portfolio costs also charge reused runs.'))
    lines = ['# Four-task cosine and HD search results', '',
             'All candidates receive full training. Selection uses validation CE, never test accuracy. '
             'Means below are across three seeds; see results.json for paired results, timing, and quality targets.', '',
             '| Task | Search | Candidates/seed | Best validation CE | Test accuracy (%) | Search GPU hours (updates) | Within 1% / 5% CE |',
             '|---|---|---:|---:|---:|---:|---|']
    for task in TASKS:
        for family in ('fine_fixed','coarse_fixed','coarse_hd','cosine'):
            values = [results[f'{task}/seed-{s}/{family}'] for s in SEEDS]
            mean = lambda k: statistics.mean(v[k] for v in values)
            accuracy_sd = statistics.stdev(v['test_accuracy']*100 for v in values)
            lines.append(f"| {task.upper()} | {family} | {values[0]['candidate_count']} | {mean('best_validation_loss'):.5f} | "
                         f"{100*mean('test_accuracy'):.2f} ± {accuracy_sd:.2f} | {mean('search_update_gpu_seconds')/3600:.3f} | "
                         f"{sum(v['within_1_percent'] for v in values)}/3 / {sum(v['within_5_percent'] for v in values)}/3 |")
    lines += ['', '## Interpretation', '',
        'A smaller search only supports an efficiency claim if it reaches comparable quality. '
        'Compare coarse HD with both coarse fixed (same starts) and fine fixed. '
        'Beta 0.75 and all grids use prior information; no claim of eliminating prior tuning. '
        'Three seeds provide descriptive variation, not proof of statistical equivalence. '
        'Logged run GPU seconds include validation/checkpoint work; official evaluation time is reported separately.', '',
        *[f"{task.upper()}: coarse HD reached the 1% validation target with less update GPU time in "
          f"{sum(efficiency[f'{task}/seed-{s}']['primary_quality_and_update_time_win'] for s in SEEDS)}/3 seeds; "
          f"also retaining test accuracy within 1 percentage point in "
          f"{sum(efficiency[f'{task}/seed-{s}']['primary_plus_test_margin'] for s in SEEDS)}/3 seeds."
          for task in TASKS], '',
        '## Low-start adaptation', '',
        '| Run | Initial LR | Final LR | Final / initial | Closer to prior fixed target? |',
        '|---|---:|---:|---:|---|']
    for name, value in low.items():
        if value['initial'] <= .000125:
            lines.append(f"| {name} | {value['initial']:.7g} | {value['final']:.7g} | {value['final_over_initial']:.3f} | {value['moved_closer']} |")
    lines += ['', 'Grid-edge selections do not establish global optimality. See design.json and plan.json for the full protocol.']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def publish(root, plan):
    destination = REPO/'results'/root.name
    destination.mkdir(parents=True, exist_ok=True)
    for path in root.rglob('*'):
        if path.is_file() and path.suffix in ('.json','.jsonl','.log','.md','.py'):
            target = destination/path.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    # Preserve the source metrics/configs used when reusing historical trials.
    for c in plan['candidates']:
        if c['reused']:
            target = destination/'reused'/c['name']
            target.mkdir(parents=True, exist_ok=True)
            for name in ('config.json','metrics.jsonl','best.json','sampling.json','status.json','split.json'):
                shutil.copy2(Path(c['path'])/name, target/name)
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=REPO, text=True).strip()
    if git('branch','--show-current') != BRANCH or git('remote','get-url','origin') != 'https://github.com/YLu-1258/muon-hd.git':
        raise RuntimeError('Publication destination changed; results saved locally.')
    if git('diff','--cached','--name-only'):
        raise RuntimeError('Unrelated staged changes; results saved locally.')
    subprocess.run(['git','add',str(destination.relative_to(REPO))], cwd=REPO, check=True)
    if git('diff','--cached','--name-only'):
        subprocess.run(['git','commit','-m','Publish full four-task cosine and HD search results'], cwd=REPO, check=True)
    subprocess.run(['git','push','origin',BRANCH], cwd=REPO, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', nargs='+', default=['0'])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--publish', action='store_true',
                        help='Opt in to the original project-specific Git publication step')
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if len(args.gpus) != len(set(args.gpus)):
        parser.error('GPU identifiers must be distinct')
    with (root/'.launcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.plan:
            if (root/'plan.json').exists():
                raise RuntimeError('Existing plan is immutable; use --run to resume it.')
            plan = make_plan(root)
            write(root/'plan.json', plan)
            write(root/'design.json', plan['design'])
            write(root/'status.json', dict(state='planned', cpu_only=True))
            print(json.dumps(plan['design'], indent=2))
            return
        plan = read(root/'plan.json')
        if not plan:
            raise RuntimeError('Run --plan before --run')
        if plan['candidates'][0]['config']['model'] != MODEL or not Path(MODEL, 'config.json').is_file():
            parser.error('Set MUON_MODEL to the local model directory used for --plan with config.json present')
        snapshot = root/'source-snapshot'
        for name in ('scripts/launch_four_task_search.py','experiments/llama/train.py',
                     'experiments/llama/evaluate.py','experiments/llama/optim.py','experiments/llama/data.py',
                     'requirements.txt'):
            target = snapshot/name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists() and (REPO/name).exists():
                shutil.copy2(REPO/name, target)
        try:
            queue(root, plan['training_jobs'], args.gpus, 'training')
            selections, jobs = select(root, plan)
            queue(root, jobs, args.gpus, 'evaluation')
            summarize(root, plan, selections)
            write(root/'status.json', dict(state='complete', finished_utc=datetime.now(timezone.utc).isoformat()))
        except BaseException as error:
            write(root/'status.json', dict(state='failed', error=repr(error)))
            raise
        if not args.publish:
            return
        try:
            publish(root, plan)
            write(root/'publication.json', dict(state='pushed'))
        except Exception as error:
            write(root/'publication.json', dict(state='failed', error=repr(error)))
            raise


if __name__ == '__main__':
    main()
