"""Learn a cosine peak from a fixed-length HD pilot; separate follow-up campaign."""
import argparse
import fcntl
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from experiments.llama import campaign as c
from experiments.llama.reviewer import Reviewer, SEARCH_RATES
from experiments.llama.reviewer_report import inspect, stats
from report import metrics
from run import Job


def pilot_point(path, step):
    point = next((r for r in metrics(path / 'metrics.jsonl') if r['step'] == step), None)
    if point is None or not math.isfinite(point['rates']['global']) or point['rates']['global'] <= 0:
        raise ValueError(f'No positive finite rate at update {step}: {path}')
    return point


class CosineTransfer(Reviewer):
    def result(self, path, steps=None, every=None):
        path = Path(path)
        config = c.read_json(path/'config.json')
        if not config: return None
        result = c.trial_result(path, SimpleNamespace(output=path.parent,
            steps=steps or config['steps'], eval_every=every or config['eval_every']))
        if result is not None:
            result.update(path=str(path), config=config, sampling=c.read_json(path/'sampling.json'))
        return result

    def prepare(self):
        specs, sources, portfolios = [], {}, {}
        for seed in self.args.seeds:
            donor = self.previous / 'core120' / f'seed-{seed}' / 'mult-0.75'
            if c.read_json(donor / 'status.json').get('state') != 'complete':
                raise RuntimeError(f'Incomplete donor: {donor}')
            candidates = {}
            for rate in SEARCH_RATES:
                name = f'cosine-{rate:g}'
                reference = self.previous / 'core120' / f'seed-{seed}' / name
                if self.result(reference) is None:
                    reference = self.root / 'training' / f'seed-{seed}' / name
                    specs.append(self.spec(f'seed-{seed}/{name}', 'gsm8k', seed, 120,
                        ['--mode','fixed','--lr',str(rate),'--schedule','cosine']))
                candidates[name] = str(reference)
            portfolios[str(seed)] = candidates
            for length in ([2, 4] if self.args.smoke else [20, 120]):
                point = pilot_point(donor, length)
                rate = point['rates']['global']
                for schedule in (['cosine', 'constant'] if length == (2 if self.args.smoke else 20) else ['cosine']):
                    name = f'seed-{seed}/learn{length}-{schedule}'
                    sources[name] = dict(donor=str(donor), pilot_updates=length,
                        pilot_update_seconds=point['update_seconds'], pilot_run_seconds=point['seconds'],
                        learned_rate=rate, schedule=schedule)
                    specs.append(self.spec(name, 'gsm8k', seed, 120,
                        ['--mode','fixed','--lr',str(rate),'--schedule',schedule]))
        c.check_manifest(self.root / 'pilot-provenance.json', sources)
        c.check_manifest(self.root / 'cosine-portfolios.json', portfolios)
        self.training('training', specs)
        # Verify that reused baselines and newly run refits see identical data.
        for seed, candidates in portfolios.items():
            paths = [Path(p) for p in candidates.values()]
            paths += [self.root/'training'/n for n in sources if n.startswith(f'seed-{seed}/')]
            fingerprints = {(self.result(p)['split_sha256'], self.result(p)['sampling']['position_sha256'])
                            for p in paths if self.result(p) and self.result(p)['state'] == 'complete'}
            if len(fingerprints) != 1:
                raise RuntimeError(f'Unmatched data streams at seed {seed}')

    def selections(self):
        choices = {name: str(self.root/'training'/name)
                   for name in c.read_json(self.root/'pilot-provenance.json')}
        for seed, paths in c.read_json(self.root/'cosine-portfolios.json').items():
            candidates = [(path, inspect(Path(path))) for path in paths.values()]
            candidates = [(p, r) for p, r in candidates if r and r['state']['state'] == 'complete']
            if len(candidates) != 5:
                raise RuntimeError(f'Cosine grid incomplete at seed {seed}')
            choices[f'seed-{seed}/cosine-grid-selected'] = min(candidates, key=lambda p: p[1]['best']['validation_loss'])[0]
        c.check_manifest(self.root/'evaluation-selection.json', choices)
        return choices

    def evaluations(self):
        choices = self.selections()
        directory = self.root/'evaluation'
        (directory/'logs').mkdir(parents=True, exist_ok=True)
        commands, jobs = {}, []
        for name, checkpoint in choices.items():
            output = directory/name
            output.parent.mkdir(parents=True, exist_ok=True)
            command = [sys.executable,'-m','experiments.llama.evaluate','--model',self.args.model,
                '--checkpoint',checkpoint,'--tasks','gsm8k','--batch-size','16','--max-new-tokens','512',
                '--prompt-format','plain','--output',str(output)]
            commands[name] = command
            if not self.args.smoke and c.eval_result(output, ['gsm8k']) is None:
                log = directory/'logs'/(name.replace('/', '__')+'.log')
                c.archive_incomplete(output, log)
                jobs.append(Job(name, command, log))
        c.check_manifest(directory/'plan.json', commands)
        self.execute(jobs)
        if not self.args.smoke and any(c.eval_result(directory/n, ['gsm8k']) is None for n in choices):
            raise RuntimeError('Incomplete full-test evaluation')

    def publish(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        sources = c.read_json(self.root/'pilot-provenance.json')
        portfolios = c.read_json(self.root/'cosine-portfolios.json')
        audit, grouped, differences = {}, {}, {}
        choices = self.selections()
        fig, axes = plt.subplots(1, 3, figsize=(16, 4), layout='constrained')
        for seed in self.args.seeds:
            grid = [inspect(Path(p)) for p in portfolios[str(seed)].values()]
            baseline = min(r['best']['validation_loss'] for r in grid)
            entry = dict(grid_best_loss=baseline, grid_updates=sum(r['config']['steps'] for r in grid),
                         grid_update_seconds=sum(r['last']['update_seconds'] for r in grid), pipelines={})
            frontier = []
            for step in range(2, (4 if self.args.smoke else 120)+1, 2):
                points = [next(row for row in r['rows'] if row['step']==step) for r in grid]
                frontier.append(dict(updates=5*step, update_seconds=sum(p['update_seconds'] for p in points),
                    best_loss=min(row['validation_loss'] for r in grid for row in r['rows']
                                  if 0 < row['step'] <= step and 'validation_loss' in row)))
            entry['grid_frontier'] = frontier
            for name, path in choices.items():
                if not name.startswith(f'seed-{seed}/'): continue
                trial = inspect(Path(path))
                role = name.split('/')[-1]
                grouped.setdefault(role, []).append(trial['best']['validation_loss'])
                differences.setdefault(role, []).append(trial['best']['validation_loss']-baseline)
                for axis, field in zip(axes, ['train_loss','validation_loss','rates']):
                    points = [r for r in trial['rows'] if r['step']>0 and field in r]
                    axis.plot([r['step'] for r in points],
                        [r[field]['global'] if field=='rates' else r[field] for r in points],
                        label=f'{role}, seed {seed}', alpha=.7)
                if name not in sources: continue
                source = sources[name]
                discovery = source['pilot_updates']
                entry['pipelines'][role] = dict(**source,
                    total_updates=discovery+trial['config']['steps'], best_loss=trial['best']['validation_loss'],
                    total_update_seconds=source['pilot_update_seconds']+trial['last']['update_seconds'],
                    targets={str(t): next((dict(updates=discovery+r['step'],
                        update_seconds=source['pilot_update_seconds']+r['update_seconds'])
                        for r in trial['rows'] if r['step']>0 and 'validation_loss' in r
                        and r['validation_loss']<=baseline*(1+t)), None) for t in (.01,.05)})
            audit[str(seed)] = entry
        for axis, title in zip(axes, ['Training CE','Development CE','Applied Muon LR']):
            axis.set(title=title, xlabel='Refit update'); axis.grid(alpha=.2)
        axes[0].legend(fontsize=6)
        fig.savefig(self.root/'training-curves.png', dpi=160); plt.close(fig)
        accuracy = {n:c.eval_result(self.root/'evaluation'/n,['gsm8k']) for n in choices}
        result = dict(seeds=audit, best_loss={k:stats(v) for k,v in grouped.items()},
            paired_loss_minus_grid={k:stats(v) for k,v in differences.items()}, evaluation=accuracy,
            caveats=['Pilot prefix cost is a simulated early-stop policy; the donor was actually run for 120 updates.',
                'Beta .75 and initial LR .002 were informed by prior experiments; no claim of zero prior tuning.',
                'The 120-update endpoint route costs 240 updates and is a diagnostic, not a cheap pilot.',
                'Failures/retries and this whole study cost more than any individual policy. Raw attempt logs are retained.',
                'Seed-matched refits restart model and optimizer. This is not within-run continuation.',
                'No warmup in this matched comparison; auxiliary AdamW LR stays fixed.'])
        c.write_json(self.root/'results.json', result)
        lines = ['# Learning a cosine peak: results', '',
                 'Fresh seeds 1–3; all refits start from original model weights. Smoke runs are synthetic.', '',
                 '| Method | Best dev CE, mean ± sample SD |', '| --- | ---: |']
        for role, values in result['best_loss'].items():
            sd = f"{values['sd']:.6f}" if values['sd'] is not None else 'n/a'
            lines.append(f"| {role} | {values['mean']:.6f} ± {sd} |")
        lines += ['', *result['caveats'], '', 'Full evaluation counts and paired losses: `results.json`.', '',
                  '![Training, development, and applied rates](training-curves.png)']
        (self.root/'RESULTS.md').write_text('\n'.join(lines)+'\n')

    def run(self):
        for name, work in [('training', self.prepare), ('evaluation', self.evaluations), ('report', self.publish)]:
            if not self.stage(name, work):
                self.state['state']='failed'; self.save(); return
        self.state['state']='complete'; self.save()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--previous', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpus', nargs='+', default=[str(i) for i in range(10)])
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    args.model = str(Path(args.model).resolve())
    args.previous = args.previous.resolve(); args.output = args.output.resolve()
    args.seeds = [1] if args.smoke else [1,2,3]
    if args.smoke: args.gpus=['']
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'.orchestrator.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        c.check_manifest(args.output/'design.json',dict(seeds=args.seeds,smoke=args.smoke,
            previous=str(args.previous), model=args.model, cosine_peaks=list(SEARCH_RATES), beta=.75,
            initial_lr=.002,pilot_steps=[2,4] if args.smoke else [20,120], refit_steps=4 if args.smoke else 120,
            schedule='cosine to zero, no warmup; Muon only', selection='best post-update dev CE'))
        try:
            while True:
                state = c.read_json(args.previous/'status.json')
                if state.get('state')=='complete': break
                if state.get('state') in ('failed','interrupted'):
                    raise RuntimeError('Dependency did not complete; repair/resume it before this supplement')
                if state.get('pid'):
                    os.kill(state['pid'],0)
                c.write_json(args.output/'status.json',dict(state='waiting',pid=os.getpid(),
                    dependency=str(args.previous),updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
                time.sleep(15)
        except BaseException as error:
            c.write_json(args.output/'status.json',dict(state='failed',pid=os.getpid(),
                dependency=str(args.previous),error=str(error)))
            raise
        # Hold dependency lock throughout so a concurrent resume cannot claim its GPUs.
        with (args.previous/'.orchestrator.lock').open('a') as dependency_lock:
            fcntl.flock(dependency_lock, fcntl.LOCK_EX)
            runner = CosineTransfer(args); runner.previous=args.previous
            try: runner.run()
            except BaseException as error:
                runner.state.update(state='failed',error=str(error)); runner.save(); raise


if __name__ == '__main__':
    main()
