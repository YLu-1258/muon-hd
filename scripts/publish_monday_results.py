"""Refresh verified Monday results and freeze a PDF/Markdown package by 6 p.m. Pacific."""
import argparse
import json
import shutil
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from experiments.llama import campaign as c
from experiments.llama.reviewer_report import inspect, stats

REPO=Path(__file__).resolve().parents[1]
ROOT=REPO/'runs/llama-review-followup-20261207'
COSINE=REPO/'runs/llama-review-cosine-transfer-20261207'
PACIFIC=ZoneInfo('America/Los_Angeles')
DEADLINE=datetime(2026,12,7,18,tzinfo=PACIFIC)
EARLY=DEADLINE.replace(hour=17,minute=45)


def fmt(values,scale=1):
    if not values: return 'pending'
    mean=statistics.mean(values)*scale
    return f'{mean:.5f}'+(f' ± {statistics.stdev(values)*scale:.5f}' if len(values)>1 else ' (one seed)')


def build():
    now=datetime.now(PACIFIC)
    inventory={}
    for p in ROOT.glob('core120/seed-*/*/config.json'):
        trial=inspect(p.parent)
        if trial and trial['state'].get('state')=='complete':
            inventory[str(p.parent.relative_to(ROOT))]=trial
    groups={}
    for path,r in inventory.items(): groups.setdefault(Path(path).name,[]).append(r)
    state=c.read_json(ROOT/'status.json')
    cosine_complete=c.read_json(COSINE/'status.json').get('state')=='complete'
    lines=['# Monday results package','',f'Updated {now.strftime("%B %d, %Y, %I:%M %p %Z")}. Deadline: December 7, 6 p.m. Pacific.','',
        f"Verified completed GSM8K follow-up training trials: **{len(inventory)}/63**. Main campaign: **{state.get('state','pending')}**. Cosine extension: **{c.read_json(COSINE/'status.json').get('state','pending')}**.",'',
        'The original campaign completed 126 Llama runs and six MNIST runs, with full evaluations on GSM8K, MATH, MMLU, RACE and AIME. Those single-seed results are in EXPERIMENT_SUMMARY.md / .pdf. Tables here contain only completed follow-up trials; n counts training seeds. Mean ± sample standard deviation is not a confidence interval.','',
        '## Claim readiness','',
        '- Existing evidence: learned endpoint rates are useful; selected fixed endpoints led on three tasks and ongoing adaptation led on RACE in the original seed-0 study.',
        ('- Completed cosine result: the 20-update pilot plus cosine has competitive test accuracy, but misses the declared 1% and 5% development-loss targets against the cosine sweep in all three seeds. The experiment does not establish the proposed tuning-efficiency claim.' if cosine_complete else '- Pending claim: a short adaptive pilot chooses a cosine peak competitively with a five-rate sweep at lower total tuning cost. Check the cosine section and costs below before asserting it.'),
        '- No global optimality or universal adaptive advantage is established. A learned endpoint is not automatically an optimal cosine peak. Candidate rates and beta choices use prior-study information.',
        '- Smaller additive betas, multiple seeds, schedules and measured overhead address experimental review concerns. Editorial corrections and broader model-scale evidence require separate work.','',
        '## Three-seed GSM8K training comparisons','',
        '| Condition | Complete seeds | Best dev CE | Final dev CE |', '| --- | ---: | ---: | ---: |']
    for name,runs in sorted(groups.items()):
        lines.append(f"| {name} | {len(runs)}/3 | {fmt([r['best']['validation_loss'] for r in runs])} | {fmt([r['last']['validation_loss'] for r in runs])} |")
    differences=[]
    for seed in [1,2,3]:
        a=inventory.get(f'core120/seed-{seed}/mult-0.75');b=inventory.get(f'core120/seed-{seed}/fixed-0.00186')
        if a and b: differences.append(a['best']['validation_loss']-b['best']['validation_loss'])
    lines += ['',f'Paired adaptive beta-.75 minus fixed-.00186 best-dev loss: **{fmt(differences)}**, n={len(differences)}; negative favors adaptation. This compares best checkpoints separately; step-matched outcomes are in paired-seed-results.json.','',
              '## Full GSM8K test accuracy','',
              '| Method | Complete seeds | Accuracy %, mean ± SD |', '| --- | ---: | ---: |']
    scores={}
    for seed in [1,2,3]:
        for role in ['fixed','adaptive','additive','schedule','beta75','matched-endpoint','fixed-literal']:
            out=ROOT/'evaluation'/f'gsm8k-seed-{seed}-{role}'
            result=c.eval_result(out,['gsm8k'])
            if result: scores.setdefault('main/'+role,[]).append(result['tasks']['gsm8k']['accuracy'])
        for role in ['cosine-grid-selected','learn20-cosine','learn20-constant','learn120-cosine']:
            result=c.eval_result(COSINE/'evaluation'/f'seed-{seed}'/role,['gsm8k'])
            if result: scores.setdefault('cosine/'+role,[]).append(result['tasks']['gsm8k']['accuracy'])
    for name,values in scores.items():lines.append(f'| {name} | {len(values)}/3 | {fmt(values,100)} |')
    if not scores:lines.append('| Evaluations pending | 0 | pending |')
    lines += ['', 'Each completed evaluation covers all 1,319 official test questions. Checkpoints and configurations are selected by development CE, never by test scores.','',
              '## Learned cosine peak and tuning cost','']
    cosine=c.read_json(COSINE/'results.json')
    if cosine:
        lines += ['| Route | Seeds | Best dev CE | Updates charged per seed |','| --- | ---: | ---: | ---: |']
        charges={'cosine-grid-selected':600,'learn20-cosine':140,'learn20-constant':140,'learn120-cosine':240}
        for role,value in cosine.get('best_loss',{}).items():
            lines.append(f"| {role} | {value['n']} | {fmt(value['values'])} | {charges.get(role,'see provenance')} |")
        lines += ['', '| Seed / route | Best CE minus swept cosine | Total GPU-update seconds | Within 1% / 5% |',
                  '| --- | ---: | ---: | --- |']
        for seed,entry in cosine.get('seeds',{}).items():
            for role,p in entry['pipelines'].items():
                targets=p['targets']
                lines.append(f"| {seed} / {role} | {p['best_loss']-entry['grid_best_loss']:.6f} | {p['total_update_seconds']:.1f} | {bool(targets.get('0.01'))} / {bool(targets.get('0.05'))} |")
        lines += ['', 'The 20-update discovery cost is a simulated early-stop policy from a donor actually trained for 120 updates. Its rate uses no observations after update 20. Total study costs include all routes, the full donor runs, and retries; policy costs do not mean the whole study used only 140 updates.']
        lines += ['', 'Interpretation: learned-peak cosine achieves 23.78% mean test accuracy, compared with 23.73% for development-selected linear decay and 22.01% for the development-selected cosine grid. However, its mean best dev CE is 0.65720 versus 0.60833 for the cosine grid. This metric disagreement prevents claiming it met the predeclared quality target. The 0.05-percentage-point difference against linear decay does not establish superiority.',
                  'The short pilot changes the starting LR by only 0.14–0.94% across seeds. Its good accuracy may largely come from decay; the current evaluations do not isolate an added test-accuracy benefit from learning the peak. A direct test comparison against cosine from the unchanged .002 peak remains needed.']
    else:lines.append('Pending. Five cosine peaks cost 600 updates per seed; the declared 20-update discovery plus 120-update refit costs 140. Efficiency is a hypothesis until comparable quality is demonstrated.')
    search=c.read_json(ROOT/'search-costs.json')
    lines += ['', '## Equal-budget constant-rate versus adaptive search','']
    for seed,entry in search.get('seeds',{}).items():
        families=entry['families']
        lines.append(f"- Seed {seed}: fixed-search best CE {families['fixed']['best_loss']:.6f}; adaptive-search best CE {families['adaptive']['best_loss']:.6f}; each family costs 600 updates. See search-costs.json for all-candidate cost frontiers and 1%/5% targets.")
    if not search.get('seeds'):lines.append('Pending complete five-rate and five-beta portfolios.')
    lines += ['', '## Cross-task confirmation training','',
              'Only completed 250-update runs appear below; test evaluations and matched endpoints may still be pending.', '',
              '| Task / condition | Complete seeds | Best dev CE | Final dev CE |', '| --- | ---: | ---: | ---: |']
    for task in ['math','mmlu','race']:
        for condition in ['fixed-selected','hd-selected','cosine-0.002']:
            runs=[inspect(ROOT/'cross250'/task/f'seed-{seed}'/condition) for seed in [1,2,3]]
            runs=[r for r in runs if r and r['state'].get('state')=='complete']
            lines.append(f"| {task} / {condition} | {len(runs)}/3 | {fmt([r['best']['validation_loss'] for r in runs])} | {fmt([r['last']['validation_loss'] for r in runs])} |")
    overhead=c.read_json(ROOT/'overhead-results.json')
    if overhead.get('multiplicative',{}).get('median_seconds',{}).get('n')==3:
        fixed=overhead['fixed'];adaptive=overhead['multiplicative']
        percent=100*(adaptive['median_seconds']['mean']/fixed['median_seconds']['mean']-1)
        lines += ['', '## Measured overhead','',
                  f"Multiplicative adaptation adds about {percent:.2f}% to mean update time in the short profiling runs (three rotated repetitions). Peak allocated training memory is {adaptive['peak_allocated_gib']['mean']:.2f} GiB versus {fixed['peak_allocated_gib']['mean']:.2f} GiB for fixed Muon. These are short-run measurements, not an end-to-end tuning-cost comparison."]
    lines += ['', '## Remaining work and limitations','']
    for name in ['core120','core-endpoints','priority-evaluation','cosine-extension','overhead','math-budget-probe','fine-discovery','cross250','cross-endpoints','evaluation']:
        lines.append(f"- {name}: {state.get('stages',{}).get(name,{}).get('state','queued')}.")
    lines += ['', 'All original experiment conditions remain scheduled. Work unfinished at the deadline continues afterward. A completed subset is not presented as completion of the expanded study.','',
        f'[Detailed reviewer results]({ROOT}/RESULTS.md); [cosine results]({COSINE}/RESULTS.md); [declared plan]({REPO}/REVIEWER_FOLLOWUP_PLAN.md).','', '## Training charts','']
    for p in [ROOT/'figures'/f'{name}.png' for name in ['fixed','adaptive','schedules']]+[COSINE/'training-curves.png']:
        if p.exists():lines.append(f'![{p.stem}]({p})')
    target=REPO/'MONDAY_RESULTS.md';tmp=target.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines)+'\n');tmp.replace(target)
    subprocess.run(['uv','run','--with','reportlab','python','scripts/export_experiment_summary.py',str(target)],cwd=REPO,check=True,timeout=180)
    return now


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--once',action='store_true');args=p.parse_args()
    folder=REPO/'reports/monday-20261207';folder.mkdir(parents=True,exist_ok=True)
    early_saved=False
    while True:
        try:
            now=build()
            record=dict(state='published',updated_pacific=now.isoformat(),deadline_pacific=DEADLINE.isoformat())
            if now>=EARLY and not early_saved:
                for suffix in ['md','pdf']:shutil.copy2(REPO/f'MONDAY_RESULTS.{suffix}',folder/f'RESULTS_1745.{suffix}')
                early_saved=True
            if now>=DEADLINE:
                for suffix in ['md','pdf']:shutil.copy2(REPO/f'MONDAY_RESULTS.{suffix}',folder/f'RESULTS_1800.{suffix}')
                record['state']='deadline-snapshot-complete'
            c.write_json(folder/'publisher-status.json',record)
            if now>=DEADLINE or args.once:break
        except Exception as error:
            print(f'Publish error: {error}',flush=True)
            c.write_json(folder/'publisher-status.json',dict(state='retrying',error=str(error)))
            if args.once:raise
        time.sleep(60)


if __name__=='__main__':main()
