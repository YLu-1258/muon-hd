"""Paired-seed summaries, declared search costs, and training charts."""
import json
import re
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiments.llama.campaign import read_json, write_json
from report import metrics


def stats(values):
    return dict(n=len(values),mean=statistics.mean(values) if values else None,
                sd=statistics.stdev(values) if len(values)>1 else None,values=values)


def inspect(path):
    cfg=read_json(path/'config.json')
    state=read_json(path/'status.json')
    rows=metrics(path/'metrics.jsonl')
    if not cfg or not rows: return None
    dev=[r for r in rows if r['step']>0 and 'validation_loss' in r]
    best=min(dev,key=lambda r:r['validation_loss'],default=None)
    return dict(config=cfg,state=state,rows=rows,best=best,last=rows[-1],
                at20=next((r for r in dev if r['step']==20),None),
                at120=next((r for r in dev if r['step']==120),None))


def summarize_group(runs):
    complete=[r for r in runs if r['state']['state']=='complete' and r['best']]
    result={'best':stats([r['best']['validation_loss'] for r in complete]),
            'final':stats([r['last']['validation_loss'] for r in complete]),
            'step20':stats([r['at20']['validation_loss'] for r in complete if r['at20']]),
            'step120':stats([r['at120']['validation_loss'] for r in complete if r['at120']])}
    result['negative_lr_updates']=[sum(row['rates']['global']<0 for row in r['rows']) for r in complete]
    signals=[row['hypergradient_signal']['global']['value'] for r in complete for row in r['rows']
             if 'hypergradient_signal' in row and 'global' in row['hypergradient_signal']]
    magnitudes=sorted(abs(v) for v in signals)
    result['hypergradient_signal']=dict(count=len(signals),
        mean=statistics.mean(signals) if signals else None,
        median_absolute=statistics.median(magnitudes) if magnitudes else None,
        p95_absolute=magnitudes[int(.95*(len(magnitudes)-1))] if magnitudes else None,
        note='Signal reconstructed from the applied LR update; additive=dot product, multiplicative=cosine.')
    return result


def search_audit(root, inventory):
    design=read_json(root/'design.json')
    audit={}
    for seed in design['seeds']:
        portfolios={family:[inventory.get(f'core120/seed-{seed}/{name}') for name in design['search'][family]]
                    for family in ('fixed','adaptive')}
        if any(any(r is None or r['state']['state']!='complete' for r in runs) for runs in portfolios.values()): continue
        baseline=min(r['best']['validation_loss'] for r in portfolios['fixed'])
        entry={'declared_update_budget':600,'fixed_best_loss':baseline,'families':{}}
        for family,runs in portfolios.items():
            curves=[{row['step']:row for row in r['rows'] if 'validation_loss' in row and row['step']>0} for r in runs]
            frontier=[]
            for step in sorted(set.intersection(*(set(curve) for curve in curves))):
                frontier.append(dict(updates=step*5,
                    update_seconds=sum(curve[step]['update_seconds'] for curve in curves),
                    aggregate_run_seconds=sum(curve[step]['seconds'] for curve in curves),
                    best_loss=min(row['validation_loss'] for curve in curves for s,row in curve.items() if s<=step)))
            entry['families'][family]={'best_loss':min(r['best']['validation_loss'] for r in runs),
                'actual_update_seconds':sum(r['last']['update_seconds'] for r in runs),'frontier':frontier,
                'targets':{str(t):next((p for p in frontier if p['best_loss']<=baseline*(1+t)),None) for t in (.01,.05)}}
        aliases=read_json(root/'core-endpoint-provenance.json').get(str(seed),{})
        pipelines={}
        for role,provenance in aliases.items():
            endpoint=inventory.get(provenance['path'])
            if not endpoint or endpoint['state']['state']!='complete': continue
            donors=([inventory[provenance['source']]] if role=='beta75' else portfolios['adaptive'])
            discovery_updates=sum(r['config']['steps'] for r in donors)
            discovery_seconds=sum(r['last']['update_seconds'] for r in donors)
            pipelines[role]=dict(discovery_updates=discovery_updates,total_updates=discovery_updates+endpoint['config']['steps'],
                total_update_seconds=discovery_seconds+endpoint['last']['update_seconds'],
                best_refit_loss=endpoint['best']['validation_loss'],
                targets={str(t):next((dict(updates=discovery_updates+row['step'],
                    update_seconds=discovery_seconds+row['update_seconds']) for row in endpoint['rows']
                    if row['step']>0 and 'validation_loss' in row and row['validation_loss']<=baseline*(1+t)),None) for t in (.01,.05)})
        entry['learn_then_freeze']=pipelines
        audit[str(seed)]=entry
    write_json(root/'search-costs.json',dict(seeds=audit,notes=[
        'Five fixed-rate candidates and five multiplicative-beta candidates each receive 120 updates: 600 per family.',
        'Candidate sets use information from the prior seed-0 study. This is an informed, not blind, search comparison.',
        'Frontiers charge all five concurrent candidates at every validation budget; GPU seconds are sums, not wall time.',
        'Learn-then-freeze charges the full donor runs before any refit. Best-beta selection charges all five beta trials.',
        'Failed infrastructure-attempt costs are recorded separately in attempt-costs.json.']))


def make_plots(root, inventory):
    out=root/'figures'
    out.mkdir(exist_ok=True)
    groups={}
    for path,run in inventory.items():
        if path.startswith('core120/') and run['state']['state']=='complete':
            groups.setdefault(Path(path).name,[]).append(run)
    for family,prefixes in [('fixed',('fixed-',)),('adaptive',('mult-',)),('additive',('add-',)),('schedules',('cosine','linear'))]:
        names=sorted(n for n in groups if n.startswith(prefixes))
        if family!='fixed' and 'fixed-0.002' in groups: names.insert(0,'fixed-0.002')
        if not names: continue
        fig,axes=plt.subplots(1,3,figsize=(16,4.5),layout='constrained')
        for name in names:
            for ax,field in zip(axes,['train_loss','validation_loss','rates']):
                curves=[{r['step']:(r[field]['global'] if field=='rates' else r[field]) for r in run['rows'] if field in r} for run in groups[name]]
                steps=sorted(set.intersection(*(set(curve) for curve in curves)))
                means=[statistics.mean(curve[s] for curve in curves) for s in steps]
                deviations=[statistics.stdev(curve[s] for curve in curves) if len(curves)>1 else 0 for s in steps]
                line,=ax.plot(steps,means,label=f'{name} (n={len(curves)})',linewidth=1.3)
                if len(curves)>1:
                    ax.fill_between(steps,[m-d for m,d in zip(means,deviations)],
                                    [m+d for m,d in zip(means,deviations)],color=line.get_color(),alpha=.12)
                ax.grid(alpha=.2)
                ax.set(xlabel='Optimizer update',title={'rates':'Applied learning rate','train_loss':'Training CE','validation_loss':'Development CE'}[field])
                if family=='additive' and field=='rates': ax.set_yscale('symlog',linthresh=1e-4)
        axes[0].legend(fontsize=7)
        fig.suptitle(f'GSM8K reviewer follow-up: {family}; mean ± sample standard deviation (not confidence intervals)')
        fig.savefig(out/f'{family}.png',dpi=150)
        plt.close(fig)


def write_report(root,smoke=False):
    root=Path(root)
    inventory={}
    attempts=[]
    for config in root.rglob('config.json'):
        if 'source-snapshot' in config.parts or 'preflight' in config.parts: continue
        run=inspect(config.parent)
        if not run: continue
        if 'attempts' in config.parts:
            attempts.append(dict(path=str(config.parent.relative_to(root)),state=run['state'],last=run['last']))
        else: inventory[str(config.parent.relative_to(root))]=run
    write_json(root/'attempt-costs.json',dict(attempts=attempts,
        recorded_update_seconds=sum(r['last'].get('update_seconds',0) for r in attempts),
        note='Recorded partial-update time is a lower bound on failed-attempt compute.'))
    groups={}
    for path,run in inventory.items():
        if path.startswith('core120/'):
            groups.setdefault(Path(path).name,[]).append(run)
        elif path.startswith(('cross250/','cross-endpoints/')):
            groups.setdefault(run['config']['task']+'/'+Path(path).name,[]).append(run)
    aliases=read_json(root/'core-endpoint-provenance.json')
    for seed,roles in aliases.items():
        for role,entry in roles.items():
            if entry['path'] in inventory: groups.setdefault('endpoint-'+role,[]).append(inventory[entry['path']])
    summary={name:summarize_group(runs) for name,runs in groups.items()}
    paired={}
    for metric in ['best','at20','at120','last']:
        differences=[]
        endpoint_differences=[]
        for seed in read_json(root/'design.json').get('seeds',[]):
            fixed=inventory.get(f'core120/seed-{seed}/fixed-0.00186')
            adaptive=inventory.get(f'core120/seed-{seed}/mult-0.75')
            ep=aliases.get(str(seed),{}).get('beta75',{}).get('path')
            endpoint=inventory.get(ep)
            for other,values in [(fixed,differences),(endpoint,endpoint_differences)]:
                if (adaptive and other and adaptive['state']['state']=='complete' and other['state']['state']=='complete'
                        and adaptive.get(metric) and other.get(metric)):
                    values.append(dict(seed=seed,difference=adaptive[metric]['validation_loss']-other[metric]['validation_loss']))
        paired[metric]=dict(adaptive_minus_fixed00186=differences,adaptive_minus_matched_endpoint=endpoint_differences)
        for key in list(paired[metric]):
            paired[metric][key]={'pairs':paired[metric][key],**stats([x['difference'] for x in paired[metric][key]])}
    write_json(root/'paired-seed-results.json',dict(groups=summary,paired=paired))
    if not smoke: search_audit(root,inventory)
    benchmarks={}
    for path in (root/'evaluation').glob('*/summary.json'):
        benchmarks[path.parent.name]=read_json(path).get('tasks',{})
    write_json(root/'benchmark-results.json',benchmarks)
    score_groups={}
    for name,tasks in benchmarks.items():
        if '-seed-' not in name: continue
        family=re.sub(r'-seed-\d+-','-',name)
        for task,score in tasks.items():
            score_groups.setdefault(f'{family}/{task}',[]).append(score['accuracy'])
    write_json(root/'benchmark-seed-statistics.json',{name:stats(values) for name,values in score_groups.items()})
    overhead={}
    for name in ['fixed','multiplicative','additive']:
        runs=[r for path,r in inventory.items() if path.startswith('overhead/') and Path(path).name==name and r['state']['state']=='complete']
        measures=[]
        for run in runs:
            rows=run['rows']
            deltas=[rows[i]['update_seconds']-rows[i-1].get('update_seconds',0) for i in range(4,len(rows))]
            measures.append(dict(median_update_seconds=statistics.median(deltas),
                peak_allocated_gib=max(r.get('training_peak_allocated_bytes',0) for r in rows)/2**30,
                peak_reserved_gib=max(r.get('training_peak_reserved_bytes',0) for r in rows)/2**30))
        overhead[name]=dict(repetitions=measures,median_seconds=stats([m['median_update_seconds'] for m in measures]),
                            peak_allocated_gib=stats([m['peak_allocated_gib'] for m in measures]))
    write_json(root/'overhead-results.json',overhead)
    lines=['# Reviewer follow-up results','',
        'Only completed trials contribute to statistics. Mean ± sample standard deviation uses training seeds as the unit; n is shown explicitly.',
        '', '| Condition | n | Best development CE | Step 20 CE | Final CE |', '| --- | ---: | ---: | ---: | ---: |']
    def fmt(value):
        if value['mean'] is None: return 'pending'
        return f"{value['mean']:.6f}"+(f" ± {value['sd']:.6f}" if value['sd'] is not None else ' (one run)')
    for name,values in sorted(summary.items()):
        lines.append(f"| {name} | {values['best']['n']} | {fmt(values['best'])} | {fmt(values['step20'])} | {fmt(values['final'])} |")
    lines.extend(['','## Full-test evaluations','','| Evaluation | Task | Correct / total | Accuracy |',
                  '| --- | --- | ---: | ---: |'])
    for name,tasks in sorted(benchmarks.items()):
        for task,score in tasks.items():
            lines.append(f"| {name} | {task} | {score['correct']}/{score['total']} | {100*score['accuracy']:.2f}% |")
    make_plots(root,inventory)
    lines.extend(['','## Training curves'])
    for path in sorted((root/'figures').glob('*.png')):
        lines.extend(['',f'![{path.stem}](figures/{path.name})'])
    lines.extend(['','Machine-readable evidence: paired-seed-results.json, search-costs.json, overhead-results.json, attempt-costs.json, and benchmark-results.json.',
                  'The declared plan is design.json. Endpoint controls have separate provenance records. The prior seed-0 study informed candidate choices.'])
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
