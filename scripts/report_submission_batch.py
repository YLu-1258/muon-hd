"""Generate a paired confirmation report from completed trials and archived controls."""
from pathlib import Path
from statistics import mean, stdev
import hashlib
import json
import shutil
import sys

from scripts import launch_four_task_search as study
from scripts.launch_submission_batch import START, BETA, RACE


def score(source, evaluation, task, seed):
    source, evaluation = Path(source), Path(evaluation)
    config = study.read(source/'config.json')
    if not study.valid_eval(evaluation, task):
        raise ValueError(f'Incomplete test coverage at {evaluation}')
    summary = study.read(evaluation/'summary.json')
    best = study.read(source/'best.json')
    if (Path(summary['checkpoint']).resolve()!=source.resolve() or summary['best_checkpoint']!=best
            or config['task']!=task or config['seed']!=seed or summary['limit_per_non_aime_task'] is not None
            or summary['max_new_tokens']!=512 or summary['prompt_format']!=config['prompt_format']):
        raise ValueError(f'Mismatched evaluation at {evaluation}')
    test = summary['tasks'][task]
    if test['revision']!=config['dataset_revision'] or test['split']!='test':
        raise ValueError(f'Unexpected split at {evaluation}')
    split = study.read(source/'split.json')['indices']
    last = study.rows(source/'metrics.jsonl')[-1]
    return dict(task=task, seed=seed, validation=best['validation_loss'], step=best['step'],
                accuracy=100*test['correct']/test['total'], correct=test['correct'], total=test['total'],
                start_lr=config['lr'], final_lr=last['rates']['global'], beta=config['beta'],
                update_hours=last['update_seconds']/3600, logged_run_hours=last['seconds']/3600,
                evaluation_hours=test['seconds']/3600, checkpoint=str(source), evaluation=str(evaluation),
                split=hashlib.sha256(json.dumps(split,sort_keys=True).encode()).hexdigest(),
                samples=study.read(source/'sampling.json')['position_sha256'])


def contrast(left, right):
    if len(left)!=len(right):
        raise ValueError('Missing pairs')
    differences = []
    for a,b in zip(left,right):
        if any(a[k]!=b[k] for k in ('task','seed','split','samples')):
            raise ValueError(f"Unmatched data streams at {a['checkpoint']} and {b['checkpoint']}")
        differences.append(dict(seed=a['seed'], loss_delta=a['validation']-b['validation'],
                                accuracy_delta_pp=a['accuracy']-b['accuracy']))
    return differences


def render(root):
    plan = study.read(root/'plan.json')
    old = Path(plan['prior'])
    prior = study.read(old/'results.json')
    selected = study.read(old/'evaluation-selection.json')
    data, paired = {}, {}
    lines = ['# Muon follow-up results', '',
             'The RACE confirmation uses five fresh training seeds. The other comparisons use the original three seeds and are exploratory. All runs use one fixed data split per task. Checkpoints were selected by validation cross-entropy before official test scoring. Accuracy is in percent. Dispersion is the sample standard deviation across seeds.', '']
    def section(title, note):
        lines.extend(['## '+title, '', note, '', '| Task | Method | Seeds | Best validation loss ↓ | Test accuracy ↑ | Mean update GPU-hours |',
                      '|---|---|---:|---:|---:|---:|'])
    def row(task,label,obs):
        def avg(k,precision):
            v=[o[k] for o in obs]
            return f'{mean(v):.{precision}f} ± {stdev(v):.{precision}f}'
        lines.append(f"| {task.upper()} | {label} | {len(obs)} | {avg('validation',5)} | {avg('accuracy',2)} | {mean(o['update_hours'] for o in obs):.3f} |")
    def compare(key,label,left,right):
        diff=contrast(left,right)
        paired[key]=diff
        loss=[d['loss_delta'] for d in diff]
        acc=[d['accuracy_delta_pp'] for d in diff]
        return (f"{label} changed validation loss by {mean(loss):+.5f} ± {stdev(loss):.5f} and accuracy by "
                f"{mean(acc):+.2f} ± {stdev(acc):.2f} percentage points. Loss decreased in {sum(d<0 for d in loss)}/{len(diff)} pairs "
                f"and accuracy increased in {sum(d>0 for d in acc)}/{len(diff)} pairs.")
    for job in plan['training']:
        cfg=job['config']
        path=Path(job['output'])
        if not study.completed(path,cfg):
            raise ValueError(f'Training not verified at {path}')
        data[job['name']]=score(path,plan['following'][job['name']]['output'],cfg['task'],cfg['seed'])
    section('RACE confirmation, seeds 4–8',
            'These four configurations were frozen using the earlier study. The primary comparison pairs HD and constant LR at the same starting rate. This confirms individual configurations, without repeating the seven-rate search.')
    arms=[]
    for family,rate in RACE:
        values=[data[f'race-confirm/seed-{s}/{family}-{rate:g}'] for s in range(4,9)]
        arms.append(values)
        row('race',f'{family} {rate:g}',values)
    for idx,control in [(0,'fixed 0.000125'),(2,'fixed 0.00025'),(3,'cosine 0.0005')]:
        lines.extend(['',compare('race-hd-minus-'+control,'HD versus '+control,arms[1],arms[idx])])
    section('Restart at the learned terminal rate, seeds 1–3',
            'HD starts at 0.000125 with β = 0.75. The restart returns to the original weights and holds the same seed’s terminal LR constant. The restart cost includes the donor and the refit. Both receive a full training horizon.')
    summaries=[]
    for task in study.TASKS:
        hd,refits=[],[]
        for seed in study.SEEDS:
            key=f'{task}/seed-{seed}'
            donor=plan['donors'][key]
            a=score(donor['checkpoint'],donor['evaluation'],task,seed)
            data['donor/'+key]=a
            b=data['restart/'+key]
            assert a['final_lr']==b['start_lr'] and a['start_lr']==START and a['beta']==.75
            hd.append(a)
            refits.append(dict(b,update_hours=a['update_hours']+b['update_hours']))
        row(task,'Online HD',hd)
        row(task,'HD then constant restart',refits)
        summaries.append(compare('restart-minus-hd/'+task,task.upper()+' restart versus HD',refits,hd))
    for note in summaries:
        lines.extend(['',note])
    section('MMLU sensitivity, seeds 1–3','All arms start at 0.000125. The original β = 0.75 and fixed-rate runs serve as paired controls. No β was selected by test accuracy.')
    base=[]
    for s in study.SEEDS:
        c=plan['controls'][str(s)] if 'controls' in plan else selected[f'mmlu/seed-{s}/fine_fixed']
        assert c['candidate']['rate']==START
        value=score(c['candidate']['path'],c['evaluation'],'mmlu',s)
        data[f'mmlu-control/seed-{s}']=value
        base.append(value)
    row('mmlu','Constant',base)
    for beta in (*BETA,.75):
        vals=[data[f'mmlu-beta/seed-{s}/beta-{beta:g}' if beta!=.75 else f'donor/mmlu/seed-{s}'] for s in study.SEEDS]
        row('mmlu',f"HD β = {beta:g}, mean final LR {mean(v['final_lr'] for v in vals):.7f}",vals)
        paired[f'mmlu-beta-{beta:g}-minus-fixed']=contrast(vals,base)
    section('Three-peak cosine comparison, seeds 1–3',
            'The retrospective cosine search uses the same 0.000125, 0.0005 and 0.002 candidates as the coarse fixed and HD searches. Each cost includes every candidate, including reused runs. The seven-rate fixed search defines the quality reference.')
    counts={}
    for task in study.TASKS:
        for family in ('fine_fixed','coarse_fixed','coarse_hd','coarse_cosine'):
            vals=[]
            for seed in study.SEEDS:
                key=f'{task}/seed-{seed}'
                if family=='coarse_cosine':
                    c=plan['cosine'][key]
                    obs=score(c['checkpoint'],c['evaluation'],task,seed)
                    data['cosine/'+key]=obs
                    cost=sum(study.rows(Path(p)/'metrics.jsonl')[-1]['update_seconds'] for p in c['candidates'])/3600
                    obs=dict(obs,update_hours=cost)
                else:
                    rec=prior[key+'/'+family]
                    obs=dict(validation=rec['best_validation_loss'],accuracy=100*rec['test_accuracy'],
                             update_hours=rec['search_update_gpu_seconds']/3600)
                vals.append(obs)
                fine=prior[key+'/fine_fixed']
                stat=counts.setdefault(family,dict(within_1=0,within_5=0,within_1_and_accuracy=0,update_hours=0))
                hit=obs['validation']<=1.01*fine['best_validation_loss']
                stat['within_1']+=hit
                stat['within_5']+=obs['validation']<=1.05*fine['best_validation_loss']
                stat['within_1_and_accuracy']+=hit and obs['accuracy']>=100*fine['test_accuracy']-1
                stat['update_hours']+=obs['update_hours']
            row(task,family.replace('_',' '),vals)
    lines.extend(['','| Search | Within 1% loss | Within 5% loss | Within 1% loss and ≤1 point accuracy drop | Total update GPU-hours |','|---|---:|---:|---:|---:|'])
    for fam,m in counts.items():
        lines.append(f"| {fam.replace('_',' ')} | {m['within_1']}/12 | {m['within_5']}/12 | {m['within_1_and_accuracy']}/12 | {m['update_hours']:.2f} |")
    events=study.rows(root/'events.jsonl')
    spent={phase:sum(e.get('gpu_allocated_seconds',0) for e in events if e.get('phase')==phase)/3600 for phase in ('training','evaluation')}
    lines.extend(['',f"New GPU allocation across attempts included {spent['training']:.2f} hours for training and {spent['evaluation']:.2f} hours for official evaluations. Per-method update times exclude validation, checkpoint I/O and test scoring. The 12 task–seed comparisons are descriptive and share splits within tasks.",''])
    study.write(root/'paired-results.json',dict(observations=data,differences=paired,search=counts,allocated_hours=spent))
    (root/'RESULTS.md').write_text('\n'.join(lines))
    shutil.copy2(__file__,root/'source-snapshot/scripts/report_submission_batch.py')


if __name__=='__main__':
    render(Path(sys.argv[1]))
