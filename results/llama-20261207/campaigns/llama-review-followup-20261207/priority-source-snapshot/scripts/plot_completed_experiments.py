"""Regenerate the figures embedded in EXPERIMENT_SUMMARY.md."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path('runs/llama-reproduction-20261206-experiments/full250')
output = Path('figures/llama_completed')
output.mkdir(parents=True, exist_ok=True)
summary = json.loads((root / 'summary.json').read_text())
tasks = ['gsm8k', 'math', 'mmlu', 'race']
colors = {'grid fixed': '#8b95a5', 'learned fixed': '#2563eb', 'adaptive': '#ea580c'}


def rows(path):
    return [json.loads(line) for line in (path / 'metrics.jsonl').read_text().splitlines()]


fig, axes = plt.subplots(4, 3, figsize=(15, 14), layout='constrained')
for row, task in enumerate(tasks):
    selections = summary['selections'][task]
    choices = {'grid fixed': root/task/'grid/fixed-0.002',
               'learned fixed': root/selections['fixed']['path'],
               'adaptive': root/selections['hd']['path']}
    for label, path in choices.items():
        data = rows(path)
        for col, field in enumerate(['train_loss', 'validation_loss', 'rates']):
            values = [(r['step'], r[field]['global'] if field == 'rates' else r[field])
                      for r in data if field in r]
            axes[row, col].plot(*zip(*values), color=colors[label], label=label,
                               linewidth=1.3, alpha=.9)
            if field == 'validation_loss' and label != 'grid fixed':
                best = min((r for r in data if r['step'] > 0 and field in r), key=lambda r:r[field])
                axes[row, col].scatter([best['step']], [best[field]], color=colors[label], marker='*', s=95)
    for col, title in enumerate(['Training cross-entropy', 'Development cross-entropy', 'Applied Muon learning rate']):
        axes[row, col].set(title=f'{task.upper()} — {title}', xlabel='Optimizer update')
        axes[row, col].grid(alpha=.2)
        if col == 2: axes[row,col].ticklabel_format(axis='y', style='sci', scilimits=(0,0))
    axes[row,0].legend(fontsize=8)
fig.suptitle('Llama 3.2 1B: completed 250-update runs\nSingle seed; stars mark selected checkpoints; fixed controls use beta-0.5 endpoint rates', fontsize=13)
fig.savefig(output/'training_curves.png', dpi=160)
plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
for ax,task in zip(axes.flat,tasks):
    selection=summary['selections'][task]
    choices={'grid fixed':root/task/'grid/fixed-0.002',
             'learned fixed':root/selection['fixed']['path'],'adaptive':root/selection['hd']['path']}
    for label,path in choices.items():
        dev=[r for r in rows(path) if 'validation_loss' in r and r['step']>=10]
        ax.plot([r['step'] for r in dev],[r['validation_loss'] for r in dev],color=colors[label],label=label)
    ax.set(title=task.upper(),xlabel='Optimizer update',ylabel='Development CE',xlim=(10,250))
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
fig.suptitle('Development-loss detail after the initial drop (updates 10–250)')
fig.savefig(output/'development_zoom.png',dpi=160)
plt.close(fig)

fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), layout='constrained')
for ax, task in zip(axes, tasks):
    for mode, color in [('fixed','#2563eb'), ('multiplicative','#ea580c'), ('additive','#a855f7')]:
        points=[]
        for path in (root/task/'grid').glob(f'{mode}-*'):
            if not path.is_dir(): continue
            config=json.loads((path/'config.json').read_text())
            best=min(r['validation_loss'] for r in rows(path) if r['step']>0 and 'validation_loss' in r)
            points.append((config['lr'],best))
        points.sort()
        ax.plot(*zip(*points), 'o-', color=color, label=mode)
    selected=summary['selections'][task]['fixed']
    ax.scatter([selected['initial_lr']],[selected['best']['validation_loss']],marker='*',s=140,color='#0f766e',label='learned fixed')
    ax.set(xscale='log',yscale='log',title=task.upper(),xlabel='Initial learning rate',ylabel='Best development CE')
    ax.grid(alpha=.2)
axes[0].legend(fontsize=8)
fig.suptitle('Initial-rate sweeps: additive beta 0.001; multiplicative beta 0.02',fontsize=12)
fig.savefig(output/'lr_sweep.png',dpi=160)
plt.close(fig)

fig, axes=plt.subplots(4,2,figsize=(12,13),layout='constrained')
for i,task in enumerate(tasks):
    paths=[(0.,root/task/'grid/fixed-0.002'),(.02,root/task/'grid/multiplicative-0.002')]
    paths.extend((float(p.name.removeprefix('beta-')),p) for p in (root/task/'beta').glob('beta-*') if p.is_dir())
    for beta,path in sorted(paths):
        data=rows(path)
        dev=[r for r in data if 'validation_loss' in r]
        axes[i,0].plot([r['step'] for r in dev],[r['validation_loss'] for r in dev],label=f'beta {beta:g}')
        axes[i,1].plot([r['step'] for r in data],[r['rates']['global'] for r in data],label=f'beta {beta:g}')
    for j,title in enumerate(['Development cross-entropy','Applied learning rate']):
        axes[i,j].set(title=f'{task.upper()} — {title}',xlabel='Optimizer update')
        axes[i,j].grid(alpha=.2)
    axes[i,0].legend(fontsize=7,ncol=3)
fig.suptitle('Multiplicative-beta ablation: all runs start at 0.002; beta 0 denotes fixed',fontsize=12)
fig.savefig(output/'beta_curves.png',dpi=160)
plt.close(fig)

fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
for j,(role,label,color) in enumerate([('base','Original','#8b95a5'),('fixed','Learned fixed','#2563eb'),('hd','Adaptive','#ea580c')]):
    scores=[json.loads((root/f'evaluation/{task}-{role}/summary.json').read_text())['tasks'][task]['accuracy']*100 for task in tasks]
    bars=ax.bar([i+(j-1)*.25 for i in range(4)],scores,width=.25,label=label,color=color)
    ax.bar_label(bars,fmt='%.2f%%',fontsize=8,padding=3)
ax.set(xticks=range(4),xticklabels=['GSM8K (1,319)','MATH (5,000)','MMLU (14,042)','RACE (4,934)'],
       ylabel='Full-test accuracy (%)',ylim=(0,65),title='Task-specific selected checkpoints; GSM8K uses formatted numeric scoring')
ax.legend()
ax.grid(axis='y',alpha=.2)
fig.savefig(output/'benchmark_accuracy.png',dpi=160)
plt.close(fig)
print(output.resolve())
