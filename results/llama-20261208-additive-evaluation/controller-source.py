"""Complete single-seed additive test coverage; shard MATH over eight GPUs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / 'runs/llama-reproduction-20261206-experiments/full250'
OUTPUT = REPO / 'results/llama-20261208-additive-evaluation'


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / 'logs').mkdir()
    selections = {}
    jobs = []
    for task, gpu_ids in [('math', range(8)), ('mmlu', [8]), ('race', [9])]:
        candidates = list((SOURCE / task / 'grid').glob('additive-*'))
        checkpoint = min(candidates, key=lambda p: json.loads((p/'best.json').read_text())['validation_loss'])
        assert (checkpoint / 'best.pt').is_file()
        config = json.loads((checkpoint/'config.json').read_text())
        selections[task] = dict(checkpoint=str(checkpoint.resolve()),
                                best=json.loads((checkpoint/'best.json').read_text()), config=config)
        for shard, gpu in enumerate(gpu_ids):
            name = f'{task}-{shard}'
            command = [sys.executable, '-m', 'experiments.llama.evaluate',
                       '--checkpoint', str(checkpoint.resolve()), '--tasks', task,
                       '--batch-size', '16', '--max-new-tokens', '512',
                       '--prompt-format', 'auto', '--num-shards', str(len(gpu_ids)),
                       '--shard-index', str(shard), '--output', str(OUTPUT/name)]
            jobs.append(dict(name=name, task=task, gpu=gpu, command=command))
    write(OUTPUT/'selection.json', selections)
    write(OUTPUT/'plan.json', jobs)
    (OUTPUT/'evaluate-source.py').write_text((REPO/'experiments/llama/evaluate.py').read_text())
    (OUTPUT/'controller-source.py').write_text(Path(__file__).read_text())
    processes = []
    for job in jobs:
        log = (OUTPUT/'logs'/f"{job['name']}.log").open('w')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(job['gpu']),
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
                   PYTHONUNBUFFERED='1')
        process = subprocess.Popen(job['command'], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        processes.append((job, process, log))
    write(OUTPUT/'status.json', dict(state='running', pids={j['name']: p.pid for j,p,_ in processes}))
    while any(p.poll() is None for _, p, _ in processes):
        time.sleep(5)
    failures = {j['name']: p.returncode for j,p,_ in processes if p.returncode}
    for _, _, log in processes:
        log.close()
    if failures:
        write(OUTPUT/'status.json', dict(state='failed', failures=failures))
        raise RuntimeError(failures)
    summary = {}
    for task in selections:
        predictions = []
        manifests = []
        for job in jobs:
            if job['task'] == task:
                folder = OUTPUT/job['name']
                predictions.extend(json.loads(line) for line in (folder/f'{task}.jsonl').read_text().splitlines())
                manifests.append(json.loads((folder/'summary.json').read_text()))
        indices = [p['index'] for p in predictions]
        available = manifests[0]['tasks'][task]['available']
        assert len(indices) == len(set(indices)) == available
        assert set(indices) == set(range(available))
        hits = sum(p['correct'] for p in predictions)
        summary[task] = dict(correct=hits, total=available, accuracy=hits/available,
                             validation_loss=selections[task]['best']['validation_loss'],
                             training_seed=0, beta=.001, initial_lr=selections[task]['config']['lr'],
                             training_updates=250, checkpoint_step=selections[task]['best']['step'])
    write(OUTPUT/'summary.json', summary)
    lines = ['# Single-seed additive HD test evaluation', '',
             'Checkpoints selected only by validation loss from the original five-rate additive sweep. '
             'Training seed 0, beta 0.001, 250 training updates. Full official test sets; '
             'same evaluator and 512-token generation budget as the final comparison. '
             'MATH is split into eight disjoint shards; merged coverage is checked for duplicates and missing examples.', '',
             '| Task | Test accuracy | Correct / total | Best validation loss | Starting LR |',
             '|---|---:|---:|---:|---:|']
    for task, s in summary.items():
        lines.append(f"| {task.upper()} | {100*s['accuracy']:.2f}% | {s['correct']} / {s['total']} | {s['validation_loss']:.6f} | {s['initial_lr']} |")
    (OUTPUT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    write(OUTPUT/'status.json', dict(state='complete'))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
