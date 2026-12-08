"""Retry two failed MATH jobs on idle GPUs while the original grid workers finish.

Suspend only the parent scheduler to prevent duplicate retries; its existing GPU
workers continue. Always resume the parent when these recovery workers finish.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from experiments.llama.campaign import archive_incomplete, read_json, write_json
from run import Job, execute_jobs

root = Path('runs/llama-reproduction-20261206-experiments').resolve()
parent = int((root / 'launcher.pid').read_text())
jobs_to_retry = ('additive-0.006', 'multiplicative-0.006')
grid = root / 'full250/math/grid'
record_path = root / 'math-oom-recovery.json'
record = dict(parent_pid=parent, recovery_pid=os.getpid(), gpus=['8', '9'],
              jobs=list(jobs_to_retry), state='checking')


def record_state(state):
    record.update(state=state, updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    write_json(record_path, record)
    print(json.dumps(record), flush=True)


def stop(signum, frame):
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, stop)
if b'experiments.llama.reproduce' not in Path(f'/proc/{parent}/cmdline').read_bytes():
    raise RuntimeError('Unexpected parent process')
statuses = list((root / 'full250').glob('*/grid/*/status.json'))
if len(statuses) != 60:
    raise RuntimeError('Not all grid jobs have been dispatched; leave scheduler running')
for name in jobs_to_retry:
    if read_json(grid / name / 'status.json').get('error_type') != 'OutOfMemoryError':
        raise RuntimeError(f'{name} is no longer an OOM failure')
memory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
                                  '--format=csv,noheader,nounits'], text=True)
usage = dict(line.strip().split(', ') for line in memory.splitlines())
if any(int(usage[gpu]) > 300 for gpu in record['gpus']):
    raise RuntimeError('Recovery GPUs are no longer idle')
manifest = read_json(grid / 'suite.json')
os.kill(parent, signal.SIGSTOP)
try:
    record_state('recovering; parent scheduler suspended; existing workers continue')
    pending = []
    for name in jobs_to_retry:
        output, log = grid / name, grid / 'logs' / f'{name}.log'
        archive_incomplete(output, log)
        command = [sys.executable, '-m', 'experiments.llama.train', *manifest['extra'],
                   *manifest['jobs'][name], '--output', str(output)]
        pending.append(Job(name, command, log))
    record['commands'] = {job.name: job.command for job in pending}
    record_state('running recovery workers')
    record['failed'] = execute_jobs(pending, record['gpus'])
    record_state('recovery complete' if not record['failed'] else 'recovery failed; original retry policy remains')
finally:
    os.kill(parent, signal.SIGCONT)
    record['parent_resumed_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    write_json(record_path, record)
