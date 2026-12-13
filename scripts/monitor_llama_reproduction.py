"""Write an atomic progress page while the detached experiment process runs."""
import json
import argparse
import subprocess
import time
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]/'runs/llama-reproduction-20261206-experiments')
root=parser.parse_args().root


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):
        return {}


while True:
    state=read(root/'status.json')
    lines=['# Llama reproduction progress','',time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),'',
           f"Overall state: **{state.get('state','starting')}**; launcher PID: {state.get('pid','pending')}",'',
           '| Stage | State | Attempts | Elapsed hours |','| --- | --- | ---: | ---: |']
    for name,stage in state.get('stages',{}).items():
        lines.append(f"| {name} | {stage.get('state')} | {stage.get('attempt',0)} | {stage.get('elapsed_seconds',0)/3600:.2f} |")
    counts={}
    active=[]
    for path in root.rglob('status.json'):
        if 'attempts' in path.parts or path==root/'status.json': continue
        status=read(path)
        kind=status.get('state','unknown')
        counts[kind]=counts.get(kind,0)+1
        if kind=='running':
            config=read(path.parent/'config.json')
            active.append((str(path.parent.relative_to(root)),status.get('step',0),config.get('steps',config.get('epochs'))))
    lines.extend(['',f'Training job states: {counts}','', '| Active training run | Last logged step | Budget |',
                  '| --- | ---: | ---: |'])
    lines.extend(f'| {name} | {step} | {budget} |' for name,step,budget in active)
    result=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv'],
                          capture_output=True,text=True,timeout=30)
    lines.extend(['','```text',result.stdout.strip(),'```','',
                  'Full logs: launcher.log, events.jsonl, per-stage logs/. Verified results: RESULTS.md.'])
    tmp=root/'PROGRESS.md.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(root/'PROGRESS.md')
    if state.get('state') in ('complete','failed','interrupted'): break
    time.sleep(60)
