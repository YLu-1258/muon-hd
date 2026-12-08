"""Drain current workers, then replace only the scheduler to change stage order."""
import json
import os
import signal
import subprocess
import time
from pathlib import Path

REPO=Path('/home/smahapatra/muon-hd')
ROOT=REPO/'runs/llama-review-followup-20261207'
COSINE=REPO/'runs/llama-review-cosine-transfer-20261207'


def process(pid):
    try:
        tail=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        command=Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')[:-1]
        return dict(pid=pid,state=tail[0],parent=int(tail[1]),started=tail[19],command=command)
    except (FileNotFoundError,ProcessLookupError): return None


def same_alive(record):
    now=process(record['pid'])
    return now and now['started']==record['started'] and now['state']!='Z'


record={'state':'preparing','events':[]}
def save(event,**fields):
    record.update(fields)
    record['events'].append(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),event=event))
    tmp=ROOT/'deadline-transition.json.tmp';tmp.write_text(json.dumps(record,indent=2)+'\n')
    tmp.replace(ROOT/'deadline-transition.json')
    print(event,flush=True)


def main():
    parent=process(int((ROOT/'launcher.pid').read_text()))
    if not parent or 'experiments.llama.reviewer' not in parent['command']:
        raise RuntimeError('Expected original reviewer scheduler; inspect before transitioning')
    record['old_parent']=parent
    # Pause only the scheduler; every existing GPU worker continues to completion.
    os.kill(parent['pid'],signal.SIGSTOP)
    replaced=False
    try:
        time.sleep(.5)
        workers=[]
        for path in Path('/proc').iterdir():
            if not path.name.isdigit(): continue
            p=process(int(path.name))
            if p and p['parent']==parent['pid'] and p['state']!='Z': workers.append(p)
        record['workers']=workers
        save('Scheduler paused; draining existing workers without interrupting training',state='draining')
        start=time.monotonic()
        while any(same_alive(p) for p in workers):
            if time.monotonic()-start>7200: raise TimeoutError('Drain exceeded two hours; resume original scheduler')
            time.sleep(10)
        ready=ROOT/'deadline-priority-ready.json'
        if not ready.exists(): raise RuntimeError('Priority runner not validated; resume original scheduler')
        waiting=process(int((COSINE/'launcher.pid').read_text()))
        if waiting and same_alive(waiting):
            if 'experiments.llama.cosine_transfer' not in waiting['command']:
                raise RuntimeError('Unexpected cosine process')
            state=json.loads((COSINE/'status.json').read_text())
            if state['state']!='waiting': raise RuntimeError('Cosine worker already active; do not overlap it')
            os.kill(waiting['pid'],signal.SIGTERM)
            for _ in range(100):
                if not same_alive(waiting): break
                time.sleep(.1)
            if same_alive(waiting): raise RuntimeError('Cosine waiting controller did not exit')
            state.update(state='queued-with-priority-controller',stages={},superseded_pid=waiting['pid'])
            (COSINE/'status.json').write_text(json.dumps(state,indent=2)+'\n')
        # SIGTERM is handled by the original scheduler after SIGCONT. Its workers have exited.
        os.kill(parent['pid'],signal.SIGTERM);os.kill(parent['pid'],signal.SIGCONT)
        for _ in range(300):
            if not same_alive(parent): break
            time.sleep(.1)
        if same_alive(parent): raise RuntimeError('Old scheduler did not exit')
        save('All current workers finished; original scheduler exited',state='replacing')
        with (ROOT/'deadline-launcher.log').open('ab') as log:
            new=subprocess.Popen(['bash','scripts/run_deadline_priority.sh'],cwd=REPO,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (ROOT/'launcher.pid').write_text(str(new.pid)+'\n')
        replaced=True
        for _ in range(100):
            state=json.loads((ROOT/'status.json').read_text())
            if state.get('pid')==new.pid and state.get('state')=='running': break
            if new.poll() is not None: raise RuntimeError('Priority scheduler exited on startup')
            time.sleep(.2)
        else: raise RuntimeError('Priority scheduler did not report ready')
        old_monitor=process(int((ROOT/'monitor.pid').read_text()))
        if old_monitor and any('monitor_llama_reproduction.py' in s for s in old_monitor['command']):
            os.kill(old_monitor['pid'],signal.SIGTERM)
        with (ROOT/'deadline-monitor.log').open('ab') as log:
            monitor=subprocess.Popen([str(REPO/'.venv/bin/python'),'scripts/monitor_llama_reproduction.py','--root',str(ROOT.resolve())],
                cwd=REPO,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (ROOT/'monitor.pid').write_text(str(monitor.pid)+'\n')
        save('Priority scheduler running; all original experiments retained',state='complete',new_pid=new.pid,monitor_pid=monitor.pid)
    except BaseException as error:
        save(str(error),state='failed',error=str(error))
        raise
    finally:
        if not replaced and same_alive(parent):
            os.kill(parent['pid'],signal.SIGCONT)
            save('Original scheduler resumed after unsuccessful transition')


if __name__=='__main__': main()
