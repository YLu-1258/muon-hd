"""Copy portable, checkpoint-free experiment evidence into the Git repository."""
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]
OUTPUT=REPO/'results/llama-20261207'
NAMES=['llama-reproduction-20261206-experiments','llama-review-followup-20261207',
       'llama-review-cosine-transfer-20261207']
ALLOWED={'.json','.jsonl','.md','.log','.txt','.png','.py','.sh','.patch','.failed'}


def portable_markdown(data,source,destination):
    def replace(match):
        target=match.group(2)
        if re.match(r'\w+://',target) or target.startswith('#'):return match.group(0)
        path=Path(target)
        if not path.is_absolute():path=source.parent/path
        path=path.resolve()
        for name in NAMES:
            origin=(REPO/'runs'/name).resolve()
            if path.is_relative_to(origin):
                path=OUTPUT/'campaigns'/name/path.relative_to(origin)
                break
        if path==REPO/'MONDAY_RESULTS.md':path=OUTPUT/'MONDAY_RESULTS.md'
        if path==REPO/'MONDAY_RESULTS.pdf':path=OUTPUT/'MONDAY_RESULTS.pdf'
        if path.is_relative_to(REPO):
            target=os.path.relpath(path,destination.parent)
        return match.group(1)+target+match.group(3)
    return re.sub(r'(!?\[[^\]]*\]\()([^\)]+)(\))',replace,data.decode()).encode()


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    manifest={}
    started=datetime.now(timezone.utc).isoformat()
    for name in NAMES:
        origin=(REPO/'runs'/name).resolve()
        for source in sorted(origin.rglob('*')):
            if not source.is_file() or source.is_symlink():continue
            if '__pycache__' in source.parts:continue
            if source.suffix not in ALLOWED and source.name!='environment.lock':continue
            destination=OUTPUT/'campaigns'/name/source.relative_to(origin)
            try:data=source.read_bytes()
            except FileNotFoundError:continue
            source_hash=hashlib.sha256(data).hexdigest()
            if source.suffix=='.jsonl' and data and not data.endswith(b'\n'):
                data=data[:data.rfind(b'\n')+1]
            if source.suffix=='.md':data=portable_markdown(data,source,destination)
            destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes(data)
            manifest[str(destination.relative_to(OUTPUT))]=dict(bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(),source_sha256=source_hash)
    for name in ['MONDAY_RESULTS.md','MONDAY_RESULTS.pdf','EXPERIMENT_SUMMARY.md','EXPERIMENT_SUMMARY.pdf',
                 'FINAL_RESULTS.md','FINAL_RESULTS.pdf']:
        source=REPO/name;destination=OUTPUT/name
        if not source.exists():continue
        data=source.read_bytes()
        if source.suffix=='.md':data=portable_markdown(data,source,destination)
        destination.write_bytes(data)
        manifest[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    states={name:json.loads((REPO/'runs'/name/'status.json').read_text()) for name in NAMES}
    snapshot=dict(started_utc=started,finished_utc=datetime.now(timezone.utc).isoformat(),
        campaign_states=states,files=len(manifest),total_bytes=sum(v['bytes'] for v in manifest.values()),
        note='File-by-file snapshot while remaining runs continue. Running statuses and metric prefixes are provisional. Markdown links are made repository-relative. Incomplete JSONL trailing lines are omitted.',
        excluded=['model weights and checkpoints, including temporary checkpoints','caches and original datasets',
                  'PID/lock/scratch files (environment.lock is retained)','synthetic smoke campaigns'],
        files_manifest=manifest)
    (OUTPUT/'SNAPSHOT.json').write_text(json.dumps(snapshot,indent=2)+'\n')
    print(json.dumps({k:snapshot[k] for k in ['started_utc','finished_utc','files','total_bytes']}))


if __name__=='__main__':main()
