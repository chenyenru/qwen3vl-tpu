"""Stage the v4 experiment on all 8 workers and verify a whole-tree sha256 (files + source/) against the controller."""
import hashlib,json,subprocess,sys
from pathlib import Path
sys.path.insert(0,'/home/rebecca/geo3k-8b-v4-v5p64-20261013')
from control import *
V3='/home/rebecca/geo3k-8b-v3-v5p64-20261011';BASE='/home/rebecca/geo3k-8b-v5p64-20261009'
FILES=['train_entry.py','train_worker.py','launch_worker_train.sh','config-train.yaml','protocol-train.json','protocol-train.sha256',
       'train-order-v2-240.json','train-excluded-always-right.json','checkpoint_archive.py','control.py']
TGZ=ROOT/'stage-v4.tgz'
subprocess.run(['tar','--exclude=__pycache__','--exclude=*.egg-info','--exclude=.git','--exclude=.ruff_cache','-czf',str(TGZ),'-C',str(ROOT),'source',*FILES],check=True)
MAN=("find source "+' '.join(FILES)+" -type f -not -path '*/__pycache__/*' -not -path '*.egg-info*' -print0 | sort -z | xargs -0 sha256sum | sha256sum")
want=subprocess.run(f'cd {ROOT} && {MAN}',shell=True,capture_output=True,text=True,check=True).stdout.split()[0]
assert (ROOT/'PAUSE').exists() or not (ROOT/'START_AUTHORIZED').exists(),'stage before authorizing the start'
prep=f'mkdir -p {ROOT} && cd {ROOT} && '+' && '.join(f'ln -sfn {BASE}/{l} {l}' for l in ['bin','dataset','hf-cache','model','venv'])+f' && cp -p {V3}/prepared.json prepared.json && echo ok'
print('prep',[r.stdout.strip() for r in parallel(prep,60)])
for i in range(8):scp_to(i,TGZ,f'/tmp/stage-v4.tgz',300).check_returncode()
got=[r.stdout.split()[0] if r.stdout.strip() else r.stderr[-200:] for r in parallel(f'cd {ROOT} && rm -rf source && tar xzf /tmp/stage-v4.tgz && rm -f /tmp/stage-v4.tgz && {MAN}',300)]
print(json.dumps(dict(want=want[:12],ok=all(g==want for g in got),got=[g[:12] for g in got])))
assert all(g==want for g in got)
