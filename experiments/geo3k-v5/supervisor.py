"""Recovery supervisor for Qwen3-VL-8B Geo3K GRPO on zhuangl-v5p-64.

Observes the eight tracked wrappers, keeps the Jobman claim current, verifies completion, and relaunches
failed attempts from the latest finished checkpoint (or from the original model before the first checkpoint, step 16).
No provisioning, no killing of live processes, no cross-region copies. Launching the first attempt
requires the START_AUTHORIZED file; a PAUSE file stops relaunches.
"""
import sys
sys.path.insert(0,'/home/rebecca/controller/central-recovery-20260920')
sys.path.insert(0,'/home/rebecca/controller')
from control import *
import fcntl,hashlib,os,time,traceback
from jobman.database import Database
from jobman.external import ExternalRuns
from instance_retry import select as retry_select,permitted as retry_permitted
from recovery_failures import count_loss,preempted
import controller_guard

STATE=ROOT/'supervisor-state.json';STATUS=ROOT/'supervisor-status.json';EVENTS=ROOT/'supervisor-events.jsonl'
START=ROOT/'START_AUTHORIZED';PAUSE=ROOT/'PAUSE'
SHARD='train-seed0';TOTAL=64;BUCKET='rebecca_central1'
TICK_S=60
HEARTBEAT_STALE_S=180          # wrappers rewrite status every 10 s
STALL_S=3*3600                 # no optimizer progress or phase change (first attempt: compile + step-0 eval + rollout)
PARTIAL_S=45*60                # some wrappers alive, some exited (peers wait on 30-min coordination timeouts)
BACKOFF_AFTER=3;BACKOFF_S=30*60
ACTIVE={'LAUNCHING','RUNNING','UNKNOWN'}

def now():return time.time()
def persist(s):
    t=STATE.with_suffix('.tmp');t.write_text(json.dumps(s,indent=2));t.replace(STATE)
def event(s,kind,**kw):
    """Meaningful change: appended to the event log (and journal); the status file carries the latest."""
    rec=dict(at=now(),event=kind,**kw);s['last_event']=rec
    with EVENTS.open('a') as f:f.write(json.dumps(rec)+'\n')
    print('EVENT '+json.dumps(rec),flush=True)

class _Failed:
    """Stand-in result for a host whose ssh call raised (timeout, setup error): unknown evidence."""
    def __init__(self,exc):self.returncode=255;self.stdout='';self.stderr=f'{type(exc).__name__}: {exc}'[:300]

def safe_parallel(command,timeout=45,hosts=range(8)):
    """Like control.parallel, but one host's exception never aborts the others or the tick.

    Returns a list indexed by host (0..7); hosts not in ``hosts`` are not contacted and are None.
    """
    hosts=list(hosts)
    def one(i):
        try:return ssh(i,command(i) if callable(command) else command,timeout)
        except Exception as exc:return _Failed(exc)
    out=[None]*8
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for i,r in zip(hosts,pool.map(one,hosts)):out[i]=r
    return out

def observe_workers(attempt):
    code=f'''
from pathlib import Path
import json,os,time
R=Path({str(ROOT)!r});w=int(os.environ['W'])
p=R/'status'/f'train-worker-{{w}}.json'
if not p.exists():print(json.dumps(dict(worker=w,missing=True)));raise SystemExit(0)
s=json.loads(p.read_text());s['observed_at']=time.time()
s['same_boot']=s.get('boot_id')==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
s['child_exists']=bool(s.get('child_pid')) and Path('/proc/'+str(s['child_pid'])).exists()
s['wrapper_exists']=bool(s.get('wrapper_pid')) and Path('/proc/'+str(s['wrapper_pid'])).exists()
s['identity_matches']=s.get('attempt_id')=={attempt!r} and s.get('experiment_id')=={EXPERIMENT!r}
print(json.dumps(s))
'''
    rows=[]
    for i,r in enumerate(safe_parallel(lambda i:f'W={i} python3 -c '+shlex.quote(code),45)):
        if r.returncode:rows.append(dict(worker=i,error=(r.stderr or r.stdout)[-400:]));continue
        try:rows.append(json.loads(r.stdout))
        except ValueError:rows.append(dict(worker=i,error='invalid worker response'))
    return rows

def classify(rows,t):
    """Pure decision over one observation; unit-tested in test_preflight.py.

    Returns (kind, info): incomplete | running | succeeded | exited | partial.
    """
    if len(rows)!=8 or any(r.get('error') or r.get('missing') for r in rows):return 'incomplete',{}
    if not all(r.get('identity_matches') and r.get('same_boot') for r in rows):return 'incomplete',{'reason':'identity or boot mismatch'}
    alive=[bool(r.get('wrapper_exists') or r.get('child_exists')) for r in rows]
    steps=[r.get('optimizer_step') for r in rows]
    step=min(steps) if all(isinstance(x,int) for x in steps) else None
    durable=min((r.get('latest_durable_step') or 0) for r in rows)
    info=dict(step=step,durable=durable,phases=sorted({r.get('phase') for r in rows}),wandb=next((r['wandb_url'] for r in rows if r.get('wandb_url')),None))
    if all(alive):
        stale=[r['worker'] for r in rows if t-float(r.get('heartbeat_at') or 0)>HEARTBEAT_STALE_S]
        return ('incomplete',dict(info,reason=f'stale heartbeats {stale}')) if stale else ('running',info)
    if not any(alive):
        if all(r.get('state')=='SUCCEEDED' for r in rows) and step==TOTAL:return 'succeeded',info
        return 'exited',dict(info,states=sorted({str(r.get('state')) for r in rows}),exit_codes=sorted({str(r.get('exit_code')) for r in rows}))
    return 'partial',dict(info,alive=[i for i,a in enumerate(alive) if a])

def remote_python(worker,code,timeout=90):
    """Run a short GCS check on a worker (same region as the bucket); never copy data to the controller."""
    return ssh(worker,f'cd {ROOT} && PYTHONPATH={ROOT}:{ROOT}/source {ROOT}/venv/bin/python -c '+shlex.quote(code),timeout)

def latest_finished_checkpoint():
    """Largest step whose Orbax checkpoint is finalized in the bucket; None if none. Raises if unknown."""
    code=f'''
import json
from etils import epath
from orbax.checkpoint._src.path import step as st
root=epath.Path("gs://{BUCKET}/{EXPERIMENT}/checkpoints")
steps=[int(c.name) for c in root.iterdir() if c.name.isdigit() and st.is_checkpoint_finalized(c)] if root.exists() else []
print(json.dumps(max(steps) if steps else None))
'''
    for w in range(8):
        try:
            r=remote_python(w,code)
            if r.returncode==0:return json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:continue
    raise RuntimeError('could not determine the latest finished checkpoint from any worker')

def verify_completion():
    P=json.loads((ROOT/'protocol-train.json').read_text());manifest=hashlib.sha256((ROOT/'protocol-train.json').read_bytes()).hexdigest()
    code=f'''
import json,hashlib
from google.cloud import storage
from checkpoint_archive import checked_bucket
b,_=checked_bucket(storage.Client(),"{BUCKET}")
s=json.loads(b.blob("{EXPERIMENT}/evaluation/train-{manifest[:16]}/update-{TOTAL:06d}/summary.json").download_as_text())
assert s["total"]==601 and s["optimizer_step"]=={TOTAL} and s["manifest_sha256"]=="{manifest}"
rs=[x for x in b.list_blobs(prefix="{EXPERIMENT}/checkpoint-receipts/step-{TOTAL:06d}-")]
# 2026-10-13 (review 10): an attempt that died after committing the final checkpoint but before uploading its
# receipt resumes at TOTAL and skips the save, so the receipt would never appear. Recreate it from the finalized
# checkpoint's own commit metadata (create-once upload); only reached after every worker SUCCEEDED and the final
# evaluation summary above verified.
if not rs:
    import time
    meta=json.loads(b.blob("{EXPERIMENT}/checkpoints/{TOTAL}/_CHECKPOINT_METADATA").download_as_text())
    commit=meta.get("commit_timestamp_nsecs");assert commit,"step-{TOTAL} checkpoint not finalized"
    rec=dict(experiment_id="{EXPERIMENT}",step={TOTAL},rollout_step={TOTAL},uri="gs://{BUCKET}/{EXPERIMENT}/checkpoints/{TOTAL}",commit_timestamp_nsecs=commit,manifest_sha256="{manifest}",attempt=None,recorded_at=time.time(),restore_verified=False,recovered_by="supervisor.verify_completion")
    nb=b.blob("{EXPERIMENT}/checkpoint-receipts/step-{TOTAL:06d}-"+str(commit)+".json")
    if not nb.exists():nb.upload_from_string(json.dumps(rec),content_type="application/json",if_generation_match=0)
    rs=[nb]
assert rs,"no step-{TOTAL} receipt"
body=rs[-1].download_as_bytes();r=json.loads(body)
assert r["step"]=={TOTAL} and r["manifest_sha256"]=="{manifest}"
print(json.dumps(dict(uri=r["uri"],checksum="sha256:"+hashlib.sha256(body).hexdigest(),summary=s)))
'''
    for w in range(8):
        try:
            r=remote_python(w,code)
            if r.returncode==0:return json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:continue
    raise RuntimeError('final evaluation summary or final-step receipt could not be verified')

ABSENCE_PROBE=('pgrep -u rebecca -f "geo3k-8b-v5-v5p64-20261013/[t]rain_(worker|entry)[.]py" >/dev/null; p=$?; '
               'd=$(ls /dev/vfio 2>/dev/null | grep -c "^[0-9]"); '
               'o=$(sudo -n fuser /dev/vfio/[0-9]* 2>&1); f=$?; '
               'echo "p=$p f=$f d=$d o=${#o}"')
ABSENT_ANSWER='p=1 f=1 d=4 o=0'  # no wrapper/entry process; 4 TPU device nodes present; fuser found no user and printed nothing

def absent_from(results):
    """Pure: every host answered with exactly ABSENT_ANSWER. Missing devices, sudo/fuser errors or any output are unknown."""
    return len(results)==8 and all(r.returncode==0 and r.stdout.strip()==ABSENT_ANSWER for r in results)

def absent_everywhere():
    return absent_from(safe_parallel(ABSENCE_PROBE,45))

def diagnose(attempt):
    """Keep each host's log tail once fetched; retries fetch only hosts still missing. Returns (path, signals, complete)."""
    d=ROOT/f'failure-diagnosis-{attempt[:8]}';d.mkdir(exist_ok=True)
    missing=[i for i in range(8) if not (d/f'worker-{i}.log').exists()]
    if missing:
        tails=safe_parallel(lambda i:f'tail -n 40 {ROOT}/logs/train-worker-{i}.log',30,hosts=missing)
        for i in missing:
            r=tails[i]
            if r.returncode==0:(d/f'worker-{i}.log').write_text(r.stdout[-5000:])
            else:(d/f'worker-{i}.fetch-error').write_text(r.stderr)
    parts=[]
    for i in range(8):
        f=d/f'worker-{i}.log';e=d/f'worker-{i}.fetch-error'
        parts.append(f'===== worker {i} =====\n'+(f.read_text() if f.exists() else 'FETCH FAILED: '+(e.read_text() if e.exists() else 'not attempted')))
    text='\n'.join(parts);path=ROOT/f'failure-diagnosis-{attempt[:8]}.log';path.write_text(text)
    keys=['RESOURCE_EXHAUSTED','out of memory','DEADLINE_EXCEEDED','Traceback','RuntimeError','ValueError','preempt','UNAVAILABLE','refused','failed on ranks']
    return str(path),sorted({k for k in keys if k in text}),all((d/f'worker-{i}.log').exists() for i in range(8))

def launch_attempt(s,node,reason):
    from launch_train import launch
    resume=latest_finished_checkpoint()
    best=s.get('best_progress') or 0
    if resume is None and best:event(s,'lost-progress',optimizer_steps=best,reason='no finished checkpoint; restarting from the original model')
    elif resume is not None and best>resume:event(s,'lost-progress',optimizer_steps=best-resume,resume_step=resume)
    launch(resume)
    claim=json.loads((ROOT/'claim-train.json').read_text())
    s.update(attempt=claim['run_id'],attempt_started_at=now(),resume_step=resume,optimizer_step=resume,phases=None,last_change_at=now(),phase='launched',partial_since=None,partial_reported=False,stall_reported=False)
    s.setdefault('launches',[]).append(dict(run_id=claim['run_id'],at=now(),resume_step=resume,instance_id=str(node.get('id')),reason=reason))
    event(s,'launched',run_id=claim['run_id'],resume_step=resume,reason=reason)

def tick(s):
    db=Database();ex=ExternalRuns(db)
    life=db.experiment_states().get(EXPERIMENT)
    runs=[r for r in ex.rows(EXPERIMENT) if r['shard_id']==SHARD]
    current=runs[-1] if runs else None
    t=now()
    # Completion is reconciled from Jobman, so a crash between SUCCEEDED and COMPLETED is finished on the next tick.
    if life is not None and life['lifecycle']=='COMPLETED':s['phase']='completed';return
    if current and current['state']=='SUCCEEDED':
        if life is not None and life['lifecycle']=='ACTIVE':
            db.set_experiment_lifecycle(EXPERIMENT,'COMPLETED',note=f"training attempt {current['run_id'][:8]} SUCCEEDED; output {current.get('output_uri')}")
            event(s,'completed-reconciled',run_id=current['run_id'],output_uri=current.get('output_uri'))
        s['phase']='completed';return
    if life is None or life['lifecycle']!='ACTIVE':s['phase']='experiment-not-active';return
    if not START.exists():s['phase']='awaiting-start-authorization';return
    if current and current['state'] in ACTIVE:
        # The active attempt is adopted from Jobman (the claim row carries its token), so a failed launcher write or a
        # supervisor crash cannot leave this supervisor tracking a stale attempt.
        claim=dict(run_id=current['run_id'],claim_token=current['claim_token'])
        if s.get('attempt')!=current['run_id']:
            receipt={}
            try:
                r=json.loads((ROOT/'train-launch-receipt.json').read_text())
                if r.get('run_id')==current['run_id']:receipt=r
            except (OSError,ValueError):pass
            s.update(attempt=current['run_id'],attempt_started_at=float(current['created_at']),resume_step=receipt.get('resume_step'),optimizer_step=receipt.get('resume_step'),
                     phases=None,last_change_at=t,phase='adopted',partial_since=None,partial_reported=False,stall_reported=False)
            event(s,'attempt-adopted',run_id=current['run_id'],state=current['state'],resume_step=receipt.get('resume_step'))
        rows=observe_workers(current['run_id'])
        kind,info=classify(rows,t);s['observation']=dict(kind=kind,at=t,**info)
        positively_alive=any(r.get('wrapper_exists') or r.get('child_exists') for r in rows if not r.get('error'))
        if kind=='running':
            s.pop('blocker',None);s['partial_since']=None
            ex.observe(claim['claim_token'],'RUNNING',detail=json.dumps(dict(run_id=current['run_id'],progress=dict(completed=info['step'],total=TOTAL),phases=info['phases'],wandb=info['wandb'])))
            if info['phases']!=s.get('phases'):s['phases']=info['phases'];s['last_change_at']=t
            step=info['step']
            if isinstance(step,int) and step>(s.get('optimizer_step') or -1):
                s['optimizer_step']=step;s['last_change_at']=t;s['phase']='training'
                if step>(s.get('best_progress') or 0):s['best_progress']=step
                s['failures_without_progress']=0
                db.record_workload_heartbeat(EXPERIMENT,job_id=None,phase='training',completed_units=step,total_units=TOTAL,detail=json.dumps(dict(run_id=current['run_id'],durable_step=info['durable'],wandb=info['wandb'])))
                rs=s.get('resume_step')
                if rs is not None and step>rs and s.get('restore_verified',{}).get('step')!=rs:
                    s['restore_verified']=dict(step=rs,subsequent_step=step,attempt=current['run_id'],at=t);event(s,'restore-verified',step=rs,subsequent_step=step)
                if s.get('reported_step',0)//20!=step//20:s['reported_step']=step;event(s,'progress',optimizer_step=step,durable_step=info['durable'])
            if t-float(s.get('last_change_at') or t)>STALL_S and not s.get('stall_reported'):
                s['stall_reported']=True;event(s,'stalled',since=s.get('last_change_at'),step=step,note='no optimizer progress or phase change; not killing live processes')
            elif t-float(s.get('last_change_at') or t)<=STALL_S:s['stall_reported']=False
            return
        if kind=='succeeded':
            result=verify_completion()
            ex.observe(claim['claim_token'],'SUCCEEDED',detail=json.dumps(dict(run_id=current['run_id'],summary=result['summary'])),output_uri=result['uri'],output_checksum=result['checksum'])
            db.set_experiment_lifecycle(EXPERIMENT,'COMPLETED',note=f"{TOTAL} optimizer steps (v5); final held-out {result['summary']['correct']}/601; checkpoint {result['uri']}")
            s['phase']='completed';event(s,'completed',uri=result['uri'],heldout=result['summary']);return
        if kind=='partial':
            s['partial_since']=s.get('partial_since') or t;s['phase']='partial-exit'
            if t-s['partial_since']>PARTIAL_S and not s.get('partial_reported'):
                s['partial_reported']=True;event(s,'partial-exit',alive=info.get('alive'),note='some wrappers exited while others run; not killing live processes')
            return
        if kind=='incomplete':
            s['phase']='observation-incomplete';s['blocker']=info.get('reason','missing worker evidence; no restart or idleness inferred')
            p=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',TPU,'--project=vision-mix','--zone='+ZONE,'--format=json'],capture_output=True,text=True,timeout=60)
            if p.returncode!=0 and 'NOT_FOUND' in (p.stderr+p.stdout) and not positively_alive:
                # Positive cloud NOT_FOUND counts as absence; any other API error does not.
                ex.observe(claim['claim_token'],'ABSENT',detail='TPU node NOT_FOUND');s['phase']='pending-capacity';event(s,'tpu-missing',tpu=TPU);return
            if p.returncode==0:
                node=json.loads(p.stdout)
                if node.get('state')=='PREEMPTED' and not positively_alive:
                    ex.observe(claim['claim_token'],'ABSENT',detail=json.dumps({'capacity_recovery':{'vm_state':'PREEMPTED','observed_at':t}}));s['phase']='pending-capacity';event(s,'tpu-preempted',tpu=TPU);return
            started=float(s.get('attempt_started_at') or current['created_at'])
            if t-started>900 and not positively_alive and absent_everywhere():
                # Wrappers never produced this attempt's status files and none is running on any host.
                ex.observe(claim['claim_token'],'ABSENT',detail='no wrapper for this attempt on any host 15 min after launch')
                if not s.get('never_started_reported')==current['run_id']:s['never_started_reported']=current['run_id'];event(s,'launch-never-started',run_id=current['run_id'])
            return
        # kind == 'exited': every wrapper and child has exited without success.
        if current['run_id'] not in s.setdefault('diagnosed',[]):
            node=json.loads((ROOT/'cloud.json').read_text())
            p=subprocess.run(['gcloud','compute','tpus','tpu-vm','describe',TPU,'--project=vision-mix','--zone='+ZONE,'--format=json'],capture_output=True,text=True,timeout=60)
            evidence=json.loads(p.stdout) if p.returncode==0 else {}
            if evidence:node=evidence
            retry_select(s,node);count_loss(s,current['run_id'],evidence)
            path,signals,complete=diagnose(current['run_id'])
            if complete:s['diagnosed'].append(current['run_id'])
            if current['run_id'] not in s.setdefault('failure_reported',[]):
                s['failure_reported'].append(current['run_id'])
                event(s,'attempt-failed',run_id=current['run_id'],states=info.get('states'),exit_codes=info.get('exit_codes'),step=info.get('step'),durable=info.get('durable'),diagnosis=path,signals=signals,failures_without_progress=s.get('failures_without_progress'),preempted=preempted(evidence))
        if absent_everywhere():
            ex.observe(claim['claim_token'],'ABSENT',detail='all eight wrappers and children exited; every host shows no wrapper/entry process and no TPU device holder')
        s['phase']='awaiting-loss-fence'
        return
    # No active attempt: launch the first one, or relaunch after a fenced loss.
    if PAUSE.exists():s['phase']='paused';return
    node=cloud()
    count=retry_select(s,node)
    if not retry_permitted(s,node):s['phase']='retry-limit';s['blocker']=f'JOBMAN_RETRY_LIMIT reached ({count}) on instance {node.get("id")}';return
    last=(s.get('launches') or [{}])[-1].get('at',0)
    if count>=BACKOFF_AFTER and t-last<BACKOFF_S:
        s['phase']='backoff';s['blocker']=f'{count} failed attempts without progress on instance {node.get("id")}; next retry after backoff; see failure-diagnosis-*.log';return
    launch_attempt(s,node,'first launch' if not runs else f'recovery after {current["state"]} attempt {current["run_id"][:8]}')

GUARD=controller_guard.Guard(ROOT,'geo3k-8b-v5-v5p64-20261013-supervisor.service',
    required=['control.py','launch_train.py','launch_worker_train.sh','train_entry.py','train_worker.py','config-train.yaml','protocol-train.json','protocol-train.sha256','train-order-v2-240.json','checkpoint_archive.py','storage-test.json'],
    watch=[ROOT/'supervisor.py',ROOT/'control.py',ROOT/'launch_train.py','/home/rebecca/controller/central-recovery-20260920/instance_retry.py','/home/rebecca/controller/central-recovery-20260920/recovery_failures.py'])

def write_status(s):
    st=dict(at=now(),experiment_id=EXPERIMENT,tpu=TPU,phase=s.get('phase'),attempt=s.get('attempt'),optimizer_step=s.get('optimizer_step'),total=TOTAL,
            resume_step=s.get('resume_step'),restore_verified=s.get('restore_verified'),failures_without_progress=s.get('failures_without_progress'),
            instance=s.get('retry_instance_id_failures_without_progress'),observation=s.get('observation'),blocker=s.get('blocker'),
            last_event=s.get('last_event'),controller_error=s.get('controller_error'),controller=dict(code_sha=GUARD.sha,pid=os.getpid(),started_at=GUARD.started),
            start_authorized=START.exists(),paused=PAUSE.exists())
    t=STATUS.with_suffix('.tmp');t.write_text(json.dumps(st,indent=2));t.replace(STATUS)

def main():
    with (ROOT/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        GUARD.preflight()
        s=json.loads(STATE.read_text()) if STATE.exists() else {'failures_without_progress':0}
        while True:
            GUARD.tick()
            try:
                tick(s);s.pop('controller_error',None)
            except Exception as exc:
                s['controller_error']=f'{type(exc).__name__}: {exc}'[:500]
                print(traceback.format_exc(),flush=True)
            s['checked_at']=now()
            try:persist(s);write_status(s)
            except Exception:print('STATUS_WRITE_FAILED\n'+traceback.format_exc(),flush=True)
            time.sleep(TICK_S)

if __name__=='__main__':main()
