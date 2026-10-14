"""Stop-and-report guard for v3 (user-approved rule, 2026-10-11).

Every 2 minutes: read held-out results from rank 0's log and the latest W&B policy/logp_mean.
Trigger (after step 0): extraction_failures > GUARD_EXTRACTION_MAX (197 for v3) on a held-out eval, or sampled-token logp_mean < -0.92
(about twice v2's starting -0.46; a proxy for an entropy blow-up). On trigger: create PAUSE (supervisor
stops relaunching), SIGKILL the training processes (checkpoints are kept), print the reason and exit.
Exits quietly when the supervisor reports completion.
"""
import json,os,subprocess,sys,time
# Held-out extraction-failure threshold. Default 60 (2026-10-11 rule). User 2026-10-13: v3 step-0 baseline is 137
# (truncated answers count as failures), so the run uses baseline + 60 = 197 (GUARD_EXTRACTION_MAX=197).
EXTRACTION_MAX=int(os.environ.get('GUARD_EXTRACTION_MAX','60'))
sys.path.insert(0,'/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from control import *
WB='/home/rebecca/.venvs/wandb-guard/bin/python'  # durable venv (wandb 0.21.0, 2026-10-13); the old scratchpad venv was gone
def evals():
    r=ssh(1,'f='+str(ROOT)+'/logs/train-worker-1.log; n=$(grep -n TRAIN_ATTEMPT_START $f | tail -n 1 | cut -d: -f1); tail -n +${n:-1} $f | grep -a -o -E "TRAIN_EVAL_(RESULT=|ALREADY_DONE ).*"',60)
    # TRAIN_EVAL_RESULT=<json>, or on resume TRAIN_EVAL_ALREADY_DONE <json> (same summary)
    if r.returncode==1 and not r.stdout.strip():return []  # grep found no eval line yet (review 12)
    if r.returncode!=0:raise RuntimeError(f'eval read failed rc={r.returncode} {r.stderr[-200:]!r}')
    out=[]
    for l in r.stdout.splitlines():
        try:out.append(json.loads(l[l.index('{'):]))
        except (ValueError,json.JSONDecodeError):log("skipping unparsable eval line",l[:120])  # e.g. a line still being written
    return out
def logp():
    st=json.loads((ROOT/'supervisor-status.json').read_text());run=(st.get('observation') or {}).get('wandb')
    if not run:return None
    code=f"import wandb;r=wandb.Api(timeout=60).run('{run.split('wandb.ai/')[1].replace('/runs/','/')}');h=[x for x in r.scan_history(keys=['policy/logp_mean','_step'],page_size=1000)];print(h[-1]['_step'],h[-1]['policy/logp_mean']) if h else print('none')"
    out=subprocess.run([WB,'-c',code],capture_output=True,text=True,timeout=120).stdout.split()
    return (int(out[0]),float(out[1])) if len(out)==2 else None
KILL='pkill -KILL -u rebecca -f "geo3k-8b-v3-v5p64-20261011/[t]rain_(worker|entry)[.]py"; sleep 2; pgrep -u rebecca -fc "geo3k-8b-v3-v5p64-20261011/[t]rain_(worker|entry)[.]py" || true'
def log(*a):
    try:print(*a,flush=True)
    except Exception:pass  # a logging failure (e.g. disk full) must never stop the guard (review 12d)
HANDLED=set()  # triggers the user already overrode by removing PAUSE; not re-applied
def stop(reason):
    if reason in HANDLED:return
    # 2026-10-13 (review 12): PAUSE only prevents relaunch, so keep killing until every worker confirms no training process.
    # Review 12e: a relaunch already past the supervisor's PAUSE check could start after a confirmed kill, so the guard
    # never exits here: it keeps fencing (kill + check every 60 s) while PAUSE exists. If the user later removes PAUSE
    # (resume), it returns to normal monitoring.
    attempt=0;seen_pause=False
    while True:
        attempt+=1
        try:
            try:paused=(ROOT/'PAUSE').exists()
            except Exception as exc:paused=None;log('PAUSE check failed',repr(exc)[:200])
            if paused is False and seen_pause:log(json.dumps(dict(event='guard-resume',reason='PAUSE removed by user',at=time.strftime('%H:%M:%S',time.gmtime()))));HANDLED.add(reason);return
            if paused is False:
                try:(ROOT/'PAUSE').write_text('guard_v3b stop: '+reason+'\n');paused=True
                except Exception as exc:log('PAUSE write failed',repr(exc)[:200])  # still kill; retried next attempt
            seen_pause=seen_pause or bool(paused)
            try:res=[(r.returncode,r.stdout.strip()) for r in parallel(KILL,90)]
            except Exception as exc:res=[];log('stop attempt failed',repr(exc)[:200])
            confirmed=len(res)==8 and all(rc==0 and out=='0' for rc,out in res) and bool(paused)
            if attempt<=3 or not confirmed or attempt%30==0:  # quiet once fenced; a heartbeat every ~30 min
                log(json.dumps(dict(event='guard-stop',reason=reason,attempt=attempt,confirmed=confirmed,at=time.strftime('%H:%M:%S',time.gmtime()),hosts=res)))
        except Exception as exc:log('stop iteration failed',repr(exc)[:200])
        time.sleep(60)
def check():
    st=json.loads((ROOT/'supervisor-status.json').read_text())
    if not isinstance(st,dict):raise ValueError(f'status is {type(st).__name__}')
    if st.get('phase')=='completed':log('completed');sys.exit(0)
    try:found=evals()
    except Exception as exc:found=[];log('eval check failed',repr(exc)[:200])  # retried next cycle
    for e in found:
        try:hit=e['optimizer_step']>0 and e['extraction_failures']>EXTRACTION_MAX
        except Exception as exc:log('bad eval record',repr(exc)[:200],str(e)[:200]);continue
        if hit:stop(f"held-out step {e['optimizer_step']}: {e['extraction_failures']} extraction failures ({e.get('correct')}/601 correct)")
    try:
        lp=logp()
        if lp and lp[1]<-0.92:stop(f'logp_mean {lp[1]:.3f} at step {lp[0]} (< -0.92)')
    except Exception as exc:log('logp check failed',repr(exc)[:200])
while True:
    try:check()
    except Exception as exc:log('check failed',repr(exc)[:200])  # SystemExit (completed / stop confirmed) still exits
    time.sleep(120)
