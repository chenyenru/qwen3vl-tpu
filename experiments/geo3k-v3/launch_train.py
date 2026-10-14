"""Launch (or resume) Qwen3-VL-8B Geo3K GRPO on zhuangl-v5p-64. Not run during preparation.

usage: launch_train.py [--resume-step N]
"""
from control import *
import argparse,hashlib,netrc,time
from jobman.database import Database
from jobman.external import ExternalRuns
SHARD='train-seed0-cont384'
WANDB_WORKER=1  # physical worker that became JAX rank 0 in every launch on this TPU so far

def record_failed_launch(ex,claim,exc):
    """Record a failed launch for Jobman without overstating what is known.

    Jobman releases a claim only after two positive absence observations >=30 s apart and >=10 min
    after the claim (jobman/external.py); the recovery supervisor makes the later observation. Here we
    record the first one only if every host positively shows no wrapper (pgrep exit 1); an SSH failure
    or a live wrapper is recorded as UNKNOWN instead.
    """
    try:
        probes=parallel('pgrep -u rebecca -f "geo3k-8b-v3-v5p64-20261011/[t]rain_worker.py" >/dev/null; echo rc=$?',timeout=45)
        absent=all(r.returncode==0 and r.stdout.strip()=='rc=1' for r in probes)  # exactly 1 = no match; 127/2/3 etc. prove nothing
    except Exception:
        absent=False
    detail=f'launch failed: {exc!r}'[:300]
    ex.observe(claim['claim_token'],'ABSENT' if absent else 'UNKNOWN',detail=detail+(' ; all 8 hosts show no wrapper' if absent else ' ; wrapper absence not established'))
    print(('Recorded first ABSENT' if absent else 'Recorded UNKNOWN')+' for the failed launch; Jobman frees the claim only after a second absence observation >=30 s later and >=10 min after the claim.')

def launch(resume_step=None):
    # Every fallible preflight runs before the Jobman claim, so a failed preflight leaves no claim behind.
    info=cloud();idle()
    db=Database();ex=ExternalRuns(db)
    runs=ex.rows(EXPERIMENT)
    assert not [r for r in runs if r['state'] in {'LAUNCHING','RUNNING','UNKNOWN'}],'an attempt is already active'
    sha=(ROOT/'protocol-train.sha256').read_text().strip()
    checks=parallel(f'test -s {ROOT}/prepared.json && test -f {ROOT}/train_entry.py && test "$(sha256sum {ROOT}/protocol-train.json | cut -d" " -f1)" = {sha}')
    assert all(r.returncode==0 for r in checks),'Staging incomplete or manifest mismatch'
    # Send only the W&B credential, only to the logging worker.
    auth=netrc.netrc().authenticators('api.wandb.ai');assert auth and auth[2]
    r=subprocess.run(['ssh','-o','BatchMode=yes',*ssh_options(WANDB_WORKER),'-i',KEY,'rebecca@'+hosts()[WANDB_WORKER],f'umask 077; mkdir -p {ROOT}/.auth; cat >{ROOT}/.auth/wandb'],input=auth[2],text=True,capture_output=True,timeout=30);r.check_returncode()
    if SHARD not in {r['shard_id'] for r in runs}:db.register_experiment_shards(EXPERIMENT,[SHARD])
    claim=ex.claim(EXPERIMENT,SHARD,RESOURCE,expected_tpu_name=TPU)
    try:
        p=ROOT/'claim-train.json';p.write_text(json.dumps(claim));p.chmod(0o600)
        deadline=int(time.time())+300;server=info['networkEndpoints'][0]['ipAddress']
        tail='' if resume_step is None else f' {int(resume_step)}'
        results=parallel(lambda i:f'nohup bash {ROOT}/launch_worker_train.sh {i} {server} {claim["run_id"]} {deadline}{tail} >{ROOT}/train-wrapper-{i}.log 2>&1 </dev/null &',timeout=45)
        (ROOT/'train-launch-receipt.json').write_text(json.dumps(dict(at=time.time(),tpu=TPU,instance_id=info['id'],coordinator=server,resume_step=resume_step,run_id=claim['run_id'],results=[dict(worker=i,rc=r.returncode,stderr=r.stderr[-1000:]) for i,r in enumerate(results)])))
        assert all(r.returncode==0 for r in results),'wrapper launch failed on some workers'
    except Exception as exc:
        record_failed_launch(ex,claim,exc)
        raise
    try:db.record_workload_heartbeat(EXPERIMENT,job_id=None,phase='process-started',completed_units=resume_step or 0,total_units=384,detail=json.dumps(dict(status_pattern=str(ROOT/'status/train-worker-{worker}.json'),log_pattern=str(ROOT/'logs/train-worker-{worker}.log'),manifest=str(ROOT/'protocol-train.json'))))
    except Exception as exc:print('WARNING: wrappers launched but heartbeat not recorded: '+repr(exc)[:200])
    print('Launched tracked training wrappers on eight workers; optimizer progress not yet verified')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--resume-step',type=int);launch(argparse.ArgumentParser.parse_args(a).resume_step)
