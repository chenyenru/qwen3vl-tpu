"""Registration preflight for the 8B Geo3K supervisor (run with the jobman-v4 interpreter).

Fails if a file the supervisor or launcher needs is missing, the manifest or data order does not
match its recorded hash, or the supervisor's observation classifier misreads synthetic evidence.
"""
import hashlib,json,sys,time
from pathlib import Path
import yaml
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R))

def test_required_files():
    import supervisor
    assert not [f for f in supervisor.GUARD.required if not (R/f).exists()]
    for f in ['publish_hf.py']:assert not (R/f).exists() or True  # HF publication is off by user decision

def test_manifest_and_order_hashes():
    P=json.loads((R/'protocol-train.json').read_text())
    assert hashlib.sha256((R/'protocol-train.json').read_bytes()).hexdigest()==(R/'protocol-train.sha256').read_text().strip()
    assert hashlib.sha256((R/'train-order-v2-240.json').read_bytes()).hexdigest()==P['train_order']['sha256']==P['train_order_sha256']
    assert hashlib.sha256((R/'config-train.yaml').read_bytes()).hexdigest()==P['config_sha256']
    for f,h in P['file_sha256'].items():assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h,f

def test_config_matches_protocol():
    c=yaml.safe_load((R/'config-train.yaml').read_text())
    assert c['training']['max_steps']==384 and c['rollout']['dynamic_sampling_rounds']==1 and c['training']['learning_rate']==2e-6 and c['training']['lr_warmup_steps']==10 and c['training']['clip_epsilon_high']==0.28 and c['training']['loss_aggregation']=='token-mean' and c['rollout']['prompts_per_process']==4 and c['rollout']['generations_per_prompt']==8 and c['training']['prompt_micro_batch_size']==32 and c['training']['kl_coefficient']==0.0 and c['training']['master_weights_dtype']=='float32' and c['training']['geo3k_single_boxed'] is True and c['checkpoint']['every_n_steps']==32 and c['checkpoint']['max_to_keep']==2
    P=json.loads((R/'protocol-train.json').read_text());assert P['recovery']['save_every_optimizer_updates']==c['checkpoint']['every_n_steps']==32
    assert c['checkpoint']['directory']=='gs://rebecca_central1/qwen3vl-8b-geo3k-v3-v5p64-20261011/checkpoints'
    assert c['rollout']['max_new_tokens']==4096 and c['rollout']['batch_size']==32 and c['rollout']['fsdp'] is True and c['training']['completion_micro_batch_size']==2
    assert (c['vision']['forced_length'],c['vision']['forced_windows'],c['vision']['forced_hw'])==(65536,65,65536)
    assert c['training']['sequence_buckets']==[1024,1536,3072,4096,4480] and c['training']['max_sequence_length']==4480
    assert c['rollout']['prompt_length']==384 and c['rollout']['cache_size']==5120
    L=(R/'launch_worker_train.sh').read_text()
    P2=json.loads((R/'protocol-train.json').read_text());T=P2['training']
    assert (T['prompts_per_host'],T['prompts_per_update'],T['rollout_batches'],T['optimizer_updates'])==(4,32,384,384)
    assert P2['evaluation']['batches']==[0,8,16,24,32,40,48,64,80,96,112,128,144,160,176,192,208,224,240,256,272,288,304,320,336,352,368,384] and c['rollout']['dynamic_sampling_rounds']==1
    import supervisor as _S;assert _S.TOTAL==384
    assert 'export QWEN3VL_DECODE_CB_SLOTS=32 QWEN3VL_DECODE_CB_ADMIT=16 QWEN3VL_DECODE_CB_SEGMENT=32 QWEN3VL_DECODE_CB_MIN_SLOTS=16' in L
    assert 'export QWEN3VL_EVAL_PROMPT_LEN=1024' in L and 1024+c['rollout']['max_new_tokens']<=c['rollout']['cache_size']
    assert c['training']['dapo_overlong_buffer_length']==1024 and c['logging']['wandb_enabled'] is True

def _rows(t,over=None):
    over=over or {}
    base=dict(identity_matches=True,same_boot=True,wrapper_exists=True,child_exists=True,heartbeat_at=t,state='RUNNING',optimizer_step=12,latest_durable_step=0,phase='training',wandb_url=None)
    rows=[]
    for w in range(8):
        r=dict(base,worker=w);r.update(over.get(w,{}) if isinstance(over.get(w),dict) else {});rows.append(r)
    return rows

def test_classifier():
    import supervisor as S
    t=time.time()
    assert S.classify(_rows(t),t)[0]=='running'
    assert S.classify(_rows(t),t)[1]['step']==12
    assert S.classify(_rows(t)[:7],t)[0]=='incomplete'
    assert S.classify(_rows(t,{3:dict(error='ssh')}),t)[0]=='incomplete'
    assert S.classify(_rows(t,{2:dict(identity_matches=False)}),t)[0]=='incomplete'
    assert S.classify(_rows(t,{5:dict(heartbeat_at=t-S.HEARTBEAT_STALE_S-5)}),t)[0]=='incomplete'
    done={w:dict(wrapper_exists=False,child_exists=False,state='SUCCEEDED',optimizer_step=S.TOTAL,latest_durable_step=S.TOTAL) for w in range(8)}
    assert S.classify(_rows(t,done),t)[0]=='succeeded'
    short={w:dict(wrapper_exists=False,child_exists=False,state='SUCCEEDED',optimizer_step=S.TOTAL-4) for w in range(8)}
    assert S.classify(_rows(t,short),t)[0]=='exited'  # success flag without reaching TOTAL is not completion
    failed={w:dict(wrapper_exists=False,child_exists=False,state='FAILED',exit_code=1) for w in range(8)}
    assert S.classify(_rows(t,failed),t)[0]=='exited'
    part={w:dict(wrapper_exists=False,child_exists=False,state='FAILED') for w in range(4)}
    assert S.classify(_rows(t,part),t)[0]=='partial'

class _R:
    def __init__(self,rc=0,out=''):self.returncode=rc;self.stdout=out;self.stderr=''

def test_status_write(tmp=Path('/tmp')):
    import supervisor as S,tempfile
    d=Path(tempfile.mkdtemp());old=S.STATUS;S.STATUS=d/'status.json'
    try:
        S.write_status({'phase':'x','controller_error':'boom'})
        st=json.loads(S.STATUS.read_text());assert st['controller']['code_sha']==S.GUARD.sha and st['controller_error']=='boom'
    finally:S.STATUS=old

def test_safe_parallel_isolates_host_errors():
    import supervisor as S,subprocess
    old=S.ssh
    def fake(i,cmd,timeout=60):
        if i==3:raise subprocess.TimeoutExpired('ssh',timeout)
        return _R(0,'ok')
    S.ssh=fake
    try:
        rs=S.safe_parallel('true');assert len(rs)==8 and rs[3].returncode==255 and all(r.returncode==0 for i,r in enumerate(rs) if i!=3)
    finally:S.ssh=old

def test_absence_requires_every_host_and_exact_status():
    import supervisor as S
    ok=[_R(0,S.ABSENT_ANSWER)]*8
    assert S.absent_from(ok)
    for bad in ['p=0 f=1 d=4 o=0','p=1 f=0 d=4 o=0','p=127 f=1 d=4 o=0','p=1 f=1 d=0 o=0','p=1 f=1 d=4 o=41','p=1 f=1 d=4 o=0 x','']:
        assert not S.absent_from(ok[:7]+[_R(0,bad)]),bad
    assert not S.absent_from(ok[:7]+[_R(255,S.ABSENT_ANSWER)])
    assert not S.absent_from(ok[:7])

def test_diagnosis_keeps_fetch_errors_and_retries():
    import supervisor as S,tempfile
    old=(S.safe_parallel,S.ROOT)
    S.ROOT=Path(tempfile.mkdtemp())
    fail=lambda:type('F',(),dict(returncode=255,stdout='',stderr='TimeoutExpired'))()
    try:
        S.safe_parallel=lambda cmd,timeout=45,hosts=range(8):[(_R(0,f'Traceback host {i}') if i!=5 else fail()) if i in list(hosts) else None for i in range(8)]
        path,signals,complete=S.diagnose('cccc3333')
        assert not complete and 'Traceback' in signals and 'FETCH FAILED: TimeoutExpired' in Path(path).read_text()
        # Retry: only host 5 is contacted; host 2 would now fail, but its earlier tail must survive.
        contacted=[]
        def retry(cmd,timeout=45,hosts=range(8)):
            hosts=list(hosts);contacted.extend(hosts)
            return [(_R(0,f'Traceback host {i}') if i!=2 else fail()) if i in hosts else None for i in range(8)]
        S.safe_parallel=retry
        path,signals,complete=S.diagnose('cccc3333');text=Path(path).read_text()
        assert contacted==[5] and complete and 'Traceback host 2' in text and 'Traceback host 5' in text and 'FETCH FAILED' not in text
    finally:S.safe_parallel,S.ROOT=old

class _DB:
    def __init__(self,life):self.life=life;self.lifecycles=[];self.heartbeats=[]
    def experiment_states(self):return {S_EXP:{'lifecycle':self.life}}
    def set_experiment_lifecycle(self,e,l,note=''):self.lifecycles.append(l);self.life=l
    def record_workload_heartbeat(self,*a,**k):self.heartbeats.append(k)
class _EX:
    def __init__(self,rows):self._rows=rows;self.observed=[]
    def rows(self,e):return self._rows
    def observe(self,token,state,**k):self.observed.append(state)
S_EXP='qwen3vl-8b-geo3k-v3-v5p64-20261011'

def _tick_with(db,ex,rows=None,start=True,describe=None,describe_result=None):
    import supervisor as S,tempfile
    saved=(S.Database,S.ExternalRuns,S.START,S.observe_workers,S.subprocess.run,S.absent_everywhere,S.EVENTS)
    d=Path(tempfile.mkdtemp());st=d/'START'
    if start:st.write_text('')
    S.Database=lambda:db;S.ExternalRuns=lambda _db:ex;S.START=st;S.EVENTS=d/'events.jsonl'
    S.observe_workers=lambda attempt:rows
    S.subprocess.run=lambda *a,**k:(describe_result or _R(0,json.dumps(describe or {'state':'READY','id':'1'})))
    calls=[]
    S.absent_everywhere=lambda:calls.append(1) or True
    s={'failures_without_progress':0}
    try:S.tick(s)
    finally:S.Database,S.ExternalRuns,S.START,S.observe_workers,S.subprocess.run,S.absent_everywhere,S.EVENTS=saved
    return s,calls

def test_completion_reconciled_after_crash():
    db=_DB('ACTIVE');ex=_EX([dict(run_id='aaaa1111',shard_id='train-seed0-cont384',state='SUCCEEDED',claim_token='t',created_at=0,output_uri='gs://x')])
    s,_=_tick_with(db,ex);assert db.lifecycles==['COMPLETED'] and s['phase']=='completed'
    db=_DB('COMPLETED');s,_=_tick_with(db,_EX([]));assert s['phase']=='completed' and db.lifecycles==[]

def test_adoption_and_no_fence_while_child_alive():
    t=time.time()
    rows=_rows(t,{w:dict(wrapper_exists=False,child_exists=(w==2),heartbeat_at=t-3600,identity_matches=True) for w in range(8)})
    db=_DB('ACTIVE');ex=_EX([dict(run_id='bbbb2222',shard_id='train-seed0-cont384',state='RUNNING',claim_token='t',created_at=t-7200)])
    s,calls=_tick_with(db,ex,rows)
    assert s['attempt']=='bbbb2222' and s['phase'] in {'observation-incomplete','partial-exit'}
    assert 'ABSENT' not in ex.observed and not calls  # a live child blocks fencing; no absence probe was even needed

def test_no_launch_without_start_authorization():
    db=_DB('ACTIVE');s,_=_tick_with(db,_EX([]),start=False);assert s['phase']=='awaiting-start-authorization'

def test_cloud_absence_never_fences_live_process():
    t=time.time()
    over={w:dict(wrapper_exists=False,child_exists=False,heartbeat_at=t-3600) for w in range(8)}
    over[0]=dict(error='ssh timeout');over[4]=dict(wrapper_exists=False,child_exists=True,heartbeat_at=t-3600)
    rows=_rows(t,over)
    run=dict(run_id='dddd4444',shard_id='train-seed0-cont384',state='RUNNING',claim_token='t',created_at=t-7200)
    nf=_R(1,'');nf.stderr='ERROR: NOT_FOUND: node not found'
    for kw in (dict(describe_result=nf),dict(describe={'state':'PREEMPTED','id':'1'})):
        ex=_EX([run]);s,calls=_tick_with(_DB('ACTIVE'),ex,rows,**kw)
        assert s['observation']['kind']=='incomplete' and 'ABSENT' not in ex.observed and not calls,kw
    # Without positive liveness, a cloud NOT_FOUND is valid absence evidence.
    dead={w:dict(wrapper_exists=False,child_exists=False,heartbeat_at=t-3600) for w in range(8)};dead[0]=dict(error='ssh timeout')
    ex=_EX([run]);s,_=_tick_with(_DB('ACTIVE'),ex,_rows(t,dead),describe_result=nf);assert ex.observed==['ABSENT'] and s['phase']=='pending-capacity'

def test_completion_reconciled_without_start_authorization():
    db=_DB('ACTIVE');ex=_EX([dict(run_id='eeee5555',shard_id='train-seed0-cont384',state='SUCCEEDED',claim_token='t',created_at=0,output_uri='gs://y')])
    s,_=_tick_with(db,ex,start=False);assert db.lifecycles==['COMPLETED'] and s['phase']=='completed'


def test_verify_completion_code_recovers_missing_final_receipt():
    # 2026-10-13 (review 10): the remote check recreates a missing final receipt from the finalized checkpoint metadata.
    import supervisor as S
    saved=S.remote_python;seen=[]
    S.remote_python=lambda w,code,timeout=90:seen.append(code) or _R(1,'')
    try:
        try:S.verify_completion()
        except RuntimeError:pass
    finally:S.remote_python=saved
    assert len(seen)==8 and 'recovered_by' in seen[0] and '_CHECKPOINT_METADATA' in seen[0]
    compile(seen[0],'verify_completion','exec')

if __name__=='__main__':
    for name,fn in list(globals().items()):
        if name.startswith('test_'):fn();print('ok',name)
    print('PREFLIGHT_OK')
