"""Qwen3-VL-8B Geo3K GRPO entry: fixed 60-batch data order over the 1532 not-always-right questions, GCS checkpoints, held-out evals.

Adapted from the parity entry (geo3k-parity-20260919/entry.py):
* data order: train-order-v2-240.json (Random(0) epoch permutations of the kept questions), 60 rollout batches;
* checkpoints: Orbax writes directly to the same-region bucket (config checkpoint.directory);
  after each save the primary verifies the commit and records a create-once receipt;
* held-out eval: same prompts/scoring as parity_eval at the protocol budget, but results are
  exchanged through the same-region bucket instead of a shared filesystem.
"""
from pathlib import Path
import copy,hashlib,json,os,time
import jax
import numpy as np
from jax.experimental import multihost_utils
from qwen3vl.grpo import data,parity_eval,tracking

R=Path(os.environ['QWEN_PARITY_ROOT']);PROTOCOL=R/'protocol-train.json'
P=json.loads(PROTOCOL.read_text());MANIFEST=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
ORDER_FILE=R/P['train_order']['file']
assert hashlib.sha256(ORDER_FILE.read_bytes()).hexdigest()==P['train_order']['sha256']
order=json.loads(ORDER_FILE.read_text())
BATCHES=P['training']['rollout_batches']
# v2: 48 prompts per host (8 generations each); an optimizer update takes 12 prompts per host (96 global).
HOSTS=8;LOCAL=P['training']['prompts_per_host'];UPDATE_LOCAL=P['training']['prompts_per_update']//HOSTS
GLOBAL=LOCAL*HOSTS;POOL=P['data_filter']['kept']
# 2026-10-13: 48 batches x 32 prompts use the first 1,536 entries of the order (one pass + 4 of the next).
assert LOCAL%UPDATE_LOCAL==0 and len(order)>=BATCHES*GLOBAL
BUCKET=P['recovery']['bucket'];PREFIX=P['experiment_id']

def _bucket():
    from google.cloud import storage
    from checkpoint_archive import checked_bucket
    return checked_bucket(storage.Client(),BUCKET)[0]
# Refuse to start unless the bucket is regional and in this TPU's region.
_bucket()

original_dataset=data.create_dataset
def create_dataset(config):
    if config.dataset_task!='geo3k':return original_dataset(config)
    assert jax.process_count()==HOSTS and config.num_prompts==LOCAL and config.train_micro_batch_size==UPDATE_LOCAL*HOSTS
    assert config.num_generations==P['training']['generations_per_prompt']
    ds=data._load_hf_dataset(config.dataset_id,'train');assert len(ds)==2101
    host=jax.process_index()
    for batch in range(BATCHES):
        for local in range(LOCAL):
            # Each optimizer update's 96 prompts are a contiguous slice of the order (12 per host).
            position=batch*GLOBAL+(local//UPDATE_LOCAL)*(UPDATE_LOCAL*HOSTS)+host*UPDATE_LOCAL+local%UPDATE_LOCAL
            idx=order[position]
            row=dict(ds[idx]);row.update(source_index=idx,epoch=position//POOL,sample_weight=1.0)
            yield data.PrepareGeo3K().map(row)
data.create_dataset=create_dataset

original_manifest=data.dataset_sampling_manifest
_CONFIG=None
def sampling_manifest(config,*,process_count):
    global _CONFIG;_CONFIG=config
    result=original_manifest(config,process_count=process_count)
    result.update(prompt_dataset_sampling='fixed-order-with-contiguous-optimizer-minibatches-v1',prompt_dataset_shuffle=True,prompt_dataset_shuffle_seed=0,prompt_dataset_target_real_samples=BATCHES*GLOBAL,prompt_dataset_target_rollouts=BATCHES,prompt_dataset_target_padding_samples=0,prompt_dataset_target_train_epochs=BATCHES*GLOBAL/POOL,train_order_sha256=P['train_order']['sha256'],
        prompt_dataset_selection=P['data_filter']['rule'],prompt_dataset_selected_rows=POOL,prompt_dataset_excluded_file=P['data_filter']['file'],prompt_dataset_excluded_sha256=P['data_filter']['sha256'])
    return result
data.dataset_sampling_manifest=sampling_manifest

original_init=tracking.initialize_wandb
def init(*args,**kwargs):
    extra=kwargs.setdefault('extra_config',{});extra['protocol']=P;extra['manifest_sha256']=MANIFEST
    return original_init(*args,**kwargs)
tracking.initialize_wandb=init

_seq=[0]
def _host_gather(label,value):
    """Exchange one small int per host through the JAX coordination service (never the TPU), bounded by a timeout."""
    from qwen3vl.grpo import runtime
    _seq[0]+=1
    return runtime.gather_host_int_array(_CONFIG,f'{label}_{_seq[0]}',np.asarray([int(value)]))[:,0]

def _all_ok(local_error,label):
    """Coordinated failure: every host learns if any host failed, then all raise together."""
    flags=_host_gather(label,bool(local_error))
    if int(flags.sum()):raise RuntimeError(f'{label} failed on ranks {np.nonzero(flags)[0].tolist()}')

def _from_primary(label,value):
    """Every host receives rank 0's integer decision (rank 0's value wins)."""
    return int(_host_gather(label,value)[0])

save=tracking.save_full_state
def save_verified(manager,**kwargs):
    step=kwargs['step'];primary=jax.process_index()==0
    started_ns=time.time_ns();local_error=None;saved=False
    try:saved=save(manager,**kwargs)  # synchronous; True only if Orbax wrote a new checkpoint
    except Exception as exc:local_error=exc;print('CHECKPOINT_SAVE_FAILED '+repr(exc)[:500],flush=True)
    _all_ok(local_error,f'ckpt_save_{step}')
    if not all(_host_gather(f'ckpt_saved_{step}',saved)):
        raise RuntimeError(f'Orbax skipped saving step {step}: a checkpoint at or beyond {step} already exists in {manager.directory}; resolve it before training continues')
    error=0
    if primary:
        try:
            from etils import epath
            root=epath.Path(str(manager.directory))
            meta=json.loads((root/str(step)/'_CHECKPOINT_METADATA').read_text())
            commit=meta.get('commit_timestamp_nsecs')
            if not commit:raise ValueError('checkpoint has no commit timestamp')
            if int(commit)<started_ns-300*10**9:raise ValueError(f'checkpoint {step} commit {commit} predates this save ({started_ns})')
            receipt=dict(experiment_id=PREFIX,step=step,rollout_step=kwargs['rollout_step'],uri=str(root/str(step)),commit_timestamp_nsecs=commit,manifest_sha256=MANIFEST,attempt=os.environ.get('QWEN_ATTEMPT_ID'),recorded_at=time.time(),restore_verified=False)
            blob=_bucket().blob(f'{PREFIX}/checkpoint-receipts/step-{step:06d}-{commit}.json')
            if not blob.exists():blob.upload_from_string(json.dumps(receipt),content_type='application/json',if_generation_match=0)
            latest=R/'latest-durable.json';tmp=latest.with_suffix('.tmp');tmp.write_text(json.dumps(receipt));tmp.replace(latest)
            print('DURABLE_CHECKPOINT='+json.dumps(receipt),flush=True)
        except Exception as exc:
            error=1;print('DURABLE_CHECKPOINT_FAILED '+repr(exc)[:500],flush=True)
    if _from_primary(f'ckpt_verify_{step}',error):raise RuntimeError('Checkpoint commit verification failed')
    print(f'DURABLE_CHECKPOINT_STEP={step}',flush=True)  # every rank, after coordinated verification
tracking.save_full_state=save_verified

def _finalized(path):
    try:
        from orbax.checkpoint._src.path import step as ocp_step  # Orbax 0.12.7 (deployed); private module
        return bool(ocp_step.is_checkpoint_finalized(path))
    except ImportError:
        return bool(json.loads((path/'_CHECKPOINT_METADATA').read_text()).get('commit_timestamp_nsecs'))

def _reconcile_checkpoint_dir(directory,resume_step):
    """Run once per attempt start, on every host (rank 0 decides).

    * Unfinished step folders are partial saves from a dead attempt (Jobman allows one active attempt);
      Orbax would refuse to save into them later, so they are deleted.
    * Finished checkpoints newer than the resume step (or any, on a fresh start) stop the run with a
      clear message instead of being silently overwritten or blocking later saves.
    """
    code=0
    if jax.process_index()==0:
        try:
            from etils import epath
            root=epath.Path(str(directory));steps={}
            if root.exists():
                for c in root.iterdir():
                    if c.name.isdigit():steps[int(c.name)]=_finalized(c)
            partial=sorted(k for k,f in steps.items() if not f)
            for k in partial:(root/str(k)).rmtree()
            if partial:print('CHECKPOINT_PARTIAL_REMOVED='+json.dumps(partial),flush=True)
            floor=-1 if resume_step is None else int(resume_step)
            blocking=sorted(k for k,f in steps.items() if f and k>floor)
            if blocking:
                code=1;print('CHECKPOINT_RECONCILE_REFUSED '+json.dumps(dict(directory=str(root),resume_step=resume_step,finished_newer=blocking)),flush=True)
        except Exception as exc:
            code=2;print('CHECKPOINT_RECONCILE_FAILED '+repr(exc)[:300],flush=True)
    code=_from_primary(f'ckpt_reconcile_{resume_step}',code)
    if code==1:raise RuntimeError(f'finished checkpoints newer than resume step {resume_step} exist in {directory}; resume from the latest or resolve them first')
    if code==2:raise RuntimeError(f'could not reconcile checkpoint directory {directory}')

_reconciled=[False]
original_restore=tracking.restore_full_state
def restore_checked(directory,step,*args,**kwargs):
    _reconcile_checkpoint_dir(directory,step);_reconciled[0]=True
    result=original_restore(directory,step,*args,**kwargs)
    print(f'RESTORED_CHECKPOINT_STEP={step}',flush=True)
    return result
tracking.restore_full_state=restore_checked

original_create=tracking.create_checkpoint_manager
def create_checked(config):
    # Fresh starts are reconciled here; resumed starts were reconciled before restore.
    if not _reconciled[0] and not config.disable_checkpoints:_reconcile_checkpoint_dir(config.ckpt_dir,None)
    return original_create(config)
tracking.create_checkpoint_manager=create_checked

EVAL_ROOT=f'{PREFIX}/evaluation/train-{MANIFEST[:16]}'  # never collides with the 2048/4096 diagnostics
_wandb_axis_defined=False

def _check_rows(rows,optimizer_step,where):
    bad=[r['index'] for r in rows if r.get('manifest_sha256')!=MANIFEST or r.get('optimizer_step')!=optimizer_step]
    if bad:raise RuntimeError(f'{where}: rows from a different manifest/step (first index {bad[0]})')

def _log_heldout(wandb,summary):
    """Stage held-out metrics on history step optimizer_step+1 (uncommitted); the next training record or run finish commits them."""
    global _wandb_axis_defined
    if wandb is None:return
    if not _wandb_axis_defined:
        wandb.define_metric('heldout/optimizer_step');wandb.define_metric('heldout/*',step_metric='heldout/optimizer_step');_wandb_axis_defined=True
    k=int(summary['optimizer_step'])
    payload={'heldout/'+n:v for n,v in summary.items() if isinstance(v,(int,float)) and not isinstance(v,bool)}
    payload['heldout/optimizer_step']=k
    wandb.log(payload,step=k+1,commit=False)

def evaluate(config,rollout,rollout_config,processor,wandb,*,rollout_step,optimizer_step):
    """Held-out Geo3K eval (parity prompts/scoring) exchanged through the same-region bucket.

    Idempotent per (manifest, optimizer step): an existing summary is validated and replayed into
    W&B instead of re-generating, so the runner can call this at the restored step on every start.
    """
    if rollout_step not in P['evaluation']['batches']:return
    from qwen3vl.grpo import runtime
    from qwen3vl.reward_fn import geo3k
    from mathruler.grader import extract_boxed_content
    budget=P['evaluation']['max_new_tokens'];assert config.max_new_tokens==budget
    rank=jax.process_index();primary=rank==0;assert jax.process_count()==8
    name=f'{EVAL_ROOT}/update-{optimizer_step:06d}'
    # 0 = not done, 1 = done (summary validated and replayed), 2 = lookup failed. Only rank 0 touches GCS here.
    status=0
    if primary:
        try:
            s=_bucket().blob(f'{name}/summary.json')
            if s.exists():
                summary=json.loads(s.download_as_text())
                if summary.get('manifest_sha256')!=MANIFEST or summary.get('optimizer_step')!=optimizer_step:raise RuntimeError('existing summary has a different manifest/step')
                _log_heldout(wandb,summary);print('TRAIN_EVAL_ALREADY_DONE '+json.dumps(summary),flush=True);status=1
        except Exception as exc:
            status=2;print('TRAIN_EVAL_LOOKUP_FAILED '+repr(exc)[:500],flush=True)
    status=_from_primary(f'eval_status_{optimizer_step}',status)
    if status==2:raise RuntimeError(f'eval {optimizer_step}: summary lookup failed on rank 0')
    if status==1:return
    local_error=None
    try:
        dataset=data._load_hf_dataset(config.dataset_id,'test');assert len(dataset)==601
        ids=[rank*76+i for i in range(76)]  # equal 76-example host batches; 7 padding rows dropped
        prepared=[data.PrepareGeo3K().map(dataset[i%601]) for i in ids]
        prompts=[data.apply_chat_template(processor,b['question'],config.system_prompt) for b in prepared]
        cfg=copy.copy(rollout_config);cfg.temperature=0.0;cfg.top_p=1.0;cfg.top_k=None;cfg.seed=0
    except Exception as exc:
        local_error=exc;print('TRAIN_EVAL_PREPARE_FAILED '+repr(exc)[:500],flush=True)
    _all_ok(local_error,f'eval_prepare_{optimizer_step}')  # before generation, whose internal host gathers need every rank
    print(f'TRAIN_EVAL_START rollout={rollout_step} optimizer={optimizer_step} rank={rank}',flush=True)
    try:out=runtime.generate_in_chunks(rollout,prompts,[b['image'] for b in prepared],cfg,19,-1000-rollout_step,host_config=config)
    except Exception as exc:local_error=exc;print('TRAIN_EVAL_GENERATION_FAILED '+repr(exc)[:500],flush=True)
    _all_ok(local_error,f'eval_generate_{optimizer_step}')
    try:
        terminated=getattr(out,'terminated',None);records=[]
        for j,(idx,b,text,tokens,prompt) in enumerate(zip(ids,prepared,out.text,out.tokens,prompts,strict=True)):
            if idx>=601:continue
            answer=extract_boxed_content(text)
            records.append(dict(index=idx,output=text,answer=answer,ground_truth=b['label'][0],correct=geo3k.answer_reward(text,b['label'][0]),format=geo3k.format_reward(text),generated_tokens=len(tokens),truncated=(not bool(terminated[j]) if terminated is not None else len(tokens)>=budget),extraction_failed=(not answer or answer=='None'),manifest_sha256=MANIFEST,optimizer_step=optimizer_step,rollout_step=rollout_step))
        body=''.join(json.dumps(r)+'\n' for r in records)
        local=R/'evaluation'/f'train-{MANIFEST[:16]}'/f'update-{optimizer_step:06d}'/f'rank-{rank}.jsonl';local.parent.mkdir(parents=True,exist_ok=True);local.write_text(body)
        blob=_bucket().blob(f'{name}/rank-{rank}.jsonl')
        if blob.exists():_check_rows([json.loads(l) for l in blob.download_as_text().splitlines()],optimizer_step,f'existing rank-{rank}')
        else:blob.upload_from_string(body,content_type='application/jsonl',if_generation_match=0)
    except Exception as exc:
        local_error=exc;print('TRAIN_EVAL_WRITE_FAILED '+repr(exc)[:500],flush=True)
    _all_ok(local_error,f'eval_write_{optimizer_step}')
    error=0
    if primary:
        try:
            bucket=_bucket()
            rows=[json.loads(l) for r in range(8) for l in bucket.blob(f'{name}/rank-{r}.jsonl').download_as_text().splitlines()]
            assert sorted(r['index'] for r in rows)==list(range(601)),'missing or duplicate eval rows'
            _check_rows(rows,optimizer_step,'aggregate')
            n=len(rows);correct=sum(r['correct'] for r in rows)
            summary=dict(correct=int(correct),total=n,accuracy=correct/n,format_accuracy=sum(r['format'] for r in rows)/n,truncated=sum(r['truncated'] for r in rows),extraction_failures=sum(r['extraction_failed'] for r in rows),rollout_step=rollout_step,optimizer_step=optimizer_step,training_prompts=rollout_step*GLOBAL,manifest_sha256=MANIFEST,checkpoint=(P['model'] if optimizer_step==0 else {'optimizer_step':optimizer_step,'experiment_id':PREFIX}),shots=0,max_new_tokens=budget,observed_at=time.time())
            # Log first, then publish the summary: a crash in between re-runs the eval rather than losing the W&B record.
            _log_heldout(wandb,summary)
            s=bucket.blob(f'{name}/summary.json')
            if not s.exists():s.upload_from_string(json.dumps(summary,indent=2),content_type='application/json',if_generation_match=0)
            print('TRAIN_EVAL_RESULT='+json.dumps(summary),flush=True)
        except Exception as exc:
            error=1;print('TRAIN_EVAL_AGGREGATE_FAILED '+repr(exc)[:500],flush=True)
    if _from_primary(f'eval_aggregate_{optimizer_step}',error):raise RuntimeError(f'eval aggregation {optimizer_step} failed')
parity_eval.evaluate=evaluate

from qwen3vl.grpo.runner import main
main()
print('TRAINING_COMPLETE',flush=True)
