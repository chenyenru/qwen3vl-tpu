"""Fixed Geo3K held-out evaluation, isolated from the training iterator/RNG."""
from pathlib import Path
import copy,hashlib,json,os,time

def evaluate(config,rollout,rollout_config,processor,wandb,*,rollout_step,optimizer_step):
    manifest_path=os.environ.get('QWEN_PARITY_PROTOCOL')
    if not manifest_path:return
    import jax
    import numpy as np
    from qwen3vl.grpo import data,runtime
    from qwen3vl.reward_fn import geo3k
    protocol_bytes=Path(manifest_path).read_bytes(); protocol=json.loads(protocol_bytes)
    if rollout_step not in protocol['evaluation']['batches']:return
    worker=jax.process_index(); count=jax.process_count()
    root=Path(os.environ['QWEN_PARITY_ROOT'])/'shared'/'evaluation'/f'update-{optimizer_step:06d}'
    root.mkdir(parents=True,exist_ok=True)
    dataset=data._load_hf_dataset(config.dataset_id,'test')
    assert len(dataset)==601 and count==8
    # Equal 76-example host batches, seven excluded padding rows in total.
    ids=[worker*76+i for i in range(76)]
    prepared=[data.PrepareGeo3K().map(dataset[i%601]) for i in ids]
    prompts=[data.apply_chat_template(processor,b['question'],config.system_prompt) for b in prepared]
    cfg=copy.copy(rollout_config); cfg.temperature=0.0;cfg.top_p=1.0;cfg.top_k=None;cfg.seed=0
    print(f'PARITY_EVAL_START rollout={rollout_step} optimizer={optimizer_step} worker={worker}',flush=True)
    out=runtime.generate_in_chunks(rollout,prompts,[b['image'] for b in prepared],cfg,19,-1000-rollout_step,host_config=config)
    terminated=getattr(out,'terminated',None)
    records=[]
    for j,(idx,b,text,tokens,prompt) in enumerate(zip(ids,prepared,out.text,out.tokens,prompts,strict=True)):
        if idx>=601:continue
        from mathruler.grader import extract_boxed_content
        answer=extract_boxed_content(text)
        records.append(dict(index=idx,prompt=prompt,output=text,answer=answer,ground_truth=b['label'][0],correct=geo3k.answer_reward(text,b['label'][0]),format=geo3k.format_reward(text),generated_tokens=len(tokens),truncated=(not bool(terminated[j]) if terminated is not None else len(tokens)>=2048),extraction_failed=(not answer or answer=='None'),manifest_sha256=hashlib.sha256(protocol_bytes).hexdigest(),optimizer_step=optimizer_step,rollout_step=rollout_step))
    path=root/f'worker-{worker}.jsonl';tmp=path.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(r)+'\n' for r in records));tmp.replace(path)
    runtime.host_barrier(config,f'parity_eval_written_{optimizer_step}')
    if worker==0:
        all_rows=[json.loads(line) for w in range(8) for line in (root/f'worker-{w}.jsonl').read_text().splitlines()]
        assert sorted(r['index'] for r in all_rows)==list(range(601))
        n=len(all_rows);correct=sum(r['correct'] for r in all_rows)
        summary=dict(correct=int(correct),total=n,accuracy=correct/n,format_accuracy=sum(r['format'] for r in all_rows)/n,truncated=sum(r['truncated'] for r in all_rows),extraction_failures=sum(r['extraction_failed'] for r in all_rows),rollout_step=rollout_step,optimizer_step=optimizer_step,training_prompts=rollout_step*512,manifest_sha256=hashlib.sha256(protocol_bytes).hexdigest(),checkpoint=(protocol['model'] if optimizer_step==0 else {'optimizer_step':optimizer_step,'experiment_id':protocol['experiment_id']}),shots=0,max_new_tokens=2048,observed_at=time.time())
        (root/'summary.json').write_text(json.dumps(summary,indent=2))
        print('PARITY_EVAL_RESULT='+json.dumps(summary),flush=True)
        if wandb is not None:wandb.log({'parity/'+k:v for k,v in summary.items() if isinstance(v,(int,float))},step=optimizer_step)
        # One create-once aggregate object, regional guard before transfer.
        from google.cloud import storage
        from checkpoint_archive import checked_bucket
        bucket,_=checked_bucket(storage.Client(),protocol['recovery']['bucket'])
        blob=bucket.blob(protocol['experiment_id']+f'/evaluation/update-{optimizer_step:06d}.json')
        if not blob.exists():blob.upload_from_string(json.dumps(dict(summary=summary,generations=all_rows)),content_type='application/json',if_generation_match=0)
    runtime.host_barrier(config,f'parity_eval_complete_{optimizer_step}')
