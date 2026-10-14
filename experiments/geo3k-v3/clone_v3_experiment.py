"""Create the v3 experiment files from v2 (local controller only; source/ already copied from v2 + single-boxed reward).

v3 (user decisions 2026-10-11): v2 with LR 1e-6 (10-step warmup), checkpoints every 40 steps (keep 2),
Geo3K training reward correct only with exactly one \\boxed{} (held-out scoring unchanged), fresh start
from step 0. Unchanged: fp32 master weights, KL 0, token-mean, clip 0.2/0.28, 8 answers x 48 prompts,
always-right questions removed, DAPO soft overlong, 240 planned steps, NaN diagnostic on.
"""
import hashlib,json,shutil
from pathlib import Path
import yaml

SRC=Path('/home/rebecca/geo3k-8b-v2-v5p64-20261010');NEW=Path(__file__).resolve().parent
SRC_EXP='qwen3vl-8b-geo3k-v2-v5p64-20261010';NEW_EXP='qwen3vl-8b-geo3k-v3-v5p64-20261011'
assert (NEW/'source/qwen3vl/reward_fn/geo3k.py').read_text().count('single_boxed')>0,'copy source and add the reward first'
FILES=['control.py','supervisor.py','launch_train.py','launch_worker_train.sh','train_entry.py','train_worker.py','config-train.yaml',
       'checkpoint_archive.py','storage-test.json','test_preflight.py','watch_start.py','watch_eval.py','cloud.json',
       'train-order-v2-240.json','train-excluded-always-right.json']
for f in FILES:assert not (NEW/f).exists(),f
def sub(t):return t.replace('geo3k-8b-v2-v5p64-20261010','geo3k-8b-v3-v5p64-20261011').replace(SRC_EXP,NEW_EXP)
for f in FILES:
    if f.endswith('.json') and f.startswith('train-'):shutil.copy2(SRC/f,NEW/f)
    else:(NEW/f).write_text(sub((SRC/f).read_text()))
(NEW/'launch_worker_train.sh').chmod(0o755)
def edit(name,pairs):
    p=NEW/name;t=p.read_text()
    for a,b in pairs:
        assert t.count(a)==1,(name,a);t=t.replace(a,b)
    p.write_text(t)
edit('supervisor.py',[('optimizer steps (v2);','optimizer steps (v3);')])
edit('test_preflight.py',[("c['training']['learning_rate']==3e-6","c['training']['learning_rate']==2e-6"),
    ("c['checkpoint']['every_n_steps']==80","c['checkpoint']['every_n_steps']==40"),
    ("and c['training']['master_weights_dtype']=='float32'","and c['training']['master_weights_dtype']=='float32' and c['training']['geo3k_single_boxed'] is True")])
c=yaml.safe_load((NEW/'config-train.yaml').read_text())
c['training'].update(learning_rate=2e-6,geo3k_single_boxed=True);c['checkpoint']['every_n_steps']=40
(NEW/'config-train.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
P=json.loads((SRC/'protocol-train.json').read_text())
parent=hashlib.sha256((SRC/'protocol-train.json').read_bytes()).hexdigest()
keep={('comparison',),('source_snapshot',),('decision_record',),('parent_manifest_sha256',),('diagnostics',),('precision',),('review',)}
def walk(o,path=()):
    if any(path[:len(k)]==k for k in keep):return o
    if isinstance(o,dict):return {k:walk(v,path+(k,)) for k,v in o.items()}
    if isinstance(o,list):return [walk(v,path+(str(i),)) for i,v in enumerate(o)]
    if isinstance(o,str):return sub(o)
    return o
P=walk(P)
P['experiment_id']=NEW_EXP;P['parent_manifest_sha256']=parent
P['phase']='GRPO training protocol v3 (prepared; not launched)'
P['purpose']='Qwen3-VL-8B Geo3K GRPO v3: v2 recipe with LR 1e-6, single-boxed training reward and 40-step checkpoints'
P['comparison']=(f'{SRC_EXP} (fp32 master, LR 3e-6, KL 0): held-out 341,377,401,429,410,433,391,458,397,136,134,100,63 at steps 0..240 by 20; '
  'collapsed after step 160 by repeating the final \\boxed answer without stopping (greedy). Baseline 341-350. Held-out protocol unchanged.')
P['training']['training'].update(lr=2e-6,geo3k_single_boxed=True)
P['reward']=dict(P.get('reward',{}),training_geo3k_single_boxed='answer counts as correct only when the completion contains exactly one \\boxed{ (reward_fn/geo3k.score single_boxed); held-out scoring keeps the lenient last-boxed rule')
P['recovery']['checkpoint_cadence']='every 40 optimizer updates; max_to_keep 2'
P['recovery']['saves']=list(range(40,241,40))
P['source_snapshot']=f'copy of the {SRC_EXP} source + single-boxed training reward (training.geo3k_single_boxed)'
P['source_patches']['changes'].append('single-boxed Geo3K training reward: reward_fn/geo3k.score(single_boxed), data.score_completions(geo3k_single_boxed), config training.geo3k_single_boxed; tests/single_boxed_reward_test.py')
P['decision_record']['v3']=dict(at='2026-10-11',by='user',value='fresh start from step 0; LR 1e-6; checkpoints every 40; keep KL 0 and token-mean',
  agent_choices='single-boxed training reward (repeated answers score as wrong); stop-and-report watcher on held-out extraction failures / entropy',
  evidence='v2 greedy held-out answers at step 240 repeat "Final Answer: \\boxed{..}" until cut mid-box (519/601 extraction failures); training samples at T=1 stayed 0.65-0.70 accurate; entropy 0.51->1.54')
P['decision_record'].pop('v2',None)
P['review'].pop('v2_codex',None);P['review'].pop('fp32_codex',None)
P['config_sha256']=hashlib.sha256((NEW/'config-train.yaml').read_bytes()).hexdigest()
for f in ['source/qwen3vl/reward_fn/geo3k.py','source/qwen3vl/grpo/data.py','source/tests/single_boxed_reward_test.py']:P['file_sha256'][f]=None
for f in list(P['file_sha256']):P['file_sha256'][f]=hashlib.sha256((NEW/f).read_bytes()).hexdigest()
(NEW/'protocol-train.json').write_text(json.dumps(P,indent=1,sort_keys=True))
(NEW/'protocol-train.sha256').write_text(hashlib.sha256((NEW/'protocol-train.json').read_bytes()).hexdigest()+'\n')
print(json.dumps(dict(new=str(NEW),protocol_sha=(NEW/'protocol-train.sha256').read_text().strip())))
