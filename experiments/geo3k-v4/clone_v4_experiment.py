"""Create the v4 experiment from v3's current production files (controller only; workers are staged separately).

v4 (user decisions 2026-10-13): v3's code and settings, fresh start from step 0, but 768 answers per optimizer update
(96 prompts x 8 generations; 12 prompts per host), 1 update per rollout (on-policy), dynamic sampling off, 64 updates
(4 passes over the 1,532-question pool, same data order as v3), LR 2e-6 / 10 warmup, single-boxed training reward,
rollout prompt width 384 (held-out eval 1024), continuous batching (96 slots, admit 16, min 16), held-out eval every 8
updates, checkpoints every 16 + final (keep 2), guard 197 / -0.92.
"""
import hashlib, json, os, shutil
from pathlib import Path

SRC = Path('/home/rebecca/geo3k-8b-v3-v5p64-20261011')
NEW = Path(__file__).resolve().parent
SRC_EXP, NEW_EXP = 'qwen3vl-8b-geo3k-v3-v5p64-20261011', 'qwen3vl-8b-geo3k-v4-v5p64-20261013'
BASE = Path('/home/rebecca/geo3k-8b-v5p64-20261009')
TOTAL, EVERY_EVAL, EVERY_CKPT = 64, 8, 16
FILES = ['control.py', 'supervisor.py', 'launch_train.py', 'launch_worker_train.sh', 'train_entry.py', 'train_worker.py',
         'config-train.yaml', 'checkpoint_archive.py', 'test_preflight.py', 'watch_start.py', 'watch_eval.py', 'cloud.json']
VERBATIM = ['train-order-v2-240.json', 'train-excluded-always-right.json', 'storage-test.json']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
for f in FILES + VERBATIM + ['guard_v4.py', 'protocol-train.json']:
  assert not (NEW / f).exists(), f
sub = lambda t: t.replace('geo3k-8b-v3-v5p64-20261011', 'geo3k-8b-v4-v5p64-20261013').replace(SRC_EXP, NEW_EXP)


def edit(name, pairs):
  p = NEW / name
  t = p.read_text()
  for a, b in pairs:
    assert t.count(a) == 1, (name, a, t.count(a))
    t = t.replace(a, b)
  p.write_text(t)


for f in FILES:
  (NEW / f).write_text(sub((SRC / f).read_text()))
(NEW / 'launch_worker_train.sh').chmod(0o755)
for f in VERBATIM:  # data order/filter unchanged; storage test = same regional bucket (us-central1), v3 prefix
  shutil.copy2(SRC / f, NEW / f)
(NEW / 'guard_v4.py').write_text(sub((SRC / 'guard_v3.py').read_text()).replace('for v3 (', 'for v4 ('))
for link in ['bin', 'dataset', 'hf-cache', 'model', 'venv']:
  if not (NEW / link).exists():
    os.symlink(BASE / link, NEW / link)
shutil.copytree(SRC / 'source', NEW / 'source', symlinks=True,
                ignore=shutil.ignore_patterns('__pycache__', '*.egg-info', '.ruff_cache', '.git'))

edit('supervisor.py', [("SHARD='train-seed0-cont384';TOTAL=384;", f"SHARD='train-seed0';TOTAL={TOTAL};"),
                       ('optimizer steps (v3);', 'optimizer steps (v4);')])
edit('launch_train.py', [("SHARD='train-seed0-cont384'\n", "SHARD='train-seed0'\n"),
                         ('total_units=384,', f'total_units={TOTAL},')])
edit('config-train.yaml', [('  prompts_per_process: 4\n', '  prompts_per_process: 12\n'),
                           ('  prompt_micro_batch_size: 32\n', '  prompt_micro_batch_size: 96\n'),
                           ('  max_steps: 384\n', f'  max_steps: {TOTAL}\n'),
                           ('  every_n_steps: 32\n', f'  every_n_steps: {EVERY_CKPT}\n')])
edit('launch_worker_train.sh', [
    ('export QWEN3VL_DECODE_CB_SLOTS=32 QWEN3VL_DECODE_CB_ADMIT=16 QWEN3VL_DECODE_CB_SEGMENT=32 QWEN3VL_DECODE_CB_MIN_SLOTS=16\n',
     '# v4 (2026-10-13): 96 answers per host per rollout -> a 96-slot pool (6 admissions of 16), compacting to 48/24.\n'
     'export QWEN3VL_DECODE_CB_SLOTS=96 QWEN3VL_DECODE_CB_ADMIT=16 QWEN3VL_DECODE_CB_SEGMENT=32 QWEN3VL_DECODE_CB_MIN_SLOTS=16\n')])

P0 = json.loads((SRC / 'protocol-train.json').read_text())
EVALS = list(range(0, TOTAL + 1, EVERY_EVAL))
edit('test_preflight.py', [
    ("c['training']['max_steps']==384", f"c['training']['max_steps']=={TOTAL}"),
    ("c['rollout']['prompts_per_process']==4", "c['rollout']['prompts_per_process']==12"),
    ("c['training']['prompt_micro_batch_size']==32", "c['training']['prompt_micro_batch_size']==96"),
    ("and c['checkpoint']['every_n_steps']==32 and", f"and c['checkpoint']['every_n_steps']=={EVERY_CKPT} and"),
    ("==c['checkpoint']['every_n_steps']==32", f"==c['checkpoint']['every_n_steps']=={EVERY_CKPT}"),
    ('QWEN3VL_DECODE_CB_SLOTS=32 QWEN3VL_DECODE_CB_ADMIT=16', 'QWEN3VL_DECODE_CB_SLOTS=96 QWEN3VL_DECODE_CB_ADMIT=16'),
    ("(4,32,384,384)", f"(12,96,{TOTAL},{TOTAL})"),
    ("assert P2['evaluation']['batches']==" + str(P0['evaluation']['batches']).replace(' ', ''),
     "assert P2['evaluation']['batches']==" + str(EVALS).replace(' ', '')),
    ("_S.TOTAL==384", f"_S.TOTAL=={TOTAL}"),
])
t = (NEW / 'test_preflight.py').read_text().replace("shard_id='train-seed0-cont384',", "shard_id='train-seed0',")
assert "train-seed0-cont" not in t
(NEW / 'test_preflight.py').write_text(t)

keep = {('comparison',), ('source_snapshot',), ('decision_record',), ('parent_manifest_sha256',), ('diagnostics',),
        ('precision',), ('review',), ('source_patches',), ('performance',)}


def walk(o, path=()):
  if any(path[:len(k)] == k for k in keep):
    return o
  if isinstance(o, dict):
    return {k: walk(v, path + (k,)) for k, v in o.items()}
  if isinstance(o, list):
    return [walk(v, path + (str(i),)) for i, v in enumerate(o)]
  return sub(o) if isinstance(o, str) else o


P = walk(P0)
P['experiment_id'] = NEW_EXP
P['parent_manifest_sha256'] = sha(SRC / 'protocol-train.json')
P['phase'] = 'GRPO training protocol v4 (prepared; not launched)'
P['purpose'] = ('Qwen3-VL-8B Geo3K GRPO v4: v3 code and settings with 768 answers per optimizer update (96 prompts x 8), '
                'one on-policy update per rollout, 64 updates (4 passes), fresh start from step 0')
P['comparison'] = (
    'v3 (qwen3vl-8b-geo3k-v3-v5p64-20261011, 256 answers/update, same data order): held-out 350, 338, 354, 377, 364, 361, '
    '356 at updates 0..48 by 8; 379, 381, 389, 392, 410, 408, 405, 397, 422, 423, 427 at 64..224 by 16 (paused at 224). '
    'v2 (768 answers/update, 4 updates per 384-prompt rollout, LR 3e-6, any-boxed reward): 341, 377, 401, 429 at 0, 1920, '
    '3840, 5760 prompts. v4 sees 96 prompts per update: update 16 = 1 pass, 64 = 4 passes (v3 update 192 = 4 passes: 422).')
T = P['training']
T.update(prompts_per_host=12, prompts_per_update=96, global_prompts=96, answers_per_host_per_rollout=96,
         rollout_batches=TOTAL, optimizer_updates=TOTAL, passes_over_train=round(TOTAL * 96 / 1532, 4),
         rollout_batch_size=32, rollout_chunks_per_host=3)
P['train_order']['used'] = (f'first {TOTAL * 96} entries ({TOTAL} rollout batches x 96 prompts): 4 passes over the 1,532 kept '
                            'questions + the first 16 of pass 5 (the same sequence as v3); each update = one contiguous '
                            '96-prompt slice (12 per host)')
P['evaluation']['batches'] = EVALS
P['evaluation']['note'] = ('greedy 4096-token held-out eval at prompt width 1024 every 8 optimizer updates (= rollout '
                           f'batches) incl. step 0 and the final step {TOTAL}')
P['recovery']['save_every_optimizer_updates'] = EVERY_CKPT
P['recovery']['saves'] = list(range(EVERY_CKPT, TOTAL + 1, EVERY_CKPT))
P['recovery']['checkpoint_cadence'] = f'every {EVERY_CKPT} optimizer updates (= 1 pass) incl. final {TOTAL}; max_to_keep 2'
P['decoding']['continuous_batching'] = P['decoding']['continuous_batching'].replace(
    'QWEN3VL_DECODE_CB_SLOTS=32 ADMIT=16 SEGMENT=32 MIN_SLOTS=16', 'QWEN3VL_DECODE_CB_SLOTS=96 ADMIT=16 SEGMENT=32 MIN_SLOTS=16')
assert 'SLOTS=96 ADMIT=16' in P['decoding']['continuous_batching']
P['source_snapshot'] = f'copy of {SRC_EXP} source/ (branch geo3k-v3-opt-20261012 @ 6767eb8 code; no source changes)'
P['decision_record']['v4'] = {
    'at': '2026-10-13', 'by': 'user',
    'decisions': ['new run from step 0 with 768 answers per update (96 prompts x 8), 1 update per rollout, 64 updates (4 passes)',
                  'all other settings as v3', 'v3 paused after checkpoint 224 (427/601)'],
    'agent_choices': ['rollout.batch_size 32 (3 chunks; 96-row chunks would not split the vision caps over 16-row admissions)',
                      'CB pool 96 slots, admit 16, min 16', 'held-out eval every 8 updates (9 evals), checkpoints every 16 + final',
                      'same data order and order file as v3 (first 6,144 entries)', 'guard_v4.py = guard_v3.py for v4 paths (197 / -0.92)'],
}
P['config_sha256'] = sha(NEW / 'config-train.yaml')
for f in list(P['file_sha256']):
  P['file_sha256'][f] = sha(NEW / f)
(NEW / 'protocol-train.json').write_text(json.dumps(P, indent=1, sort_keys=True) + '\n')
(NEW / 'protocol-train.sha256').write_text(sha(NEW / 'protocol-train.json') + '\n')
print(json.dumps(dict(new=str(NEW), protocol_sha=(NEW / 'protocol-train.sha256').read_text().strip()[:12],
                      evals=EVALS, saves=P['recovery']['saves'])))
