"""Create the v5 experiment from v4's production files (controller only; workers are staged by stage_workers.py).

v5 (user decision 2026-10-13, after v4 finished at 380/601): v4 exactly (768 answers per update = 96 prompts x 8, one on-policy
update per rollout, 64 updates = 4 passes, same data order, single-boxed reward, fp32 master weights, guard 197 / -0.92) with
the learning rate raised from 2e-6 to 3e-6 (v2's rate; 10 warmup steps, then constant). Fresh start from step 0.
"""
import hashlib, json, os, shutil
from pathlib import Path

SRC = Path('/home/rebecca/geo3k-8b-v4-v5p64-20261013')
NEW = Path(__file__).resolve().parent
SRC_EXP, NEW_EXP = 'qwen3vl-8b-geo3k-v4-v5p64-20261013', 'qwen3vl-8b-geo3k-v5-v5p64-20261013'
BASE = Path('/home/rebecca/geo3k-8b-v5p64-20261009')
FILES = ['control.py', 'supervisor.py', 'launch_train.py', 'launch_worker_train.sh', 'train_entry.py', 'train_worker.py',
         'config-train.yaml', 'checkpoint_archive.py', 'test_preflight.py', 'watch_start.py', 'watch_eval.py', 'cloud.json',
         'stage_workers.py']
VERBATIM = ['train-order-v2-240.json', 'train-excluded-always-right.json', 'storage-test.json']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
for f in FILES + VERBATIM + ['guard_v5.py', 'protocol-train.json']:
  assert not (NEW / f).exists(), f
sub = lambda t: (t.replace('geo3k-8b-v4-v5p64-20261013', 'geo3k-8b-v5-v5p64-20261013').replace(SRC_EXP, NEW_EXP)
                 .replace('geo3k-v4-guard-20261013', 'geo3k-v5-guard-20261013').replace('guard_v4', 'guard_v5'))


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
for f in VERBATIM:
  shutil.copy2(SRC / f, NEW / f)
(NEW / 'guard_v5.py').write_text(sub((SRC / 'guard_v4.py').read_text()).replace('for v4 (', 'for v5 ('))
for link in ['bin', 'dataset', 'hf-cache', 'model', 'venv']:
  if not (NEW / link).exists():
    os.symlink(BASE / link, NEW / link)
shutil.copytree(SRC / 'source', NEW / 'source', symlinks=True,
                ignore=shutil.ignore_patterns('__pycache__', '*.egg-info', '.ruff_cache', '.git'))

edit('config-train.yaml', [('  learning_rate: 2.0e-06\n', '  learning_rate: 3.0e-06\n')])
edit('test_preflight.py', [("c['training']['learning_rate']==2e-6", "c['training']['learning_rate']==3e-6")])
edit('supervisor.py', [('optimizer steps (v4);', 'optimizer steps (v5);')])

P = json.loads((SRC / 'protocol-train.json').read_text())
keep = {'comparison', 'source_snapshot', 'decision_record', 'parent_manifest_sha256', 'diagnostics', 'precision', 'review',
        'source_patches', 'performance'}


def walk(o, top=None):
  if top in keep:
    return o
  if isinstance(o, dict):
    return {k: walk(v, top if top else k) for k, v in o.items()}
  if isinstance(o, list):
    return [walk(v, top) for v in o]
  return sub(o) if isinstance(o, str) else o


P = {k: walk(v, k) for k, v in P.items()}
P['experiment_id'] = NEW_EXP
P['parent_manifest_sha256'] = sha(SRC / 'protocol-train.json')
P['phase'] = 'GRPO training protocol v5 (prepared; not launched)'
P['purpose'] = ('Qwen3-VL-8B Geo3K GRPO v5: v4 (768 answers per update, one on-policy update per rollout, 64 updates = 4 passes) '
                'with learning rate 3e-6 instead of 2e-6; fresh start from step 0')
assert P['training']['training']['lr'] == 2e-06
P['training']['training']['lr'] = 3e-06
P['comparison'] = (
    'v4 (qwen3vl-8b-geo3k-v4-v5p64-20261013, identical except LR 2e-6): held-out 350, 340, 362, 345, 345, 346, 372, 375, 380 at '
    'updates 0..64 by 8. v3 (256 answers/update, LR 2e-6) at 1/2/3/4 passes: 356, 389, 397, 422 (427 at update 224). '
    'v2 (768 answers/update, 4 updates per 384-prompt rollout, LR 3e-6, any-boxed reward): 341, 377, 401, 429 at 0, 1920, 3840, 5760 prompts.')
P['decision_record']['v5'] = {
    'at': '2026-10-13', 'by': 'user',
    'decisions': ['run v5 = v4 with the original (v2) learning rate 3e-6'],
    'agent_choices': ['everything else identical to v4 (geometry, data order, schedule, warmup 10, guard 197 / -0.92)',
                      'risk noted: v2 showed instability spikes at 3e-6 (its late collapse was tied to the any-boxed reward, which single-boxed removes)'],
}
P['config_sha256'] = sha(NEW / 'config-train.yaml')
for f in list(P['file_sha256']):
  P['file_sha256'][f] = sha(NEW / f)
(NEW / 'protocol-train.json').write_text(json.dumps(P, indent=1, sort_keys=True) + '\n')
(NEW / 'protocol-train.sha256').write_text(sha(NEW / 'protocol-train.json') + '\n')
print(json.dumps(dict(new=str(NEW), protocol_sha=(NEW / 'protocol-train.sha256').read_text().strip()[:12])))
