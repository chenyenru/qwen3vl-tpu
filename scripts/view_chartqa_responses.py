#!/usr/bin/env python3
"""Browse ChartQA evaluation or GRPO-training questions and responses.

The evaluator stores document rows in ``step_XXXX/shard_XXXXX/results.jsonl``.
This server indexes only the small amount of metadata needed for navigation,
then seeks directly to the selected JSONL row.  It therefore remains usable
with 160,000-completion pass@64 runs without retaining all token IDs in RAM.

Example:

  python scripts/view_chartqa_responses.py \
    --results-root /home/rebecca/bucket/lmms_eval/my_run \
    --training-samples /home/rebecca/bucket/tunix_runs/my_run/samples \
    --port 8765
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser


_STEP_RE = re.compile(r'^step_(\d+)$')


@dataclass(frozen=True)
class DocumentPointer:
  doc_id: int
  question: str
  labels: list[str]
  split: str
  candidate_count: int
  relaxed_correct: int
  strict_correct: int
  truncated: int
  terminated: int
  source_kind: str
  process_index: int | None
  prompt_index: int | None
  path: str
  offset: int

  def public_dict(self) -> dict[str, Any]:
    value = asdict(self)
    value.pop('path')
    value.pop('offset')
    return value


@dataclass(frozen=True)
class Checkpoint:
  key: str
  step: int
  source_name: str
  path: Path
  kind: str = 'evaluation'
  source_index: int = 0

  @property
  def label(self) -> str:
    if self.kind == 'training':
      return f'{self.source_name} · rollout {self.step}'
    return f'{self.source_name} · step {self.step}'


class ResultStore:
  """Discovers evaluation outputs and GRPO training rollout dumps."""

  def __init__(
      self,
      roots: list[Path] | None = None,
      training_samples: list[Path] | None = None,
  ):
    roots = roots or []
    training_samples = training_samples or []
    if not roots and not training_samples:
      raise ValueError('at least one evaluation or training results root is required')
    self._checkpoints = self._discover(roots)
    self._training_sources: dict[int, Path] = {}
    self._training_built: set[int] = set()
    self._checkpoints.extend(self._discover_training(training_samples))
    self._checkpoints.sort(
        key=lambda item: (item.kind != 'training', item.step, item.source_name)
    )
    if not self._checkpoints:
      joined = ', '.join(str(root) for root in roots + training_samples)
      raise ValueError(f'no evaluation checkpoints or training rollouts found in {joined}')
    self._indexes: dict[str, list[DocumentPointer]] = {}
    self._by_doc_id: dict[str, dict[int, DocumentPointer]] = {}

  @staticmethod
  def _discover(roots: list[Path]) -> list[Checkpoint]:
    checkpoints: list[Checkpoint] = []
    for source_index, root in enumerate(roots):
      root = root.expanduser().resolve()
      match = _STEP_RE.match(root.name)
      step_dirs = [root] if match else sorted(root.glob('step_*'))
      source_name = root.parent.name if match else root.name
      for step_dir in step_dirs:
        step_match = _STEP_RE.match(step_dir.name)
        if not step_match or not step_dir.is_dir():
          continue
        step = int(step_match.group(1))
        checkpoints.append(Checkpoint(
            key=f'{source_index}:{step}',
            step=step,
            source_name=source_name,
            path=step_dir,
            kind='evaluation',
            source_index=source_index,
        ))
    return sorted(checkpoints, key=lambda item: (item.step, item.source_name))

  def _discover_training(self, roots: list[Path]) -> list[Checkpoint]:
    checkpoints: list[Checkpoint] = []
    for source_index, root in enumerate(roots):
      root = root.expanduser().resolve()
      sample_files = sorted(root.glob('process_*.jsonl'))
      if not sample_files:
        continue
      self._training_sources[source_index] = root
      # All hosts emit the same rollout steps. Scanning one process file keeps
      # startup cheap; selecting any rollout builds pointers for every host and
      # every rollout in one pass.
      steps: set[int] = set()
      with sample_files[0].open('rb') as stream:
        for line in stream:
          if line.strip():
            steps.add(int(json.loads(line)['step']))
      for step in sorted(steps):
        checkpoints.append(Checkpoint(
            key=f'training:{source_index}:{step}',
            step=step,
            source_name=root.parent.name,
            path=root,
            kind='training',
            source_index=source_index,
        ))
    return checkpoints

  def checkpoints(self) -> list[dict[str, Any]]:
    return [
        {
            'key': checkpoint.key,
            'step': checkpoint.step,
            'source': checkpoint.source_name,
            'label': checkpoint.label,
            'path': str(checkpoint.path),
            'kind': checkpoint.kind,
        }
        for checkpoint in self._checkpoints
    ]

  def _checkpoint(self, key: str) -> Checkpoint:
    for checkpoint in self._checkpoints:
      if checkpoint.key == key:
        return checkpoint
    raise KeyError(f'unknown checkpoint key: {key}')

  def _ensure_index(self, key: str) -> list[DocumentPointer]:
    if key in self._indexes:
      return self._indexes[key]
    checkpoint = self._checkpoint(key)
    if checkpoint.kind == 'training':
      self._build_training_indexes(checkpoint.source_index)
      return self._indexes.get(key, [])
    pointers: list[DocumentPointer] = []
    for results_path in sorted(checkpoint.path.glob('shard_*/results.jsonl')):
      # Ignore a row file while its evaluator is still writing. Evaluation
      # publishes _SUCCESS only after both JSONL and summary are durable.
      if not (results_path.parent / '_SUCCESS').is_file():
        continue
      with results_path.open('rb') as stream:
        while True:
          offset = stream.tell()
          line = stream.readline()
          if not line:
            break
          if not line.strip():
            continue
          row = json.loads(line)
          candidates = row.get('candidates', [])
          pointers.append(DocumentPointer(
              doc_id=int(row['doc_id']),
              question=str(row.get('question', '')),
              labels=[str(label) for label in row.get('labels', [])],
              split=str(row.get('split', 'unknown')),
              candidate_count=len(candidates),
              relaxed_correct=sum(
                  bool(candidate.get('standard_correct'))
                  for candidate in candidates
              ),
              strict_correct=sum(
                  bool(candidate.get('train_strict_correct'))
                  for candidate in candidates
              ),
              truncated=sum(
                  bool(candidate.get('truncated')) for candidate in candidates
              ),
              terminated=sum(
                  bool(candidate.get('terminated')) for candidate in candidates
              ),
              source_kind='evaluation',
              process_index=None,
              prompt_index=None,
              path=str(results_path),
              offset=offset,
          ))
    pointers.sort(key=lambda item: item.doc_id)
    self._indexes[key] = pointers
    self._by_doc_id[key] = {item.doc_id: item for item in pointers}
    return pointers

  def _build_training_indexes(self, source_index: int) -> None:
    if source_index in self._training_built:
      return
    root = self._training_sources[source_index]
    keys = {
        checkpoint.step: checkpoint.key
        for checkpoint in self._checkpoints
        if checkpoint.kind == 'training'
        and checkpoint.source_index == source_index
    }
    indexes = {key: [] for key in keys.values()}
    for results_path in sorted(root.glob('process_*.jsonl')):
      with results_path.open('rb') as stream:
        while True:
          offset = stream.tell()
          line = stream.readline()
          if not line:
            break
          if not line.strip():
            continue
          row = json.loads(line)
          step = int(row['step'])
          if step not in keys:
            continue
          responses = row.get('responses', [])
          process_index = int(row['process_index'])
          prompt_index = int(row['prompt_index'])
          # Only needs to be unique within a rollout. UI displays the clearer
          # worker/prompt identity rather than this internal integer.
          doc_id = process_index * 100_000 + prompt_index
          indexes[keys[step]].append(DocumentPointer(
              doc_id=doc_id,
              question=str(row.get('question', '')),
              labels=[str(label) for label in row.get('label', [])],
              split=f'worker {process_index}',
              candidate_count=len(responses),
              relaxed_correct=sum(
                  float(response.get('answer_reward', 0)) > 0
                  for response in responses
              ),
              strict_correct=sum(
                  float(response.get('answer_reward', 0)) > 0
                  for response in responses
              ),
              # Training sample dumps predate token/EOS metadata. Do not infer
              # either from decoded strings.
              truncated=0,
              terminated=0,
              source_kind='training',
              process_index=process_index,
              prompt_index=prompt_index,
              path=str(results_path),
              offset=offset,
          ))
    for step, key in keys.items():
      pointers = sorted(
          indexes[key],
          key=lambda item: (item.process_index, item.prompt_index),
      )
      self._indexes[key] = pointers
      self._by_doc_id[key] = {item.doc_id: item for item in pointers}
    self._training_built.add(source_index)

  def clear_index(self, key: str) -> None:
    """Forget one checkpoint index so newly durable shards become visible."""
    checkpoint = self._checkpoint(key)
    if checkpoint.kind == 'training':
      self._training_built.discard(checkpoint.source_index)
      for item in self._checkpoints:
        if item.kind == 'training' and item.source_index == checkpoint.source_index:
          self._indexes.pop(item.key, None)
          self._by_doc_id.pop(item.key, None)
    else:
      self._indexes.pop(key, None)
      self._by_doc_id.pop(key, None)

  def list_documents(
      self,
      key: str,
      query: str = '',
      split: str = '',
      outcome: str = '',
      offset: int = 0,
      limit: int = 100,
  ) -> dict[str, Any]:
    documents = self._ensure_index(key)
    query = query.casefold().strip()

    def include(item: DocumentPointer) -> bool:
      if query and query not in item.question.casefold() and query not in str(item.doc_id):
        return False
      if split and split != 'all' and item.split != split:
        return False
      if outcome == 'relaxed_correct' and not item.relaxed_correct:
        return False
      if outcome == 'strict_correct' and not item.strict_correct:
        return False
      if outcome == 'no_correct' and item.relaxed_correct:
        return False
      if outcome == 'truncated' and not item.truncated:
        return False
      return True

    filtered = [item for item in documents if include(item)]
    offset = max(0, offset)
    limit = min(max(1, limit), 500)
    return {
        'total': len(filtered),
        'offset': offset,
        'limit': limit,
        'documents': [
            item.public_dict() for item in filtered[offset:offset + limit]
        ],
        'splits': sorted({item.split for item in documents}),
    }

  def get_document(self, key: str, doc_id: int) -> dict[str, Any]:
    self._ensure_index(key)
    try:
      pointer = self._by_doc_id[key][doc_id]
    except KeyError as error:
      raise KeyError(f'document {doc_id} not found for checkpoint {key}') from error
    with open(pointer.path, 'rb') as stream:
      stream.seek(pointer.offset)
      row = json.loads(stream.readline())
    if pointer.source_kind == 'training':
      row = self._normalize_training_row(row, pointer.doc_id)
    return row

  @staticmethod
  def _normalize_training_row(row: dict[str, Any], doc_id: int) -> dict[str, Any]:
    candidates = []
    for response in row.get('responses', []):
      answer_reward = float(response.get('answer_reward', 0))
      candidates.append({
          'candidate_index': int(response.get('generation_index', 0)),
          'trajectory_id': (
              f"rollout_{row['step']}_worker_{row['process_index']}_"
              f"prompt_{row['prompt_index']}_generation_"
              f"{response.get('generation_index', 0)}"
          ),
          'text': str(response.get('text', '')),
          'standard_correct': answer_reward > 0,
          'train_strict_correct': answer_reward > 0,
          'answer_reward': answer_reward,
          'format_reward': float(response.get('format_reward', 0)),
          'reward': float(response.get('reward', 0)),
          'termination_known': False,
      })
    return {
        'source_kind': 'training',
        'run_id': row.get('run_id'),
        'checkpoint_step': int(row['step']),
        'rollout_step': int(row['step']),
        'process_index': int(row['process_index']),
        'process_count': int(row.get('process_count', 0)),
        'prompt_index': int(row['prompt_index']),
        'doc_id': doc_id,
        'split': f"worker {row['process_index']}",
        'question': str(row.get('question', '')),
        'labels': [str(label) for label in row.get('label', [])],
        'prompt': str(row.get('prompt', '')),
        'candidates': candidates,
    }


_HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ChartQA checkpoint response viewer</title>
<style>
:root { --bg:#f5f3ee; --panel:#fffdf8; --ink:#25241f; --muted:#706d64;
  --line:#ddd8cc; --accent:#295f55; --good:#166534; --strict:#14549b;
  --bad:#991b1b; --warn:#9a5911; }
* { box-sizing:border-box } body { margin:0; color:var(--ink); background:var(--bg);
  font:15px/1.45 ui-sans-serif,system-ui,-apple-system,sans-serif }
header { padding:18px 24px; background:#173e38; color:white; display:flex;
  align-items:baseline; gap:16px } header h1 { margin:0; font:600 22px/1.2 ui-serif,Georgia,serif }
header span { opacity:.72; font-size:13px }
.layout { display:grid; grid-template-columns:minmax(290px,25vw) 1fr; height:calc(100vh - 64px) }
aside { border-right:1px solid var(--line); overflow:auto; padding:14px; background:#eeece5 }
main { overflow:auto; padding:24px; max-width:1100px; width:100%; margin:auto }
label { display:block; color:var(--muted); font-size:12px; margin:9px 0 4px }
input,select,button { width:100%; border:1px solid #c9c3b6; border-radius:6px; padding:8px;
  background:white; color:var(--ink) } .filters { display:grid; grid-template-columns:1fr 1fr; gap:8px }
.doc { background:transparent; text-align:left; border:0; border-bottom:1px solid var(--line);
  border-radius:0; padding:11px 5px; cursor:pointer }
.doc:hover,.doc.active { background:#dfebe6 }.doc strong { display:block; font-size:13px }
.doc small { display:block; color:var(--muted); overflow:hidden; white-space:nowrap; text-overflow:ellipsis }
.pager { display:flex; gap:8px; margin-top:10px }.pager button { cursor:pointer }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:10px;
  padding:18px; margin-bottom:16px; box-shadow:0 1px 3px #00000009 }
h2 { margin:0 0 8px; font:600 24px/1.25 ui-serif,Georgia,serif }
.answer { font-size:19px; color:var(--good); font-weight:650 }.muted { color:var(--muted) }
.chips { display:flex; flex-wrap:wrap; gap:6px; margin:10px 0 }.chip { border-radius:999px;
  padding:3px 8px; background:#ebe8df; font-size:12px }.good { color:var(--good); background:#dcfce7 }
.strict { color:var(--strict); background:#dbeafe }.bad { color:var(--bad); background:#fee2e2 }
.warn { color:var(--warn); background:#fef3c7 }.candidate { border-left:4px solid #b9b4a8 }
.candidate.relaxed { border-left-color:var(--good) }.candidate.strict-border { border-left-color:var(--strict) }
pre { white-space:pre-wrap; overflow-wrap:anywhere; font:14px/1.5 ui-monospace,SFMono-Regular,monospace;
  background:#f1efe8; border-radius:6px; padding:12px; margin:8px 0 }
details summary { cursor:pointer; color:var(--muted) }.empty { padding:30px; text-align:center; color:var(--muted) }
@media(max-width:800px){.layout{grid-template-columns:1fr;height:auto}aside{max-height:44vh;border-right:0;border-bottom:1px solid var(--line)}main{padding:14px}}
</style></head>
<body><header><h1>ChartQA response viewer</h1><span>questions · references · sampled answers</span></header>
<div class="layout"><aside>
<label>Checkpoint or training rollout</label><select id="checkpoint"></select>
<button id="refresh" style="margin-top:7px;cursor:pointer">Refresh checkpoint index</button>
<label>Search question or document ID</label><input id="search" placeholder="e.g. percentage or 142">
<div class="filters"><div><label>Split</label><select id="split"><option value="all">All</option></select></div>
<div><label>Outcome</label><select id="outcome"><option value="all">All</option><option value="relaxed_correct">Has correct/rewarded</option><option value="strict_correct">Has strict-correct</option><option value="no_correct">No correct sample</option><option value="truncated">Has truncation metadata</option></select></div></div>
<div id="count" class="muted" style="margin:12px 4px 4px"></div><div id="docs"></div>
<div class="pager"><button id="prev">← Previous</button><button id="next">Next →</button></div>
</aside><main id="main"><div class="panel empty">Choose a document to inspect its responses.</div></main></div>
<script>
const $=s=>document.querySelector(s); let offset=0,limit=100,current=null,debounce;
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function get(path){const r=await fetch(path);if(!r.ok)throw Error(await r.text());return r.json()}
async function checkpoints(){let d=await get('/api/checkpoints');$('#checkpoint').innerHTML=d.checkpoints.map(x=>`<option value="${esc(x.key)}">${esc(x.label)}</option>`).join('');await docs()}
async function docs(reset=false){if(reset)offset=0;let p=new URLSearchParams({checkpoint:$('#checkpoint').value,q:$('#search').value,split:$('#split').value,outcome:$('#outcome').value,offset,limit});
 let d=await get('/api/documents?'+p);$('#count').textContent=`${d.total.toLocaleString()} questions · showing ${d.total?offset+1:0}–${Math.min(offset+limit,d.total)}`;
 let old=$('#split').value;if($('#split').options.length===1){d.splits.forEach(s=>$('#split').add(new Option(s,s)));$('#split').value=old}
 $('#docs').innerHTML=d.documents.map(x=>{let identity=x.source_kind==='training'?`worker ${x.process_index} · prompt ${x.prompt_index}`:`#${x.doc_id} · ${esc(x.split)}`;let score=x.source_kind==='training'?`${x.relaxed_correct}/${x.candidate_count} rewarded`:`${x.relaxed_correct}/${x.candidate_count} relaxed · ${x.strict_correct}/${x.candidate_count} strict`;return `<button class="doc ${x.doc_id===current?'active':''}" data-id="${x.doc_id}"><strong>${identity}</strong><small>${esc(x.question)}</small><small>${score}</small></button>`}).join('')||'<div class="empty">No matching questions</div>';
 document.querySelectorAll('.doc').forEach(b=>b.onclick=()=>documentView(Number(b.dataset.id)));$('#prev').disabled=offset===0;$('#next').disabled=offset+limit>=d.total}
function badges(c,kind){let b=[];if(kind==='training'){b.push(c.answer_reward>0?'<span class="chip good">answer rewarded</span>':'<span class="chip bad">answer reward 0</span>');b.push(`<span class="chip">answer ${c.answer_reward}</span>`);b.push(`<span class="chip">format ${c.format_reward}</span>`);b.push(`<span class="chip">total ${c.reward}</span>`)}else{b.push(c.standard_correct?'<span class="chip good">relaxed correct</span>':'<span class="chip bad">incorrect</span>');if(c.train_strict_correct)b.push('<span class="chip strict">strict correct</span>');if(c.terminated)b.push('<span class="chip">EOS</span>');if(c.truncated)b.push('<span class="chip warn">truncated</span>');b.push(`<span class="chip">${c.token_count??0} tokens</span>`)}return b.join('')}
function filterResponses(value){document.querySelectorAll('.candidate').forEach(card=>{let show=value==='all'||(value==='relaxed'&&card.dataset.relaxed==='1')||(value==='strict'&&card.dataset.strict==='1')||(value==='incorrect'&&card.dataset.relaxed==='0')||(value==='truncated'&&card.dataset.truncated==='1');card.style.display=show?'block':'none'})}
async function documentView(id){current=id;let d=await get(`/api/document?checkpoint=${encodeURIComponent($('#checkpoint').value)}&doc_id=${id}`);await docs();
 let relaxed=d.candidates.filter(x=>x.standard_correct).length,strict=d.candidates.filter(x=>x.train_strict_correct).length,trunc=d.candidates.filter(x=>x.truncated).length;
 let training=d.source_kind==='training',identity=training?`rollout ${d.rollout_step} · worker ${d.process_index}/${d.process_count} · prompt ${d.prompt_index}`:`document #${d.doc_id} · ${esc(d.split)} · checkpoint ${d.checkpoint_step}`,summary=training?`<span class="chip good">${relaxed}/${d.candidates.length} answer-rewarded</span>`:`<span class="chip good">${relaxed}/${d.candidates.length} relaxed</span><span class="chip strict">${strict}/${d.candidates.length} strict</span><span class="chip warn">${trunc} truncated</span>`,correctName=training?'Rewarded correct':'Relaxed-correct';
 $('#main').innerHTML=`<section class="panel"><div class="muted">${identity}</div><h2>${esc(d.question)}</h2><div class="muted">Correct answer</div><div class="answer">${esc((d.labels||[]).join(' / '))}</div><div class="chips">${summary}</div><label>Show responses</label><select id="response-filter" style="max-width:240px"><option value="all">All ${d.candidates.length}</option><option value="relaxed">${correctName} ${relaxed}</option>${training?'':`<option value="strict">Strict-correct ${strict}</option>`}<option value="incorrect">Incorrect ${d.candidates.length-relaxed}</option>${training?'':`<option value="truncated">Truncated ${trunc}</option>`}</select><details style="margin-top:12px"><summary>Rendered model prompt</summary><pre>${esc(d.prompt)}</pre></details></section>`+
 d.candidates.map(c=>`<section class="panel candidate ${c.standard_correct?'relaxed':''} ${!training&&c.train_strict_correct?'strict-border':''}" data-relaxed="${c.standard_correct?1:0}" data-strict="${c.train_strict_correct?1:0}" data-truncated="${c.truncated?1:0}"><strong>Response ${c.candidate_index+1}</strong><div class="chips">${badges(c,d.source_kind)}</div><pre>${esc(c.text)}</pre><details><summary>${training?'Trajectory metadata':'Trajectory metadata and token IDs'}</summary><pre>${esc(JSON.stringify(training?{trajectory_id:c.trajectory_id,answer_reward:c.answer_reward,format_reward:c.format_reward,reward:c.reward}:{trajectory_id:c.trajectory_id,seed:c.seed,sampling_seed_applied:c.sampling_seed_applied,completion_token_ids:c.completion_token_ids},null,2))}</pre></details></section>`).join('');$('#response-filter').onchange=e=>filterResponses(e.target.value);window.scrollTo({top:0,behavior:'smooth'})}
$('#checkpoint').onchange=()=>{current=null;$('#split').innerHTML='<option value="all">All</option>';docs(true)};$('#refresh').onclick=async()=>{await get('/api/refresh?checkpoint='+encodeURIComponent($('#checkpoint').value));current=null;$('#split').innerHTML='<option value="all">All</option>';await docs(true)};$('#split').onchange=()=>docs(true);$('#outcome').onchange=()=>docs(true);$('#search').oninput=()=>{clearTimeout(debounce);debounce=setTimeout(()=>docs(true),180)};$('#prev').onclick=()=>{offset=Math.max(0,offset-limit);docs()};$('#next').onclick=()=>{offset+=limit;docs()};
checkpoints().catch(e=>$('#main').innerHTML=`<div class="panel bad">${esc(e)}</div>`);
</script></body></html>'''


def make_handler(store: ResultStore) -> type[BaseHTTPRequestHandler]:

  class Handler(BaseHTTPRequestHandler):

    def _json(self, value: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
      body = json.dumps(value, ensure_ascii=False).encode()
      self.send_response(status)
      self.send_header('Content-Type', 'application/json; charset=utf-8')
      self.send_header('Content-Length', str(len(body)))
      self.end_headers()
      self.wfile.write(body)

    def _error(self, status: HTTPStatus, message: str) -> None:
      self._json({'error': message}, status)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
      parsed = urlparse(self.path)
      query = parse_qs(parsed.query)
      try:
        if parsed.path == '/':
          body = _HTML.encode()
          self.send_response(HTTPStatus.OK)
          self.send_header('Content-Type', 'text/html; charset=utf-8')
          self.send_header('Content-Length', str(len(body)))
          self.end_headers()
          self.wfile.write(body)
        elif parsed.path == '/api/checkpoints':
          self._json({'checkpoints': store.checkpoints()})
        elif parsed.path == '/api/documents':
          self._json(store.list_documents(
              key=query['checkpoint'][0],
              query=query.get('q', [''])[0],
              split=query.get('split', [''])[0],
              outcome=query.get('outcome', [''])[0],
              offset=int(query.get('offset', ['0'])[0]),
              limit=int(query.get('limit', ['100'])[0]),
          ))
        elif parsed.path == '/api/refresh':
          key = query['checkpoint'][0]
          store.clear_index(key)
          self._json({'checkpoint': key, 'refreshed': True})
        elif parsed.path == '/api/document':
          self._json(store.get_document(
              key=query['checkpoint'][0],
              doc_id=int(query['doc_id'][0]),
          ))
        else:
          self._error(HTTPStatus.NOT_FOUND, 'not found')
      except (KeyError, ValueError) as error:
        self._error(HTTPStatus.BAD_REQUEST, str(error))
      except Exception as error:  # Keep UI failures visible and actionable.
        self._error(HTTPStatus.INTERNAL_SERVER_ERROR, repr(error))

    def log_message(self, format: str, *args: Any) -> None:
      print(f'[viewer] {self.address_string()} {format % args}')

  return Handler


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      '--results-root',
      action='append',
      type=Path,
      help=(
          'Run root containing step_XXXX directories, or one step directory. '
          'Repeat to combine base-model and trained-checkpoint results. '
          'Defaults to CHARTQA_PASSK_RESULTS_ROOT.'
      ),
  )
  parser.add_argument(
      '--training-samples',
      action='append',
      type=Path,
      help=(
          'GRPO sample directory containing process_XXXXX.jsonl files. '
          'Repeat to combine training runs.'
      ),
  )
  parser.add_argument('--host', default='127.0.0.1')
  parser.add_argument('--port', type=int, default=8765)
  parser.add_argument('--open-browser', action='store_true')
  args = parser.parse_args()
  if not args.results_root:
    env_root = os.environ.get('CHARTQA_PASSK_RESULTS_ROOT')
    args.results_root = [Path(env_root)] if env_root else []
  if not args.training_samples:
    env_samples = os.environ.get('QWEN3VL_GRPO_SAMPLE_DIR')
    args.training_samples = [Path(env_samples)] if env_samples else []
  if not args.results_root and not args.training_samples:
    parser.error(
        'provide --results-root, --training-samples, '
        'CHARTQA_PASSK_RESULTS_ROOT, or QWEN3VL_GRPO_SAMPLE_DIR'
    )
  return args


def main() -> None:
  args = _parse_args()
  store = ResultStore(args.results_root, args.training_samples)
  server = ThreadingHTTPServer((args.host, args.port), make_handler(store))
  url = f'http://{args.host}:{server.server_port}'
  print(f'ChartQA response viewer: {url}')
  for checkpoint in store.checkpoints():
    print(f"  {checkpoint['label']}: {checkpoint['path']}")
  if args.open_browser:
    webbrowser.open(url)
  try:
    server.serve_forever()
  except KeyboardInterrupt:
    pass
  finally:
    server.server_close()


if __name__ == '__main__':
  main()
