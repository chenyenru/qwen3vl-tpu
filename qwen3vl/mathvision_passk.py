"""Vero MathVision reasoning prompt/scorer with offline, fingerprinted assets.

Load only the two pure entry points from the pinned Vero task: importing its
whole utils module would initialize unrelated GPU/LLM-judge dependencies.
"""

from __future__ import annotations

import ast
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path

from qwen3vl import chartqa_passk

METRIC_SEMANTICS = 'vero_mathvision_test_reasoning_standard_v1'
SCORER = 'vero_mathvision_standard_eval_v1'
TASK_ROOT = Path(__file__).resolve().parents[1] / 'vendor/tpu-vero-eval/lmms_eval/tasks'
SOURCE_FILES = (
    'mathvision/utils.py',
    'mathvision/eval_utils.py',
    'mathvision/mathvision_test_reasoning.yaml',
    '_task_utils/answer_extraction.py',
    '_task_utils/response_truncation.py',
)
shard_doc_ids = chartqa_passk.shard_doc_ids
worker_shard_ids = chartqa_passk.worker_shard_ids
candidate_seed = chartqa_passk.candidate_seed
trim_completion_tokens = chartqa_passk.trim_completion_tokens
right_pad_completion_tokens = chartqa_passk.right_pad_completion_tokens
aggregate_documents = chartqa_passk.aggregate_documents
merge_aggregate_summaries = chartqa_passk.merge_aggregate_summaries

_tokenizer = None


def scoring_assets(tokenizer_dir: str | Path) -> dict:
  root = Path(tokenizer_dir).resolve()
  if not (root / 'tokenizer.json').is_file():
    raise FileNotFoundError(f'MathVision scorer tokenizer is missing: {root}')
  digest = hashlib.sha256()
  for path in sorted(root.rglob('*')):
    if path.is_file():
      digest.update(str(path.relative_to(root)).encode())
      digest.update(b'\0')
      digest.update(path.read_bytes())
  return {
      'tokenizer_dir': str(root),
      'tokenizer_sha256': digest.hexdigest(),
      'max_response_tokens': 8096,
  }


def configure_scorer(tokenizer_dir: str | Path) -> None:
  from transformers import AutoTokenizer
  global _tokenizer
  _tokenizer = AutoTokenizer.from_pretrained(
      str(tokenizer_dir), local_files_only=True, trust_remote_code=False,
      use_fast=True,
  )


def _truncate_response(text: str) -> str:
  # Exact active (HF-tokenizer) behavior of Vero response_truncation.py.
  if _tokenizer is None:
    raise RuntimeError('configure the offline MathVision scorer before scoring')
  tokens = _tokenizer.encode(text, add_special_tokens=False)
  if len(tokens) <= 8096:
    return text
  return _tokenizer.decode(
      tokens[-8096:], skip_special_tokens=False,
      clean_up_tokenization_spaces=False,
  )


@lru_cache(maxsize=None)
def _load_module(relative: str):
  path = TASK_ROOT / relative
  spec = importlib.util.spec_from_file_location(
      'vero_mathvision_' + path.stem, path
  )
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


@lru_cache(maxsize=None)
def _entrypoint(name: str):
  path = TASK_ROOT / 'mathvision/utils.py'
  source = ast.parse(path.read_text(), filename=str(path))
  functions = [
      node for node in source.body
      if isinstance(node, ast.FunctionDef) and node.name == name
  ]
  if len(functions) != 1:
    raise RuntimeError(f'missing or ambiguous Vero entrypoint: {name}')
  namespace = {}
  if name == 'mathvision_process_results':
    from math_verify import parse
    from math_verify.parser import StringExtractionConfig
    math_utils = _load_module('mathvision/eval_utils.py')
    namespace.update(
        extract_final_answer=_load_module(
            '_task_utils/answer_extraction.py'
        ).extract_final_answer,
        truncate_response_tail_tiktoken=_truncate_response,
        math_verify_parse=parse,
        StringExtractionConfig=StringExtractionConfig,
        find_math_answer=math_utils.find_math_answer,
        is_equal=math_utils.is_equal,
        is_number=math_utils.is_number,
    )
  exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), namespace)
  return namespace[name]


def render_question(document: dict) -> str:
  return _entrypoint('mathvision_doc_to_text_custom')(
      document,
      {'prompt_format': 'solution', 'mc_prompt': '', 'short_answer_prompt': ''},
  )


def score_completion(completion: str, document: dict) -> bool:
  result = _entrypoint('mathvision_process_results')(document, [completion])
  return bool(result['mathvision_standard_eval']['scores'][0])


def document_metrics(scores) -> dict[str, float]:
  if not scores:
    raise ValueError('at least one MathVision completion is required')
  result = {'mathvision_standard_eval': sum(scores) / len(scores)}
  for k in chartqa_passk.PASS_K_VALUES:
    if k <= len(scores):
      result[f'pass@{k}'] = chartqa_passk.calculate_pass_at_k(scores, k)
  return result
