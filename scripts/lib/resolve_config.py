#!/usr/bin/env python3
"""Resolve a GRPO YAML config into launcher exports without importing JAX.

Prints the same ``export NAME=value`` lines as ``python -m
qwen3vl.grpo.config --config ...``, but needs only PyYAML: importing the
``qwen3vl`` package loads the model and JAX, which a controller machine
does not need to have.
"""

import importlib.util
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path, *, package: bool = False) -> types.ModuleType:
  spec = importlib.util.spec_from_file_location(
      name, path, submodule_search_locations=[str(path.parent)] if package else None
  )
  module = importlib.util.module_from_spec(spec)
  sys.modules[name] = module
  spec.loader.exec_module(module)
  return module


def main(argv: list[str]) -> None:
  # Bypass qwen3vl/__init__.py (it imports the model); qwen3vl.grpo's own
  # __init__ only defines SEMANTICS_VERSION.
  root = types.ModuleType('qwen3vl')
  root.__path__ = [str(ROOT / 'qwen3vl')]
  sys.modules['qwen3vl'] = root
  _load('qwen3vl.grpo', ROOT / 'qwen3vl/grpo/__init__.py', package=True)
  config = _load('qwen3vl.grpo.config', ROOT / 'qwen3vl/grpo/config.py')
  config._emit_shell_main(argv)  # pylint: disable=protected-access


if __name__ == '__main__':
  main(sys.argv[1:])
