#!/usr/bin/env python3
"""Backfill W&B metrics from a qwen3vl.grpo worker log."""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path


ROLLING_RE = re.compile(r"\[step (?P<step>\d+)\] rolling out (?P<n>\d+) completions")
ROLLOUT_RE = re.compile(
    r"\[step (?P<step>\d+)\] local rollout complete sec=(?P<sec>[-+0-9.eE]+)"
)
BARRIER_RE = re.compile(
    r"\[step (?P<step>\d+)\] BARRIER EXIT .* elapsed_sec=(?P<sec>[-+0-9.eE]+)"
)
COMPLETION_RE = re.compile(
    r"\[step (?P<step>\d+)\] completion\[0\] len=(?P<len>\d+) "
    r"label=(?P<label>.*?) ans_r=(?P<ans>[-+0-9.eE]+) "
    r"fmt_r=(?P<fmt>[-+0-9.eE]+) text=(?P<text>.*)$"
)
REWARDS_RE = re.compile(
    r"\[step (?P<step>\d+)\] rewards mean=(?P<mean>[-+0-9.eE]+) "
    r"min=(?P<min>[-+0-9.eE]+) max=(?P<max>[-+0-9.eE]+) "
    r"advantages \|range\|=\[(?P<adv_min>[-+0-9.eE]+), (?P<adv_max>[-+0-9.eE]+)\]"
)
LOSS_RE = re.compile(r"\[step (?P<step>\d+)\] loss=(?P<loss>[-+0-9.eE]+)")
CKPT_RE = re.compile(r"GRPO smoke complete\. Checkpoints in (?P<path>.*)$")


def _step(metrics: dict[int, dict], step: str | int) -> dict:
  return metrics.setdefault(int(step), {})


def parse_log(path: Path) -> tuple[dict[int, dict], str | None]:
  metrics: dict[int, dict] = {}
  checkpoint_path = None
  for line in path.read_text(errors="replace").splitlines():
    if m := ROLLING_RE.search(line):
      _step(metrics, m["step"])["rollout/completions"] = int(m["n"])
    elif m := ROLLOUT_RE.search(line):
      _step(metrics, m["step"])["time/local_rollout_sec"] = float(m["sec"])
    elif m := BARRIER_RE.search(line):
      _step(metrics, m["step"])["time/post_rollout_barrier_sec"] = float(m["sec"])
    elif m := COMPLETION_RE.search(line):
      row = _step(metrics, m["step"])
      row["sample/completion0_len"] = int(m["len"])
      row["sample/answer_reward0"] = float(m["ans"])
      row["sample/format_reward0"] = float(m["fmt"])
      label = m["label"]
      text = m["text"]
      try:
        label = ast.literal_eval(label)
      except (SyntaxError, ValueError):
        pass
      try:
        text = ast.literal_eval(text)
      except (SyntaxError, ValueError):
        pass
      row["sample/label0"] = str(label)
      row["sample/completion0"] = str(text)
    elif m := REWARDS_RE.search(line):
      row = _step(metrics, m["step"])
      row["reward/mean"] = float(m["mean"])
      row["reward/min"] = float(m["min"])
      row["reward/max"] = float(m["max"])
      row["advantage/min"] = float(m["adv_min"])
      row["advantage/max"] = float(m["adv_max"])
    elif m := LOSS_RE.search(line):
      _step(metrics, m["step"])["loss"] = float(m["loss"])
    elif m := CKPT_RE.search(line):
      checkpoint_path = m["path"].strip()
  return metrics, checkpoint_path


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--log", type=Path, required=True)
  parser.add_argument("--project", default="qwen3vl-grpo-verify")
  parser.add_argument("--entity", default=None)
  parser.add_argument("--name", required=True)
  parser.add_argument("--id", required=True)
  parser.add_argument("--checkpoint-path", default=None)
  parser.add_argument("--dry-run", action="store_true")
  args = parser.parse_args()

  metrics, parsed_ckpt = parse_log(args.log)
  checkpoint_path = args.checkpoint_path or parsed_ckpt
  if not metrics:
    raise SystemExit(f"No step metrics found in {args.log}")

  print(f"Parsed {len(metrics)} steps from {args.log}")
  print(f"Step range: {min(metrics)}..{max(metrics)}")
  if checkpoint_path:
    print(f"Checkpoint path: {checkpoint_path}")

  if args.dry_run:
    for step in sorted(metrics)[:3]:
      print(step, metrics[step])
    for step in sorted(metrics)[-3:]:
      print(step, metrics[step])
    return

  import wandb

  run = wandb.init(
      project=args.project,
      entity=args.entity,
      id=args.id,
      name=args.name,
      resume="allow",
      config={
          "backfilled_from_log": str(args.log),
          "checkpoint_path": checkpoint_path,
          "qwen3vl_mini_batch_size": 32,
          "qwen3vl_num_prompts": 2,
          "qwen3vl_num_generations": 16,
          "qwen3vl_rollout_batch_size": 8,
          "qwen3vl_max_steps": 150,
      },
  )
  if checkpoint_path:
    wandb.run.summary["checkpoint_path"] = checkpoint_path
  for step in sorted(metrics):
    wandb.log(metrics[step], step=step)
  run.finish()


if __name__ == "__main__":
  main()
