# Trainer configuration

GRPO training uses a typed YAML file as its primary configuration interface.
The checked-in baseline is [`config/grpo/base.yaml`](../config/grpo/base.yaml).

Run it directly with:

```bash
python -m qwen3vl.grpo --config config/grpo/base.yaml
```

The multi-host launcher accepts the same arguments and resolves the YAML on
the controller before distributing the configuration to workers:

```bash
bash scripts/run_rl_vanilla.sh --config config/grpo/base.yaml
```

For small experiment changes, use repeatable dotted overrides. Values use YAML
syntax, so booleans, lists, numbers, and `null` retain their types:

```bash
python -m qwen3vl.grpo \
  --config config/grpo/base.yaml \
  --set training.max_steps=20 \
  --set rollout.temperature=0.8 \
  --set logging.wandb_enabled=true
```

The loader rejects unknown groups, unknown keys, and values of the wrong type.
Strings in YAML support environment expansion, for example
`checkpoint.directory: ${RUN_ROOT}/checkpoints`. Keep infrastructure settings
such as TPU topology, cloud project, zone, and service account in the launcher
environment; model, data, rollout, optimization, checkpoint, and experiment
logging settings belong in YAML.

At startup, process 0 writes the fully resolved configuration to
`resolved_config.yaml` next to the checkpoint directory and includes it in the
Weights & Biases configuration.

The old `QWEN3VL_*` environment variables remain supported when `--config` is
omitted. The multi-host launcher also uses that representation internally as a
transport after resolving YAML. It is a compatibility detail, not the source
of truth for new experiment definitions.
