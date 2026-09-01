# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared JAX runtime initialization for Qwen3-VL entry points."""

from __future__ import annotations

import logging
import os

import jax


logger = logging.getLogger(__name__)


def initialize_jax_distributed() -> None:
  """Initialize JAX distributed when explicitly enabled by the launcher."""
  if os.environ.get('TUNIX_JAX_DISTRIBUTED_AUTO_INIT', '').lower() not in (
      '1',
      'true',
      'yes',
      'on',
  ):
    return
  if jax.distributed.is_initialized():
    return
  timeout_seconds = int(
      os.environ.get('TUNIX_JAX_DISTRIBUTED_INIT_TIMEOUT_SECONDS', '300')
  )
  coordinator_address = os.environ.get('JAX_COORDINATOR_ADDRESS')
  num_processes = os.environ.get('JAX_PROCESS_COUNT')
  process_id = os.environ.get('JAX_PROCESS_ID')
  if coordinator_address and num_processes and process_id:
    logger.info(
        'Initializing JAX distributed runtime explicitly: '
        'coordinator=%s process_id=%s/%s.',
        coordinator_address,
        process_id,
        num_processes,
    )
    jax.distributed.initialize(
        coordinator_address=coordinator_address,
        num_processes=int(num_processes),
        process_id=int(process_id),
        initialization_timeout=timeout_seconds,
    )
  else:
    logger.info(
        'Initializing JAX distributed runtime with automatic cluster detection.'
    )
    jax.distributed.initialize(initialization_timeout=timeout_seconds)
