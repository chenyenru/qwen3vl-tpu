"""Pure validation tests for the exact Vero production checkpoint gate."""

from __future__ import annotations

import pytest

from scripts import validate_vero_chartocr_checkpoint as validator


@pytest.mark.parametrize('step', [80, 160, 2_000, 2_056])
def test_checkpoint_cadence_accepts_periodic_and_forced_final(step: int) -> None:
  validator._validate_checkpoint_step(step)


@pytest.mark.parametrize('step', [-1, 0, 1, 79, 81, 2_055, 2_057])
def test_checkpoint_cadence_rejects_partial_or_contaminated_steps(
    step: int,
) -> None:
  with pytest.raises(ValueError, match='positive multiple of 80'):
    validator._validate_checkpoint_step(step)
