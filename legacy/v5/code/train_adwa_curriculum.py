"""Shim. Implementation: rfseek.train.curriculum (protocol v5).

  python train_adwa_curriculum.py --protocol v5 --no-memory
  python scripts/train.py --no-memory --log-dir outputs/v5_protocol/nomem_s7
"""
from __future__ import annotations

from rfseek.losses.imitation import imitation_loss as dagger_loss
from rfseek.train.collect import clone_diagnostics, expert_theta_go_stop
from rfseek.train.config import (
    STAGES, STAGES_V3, STAGES_V4, STAGES_V5, Stage, stage_config,
)
from rfseek.train.curriculum import main
from rfseek.train.evaluate import evaluate_detailed, format_eval_block, spl_score
from rfseek.train.freeze import set_ppo_trainable

__all__ = [
    "STAGES", "STAGES_V3", "STAGES_V4", "STAGES_V5", "Stage", "stage_config",
    "dagger_loss", "clone_diagnostics", "expert_theta_go_stop",
    "evaluate_detailed", "format_eval_block", "spl_score", "set_ppo_trainable",
    "main",
]


if __name__ == "__main__":
    main()
