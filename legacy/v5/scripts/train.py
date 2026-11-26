#!/usr/bin/env python3
"""v5 entry: IL then heading-only PPO. Spec: pddl/source_seeking.pddl."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rfseek.train.curriculum import main

if __name__ == "__main__":
    main()
