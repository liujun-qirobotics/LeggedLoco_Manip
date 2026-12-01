#!/usr/bin/env python3
# Copyright (c) 2026, liujun-qirobotics.
# SPDX-License-Identifier: Apache-2.0

"""Launch the Go2-Piper multitask scene, planner and desktop Mission Control."""

import sys
from pathlib import Path

DEPLOY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DEPLOY_ROOT))

from task_planner.runtime import main

if __name__ == "__main__":
    raise SystemExit(main())
