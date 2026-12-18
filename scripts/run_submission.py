#!/usr/bin/env python3
"""Reproducible submission runner wrapping `src.cli`.

Examples:
    python scripts/run_submission.py --solver inference --split test --out submissions/test_predictions.csv
    python scripts/run_submission.py --solver consensus --split dev --workers 4
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cli import main

if __name__ == "__main__":
    main()
