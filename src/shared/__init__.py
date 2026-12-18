"""Shared data loading and precomputed theory-grid utilities for Cascade Hunters."""
from .data import (
    PROJECT_ROOT,
    DATA_DIR,
    UPSTREAM_CH_SRC,
    configure_environment,
    load_theory_index,
    load_all_theories,
    load_dev_split,
    load_test_split,
    load_dev_answers,
    build_near_hit_matrix,
    write_submission_csv,
)
from .theory_cache import TheoryBank

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "UPSTREAM_CH_SRC",
    "configure_environment",
    "load_theory_index",
    "load_all_theories",
    "load_dev_split",
    "load_test_split",
    "load_dev_answers",
    "build_near_hit_matrix",
    "write_submission_csv",
    "TheoryBank",
]
