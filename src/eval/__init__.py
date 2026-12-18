"""Independent leak-free evaluation and synthetic benchmark suite for Cascade Hunters (Challenge 2.3).

Owned exclusively by @verifier. Do not modify from solver modules.

Reserved verifier seed space: SeedSequence(910_001 .. 919_999).
Solvers MUST keep training/simulation seeds < 800_000_000 (and never use SeedSequence(910_xxx)).
"""

__all__ = [
    "BENCHMARK_ROOT",
    "VERIFIER_RESERVED_SEEDS",
    "evaluate_posteriors",
    "evaluate_predictions",
    "format_evaluation_report",
    "iter_benchmark_public",
    "load_benchmark_answers",
    "load_benchmark_public",
    "run_benchmark",
    "validate_submission_csv",
]


def __getattr__(name: str):
    if name in __all__:
        from . import evaluate as _ev

        return getattr(_ev, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
