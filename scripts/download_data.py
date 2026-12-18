#!/usr/bin/env python3
"""Download and verify the official Cascade Hunters dataset from Hugging Face Hub.

Fetches `omniscale-ai/cascade-hunters` directly into `data/cascade-hunters` at the
verified post-Dec-15-2026 revision (secret-seed test replacement) and prints
verified counts and array shapes.

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --local-dir data/cascade-hunters --workers 4
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

REPO_ID = "omniscale-ai/cascade-hunters"
VERIFIED_REVISION = "1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def verify_dataset(data_dir: Path) -> dict:
    """Verify expected counts and shapes of the downloaded Cascade Hunters dataset."""
    ipt_dir = data_dir / "theory" / "ipt"
    qmc_dir = data_dir / "theory" / "qmc"
    dev_dir = data_dir / "pseudo" / "dev"
    test_dir = data_dir / "pseudo" / "test"
    exp_dir = data_dir / "experiment"

    for p in (ipt_dir / "index.csv", dev_dir / "answers.csv", test_dir, exp_dir, qmc_dir):
        if not p.exists():
            raise FileNotFoundError(f"Missing required dataset path: {p}")

    with open(ipt_dir / "index.csv") as f:
        ipt_rows = list(csv.DictReader(f))
    dev_ids = sorted(p.name for p in dev_dir.iterdir() if p.is_dir())
    test_ids = sorted(p.name for p in test_dir.iterdir() if p.is_dir())
    exps = {
        d.name: sorted(p.stem for p in d.glob("*.npz"))
        for d in sorted(exp_dir.iterdir())
        if d.is_dir()
    }
    qmc_files = sorted(str(p.relative_to(qmc_dir)) for p in qmc_dir.rglob("*") if p.is_file())

    summary = {
        "data_dir": str(data_dir),
        "verified_hf_revision": VERIFIED_REVISION,
        "theory_ipt_count": len(ipt_rows),
        "theory_qmc_files": len(qmc_files),
        "pseudo_dev_count": len(dev_ids),
        "pseudo_test_count": len(test_ids),
        "experiment_datasets": len(exps),
        "experiment_panels": sum(len(v) for v in exps.values()),
        "experiments": exps,
    }
    assert summary["theory_ipt_count"] == 86, f"Expected 86 IPT cascades, got {summary['theory_ipt_count']}"
    assert summary["pseudo_dev_count"] == 60, f"Expected 60 dev spectra, got {summary['pseudo_dev_count']}"
    assert summary["pseudo_test_count"] == 240, f"Expected 240 test spectra, got {summary['pseudo_test_count']}"
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--local-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "cascade-hunters",
        help="Destination directory for dataset snapshot",
    )
    ap.add_argument(
        "--revision",
        type=str,
        default=VERIFIED_REVISION,
        help="Hugging Face dataset commit SHA (defaults to verified post-Dec-15-2026 revision)",
    )
    ap.add_argument("--workers", type=int, default=4, help="Max concurrent download workers")
    ap.add_argument("--verify-only", action="store_true", help="Skip download and verify existing local copy")
    args = ap.parse_args()

    local_dir = args.local_dir.resolve()
    if not args.verify_only:
        from huggingface_hub import snapshot_download

        print(f"Downloading {REPO_ID} @ {args.revision} -> {local_dir} ...")
        snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=args.revision,
            local_dir=str(local_dir),
            max_workers=max(1, min(args.workers, 4)),
        )

    os.environ["CASCADE_HUNTERS_DATA"] = str(local_dir)
    summary = verify_dataset(local_dir)
    print("Dataset verification PASSED:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
