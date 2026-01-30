#!/usr/bin/env python
"""Prepare Kaggle Job Recommendation Challenge data for experiments.

This script loads the raw Kaggle data, converts it to Dataset format,
and saves it as parquet or CSV for fast loading in experiments.

Usage:
    uv run python scripts/prepare_kaggle_data.py \
        --input data/raw/job-recommendation \
        --output data/processed/kaggle_job_recommendation \
        --format parquet \
        --max-users 10000 \
        --max-jobs 5000
"""

import argparse
from pathlib import Path

from src.data.io import DatasetIO
from src.data.kaggle_loader import KaggleDataLoader


def main():
    parser = argparse.ArgumentParser(
        description="Prepare Kaggle Job Recommendation data for experiments"
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw/job-recommendation",
        help="Path to raw Kaggle data directory (default: data/raw/job-recommendation)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/processed/kaggle_job_recommendation",
        help="Path to output directory (default: data/processed/kaggle_job_recommendation)",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["parquet", "csv"],
        default="parquet",
        help="Output format (default: parquet)",
    )
    parser.add_argument(
        "--max-users",
        type=int,
        default=None,
        help="Maximum number of users to include (default: all)",
    )
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help="Maximum number of jobs to include (default: all)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling (default: 42)",
    )

    args = parser.parse_args()

    print(f"Loading Kaggle data from: {args.input}")
    print(f"Max users: {args.max_users or 'all'}")
    print(f"Max jobs: {args.max_jobs or 'all'}")

    # Load raw data
    dataset = KaggleDataLoader.load_job_recommendation_challenge(
        data_dir=args.input,
        max_users=args.max_users,
        max_jobs=args.max_jobs,
        seed=args.seed,
    )

    print(f"\nLoaded dataset:")
    print(f"  - Users: {len(dataset.users)}")
    print(f"  - Jobs: {len(dataset.jobs)}")
    print(f"  - Interactions: {len(dataset.interactions)}")

    # Save processed data
    print(f"\nSaving to: {args.output} ({args.format} format)")
    DatasetIO.save(dataset, args.output, format=args.format)

    print("\nDone! You can now use this data in experiments with:")
    print(f"  data:")
    print(f"    source: processed")
    print(f"    processed:")
    print(f"      path: {args.output}")
    print(f"      format: {args.format}")


if __name__ == "__main__":
    main()
