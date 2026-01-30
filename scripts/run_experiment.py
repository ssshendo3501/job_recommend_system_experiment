#!/usr/bin/env python
"""
Experiment runner script.

Usage:
    # Run single experiment
    python scripts/run_experiment.py --config configs/experiments/crossjoin_gbdt.yaml

    # Run multiple experiments and compare
    python scripts/run_experiment.py --compare configs/experiments/*.yaml

    # Generate data only
    python scripts/run_experiment.py --generate-data --n-users 1000 --n-jobs 500

Examples:
    # Quick test run
    python scripts/run_experiment.py --config configs/experiments/crossjoin_gbdt.yaml

    # Compare all configurations
    python scripts/run_experiment.py --compare configs/experiments/crossjoin_gbdt.yaml configs/experiments/twotower_gbdt.yaml
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.generator import DataGenerator
from src.experiment.runner import ExperimentRunner


def main():
    parser = argparse.ArgumentParser(
        description="Run job recommendation experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--config",
        type=str,
        help="Path to experiment configuration file",
    )
    parser.add_argument(
        "--compare",
        nargs="+",
        help="Multiple config files for comparison",
    )
    parser.add_argument(
        "--generate-data",
        action="store_true",
        help="Generate data only (no experiment)",
    )
    parser.add_argument(
        "--n-users",
        type=int,
        default=1000,
        help="Number of users to generate (default: 1000)",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=500,
        help="Number of jobs to generate (default: 500)",
    )
    parser.add_argument(
        "--n-interactions",
        type=int,
        default=10000,
        help="Number of interactions to generate (default: 10000)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/experiments",
        help="Output directory for results (default: outputs/experiments)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )

    args = parser.parse_args()

    if args.generate_data:
        # Generate data only
        print("Generating dummy data...")
        generator = DataGenerator(seed=args.seed)
        dataset = generator.generate(
            n_users=args.n_users,
            n_jobs=args.n_jobs,
            n_interactions=args.n_interactions,
        )
        summary = dataset.summary()
        print(f"Generated dataset:")
        print(f"  Users: {summary['n_users']}")
        print(f"  Jobs: {summary['n_jobs']}")
        print(f"  Interactions: {summary['n_interactions']}")
        print(f"  Positive ratio: {summary['positive_ratio']:.2%}")

    elif args.compare:
        # Compare multiple experiments
        runner = ExperimentRunner(output_dir=args.output_dir, seed=args.seed)
        results = runner.run_comparison(args.compare)
        print(f"\nCompleted {len(results)} experiments")

    elif args.config:
        # Run single experiment
        runner = ExperimentRunner(output_dir=args.output_dir, seed=args.seed)
        result = runner.run(args.config)
        print(f"\nExperiment ID: {result.experiment_id}")

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
