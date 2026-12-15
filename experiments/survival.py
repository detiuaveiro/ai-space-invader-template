"""Confirm held-out survival using the frozen weights from both training horizons."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from experiments.evaluate import (
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    METHODS,
    SEARCH_SEEDS,
    SURVIVAL_STEPS,
    load_policies,
    run_phase,
    write_csv,
)


GAME_SEEDS = tuple(range(2300, 2330))
FPS = 30
FRAMES_PER_MINUTE = FPS * 60


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Estimate restricted mean survival and bootstrap six paired game-seed contrasts."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["policy"], row["game_seed"]].append(row)

    summaries = {}
    survival_by_seed = {}
    for name in dict.fromkeys(row["policy"] for row in rows):
        games = [row for seed in GAME_SEEDS for row in groups[name, seed]]
        minutes = np.array([
            mean(row["steps"] for row in groups[name, seed]) / FRAMES_PER_MINUTE
            for seed in GAME_SEEDS
        ])
        survival_by_seed[name] = minutes
        summaries[name] = {
            "games": len(games),
            "restricted_mean_survival_minutes": float(minutes.mean()),
            "reached_limit": sum(row["stop_reason"] == "max_steps" for row in games),
            "restricted_mean_first_loss_minutes": mean(
                row["first_life_lost_step"] or SURVIVAL_STEPS for row in games
            ) / FRAMES_PER_MINUTE,
            "no_life_lost_at_limit": sum(row["first_life_lost_step"] is None for row in games),
        }

    comparisons = [(f"{method}_long", reference) for method in METHODS for reference in (method, "manual")]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(len(GAME_SEEDS), size=(BOOTSTRAP_SAMPLES, len(GAME_SEEDS)))
    adjusted_tail = 0.025 / len(comparisons)
    paired = []
    for name, reference in comparisons:
        delta = survival_by_seed[name] - survival_by_seed[reference]
        bootstrap_means = delta[indices].mean(axis=1)
        paired.append({
            "policy": name,
            "reference": reference,
            "mean_difference_minutes": float(delta.mean()),
            "ci95": np.quantile(bootstrap_means, (0.025, 0.975)).tolist(),
            "ci95_bonferroni": np.quantile(bootstrap_means, (adjusted_tail, 1 - adjusted_tail)).tolist(),
        })

    return {
        "game_seeds": list(GAME_SEEDS),
        "search_seeds": list(SEARCH_SEEDS),
        "max_steps": SURVIVAL_STEPS,
        "fps": FPS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "policies": summaries,
        "paired_survival_differences": paired,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the planned one-hour survival evaluation.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=Path("results/survival_holdout"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")

    policies = [
        policy for policy in load_policies(Path("results/training"), Path("results/training_long"))
        if policy.name == "manual" or policy.weights is not None
    ]
    rows = run_phase("survival", policies, GAME_SEEDS, SURVIVAL_STEPS, args.workers)
    summary = summarize(rows)
    args.output_dir.mkdir(parents=True)
    write_csv(args.output_dir / "survival.csv", rows)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
