"""Evaluate both blocks of the random-search replication."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from agents.weighted_agent import load_weights
from experiments.evaluate import Policy, SURVIVAL_STEPS, TEST_STEPS, run_phase, write_csv


ORIGINAL_SEEDS = (7, 17, 27)
REPLICATION_SEEDS = (37, 47, 57, 67, 77, 87, 97)
SEARCH_SEEDS = ORIGINAL_SEEDS + REPLICATION_SEEDS
NEW_SEEDS = (107, 117, 127, 137, 147, 157, 167, 177, 187, 197, 207, 217, 227)
GAME_SEEDS = tuple(range(2400, 2430))
ROOT = Path("results/random_replication")
EXTENDED_ROOT = Path("results/random_replication_extended")
FRAMES_PER_MINUTE = 1800
BOOTSTRAP_SEED = 2026
BOOTSTRAP_SAMPLES = 10000


def load_policies(extended: bool = False) -> list[Policy]:
    policies = [] if extended else [Policy("manual")]
    seeds = NEW_SEEDS if extended else SEARCH_SEEDS
    for horizon, original in (
        ("short", Path("results/training/random")),
        ("long", Path("results/training_long/random")),
    ):
        root = EXTENDED_ROOT if extended else ROOT
        for seed in seeds:
            directory = original if seed in ORIGINAL_SEEDS else root / f"training_{horizon}"
            weights = load_weights(directory / str(seed) / "weights.json")
            policies.append(Policy(horizon, seed, weights))
    return policies


def paired_differences(rows: list[dict[str, Any]], metric: str) -> np.ndarray:
    """Align the two horizons by search seed and game seed."""
    values = {(row["policy"], row["search_seed"], row["game_seed"]): row[metric] for row in rows}
    return np.array([
        [values["long", search_seed, game_seed] - values["short", search_seed, game_seed]
         for game_seed in GAME_SEEDS]
        for search_seed in SEARCH_SEEDS
    ])


def survival_interval(deltas: np.ndarray) -> list[float]:
    """Resample the paired search seeds and paired game seeds independently."""
    search_count, game_count = deltas.shape
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    search_indices = rng.integers(search_count, size=(BOOTSTRAP_SAMPLES, search_count))
    game_indices = rng.integers(game_count, size=(BOOTSTRAP_SAMPLES, game_count))
    samples = deltas[search_indices[:, :, None], game_indices[:, None, :]].mean(axis=(1, 2))
    return np.quantile(samples, (0.025, 0.975)).tolist()


def training_frames(root: Path, seeds: tuple[int, ...]) -> dict[str, int]:
    frames = {}
    for horizon in ("short", "long"):
        total = 0
        for seed in seeds:
            path = root / f"training_{horizon}" / str(seed) / "training.csv"
            with path.open(newline="", encoding="utf-8") as file:
                total += sum(int(row["train_steps"]) + int(row["validation_steps"] or 0) for row in csv.DictReader(file))
        frames[horizon] = total
    return frames


def summarize(test: list[dict[str, Any]], survival: list[dict[str, Any]]) -> dict[str, Any]:
    """Estimate the replication contrast with uncertainty over both paired seed dimensions."""
    survival_deltas = paired_differences(survival, "steps") / FRAMES_PER_MINUTE
    score_deltas = paired_differences(test, "score")
    replicate = np.isin(SEARCH_SEEDS, REPLICATION_SEEDS)
    observed = survival_deltas[replicate]

    groups = {}
    for group, seeds in (("replication", REPLICATION_SEEDS), ("all_runs", SEARCH_SEEDS)):
        metrics = {}
        for name in ("manual", "short", "long"):
            games = [row for row in survival if row["policy"] == name
                     and (name == "manual" or row["search_seed"] in seeds)]
            scores = [row["score"] for row in test if row["policy"] == name
                      and (name == "manual" or row["search_seed"] in seeds)]
            metrics[name] = {
                "games": len(games),
                "mean_survival_minutes": mean(row["steps"] for row in games) / FRAMES_PER_MINUTE,
                "reached_limit": sum(row["stop_reason"] == "max_steps" for row in games),
                "mean_score_at_two_minutes": mean(scores),
            }
        groups[group] = metrics

    return {
        "game_seeds": list(GAME_SEEDS),
        "replication_search_seeds": list(REPLICATION_SEEDS),
        "original_search_seeds": list(ORIGINAL_SEEDS),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "primary_replication_survival": {
            "mean_difference_minutes": float(observed.mean()),
            "ci95": survival_interval(observed),
        },
        "all_runs_mean_survival_difference_minutes": float(survival_deltas.mean()),
        "replication_mean_score_difference_at_two_minutes": float(score_deltas[replicate].mean()),
        "mean_differences_by_search_seed": {
            str(seed): {
                "survival_minutes": float(survival_deltas[index].mean()),
                "score_at_two_minutes": float(score_deltas[index].mean()),
            }
            for index, seed in enumerate(SEARCH_SEEDS)
        },
        "training_and_validation_frames_new_runs": training_frames(ROOT, REPLICATION_SEEDS),
        **groups,
    }


def prior_rows(phase: str) -> list[dict[str, Any]]:
    with (ROOT / "evaluation" / f"{phase}.csv").open(newline="", encoding="utf-8") as file:
        return [
            {
                **row,
                "search_seed": int(row["search_seed"]) if row["search_seed"] else None,
                "game_seed": int(row["game_seed"]),
                "score": int(row["score"]),
                "steps": int(row["steps"]),
            }
            for row in csv.DictReader(file)
            if row["policy"] == "manual" or int(row["search_seed"]) in REPLICATION_SEEDS
        ]


def summarize_group(
    test: list[dict[str, Any]], survival: list[dict[str, Any]], seeds: tuple[int, ...]
) -> dict[str, Any]:
    """Estimate the survival contrast by resampling paired search and game seeds."""
    score = {(row["policy"], row["search_seed"], row["game_seed"]): row["score"] for row in test}
    steps = {(row["policy"], row["search_seed"], row["game_seed"]): row["steps"] for row in survival}
    duration = {
        horizon: np.array([[steps[horizon, seed, game] for game in GAME_SEEDS] for seed in seeds])
        for horizon in ("short", "long")
    }
    delta = (duration["long"] - duration["short"]) / FRAMES_PER_MINUTE
    per_seed = delta.mean(axis=1)
    return {
        "search_seeds": list(seeds),
        "mean_difference_minutes": float(delta.mean()),
        "ci95": survival_interval(delta),
        "search_seed_wins": int(np.count_nonzero(per_seed > 0)),
        "search_seed_ties": int(np.count_nonzero(per_seed == 0)),
        "search_seed_losses": int(np.count_nonzero(per_seed < 0)),
        "difference_minutes_by_search_seed": {str(seed): float(value) for seed, value in zip(seeds, per_seed)},
        "mean_score_difference_at_two_minutes": mean(
            score["long", seed, game] - score["short", seed, game] for seed in seeds for game in GAME_SEEDS
        ),
        "policies": {
            horizon: {
                "games": values.size,
                "mean_survival_minutes": float(values.mean() / FRAMES_PER_MINUTE),
                "reached_limit": int(np.count_nonzero(values == SURVIVAL_STEPS)),
                "mean_score_at_two_minutes": mean(score[horizon, seed, game] for seed in seeds for game in GAME_SEEDS),
            }
            for horizon, values in duration.items()
        },
    }


def summarize_extended(test: list[dict[str, Any]], survival: list[dict[str, Any]]) -> dict[str, Any]:
    """Report the new block, the combined estimate, the manual reference and training cost."""
    manual_games = [row for row in survival if row["policy"] == "manual"]
    return {
        "game_seeds": list(GAME_SEEDS),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "new_pairs": summarize_group(test, survival, NEW_SEEDS),
        "combined_pairs": summarize_group(test, survival, REPLICATION_SEEDS + NEW_SEEDS),
        "manual": {
            "games": len(manual_games),
            "mean_survival_minutes": mean(row["steps"] for row in manual_games) / FRAMES_PER_MINUTE,
            "reached_limit": sum(row["stop_reason"] == "max_steps" for row in manual_games),
            "mean_score_at_two_minutes": mean(row["score"] for row in test if row["policy"] == "manual"),
        },
        "training_and_validation_frames_new_runs": training_frames(EXTENDED_ROOT, NEW_SEEDS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the frozen random-search replication.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--extended", action="store_true", help="Extend the evaluation to 20 search seed pairs.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    root = EXTENDED_ROOT if args.extended else ROOT
    output = root / "evaluation"
    if output.exists():
        parser.error(f"output directory already exists: {output}")

    policies = load_policies(args.extended)
    test = prior_rows("test") if args.extended else []
    survival = prior_rows("survival") if args.extended else []
    test.extend(run_phase("test", policies, GAME_SEEDS, TEST_STEPS, args.workers))
    survival.extend(run_phase("survival", policies, GAME_SEEDS, SURVIVAL_STEPS, args.workers))
    summarize_results = summarize_extended if args.extended else summarize
    summary = summarize_results(test, survival)
    output.mkdir(parents=True)
    write_csv(output / "test.csv", test)
    write_csv(output / "survival.csv", survival)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
