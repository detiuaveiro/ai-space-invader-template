"""Evaluate the frozen agents on held-out Space Invaders seeds."""

import argparse
import asyncio
import csv
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np

from agents.dummy_agent import DummyAgent
from agents.scripted_agent import ScriptedAgent
from agents.weighted_agent import WeightedAgent, Weights, load_weights
from experiments.episode import run_episode


TEST_SEEDS = tuple(range(2100, 2130))
LONG_TEST_SEED_START = 2200
SURVIVAL_SEED_COUNT = 3
SEARCH_SEEDS = (7, 17, 27)
METHODS = ("random", "local", "de")
TEST_STEPS = 3600
SURVIVAL_STEPS = 108000
DUMMY_SEED = 7
BOOTSTRAP_SEED = 2026
BOOTSTRAP_SAMPLES = 10000
METRICS = ("score", "waves_cleared", "lives_lost")


@dataclass(frozen=True)
class Policy:
    name: str
    search_seed: int | None = None
    weights: Weights | None = None


def load_policies(training_dir: Path, long_training_dir: Path | None = None) -> list[Policy]:
    policies = [Policy("dummy"), Policy("scripted"), Policy("manual")]
    cohorts = [(training_dir, "")]
    if long_training_dir is not None:
        cohorts.append((long_training_dir, "_long"))
    for directory, suffix in cohorts:
        for method in METHODS:
            for seed in SEARCH_SEEDS:
                path = directory / method / str(seed) / "weights.json"
                policies.append(Policy(method + suffix, seed, load_weights(path)))
    return policies


def run_trial(task: tuple[Policy, int, int]) -> dict[str, Any]:
    logging.getLogger().setLevel(logging.WARNING)
    policy, game_seed, max_steps = task
    if policy.name == "dummy":
        agent = DummyAgent(seed=DUMMY_SEED)
    elif policy.name == "scripted":
        agent = ScriptedAgent()
    else:
        agent = WeightedAgent(policy.weights or Weights())
    result = asyncio.run(run_episode(agent, game_seed, max_steps))
    return {
        "policy": policy.name,
        "search_seed": policy.search_seed,
        "agent_seed": DUMMY_SEED if policy.name == "dummy" else None,
        "max_steps": max_steps,
        **asdict(result),
        "life_lost_steps": ";".join(str(step) for step in result.life_lost_steps),
    }


def run_phase(
    name: str, policies: list[Policy], seeds: tuple[int, ...], step_limit: int, workers: int
) -> list[dict[str, Any]]:
    tasks = [(policy, seed, step_limit) for seed in seeds for policy in policies]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for row in executor.map(run_trial, tasks):
            rows.append(row)
            if len(rows) % len(policies) == 0:
                print(f"{name}: completed seed {row['game_seed']}", flush=True)
    return rows


def summarize_test(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Average search runs within each game seed and resample the paired score differences."""
    policies = tuple(dict.fromkeys(row["policy"] for row in rows))
    seeds = sorted({row["game_seed"] for row in rows})
    groups = {(name, seed): [] for name in policies for seed in seeds}
    for row in rows:
        groups[row["policy"], row["game_seed"]].append(row)

    summaries = {}
    scores_by_seed = {}
    for name in policies:
        averages = {
            metric: [mean(row[metric] for row in groups[name, seed]) for seed in seeds]
            for metric in METRICS
        }
        summaries[name] = {
            metric: {"mean": mean(values), "std_across_game_seeds": stdev(values)}
            for metric, values in averages.items()
        }
        scores_by_seed[name] = np.asarray(averages["score"])

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(len(seeds), size=(BOOTSTRAP_SAMPLES, len(seeds)))
    if all(f"{method}_long" in policies for method in METHODS):
        comparisons = [(f"{method}_long", reference) for method in METHODS for reference in ("manual", method)]
    else:
        comparisons = [(method, "manual") for method in METHODS] + [("local", "random"), ("de", "random")]
    paired = []
    adjusted_tail = 0.025 / len(comparisons)
    for name, reference in comparisons:
        delta = scores_by_seed[name] - scores_by_seed[reference]
        bootstrap_means = delta[indices].mean(axis=1)
        low, high = np.quantile(bootstrap_means, (0.025, 0.975))
        adjusted = np.quantile(bootstrap_means, (adjusted_tail, 1 - adjusted_tail))
        paired.append({
            "policy": name,
            "reference": reference,
            "mean_difference": float(delta.mean()),
            "ci95": [float(low), float(high)],
            "ci95_bonferroni": adjusted.tolist(),
            "higher_seeds": int(np.count_nonzero(delta > 0)),
            "tied_seeds": int(np.count_nonzero(delta == 0)),
            "lower_seeds": int(np.count_nonzero(delta < 0)),
        })

    run_scores = {
        method: {
            str(seed): [row["score"] for row in rows if row["policy"] == method and row["search_seed"] == seed]
            for seed in SEARCH_SEEDS
        }
        for method in policies
        if any(row["policy"] == method and row["search_seed"] is not None for row in rows)
    }
    run_means = {method: {seed: mean(scores) for seed, scores in runs.items()} for method, runs in run_scores.items()}
    run_std = {method: {seed: stdev(scores) for seed, scores in runs.items()} for method, runs in run_scores.items()}
    return {
        "game_seeds": seeds,
        "max_steps": TEST_STEPS,
        "policies": summaries,
        "mean_score_by_search_run": run_means,
        "std_score_by_search_run": run_std,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "paired_score_differences": paired,
    }


def summarize_survival(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Count first-life losses and distinguish censored games from Game Over."""
    policies = {}
    for name in dict.fromkeys(row["policy"] for row in rows):
        games = [row for row in rows if row["policy"] == name]
        first_losses = [row["first_life_lost_step"] for row in games if row["first_life_lost_step"] is not None]
        policies[name] = {
            "games": len(games),
            "first_life_losses": len(first_losses),
            "censored_first_life_losses": len(games) - len(first_losses),
            "earliest_first_life_loss": min(first_losses, default=None),
            "latest_first_life_loss": max(first_losses, default=None),
            "game_overs": sum(row["stop_reason"] == "game_over" for row in games),
        }
    seeds = sorted({row["game_seed"] for row in rows})
    return {"game_seeds": seeds, "max_steps": SURVIVAL_STEPS, "policies": policies}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_test_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as file:
        return [
            {
                **row,
                **{metric: int(row[metric]) for metric in METRICS},
                "game_seed": int(row["game_seed"]),
                "search_seed": int(row["search_seed"]) if row["search_seed"] else None,
            }
            for row in csv.DictReader(file)
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate agents on the reserved game seeds.")
    parser.add_argument("--training-dir", type=Path, default=Path("results/training"))
    parser.add_argument("--long-training-dir", type=Path, help="Include weights from the long training runs.")
    parser.add_argument("--test-seed-start", type=int, help="First of the 30 consecutive test seeds.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--survival-only", action="store_true", help="Reuse test.csv and replay only the long games.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    seed_start = args.test_seed_start
    if seed_start is None:
        seed_start = LONG_TEST_SEED_START if args.long_training_dir else TEST_SEEDS[0]
    if seed_start < 0:
        parser.error("--test-seed-start must be nonnegative")
    test_seeds = tuple(range(seed_start, seed_start + len(TEST_SEEDS)))
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = Path("results/evaluation_long" if args.long_training_dir else "results/evaluation")

    policies = load_policies(args.training_dir, args.long_training_dir)
    test_path = output_dir / "test.csv"
    if args.survival_only:
        if not test_path.is_file():
            parser.error("--survival-only requires an existing test.csv in --output-dir")
        test = read_test_csv(test_path)
        expected = {(policy.name, policy.search_seed, seed) for policy in policies for seed in test_seeds}
        actual = {(row["policy"], row["search_seed"], row["game_seed"]) for row in test}
        if actual != expected or len(test) != len(expected):
            parser.error("test.csv does not match the requested agents and seeds")
    else:
        test = run_phase("test", policies, test_seeds, TEST_STEPS, args.workers)
    survival = run_phase("survival", policies, test_seeds[:SURVIVAL_SEED_COUNT], SURVIVAL_STEPS, args.workers)
    summary = summarize_test(test)
    summary["survival"] = summarize_survival(survival)

    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.survival_only:
        write_csv(test_path, test)
    write_csv(output_dir / "survival.csv", survival)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
