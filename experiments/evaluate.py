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
SURVIVAL_SEEDS = TEST_SEEDS[:3]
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


def load_policies(training_dir: Path) -> list[Policy]:
    policies = [Policy("dummy"), Policy("scripted"), Policy("manual")]
    for method in METHODS:
        for seed in SEARCH_SEEDS:
            path = training_dir / method / str(seed) / "weights.json"
            policies.append(Policy(method, seed, load_weights(path)))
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
    comparisons = [(method, "manual") for method in METHODS] + [("local", "random"), ("de", "random")]
    paired = []
    for name, reference in comparisons:
        delta = scores_by_seed[name] - scores_by_seed[reference]
        bootstrap_means = delta[indices].mean(axis=1)
        low, high = np.quantile(bootstrap_means, (0.025, 0.975))
        paired.append({
            "policy": name,
            "reference": reference,
            "mean_difference": float(delta.mean()),
            "ci95": [float(low), float(high)],
            "higher_seeds": int(np.count_nonzero(delta > 0)),
            "tied_seeds": int(np.count_nonzero(delta == 0)),
            "lower_seeds": int(np.count_nonzero(delta < 0)),
        })

    run_means = {
        method: {
            str(seed): mean(row["score"] for row in rows if row["policy"] == method and row["search_seed"] == seed)
            for seed in SEARCH_SEEDS
        }
        for method in METHODS
    }
    return {
        "game_seeds": seeds,
        "max_steps": TEST_STEPS,
        "policies": summaries,
        "mean_score_by_search_run": run_means,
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
    return {"game_seeds": list(SURVIVAL_SEEDS), "max_steps": SURVIVAL_STEPS, "policies": policies}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate agents on the reserved game seeds.")
    parser.add_argument("--training-dir", type=Path, default=Path("results/training"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    policies = load_policies(args.training_dir)
    test = run_phase("test", policies, TEST_SEEDS, TEST_STEPS, args.workers)
    survival = run_phase("survival", policies, SURVIVAL_SEEDS, SURVIVAL_STEPS, args.workers)
    summary = summarize_test(test)
    summary["survival"] = summarize_survival(survival)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "test.csv", test)
    write_csv(args.output_dir / "survival.csv", survival)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
