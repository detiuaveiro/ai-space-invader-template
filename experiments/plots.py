"""Generate figures from the saved Space Invaders experiments."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from experiments.evaluate import METHODS, SEARCH_SEEDS
from server.logic import SpaceInvaders


LABELS = {
    "dummy": "Dummy",
    "scripted": "Scripted",
    "manual": "Manual",
    "random": "Random",
    "local": "Local",
    "de": "DE",
}
COLORS = {
    "dummy": "#7f8a96",
    "scripted": "#49627b",
    "manual": "#2d5064",
    "random": "#286fb4",
    "local": "#17846d",
    "de": "#974989",
}


def save_figure(fig: plt.Figure, output: Path) -> None:
    fig.savefig(output, metadata={"Date": None})
    plt.close(fig)


def plot_evaluation(evaluation_dir: Path, output_dir: Path) -> None:
    """Compare game-seed distributions after averaging search runs within each seed."""
    groups = defaultdict(list)
    with (evaluation_dir / "test.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            groups[row["policy"], int(row["game_seed"])].append(row)

    seeds = sorted({seed for _, seed in groups})
    metrics = ("score", "waves_cleared", "lives_lost")
    titles = ("Final score", "Waves cleared", "Lives lost")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.45), layout="constrained")
    for ax, metric, title in zip(axes, metrics, titles):
        values = [
            [mean(float(row[metric]) for row in groups[name, seed]) for seed in seeds]
            for name in LABELS
        ]
        artists = ax.boxplot(values, tick_labels=list(LABELS.values()), patch_artist=True,
                             medianprops={"color": "#20313d", "linewidth": 1.5})
        for box, color in zip(artists["boxes"], COLORS.values()):
            box.set(facecolor=color, edgecolor=color, alpha=0.45)
        ax.set_title(title, loc="left")
        ax.tick_params(axis="x", labelrotation=35)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    save_figure(fig, output_dir / "evaluation.svg")


def plot_paired_scores(evaluation_dir: Path, output_dir: Path) -> None:
    """Show the paired score differences and confidence intervals saved by the evaluator."""
    summary = json.loads((evaluation_dir / "summary.json").read_text(encoding="utf-8"))
    comparisons = summary["paired_score_differences"]
    fig, ax = plt.subplots(figsize=(7.1, 3.1), layout="constrained")
    ax.axvline(0, color="#77828c", linestyle="--", linewidth=1)
    labels = []
    for index, row in enumerate(comparisons):
        name = row["policy"]
        reference = row["reference"]
        lower, upper = row["ci95"]
        color = COLORS[name]
        ax.hlines(index, lower, upper, color=color, linewidth=2)
        ax.scatter(row["mean_difference"], index, color=color, s=38, zorder=3)
        labels.append(f"{LABELS[name]} − {LABELS[reference]}")
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean paired score difference (95% bootstrap interval)")
    save_figure(fig, output_dir / "paired_scores.svg")


def plot_training(training_dir: Path, output_dir: Path) -> None:
    """Compare best-so-far training scores, with the full range over the search seeds."""
    fig, ax = plt.subplots(figsize=(7.1, 3.65), layout="constrained")
    for method in METHODS:
        curves = []
        for seed in SEARCH_SEEDS:
            path = training_dir / method / str(seed) / "training.csv"
            with path.open(newline="", encoding="utf-8") as file:
                rows = sorted(csv.DictReader(file), key=lambda row: int(row["candidate"]))
            curves.append(np.maximum.accumulate([float(row["train_score"]) for row in rows]))

        values = np.stack(curves)
        candidates = np.arange(values.shape[1])
        color = COLORS[method]
        ax.step(candidates, values.mean(axis=0), where="post", label=LABELS[method], color=color)
        ax.fill_between(candidates, values.min(axis=0), values.max(axis=0), step="post", color=color, alpha=0.15)
    ax.set(xlabel="Proposals evaluated (0 = manual weights)", ylabel="Best training score so far")
    ax.legend(loc="lower right", title="Search method")
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)
    save_figure(fig, output_dir / "training.svg")


def plot_collision(output_dir: Path) -> None:
    """Reproduce the two sampled positions around the missed low-FPS collision."""
    game = SpaceInvaders(seed=42, fps=4)
    positions = []
    for frame in range(1, 30):
        game.update(1 / game.fps)
        if frame >= 28:
            alien = game.aliens[7]
            positions.append((alien.x, alien.y))

    fig, ax = plt.subplots(figsize=(5.7, 4.3), layout="constrained")
    ax.axhline(0, color="#77828c", linewidth=1)
    ax.add_patch(Circle((game.player_x, game.player_y), 0.8, facecolor="#286fb4", alpha=0.17,
                        label="Collision radius"))
    ax.scatter(game.player_x, game.player_y, marker="^", color="#286fb4", s=58, label="Ship", zorder=4)
    ax.plot(*zip(*positions), "o--", color="#af4f39", label="Diving alien", zorder=3)
    for frame, position in zip((28, 29), positions):
        ax.annotate(f"Frame {frame}", position, xytext=(8, 3), textcoords="offset points")
    ax.set(xlabel="Column (x)", ylabel="Height (y)", xlim=(3.9, 6.7), ylim=(-1.25, 1.45), aspect="equal")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save_figure(fig, output_dir / "collision.svg")


def plot_survival(evaluation_dir: Path, output_dir: Path) -> None:
    """Plot all three long game seeds for the manual weights and search seed 7 of each method."""
    with (evaluation_dir / "survival.csv").open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if "life_lost_steps" not in (reader.fieldnames or []):
            raise ValueError("Regenerate survival.csv with experiments.evaluate --survival-only")
        rows = [row for row in reader if row["policy"] == "manual" or row["search_seed"] == "7"]

    seeds = sorted({int(row["game_seed"]) for row in rows})
    example_policies = ("manual", *METHODS)
    fig, axes = plt.subplots(1, len(seeds), figsize=(11, 3.35), sharey=True, layout="constrained")
    for ax, seed in zip(axes, seeds):
        games = {row["policy"]: row for row in rows if int(row["game_seed"]) == seed}
        for name in example_policies:
            row = games[name]
            losses = [int(step) for step in row["life_lost_steps"].split(";") if step]
            frames = [0, *losses, int(row["max_steps"])]
            lives = [*range(3, 2 - len(losses), -1), 3 - len(losses)]
            style = "--" if name == "manual" else "-"
            ax.step(np.asarray(frames) / 1000, lives, where="post", label=LABELS[name],
                    color=COLORS[name], linestyle=style)
        ax.set(title=f"Game seed {seed}", xlabel="Frame (thousands)", yticks=[0, 1, 2, 3])
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Lives remaining")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4)
    fig.suptitle("Long games with manual weights and trained weights from search seed 7")
    save_figure(fig, output_dir / "survival.svg")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the report figures (requires Matplotlib 3.9+).")
    parser.add_argument("--training-dir", type=Path, default=Path("results/training"))
    parser.add_argument("--evaluation-dir", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_evaluation(args.evaluation_dir, args.output_dir)
    plot_paired_scores(args.evaluation_dir, args.output_dir)
    plot_training(args.training_dir, args.output_dir)
    plot_collision(args.output_dir)
    plot_survival(args.evaluation_dir, args.output_dir)
    print(f"Figures saved to {args.output_dir}")


if __name__ == "__main__":
    main()
