# Trained models

This folder stores trained models and their training settings for use by the
agents and for the assignment submission. Model files in this folder are not
ignored by Git; commit the models and accompanying settings that the group
wants to keep.

## Current model

- `ppo.zip`: the earlier generic PPO checkpoint. It remains available for
  explicit experiments but is no longer the default model.
- `ppo.json`: the model's training settings, source and SHA-256 checksum.
- `ppo-standard.zip` and `ppo-hard.zip`: final models created by the all-in-one
  PPO tuning script, with matching JSON settings files. The script retains these
  two models and removes temporary candidate checkpoints when it completes. The
  selected models use the 500,000-decision training budget. Their metadata records
  checkpoint evaluations on development seeds 1030–1034.

The PPO agent and custom interface select `ppo-standard.zip` by default and
`ppo-hard.zip` when started with hard difficulty. `--model` selects a different
checkpoint for a direct agent run.

Training a new model also saves its settings in a JSON file beside the model.
Avoid overwriting existing models; use a different output filename.

For example, from the repository root with the PPO dependencies installed:

```bash
python -m ppo.train --output models/ppo-hard.zip --difficulty hard
python -m agents.ppo_agent --model models/ppo-hard.zip
```

The combined tuning results remain in the Git-ignored `tuning/results/` folder.
Retain the results and code revision needed to explain and reproduce any model
submitted.
