# VLM refresh experiment

We evaluated the frozen `dit_4_layers_10k` checkpoint on DROID sample
trajectories 1 and 2 using an RTX 2080 under WSL2. Each run used a
200-step cap, a 16-step execution horizon, and four denoising steps.
The `results/` directory contains the raw results from the three runs.

The checkpoint is in `Charclan/CAP6411_gr00t_test` at Hugging Face revision
`2edeb92c68c4f9ff4bb2204d687bcffdb23abca4`. We set
`use_flash_attention` to `false` in the local config for the RTX 2080.

From the repository root, replace `/path/to/dit_4_layers_10k` with the
downloaded checkpoint directory:

```bash
MPLBACKEND=Agg PYTHONPATH="$PWD" uv run --no-sync \
  python experiments/vlm_refresh/vlm_refresh_eval.py \
  --model-path /path/to/dit_4_layers_10k \
  --intervals 1 2 4 8 \
  --traj-ids 1 2 \
  --output-dir "$HOME/gr00t-runs/vlm-refresh-reproduction"
```

Latency is measured per policy call after an untimed warmup. It includes
policy preprocessing and action decoding and excludes checkpoint and
dataset loading. MSE and MAE compare predicted actions against recorded
actions in open loop.
