import argparse
import json
import random
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from transformers import BatchFeature

from gr00t.eval import open_loop_eval as evaluator


def evaluate_interval(policy, dataset, tag, trajectory, interval, output_dir):
    backbone = policy.model.backbone
    original_forward = backbone.forward
    original_get_action = policy.get_action
    latencies_ms = []
    refresh_calls = []
    cached_features = None

    def refresh_forward(*args, **kwargs):
        nonlocal cached_features
        call_index = len(latencies_ms)
        if call_index % interval == 0:
            cached_features = None
            cached_features = dict(original_forward(*args, **kwargs))
            refresh_calls.append(call_index + 1)
        # The action head replaces a field in this container.
        return BatchFeature(data=dict(cached_features))

    def timed_get_action(*args, **kwargs):
        torch.cuda.synchronize()
        start = perf_counter()
        result = original_get_action(*args, **kwargs)
        torch.cuda.synchronize()
        latencies_ms.append((perf_counter() - start) * 1000)
        return result

    seed = 1234 + trajectory
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    with patch.object(backbone, "forward", refresh_forward):
        with patch.object(policy, "get_action", timed_get_action):
            mse, mae = evaluator.evaluate_single_trajectory(
                policy, dataset, trajectory, tag,
                steps=200, execution_horizon=16,
                save_plot_path=str(output_dir / f"interval-{interval}-traj-{trajectory}.jpeg"),
            )

    expected_calls = list(range(1, len(latencies_ms) + 1, interval))
    if refresh_calls != expected_calls:
        raise RuntimeError(f"Expected refresh calls {expected_calls}, got {refresh_calls}")

    return {
        "trajectory": trajectory,
        "refresh_interval": interval,
        "seed": seed,
        "policy_calls": len(latencies_ms),
        "vlm_calls": len(refresh_calls),
        "vlm_refresh_call_indices": refresh_calls,
        "action_mse": float(mse),
        "action_mae": float(mae),
        "mean_policy_latency_ms": mean(latencies_ms),
        "median_policy_latency_ms": median(latencies_ms),
        "per_call_latency_ms": latencies_ms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--intervals", type=int, nargs="+", required=True)
    parser.add_argument("--traj-ids", type=int, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    args = parser.parse_args()
    if any(interval < 1 for interval in args.intervals):
        parser.error("Refresh intervals must be positive.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.model_path.expanduser()
    dataset_path = "demo_data/droid_sample"
    tag = evaluator.EmbodimentTag.OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT
    policy = evaluator.Gr00tPolicy(embodiment_tag=tag, model_path=str(checkpoint), device="cuda")
    policy.model.action_head.num_inference_timesteps = 4
    dataset = evaluator.LeRobotEpisodeLoader(
        dataset_path=dataset_path, modality_configs=policy.get_modality_config()
    )
    evaluator.evaluate_single_trajectory(
        policy, dataset, args.traj_ids[0], tag,
        steps=16, execution_horizon=16,
        save_plot_path=str(args.output_dir / "warmup.jpeg"),
    )

    report = {
        "checkpoint": str(checkpoint),
        "dataset": dataset_path,
        "gpu": torch.cuda.get_device_name(0),
        "steps_requested": 200,
        "execution_horizon": 16,
        "denoising_steps": 4,
        "results": [],
    }
    results_path = args.output_dir / "results.json"
    for interval in args.intervals:
        for trajectory in args.traj_ids:
            result = evaluate_interval(policy, dataset, tag, trajectory, interval, args.output_dir)
            report["results"].append(result)
            results_path.write_text(json.dumps(report, indent=2) + "\n")
            print(
                f"Interval {interval}, trajectory {trajectory}: "
                f"{result['vlm_calls']}/{result['policy_calls']} VLM calls, "
                f"MSE={result['action_mse']:.8f}, MAE={result['action_mae']:.8f}, "
                f"mean latency={result['mean_policy_latency_ms']:.1f} ms",
                flush=True,
            )
    print(f"Saved {results_path}")


if __name__ == "__main__":
    main()
