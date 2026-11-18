#!/usr/bin/env python3
"""prior/lerobot_train.py (LeRobot's trainer + the wandb get_url shim) with the batch split into equal micro-batches.

    MICRO_BATCH=<m> python robotwin/lerobot_train_chunked.py <lerobot_train arguments>

WHY. The released priors trained with --batch_size=64 in fp32 on a B200 (39.3 GiB peak, 2 cameras). The RoboTwin
dataset has 4 cameras and this host has one 32 GB card shared with other jobs, so batch 64 does not fit. LeRobot's own
--accelerator.gradient_accumulation.steps is NOT equivalent: its loop counts micro-batches as steps, so --steps,
--save_freq, --log_freq and --env_eval_freq would all have to be multiplied, and the cosine schedule is built over
cfg.steps micro-batches while accelerate only advances it on optimizer steps (it would stop a quarter of the way down
for 4 micro-batches).

WHAT IT DOES. lerobot_train.update_policy is replaced by one that takes the SAME batch of --batch_size samples the
dataloader produced, runs forward/backward on slices of at most MICRO_BATCH samples with each slice's loss scaled by
slice/batch, then clips, steps the optimizer and the scheduler once. The multi_task_dit loss is a plain mean over
the batch, so the accumulated gradient equals the full-batch gradient (up to float summation order and the random
draws of noise/timesteps/dropout/crops, which are i.i.d. per sample either way). steps, save_freq, log_freq,
the schedule and train_config.json (batch_size=64) are exactly what an unsplit run would have.
Without MICRO_BATCH, or with MICRO_BATCH >= batch size, LeRobot's own update_policy runs unchanged.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prior"))
from lerobot_train import add_get_url  # noqa: E402  (prior/lerobot_train.py)


def _slice(batch, lo: int, hi: int, n: int):
    import torch

    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == n:
            out[k] = v[lo:hi]
        elif isinstance(v, (list, tuple)) and len(v) == n:
            out[k] = v[lo:hi]
        else:
            out[k] = v
    return out


def make_chunked_update_policy(micro: int, original):
    import torch
    from lerobot.utils.utils import has_method  # noqa: F401  (same helper the original uses)

    def update_policy(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator,
                      lr_scheduler=None, lock=None, sample_weighter=None):
        n = next(v.shape[0] for v in batch.values() if isinstance(v, torch.Tensor) and v.ndim > 0)
        if micro >= n:
            return original(train_metrics, policy, batch, optimizer, grad_clip_norm, accelerator,
                            lr_scheduler=lr_scheduler, lock=lock, sample_weighter=sample_weighter)
        if sample_weighter is not None:
            raise NotImplementedError("MICRO_BATCH does not support sample weighting")
        if accelerator.gradient_accumulation_steps != 1:
            raise ValueError("MICRO_BATCH replaces --accelerator.gradient_accumulation.steps; leave that at 1")
        # n is --batch_size except for the last batch of every epoch (drop_last is off: 10062 % 64 = 14 on
        # open_laptop), exactly as in an unsplit run; slices then differ in size, which the weights below handle.
        start_time = time.perf_counter()
        policy.train()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        loss_sum = 0.0
        output_dict = None
        for lo in range(0, n, micro):
            m = min(micro, n - lo)
            sub = _slice(batch, lo, lo + m, n)
            with accelerator.autocast():
                loss, output_dict = policy(sub)
            accelerator.backward(loss * (m / n))
            loss_sum += loss.detach().item() * m
        grad_norm = None
        if grad_clip_norm > 0:
            grad_norm = accelerator.clip_grad_norm_(policy.parameters(), grad_clip_norm)
        from contextlib import nullcontext

        with lock if lock is not None else nullcontext():
            optimizer.step()
        optimizer.zero_grad()
        if lr_scheduler is not None:
            lr_scheduler.step()
        unwrapped = accelerator.unwrap_model(policy, keep_fp32_wrapper=True)
        if hasattr(unwrapped, "update") and callable(unwrapped.update):
            unwrapped.update()

        train_metrics.loss = loss_sum / n
        if grad_norm is not None:
            train_metrics.grad_norm = grad_norm.item()
        train_metrics.lr = optimizer.param_groups[0]["lr"]
        train_metrics.update_s = time.perf_counter() - start_time
        if torch.cuda.is_available():
            train_metrics.gpu_mem_gb = torch.cuda.max_memory_allocated() / (1024**3)
        if output_dict:
            train_metrics.update_metrics(output_dict)
        return train_metrics, output_dict

    return update_policy


def main() -> None:
    add_get_url()
    from lerobot.scripts import lerobot_train

    micro = int(os.environ.get("MICRO_BATCH", "0") or 0)
    if micro > 0:
        lerobot_train.update_policy = make_chunked_update_policy(micro, lerobot_train.update_policy)
        print(f"[lerobot_train_chunked] update_policy split into micro-batches of {micro}", flush=True)
    lerobot_train.main()


if __name__ == "__main__":
    main()
